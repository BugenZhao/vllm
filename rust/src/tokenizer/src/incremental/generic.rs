// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::attribution::AttributedTextBuffer;
use super::{DecodedText, IncrementalDecoder};
use crate::{Result, Tokenizer};

/// [`IncrementalDecoder`] built on [`Tokenizer::decode()`] with prefix-diffing.
///
/// This is the same sliding-window algorithm used by `tokenizers::DecodeStream`
pub(crate) struct DecodeStream<'a, T: Tokenizer + ?Sized> {
    tokenizer: &'a T,
    skip_special_tokens: bool,
    min_bytes_to_buffer: usize,
    // mutated state
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    prefix_seeded: bool,
    /// Joint decode from the last `push_token` that left tokens pending, i.e.
    /// `decode(context ++ pending)`. Used to split the pending group from the
    /// next token when that token provably does not merge with it.
    pending_string: Option<String>,
    decoded: AttributedTextBuffer,
}

impl<'a, T: Tokenizer + ?Sized> DecodeStream<'a, T> {
    pub(crate) fn new(
        tokenizer: &'a T,
        prompt_token_ids: &[u32],
        skip_special_tokens: bool,
        min_bytes_to_buffer: usize,
    ) -> Self {
        Self {
            tokenizer,
            skip_special_tokens,
            min_bytes_to_buffer,
            ids: prompt_token_ids.to_vec(),
            prefix: String::new(),
            prefix_index: 0,
            prefix_seeded: prompt_token_ids.is_empty(),
            pending_string: None,
            decoded: AttributedTextBuffer::default(),
        }
    }
}

/// Try a short tail suffix first (covers a CJK glyph straddling 1-2 token
/// boundaries); beyond 6 tokens the fallback full-prompt decode is no worse
/// than baseline so widening the sweep just adds overhead.
const SAFE_SUFFIX_MIN: usize = 4;
const SAFE_SUFFIX_MAX: usize = 6;

impl<T: Tokenizer + ?Sized> DecodeStream<'_, T> {
    /// Decide whether `token_id` can be anchored at its own first byte inside
    /// `new_chunk`, separately from the older tokens still pending.
    ///
    /// Pending tokens (an incomplete UTF-8 sequence, or text still empty in
    /// context) normally share one anchor with the token that completes them,
    /// because the tokenizer only defines their joint decode. That sharing is
    /// wrong when the new token does *not* merge with them, e.g. a stray
    /// incomplete byte followed by a special token or plain ASCII: the joint
    /// decode is then exactly `decode(pending) ++ decode([token_id])`, and the
    /// new token's first byte is known. Returns that split offset, or `None`
    /// when the tokens merge (byte fallback completing a character), when
    /// nothing is pending, or when the isolated decode is not provably
    /// consistent with the joint one. `pending` is the joint decode kept from the
    /// push that left tokens pending. Decoded text is never changed by this;
    /// only anchor placement is.
    fn pending_group_split(
        &self,
        pending: Option<&str>,
        token_id: u32,
        new_chunk: &str,
    ) -> Result<Option<usize>> {
        let Some(pending) = pending else {
            return Ok(None);
        };
        let prefix_len = self.prefix.len();
        let pending_chunk = &pending[pending.floor_char_boundary(prefix_len)..];
        // Empty pending text: today's shared anchor is already this token's first
        // byte. Not a prefix: the new token completed the pending character.
        if pending_chunk.is_empty() || !new_chunk.starts_with(pending_chunk) {
            return Ok(None);
        }
        let own = self.tokenizer.decode(&[token_id], self.skip_special_tokens)?;
        let independent = !own.is_empty()
            && new_chunk.len() == pending_chunk.len() + own.len()
            && new_chunk.ends_with(&own);
        Ok(independent.then_some(pending_chunk.len()))
    }

    /// Decode prompt-only context for prefix seeding.
    ///
    /// Prompt ids may come from the model vocabulary rather than the local
    /// tokenizer vocabulary. For this seeding path, ids that cannot be mapped
    /// back to raw token text are dropped before retrying strict decode.
    fn decode_prompt_context(&self, ids: &[u32]) -> Result<(String, Vec<u32>)> {
        match self.tokenizer.decode(ids, self.skip_special_tokens) {
            Ok(decoded) => Ok((decoded, ids.to_vec())),
            Err(error) => {
                let filtered = ids
                    .iter()
                    .copied()
                    .filter(|&id| self.tokenizer.id_to_token(id).is_some())
                    .collect::<Vec<_>>();
                if filtered.len() == ids.len() {
                    return Err(error);
                }
                self.tokenizer
                    .decode(&filtered, self.skip_special_tokens)
                    .map(|decoded| (decoded, filtered))
            }
        }
    }

    /// Seed `self.prefix` from the shortest trailing prompt suffix whose
    /// filtered context is still long enough and whose decoded text has no
    /// U+FFFD. A clean decode means the suffix starts and ends at valid
    /// UTF-8/token boundaries, so priming from it is equivalent to priming from
    /// the full prompt.
    fn seed_prefix(&mut self) -> Result<()> {
        let prompt_len = self.ids.len();
        if prompt_len > SAFE_SUFFIX_MIN {
            let max_try = SAFE_SUFFIX_MAX.min(prompt_len - 1);
            for suffix_len in SAFE_SUFFIX_MIN..=max_try {
                let start = prompt_len - suffix_len;
                let (decoded, context_ids) = self.decode_prompt_context(&self.ids[start..])?;
                if !decoded.contains('\u{FFFD}') && context_ids.len() >= SAFE_SUFFIX_MIN {
                    self.prefix = decoded;
                    self.ids = context_ids;
                    self.prefix_index = self.ids.len();
                    return Ok(());
                }
            }
        }
        let (decoded, context_ids) = self.decode_prompt_context(&self.ids)?;
        self.ids = context_ids;
        if !decoded.ends_with('\u{FFFD}') {
            self.prefix = decoded;
            self.prefix_index = self.ids.len();
        }
        Ok(())
    }
}

impl<T: Tokenizer + ?Sized> IncrementalDecoder for DecodeStream<'_, T> {
    fn push_token(&mut self, token_id: u32) -> Result<usize> {
        if !self.prefix_seeded && !self.ids.is_empty() {
            self.seed_prefix()?;
            self.prefix_seeded = true;
        }

        self.ids.push(token_id);
        let string = self.tokenizer.decode(&self.ids, self.skip_special_tokens)?;
        let prefix_len = self.prefix.len();
        let produced_text = string.len() > prefix_len && !string.ends_with('\u{FFFD}');

        // Skipped undefined IDs leave the decoded text unchanged. Check only
        // non-emitting steps to avoid id_to_token's lookup and String allocation
        // on the normal path.
        let zero_width = (self.skip_special_tokens && self.tokenizer.is_special_id(token_id))
            || (!produced_text && self.tokenizer.id_to_token(token_id).is_none());
        if zero_width {
            self.decoded.record_zero_width_token(token_id);
        }
        if !produced_text {
            if !zero_width {
                self.decoded.record_pending_token(token_id);
                self.pending_string = Some(string);
            }
            return Ok(0);
        }

        // Ensure we split at a utf-8 char boundary.
        let new_chunk = &string[string.floor_char_boundary(prefix_len)..];
        // Text is released, so the pending group resolves in this push either
        // way; never carry its joint decode into a later push.
        let pending = self.pending_string.take();
        let split = if zero_width {
            None
        } else {
            self.pending_group_split(pending.as_deref(), token_id, new_chunk)?
        };
        match split {
            Some(split) => {
                // Older pending tokens own the prefix (including any U+FFFD from
                // an incomplete character); this token owns exactly its own text.
                self.decoded.append_visible_text(&new_chunk[..split]);
                self.decoded.record_pending_token(token_id);
                self.decoded.append_visible_text(&new_chunk[split..]);
            }
            None => {
                if !zero_width {
                    self.decoded.record_pending_token(token_id);
                }
                self.decoded.append_visible_text(new_chunk);
            }
        }
        self.ids.drain(..self.prefix_index);
        self.prefix = self.tokenizer.decode(&self.ids, self.skip_special_tokens)?;
        self.prefix_index = self.ids.len();
        Ok(new_chunk.len())
    }

    fn next_chunk(&mut self) -> Option<DecodedText> {
        let cutoff = self.decoded.len().saturating_sub(self.min_bytes_to_buffer);
        // Ensure we split at a utf-8 char boundary.
        let cutoff = self.decoded.text().floor_char_boundary(cutoff);
        self.decoded.take_ready(cutoff)
    }

    fn flush(
        &mut self,
        truncate_output_to: Option<usize>,
    ) -> Result<(Option<DecodedText>, DecodedText)> {
        // If the prefix was never seeded (no push_token was called), `ids`
        // holds only prompt context — decoding it would re-emit prompt text.
        if self.prefix_seeded && !self.ids.is_empty() {
            let string = self.tokenizer.decode(&self.ids, self.skip_special_tokens)?;
            let prefix_len = self.prefix.len();
            // Ensure we split at a utf-8 char boundary.
            let new_chunk = &string[string.floor_char_boundary(prefix_len)..];
            if !new_chunk.is_empty() {
                self.decoded.append_visible_text(new_chunk);
            }
        }
        self.decoded.resolve_pending_zero_width();
        self.pending_string = None;
        self.ids.clear();
        self.prefix.clear();
        self.prefix_index = 0;
        self.prefix_seeded = true;
        if let Some(truncate_output_to) = truncate_output_to {
            self.decoded.truncate(truncate_output_to);
        }
        Ok(self.decoded.finish())
    }

    fn output(&self) -> &str {
        self.decoded.text()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AddedTokens;
    use crate::test_utils::TestTokenizer;

    #[test]
    fn prompt_context_filters_unknown_ids() {
        let tokenizer = TestTokenizer::new();
        assert_eq!(tokenizer.id_to_token(10_000), None);

        let cases: &[(&str, &[u32], u32, &str)] = &[
            (
                "suffix seed",
                &[
                    b'a' as u32,
                    b'b' as u32,
                    b'c' as u32,
                    10_000,
                    b'H' as u32,
                    b'i' as u32,
                ],
                b'!' as u32,
                "!",
            ),
            ("all unknown", &[10_000], b'!' as u32, "!"),
            (
                "unknown before incomplete utf-8",
                &[10_000, 0xe4, 0xbd],
                0xa0,
                "你",
            ),
            (
                "incomplete utf-8 before filtered suffix",
                &[0xe4, 0xbd, 10_000, 10_001, 10_002, 10_003, 10_004, 10_005],
                0xa0,
                "你",
            ),
        ];

        for &(name, prompt, token_id, output) in cases {
            let mut decoder = tokenizer.create_decode_stream(prompt, false, 0);
            assert_eq!(
                decoder.push_token(token_id).unwrap(),
                output.len(),
                "{name}"
            );
            assert_eq!(decoder.output(), output, "{name}");
        }
    }

    #[test]
    fn generated_unknown_ids_still_return_decode_error() {
        let tokenizer = TestTokenizer::new();
        assert_eq!(tokenizer.id_to_token(10_000), None);

        let prompt = &[10_000, b'H' as u32, b'i' as u32];
        let mut decoder = tokenizer.create_decode_stream(prompt, false, 0);

        let error = decoder.push_token(10_000).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("test tokenizer cannot decode unknown token id 10000")
        );
    }

    /// Backend simulating non-monotonic decode where adding a token changes how
    /// earlier tokens decode (context-dependent normalization), causing
    /// prefix_len to land mid-UTF-8. Reproduces the class of bug from
    /// vllm-project/vllm#17448.
    #[derive(Debug)]
    struct NonMonotonicBackend;

    impl Tokenizer for NonMonotonicBackend {
        fn encode_with(
            &self,
            _text: &str,
            _add_special_tokens: bool,
            _added_tokens: AddedTokens,
        ) -> Result<Vec<u32>> {
            unreachable!()
        }

        fn decode(&self, token_ids: &[u32], _skip_special_tokens: bool) -> Result<String> {
            match token_ids {
                [1] => Ok("abc".into()),
                [1, 2] => Ok("ab".into()),
                // Token 3 triggers a normalization change: "ab" becomes emoji + "d".
                // prefix_len=3 ("abc") lands inside the 4-byte emoji 🎉.
                [1, 2, 3] => Ok("🎉d".into()), // 🎉 is 4 bytes + d = 5 bytes
                [2, 3] => Ok("🎉d".into()),    // prefix recompute after drain
                [3] => Ok("d".into()),         // after drain
                _ => panic!("unexpected decode: {:?}", token_ids),
            }
        }

        fn token_to_id(&self, _token: &str) -> Option<u32> {
            unreachable!()
        }

        fn id_to_token(&self, id: u32) -> Option<String> {
            Some(id.to_string())
        }
    }

    /// Without the char-boundary fix, this panics slicing mid-emoji.
    #[test]
    fn non_monotonic_decode_does_not_panic() {
        let backend = NonMonotonicBackend;
        let mut decoder = backend.create_decode_stream(&[], false, 0);

        // Token 1: "abc", prefix="abc"
        assert_eq!(decoder.push_token(1).unwrap(), 3);
        // Token 2: "ab" (shorter), no emit
        assert_eq!(decoder.push_token(2).unwrap(), 0);
        // Token 3: "🎉d" — prefix_len=3 is mid-emoji. Without fix this panics.
        let added = decoder.push_token(3).unwrap();
        assert!(added > 0);
    }
}
