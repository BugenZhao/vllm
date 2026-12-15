// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::*;
use crate::{AddedTokens, Result, Tokenizer, test_utils::TestTokenizer};

const SPECIAL_TOKEN_ID: u32 = 0x100;

/// Backend with tokens that decode to whole text pieces.
#[derive(Debug)]
struct PieceBackend;

impl Tokenizer for PieceBackend {
    fn encode_with(
        &self,
        _text: &str,
        _add_special_tokens: bool,
        _added_tokens: AddedTokens,
    ) -> Result<Vec<u32>> {
        unreachable!()
    }

    fn decode(&self, token_ids: &[u32], _skip_special_tokens: bool) -> Result<String> {
        Ok(token_ids
            .iter()
            .map(|token_id| match token_id {
                1 => "abcd",
                2 => "ab",
                3 => "<stop>",
                4 => "",
                _ => unreachable!("unexpected token id: {token_id}"),
            })
            .collect())
    }

    fn token_to_id(&self, _token: &str) -> Option<u32> {
        unreachable!()
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        Some(id.to_string())
    }
}

/// Raw-byte backend with one filterable special token.
#[derive(Debug)]
struct Utf8SpecialBackend;

impl Tokenizer for Utf8SpecialBackend {
    fn encode_with(
        &self,
        _text: &str,
        _add_special_tokens: bool,
        _added_tokens: AddedTokens,
    ) -> Result<Vec<u32>> {
        unreachable!()
    }

    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let mut bytes = Vec::new();
        for &token_id in token_ids {
            if token_id == SPECIAL_TOKEN_ID {
                if !skip_special_tokens {
                    bytes.extend_from_slice(b"<special>");
                }
            } else {
                bytes.push(token_id as u8);
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn token_to_id(&self, _token: &str) -> Option<u32> {
        unreachable!()
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        Some(id.to_string())
    }

    fn is_special_id(&self, token_id: u32) -> bool {
        token_id == SPECIAL_TOKEN_ID
    }
}

fn tokenizer_with_special_token() -> TestTokenizer {
    TestTokenizer::new().with_special_token("<special>", SPECIAL_TOKEN_ID)
}

fn start(range: std::ops::Range<u32>) -> TokenSpan {
    TokenSpan::Start(range)
}

fn cont(range: std::ops::Range<u32>) -> TokenSpan {
    TokenSpan::Continuation(range)
}

fn zero_width(byte_offset: u32) -> TokenSpan {
    TokenSpan::ZeroWidth(byte_offset)
}

fn decoded(text: &str, token_ids: &[u32], spans: &[TokenSpan]) -> DecodedText {
    assert_eq!(token_ids.len(), spans.len());
    DecodedText {
        text: text.to_string(),
        attributions: token_ids
            .iter()
            .copied()
            .zip(spans.iter().cloned())
            .map(|(token_id, span)| TokenAttribution {
                token_id,
                span,
                sample: None,
            })
            .collect(),
    }
}

#[test]
fn token_span_offset_by_preserves_span_kind() {
    for (span, delta, expected) in [
        (start(3..5), -2, start(1..3)),
        (cont(0..2), 3, cont(3..5)),
        (zero_width(1), 4, zero_width(5)),
    ] {
        assert_eq!(span.offset_by(delta), expected);
    }
}

#[test]
fn decoded_text_append_rebases_attributions() {
    let mut combined = decoded("a", &[1], &[start(0..1)]);
    combined.append(decoded(
        "你",
        &[2, 3, 4, 5],
        &[start(0..3), start(0..3), start(0..3), zero_width(3)],
    ));

    assert_eq!(
        combined,
        decoded(
            "a你",
            &[1, 2, 3, 4, 5],
            &[
                start(0..1),
                start(1..4),
                start(1..4),
                start(1..4),
                zero_width(4),
            ],
        )
    );
}

#[test]
fn decoded_text_append_moves_allocations_into_empty_receiver() {
    let source = decoded(
        "hello",
        &[1, 2, 3, 4, 5],
        &[
            start(0..1),
            start(1..2),
            start(2..3),
            start(3..4),
            start(4..5),
        ],
    );
    let text_ptr = source.text.as_ptr();
    let attributions_ptr = source.attributions.as_ptr();
    let mut combined = DecodedText::default();

    combined.append(source);

    assert_eq!(combined.text.as_ptr(), text_ptr);
    assert_eq!(combined.attributions.as_ptr(), attributions_ptr);
}

#[test]
fn decoded_text_append_preserves_zero_width_only_receiver() {
    let mut combined = decoded("", &[1], &[zero_width(0)]);
    combined.append(decoded("a", &[2], &[start(0..1)]));

    assert_eq!(
        combined,
        decoded("a", &[1, 2], &[zero_width(0), start(0..1)])
    );
}

#[test]
fn decoded_text_drain_prefix_splits_spans_at_boundary() {
    let mut dt = decoded(
        "ab.cd",
        &[1, 2, 3],
        &[start(0..1), start(1..3), start(3..5)],
    );

    let prefix = dt.drain_prefix(2);

    assert_eq!(prefix, decoded("ab", &[1, 2], &[start(0..1), start(1..2)]));
    assert_eq!(dt, decoded(".cd", &[2, 3], &[cont(0..1), start(1..3)]));
}

#[test]
fn decoded_text_drain_prefix_continues_straddling_token_in_suffix() {
    // One token decodes to "ab"; a split inside it keeps the start in the
    // prefix, the span holding its first byte, and continues it in the suffix.
    let mut dt = decoded("ab", &[1], &[start(0..2)]);

    let prefix = dt.drain_prefix(1);

    assert_eq!(prefix, decoded("a", &[1], &[start(0..1)]));
    assert_eq!(dt, decoded("b", &[1], &[cont(0..1)]));
}

#[test]
fn decoded_text_split_counts_each_token_once() {
    let original = decoded(" Hello", &[21251], &[start(0..6)]);
    assert_eq!(original.token_count(), 1);

    // Across any partition, exactly one fragment holds the start.
    for len in 0..=original.text.len() {
        let mut rest = original.clone();
        let prefix = rest.drain_prefix(len);
        assert_eq!(
            prefix.token_count() + rest.token_count(),
            1,
            "split at byte {len}"
        );
        assert_eq!(original.prefix(len), prefix, "split at byte {len}");
    }

    // Dropping the start never promotes a continuation, and splitting a
    // continuation produces only continuations.
    let mut hello = original.clone();
    let _space = hello.drain_prefix(1);
    assert_eq!(hello, decoded("Hello", &[21251], &[cont(0..5)]));
    let he = hello.drain_prefix(2);
    assert_eq!(he, decoded("He", &[21251], &[cont(0..2)]));
    assert_eq!(hello, decoded("llo", &[21251], &[cont(0..3)]));
    assert_eq!(he.token_count() + hello.token_count(), 0);
}

#[test]
fn decoded_text_drain_prefix_span_at_boundary_goes_to_suffix() {
    let mut dt = decoded("ab", &[1, 2], &[start(0..1), start(1..2)]);

    let prefix = dt.drain_prefix(1);

    assert_eq!(prefix, decoded("a", &[1], &[start(0..1)]));
    assert_eq!(dt, decoded("b", &[2], &[start(0..1)]));
}

#[test]
fn decoded_text_drain_prefix_zero_width_at_boundary_goes_to_prefix() {
    let mut dt = decoded("ab", &[1, 2], &[zero_width(1), start(1..2)]);

    let prefix = dt.drain_prefix(1);

    assert_eq!(prefix, decoded("a", &[1], &[zero_width(1)]));
    assert_eq!(dt, decoded("b", &[2], &[start(0..1)]));
}

#[test]
fn decoded_text_drain_prefix_shared_span_group_moves_together() {
    // A byte-fallback group jointly decoding one character shares one span,
    // which a char-boundary split never divides.
    let mut dt = decoded(
        "a你",
        &[1, 2, 3, 4],
        &[start(0..1), start(1..4), start(1..4), start(1..4)],
    );

    let prefix = dt.drain_prefix(1);

    assert_eq!(prefix, decoded("a", &[1], &[start(0..1)]));
    assert_eq!(
        dt,
        decoded("你", &[2, 3, 4], &[start(0..3), start(0..3), start(0..3)])
    );

    let prefix = dt.drain_prefix(3);

    assert_eq!(
        prefix,
        decoded("你", &[2, 3, 4], &[start(0..3), start(0..3), start(0..3)])
    );
    assert_eq!(dt, decoded("", &[], &[]));
}

#[test]
fn decoded_text_drain_prefix_zero_drains_leading_zero_width() {
    let mut dt = decoded("ab", &[1, 2], &[zero_width(0), start(0..2)]);

    let prefix = dt.drain_prefix(0);

    assert_eq!(prefix, decoded("", &[1], &[zero_width(0)]));
    assert_eq!(dt, decoded("ab", &[2], &[start(0..2)]));
}

#[test]
fn decoded_text_drain_prefix_full_length_takes_trailing_zero_width() {
    let mut dt = decoded("ab", &[1, 2, 3], &[start(0..1), start(1..2), zero_width(2)]);

    let prefix = dt.drain_prefix(2);

    assert_eq!(
        prefix,
        decoded("ab", &[1, 2, 3], &[start(0..1), start(1..2), zero_width(2)])
    );
    assert_eq!(dt, decoded("", &[], &[]));
}

#[test]
fn decoded_text_drain_prefix_preserves_order_across_span_kinds() {
    let mut dt = decoded(
        "ab",
        &[1, 2, 3, 4],
        &[start(0..1), zero_width(1), start(1..2), zero_width(2)],
    );

    let prefix = dt.drain_prefix(1);

    assert_eq!(prefix, decoded("a", &[1, 2], &[start(0..1), zero_width(1)]));
    assert_eq!(dt, decoded("b", &[3, 4], &[start(0..1), zero_width(1)]));
}

/// `prefix`, `append_prefix` and `discard_prefix` split as `drain_prefix`
/// does.
#[test]
fn decoded_text_copied_and_discarded_prefixes_match_drain_prefix() {
    // A byte-fallback group, a multi-byte token, and zero-width tokens.
    let original = decoded(
        "a你bc",
        &[1, 2, 3, 4, 5, 6, 7],
        &[
            start(0..1),
            start(1..4),
            start(1..4),
            start(1..4),
            zero_width(4),
            start(4..6),
            zero_width(6),
        ],
    );
    let receiver = decoded("x", &[9], &[start(0..1)]);

    for len in [0, 1, 4, 5, 6] {
        let mut drained = original.clone();
        let prefix = drained.drain_prefix(len);
        assert_eq!(original.prefix(len), prefix, "{len}");

        let mut appended = receiver.clone();
        appended.append_prefix(&original, len);
        let mut expected = receiver.clone();
        expected.append(prefix);
        assert_eq!(appended, expected, "{len}");

        let mut discarded = original.clone();
        discarded.discard_prefix(len);
        assert_eq!(discarded, drained, "{len}");
    }
}

#[test]
fn decoded_text_drain_prefix_then_append_reconstructs_original() {
    // ASCII, a byte-fallback group, and mid and trailing zero-width tokens.
    let original = decoded(
        "a你b",
        &[1, 2, 3, 4, 5, 6, 7],
        &[
            start(0..1),
            start(1..4),
            start(1..4),
            start(1..4),
            zero_width(4),
            start(4..5),
            zero_width(5),
        ],
    );

    for len in [0, 1, 4, 5] {
        let mut rest = original.clone();
        let mut prefix = rest.drain_prefix(len);
        prefix.append(rest);
        assert_eq!(prefix, original, "split at byte {len}");
    }
}

#[test]
#[should_panic(expected = "not a char boundary")]
fn decoded_text_drain_prefix_panics_off_char_boundary() {
    let mut dt = decoded("a你", &[1, 2], &[start(0..1), start(1..4)]);

    let _ = dt.drain_prefix(2);
}

#[test]
fn decoder_holdback_and_drain_prefix_split_a_token_alike() {
    let mut decoder = PieceBackend.create_decode_stream(&[], false, 2);
    decoder.push_token(1).unwrap();
    let head = decoder.next_chunk().unwrap();
    let (tail, mut full) = decoder.flush(None).unwrap();

    assert_eq!(full.drain_prefix(head.text.len()), head);
    assert_eq!(Some(full), tail);
}

#[test]
fn take_ready_emits_zero_width_inside_a_split_group_once() {
    let mut buffer = AttributedTextBuffer::default();
    buffer.record_pending_token(1);
    buffer.record_zero_width_token(2);
    buffer.record_pending_token(3);
    buffer.append_visible_text("abcd");

    assert_eq!(
        buffer.take_ready(2),
        Some(decoded(
            "ab",
            &[1, 2, 3],
            &[start(0..2), zero_width(0), start(0..2)]
        ))
    );
    assert_eq!(
        buffer.take_ready(4),
        Some(decoded("cd", &[1, 3], &[cont(0..2), cont(0..2)]))
    );
    let (last_chunk, full) = buffer.finish();
    assert_eq!(last_chunk, None);
    assert_eq!(
        full,
        decoded(
            "abcd",
            &[1, 2, 3],
            &[start(0..4), zero_width(0), start(0..4)]
        )
    );
}

struct AttributionCase<'a> {
    tokenizer: &'a dyn Tokenizer,
    prompt_token_ids: Vec<u32>,
    token_ids: Vec<u32>,
    skip_special_tokens: bool,
    min_bytes_to_buffer: usize,
    truncate_output_to: Option<usize>,
    expected_chunks: Vec<DecodedText>,
    expected_full: DecodedText,
}

/// Merge the fragments of each token in `decoded` back into one span: a
/// continuation extends the last span of the same token it adjoins.
fn merge_fragments(decoded: &DecodedText) -> Vec<TokenAttribution> {
    let mut merged: Vec<TokenAttribution> = Vec::new();
    for attribution in &decoded.attributions {
        let TokenSpan::Continuation(range) = &attribution.span else {
            merged.push(attribution.clone());
            continue;
        };
        let continued = merged
            .iter_mut()
            .rev()
            .find_map(|earlier| match &mut earlier.span {
                TokenSpan::Start(earlier_range)
                    if earlier.token_id == attribution.token_id
                        && earlier_range.end == range.start =>
                {
                    Some(earlier_range)
                }
                _ => None,
            })
            .expect("a continuation follows its token's start");
        continued.end = range.end;
    }
    merged
}

fn run_attribution_case(case: AttributionCase<'_>) {
    let mut decoder = case.tokenizer.create_decode_stream(
        &case.prompt_token_ids,
        case.skip_special_tokens,
        case.min_bytes_to_buffer,
    );
    let mut chunks = Vec::new();

    for token_id in &case.token_ids {
        decoder.push_token(*token_id).unwrap();
        while let Some(chunk) = decoder.next_chunk() {
            chunks.push(chunk);
        }
    }
    let (remaining, full) = decoder.flush(case.truncate_output_to).unwrap();
    if let Some(remaining) = remaining {
        chunks.push(remaining);
    }

    assert_eq!(chunks, case.expected_chunks, "chunks");
    assert_eq!(full, case.expected_full, "full output");
    assert_eq!(
        full.token_count(),
        case.token_ids.len(),
        "one countable attribution per pushed token"
    );
    assert_eq!(
        full.attributions
            .iter()
            .map(|attribution| attribution.token_id)
            .collect::<Vec<_>>(),
        case.token_ids,
        "attribution preserves pushed token IDs"
    );

    let mut reconstructed = DecodedText::default();
    for chunk in &chunks {
        reconstructed.append(chunk.clone());
    }
    assert_eq!(
        reconstructed.text, full.text,
        "chunk text reconstructs full text"
    );
    assert_eq!(
        reconstructed.token_count(),
        full.token_count(),
        "chunks count each token once"
    );
    assert_eq!(
        merge_fragments(&reconstructed).as_slice(),
        full.attributions.as_slice(),
        "chunk attributions reconstruct full attributions"
    );
}

#[test]
fn attribution_ascii_tokens_have_one_span_each() {
    let tokenizer = TestTokenizer::new();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![b'o' as u32, b'k' as u32],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![
            decoded("o", &[b'o' as u32], &[start(0..1)]),
            decoded("k", &[b'k' as u32], &[start(0..1)]),
        ],
        expected_full: decoded(
            "ok",
            &[b'o' as u32, b'k' as u32],
            &[start(0..1), start(1..2)],
        ),
    });
}

#[test]
fn attribution_byte_fallback_tokens_share_one_span() {
    let tokenizer = TestTokenizer::new();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, 0xbd, 0xa0],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded(
            "你",
            &[0xe4, 0xbd, 0xa0],
            &[start(0..3), start(0..3), start(0..3)],
        )],
        expected_full: decoded(
            "你",
            &[0xe4, 0xbd, 0xa0],
            &[start(0..3), start(0..3), start(0..3)],
        ),
    });
}

#[test]
fn attribution_holdback_continues_token_in_next_chunk() {
    run_attribution_case(AttributionCase {
        tokenizer: &PieceBackend,
        prompt_token_ids: vec![],
        token_ids: vec![1],
        skip_special_tokens: false,
        min_bytes_to_buffer: 2,
        truncate_output_to: None,
        expected_chunks: vec![
            decoded("ab", &[1], &[start(0..2)]),
            decoded("cd", &[1], &[cont(0..2)]),
        ],
        expected_full: decoded("abcd", &[1], &[start(0..4)]),
    });
}

#[test]
fn attribution_filtered_special_token_is_zero_width_at_its_byte_boundary() {
    let tokenizer = tokenizer_with_special_token();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![b'a' as u32, SPECIAL_TOKEN_ID, b'b' as u32],
        skip_special_tokens: true,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![
            decoded("a", &[b'a' as u32], &[start(0..1)]),
            decoded("", &[SPECIAL_TOKEN_ID], &[zero_width(0)]),
            decoded("b", &[b'b' as u32], &[start(0..1)]),
        ],
        expected_full: decoded(
            "ab",
            &[b'a' as u32, SPECIAL_TOKEN_ID, b'b' as u32],
            &[start(0..1), zero_width(1), start(1..2)],
        ),
    });
}

#[test]
fn attribution_zero_width_preserves_order_inside_byte_fallback_group() {
    run_attribution_case(AttributionCase {
        tokenizer: &Utf8SpecialBackend,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, SPECIAL_TOKEN_ID, 0xbd, 0xa0],
        skip_special_tokens: true,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded(
            "你",
            &[0xe4, SPECIAL_TOKEN_ID, 0xbd, 0xa0],
            &[start(0..3), zero_width(0), start(0..3), start(0..3)],
        )],
        expected_full: decoded(
            "你",
            &[0xe4, SPECIAL_TOKEN_ID, 0xbd, 0xa0],
            &[start(0..3), zero_width(0), start(0..3), start(0..3)],
        ),
    });
}

#[test]
fn attribution_retained_special_token_has_visible_span() {
    run_attribution_case(AttributionCase {
        tokenizer: &Utf8SpecialBackend,
        prompt_token_ids: vec![],
        token_ids: vec![SPECIAL_TOKEN_ID],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded("<special>", &[SPECIAL_TOKEN_ID], &[start(0..9)])],
        expected_full: decoded("<special>", &[SPECIAL_TOKEN_ID], &[start(0..9)]),
    });
}

#[test]
fn attribution_empty_decode_resolves_to_zero_width_on_flush() {
    run_attribution_case(AttributionCase {
        tokenizer: &PieceBackend,
        prompt_token_ids: vec![],
        token_ids: vec![4],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded("", &[4], &[zero_width(0)])],
        expected_full: decoded("", &[4], &[zero_width(0)]),
    });
}

#[test]
fn attribution_incomplete_utf8_tokens_share_replacement_span_on_flush() {
    let tokenizer = TestTokenizer::new();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, 0xbd],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded("�", &[0xe4, 0xbd], &[start(0..3), start(0..3)])],
        expected_full: decoded("�", &[0xe4, 0xbd], &[start(0..3), start(0..3)]),
    });
}

#[test]
fn attribution_special_token_after_incomplete_utf8_spans_its_own_spelling() {
    // A stray incomplete byte followed by a special token: the joint decode is
    // exactly `decode([0xe4]) ++ decode([special])`, so the special token owns
    // its own spelling instead of sharing the group's span.
    let tokenizer = tokenizer_with_special_token();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, SPECIAL_TOKEN_ID],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded(
            "�<special>",
            &[0xe4, SPECIAL_TOKEN_ID],
            &[start(0..3), start(3..12)],
        )],
        expected_full: decoded(
            "�<special>",
            &[0xe4, SPECIAL_TOKEN_ID],
            &[start(0..3), start(3..12)],
        ),
    });
}

#[test]
fn attribution_ascii_token_after_incomplete_utf8_spans_its_own_byte() {
    // Same rule for an ordinary token: the split is decided by the non-merge
    // equality, not by the token being special.
    let tokenizer = TestTokenizer::new();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, b'a' as u32],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded(
            "�a",
            &[0xe4, b'a' as u32],
            &[start(0..3), start(3..4)],
        )],
        expected_full: decoded("�a", &[0xe4, b'a' as u32], &[start(0..3), start(3..4)]),
    });
}

#[test]
fn attribution_byte_fallback_completion_keeps_shared_span_before_special_token() {
    // The completing byte merges with the pending group (no split); the special
    // token that follows a complete character is an ordinary independent token.
    let tokenizer = tokenizer_with_special_token();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, 0xbd, 0xa0, SPECIAL_TOKEN_ID],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![
            decoded(
                "你",
                &[0xe4, 0xbd, 0xa0],
                &[start(0..3), start(0..3), start(0..3)],
            ),
            decoded("<special>", &[SPECIAL_TOKEN_ID], &[start(0..9)]),
        ],
        expected_full: decoded(
            "你<special>",
            &[0xe4, 0xbd, 0xa0, SPECIAL_TOKEN_ID],
            &[start(0..3), start(0..3), start(0..3), start(3..12)],
        ),
    });
}

#[test]
fn attribution_filtered_special_between_incomplete_utf8_and_independent_token() {
    // A skipped special token sits between the pending byte and the independent
    // token; it stays zero-width in generation order and the split still applies.
    let tokenizer = tokenizer_with_special_token();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, SPECIAL_TOKEN_ID, b'a' as u32],
        skip_special_tokens: true,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded(
            "�a",
            &[0xe4, SPECIAL_TOKEN_ID, b'a' as u32],
            &[start(0..3), zero_width(0), start(3..4)],
        )],
        expected_full: decoded(
            "�a",
            &[0xe4, SPECIAL_TOKEN_ID, b'a' as u32],
            &[start(0..3), zero_width(0), start(3..4)],
        ),
    });
}

#[test]
fn attribution_truncation_converts_fully_removed_token_to_zero_width() {
    run_attribution_case(AttributionCase {
        tokenizer: &PieceBackend,
        prompt_token_ids: vec![],
        token_ids: vec![2, 3],
        skip_special_tokens: false,
        min_bytes_to_buffer: 32,
        truncate_output_to: Some(2),
        expected_chunks: vec![decoded("ab", &[2, 3], &[start(0..2), zero_width(2)])],
        expected_full: decoded("ab", &[2, 3], &[start(0..2), zero_width(2)]),
    });
}

#[test]
fn attribution_truncation_inside_token_clips_its_span() {
    run_attribution_case(AttributionCase {
        tokenizer: &PieceBackend,
        prompt_token_ids: vec![],
        token_ids: vec![1],
        skip_special_tokens: false,
        min_bytes_to_buffer: 32,
        truncate_output_to: Some(2),
        expected_chunks: vec![decoded("ab", &[1], &[start(0..2)])],
        expected_full: decoded("ab", &[1], &[start(0..2)]),
    });
}

#[test]
fn attribution_excludes_prompt_context() {
    let tokenizer = TestTokenizer::new();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![b'H' as u32, b'i' as u32],
        token_ids: vec![b'!' as u32],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded("!", &[b'!' as u32], &[start(0..1)])],
        expected_full: decoded("!", &[b'!' as u32], &[start(0..1)]),
    });
}
