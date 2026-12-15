// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::any::Any;
use std::fmt;
use std::mem::take;
use std::ops::Range;
use std::sync::Arc;

use smallvec::SmallVec;

/// Where one generated token contributes to a piece of decoded text.
///
/// Ranges are half-open byte ranges local to the piece. Several tokens that
/// decode jointly into one character share a range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenSpan {
    /// The token's bytes in this piece, starting with its first byte.
    Start(Range<u32>),
    /// Later bytes of a token whose first byte lies in an earlier piece.
    Continuation(Range<u32>),
    /// The token produced no visible bytes here; it sits at this offset.
    ZeroWidth(u32),
}

impl TokenSpan {
    /// Whether this record counts its token: exactly one record of every
    /// generated token is a `Start` or `ZeroWidth`, however its text is split.
    pub fn is_countable(&self) -> bool {
        !matches!(self, Self::Continuation(_))
    }

    /// Return the span shifted by `delta` bytes.
    #[must_use]
    pub(super) fn offset_by(self, delta: i64) -> Self {
        let delta = i32::try_from(delta).expect("token span byte offset out of range");
        let shift = |offset: u32| {
            offset.checked_add_signed(delta).expect("token span byte offset out of range")
        };
        match self {
            Self::Start(range) => Self::Start(shift(range.start)..shift(range.end)),
            Self::Continuation(range) => Self::Continuation(shift(range.start)..shift(range.end)),
            Self::ZeroWidth(offset) => Self::ZeroWidth(shift(offset)),
        }
    }

    /// Split the span at byte `len` into the part before and the part from
    /// `len` on, rebased to start at 0. A visible span keeps its kind on the
    /// side that holds its first byte; the other side is a continuation. A
    /// zero-width span at `len` stays before the split.
    fn split_at(self, len: u32) -> (Option<Self>, Option<Self>) {
        let (range, start) = match self {
            Self::Start(range) => (range, true),
            Self::Continuation(range) => (range, false),
            Self::ZeroWidth(offset) if offset <= len => {
                return (Some(Self::ZeroWidth(offset)), None);
            }
            Self::ZeroWidth(offset) => return (None, Some(Self::ZeroWidth(offset - len))),
        };
        let visible = |range: Range<u32>, start: bool| match start {
            true => Self::Start(range),
            false => Self::Continuation(range),
        };
        let before = (range.start < len).then(|| visible(range.start..range.end.min(len), start));
        let after = (range.end > len).then(|| {
            visible(
                range.start.max(len) - len..range.end - len,
                start && range.start >= len,
            )
        });
        (before, after)
    }
}

/// Shared handle to the sampling record of one generated token occurrence.
///
/// Opaque to the decoder and the parsers, which only carry it along with the
/// token's fragments: the record stays alive while a piece that can still
/// report it does. Two handles are equal when they share the record.
///
/// The record sits behind one more box so the handle is a thin pointer: every
/// attribution carries the field, sampled or not.
#[derive(Clone)]
pub struct TokenSample(Arc<Box<dyn Any + Send + Sync>>);

impl TokenSample {
    /// Share `record` as the sample of one token occurrence.
    pub fn new<T: Any + Send + Sync>(record: Arc<T>) -> Self {
        Self(Arc::new(Box::new(record)))
    }

    /// Return the record, if it is a `T`.
    pub fn downcast<T: Any + Send + Sync>(&self) -> Option<Arc<T>> {
        self.0.downcast_ref::<Arc<T>>().cloned()
    }
}

impl fmt::Debug for TokenSample {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TokenSample")
    }
}

impl PartialEq for TokenSample {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for TokenSample {}

/// One generated token and where it contributes to decoded text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenAttribution {
    /// Token ID passed to [`super::IncrementalDecoder::push_token`].
    pub token_id: u32,
    /// Where the token contributes to the decoded text.
    pub span: TokenSpan,
    /// The sampling record of this token occurrence, shared by all its
    /// fragments, when a consumer attached one. The decoder attaches none.
    pub sample: Option<TokenSample>,
}

/// Decoded text and the generated tokens attributed to it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecodedText {
    /// Decoded UTF-8 text.
    pub text: String,
    /// One entry per generated token contributing to this piece, in
    /// generation order.
    ///
    /// Spans are local to `text`. A zero-width offset may equal `text.len()`.
    /// Four inline records cover one complete UTF-8 byte-fallback sequence.
    pub attributions: SmallVec<[TokenAttribution; 4]>,
}

impl DecodedText {
    /// Create decoded text without token attribution records. Mostly for testing purposes.
    pub fn unattributed(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            attributions: SmallVec::new(),
        }
    }

    /// Return true when both the text and the attributions are empty.
    pub fn is_empty(&self) -> bool {
        self.text.is_empty() && self.attributions.is_empty()
    }

    /// Return the number of generated tokens attributed to this piece: tokens
    /// whose first byte lies here or that are zero-width here. Pieces split
    /// from one decoded text count each token exactly once.
    pub fn token_count(&self) -> usize {
        self.attributions
            .iter()
            .filter(|attribution| attribution.span.is_countable())
            .count()
    }

    /// Take the decoded text and attributions, leaving `self` empty.
    pub fn take(&mut self) -> Self {
        take(self)
    }

    /// Clear the text and attributions, keeping the allocations.
    pub fn clear(&mut self) {
        self.text.clear();
        self.attributions.clear();
    }

    /// Split off and return the prefix `[0, len)`; the suffix stays in `self`,
    /// with its spans rebased by `-len`.
    ///
    /// A token straddling the split contributes to both sides: the side holding
    /// its first byte keeps its kind, and the other side gets a
    /// [`TokenSpan::Continuation`], so exactly one side counts the token. A
    /// zero-width token moves to the prefix when its offset is `<= len`,
    /// matching the `take_ready` cutoff rule and letting
    /// `drain_prefix(text.len())` take trailing zero-width tokens. Relative
    /// order is preserved on both sides.
    ///
    /// Panics if `len` is not a char boundary.
    #[must_use]
    pub fn drain_prefix(&mut self, len: usize) -> DecodedText {
        // Every record lies before the end of the text.
        if len == self.text.len() {
            return self.take();
        }
        let text = self.text[..len].to_owned();
        self.text.drain(..len);
        let len = offset_as_u32(len);

        let mut prefix = DecodedText {
            text,
            attributions: SmallVec::new(),
        };
        for TokenAttribution {
            token_id,
            span,
            mut sample,
        } in take(&mut self.attributions)
        {
            let (before, after) = span.split_at(len);
            if let Some(span) = before {
                let sample = match after {
                    Some(_) => sample.clone(),
                    None => sample.take(),
                };
                prefix.attributions.push(TokenAttribution {
                    token_id,
                    span,
                    sample,
                });
            }
            if let Some(span) = after {
                self.attributions.push(TokenAttribution {
                    token_id,
                    span,
                    sample,
                });
            }
        }
        prefix
    }

    /// Drop the prefix `[0, len)`, leaving the suffix as
    /// [`Self::drain_prefix`] would.
    pub fn discard_prefix(&mut self, len: usize) {
        if len == self.text.len() {
            self.clear();
            return;
        }
        self.text.drain(..len);
        let len = offset_as_u32(len);
        self.attributions.retain(
            |attribution| match attribution.span.clone().split_at(len).1 {
                Some(span) => {
                    attribution.span = span;
                    true
                }
                None => false,
            },
        );
    }

    /// Return a copy of the prefix `[0, len)` as [`Self::drain_prefix`] would
    /// split it, leaving `self` unchanged.
    #[must_use]
    pub fn prefix(&self, len: usize) -> DecodedText {
        let mut prefix = DecodedText::default();
        prefix.append_prefix(self, len);
        prefix
    }

    /// Append a copy of the prefix `[0, len)` of `source` as
    /// [`Self::drain_prefix`] would split it, rebasing its spans.
    pub fn append_prefix(&mut self, source: &DecodedText, len: usize) {
        let byte_offset = offset_as_u32(self.text.len());
        let _combined_len =
            byte_offset.checked_add(offset_as_u32(len)).expect("decoded text exceeds 4 GiB");
        self.text.push_str(&source.text[..len]);
        let len = offset_as_u32(len);
        self.attributions.extend(source.attributions.iter().filter_map(|attribution| {
            let (before, _) = attribution.span.clone().split_at(len);
            before.map(|span| TokenAttribution {
                token_id: attribution.token_id,
                span: span.offset_by(i64::from(byte_offset)),
                sample: attribution.sample.clone(),
            })
        }));
    }

    /// Append another decoded fragment, rebasing its spans.
    pub fn append(&mut self, other: Self) {
        if self.is_empty() {
            *self = other;
            return;
        }

        let byte_offset = offset_as_u32(self.text.len());
        let other_len = offset_as_u32(other.text.len());
        let _combined_len = byte_offset.checked_add(other_len).expect("decoded text exceeds 4 GiB");

        self.text.push_str(&other.text);
        self.attributions.extend(other.attributions.into_iter().map(|attribution| {
            TokenAttribution {
                span: attribution.span.offset_by(i64::from(byte_offset)),
                ..attribution
            }
        }));
    }
}

#[derive(Debug)]
struct PendingAttribution {
    token_id: u32,
    /// Span in the cumulative text, `None` until the token's text is known.
    span: Option<TokenSpan>,
    /// Whether the last fragment of the token has been emitted.
    emitted: bool,
}

/// Cumulative decoded text plus the attribution state needed to emit local
/// chunks.
#[derive(Default)]
pub(super) struct AttributedTextBuffer {
    text: String,
    emitted_byte_offset: usize,
    attributions: Vec<PendingAttribution>,
    /// Number of leading attributions that are fully emitted.
    emitted_attribution_count: usize,
    pending_start: Option<usize>,
}

impl AttributedTextBuffer {
    /// Return all decoded text accumulated so far.
    pub(super) fn text(&self) -> &str {
        &self.text
    }

    /// Return the decoded text length in bytes.
    pub(super) fn len(&self) -> usize {
        self.text.len()
    }

    /// Record a token awaiting visible decoded output.
    pub(super) fn record_pending_token(&mut self, token_id: u32) {
        self.pending_start.get_or_insert(self.attributions.len());
        self.attributions.push(PendingAttribution {
            token_id,
            span: None,
            emitted: false,
        });
    }

    /// Record a token that produced no visible decoded output.
    pub(super) fn record_zero_width_token(&mut self, token_id: u32) {
        self.attributions.push(PendingAttribution {
            token_id,
            span: Some(TokenSpan::ZeroWidth(offset_as_u32(self.text.len()))),
            emitted: false,
        });
    }

    /// Append visible text and attribute it to the pending tokens, which
    /// produced it jointly.
    pub(super) fn append_visible_text(&mut self, text: &str) {
        let start = offset_as_u32(self.text.len());
        self.text.push_str(text);
        let end = offset_as_u32(self.text.len());
        if let Some(pending_start) = self.pending_start.take() {
            for attribution in &mut self.attributions[pending_start..] {
                attribution.span.get_or_insert(TokenSpan::Start(start..end));
            }
        }
    }

    /// Resolve remaining pending tokens at the current text boundary.
    pub(super) fn resolve_pending_zero_width(&mut self) {
        let Some(pending_start) = self.pending_start.take() else {
            return;
        };
        let byte_offset = offset_as_u32(self.text.len());
        for attribution in &mut self.attributions[pending_start..] {
            attribution.span.get_or_insert(TokenSpan::ZeroWidth(byte_offset));
        }
    }

    /// Truncate text, clipping spans to the new end and turning tokens left
    /// without visible bytes into zero-width records there.
    pub(super) fn truncate(&mut self, byte_offset: usize) {
        self.text.truncate(byte_offset);
        let end = offset_as_u32(byte_offset);
        for attribution in &mut self.attributions {
            let Some(span) = &mut attribution.span else {
                continue;
            };
            match span {
                TokenSpan::Start(range) | TokenSpan::Continuation(range) if range.start >= end => {
                    *span = TokenSpan::ZeroWidth(end);
                }
                TokenSpan::Start(range) | TokenSpan::Continuation(range) => {
                    range.end = range.end.min(end);
                }
                TokenSpan::ZeroWidth(offset) => *offset = (*offset).min(end),
            }
        }
    }

    /// Emit decoded text and attributions ready through `cutoff`.
    ///
    /// A token whose text extends past `cutoff` is emitted up to `cutoff`, and
    /// its later bytes follow in the next chunks as continuations.
    pub(super) fn take_ready(&mut self, cutoff: usize) -> Option<DecodedText> {
        let chunk_start = offset_as_u32(self.emitted_byte_offset);
        let cutoff_u32 = offset_as_u32(cutoff);
        let mut attributions = SmallVec::new();

        for attribution in &mut self.attributions[self.emitted_attribution_count..] {
            if attribution.emitted {
                continue;
            }
            // Spans are ordered by their start, so nothing later is ready either.
            let span = match &attribution.span {
                None => break,
                Some(TokenSpan::ZeroWidth(offset)) if *offset > cutoff_u32 => break,
                Some(TokenSpan::ZeroWidth(offset)) => {
                    attribution.emitted = true;
                    TokenSpan::ZeroWidth(offset - chunk_start)
                }
                Some(TokenSpan::Start(range) | TokenSpan::Continuation(range))
                    if range.start >= cutoff_u32 =>
                {
                    break;
                }
                Some(TokenSpan::Start(range) | TokenSpan::Continuation(range)) => {
                    attribution.emitted = range.end <= cutoff_u32;
                    let new_bytes = range.start.max(chunk_start)..range.end.min(cutoff_u32);
                    // A partly emitted token with no new bytes before `cutoff`.
                    if new_bytes.is_empty() {
                        continue;
                    }
                    let local = new_bytes.start - chunk_start..new_bytes.end - chunk_start;
                    match range.start >= chunk_start {
                        true => TokenSpan::Start(local),
                        false => TokenSpan::Continuation(local),
                    }
                }
            };
            attributions.push(TokenAttribution {
                token_id: attribution.token_id,
                span,
                sample: None,
            });
        }

        if cutoff == self.emitted_byte_offset && attributions.is_empty() {
            return None;
        }
        while self
            .attributions
            .get(self.emitted_attribution_count)
            .is_some_and(|attribution| attribution.emitted)
        {
            self.emitted_attribution_count += 1;
        }

        let text = self.text[self.emitted_byte_offset..cutoff].to_string();
        self.emitted_byte_offset = cutoff;
        Some(DecodedText { text, attributions })
    }

    /// Emit the final chunk and take the complete decoded output.
    pub(super) fn finish(&mut self) -> (Option<DecodedText>, DecodedText) {
        let last_chunk = self.take_ready(self.text.len());
        let attributions = take(&mut self.attributions)
            .into_iter()
            .map(|attribution| TokenAttribution {
                token_id: attribution.token_id,
                span: attribution.span.expect("finish requires every attribution to be resolved"),
                sample: None,
            })
            .collect();
        let full = DecodedText {
            text: take(&mut self.text),
            attributions,
        };
        self.emitted_byte_offset = 0;
        self.emitted_attribution_count = 0;
        self.pending_start = None;
        (last_chunk, full)
    }
}

fn offset_as_u32(offset: usize) -> u32 {
    u32::try_from(offset).expect("decoded text exceeds 4 GiB")
}

#[cfg(test)]
mod tests;
