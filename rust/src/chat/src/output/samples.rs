// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Sampled logprobs of generated tokens, carried to the text deltas the tokens
//! produced.
//!
//! The engine reports a token's logprobs on the sampling clock, while its text
//! may be released by the decoder updates later and held again by the parser.
//! Each sampled row is attached to the decoded pieces of its token before they
//! are parsed, so the row travels with the text through buffering, recovery and
//! replay, and is released once no piece can report it.

use std::collections::VecDeque;
use std::fmt;
use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use vllm_text::output::{DecodedPositionLogprobs, DecodedText, TokenSample, TokenSpan};

use crate::event::AssistantBlockKind;

/// The sampled row of one generated token occurrence, shared by its pieces.
struct SampleRecord {
    row: DecodedPositionLogprobs,
    /// Whether a text delta and a reasoning delta already reported the row.
    reported: [AtomicBool; 2],
}

/// The sampled logprobs row of one generated token: the sampled token first,
/// then the ranked candidates.
#[derive(Clone)]
pub struct SampledLogprobs(Arc<SampleRecord>);

impl Deref for SampledLogprobs {
    type Target = DecodedPositionLogprobs;

    fn deref(&self) -> &Self::Target {
        &self.0.row
    }
}

impl fmt::Debug for SampledLogprobs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.row.fmt(f)
    }
}

impl PartialEq for SampledLogprobs {
    fn eq(&self, other: &Self) -> bool {
        self.0.row == other.0.row
    }
}

/// Attaches sampled rows to the decoded pieces of their tokens.
///
/// The decoder releases every generated token, in generation order, as exactly
/// one `Start` or `ZeroWidth` record, and the later bytes of a token it holds
/// back as `Continuation` records at the beginning of the next piece. So the
/// next countable record takes the oldest unreleased row, and a continuation
/// takes the row of its token at the end of the previous piece. The row of a
/// token that never reaches the text, such as a suppressed stop token, stays
/// on the sampling clock only.
#[derive(Default)]
pub(crate) struct SampleAttacher {
    /// Rows of sampled tokens the decoder has not started to release.
    pending: VecDeque<TokenSample>,
    /// Rows of the tokens the last piece ended inside, which may continue.
    open: Vec<(u32, TokenSample)>,
}

impl SampleAttacher {
    /// Queue the rows of one update's sampled tokens, in generation order.
    pub(crate) fn push_rows(&mut self, rows: Vec<DecodedPositionLogprobs>) {
        self.pending.extend(rows.into_iter().map(|row| {
            TokenSample::new(Arc::new(SampleRecord {
                row,
                reported: Default::default(),
            }))
        }));
    }

    /// Attach to every visible fragment in `piece`, released by the decoder,
    /// the row of its token occurrence.
    pub(crate) fn attach(&mut self, piece: &mut DecodedText) {
        let end = piece.text.len() as u32;
        let mut open = Vec::new();
        for attribution in &mut piece.attributions {
            attribution.sample = match &attribution.span {
                TokenSpan::Start(_) => self.pending.pop_front(),
                // A token without visible text has no score to report.
                TokenSpan::ZeroWidth(_) => {
                    self.pending.pop_front();
                    None
                }
                TokenSpan::Continuation(_) => self
                    .open
                    .iter()
                    .position(|(token_id, _)| *token_id == attribution.token_id)
                    .map(|index| self.open.remove(index).1),
            };
            if let TokenSpan::Start(range) | TokenSpan::Continuation(range) = &attribution.span
                && range.end == end
                && let Some(sample) = &attribution.sample
            {
                open.push((attribution.token_id, sample.clone()));
            }
        }
        if !piece.text.is_empty() {
            self.open = open;
        }
    }
}

/// Claim for a delta of `kind` the rows of the tokens visible in `piece` that
/// no earlier delta of that kind reported, in generation order.
///
/// Each kind reports a token occurrence once, on its first visible
/// contribution, independently of the other kind.
pub(crate) fn claim_logprobs(
    piece: &DecodedText,
    kind: AssistantBlockKind,
) -> Vec<SampledLogprobs> {
    let kind = match kind {
        AssistantBlockKind::Text => 0,
        AssistantBlockKind::Reasoning => 1,
        AssistantBlockKind::ToolCall => return Vec::new(),
    };
    piece
        .attributions
        .iter()
        .filter(|attribution| !matches!(attribution.span, TokenSpan::ZeroWidth(_)))
        .filter_map(|attribution| attribution.sample.as_ref()?.downcast::<SampleRecord>())
        .filter(|record| !record.reported[kind].swap(true, Ordering::Relaxed))
        .map(SampledLogprobs)
        .collect()
}

#[cfg(test)]
mod tests;
