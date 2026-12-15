// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::{Arc, Weak};

use vllm_parser::reasoning::{Qwen3ReasoningParser, ReasoningParserContext};
use vllm_parser::tool::test_utils::test_tools;
use vllm_parser::tool::{Qwen3JsonToolParser, ToolParserContext};
use vllm_parser::unified::{
    CombinedParser, UnifiedParser, UnifiedParserEvent, UnifiedParserOutput,
};
use vllm_text::output::{DecodedPositionLogprobs, DecodedText, DecodedTokenLogprob};
use vllm_tokenizer::DynTokenizer;
use vllm_tokenizer::test_utils::TestTokenizer;

use super::{SampleAttacher, SampleRecord, claim_logprobs};
use crate::event::AssistantBlockKind;

const HELLO_ID: u32 = 300;
const SPECIAL_ID: u32 = 301;
const THINK_ID: u32 = 302;
const THINK_END_ID: u32 = 303;

fn tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_regular_token(" Hello", HELLO_ID)
        .with_special_token("<special>", SPECIAL_ID)
        .with_regular_token("<think>", THINK_ID)
        .with_regular_token("</think>", THINK_END_ID)
}

/// A sampled row whose logprob identifies it in assertions.
fn row(token_id: u32, logprob: f32) -> DecodedPositionLogprobs {
    DecodedPositionLogprobs {
        entries: vec![DecodedTokenLogprob {
            token_id,
            token: String::new(),
            logprob,
            rank: 1,
        }],
    }
}

/// The logprobs identifying the rows `kind` claims from `piece`.
fn claimed(piece: &DecodedText, kind: AssistantBlockKind) -> Vec<f32> {
    claim_logprobs(piece, kind).iter().map(|row| row.entries[0].logprob).collect()
}

/// Push `token_ids` through a decoder holding back `holdback` bytes, one
/// update per token, and return the released pieces.
fn decode_updates(
    tokenizer: &dyn vllm_tokenizer::Tokenizer,
    token_ids: &[u32],
    skip_special_tokens: bool,
    holdback: usize,
) -> Vec<DecodedText> {
    let mut decoder = tokenizer.create_decode_stream(&[], skip_special_tokens, holdback);
    let mut pieces = Vec::new();
    for &token_id in token_ids {
        decoder.push_token(token_id).unwrap();
        pieces.extend(decoder.next_chunk());
    }
    pieces.extend(decoder.flush(None).unwrap().0);
    pieces
}

#[test]
fn split_token_shares_one_sample_and_reports_once() {
    let tokenizer = tokenizer();
    let mut pieces = decode_updates(&tokenizer, &[HELLO_ID], false, 3);
    assert_eq!(pieces.len(), 2, "the holdback splits the token");
    let mut attacher = SampleAttacher::default();
    attacher.push_rows(vec![row(HELLO_ID, -0.5)]);
    for piece in &mut pieces {
        attacher.attach(piece);
    }
    let [head, tail] = &pieces[..] else {
        unreachable!()
    };
    assert!(head.attributions[0].sample.is_some());
    assert_eq!(head.attributions[0].sample, tail.attributions[0].sample);

    assert_eq!(claimed(head, AssistantBlockKind::Text), [-0.5]);
    assert_eq!(claimed(tail, AssistantBlockKind::Text), [] as [f32; 0]);
}

#[test]
fn continuation_reports_a_token_whose_start_was_dropped() {
    let tokenizer = tokenizer();
    let mut pieces = decode_updates(&tokenizer, &[HELLO_ID], false, 0);
    let mut attacher = SampleAttacher::default();
    attacher.push_rows(vec![row(HELLO_ID, -0.5)]);
    attacher.attach(&mut pieces[0]);
    // A parser strips the leading space of `" Hello"`.
    let mut hello = pieces.remove(0);
    let space = hello.drain_prefix(1);
    drop(space);

    assert_eq!(hello.text, "Hello");
    assert_eq!(claimed(&hello, AssistantBlockKind::Text), [-0.5]);
}

#[test]
fn rows_follow_released_tokens_in_generation_order() {
    let tokenizer = tokenizer();
    // A filtered special token is zero-width, and the suppressed stop token is
    // sampled but never decoded.
    let mut pieces = decode_updates(&tokenizer, &[b'a' as u32, SPECIAL_ID, b'b' as u32], true, 0);
    let mut attacher = SampleAttacher::default();
    attacher.push_rows(vec![
        row(b'a' as u32, -0.1),
        row(SPECIAL_ID, -0.2),
        row(b'b' as u32, -0.3),
        row(SPECIAL_ID, -0.4),
    ]);
    for piece in &mut pieces {
        attacher.attach(piece);
    }

    let text = pieces.iter().map(|piece| piece.text.as_str()).collect::<String>();
    assert_eq!(text, "ab");
    let rows = pieces
        .iter()
        .flat_map(|piece| claimed(piece, AssistantBlockKind::Text))
        .collect::<Vec<_>>();
    assert_eq!(rows, [-0.1, -0.3]);
    assert_eq!(
        attacher.pending.len(),
        1,
        "the stop token's row stays unreleased"
    );
}

#[test]
fn each_kind_reports_an_occurrence_once() {
    let tokenizer = tokenizer();
    // The same token ID sampled twice is two occurrences with their own rows.
    let token_ids = [b'Y' as u32, b'Y' as u32];
    let mut piece = DecodedText::default();
    for chunk in decode_updates(&tokenizer, &token_ids, false, 0) {
        piece.append(chunk);
    }
    let mut attacher = SampleAttacher::default();
    attacher.push_rows(vec![row(b'Y' as u32, -0.1), row(b'Y' as u32, -0.2)]);
    attacher.attach(&mut piece);

    assert_eq!(claimed(&piece, AssistantBlockKind::Text), [-0.1, -0.2]);
    assert_eq!(claimed(&piece, AssistantBlockKind::Text), [] as [f32; 0]);
    // Replayed as the other kind, the occurrences report again there.
    assert_eq!(claimed(&piece, AssistantBlockKind::Reasoning), [-0.1, -0.2]);
}

/// Live rows during a long reasoning trace and a long tool call stay bounded
/// by the text the decoder and the parser still hold, not by the output.
#[test]
fn live_rows_stay_bounded_by_pending_text() {
    let tokenizer: DynTokenizer = Arc::new(tokenizer());
    let reasoning = Qwen3ReasoningParser::create(ReasoningParserContext {
        tokenizer: tokenizer.clone(),
    })
    .unwrap();
    let tool = Qwen3JsonToolParser::create(ToolParserContext {
        tools: &test_tools(),
        tokenizer: tokenizer.clone(),
    })
    .unwrap();
    let mut parser = CombinedParser::new(Some(reasoning), Some(tool));
    parser.initialize(&[THINK_ID]).unwrap();

    let long = "x".repeat(2000);
    let mut token_ids = tokenizer.encode(&long, false).unwrap();
    token_ids.push(THINK_END_ID);
    let call = format!(
        "\n<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"{long}\"}}}}\n</tool_call>"
    );
    token_ids.extend(tokenizer.encode(&format!("Answer.{call}"), false).unwrap());

    let mut decoder = tokenizer.create_decode_stream(&[THINK_ID], false, 0);
    let mut attacher = SampleAttacher::default();
    let mut records: Vec<Weak<SampleRecord>> = Vec::new();
    let mut answer_rows = 0;
    let mut max_live = 0;
    for (position, &token_id) in token_ids.iter().enumerate() {
        decoder.push_token(token_id).unwrap();
        attacher.push_rows(vec![row(token_id, -(position as f32))]);
        let Some(mut piece) = decoder.next_chunk() else {
            continue;
        };
        attacher.attach(&mut piece);
        records.extend(piece.attributions.iter().filter_map(|attribution| {
            Some(Arc::downgrade(
                &attribution.sample.as_ref()?.downcast::<SampleRecord>()?,
            ))
        }));
        let mut output = UnifiedParserOutput::default();
        parser.parse_into(piece, &mut output).unwrap();
        // The output layer reports the rows and drops them.
        for event in output.events {
            match event {
                UnifiedParserEvent::Text(piece) => {
                    answer_rows += claim_logprobs(&piece, AssistantBlockKind::Text).len();
                }
                UnifiedParserEvent::Reasoning(piece) => {
                    claim_logprobs(&piece, AssistantBlockKind::Reasoning);
                }
                UnifiedParserEvent::ToolCall(_) => {}
            }
        }
        let live = records.iter().filter(|record| record.strong_count() > 0).count();
        max_live = max_live.max(live + attacher.pending.len());
    }
    parser.finish().unwrap();

    assert_eq!(answer_rows, "Answer.".len());
    // At most the tool-call header the parser buffers until it is complete, of
    // over 4000 sampled tokens.
    let header = "\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ";
    assert!(max_live <= header.len(), "{max_live} rows live at once");
    drop((attacher, parser));
    assert_eq!(
        records.iter().filter(|record| record.strong_count() > 0).count(),
        0
    );
}
