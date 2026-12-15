// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Adapts decoded text updates into parsed assistant deltas.
//!
//! This stage sits between low-level token decoding and final block assembly.
//! It drives one unified parser that may emit normal text, reasoning text, or
//! tool-call deltas, then normalizes those parser events into internal
//! assistant events.

use asynk_strim_attr::{TryYielder, try_stream};
use futures::{StreamExt as _, pin_mut};
use thiserror_ext::AsReport;
use tracing::warn;
use vllm_parser::unified::{UnifiedParser, UnifiedParserEvent, UnifiedParserOutput};
use vllm_text::output::{DecodedText, DecodedTextEvent, SampledDelta};

use crate::Result;
use crate::error::Error;
use crate::event::{AssistantBlockKind, ChatTokenUsage};
use crate::output::samples::{SampleAttacher, claim_logprobs};
use crate::output::{AssistantEvent, DecodedTextEventStream, generate_tool_call_id};

/// Per-stream unified parsing state.
struct UnifiedParserState {
    /// Parser for the current request stream.
    parser: Box<dyn UnifiedParser>,
    /// Whether unified parsing has already failed for this stream.
    parser_failed: bool,
    /// The parser-local index of the currently open tool call, if any.
    ///
    /// Supported parsers currently emit at most one active tool call at a time.
    /// Change this to an indexed map if a model needs interleaved calls later.
    open_call_index: Option<usize>,
    /// Running count of tokens attributed to reasoning. Kept solely to
    /// produce the final count on `Done`; per-delta counts are carried by
    /// each `TextDelta` event itself.
    reasoning_tokens: usize,
}

impl UnifiedParserState {
    /// Create one fresh unified parsing state for a new streamed response.
    fn new(parser: Box<dyn UnifiedParser>) -> Self {
        Self {
            parser,
            parser_failed: false,
            open_call_index: None,
            reasoning_tokens: 0,
        }
    }

    /// Convert one decoded text delta into zero or more parsed assistant events.
    fn process_delta(&mut self, delta: DecodedText) -> Result<Vec<AssistantEvent>> {
        if self.parser_failed {
            self.open_call_index = None;
            let mut events = Vec::new();
            push_piece_delta(&mut events, AssistantBlockKind::Text, delta);
            return Ok(events);
        }

        // The parser consumes the delta; keep it for the fallback path that
        // re-emits it as plain text.
        let fallback = delta.clone();
        let mut output = UnifiedParserOutput::default();
        match self.parser.parse_into(delta, &mut output) {
            Ok(()) => {
                let mut events = Vec::new();
                self.process_parser_output(output, &mut events)?;
                Ok(events)
            }
            Err(error) => {
                warn!(
                    error = %error.as_report(),
                    "unified parser failed; falling back to plain text deltas"
                );
                self.parser_failed = true;

                let mut events = Vec::new();
                self.process_parser_output(output, &mut events)?;
                self.open_call_index = None;

                let recovered = self.parser.reset();
                if recovered.text.is_empty() && events.is_empty() {
                    push_piece_delta(&mut events, AssistantBlockKind::Text, fallback);
                } else {
                    push_piece_delta(&mut events, AssistantBlockKind::Text, recovered);
                }
                Ok(events)
            }
        }
    }

    /// Flush parser state at end-of-stream and close any remaining open calls.
    fn finish(&mut self) -> Result<Vec<AssistantEvent>> {
        let mut events = Vec::new();

        if self.parser_failed {
            return Ok(events);
        }

        match self.parser.finish() {
            Ok(output) => self.process_parser_output(output, &mut events)?,
            // The output stopped inside a tool call (`max_tokens`, a stop
            // string): drop the unfinished markup like Python's parser engine
            // instead of returning it as text. Earlier events stand.
            Err(error) if error.is_incomplete_tool_call() => {
                self.open_call_index = None;
                let _ = self.parser.reset();
            }
            Err(error) => {
                warn!(
                    error = %error.as_report(),
                    "unified parser finish failed; closing open parser state"
                );
                self.parser_failed = true;
                self.open_call_index = None;
                let recovered = self.parser.reset();
                push_piece_delta(&mut events, AssistantBlockKind::Text, recovered);
            }
        }

        Ok(events)
    }

    /// Apply one parsed unified output to the current stream state.
    fn process_parser_output(
        &mut self,
        output: UnifiedParserOutput,
        events: &mut Vec<AssistantEvent>,
    ) -> Result<()> {
        for event in output.events {
            match event {
                UnifiedParserEvent::Text(piece) => {
                    self.open_call_index = None;
                    push_piece_delta(events, AssistantBlockKind::Text, piece);
                }
                UnifiedParserEvent::Reasoning(piece) => {
                    self.open_call_index = None;
                    // By construction this counts exactly the tokens emitted to
                    // the client as reasoning, so the parser-failure fallback
                    // needs no special handling.
                    self.reasoning_tokens += piece.token_count();
                    push_piece_delta(events, AssistantBlockKind::Reasoning, piece);
                }
                UnifiedParserEvent::ToolCall(item) => {
                    self.process_tool_item(item, events)?;
                }
            }
        }

        Ok(())
    }

    /// Apply one parsed tool-call delta emitted by the parser.
    fn process_tool_item(
        &mut self,
        item: vllm_parser::tool::ToolCallDelta,
        events: &mut Vec<AssistantEvent>,
    ) -> Result<()> {
        if let Some(name) = item.name {
            let is_new_tool = match self.open_call_index {
                Some(open_call_index) => open_call_index != item.tool_index,
                None => true,
            };
            if is_new_tool {
                let id = self
                    .parser
                    .tool_call_id(item.tool_index)
                    .map(str::to_string)
                    .unwrap_or_else(generate_tool_call_id);
                self.open_call_index = Some(item.tool_index);
                events.push(AssistantEvent::ToolCallStart { id, name });
            }
        }

        if item.arguments.is_empty() {
            return Ok(());
        }
        let Some(open_call_index) = self.open_call_index else {
            return Err(Error::ToolCallStreamInvariant {
                message: format!(
                    "received arguments for tool index {} before any tool-call start",
                    item.tool_index
                ),
            });
        };
        if open_call_index != item.tool_index {
            return Err(Error::ToolCallStreamInvariant {
                message: format!(
                    "received arguments for tool index {} while tool index {} is open",
                    item.tool_index, open_call_index
                ),
            });
        }

        events.push(AssistantEvent::ToolCallArgumentsDelta {
            delta: item.arguments,
        });
        Ok(())
    }
}

/// Push one delta of `kind` for `piece` if its text is non-empty, with the
/// sampled logprobs it is the first of its kind to show. Reasoning deltas
/// count their tokens.
fn push_piece_delta(
    events: &mut Vec<AssistantEvent>,
    kind: AssistantBlockKind,
    piece: DecodedText,
) {
    if piece.text.is_empty() {
        return;
    }
    let token_count = (kind == AssistantBlockKind::Reasoning).then(|| piece.token_count());
    let logprobs = claim_logprobs(&piece, kind);
    events.push(AssistantEvent::TextDelta {
        kind,
        delta: piece.text,
        token_count,
        logprobs,
    });
}

/// Wrap one decoded-text stream into the internal unified assistant stream.
#[try_stream]
pub(crate) async fn unified_event_stream(
    decoded_stream: impl DecodedTextEventStream,
    parser: Box<dyn UnifiedParser>,
    mut samples: Option<SampleAttacher>,
    mut y: TryYielder<AssistantEvent, Error>,
) -> Result<()> {
    pin_mut!(decoded_stream);

    let mut state = UnifiedParserState::new(parser);
    let mut first_content_token_ts = None;

    while let Some(event) = decoded_stream.next().await.transpose()? {
        match event {
            DecodedTextEvent::Start {
                prompt_token_ids,
                prompt_cache_usage,
                prompt_logprobs,
                ..
            } => {
                y.yield_ok(AssistantEvent::Start {
                    prompt_token_ids,
                    prompt_cache_usage,
                    prompt_logprobs,
                })
                .await;
            }
            DecodedTextEvent::TextDelta {
                mut decoded,
                sampled:
                    SampledDelta {
                        timestamp,
                        token_ids,
                        mut logprobs,
                        ..
                    },
                finished,
            } => {
                // The rows move to the text deltas of the tokens that produced
                // them; the update keeps its token IDs.
                if let Some(samples) = &mut samples {
                    if let Some(logprobs) = logprobs.take() {
                        samples.push_rows(logprobs.positions);
                    }
                    samples.attach(&mut decoded);
                }
                for next in state.process_delta(decoded)? {
                    next.record_first_content_token(timestamp, &mut first_content_token_ts);
                    y.yield_ok(next).await;
                }
                if finished.is_some() {
                    for next in state.finish()? {
                        next.record_first_content_token(timestamp, &mut first_content_token_ts);
                        y.yield_ok(next).await;
                    }
                }
                if logprobs.is_some() || !token_ids.is_empty() {
                    y.yield_ok(AssistantEvent::LogprobsDelta {
                        logprobs,
                        token_ids,
                    })
                    .await;
                }
                if let Some(finished) = finished {
                    y.yield_ok(AssistantEvent::Done {
                        usage: ChatTokenUsage {
                            engine: finished.usage,
                            reasoning_tokens: state.reasoning_tokens,
                        },
                        timestamps: finished.timestamps,
                        first_content_token_ts,
                        spec_decode_metrics: finished.spec_decode_metrics.map(Box::new),
                        finish_reason: finished.finish_reason,
                        kv_transfer_params: finished.kv_transfer_params,
                        ec_transfer_params: finished.ec_transfer_params,
                        weight_versions: finished.weight_versions,
                        routed_experts: finished.routed_experts,
                    })
                    .await;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Arc;

    use futures::{StreamExt as _, stream};
    use vllm_parser::reasoning::ReasoningError;
    use vllm_parser::tool::{Tool, ToolCallDelta};
    use vllm_parser::unified::{Gemma4UnifiedParser, UnifiedParserError, UnifiedParserOutput};
    use vllm_text::{DecodedText, DecodedTextEvent};
    use vllm_tokenizer::test_utils::TestTokenizer;
    use vllm_tokenizer::{TokenAttribution, TokenSpan};

    use super::unified_event_stream;
    use crate::event::{AssistantBlockKind, ChatTokenUsage};
    use crate::output::AssistantEvent;

    enum ScriptedStep {
        Output(UnifiedParserOutput),
        Error {
            committed: UnifiedParserOutput,
            reset_text: String,
        },
    }

    struct ScriptedParser {
        steps: VecDeque<ScriptedStep>,
        reset_text: String,
        tool_call_id: Option<String>,
        finish_output: Option<UnifiedParserOutput>,
        finish_error_reset_text: Option<String>,
    }

    impl ScriptedParser {
        fn new(steps: impl IntoIterator<Item = ScriptedStep>) -> Self {
            Self {
                steps: steps.into_iter().collect(),
                reset_text: String::new(),
                tool_call_id: Some("call_test".to_string()),
                finish_output: None,
                finish_error_reset_text: None,
            }
        }

        fn with_finish_output(mut self, output: UnifiedParserOutput) -> Self {
            self.finish_output = Some(output);
            self
        }

        fn with_finish_error(mut self, reset_text: &str) -> Self {
            self.finish_error_reset_text = Some(reset_text.to_string());
            self
        }
    }

    impl vllm_parser::unified::UnifiedParser for ScriptedParser {
        fn parse_into(
            &mut self,
            _delta: DecodedText,
            output: &mut UnifiedParserOutput,
        ) -> vllm_parser::unified::Result<()> {
            match self.steps.pop_front().expect("unexpected parser call") {
                ScriptedStep::Output(next) => {
                    output.append(next);
                    Ok(())
                }
                ScriptedStep::Error {
                    committed,
                    reset_text,
                } => {
                    output.append(committed);
                    self.reset_text = reset_text;
                    Err(UnifiedParserError::Reasoning(
                        ReasoningError::MissingToken {
                            token: "<think>".to_string(),
                        },
                    ))
                }
            }
        }

        fn tool_call_id(&self, _tool_index: usize) -> Option<&str> {
            self.tool_call_id.as_deref()
        }

        fn finish(&mut self) -> vllm_parser::unified::Result<UnifiedParserOutput> {
            if let Some(reset_text) = self.finish_error_reset_text.take() {
                self.reset_text = reset_text;
                return Err(UnifiedParserError::Reasoning(
                    ReasoningError::MissingToken {
                        token: "</tool_call>".to_string(),
                    },
                ));
            }
            Ok(self.finish_output.take().unwrap_or_default())
        }

        fn reset(&mut self) -> DecodedText {
            DecodedText::unattributed(std::mem::take(&mut self.reset_text))
        }
    }

    fn decoded_delta(delta: &str) -> vllm_text::output::DecodedTextEvent {
        vllm_text::output::DecodedTextEvent::TextDelta {
            decoded: DecodedText::unattributed(delta),
            sampled: vllm_text::SampledDelta::default(),
            finished: None,
        }
    }

    fn finished_delta(delta: &str) -> vllm_text::output::DecodedTextEvent {
        vllm_text::output::DecodedTextEvent::TextDelta {
            decoded: DecodedText::unattributed(delta),
            sampled: vllm_text::SampledDelta::default(),
            finished: Some(Box::new(vllm_text::output::Finished {
                usage: vllm_llm::TokenUsage::default(),
                finish_reason: crate::FinishReason::Stop(None),
                kv_transfer_params: None,
                ec_transfer_params: None,
                spec_decode_metrics: None,
                weight_versions: None,
                routed_experts: None,
                aux_objects: None,
                timestamps: Default::default(),
            })),
        }
    }

    async fn collect(
        parser: ScriptedParser,
        events: Vec<vllm_text::output::DecodedTextEvent>,
    ) -> Vec<AssistantEvent> {
        let stream = stream::iter(events.into_iter().map(Ok));
        unified_event_stream(stream, Box::new(parser), None)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<crate::Result<Vec<_>>>()
            .unwrap()
    }

    fn text(delta: &str) -> UnifiedParserOutput {
        let mut output = UnifiedParserOutput::default();
        output.push_text(DecodedText::unattributed(delta));
        output
    }

    fn reasoning(delta: &str) -> UnifiedParserOutput {
        let mut output = UnifiedParserOutput::default();
        output.push_reasoning(DecodedText::unattributed(delta));
        output
    }

    /// One reasoning piece carrying `tokens` synthetic token attributions.
    fn attributed_reasoning(delta: &str, tokens: u32) -> UnifiedParserOutput {
        let attributions = (0..tokens)
            .map(|token_id| TokenAttribution {
                token_id,
                span: TokenSpan::Start(0..delta.len() as u32),
                sample: None,
            })
            .collect();
        let mut output = UnifiedParserOutput::default();
        output.push_reasoning(DecodedText {
            text: delta.to_string(),
            attributions,
        });
        output
    }

    fn tool_call(name: &str, arguments: &str) -> UnifiedParserOutput {
        UnifiedParserOutput {
            events: vec![vllm_parser::unified::UnifiedParserEvent::ToolCall(
                ToolCallDelta {
                    tool_index: 0,
                    name: Some(name.to_string()),
                    arguments: arguments.to_string(),
                },
            )],
        }
    }

    fn tool_call_arguments(arguments: &str) -> UnifiedParserOutput {
        UnifiedParserOutput {
            events: vec![vllm_parser::unified::UnifiedParserEvent::ToolCall(
                ToolCallDelta {
                    tool_index: 0,
                    name: None,
                    arguments: arguments.to_string(),
                },
            )],
        }
    }

    fn combined(first: UnifiedParserOutput, second: UnifiedParserOutput) -> UnifiedParserOutput {
        let mut output = first;
        output.append(second);
        output
    }

    /// Terminal usage with a default engine-level usage and the given final
    /// reasoning token count.
    fn done_usage(reasoning_tokens: usize) -> ChatTokenUsage {
        ChatTokenUsage {
            engine: vllm_llm::TokenUsage::default(),
            reasoning_tokens,
        }
    }

    fn hermes_parser() -> vllm_parser::unified::CombinedParser {
        use vllm_parser::tool::{HermesToolParser, ToolParserContext};

        let hermes = HermesToolParser::create(ToolParserContext {
            tools: &[],
            tokenizer: Arc::new(TestTokenizer::new()),
        })
        .unwrap();
        vllm_parser::unified::CombinedParser::new(None, Some(Box::new(hermes)))
    }

    #[tokio::test]
    async fn streamed_name_survives_a_missing_or_invalid_arguments_header() {
        use crate::event::{AssistantMessageExt as _, ChatEvent};
        use crate::output::structured::structured_chat_event_stream;

        let prefix = r#"<tool_call>{"name":"weather""#;
        for suffix in ["", r#","wrong":{}}"#] {
            for chunks in [
                vec![decoded_delta(prefix), finished_delta(suffix)],
                vec![finished_delta(&format!("{prefix}{suffix}"))],
            ] {
                let stream = stream::iter(chunks.into_iter().map(Ok));
                let parsed = unified_event_stream(stream, Box::new(hermes_parser()), None);
                let events = structured_chat_event_stream(parsed, None)
                    .collect::<Vec<_>>()
                    .await
                    .into_iter()
                    .collect::<crate::Result<Vec<_>>>()
                    .unwrap();
                let Some(ChatEvent::ToolCallStart { id, name, .. }) = events.first() else {
                    panic!("missing tool name: {events:?}");
                };
                assert_eq!(name, "weather");
                let Some(ChatEvent::Done {
                    message,
                    finish_reason,
                    ..
                }) = events.last()
                else {
                    panic!("missing final message: {events:?}");
                };
                assert_eq!(finish_reason, &crate::FinishReason::Stop(None));
                let mut calls = message.tool_calls();
                let call = calls.next().unwrap();
                assert_eq!(&call.id, id);
                assert_eq!(&call.name, name);
                assert!(call.arguments.is_empty());
                assert!(calls.next().is_none());
                assert_eq!(message.text(), suffix);
            }
        }
    }

    #[tokio::test]
    async fn unified_stream_parses_formatted_tool_call_without_latch() {
        let parser = hermes_parser();

        // Regression guard: a formatted call (space before the outer `}`) must not
        // trip the parse-error latch that turns it and every later call into text.
        let d1 = decoded_delta(
            r#"<tool_call>{"name":"get_weather","arguments":{"location":"Paris"} }</tool_call>"#,
        );
        let d2 = finished_delta(
            r#"<tool_call>{"name":"get_time","arguments":{"tz":"UTC"}}</tool_call>"#,
        );

        let stream = stream::iter(vec![d1, d2].into_iter().map(Ok));
        let events = unified_event_stream(stream, Box::new(parser), None)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<crate::Result<Vec<_>>>()
            .unwrap();

        let names: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                AssistantEvent::ToolCallStart { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(names, ["get_weather", "get_time"]);

        let text_leaks = events
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    AssistantEvent::TextDelta {
                        kind: AssistantBlockKind::Text,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            text_leaks, 0,
            "formatted tool call leaked into text: {events:#?}"
        );
    }

    #[tokio::test]
    async fn unified_stream_emits_reasoning_only_deltas() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(reasoning("thinking"))]),
            vec![decoded_delta("raw")],
        )
        .await;

        assert_eq!(
            events,
            vec![AssistantEvent::TextDelta {
                kind: AssistantBlockKind::Reasoning,
                delta: "thinking".to_string(),
                token_count: Some(0),
                logprobs: Vec::new(),
            }]
        );
    }

    #[tokio::test]
    async fn unified_stream_emits_tool_only_deltas() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(tool_call(
                "get_weather",
                r#"{"location":"Paris"}"#,
            ))]),
            vec![decoded_delta("raw")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::ToolCallStart {
                    id: "call_test".to_string(),
                    name: "get_weather".to_string(),
                },
                AssistantEvent::ToolCallArgumentsDelta {
                    delta: r#"{"location":"Paris"}"#.to_string(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_emits_reasoning_followed_by_tool_call() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(combined(
                reasoning("thinking"),
                tool_call("get_weather", r#"{"location":"Paris"}"#),
            ))]),
            vec![decoded_delta("raw")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Reasoning,
                    delta: "thinking".to_string(),
                    token_count: Some(0),
                    logprobs: Vec::new(),
                },
                AssistantEvent::ToolCallStart {
                    id: "call_test".to_string(),
                    name: "get_weather".to_string(),
                },
                AssistantEvent::ToolCallArgumentsDelta {
                    delta: r#"{"location":"Paris"}"#.to_string(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_emits_visible_text_followed_by_tool_call() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(combined(
                text("visible "),
                tool_call("get_weather", r#"{"location":"Paris"}"#),
            ))]),
            vec![decoded_delta("raw")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text,
                    delta: "visible ".to_string(),
                    token_count: None,
                    logprobs: Vec::new(),
                },
                AssistantEvent::ToolCallStart {
                    id: "call_test".to_string(),
                    name: "get_weather".to_string(),
                },
                AssistantEvent::ToolCallArgumentsDelta {
                    delta: r#"{"location":"Paris"}"#.to_string(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_emits_tool_arguments_before_trailing_text() {
        let events = collect(
            ScriptedParser::new([
                ScriptedStep::Output(tool_call("get_weather", "")),
                ScriptedStep::Output(combined(
                    tool_call_arguments(r#"{"location":"Paris"}"#),
                    text(" done"),
                )),
            ]),
            vec![decoded_delta("start"), decoded_delta("finish")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::ToolCallStart {
                    id: "call_test".to_string(),
                    name: "get_weather".to_string(),
                },
                AssistantEvent::ToolCallArgumentsDelta {
                    delta: r#"{"location":"Paris"}"#.to_string(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text,
                    delta: " done".to_string(),
                    token_count: None,
                    logprobs: Vec::new(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_fallback_keeps_committed_output_and_disables_later_parsing() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Error {
                committed: text("committed"),
                reset_text: "buffered".to_string(),
            }]),
            vec![decoded_delta("bad"), decoded_delta("later")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text,
                    delta: "committed".to_string(),
                    token_count: None,
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text,
                    delta: "buffered".to_string(),
                    token_count: None,
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text,
                    delta: "later".to_string(),
                    token_count: None,
                    logprobs: Vec::new(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_finish_error_recovers_buffered_text() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(UnifiedParserOutput::default())])
                .with_finish_error("buffered"),
            vec![finished_delta("")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text,
                    delta: "buffered".to_string(),
                    token_count: None,
                    logprobs: Vec::new(),
                },
                AssistantEvent::Done {
                    usage: done_usage(0),
                    timestamps: Default::default(),
                    first_content_token_ts: None,
                    spec_decode_metrics: None,
                    finish_reason: crate::FinishReason::Stop(None),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    weight_versions: None,
                    routed_experts: None,
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_counts_reasoning_tokens_across_deltas() {
        let mut deltas = vec![decoded_delta("a"), finished_delta("b")];
        for (event, timestamp) in deltas.iter_mut().zip([1.0, 2.5]) {
            if let DecodedTextEvent::TextDelta { sampled, .. } = event {
                sampled.timestamp = timestamp;
            }
        }
        let events = collect(
            ScriptedParser::new([
                ScriptedStep::Output(attributed_reasoning("think", 2)),
                ScriptedStep::Output(combined(text("visible"), attributed_reasoning("more", 3))),
            ]),
            deltas,
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Reasoning,
                    delta: "think".to_string(),
                    token_count: Some(2),
                    logprobs: Vec::new(),
                },
                // Non-reasoning deltas carry no token count.
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text,
                    delta: "visible".to_string(),
                    token_count: None,
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Reasoning,
                    delta: "more".to_string(),
                    token_count: Some(3),
                    logprobs: Vec::new(),
                },
                AssistantEvent::Done {
                    usage: done_usage(5),
                    timestamps: Default::default(),
                    first_content_token_ts: Some(2.5),
                    spec_decode_metrics: None,
                    finish_reason: crate::FinishReason::Stop(None),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    weight_versions: None,
                    routed_experts: None,
                },
            ]
        );
    }

    /// A reasoning token whose text arrives in two deltas counts once: in the
    /// delta holding its first byte, and in the total.
    #[tokio::test]
    async fn unified_stream_counts_a_split_reasoning_token_once() {
        let fragment = |delta: &str, span: TokenSpan| {
            let mut output = UnifiedParserOutput::default();
            output.push_reasoning(DecodedText {
                text: delta.to_string(),
                attributions: [TokenAttribution {
                    token_id: 7,
                    span,
                    sample: None,
                }]
                .into_iter()
                .collect(),
            });
            output
        };
        let events = collect(
            ScriptedParser::new([
                ScriptedStep::Output(fragment("pla", TokenSpan::Start(0..3))),
                ScriptedStep::Output(fragment("n", TokenSpan::Continuation(0..1))),
            ]),
            vec![decoded_delta("a"), finished_delta("b")],
        )
        .await;

        let counts = events
            .iter()
            .filter_map(|event| match event {
                AssistantEvent::TextDelta { token_count, .. } => Some(*token_count),
                AssistantEvent::Done { usage, .. } => Some(Some(usage.reasoning_tokens)),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(counts, [Some(1), Some(0), Some(1)]);
    }

    #[tokio::test]
    async fn unified_stream_counts_reasoning_emitted_at_finish() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(text("visible"))])
                .with_finish_output(attributed_reasoning("tail", 2)),
            vec![finished_delta("raw")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text,
                    delta: "visible".to_string(),
                    token_count: None,
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Reasoning,
                    delta: "tail".to_string(),
                    token_count: Some(2),
                    logprobs: Vec::new(),
                },
                AssistantEvent::Done {
                    usage: done_usage(2),
                    timestamps: Default::default(),
                    first_content_token_ts: None,
                    spec_decode_metrics: None,
                    finish_reason: crate::FinishReason::Stop(None),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    weight_versions: None,
                    routed_experts: None,
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_emits_finish_output_before_the_last_logprobs_delta() {
        let mut last = finished_delta("raw");
        let vllm_text::output::DecodedTextEvent::TextDelta { sampled, .. } = &mut last else {
            unreachable!()
        };
        sampled.token_ids = vec![7];
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(text("visible"))])
                .with_finish_output(text("tail")),
            vec![last],
        )
        .await;

        // The released tail belongs to the last update, so its token IDs follow it.
        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text,
                    delta: "visible".to_string(),
                    token_count: None,
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text,
                    delta: "tail".to_string(),
                    token_count: None,
                    logprobs: Vec::new(),
                },
                AssistantEvent::LogprobsDelta {
                    logprobs: None,
                    token_ids: vec![7],
                },
                AssistantEvent::Done {
                    usage: done_usage(0),
                    timestamps: Default::default(),
                    first_content_token_ts: None,
                    spec_decode_metrics: None,
                    finish_reason: crate::FinishReason::Stop(None),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    weight_versions: None,
                    routed_experts: None,
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_fallback_keeps_emitted_reasoning_count() {
        let events = collect(
            ScriptedParser::new([
                ScriptedStep::Output(attributed_reasoning("think", 2)),
                ScriptedStep::Error {
                    committed: attributed_reasoning("more", 3),
                    reset_text: "buffered".to_string(),
                },
            ]),
            vec![
                decoded_delta("a"),
                decoded_delta("bad"),
                finished_delta("later"),
            ],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Reasoning,
                    delta: "think".to_string(),
                    token_count: Some(2),
                    logprobs: Vec::new(),
                },
                // Committed reasoning still counts before the failure fallback.
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Reasoning,
                    delta: "more".to_string(),
                    token_count: Some(3),
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text,
                    delta: "buffered".to_string(),
                    token_count: None,
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text,
                    delta: "later".to_string(),
                    token_count: None,
                    logprobs: Vec::new(),
                },
                AssistantEvent::Done {
                    usage: done_usage(5),
                    timestamps: Default::default(),
                    first_content_token_ts: None,
                    spec_decode_metrics: None,
                    finish_reason: crate::FinishReason::Stop(None),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    weight_versions: None,
                    routed_experts: None,
                },
            ]
        );
    }

    /// The output stopped inside a tool call (`max_tokens`, a stop string): the
    /// unfinished markup is dropped and earlier text, if any, is kept.
    #[tokio::test]
    async fn unified_stream_drops_incomplete_gemma4_tool_call_at_eos() {
        let tools = vec![Tool {
            name: "write_file".to_string(),
            description: None,
            parameters: serde_json::json!({ "type": "object" }),
            strict: None,
            defer_loading: None,
        }];
        for prefix in ["", "Writing it. "] {
            let tokenizer = TestTokenizer::new()
                .with_special_token("<|channel>", 256)
                .with_special_token("<channel|>", 257);
            let parser = Gemma4UnifiedParser::new(&tools, Arc::new(tokenizer)).unwrap();
            let events = vec![
                decoded_delta(prefix),
                decoded_delta("<|tool_call>"),
                decoded_delta("call:write_file{"),
                decoded_delta("content:<|\"|>hello "),
                finished_delta("world<|\"|>"),
            ];
            let stream = stream::iter(events.into_iter().map(Ok));
            let events = unified_event_stream(stream, Box::new(parser), None)
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<crate::Result<Vec<_>>>()
                .unwrap();

            let text = (!prefix.is_empty()).then(|| AssistantEvent::TextDelta {
                kind: AssistantBlockKind::Text,
                delta: prefix.to_string(),
                token_count: None,
                logprobs: Vec::new(),
            });
            let done = AssistantEvent::Done {
                usage: done_usage(0),
                timestamps: Default::default(),
                first_content_token_ts: None,
                spec_decode_metrics: None,
                finish_reason: crate::FinishReason::Stop(None),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
                routed_experts: None,
            };
            assert_eq!(
                events,
                text.into_iter().chain([done]).collect::<Vec<_>>(),
                "{prefix:?}"
            );
        }
    }

    /// The same through a tool parser: an opener cut short drops whether the
    /// output arrives in pieces or in one delta, and only the preceding text
    /// remains.
    #[tokio::test]
    async fn unified_stream_drops_incomplete_tool_parser_call_at_eos() {
        use vllm_parser::tool::{Qwen3CoderToolParser, ToolParserContext};

        let chunks = ["Checking the weather. ", "<tool_call>", "\n", "<function"];
        let whole = chunks.concat();
        for deltas in [chunks.to_vec(), vec![whole.as_str()]] {
            let qwen = Qwen3CoderToolParser::create(ToolParserContext {
                tools: &[],
                tokenizer: Arc::new(TestTokenizer::new()),
            })
            .unwrap();
            let parser = vllm_parser::unified::CombinedParser::new(None, Some(Box::new(qwen)));
            let (last, rest) = deltas.split_last().unwrap();
            let events: Vec<_> = rest
                .iter()
                .map(|delta| Ok(decoded_delta(delta)))
                .chain([Ok(finished_delta(last))])
                .collect();
            let events = unified_event_stream(stream::iter(events), Box::new(parser), None)
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<crate::Result<Vec<_>>>()
                .unwrap();

            let text: String = events
                .iter()
                .filter_map(|event| match event {
                    AssistantEvent::TextDelta { delta, .. } => Some(delta.as_str()),
                    AssistantEvent::ToolCallStart { .. }
                    | AssistantEvent::ToolCallArgumentsDelta { .. } => {
                        panic!("unexpected tool call event: {event:?}")
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(text, "Checking the weather. ", "deltas: {deltas:?}");
        }
    }

    /// Sampled logprobs attached to blocks through the real text layer: the
    /// decoder clock, the sampling clock and the parser together.
    mod block_logprobs {
        use std::sync::Arc;

        use futures::{TryStreamExt as _, stream};
        use vllm_llm::{FinishReason, GenerateOutput, Logprobs, PositionLogprobs, TokenLogprob};
        use vllm_parser::reasoning::{Qwen3ReasoningParser, ReasoningParserContext};
        use vllm_parser::tool::test_utils::test_tools;
        use vllm_parser::tool::{Qwen3JsonToolParser, ToolParserContext};
        use vllm_parser::unified::{CombinedParser, UnifiedParser};
        use vllm_text::output::{TextDecodeOptions, decoded_text_event_stream};
        use vllm_tokenizer::DynTokenizer;
        use vllm_tokenizer::test_utils::TestTokenizer;

        use crate::event::{AssistantBlockKind, ChatEvent};
        use crate::output::default::unified::unified_event_stream;
        use crate::output::samples::SampleAttacher;
        use crate::output::structured::structured_chat_event_stream;

        const THINK_ID: u32 = 300;
        const THINK_END_ID: u32 = 301;
        const YES_ID: u32 = 302;
        const EOS_ID: u32 = 303;

        fn tokenizer() -> DynTokenizer {
            Arc::new(
                TestTokenizer::new()
                    .with_regular_token("<think>", THINK_ID)
                    .with_regular_token("</think>", THINK_END_ID)
                    .with_regular_token("Yes", YES_ID)
                    .with_special_token("<eos>", EOS_ID),
            )
        }

        /// What one request's chat events report per block kind: text, and the
        /// generation positions whose rows the deltas carry, in order.
        #[derive(Debug, Default, PartialEq)]
        struct Reported {
            reasoning: (String, Vec<usize>),
            answer: (String, Vec<usize>),
            tool_arguments: String,
            update_rows: usize,
        }

        /// Run `token_ids`, delivered in updates of the given sizes (all at
        /// once when buffered), through the text layer, a Qwen3 reasoning and
        /// JSON tool parser and block assembly. Position `i` samples logprob
        /// `-i`.
        async fn report(token_ids: &[u32], updates: &[usize], buffered: bool) -> Reported {
            assert_eq!(updates.iter().sum::<usize>(), token_ids.len());
            let tokenizer = tokenizer();
            let mut outputs = Vec::new();
            let mut start = 0;
            for (index, &len) in updates.iter().enumerate() {
                let tokens = token_ids[start..start + len].to_vec();
                let last = index + 1 == updates.len();
                let prompt = (index == 0).then(|| Arc::from([THINK_ID]));
                let mut output = GenerateOutput::for_test(
                    prompt,
                    tokens.clone(),
                    last.then_some(FinishReason::Stop(None)),
                );
                output.logprobs = Some(Logprobs {
                    positions: (start..start + len)
                        .zip(tokens)
                        .map(|(position, token_id)| PositionLogprobs {
                            entries: vec![TokenLogprob {
                                token_id,
                                logprob: -(position as f32),
                                rank: 1,
                            }],
                        })
                        .collect(),
                });
                outputs.push(Ok(output));
                start += len;
            }
            let decoded = decoded_text_event_stream(
                "test".to_string(),
                tokenizer.clone(),
                stream::iter(outputs),
                TextDecodeOptions::default(),
                !buffered,
            )
            .map_err(crate::Error::from);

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
            let parsed =
                unified_event_stream(decoded, Box::new(parser), Some(SampleAttacher::default()));
            let events: Vec<ChatEvent> =
                structured_chat_event_stream(parsed, None).try_collect().await.unwrap();

            let mut reported = Reported::default();
            for event in events {
                match event {
                    ChatEvent::BlockDelta {
                        kind,
                        delta,
                        logprobs,
                        ..
                    } => {
                        let (text, positions) = match kind {
                            AssistantBlockKind::Reasoning => &mut reported.reasoning,
                            AssistantBlockKind::Text => &mut reported.answer,
                            AssistantBlockKind::ToolCall => unreachable!(),
                        };
                        text.push_str(&delta);
                        positions
                            .extend(logprobs.iter().map(|row| -row.entries[0].logprob as usize));
                    }
                    ChatEvent::ToolCallArgumentsDelta { delta, .. } => {
                        reported.tool_arguments.push_str(&delta);
                    }
                    ChatEvent::LogprobsDelta { logprobs, .. } => {
                        reported.update_rows += logprobs.map_or(0, |rows| rows.positions.len());
                    }
                    _ => {}
                }
            }
            reported
        }

        /// The same rows per kind however the engine chunks the output, and
        /// in buffered mode.
        async fn report_every_chunking(token_ids: &[u32]) -> Reported {
            let all = report(token_ids, &[token_ids.len()], false).await;
            let one_by_one = report(token_ids, &vec![1; token_ids.len()], false).await;
            let buffered = report(token_ids, &[token_ids.len()], true).await;
            assert_eq!(one_by_one, all, "one token per update");
            assert_eq!(buffered, all, "buffered");
            all
        }

        fn encode(text: &str) -> Vec<u32> {
            tokenizer().encode(text, false).unwrap()
        }

        /// The opening example of the design: the reasoning `Yes` and the
        /// answer `Yes` share a token ID but are different predictions.
        #[tokio::test]
        async fn rows_belong_to_the_occurrence_each_kind_shows() {
            let token_ids = [YES_ID, THINK_END_ID, YES_ID, b'.' as u32, EOS_ID];

            let reported = report_every_chunking(&token_ids).await;

            assert_eq!(reported.reasoning, ("Yes".to_string(), vec![0]));
            assert_eq!(reported.answer, ("Yes.".to_string(), vec![2, 3]));
            assert_eq!(reported.update_rows, 0, "the rows moved to the blocks");
        }

        /// A newline the tool parser holds as a possible call opener keeps its
        /// row when ordinary text follows, and loses it with the framing.
        #[tokio::test]
        async fn held_marker_prefix_keeps_its_row_until_resolved() {
            let mut token_ids = vec![THINK_END_ID];
            token_ids.extend(encode("A\nB"));
            token_ids.push(EOS_ID);
            let reported = report_every_chunking(&token_ids).await;
            assert_eq!(reported.answer, ("A\nB".to_string(), vec![1, 2, 3]));

            let mut token_ids = vec![THINK_END_ID];
            let call = r#"{"name": "get_weather", "arguments": {}}"#;
            token_ids.extend(encode(&format!("A\n<tool_call>\n{call}\n</tool_call>\nC")));
            token_ids.push(EOS_ID);
            let reported = report_every_chunking(&token_ids).await;
            assert_eq!(reported.tool_arguments, "{}");
            let c = token_ids.len() - 2;
            assert_eq!(reported.answer, ("A\nC".to_string(), vec![1, c - 1, c]));
        }

        /// After a malformed call, the parser's uncommitted text comes back as
        /// answer text with the rows of its tokens.
        #[tokio::test]
        async fn recovered_text_keeps_its_rows() {
            let mut token_ids = vec![b'r' as u32, THINK_END_ID];
            token_ids.extend(encode("A\n<tool_call>\n{bad} z"));
            token_ids.push(EOS_ID);

            let reported = report_every_chunking(&token_ids).await;

            assert_eq!(reported.reasoning, ("r".to_string(), vec![0]));
            let (text, positions) = &reported.answer;
            assert!(
                text.starts_with('A') && text.ends_with("{bad} z"),
                "{text:?}"
            );
            // Every reported row belongs to a token whose text is shown, once.
            let shown = positions
                .iter()
                .map(|&position| tokenizer().decode(&[token_ids[position]], false).unwrap())
                .collect::<String>();
            assert_eq!(&shown, text);
        }
    }
}
