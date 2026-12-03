// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Streaming event state machine for the Responses API.
//!
//! Maps the structured `vllm-chat` event stream (`ChatEvent`) onto the OpenAI
//! Responses SSE event protocol. Event shapes and emission order mirror the
//! simple (non-Harmony) streaming path of the Python frontend in
//! `vllm/entrypoints/openai/responses/streaming_events.py`, with one
//! deliberate improvement: item IDs stay consistent between streamed events
//! and the terminal response payload.

use std::sync::Arc;

use serde::Serialize;
use serde_json::Value;
use uuid::Uuid;
use vllm_chat::{
    AssistantBlockKind, AssistantContentBlock, AssistantToolCall, ChatEvent, FinishReason,
};

use super::tools::{ResponsesToolNames, ToolIdentity};
use super::types::{
    AssistantRole, ResponseItemStatus, ResponseOutputContentPart, ResponseOutputItem,
    ResponsesResponse, TextPart,
};

/// One Responses API SSE event payload.
///
/// The wire `type` comes from [`Self::event_type`], which also names the SSE
/// `event:` line, so it is added by [`SequencedEvent`] rather than repeated
/// as a serde tag.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum ResponseStreamEvent {
    Created {
        response: Arc<ResponsesResponse>,
    },
    InProgress {
        response: Arc<ResponsesResponse>,
    },
    Completed {
        response: Arc<ResponsesResponse>,
    },
    Incomplete {
        response: Arc<ResponsesResponse>,
    },
    Failed {
        response: Arc<ResponsesResponse>,
    },
    OutputItemAdded {
        output_index: u32,
        item: ResponseOutputItem,
    },
    OutputItemDone {
        output_index: u32,
        item: ResponseOutputItem,
    },
    ContentPartAdded {
        item_id: String,
        output_index: u32,
        content_index: u32,
        part: ResponseStreamPart,
    },
    ContentPartDone {
        item_id: String,
        output_index: u32,
        content_index: u32,
        part: ResponseStreamPart,
    },
    OutputTextDelta {
        item_id: String,
        output_index: u32,
        content_index: u32,
        delta: String,
        /// TODO: populated when output logprobs are implemented.
        logprobs: Vec<Value>,
    },
    OutputTextDone {
        item_id: String,
        output_index: u32,
        content_index: u32,
        text: String,
        /// TODO: populated when output logprobs are implemented.
        logprobs: Vec<Value>,
    },
    ReasoningTextDelta {
        item_id: String,
        output_index: u32,
        content_index: u32,
        delta: String,
    },
    ReasoningTextDone {
        item_id: String,
        output_index: u32,
        content_index: u32,
        text: String,
    },
    FunctionCallArgumentsDelta {
        item_id: String,
        output_index: u32,
        delta: String,
    },
    FunctionCallArgumentsDone {
        item_id: String,
        output_index: u32,
        name: String,
        arguments: String,
    },
}

impl ResponseStreamEvent {
    /// Return the wire event type (used for `type` and the SSE `event:` line).
    pub(crate) fn event_type(&self) -> &'static str {
        match self {
            Self::Created { .. } => "response.created",
            Self::InProgress { .. } => "response.in_progress",
            Self::Completed { .. } => "response.completed",
            Self::Incomplete { .. } => "response.incomplete",
            Self::Failed { .. } => "response.failed",
            Self::OutputItemAdded { .. } => "response.output_item.added",
            Self::OutputItemDone { .. } => "response.output_item.done",
            Self::ContentPartAdded { .. } => "response.content_part.added",
            Self::ContentPartDone { .. } => "response.content_part.done",
            Self::OutputTextDelta { .. } => "response.output_text.delta",
            Self::OutputTextDone { .. } => "response.output_text.done",
            Self::ReasoningTextDelta { .. } => "response.reasoning_text.delta",
            Self::ReasoningTextDone { .. } => "response.reasoning_text.done",
            Self::FunctionCallArgumentsDelta { .. } => "response.function_call_arguments.delta",
            Self::FunctionCallArgumentsDone { .. } => "response.function_call_arguments.done",
        }
    }
}

/// Wire form of one event: `type` and `sequence_number` next to the payload,
/// matching how the Python frontend serializes its typed SDK events.
/// `sequence_number` is assigned centrally by the SSE encoder for all events
/// of one request.
#[derive(Debug, Serialize)]
pub(crate) struct SequencedEvent<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    sequence_number: u64,
    #[serde(flatten)]
    event: &'a ResponseStreamEvent,
}

impl<'a> SequencedEvent<'a> {
    pub(crate) fn new(event: &'a ResponseStreamEvent, sequence_number: u64) -> Self {
        Self {
            event_type: event.event_type(),
            sequence_number,
            event,
        }
    }
}

/// Content part carried by `response.content_part.*` events.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum ResponseStreamPart {
    Output(ResponseOutputContentPart),
    Reasoning(TextPart),
}

/// State machine that maps one `vllm-chat` event stream onto Responses API
/// SSE events.
///
/// Items open lazily on the first non-empty delta so empty blocks never
/// appear in the stream, matching the Python state machine. Completed items
/// are the response's `output` for both streaming and non-streaming
/// requests, so streamed events and the terminal payload agree about items
/// and IDs.
pub(crate) struct OutputItemStreamer {
    /// The currently open output item, if any.
    current: Option<OpenItem>,
    /// Whether reasoning items appear in the stream and final output.
    include_reasoning: bool,
    /// Reports calls of flat namespaced tool names with their namespace.
    tool_names: ResponsesToolNames,
    /// Items completed so far, in output order.
    completed_items: Vec<ResponseOutputItem>,
    /// Whether the last completed item still owes its `output_item.done`
    /// event: its status is unknown until another item starts or generation
    /// ends.
    last_item_done_pending: bool,
    /// Whether the last completed item was still open when generation ended.
    last_item_open_at_end: bool,
}

/// The currently streamed assistant output item.
enum OpenItem {
    Reasoning {
        item_id: String,
        text: String,
    },
    Message {
        item_id: String,
        text: String,
    },
    FunctionCall {
        item_id: String,
        call_id: String,
        /// The name the model called, flat for a namespaced function.
        called_name: String,
        arguments: String,
    },
}

impl OutputItemStreamer {
    pub(crate) fn new(include_reasoning: bool, tool_names: ResponsesToolNames) -> Self {
        Self {
            current: None,
            include_reasoning,
            tool_names,
            completed_items: Vec::new(),
            last_item_done_pending: false,
            last_item_open_at_end: false,
        }
    }

    /// Process one chat event, returning the SSE events to emit.
    pub(crate) fn on_event(&mut self, event: &ChatEvent) -> Vec<ResponseStreamEvent> {
        let mut events = match event {
            ChatEvent::Start { .. } | ChatEvent::LogprobsDelta { .. } | ChatEvent::Done { .. } => {
                vec![]
            }
            ChatEvent::BlockStart { .. } => vec![],
            ChatEvent::BlockDelta { kind, delta, .. } => {
                if delta.is_empty() {
                    return vec![];
                }
                match kind {
                    AssistantBlockKind::Reasoning => {
                        if !self.include_reasoning {
                            return vec![];
                        }
                        let mut events = self.open_reasoning_if_needed();
                        events.push(self.reasoning_delta(delta.clone()));
                        events
                    }
                    AssistantBlockKind::Text => {
                        let mut events = self.open_message_if_needed();
                        events.push(self.text_delta(delta.clone()));
                        events
                    }
                    // Tool-calls flow through the dedicated events.
                    AssistantBlockKind::ToolCall => vec![],
                }
            }
            ChatEvent::BlockEnd {
                block,
                closed_at_end,
                ..
            } => match block.kind() {
                AssistantBlockKind::Reasoning if !self.include_reasoning => vec![],
                AssistantBlockKind::Reasoning => {
                    self.close_reasoning(block_text(block), *closed_at_end)
                }
                AssistantBlockKind::Text => self.close_message(block_text(block), *closed_at_end),
                // Tool-call blocks flow through the dedicated events.
                AssistantBlockKind::ToolCall => vec![],
            },
            ChatEvent::ToolCallStart { id, name, .. } => {
                let mut events = self.close_current(None, false);
                events.push(self.open_function_call(id, name));
                events
            }
            ChatEvent::ToolCallArgumentsDelta { delta, .. } => {
                if delta.is_empty() {
                    return vec![];
                }
                vec![self.function_call_delta(delta.clone())]
            }
            ChatEvent::ToolCallEnd {
                call,
                closed_at_end,
                ..
            } => self.close_current(Some(call), *closed_at_end),
        };
        if let Some(position) = events
            .iter()
            .position(|event| matches!(event, ResponseStreamEvent::OutputItemAdded { .. }))
            && let Some(done) = self.take_last_item_done()
        {
            events.insert(position, done);
        }
        events
    }

    /// Close any still-open item, returning the close events.
    ///
    /// `finish_reason` is `None` when the stream failed before its terminal
    /// event. The item generation stopped in is marked incomplete when the
    /// token limit, an engine error, or a stream failure cut it. That is the
    /// last item only if it was still open when generation ended: one closed
    /// by a following block or call (a suppressed call, or reasoning that is
    /// not shown) had finished.
    pub(crate) fn on_stream_end(
        &mut self,
        finish_reason: Option<&FinishReason>,
    ) -> Vec<ResponseStreamEvent> {
        let mut events = self.close_current(None, true);
        let cut = match finish_reason {
            None | Some(FinishReason::Length | FinishReason::Error(_)) => {
                self.last_item_open_at_end
            }
            Some(_) => false,
        };
        if cut && let Some(last) = self.completed_items.last_mut() {
            last.mark_incomplete();
        }
        events.extend(self.take_last_item_done());
        events
    }

    /// Take the deferred `output_item.done` event of the last completed item.
    fn take_last_item_done(&mut self) -> Option<ResponseStreamEvent> {
        if !std::mem::take(&mut self.last_item_done_pending) {
            return None;
        }
        let item = self.completed_items.last()?.clone();
        Some(ResponseStreamEvent::OutputItemDone {
            output_index: self.output_index() - 1,
            item,
        })
    }

    /// Return the completed output items, the response's `output`.
    pub(crate) fn into_output_items(self) -> Vec<ResponseOutputItem> {
        self.completed_items
    }

    /// Index of the next output item.
    fn output_index(&self) -> u32 {
        self.completed_items.len() as u32
    }

    fn open_reasoning_if_needed(&mut self) -> Vec<ResponseStreamEvent> {
        if self.current.is_some() {
            return vec![];
        }
        let item_id = format!("rs_{}", Uuid::new_v4().simple());
        let item = ResponseOutputItem::Reasoning {
            id: item_id.clone(),
            summary: vec![],
            content: None,
            status: Some(ResponseItemStatus::InProgress),
        };
        let output_index = self.output_index();
        self.current = Some(OpenItem::Reasoning {
            item_id: item_id.clone(),
            text: String::new(),
        });
        vec![
            ResponseStreamEvent::OutputItemAdded { output_index, item },
            ResponseStreamEvent::ContentPartAdded {
                item_id,
                output_index,
                content_index: 0,
                part: ResponseStreamPart::Reasoning(TextPart::reasoning_text(String::new())),
            },
        ]
    }

    fn open_message_if_needed(&mut self) -> Vec<ResponseStreamEvent> {
        if self.current.is_some() {
            return vec![];
        }
        let item_id = format!("msg_{}", Uuid::new_v4().simple());
        let item = ResponseOutputItem::Message {
            id: item_id.clone(),
            role: AssistantRole,
            status: ResponseItemStatus::InProgress,
            content: vec![],
        };
        let output_index = self.output_index();
        self.current = Some(OpenItem::Message {
            item_id: item_id.clone(),
            text: String::new(),
        });
        vec![
            ResponseStreamEvent::OutputItemAdded { output_index, item },
            ResponseStreamEvent::ContentPartAdded {
                item_id,
                output_index,
                content_index: 0,
                part: ResponseStreamPart::Output(ResponseOutputContentPart::OutputText {
                    text: String::new(),
                    annotations: vec![],
                    logprobs: Some(vec![]),
                }),
            },
        ]
    }

    fn open_function_call(&mut self, id: &str, name: &str) -> ResponseStreamEvent {
        let item_id = format!("fc_{}", Uuid::new_v4().simple());
        let call_id = id.to_string();
        let output_index = self.output_index();
        self.current = Some(OpenItem::FunctionCall {
            item_id: item_id.clone(),
            call_id: call_id.clone(),
            called_name: name.to_string(),
            arguments: String::new(),
        });
        let ToolIdentity { namespace, name } = self.tool_names.decode(name);
        let item = ResponseOutputItem::FunctionCall {
            id: item_id,
            call_id,
            name: name.to_string(),
            namespace: namespace.map(str::to_string),
            arguments: String::new(),
            status: Some(ResponseItemStatus::InProgress),
        };
        ResponseStreamEvent::OutputItemAdded { output_index, item }
    }

    fn reasoning_delta(&mut self, delta: String) -> ResponseStreamEvent {
        let Some(OpenItem::Reasoning { item_id, text }) = self.current.as_mut() else {
            unreachable!("reasoning delta requires an open reasoning item");
        };
        text.push_str(&delta);
        ResponseStreamEvent::ReasoningTextDelta {
            item_id: item_id.clone(),
            output_index: self.output_index(),
            content_index: 0,
            delta,
        }
    }

    fn text_delta(&mut self, delta: String) -> ResponseStreamEvent {
        let Some(OpenItem::Message { item_id, text }) = self.current.as_mut() else {
            unreachable!("text delta requires an open message item");
        };
        text.push_str(&delta);
        ResponseStreamEvent::OutputTextDelta {
            item_id: item_id.clone(),
            output_index: self.output_index(),
            content_index: 0,
            delta,
            logprobs: vec![],
        }
    }

    fn function_call_delta(&mut self, delta: String) -> ResponseStreamEvent {
        let Some(OpenItem::FunctionCall {
            item_id, arguments, ..
        }) = self.current.as_mut()
        else {
            unreachable!("function call delta requires an open function call item");
        };
        arguments.push_str(&delta);
        ResponseStreamEvent::FunctionCallArgumentsDelta {
            item_id: item_id.clone(),
            output_index: self.output_index(),
            delta,
        }
    }

    /// Close the current item, emitting the done event sequence.
    ///
    /// `final_call` overrides the streamed tool-call payload with the parser's
    /// final tool-call block when available. `open_at_end` tells whether the
    /// item was still open when generation ended.
    fn close_current(
        &mut self,
        final_call: Option<&AssistantToolCall>,
        open_at_end: bool,
    ) -> Vec<ResponseStreamEvent> {
        let Some(open) = self.current.take() else {
            return vec![];
        };
        let output_index = self.output_index();
        let (events, item) = match open {
            OpenItem::Reasoning { item_id, text } => {
                let part = TextPart::reasoning_text(text.clone());
                let item = ResponseOutputItem::Reasoning {
                    id: item_id.clone(),
                    summary: vec![],
                    content: Some(vec![part.clone()]),
                    status: Some(ResponseItemStatus::Completed),
                };
                (
                    vec![
                        ResponseStreamEvent::ReasoningTextDone {
                            item_id: item_id.clone(),
                            output_index,
                            content_index: 0,
                            text,
                        },
                        ResponseStreamEvent::ContentPartDone {
                            item_id,
                            output_index,
                            content_index: 0,
                            part: ResponseStreamPart::Reasoning(part),
                        },
                    ],
                    item,
                )
            }
            OpenItem::Message { item_id, text } => {
                let part = ResponseOutputContentPart::OutputText {
                    text: text.clone(),
                    annotations: vec![],
                    logprobs: None,
                };
                let item = ResponseOutputItem::Message {
                    id: item_id.clone(),
                    role: AssistantRole,
                    status: ResponseItemStatus::Completed,
                    content: vec![part.clone()],
                };
                (
                    vec![
                        ResponseStreamEvent::OutputTextDone {
                            item_id: item_id.clone(),
                            output_index,
                            content_index: 0,
                            text,
                            logprobs: vec![],
                        },
                        ResponseStreamEvent::ContentPartDone {
                            item_id,
                            output_index,
                            content_index: 0,
                            part: ResponseStreamPart::Output(part),
                        },
                    ],
                    item,
                )
            }
            OpenItem::FunctionCall {
                item_id,
                call_id,
                called_name,
                arguments,
            } => {
                let (call_id, called_name, arguments) = match final_call {
                    Some(call) => (call.id.clone(), call.name.clone(), call.arguments.clone()),
                    None => (call_id, called_name, arguments),
                };
                let ToolIdentity { namespace, name } = self.tool_names.decode(&called_name);
                let events = vec![ResponseStreamEvent::FunctionCallArgumentsDone {
                    item_id: item_id.clone(),
                    output_index,
                    name: name.to_string(),
                    arguments: arguments.clone(),
                }];
                let item = ResponseOutputItem::FunctionCall {
                    id: item_id,
                    call_id,
                    name: name.to_string(),
                    namespace: namespace.map(str::to_string),
                    arguments,
                    status: Some(ResponseItemStatus::Completed),
                };
                (events, item)
            }
        };
        self.completed_items.push(item);
        self.last_item_done_pending = true;
        self.last_item_open_at_end = open_at_end;
        events
    }

    /// Close the reasoning item if it is currently open. The block text
    /// assembled by the parser is authoritative over accumulated deltas.
    fn close_reasoning(
        &mut self,
        final_text: Option<&str>,
        open_at_end: bool,
    ) -> Vec<ResponseStreamEvent> {
        if let Some(OpenItem::Reasoning { text, .. }) = self.current.as_mut()
            && let Some(final_text) = final_text
        {
            *text = final_text.to_string();
        }
        if !matches!(self.current, Some(OpenItem::Reasoning { .. })) {
            // Empty reasoning blocks never opened; nothing to close.
            return vec![];
        }
        self.close_current(None, open_at_end)
    }

    /// Close the message item if it is currently open. The block text
    /// assembled by the parser is authoritative over accumulated deltas.
    fn close_message(
        &mut self,
        final_text: Option<&str>,
        open_at_end: bool,
    ) -> Vec<ResponseStreamEvent> {
        if let Some(OpenItem::Message { text, .. }) = self.current.as_mut()
            && let Some(final_text) = final_text
        {
            *text = final_text.to_string();
        }
        if !matches!(self.current, Some(OpenItem::Message { .. })) {
            // Empty text blocks never opened; nothing to close.
            return vec![];
        }
        self.close_current(None, open_at_end)
    }
}

/// Extract the text of one text/reasoning block.
fn block_text(block: &AssistantContentBlock) -> Option<&str> {
    match block {
        AssistantContentBlock::Reasoning { text } | AssistantContentBlock::Text { text } => {
            Some(text)
        }
        AssistantContentBlock::ToolCall(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    #[test]
    fn empty_function_call_emits_arguments_done() {
        let mut streamer = OutputItemStreamer::new(true, ResponsesToolNames::default());
        streamer.on_event(&ChatEvent::ToolCallStart {
            index: 0,
            id: "call_1".to_string(),
            name: "empty".to_string(),
        });

        let mut events = streamer.on_event(&ChatEvent::ToolCallEnd {
            index: 0,
            call: AssistantToolCall {
                id: "call_1".to_string(),
                name: "empty".to_string(),
                arguments: String::new(),
            },
            closed_at_end: true,
        });
        events.extend(streamer.on_stream_end(Some(&FinishReason::Stop(None))));
        let payloads: Vec<Value> = events
            .iter()
            .map(|event| serde_json::to_value(SequencedEvent::new(event, 0)).unwrap())
            .collect();

        assert_eq!(payloads[0]["type"], "response.function_call_arguments.done");
        assert_eq!(payloads[0]["arguments"], "");
        assert_eq!(payloads[1]["type"], "response.output_item.done");
    }

    /// The item generation stopped in is `incomplete` when the token limit, an
    /// engine error, or a stream failure cut it; items that finished before
    /// stay `completed`, including the last shown item when a suppressed call
    /// or hidden reasoning was cut after it.
    #[test]
    fn item_cut_by_the_stream_end_is_incomplete() {
        let delta = |index, kind, delta: &str| ChatEvent::BlockDelta {
            index,
            kind,
            delta: delta.to_string(),
            token_count: None,
        };
        let block_end = |index, block, closed_at_end| ChatEvent::BlockEnd {
            index,
            block,
            closed_at_end,
        };
        let reasoning = |text: &str| AssistantContentBlock::Reasoning {
            text: text.to_string(),
        };
        let text = |text: &str| AssistantContentBlock::Text {
            text: text.to_string(),
        };
        let call = |index, id: &str, closed_at_end| {
            let call = AssistantToolCall {
                id: id.to_string(),
                name: "get_weather".to_string(),
                arguments: r#"{"city":"Paris"}"#.to_string(),
            };
            [
                ChatEvent::ToolCallStart {
                    index,
                    id: call.id.clone(),
                    name: call.name.clone(),
                },
                ChatEvent::ToolCallArgumentsDelta {
                    index,
                    delta: call.arguments.clone(),
                },
                ChatEvent::ToolCallEnd {
                    index,
                    call,
                    closed_at_end,
                },
            ]
        };

        let reasoning_then_open_text = vec![
            delta(0, AssistantBlockKind::Reasoning, "think"),
            block_end(0, reasoning("think"), false),
            delta(1, AssistantBlockKind::Text, "hel"),
        ];
        // The chat layer closes the open block before its terminal event.
        let mut reasoning_then_text = reasoning_then_open_text.clone();
        reasoning_then_text.push(block_end(1, text("hel"), true));
        let mut reasoning_then_call = vec![
            delta(0, AssistantBlockKind::Reasoning, "think"),
            block_end(0, reasoning("think"), false),
        ];
        reasoning_then_call.extend(call(0, "call_1", true));
        // With `parallel_tool_calls: false`, the second call's start closes the
        // first, and the second is suppressed.
        let mut reasoning_then_call_then_suppressed = reasoning_then_call.clone();
        let Some(ChatEvent::ToolCallEnd { closed_at_end, .. }) =
            reasoning_then_call_then_suppressed.last_mut()
        else {
            unreachable!();
        };
        *closed_at_end = false;
        let text_then_reasoning = vec![
            delta(0, AssistantBlockKind::Text, "hi"),
            block_end(0, text("hi"), false),
            delta(1, AssistantBlockKind::Reasoning, "more"),
            block_end(1, reasoning("more"), true),
        ];
        let engine_error = || Some(FinishReason::Error(None));
        let cases = [
            (
                "stream failure, item open",
                &reasoning_then_open_text,
                true,
                None,
            ),
            (
                "length, text",
                &reasoning_then_text,
                true,
                Some(FinishReason::Length),
            ),
            (
                "stop, text",
                &reasoning_then_text,
                true,
                Some(FinishReason::stop_eos()),
            ),
            (
                "engine error, text",
                &reasoning_then_text,
                true,
                engine_error(),
            ),
            (
                "engine error, call",
                &reasoning_then_call,
                true,
                engine_error(),
            ),
            (
                "engine error, call then suppressed call",
                &reasoning_then_call_then_suppressed,
                true,
                engine_error(),
            ),
            (
                "length, call then suppressed call",
                &reasoning_then_call_then_suppressed,
                true,
                Some(FinishReason::Length),
            ),
            (
                "length, text then reasoning",
                &text_then_reasoning,
                true,
                Some(FinishReason::Length),
            ),
            (
                "length, text then hidden reasoning",
                &text_then_reasoning,
                false,
                Some(FinishReason::Length),
            ),
        ];

        let mut lines = Vec::new();
        for (name, events, include_reasoning, finish_reason) in cases {
            let mut streamer =
                OutputItemStreamer::new(include_reasoning, ResponsesToolNames::default());
            let mut stream_events = Vec::new();
            for event in events {
                stream_events.extend(streamer.on_event(event));
            }
            stream_events.extend(streamer.on_stream_end(finish_reason.as_ref()));
            let status = |item: &ResponseOutputItem| {
                serde_json::to_value(item).unwrap()["status"].as_str().unwrap().to_string()
            };
            let done: Vec<String> = stream_events
                .iter()
                .filter_map(|event| match event {
                    ResponseStreamEvent::OutputItemDone { item, .. } => Some(status(item)),
                    _ => None,
                })
                .collect();
            let output: Vec<String> = streamer.into_output_items().iter().map(status).collect();
            assert_eq!(done, output, "{name}");
            lines.push(format!("{name}: {output:?}"));
        }
        expect_test::expect![[r#"
            stream failure, item open: ["completed", "incomplete"]
            length, text: ["completed", "incomplete"]
            stop, text: ["completed", "completed"]
            engine error, text: ["completed", "incomplete"]
            engine error, call: ["completed", "incomplete"]
            engine error, call then suppressed call: ["completed", "completed"]
            length, call then suppressed call: ["completed", "completed"]
            length, text then reasoning: ["completed", "incomplete"]
            length, text then hidden reasoning: ["completed"]"#]]
        .assert_eq(&lines.join("\n"));
    }

    #[test]
    fn empty_reasoning_block_is_not_an_output_item() {
        let mut streamer = OutputItemStreamer::new(true, ResponsesToolNames::default());
        for event in [
            ChatEvent::BlockStart {
                index: 0,
                kind: AssistantBlockKind::Reasoning,
            },
            ChatEvent::BlockEnd {
                index: 0,
                block: AssistantContentBlock::Reasoning {
                    text: String::new(),
                },
                closed_at_end: false,
            },
            ChatEvent::BlockStart {
                index: 1,
                kind: AssistantBlockKind::Text,
            },
            ChatEvent::BlockDelta {
                index: 1,
                kind: AssistantBlockKind::Text,
                delta: "hi".to_string(),
                token_count: None,
            },
            ChatEvent::BlockEnd {
                index: 1,
                block: AssistantContentBlock::Text {
                    text: "hi".to_string(),
                },
                closed_at_end: true,
            },
        ] {
            streamer.on_event(&event);
        }

        let items = streamer.into_output_items();
        assert!(
            matches!(&items[..], [ResponseOutputItem::Message { .. }]),
            "{items:?}"
        );
    }
}
