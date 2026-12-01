// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Conversion between the OpenAI Responses API surface and the internal
//! `vllm-chat` request types.
//!
//! Message lowering mirrors the Python frontend's `construct_input_messages`
//! and `_construct_message_from_response_item` in
//! `vllm/entrypoints/openai/responses/utils.py`: reasoning, message, and
//! function-call items belonging to one assistant turn are merged into a
//! single assistant chat message, and function-call output items become
//! tool-response messages.

use std::collections::{HashSet, VecDeque};

use itertools::Itertools as _;
use serde_json::Value;
use tracing::warn;
use uuid::Uuid;
use vllm_chat::{
    AssistantContentBlock, AssistantToolCall, ChatContent, ChatContentPart, ChatMessage,
    ChatOptions, ChatRequest, ChatTool, ChatToolChoice, GenerationPromptMode, ResolvedToolContext,
    ToolSearch, ToolSearchResult,
};
use vllm_text::output::TextDecodeOptions;
use vllm_text::{EffectiveSampling, SamplingParams};

use super::tools::{
    ConvertedTools, ResponsesToolNames, TOOL_SEARCH_NAME, ToolIdentity, hoist_additional_tools,
    loaded_functions, schema_lines,
};
use super::types::{
    InputTokensDetails, OutputTokensDetails, ResponseEchoFields, ResponseInputContentPart,
    ResponseInputItem, ResponseInputReasoning, ResponseInputRole, ResponseItemStatus,
    ResponseMessageContent, ResponseObject, ResponseTextConfig, ResponseTextFormat,
    ResponseToolChoice, ResponseToolChoiceObject, ResponseTruncation, ResponseUsage,
    ResponsesInput, ResponsesReasoning, ResponsesRequest, ResponsesResponse, ResponsesTool,
    ServiceTier,
};
use super::validate;
use crate::error::{ApiError, bail_invalid_request, chat_request_error};
use crate::lora::LoraModelResolution;
use crate::routes::openai::utils::resolve_generation_prompt_truncation;
use crate::routes::openai::utils::structured_outputs::{
    JsonSchemaFormat, ResponseFormat, convert_from_response_format,
};
use crate::routes::openai::utils::types::{FunctionChoice, ToolChoiceValue, ToolReference};
use crate::utils::{
    ResolvedRequestContext, convert_logit_bias, merge_ec_transfer_params, merge_kv_transfer_params,
    resolve_session_id,
};

/// Response payload metadata echoed back on the final response object and
/// carried by lifecycle streaming events.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResponseMeta {
    pub model: String,
    pub instructions: Option<String>,
    /// Request fields echoed back unchanged.
    pub echo: ResponseEchoFields,
    pub tools: Vec<ResponsesTool>,
    pub tool_choice: ResponseToolChoice,
    pub parallel_tool_calls: bool,
    pub previous_response_id: Option<String>,
    pub reasoning: Option<ResponsesReasoning>,
    pub service_tier: ServiceTier,
    pub top_logprobs: Option<i32>,
    pub text: Option<ResponseTextConfig>,
    pub truncation: ResponseTruncation,
}

/// Lowered responses request plus the response metadata carried by every SSE
/// lifecycle event.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PreparedResponsesRequest {
    pub request_id: String,
    pub meta: ResponseMeta,
    /// Whether reasoning items appear in the output.
    pub include_reasoning: bool,
    /// Maps called tool names back to namespaced functions in the output.
    pub tool_names: ResponsesToolNames,
    pub chat_request: ChatRequest,
}

/// Validate and lower one Responses API request into the internal chat
/// format.
pub(crate) fn prepare_responses_request(
    request: ResponsesRequest,
    lora_resolution: &LoraModelResolution,
    ctx: ResolvedRequestContext,
) -> Result<PreparedResponsesRequest, ApiError> {
    lora_resolution.model_names.check(request.model.as_deref())?;
    validate::validate_request(&request)?;

    let request_id = ctx.request_id.clone();

    let ResponsesRequest {
        model: _,
        mut input,
        instructions,
        mut tools,
        tool_choice,
        parallel_tool_calls,
        max_output_tokens,
        echo,
        previous_response_id,
        previous_input_messages: _,
        prompt: _,
        reasoning,
        include_reasoning,
        service_tier,
        background: _,
        stream,
        temperature,
        watermarking,
        top_p,
        top_k,
        min_p,
        top_logprobs,
        text,
        truncation,
        include: _,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        seed,
        stop,
        ignore_eos,
        skip_special_tokens,
        spaces_between_special_tokens: _,
        include_stop_str_in_output,
        min_tokens,
        logit_bias,
        stop_token_ids,
        thinking_token_budget,
        request_id: _,
        session_id,
        priority,
        cache_salt,
        chat_template_kwargs,
        media_io_kwargs: _,
        mm_processor_kwargs: _,
        enable_response_messages: _,
        structured_outputs,
        kv_transfer_params,
        ec_transfer_params,
        vllm_xargs,
    } = request;

    let response_model = lora_resolution.response_model();

    hoist_additional_tools(&mut input, &mut tools);
    let ConvertedInput {
        messages,
        continue_final,
        loaded_tools,
        tool_search_results,
    } = convert_input(&instructions, input)?;
    let generation_prompt_mode = if continue_final {
        GenerationPromptMode::ContinueFinalAssistant
    } else {
        GenerationPromptMode::StartNewAssistant
    };

    let ConvertedTools {
        request_tools,
        loaded_tools: loaded_chat_tools,
        names: tool_names,
    } = ResponsesToolNames::convert(&tools, &loaded_tools)?;
    // A named choice may select a loaded tool too.
    let shown_tools = request_tools.iter().chain(&loaded_chat_tools).collect_vec();
    let requested_tool_choice = normalize_tool_choice(tool_choice, &shown_tools, &tool_names)?;
    let tool_context = ResolvedToolContext::new_with_tool_search(
        &messages,
        request_tools,
        ToolSearch {
            function_declared: tool_names.is_tool_search(TOOL_SEARCH_NAME),
            loaded_tools: loaded_chat_tools,
            results: tool_search_results,
        },
        requested_tool_choice,
        parallel_tool_calls.unwrap_or(true),
    )
    .map_err(|error| chat_request_error("failed to resolve request tools", error))?;

    let tool_choice_echo = echo_tool_choice(&tool_context);

    let reasoning_effort = reasoning.as_ref().and_then(|reasoning| reasoning.effort);

    // Map the flat Responses `text.format` shape onto the nested
    // chat-completions `response_format` shape before conversion.
    let response_format =
        text.as_ref().and_then(|text| text.format.as_ref()).map(|format| match format {
            ResponseTextFormat::Text => ResponseFormat::Text,
            ResponseTextFormat::JsonObject => ResponseFormat::JsonObject,
            ResponseTextFormat::JsonSchema {
                name,
                description,
                schema,
                strict,
            } => ResponseFormat::JsonSchema {
                json_schema: JsonSchemaFormat {
                    name: name.clone(),
                    description: description.clone(),
                    schema: schema.clone(),
                    strict: *strict,
                },
            },
        });
    if structured_outputs.is_some() && response_format.is_some() {
        bail_invalid_request!(
            param = "structured_outputs",
            "Cannot specify both structured_outputs and text.format"
        );
    }
    let structured_outputs =
        convert_from_response_format(response_format.as_ref(), &structured_outputs)?;
    let response_format_value = response_format
        .as_ref()
        .map(serde_json::to_value)
        .transpose()
        .map_err(|error| {
            ApiError::invalid_request(
                format!("failed to serialize text.format: {error}"),
                Some("text"),
            )
        })?;

    let session_id = resolve_session_id(&ctx, session_id.as_deref(), vllm_xargs.as_ref());
    let truncation = truncation.unwrap_or_default();
    let prompt_truncation = response_prompt_truncation(truncation)?;

    let chat_request = ChatRequest {
        request_id: request_id.clone(),
        messages,
        sampling_params: SamplingParams {
            temperature,
            watermarking,
            top_p,
            top_k,
            seed,
            max_tokens: max_output_tokens,
            min_tokens,
            thinking_token_budget,
            logprobs: None,
            prompt_logprobs: None,
            prompt_logprob_token_ids: None,
            prompt_logprob_start: None,
            min_p,
            frequency_penalty,
            presence_penalty,
            repetition_penalty,
            repetition_detection: None,
            stop_token_ids,
            ignore_eos,
            logit_bias: convert_logit_bias(logit_bias)?,
            allowed_token_ids: None,
            bad_words: None,
            logprob_token_ids: None,
            structured_outputs,
            skip_reading_prefix_cache: None,
            vllm_xargs: merge_kv_transfer_params(
                merge_ec_transfer_params(vllm_xargs, ec_transfer_params.as_ref()),
                kv_transfer_params.as_ref(),
            ),
            ..SamplingParams::default()
        },
        chat_options: ChatOptions {
            generation_prompt_mode,
            chat_template: None,
            reasoning_effort: reasoning_effort.map(|effort| effort.as_str().into()),
            response_format: response_format_value,
            template_kwargs: chat_template_kwargs.unwrap_or_default(),
        },
        tool_context,
        decode_options: TextDecodeOptions {
            skip_special_tokens,
            include_stop_str_in_output,
            stop_strings: stop.map(|stop| stop.into_vec()),
            min_tokens: min_tokens.unwrap_or(0),
            detokenize: true,
        },
        intermediate: stream.unwrap_or(false),
        prompt_truncation,
        priority: ctx.priority.or(priority).unwrap_or(0),
        documents: None,
        cache_salt,
        add_special_tokens: false,
        data_parallel_rank: ctx.data_parallel_rank,
        session_id,
        lora_request: lora_resolution.lora_request.clone(),
        return_prompt_text: false,
    };

    let meta = ResponseMeta {
        model: response_model,
        instructions,
        echo,
        tools,
        tool_choice: tool_choice_echo,
        parallel_tool_calls: parallel_tool_calls.unwrap_or(true),
        previous_response_id,
        reasoning,
        service_tier: service_tier.unwrap_or_default(),
        top_logprobs,
        text,
        truncation,
    };

    Ok(PreparedResponsesRequest {
        request_id,
        meta,
        include_reasoning,
        tool_names,
        chat_request,
    })
}

/// Map Responses API truncation onto the shared chat prompt policy.
///
/// `auto` keeps the newest `max_model_len - 1` prompt tokens, as
/// `truncate_prompt_tokens=-1` does in the Python Responses frontend; the
/// output-token limit is then clamped to the remaining context.
fn response_prompt_truncation(
    truncation: ResponseTruncation,
) -> Result<Option<vllm_text::PromptTruncation>, ApiError> {
    if truncation == ResponseTruncation::Disabled {
        return Ok(None);
    }

    resolve_generation_prompt_truncation(Some(-1), None).map_err(|error| {
        ApiError::invalid_request(
            format!("invalid automatic prompt truncation: {error}"),
            Some("truncation"),
        )
    })
}

/// Resolve the requested tool choice, mirroring the Python
/// `check_tool_usage` validator: without tools, `auto` is normalized to
/// `none` and named function choices are errors; with tools, named choices
/// must exist and resolve to the name the model sees (see
/// [`ResponsesToolNames::resolve_choice`]).
fn normalize_tool_choice(
    tool_choice: Option<ResponseToolChoice>,
    shown_tools: &[&ChatTool],
    tool_names: &ResponsesToolNames,
) -> Result<Option<ChatToolChoice>, ApiError> {
    let Some(tool_choice) = tool_choice else {
        return Ok(None);
    };
    let tools_empty = shown_tools.is_empty();
    Ok(Some(match tool_choice {
        ResponseToolChoice::Value(ToolChoiceValue::None) => ChatToolChoice::None,
        ResponseToolChoice::Value(ToolChoiceValue::Auto) => ChatToolChoice::Auto,
        ResponseToolChoice::Value(ToolChoiceValue::Required) => ChatToolChoice::Required,
        ResponseToolChoice::Object(ResponseToolChoiceObject::Function(FunctionChoice { name })) => {
            if tools_empty {
                bail_invalid_request!(
                    param = "tool_choice",
                    "Tool choice 'function' not found in 'tools' parameter."
                );
            }
            ChatToolChoice::Function {
                name: tool_names.resolve_choice(name, shown_tools)?,
            }
        }
        ResponseToolChoice::Object(ResponseToolChoiceObject::AllowedTools {
            mode,
            tools: allowed,
        }) => ChatToolChoice::AllowedTools {
            mode,
            names: allowed
                .into_iter()
                .map(|tool| match tool {
                    ToolReference::Function { name } => {
                        tool_names.resolve_choice(name, shown_tools)
                    }
                    tool => bail_invalid_request!(
                        param = "tool_choice",
                        "allowed_tools tool `{}` is not supported; only function tools are.",
                        tool.identifier()
                    ),
                })
                .collect::<Result<_, _>>()?,
        },
    }))
}

/// Echoed tool choice in the response, after resolution: without tools the
/// resolved choice is always `none` (Python parity).
fn echo_tool_choice(tool_context: &ResolvedToolContext) -> ResponseToolChoice {
    match &tool_context.tool_choice {
        ChatToolChoice::None => ResponseToolChoice::Value(ToolChoiceValue::None),
        ChatToolChoice::Auto => ResponseToolChoice::Value(ToolChoiceValue::Auto),
        ChatToolChoice::Required => ResponseToolChoice::Value(ToolChoiceValue::Required),
        ChatToolChoice::Function { name } => {
            ResponseToolChoice::Object(ResponseToolChoiceObject::Function(FunctionChoice {
                name: name.clone(),
            }))
        }
        ChatToolChoice::AllowedTools { mode, names } => {
            ResponseToolChoice::Object(ResponseToolChoiceObject::AllowedTools {
                mode: *mode,
                tools: names
                    .iter()
                    .map(|name| ToolReference::Function { name: name.clone() })
                    .collect(),
            })
        }
    }
}

/// Request input lowered into chat messages.
struct ConvertedInput {
    messages: Vec<ChatMessage>,
    /// Whether generation should continue the final assistant message
    /// (Anthropic-style partial completion), mirroring
    /// `should_continue_final_message` in the Python frontend.
    continue_final: bool,
    /// Tools loaded by `tool_search_output` items, in input order.
    loaded_tools: Vec<ResponsesTool>,
    /// The `tool_search_output` items as search results, in input order.
    tool_search_results: Vec<ToolSearchResult>,
}

/// Convert the request input into chat messages.
fn convert_input(
    instructions: &Option<String>,
    input: ResponsesInput,
) -> Result<ConvertedInput, ApiError> {
    let mut messages = Vec::new();
    if let Some(instructions) = instructions
        && !instructions.is_empty()
    {
        messages.push(ChatMessage::system(instructions.clone()));
    }

    let items = match input {
        ResponsesInput::Text(text) => {
            messages.push(ChatMessage::user(text));
            return Ok(ConvertedInput {
                messages,
                continue_final: false,
                loaded_tools: Vec::new(),
                tool_search_results: Vec::new(),
            });
        }
        ResponsesInput::Items(items) => items,
    };

    let continue_final = should_continue_final_message(&items);

    let mut assistant = AssistantTurn::default();
    let mut loaded_tools = Vec::new();
    let mut tool_search_results = Vec::new();
    let mut tool_search_ids = ToolSearchCallIds::new(&items);
    for item in items {
        match item {
            ResponseInputItem::Message(message) => match message.role {
                role @ (ResponseInputRole::System
                | ResponseInputRole::Developer
                | ResponseInputRole::User) => {
                    assistant.flush(&mut messages);
                    let content = convert_content_parts(message.content)?;
                    messages.push(match role {
                        ResponseInputRole::System => ChatMessage::system(content),
                        ResponseInputRole::Developer => ChatMessage::developer(content, None),
                        _ => ChatMessage::user(content),
                    });
                }
                ResponseInputRole::Assistant => {
                    assistant.push_text(&mut messages, assistant_text_blocks(message.content)?);
                }
            },
            ResponseInputItem::FunctionCall(call) => {
                let name = match &call.namespace {
                    Some(namespace) => ToolIdentity {
                        namespace: Some(namespace),
                        name: &call.name,
                    }
                    .flat_name()
                    .into_owned(),
                    None => call.name,
                };
                assistant.push_block(AssistantContentBlock::ToolCall(AssistantToolCall {
                    id: call.call_id,
                    name,
                    arguments: call.arguments,
                }));
            }
            ResponseInputItem::FunctionCallOutput(output) => {
                assistant.flush(&mut messages);
                messages.push(ChatMessage::tool_response(
                    output.output.into_text_content()?,
                    output.call_id,
                ));
            }
            ResponseInputItem::ToolSearchCall(call) => {
                assistant.push_block(AssistantContentBlock::ToolCall(AssistantToolCall {
                    id: tool_search_ids.call(call.call_id, call.id),
                    name: TOOL_SEARCH_NAME.to_string(),
                    arguments: tool_search_arguments(call.arguments),
                }));
            }
            ResponseInputItem::ToolSearchOutput(output) => {
                assistant.flush(&mut messages);
                // Like Python, the result carries the schemas of the tools it
                // loaded, which the prompt's tool list leaves out.
                let tools = loaded_functions(&output.tools)?;
                // Renderers that render tool references get the result as
                // references to these tools instead.
                tool_search_results.push(ToolSearchResult {
                    message_index: messages.len(),
                    tool_names: tools.iter().map(|tool| tool.name.clone()).collect(),
                });
                let call_id = tool_search_ids.output(output.call_id, output.id);
                messages.push(ChatMessage::tool_response(schema_lines(&tools), call_id));
                loaded_tools.extend(output.tools);
            }
            ResponseInputItem::Reasoning(reasoning) => {
                if reasoning.encrypted_content.is_some() {
                    bail_invalid_request!(
                        param = "input",
                        "Encrypted reasoning content is not supported by this frontend."
                    );
                }
                let text = reasoning_content_string(&reasoning);
                if !text.is_empty() {
                    assistant.push_reasoning(&mut messages, text);
                }
            }
            ResponseInputItem::AdditionalTools(_) => {
                unreachable!("additional_tools items are hoisted into the tools before conversion")
            }
            ResponseInputItem::ItemReference {} => {
                bail_invalid_request!(
                    param = "input",
                    "item_reference input items require the Responses API store, which is \
                     not supported by this frontend."
                );
            }
        }
    }
    assistant.flush(&mut messages);
    if messages.is_empty() {
        bail_invalid_request!(param = "input", "input must contain at least one message");
    }
    if continue_final && !matches!(messages.last(), Some(ChatMessage::Assistant { .. })) {
        bail_invalid_request!(
            param = "input",
            "continuing a final assistant item requires non-empty assistant content"
        );
    }

    Ok(ConvertedInput {
        messages,
        continue_final,
        loaded_tools,
        tool_search_results,
    })
}

/// Fills the `call_id`s that `tool_search_call` and `tool_search_output`
/// input items may omit, like Python's `_parse_tool_search_item`, so each call
/// and the result answering it share an id.
struct ToolSearchCallIds {
    /// The `call_id`s that outputs give explicitly.
    answered: HashSet<String>,
    /// Calls that no output answers by `call_id` and no earlier output
    /// without one answered yet, oldest first.
    pending: VecDeque<String>,
}

impl ToolSearchCallIds {
    fn new(items: &[ResponseInputItem]) -> Self {
        let answered = items
            .iter()
            .filter_map(|item| match item {
                ResponseInputItem::ToolSearchOutput(output) => output.call_id.clone(),
                _ => None,
            })
            .filter(|call_id| !call_id.is_empty())
            .collect();
        Self {
            answered,
            pending: VecDeque::new(),
        }
    }

    /// The id of a call: its `call_id`, else its `id`, else a new one.
    fn call(&mut self, call_id: Option<String>, id: Option<String>) -> String {
        let call_id = call_id.or(id).unwrap_or_else(|| format!("tsc_{}", Uuid::new_v4().simple()));
        if !self.answered.contains(&call_id) {
            self.pending.push_back(call_id.clone());
        }
        call_id
    }

    /// The call an output answers: its `call_id`, else the oldest call not
    /// answered yet, else (no such call) its own `id` or a new one.
    fn output(&mut self, call_id: Option<String>, id: Option<String>) -> String {
        call_id
            .or_else(|| self.pending.pop_front())
            .or(id)
            .unwrap_or_else(|| format!("tso_{}", Uuid::new_v4().simple()))
    }
}

/// The `tool_search` call arguments as the JSON text of a tool call, like
/// Python's `tool_search_call_arguments`: a string is kept as is.
fn tool_search_arguments(arguments: Value) -> String {
    match arguments {
        Value::String(arguments) => arguments,
        Value::Null => "{}".to_string(),
        arguments => arguments.to_string(),
    }
}

/// Convert message content into internal chat content.
fn convert_content_parts(content: ResponseMessageContent) -> Result<ChatContent, ApiError> {
    match content {
        ResponseMessageContent::Text(text) => Ok(ChatContent::Text(text)),
        ResponseMessageContent::Parts(parts) => {
            let mut converted = Vec::with_capacity(parts.len());
            for part in parts {
                match part {
                    ResponseInputContentPart::InputText { text }
                    | ResponseInputContentPart::OutputText { text, .. } => {
                        converted.push(ChatContentPart::text(text));
                    }
                    ResponseInputContentPart::Refusal { refusal } => {
                        // Refusals carry refusable-answer text only; keep it
                        // so templates still see the turn.
                        converted.push(ChatContentPart::text(refusal));
                    }
                    ResponseInputContentPart::InputImage {
                        image_url,
                        detail,
                        file_id,
                    } => {
                        if file_id.is_some() {
                            bail_invalid_request!(
                                param = "input",
                                "input_image parts with file_id are not supported; pass \
                                 an image_url instead."
                            );
                        }
                        let Some(image_url) = image_url else {
                            bail_invalid_request!(
                                param = "input",
                                "input_image parts require 'image_url'."
                            );
                        };
                        converted.push(ChatContentPart::ImageUrl {
                            image_url,
                            detail: detail.map(Into::into),
                            uuid: None,
                        });
                    }
                    ResponseInputContentPart::InputAudio { input_audio } => {
                        converted.push(ChatContentPart::InputAudio {
                            data: input_audio.data,
                            format: Some(input_audio.format),
                            uuid: None,
                        });
                    }
                    ResponseInputContentPart::InputFile { .. } => {
                        bail_invalid_request!(
                            param = "input",
                            "input_file parts are not supported by this frontend."
                        );
                    }
                }
            }
            Ok(ChatContent::Parts(converted))
        }
    }
}

/// Accumulates content blocks across consecutive input items belonging to one
/// assistant turn, flushing at turn boundaries.
///
/// Merging rules mirror `_construct_message_from_response_item` in the Python
/// frontend: a text item starts a new assistant turn when the pending turn
/// already has visible text, a reasoning item starts a new turn when the
/// pending turn already has reasoning, and function calls always merge.
#[derive(Default)]
struct AssistantTurn {
    blocks: Vec<AssistantContentBlock>,
}

impl AssistantTurn {
    /// Push the text blocks of one assistant message item.
    fn push_text(&mut self, messages: &mut Vec<ChatMessage>, blocks: Vec<AssistantContentBlock>) {
        if self
            .blocks
            .iter()
            .any(|block| matches!(block, AssistantContentBlock::Text { .. }))
        {
            self.flush(messages);
        }
        self.blocks.extend(blocks);
    }

    fn push_reasoning(&mut self, messages: &mut Vec<ChatMessage>, text: String) {
        if self
            .blocks
            .iter()
            .any(|block| matches!(block, AssistantContentBlock::Reasoning { .. }))
        {
            self.flush(messages);
        }
        self.push_block(AssistantContentBlock::Reasoning { text });
    }

    fn push_block(&mut self, block: AssistantContentBlock) {
        self.blocks.push(block);
    }

    /// Flush the pending assistant turn into the message list if non-empty.
    fn flush(&mut self, messages: &mut Vec<ChatMessage>) {
        if self.blocks.is_empty() {
            return;
        }
        messages.push(ChatMessage::assistant_blocks(std::mem::take(
            &mut self.blocks,
        )));
    }
}

/// Extract the reasoning text from one reasoning input item, mirroring the
/// Python converter: prefer full `content`, fall back to the first summary
/// text with a warning.
fn reasoning_content_string(reasoning: &ResponseInputReasoning) -> String {
    if let Some(content) = &reasoning.content
        && let Some(first) = content.first()
    {
        return first.text().to_string();
    }
    if let Some(summary) = &reasoning.summary
        && let Some(first) = summary.first()
    {
        warn!(
            item_id = reasoning.id.as_deref().unwrap_or_default(),
            "Using summary text as reasoning content; use content instead"
        );
        return first.text().to_string();
    }
    String::new()
}

/// Lower the content of an assistant message item into one text block per
/// part, as chat completions does, so the renderer joins them. Python's
/// converter keeps only the first part.
fn assistant_text_blocks(
    content: ResponseMessageContent,
) -> Result<Vec<AssistantContentBlock>, ApiError> {
    let texts = match content {
        ResponseMessageContent::Text(text) => vec![text],
        ResponseMessageContent::Parts(parts) => parts
            .into_iter()
            .map(|part| -> Result<String, ApiError> {
                match part {
                    ResponseInputContentPart::InputText { text }
                    | ResponseInputContentPart::OutputText { text, .. }
                    // Refusals are answer text; keep them so templates still see the turn.
                    | ResponseInputContentPart::Refusal { refusal: text } => Ok(text),
                    other => bail_invalid_request!(
                        param = "input",
                        "assistant input items only support text content; got part type '{}'",
                        part_type_name(&other)
                    ),
                }
            })
            .try_collect()?,
    };
    // An item with no parts still makes an assistant turn, as before.
    if texts.is_empty() {
        return Ok(vec![AssistantContentBlock::Text {
            text: String::new(),
        }]);
    }
    Ok(texts.into_iter().map(|text| AssistantContentBlock::Text { text }).collect())
}

impl ResponseMessageContent {
    /// Lower `function_call_output` content, keeping its text parts so the
    /// renderer joins them as for a chat tool message; non-text parts are
    /// rejected (tool outputs support text only in this frontend).
    fn into_text_content(self) -> Result<ChatContent, ApiError> {
        match self {
            Self::Text(text) => Ok(ChatContent::Text(text)),
            Self::Parts(parts) => parts
                .into_iter()
                .map(|part| -> Result<ChatContentPart, ApiError> {
                    match part {
                        ResponseInputContentPart::InputText { text }
                        | ResponseInputContentPart::OutputText { text, .. } => {
                            Ok(ChatContentPart::text(text))
                        }
                        other => bail_invalid_request!(
                            param = "input",
                            "function_call_output only supports text content parts; got part type \
                         '{}'",
                            part_type_name(&other)
                        ),
                    }
                })
                .try_collect()
                .map(ChatContent::Parts),
        }
    }
}

/// Build the `usage` block of a completed response.
pub(crate) fn build_usage(usage: &vllm_chat::ChatTokenUsage) -> ResponseUsage {
    ResponseUsage {
        input_tokens: usage.prompt_token_count,
        input_tokens_details: InputTokensDetails {
            cached_tokens: usage.prompt_cache_usage.cached_token_count,
            cache_write_tokens: usage.prompt_cache_usage.cache_creation_token_count,
            input_tokens_per_turn: vec![],
            cached_tokens_per_turn: vec![],
        },
        output_tokens: usage.output_token_count,
        output_tokens_details: OutputTokensDetails {
            reasoning_tokens: usage.reasoning_tokens,
            tool_output_tokens: 0,
            output_tokens_per_turn: vec![],
            tool_output_tokens_per_turn: vec![],
        },
        total_tokens: usage.prompt_token_count + usage.output_token_count,
    }
}

/// Build the in-progress response object of one request. The lifecycle
/// events and the final response all start from it.
pub(crate) fn build_response(
    ResponseMeta {
        model,
        instructions,
        echo,
        tools,
        tool_choice,
        parallel_tool_calls,
        previous_response_id,
        reasoning,
        service_tier,
        top_logprobs,
        text,
        truncation,
    }: ResponseMeta,
    sampling: EffectiveSampling,
    request_id: String,
    created_at: u64,
) -> ResponsesResponse {
    ResponsesResponse {
        id: request_id,
        object: ResponseObject,
        created_at,
        status: ResponseItemStatus::InProgress,
        error: None,
        background: false,
        incomplete_details: None,
        instructions,
        max_output_tokens: sampling.max_tokens,
        echo,
        model,
        output: vec![],
        parallel_tool_calls,
        previous_response_id,
        prompt: None,
        reasoning,
        service_tier,
        temperature: sampling.temperature,
        text,
        tool_choice,
        tools,
        top_p: sampling.top_p,
        top_logprobs,
        truncation,
        usage: None,
        metrics: None,
        presence_penalty: sampling.presence_penalty,
        frequency_penalty: sampling.frequency_penalty,
        kv_transfer_params: None,
        ec_transfer_params: None,
    }
}

/// Return the wire `type` name of one input content part for error messages.
fn part_type_name(part: &ResponseInputContentPart) -> &'static str {
    match part {
        ResponseInputContentPart::InputText { .. } => "input_text",
        ResponseInputContentPart::InputImage { .. } => "input_image",
        ResponseInputContentPart::InputAudio { .. } => "input_audio",
        ResponseInputContentPart::InputFile { .. } => "input_file",
        ResponseInputContentPart::OutputText { .. } => "output_text",
        ResponseInputContentPart::Refusal { .. } => "refusal",
    }
}

/// Determine whether the final input item is a partial assistant message or
/// reasoning item that generation should continue.
///
/// Mirrors `should_continue_final_message` in the Python frontend.
fn should_continue_final_message(items: &[ResponseInputItem]) -> bool {
    let partial = |status: Option<ResponseItemStatus>| {
        matches!(
            status,
            Some(ResponseItemStatus::InProgress | ResponseItemStatus::Incomplete)
        )
    };
    match items.last() {
        Some(ResponseInputItem::Reasoning(reasoning)) => partial(reasoning.status),
        Some(ResponseInputItem::Message(message)) => {
            message.role == ResponseInputRole::Assistant && partial(message.status)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use serde_json::{Value, json};
    use vllm_chat::{AllowedToolsMode, ChatTokenUsage, ChatTool, InputAudioFormat};
    use vllm_llm::TokenUsage;

    use super::*;
    use crate::model_names::ServedModelNames;

    #[test]
    fn responses_function_tool_defaults_parameters_to_null() {
        let Ok(ResponsesTool::Function(function)) = serde_json::from_value(json!({
            "type": "function",
            "name": "lookup",
        })) else {
            panic!("deserialize function tool");
        };

        assert_eq!(ChatTool::from(function).parameters, Value::Null);
    }

    #[test]
    fn namespace_tools_reach_the_model_by_their_flat_names() {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": [
                {"role": "user", "content": "Who is Ada?"},
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_contact",
                    "namespace": "crm",
                    "arguments": "{\"name\":\"Ada\"}"
                },
                {"type": "function_call_output", "call_id": "call_1", "output": "found"}
            ],
            "tools": [{
                "type": "namespace",
                "name": "crm",
                "description": "CRM tools.",
                "tools": [{"type": "function", "name": "get_contact"}]
            }],
            "tool_choice": {"type": "function", "name": "get_contact"}
        }))
        .expect("deserialize request");
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };

        let prepared = prepare_responses_request(request, &served, Default::default())
            .expect("prepare request");

        let tool_context = &prepared.chat_request.tool_context;
        let names = tool_context.initial_tools.iter().map(|tool| tool.name.as_str());
        assert_eq!(names.collect::<Vec<_>>(), ["crm__get_contact"]);
        let flat_choice = ChatToolChoice::Function {
            name: "crm__get_contact".to_string(),
        };
        assert_eq!(tool_context.tool_choice, flat_choice);
        assert_eq!(
            prepared.meta.tool_choice,
            ResponseToolChoice::Object(ResponseToolChoiceObject::Function(FunctionChoice {
                name: "crm__get_contact".to_string(),
            }))
        );
        let ChatMessage::Assistant { content } = &prepared.chat_request.messages[1] else {
            panic!("assistant turn: {:?}", prepared.chat_request.messages);
        };
        assert!(
            matches!(
                content.as_slice(),
                [AssistantContentBlock::ToolCall(call)] if call.name == "crm__get_contact"
            ),
            "{content:?}"
        );
    }

    /// Allowed function names resolve like a named choice, the tools all stay
    /// in the prompt, and the resolved choice is echoed.
    #[test]
    fn allowed_tools_choice_resolves_names_and_keeps_every_tool() {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": "Who is Ada?",
            "tools": [
                {"type": "function", "name": "get_weather"},
                {
                    "type": "namespace",
                    "name": "crm",
                    "description": "CRM tools.",
                    "tools": [{"type": "function", "name": "get_contact"}]
                }
            ],
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "get_contact"}]
            }
        }))
        .expect("deserialize request");
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };

        let prepared = prepare_responses_request(request, &served, Default::default())
            .expect("prepare request");

        let tool_context = &prepared.chat_request.tool_context;
        let names = tool_context.initial_tools.iter().map(|tool| tool.name.as_str());
        assert_eq!(
            names.collect::<Vec<_>>(),
            ["get_weather", "crm__get_contact"]
        );
        assert_eq!(
            tool_context.tool_choice,
            ChatToolChoice::AllowedTools {
                mode: AllowedToolsMode::Required,
                names: vec!["crm__get_contact".to_string()],
            }
        );
        expect![[r#"{"type":"allowed_tools","mode":"required","tools":[{"type":"function","name":"crm__get_contact"}]}"#]].assert_eq(&serde_json::to_string(&prepared.meta.tool_choice).unwrap());
    }

    #[test]
    fn allowed_tools_choice_rejects_unsupported_tool_types() {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": "hi",
            "tools": [{"type": "function", "name": "get_weather"}],
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "mcp", "server_label": "deepwiki"}]
            }
        }))
        .expect("deserialize request");
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };

        let Err(error) = prepare_responses_request(request, &served, Default::default()) else {
            panic!("mcp tools are not supported");
        };
        expect![[r#"
            InvalidRequest {
                message: "allowed_tools tool `mcp:deepwiki` is not supported; only function tools are.",
                param: Some(
                    "tool_choice",
                ),
            }
        "#]].assert_debug_eq(&error);
    }

    #[test]
    fn additional_tools_items_reach_the_model_like_tools() {
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };
        let prepare = |tool_choice: Option<Value>| {
            let mut request = json!({
                "input": [
                    {
                        "type": "additional_tools",
                        "role": "developer",
                        "tools": [{
                            "type": "namespace",
                            "name": "clock",
                            "description": "",
                            "tools": [{"type": "function", "name": "sleep"}]
                        }]
                    },
                    {"role": "user", "content": "hi"}
                ],
            });
            if let Some(tool_choice) = tool_choice {
                request["tool_choice"] = tool_choice;
            }
            let request = serde_json::from_value(request).expect("deserialize request");
            prepare_responses_request(request, &served, Default::default())
                .expect("prepare request")
        };

        let prepared = prepare(None);
        assert_eq!(prepared.chat_request.messages, [ChatMessage::user("hi")]);
        let tool_context = &prepared.chat_request.tool_context;
        let names = tool_context.initial_tools.iter().map(|tool| tool.name.as_str());
        assert_eq!(names.collect::<Vec<_>>(), ["clock__sleep"]);
        // Tool choice is resolved against the hoisted tools, or it would
        // become `none` for a request without top-level `tools`.
        assert_eq!(tool_context.tool_choice, ChatToolChoice::Auto);
        assert!(
            matches!(&prepared.meta.tools[..], [ResponsesTool::Namespace(namespace)] if namespace.name == "clock"),
            "{:?}",
            prepared.meta.tools
        );

        let resolved =
            |tool_choice| prepare(Some(tool_choice)).chat_request.tool_context.tool_choice;
        assert_eq!(resolved(json!("required")), ChatToolChoice::Required);
        assert_eq!(
            resolved(json!({"type": "function", "name": "sleep"})),
            ChatToolChoice::Function {
                name: "clock__sleep".to_string()
            }
        );
    }

    /// A Codex-shaped client tool search turn (the shapes of Python's
    /// `TestClientToolSearch`): the search tool is a `tool_search` function,
    /// the call is an assistant tool call, and the output is a tool result
    /// carrying the loaded tools' schemas, byte for byte as Python writes it.
    /// The loaded tools can be called but stay out of the listed tools.
    #[test]
    fn tool_search_items_lower_to_a_call_and_schema_lines() {
        let get_pr_diff = json!({
            "type": "function",
            "name": "get_pr_diff",
            "description": "Fetch a pull request diff.",
            "defer_loading": true,
            "parameters": {"type": "object", "properties": {"pr_number": {"type": "integer"}}}
        });
        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": [
                {"role": "user", "content": "diff of PR 1"},
                {
                    "type": "tool_search_call",
                    "id": "tsc_1",
                    "call_id": "call_ts1",
                    "execution": "client",
                    "status": "completed",
                    "arguments": {"query": "pull request diff"}
                },
                {
                    "type": "tool_search_output",
                    "id": "tso_1",
                    "call_id": "call_ts1",
                    "execution": "client",
                    "status": "completed",
                    "tools": [
                        {
                            "type": "namespace",
                            "name": "mcp__github",
                            "description": "GitHub.",
                            "tools": [get_pr_diff]
                        },
                        {"type": "function", "name": "lookup"}
                    ]
                }
            ],
            "tools": [
                {
                    "type": "tool_search",
                    "execution": "client",
                    "description": "Search deferred tools.",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}
                },
                {"type": "function", "name": "lookup"}
            ]
        }))
        .expect("deserialize request");
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };

        let prepared = prepare_responses_request(request, &served, Default::default())
            .expect("prepare request");

        let names =
            |tools: &[ChatTool]| tools.iter().map(|tool| tool.name.clone()).collect::<Vec<_>>();
        assert_eq!(
            names(prepared.chat_request.tools()),
            ["tool_search", "lookup"]
        );
        assert_eq!(
            names(&prepared.chat_request.callable_tools()),
            ["tool_search", "lookup", "mcp__github__get_pr_diff"]
        );
        assert_eq!(
            prepared.chat_request.tool("tool_search").unwrap().description.as_deref(),
            Some("Search deferred tools.")
        );
        assert_eq!(
            prepared.chat_request.messages[1..],
            [
                ChatMessage::assistant_blocks(vec![AssistantContentBlock::ToolCall(
                    AssistantToolCall {
                        id: "call_ts1".to_string(),
                        name: "tool_search".to_string(),
                        arguments: r#"{"query":"pull request diff"}"#.to_string(),
                    }
                )]),
                ChatMessage::tool_response(
                    r#"{"name": "mcp__github__get_pr_diff", "parameters": {"type": "object", "properties": {"pr_number": {"type": "integer"}}}, "type": "function", "description": "Fetch a pull request diff."}
{"name": "lookup", "type": "function"}"#,
                    "call_ts1",
                ),
            ]
        );
        assert!(prepared.tool_names.is_tool_search("tool_search"));
        assert!(prepared.chat_request.tool_context.tool_search.function_declared);
        assert_eq!(
            prepared.tool_names.decode("mcp__github__get_pr_diff"),
            ToolIdentity {
                namespace: Some("mcp__github"),
                name: "get_pr_diff",
            }
        );
    }

    /// Codex review regressions: a named choice may select a loaded tool, by
    /// its name or its namespace-local name (a tool two searches returned is
    /// one tool), and a loaded tool whose flat name repeats a request tool
    /// keeps the request tool's identity.
    #[test]
    fn loaded_tools_are_choosable_and_keep_first_identities() {
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };
        let request = |choice: &str| -> ResponsesRequest {
            serde_json::from_value(json!({
                "input": [
                    {"role": "user", "content": "hi"},
                    {"type": "tool_search_call", "call_id": "call_ts1", "execution": "client",
                     "arguments": {}},
                    {"type": "tool_search_output", "call_id": "call_ts1", "execution": "client",
                     "tools": [
                        {"type": "function", "name": "lookup"},
                        {"type": "namespace", "name": "a", "description": "",
                         "tools": [{"type": "function", "name": "b__c"}]},
                        {"type": "namespace", "name": "mcp__github", "description": "",
                         "tools": [{"type": "function", "name": "get_pr_diff"}]}
                     ]},
                    // A second search returning the same tool is no ambiguity.
                    {"type": "tool_search_call", "call_id": "call_ts2", "execution": "client",
                     "arguments": {}},
                    {"type": "tool_search_output", "call_id": "call_ts2", "execution": "client",
                     "tools": [
                        {"type": "namespace", "name": "mcp__github", "description": "",
                         "tools": [{"type": "function", "name": "get_pr_diff"}]}
                     ]}
                ],
                "tools": [
                    {"type": "tool_search", "execution": "client"},
                    {"type": "function", "name": "a__b__c"}
                ],
                "tool_choice": {"type": "function", "name": choice}
            }))
            .expect("deserialize request")
        };

        for (choice, resolved) in [
            ("lookup", "lookup"),
            ("get_pr_diff", "mcp__github__get_pr_diff"),
        ] {
            let prepared = prepare_responses_request(request(choice), &served, Default::default())
                .expect("prepare request");
            assert_eq!(
                prepared.chat_request.tool_context.tool_choice,
                ChatToolChoice::Function {
                    name: resolved.to_string()
                }
            );
            assert_eq!(
                prepared.tool_names.decode("a__b__c"),
                ToolIdentity {
                    namespace: None,
                    name: "a__b__c",
                }
            );
        }
    }

    /// A tool search the server would execute is a 400, since this frontend
    /// executes no tools. Server-executed items in the history only replay
    /// what happened, so they lower like client-executed ones, as in Python.
    #[test]
    fn server_tool_search_is_rejected_but_its_history_replays() {
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };
        let prepare = |item: Option<Value>, tools: Value| {
            let mut input = vec![json!({"role": "user", "content": "hi"})];
            input.extend(item);
            let request = serde_json::from_value(json!({"input": input, "tools": tools}))
                .expect("deserialize request");
            prepare_responses_request(request, &served, Default::default())
        };
        let nested_search = json!({
            "type": "tool_search_output", "call_id": "call_ts1", "execution": "client",
            "tools": [{"type": "tool_search", "execution": "client"}]
        });
        for (item, tools, expected) in [
            (
                None,
                json!([{"type": "tool_search"}]),
                expect![
                    "Only client-executed tool search is supported; set `execution` to \"client\"."
                ],
            ),
            (
                Some(nested_search),
                json!([]),
                expect!["tool_search_output can load only function and namespace tools."],
            ),
        ] {
            let error = prepare(item, tools).unwrap_err();
            assert_eq!(error.status_code(), axum::http::StatusCode::BAD_REQUEST);
            expected.assert_eq(&error.to_error_response().error.message);
        }

        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "tool_search_call", "call_id": "call_ts1", "execution": "server",
                 "arguments": {"query": "lookup"}},
                {"type": "tool_search_output", "call_id": "call_ts1", "execution": "server",
                 "tools": [{"type": "function", "name": "lookup"}]}
            ]
        }))
        .expect("deserialize request");
        let prepared = prepare_responses_request(request, &served, Default::default())
            .expect("prepare request");
        assert_eq!(
            prepared.chat_request.messages[1..],
            [
                ChatMessage::assistant_blocks(vec![AssistantContentBlock::ToolCall(
                    AssistantToolCall {
                        id: "call_ts1".to_string(),
                        name: "tool_search".to_string(),
                        arguments: r#"{"query":"lookup"}"#.to_string(),
                    }
                )]),
                ChatMessage::tool_response(r#"{"name": "lookup", "type": "function"}"#, "call_ts1"),
            ]
        );
    }

    /// Like Python's `_parse_tool_search_item`: a call without `call_id` uses
    /// its `id` (or a new one), and an output without `call_id` answers the
    /// oldest call that no output answers by `call_id`.
    #[test]
    fn tool_search_outputs_without_call_ids_answer_calls_in_order() {
        let call = |query: &str| json!({"type": "tool_search_call", "arguments": {"query": query}});
        let output = |name: &str| json!({"type": "tool_search_output", "tools": [{"type": "function", "name": name}]});
        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "tool_search_call", "call_id": "call_a", "arguments": {"query": "a"}},
                call("b"),
                {"type": "tool_search_call", "id": "tsc_c", "arguments": {"query": "c"}},
                output("b"),
                {"type": "tool_search_output", "call_id": "call_a",
                 "tools": [{"type": "function", "name": "a"}]},
                output("c"),
            ],
            "tools": [{"type": "tool_search", "execution": "client"}]
        }))
        .expect("deserialize request");
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };

        let prepared = prepare_responses_request(request, &served, Default::default())
            .expect("prepare request");

        let messages = &prepared.chat_request.messages;
        let ChatMessage::Assistant { content } = &messages[1] else {
            panic!("assistant turn: {messages:?}");
        };
        let call_ids = content
            .iter()
            .map(|block| match block {
                AssistantContentBlock::ToolCall(call) => call.id.as_str(),
                block => panic!("not a tool call: {block:?}"),
            })
            .collect::<Vec<_>>();
        let [a, b, c] = call_ids[..] else {
            panic!("three calls: {call_ids:?}");
        };
        assert_eq!((a, c), ("call_a", "tsc_c"));
        assert!(b.starts_with("tsc_"), "{b}");
        let answered = messages[2..]
            .iter()
            .map(|message| match message {
                ChatMessage::ToolResponse { tool_call_id, .. } => tool_call_id.as_str(),
                message => panic!("not a tool response: {message:?}"),
            })
            .collect::<Vec<_>>();
        assert_eq!(answered, [b, a, c]);
    }

    /// Like Python's `check_tool_search_tools`: one tool search tool, and no
    /// function of the same name next to it. A namespace function named
    /// `tool_search` is called by its flat name, so it does not conflict.
    #[test]
    fn tool_search_tool_conflicts_are_rejected() {
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };
        let prepare = |tools: Value| {
            let request = serde_json::from_value(json!({"input": "hi", "tools": tools}))
                .expect("deserialize request");
            prepare_responses_request(request, &served, Default::default())
        };
        let search = json!({"type": "tool_search", "execution": "client"});

        for tools in [
            json!([search, search]),
            json!([search, {"type": "function", "name": "tool_search"}]),
        ] {
            let error = prepare(tools).unwrap_err();
            assert_eq!(error.status_code(), axum::http::StatusCode::BAD_REQUEST);
            expect!["duplicate tool name `tool_search`"]
                .assert_eq(&error.to_error_response().error.message);
        }
        prepare(json!([search, {
            "type": "namespace", "name": "catalog", "description": "",
            "tools": [{"type": "function", "name": "tool_search"}]
        }]))
        .expect("a namespace function named tool_search");
    }

    /// Like Python's `_undeclared_tools`: a loaded tool never replaces a shown
    /// one, whether the request, an `additional_tools` item, the tool search
    /// function, or an earlier loaded tool of another identity shows that
    /// name.
    #[test]
    fn loaded_tools_never_shadow_shown_names() {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": [
                {"type": "additional_tools", "role": "developer",
                 "tools": [{"type": "function", "name": "open_issue"}]},
                {"role": "user", "content": "hi"},
                {"type": "tool_search_call", "call_id": "call_ts1", "arguments": {}},
                {"type": "tool_search_output", "call_id": "call_ts1", "tools": [
                    {"type": "function", "name": "tool_search", "description": "loaded"},
                    {"type": "function", "name": "jira_search", "description": "loaded"},
                    {"type": "function", "name": "open_issue", "description": "loaded"},
                    {"type": "function", "name": "gh__open_pr", "description": "loaded first"},
                    {"type": "namespace", "name": "gh", "description": "",
                     "tools": [{"type": "function", "name": "open_pr", "description": "loaded"}]}
                ]}
            ],
            "tools": [
                {"type": "tool_search", "execution": "client"},
                {"type": "function", "name": "jira_search", "description": "declared"}
            ]
        }))
        .expect("deserialize request");
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };

        let prepared = prepare_responses_request(request, &served, Default::default())
            .expect("prepare request");

        let tools = prepared
            .chat_request
            .callable_tools()
            .iter()
            .map(|tool| {
                (
                    tool.name.clone(),
                    tool.description.clone().unwrap_or_default(),
                )
            })
            .collect::<Vec<_>>();
        let tool = |name: &str, description: &str| (name.to_string(), description.to_string());
        assert_eq!(
            tools,
            [
                tool(
                    "tool_search",
                    "Search for tools that are not loaded yet and load the matching ones."
                ),
                tool("jira_search", "declared"),
                tool("open_issue", ""),
                tool("gh__open_pr", "loaded first"),
            ]
        );
        assert_eq!(
            prepared.tool_names.decode("gh__open_pr"),
            ToolIdentity {
                namespace: None,
                name: "gh__open_pr",
            }
        );
    }

    /// Like Python's merge of repeated search results: a tool loaded again
    /// takes its latest definition, in its first place.
    #[test]
    fn a_tool_loaded_again_takes_its_latest_definition() {
        let lookup = |description: &str| {
            json!({"type": "namespace", "name": "dict", "description": "",
                   "tools": [{"type": "function", "name": "lookup", "description": description}]})
        };
        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "tool_search_call", "call_id": "call_ts1", "arguments": {}},
                {"type": "tool_search_output", "call_id": "call_ts1",
                 "tools": [lookup("first"), {"type": "function", "name": "other"}]},
                {"type": "tool_search_call", "call_id": "call_ts2", "arguments": {}},
                {"type": "tool_search_output", "call_id": "call_ts2", "tools": [lookup("latest")]}
            ],
            "tools": [{"type": "tool_search", "execution": "client"}]
        }))
        .expect("deserialize request");
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };

        let prepared = prepare_responses_request(request, &served, Default::default())
            .expect("prepare request");

        let tools = prepared
            .chat_request
            .callable_tools()
            .iter()
            .map(|tool| (tool.name.clone(), tool.description.clone()))
            .collect::<Vec<_>>();
        assert_eq!(
            tools[1..],
            [
                ("dict__lookup".to_string(), Some("latest".to_string())),
                ("other".to_string(), None)
            ]
        );
        assert_eq!(
            prepared.tool_names.decode("dict__lookup"),
            ToolIdentity {
                namespace: Some("dict"),
                name: "lookup",
            }
        );
    }

    #[test]
    fn usage_preserves_reasoning_and_prompt_cache_token_counts() {
        let usage = build_usage(&ChatTokenUsage {
            engine: TokenUsage {
                prompt_token_count: 5,
                output_token_count: 7,
                prompt_cache_usage: vllm_llm::PromptCacheUsage {
                    cached_token_count: 3,
                    cache_creation_token_count: 4,
                },
            },
            reasoning_tokens: 2,
        });

        assert_eq!(usage.input_tokens_details.cached_tokens, 3);
        assert_eq!(usage.input_tokens_details.cache_write_tokens, 4);
        assert_eq!(usage.output_tokens_details.reasoning_tokens, 2);
        assert_eq!(usage.total_tokens, 12);
    }

    #[test]
    fn auto_truncation_uses_the_shared_input_budget_policy() {
        assert!(response_prompt_truncation(ResponseTruncation::Disabled).unwrap().is_none());
        assert_eq!(
            response_prompt_truncation(ResponseTruncation::Auto).unwrap(),
            Some(vllm_text::PromptTruncation {
                limit: vllm_text::PromptTruncationLimit::InputBudget,
                side: vllm_text::TruncationSide::Left,
            })
        );
    }

    #[test]
    fn text_parts_reach_the_renderer_as_parts() {
        let input = serde_json::from_value(json!([
            {"role": "user", "content": "What is the weather?"},
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Let me check."},
                    {"type": "output_text", "text": "One moment."}
                ]
            },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": "{}"
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [
                    {"type": "input_text", "text": "Sunny"},
                    {"type": "input_text", "text": "25C"}
                ]
            }
        ]))
        .expect("deserialize Responses input");

        let ConvertedInput { messages, .. } =
            convert_input(&None, input).expect("convert Responses input");
        assert_eq!(
            messages[1..],
            [
                ChatMessage::assistant_blocks(vec![
                    AssistantContentBlock::Text {
                        text: "Let me check.".to_string()
                    },
                    AssistantContentBlock::Text {
                        text: "One moment.".to_string()
                    },
                    AssistantContentBlock::ToolCall(AssistantToolCall {
                        id: "call_1".to_string(),
                        name: "get_weather".to_string(),
                        arguments: "{}".to_string(),
                    }),
                ]),
                ChatMessage::tool_response(
                    ChatContent::Parts(vec![
                        ChatContentPart::text("Sunny"),
                        ChatContentPart::text("25C"),
                    ]),
                    "call_1",
                ),
            ]
        );
    }

    #[test]
    fn input_audio_requires_an_openai_format_name() {
        for input_audio in [
            json!({"data": "dGVzdA=="}),
            json!({"data": "dGVzdA==", "format": "WAV"}),
            json!({"data": "dGVzdA==", "format": "flac"}),
        ] {
            let content = json!([{"type": "input_audio", "input_audio": input_audio}]);
            assert!(
                serde_json::from_value::<Vec<ResponseInputContentPart>>(content).is_err(),
                "{input_audio} must be rejected"
            );
        }
    }

    #[test]
    fn input_audio_uses_the_nested_responses_wire_shape() {
        let content = serde_json::from_value(json!([
            {
                "type": "input_audio",
                "input_audio": {
                    "data": "dGVzdA==",
                    "format": "wav"
                }
            }
        ]))
        .expect("deserialize Responses audio content");

        let converted = convert_content_parts(content).expect("convert Responses audio content");
        assert_eq!(
            converted,
            ChatContent::Parts(vec![ChatContentPart::InputAudio {
                data: "dGVzdA==".to_string(),
                format: Some(InputAudioFormat::Wav),
                uuid: None,
            }])
        );
    }

    #[test]
    fn input_image_detail_reads_null_as_omitted_and_original_as_high() {
        let content = serde_json::from_value(json!([
            {"type": "input_image", "image_url": "u"},
            {"type": "input_image", "image_url": "u", "detail": null},
            {"type": "input_image", "image_url": "u", "detail": "original"}
        ]))
        .expect("deserialize Responses image content");

        let converted = convert_content_parts(content).expect("convert Responses image content");
        let image = |detail| ChatContentPart::ImageUrl {
            image_url: "u".to_string(),
            detail,
            uuid: None,
        };
        assert_eq!(
            converted,
            ChatContent::Parts(vec![
                image(None),
                image(None),
                image(Some(llm_multimodal::ImageDetail::High))
            ])
        );
    }
}
