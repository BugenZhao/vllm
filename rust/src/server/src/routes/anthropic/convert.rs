// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashSet;

use serde_json::{Value, json};
use thiserror_ext::AsReport as _;
use vllm_chat::{
    AssistantContentBlock, AssistantToolCall, ChatContent, ChatContentPart, ChatMessage,
    ChatOptions, ChatRequest, ChatTool, ChatToolChoice, EffortValue, GenerationPromptMode,
    ResolvedToolContext, SamplingParams,
};
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputsParams;

use super::types::{
    AssistantContent, AssistantInputBlock, ClientTool, ImageSource, InputMessage, MessagesInput,
    MessagesRequest, OutputConfig, OutputEffort, OutputFormat, SystemBlock, SystemContent,
    TextBlock, TextContent, ThinkingConfig, ToolAddition, ToolChoice, ToolChoiceKind, ToolRemoval,
    ToolResultBlock, ToolResultContent, UserContent, UserInputBlock,
};
use super::validate::{validate_messages_input, validate_messages_request};
use crate::error::{ApiError, chat_request_error, invalid_request};
use crate::lora::LoraModelResolution;
use crate::routes::openai::utils::types::VllmXargs;
use crate::utils::{
    ResolvedRequestContext, merge_ec_transfer_params, merge_kv_transfer_params, resolve_session_id,
};

pub(super) fn prepare_messages_request(
    body: MessagesRequest,
    model: &LoraModelResolution,
    mut request_context: ResolvedRequestContext,
) -> Result<ChatRequest, ApiError> {
    validate_messages_request(&body)?;
    request_context.session_id = resolve_session_id(
        &request_context,
        None,
        body.vllm_xargs.as_ref().map(VllmXargs::as_map),
    );
    let mut request = prepare_chat_request(body.input, model, request_context)?;
    request.sampling_params.max_tokens = Some(body.max_tokens);
    request.sampling_params.min_tokens = body.min_tokens;
    request.sampling_params.temperature = body.temperature;
    request.sampling_params.top_p = body.top_p;
    request.sampling_params.top_k = body.top_k;
    request.sampling_params.watermarking = body.watermarking;
    request.sampling_params.vllm_xargs = merge_kv_transfer_params(
        merge_ec_transfer_params(
            body.vllm_xargs.map(VllmXargs::into_inner),
            body.ec_transfer_params.as_ref(),
        ),
        body.kv_transfer_params.as_ref(),
    );
    request.decode_options.stop_strings = body.stop_sequences;
    request.decode_options.min_tokens = body.min_tokens.unwrap_or(0);
    request.intermediate = body.stream == Some(true);
    request.cache_salt = body.cache_salt;
    Ok(request)
}

pub(super) fn prepare_chat_request(
    mut input: MessagesInput,
    model: &LoraModelResolution,
    request_context: ResolvedRequestContext,
) -> Result<ChatRequest, ApiError> {
    input.strip_system_billing_headers();
    validate_messages_input(&input)?;
    model.model_names.check(Some(&input.model))?;
    let OutputConfig { effort, format } = input.output_config.unwrap_or_default();
    let (response_format, structured_outputs) = match format {
        Some(OutputFormat::JsonSchema { schema }) => {
            let params = StructuredOutputsParams::json(Value::Object(schema));
            params.validate().map_err(|error| {
                ApiError::invalid_request(error.to_report_string(), Some("output_config.format"))
            })?;
            let schema = params.constraint.as_json().expect("constructed with a JSON schema");
            let format = json!({
                "type": "json_schema",
                "json_schema": {"name": "json_schema", "schema": schema},
            });
            (Some(format), Some(params))
        }
        None => (None, None),
    };
    let reasoning_effort = effort.map(EffortValue::from);
    let (reasoning_effort, thinking_token_budget) = match input.thinking {
        Some(ThinkingConfig::Disabled | ThinkingConfig::BetweenTools) => {
            (Some("none".into()), None)
        }
        Some(ThinkingConfig::Enabled { budget_tokens, .. }) => {
            (reasoning_effort, Some(budget_tokens))
        }
        Some(ThinkingConfig::Adaptive { .. }) | None => (reasoning_effort, None),
    };
    let mut messages = Vec::new();
    if let Some(system) = input.system {
        let text = match system {
            TextContent::Text(text) => text,
            TextContent::Blocks(blocks) => {
                blocks.into_iter().map(|TextBlock::Text { text, .. }| text).collect()
            }
        };
        if !text.is_empty() {
            messages.push(ChatMessage::system(text));
        }
    }
    let mut tool_changes = Vec::new();
    for message in input.messages {
        append_message(&mut messages, &mut tool_changes, message);
    }
    let tool_context =
        resolve_tool_context(&messages, input.tools, tool_changes, input.tool_choice)?;
    let continuation = matches!(messages.last(), Some(ChatMessage::Assistant { content })
        if content.iter().any(|b| matches!(b, AssistantContentBlock::Text { text } if !text.is_empty())));
    Ok(ChatRequest {
        request_id: request_context.request_id,
        messages,
        sampling_params: SamplingParams {
            thinking_token_budget,
            structured_outputs,
            ..Default::default()
        },
        chat_options: ChatOptions {
            reasoning_effort,
            response_format,
            template_kwargs: input.chat_template_kwargs.unwrap_or_default(),
            generation_prompt_mode: if continuation {
                GenerationPromptMode::ContinueFinalAssistant
            } else {
                GenerationPromptMode::StartNewAssistant
            },
            ..Default::default()
        },
        tool_context,
        decode_options: Default::default(),
        intermediate: false,
        prompt_truncation: None,
        priority: request_context.priority.unwrap_or(0),
        documents: None,
        cache_salt: None,
        add_special_tokens: false,
        data_parallel_rank: request_context.data_parallel_rank,
        session_id: request_context.session_id,
        lora_request: model.lora_request.clone(),
        return_prompt_text: false,
    })
}

fn resolve_tool_context(
    messages: &[ChatMessage],
    tools: Option<Vec<ClientTool>>,
    tool_changes: Vec<ToolChange>,
    tool_choice: Option<ToolChoice>,
) -> Result<ResolvedToolContext, ApiError> {
    let mut tools = tools
        .unwrap_or_default()
        .into_iter()
        .map(ChatTool::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    apply_tool_changes(&mut tools, tool_changes)?;
    let (tool_choice, parallel) = match tool_choice {
        Some(choice) => (
            Some(match choice.kind {
                ToolChoiceKind::Auto => ChatToolChoice::Auto,
                ToolChoiceKind::Any => ChatToolChoice::Required,
                ToolChoiceKind::None => ChatToolChoice::None,
                ToolChoiceKind::Tool { name } => ChatToolChoice::Function { name },
            }),
            !choice.disable_parallel_tool_use,
        ),
        None => (None, true),
    };
    ResolvedToolContext::new(messages, tools, tool_choice, parallel)
        .map_err(|error| chat_request_error("invalid Messages tools", error))
}

/// A `tool_addition` or `tool_removal` block of a system message.
enum ToolChange {
    Addition(ToolAddition),
    Removal(ToolRemoval),
}

/// Apply the tool changes in `messages` order to `tools`.
///
/// Chat templates see a single tool list, so this resolves the tools in effect at the end of the
/// conversation: a tool added by reference is no longer deferred, a tool added by value is
/// declared, and a removed tool is dropped.
fn apply_tool_changes(tools: &mut Vec<ChatTool>, changes: Vec<ToolChange>) -> Result<(), ApiError> {
    let mut removed = HashSet::new();
    for change in changes {
        match change {
            ToolChange::Addition(ToolAddition::ToolDefinition { definition }) => {
                let tool = ChatTool::try_from(definition)?;
                removed.remove(&tool.name);
                match tools.iter_mut().find(|declared| declared.name == tool.name) {
                    Some(declared) => *declared = tool,
                    None => tools.push(tool),
                }
            }
            ToolChange::Addition(ToolAddition::ToolReference { name }) => {
                find_declared_tool(tools, "tool_addition", &name)?.defer_loading = None;
                removed.remove(&name);
            }
            ToolChange::Removal(ToolRemoval::ToolReference { name }) => {
                find_declared_tool(tools, "tool_removal", &name)?;
                removed.insert(name);
            }
        }
    }
    tools.retain(|tool| !removed.contains(&tool.name));
    Ok(())
}

fn find_declared_tool<'a>(
    tools: &'a mut [ChatTool],
    block: &str,
    name: &str,
) -> Result<&'a mut ChatTool, ApiError> {
    tools.iter_mut().find(|tool| tool.name == name).ok_or_else(|| {
        invalid_request!(
            param = "messages",
            "{block} references tool '{name}', which is not declared in tools"
        )
    })
}

impl MessagesInput {
    fn strip_system_billing_headers(&mut self) {
        if let Some(system_content) = &mut self.system {
            system_content.strip_billing_headers();
        }
    }
}

fn append_message(
    messages: &mut Vec<ChatMessage>,
    tool_changes: &mut Vec<ToolChange>,
    message: InputMessage,
) {
    match message {
        InputMessage::System { content } => {
            let mut content = content.split_tool_changes(tool_changes);
            if content.strip_billing_headers() {
                messages.push(ChatMessage::developer(content.into_content(), None));
            }
        }
        InputMessage::Assistant { content } => messages.push(match content {
            AssistantContent::Text(text) => ChatMessage::assistant_text(text),
            AssistantContent::Blocks(blocks) => ChatMessage::assistant_blocks(
                blocks
                    .into_iter()
                    .filter_map(|block| match block {
                        AssistantInputBlock::Text { text } => {
                            Some(AssistantContentBlock::Text { text })
                        }
                        AssistantInputBlock::Thinking { thinking, .. } => {
                            Some(AssistantContentBlock::Reasoning { text: thinking })
                        }
                        AssistantInputBlock::ToolUse { id, name, input } => {
                            Some(AssistantContentBlock::ToolCall(AssistantToolCall {
                                id,
                                name,
                                arguments: Value::Object(input).to_string(),
                            }))
                        }
                        AssistantInputBlock::RedactedThinking { .. } => None,
                    })
                    .collect(),
            ),
        }),
        InputMessage::User {
            content: UserContent::Text(text),
        } => {
            if !text.is_empty() {
                messages.push(ChatMessage::user(text));
            }
        }
        InputMessage::User {
            content: UserContent::Blocks(blocks),
        } => append_user_blocks(messages, blocks),
    }
}

fn append_user_blocks(messages: &mut Vec<ChatMessage>, blocks: Vec<UserInputBlock>) {
    let mut parts = Vec::new();
    for block in blocks {
        match block {
            UserInputBlock::Text { text } if !text.is_empty() => {
                parts.push(ChatContentPart::text(text));
            }
            UserInputBlock::Text { .. } => {}
            UserInputBlock::Image { source } => parts.push(source.into_part()),
            UserInputBlock::ToolResult {
                tool_use_id,
                content,
            } => {
                if !parts.is_empty() {
                    messages.push(ChatMessage::user(parts_to_content(std::mem::take(
                        &mut parts,
                    ))));
                }
                append_tool_result(messages, tool_use_id, content);
            }
        }
    }
    if !parts.is_empty() {
        messages.push(ChatMessage::user(parts_to_content(parts)));
    }
}

fn parts_to_content(mut parts: Vec<ChatContentPart>) -> ChatContent {
    if let [ChatContentPart::Text { text }] = parts.as_mut_slice() {
        ChatContent::Text(std::mem::take(text))
    } else {
        ChatContent::Parts(parts)
    }
}

impl ImageSource {
    fn into_part(self) -> ChatContentPart {
        ChatContentPart::image_url(match self {
            Self::Url { url } => url,
            Self::Base64 { media_type, data } => {
                format!("data:{};base64,{data}", media_type.as_str())
            }
        })
    }
}

fn append_tool_result(
    messages: &mut Vec<ChatMessage>,
    id: String,
    content: Option<ToolResultContent>,
) {
    let mut images = Vec::new();
    let content = match content {
        None => ChatContent::Text(String::new()),
        Some(ToolResultContent::Text(text)) => ChatContent::Text(text),
        Some(ToolResultContent::Blocks(blocks)) => {
            let mut text = Vec::new();
            let mut references = Vec::new();
            for block in blocks {
                match block {
                    ToolResultBlock::Text { text: part } => text.push(part),
                    ToolResultBlock::Image { source } => images.push(source.into_part()),
                    ToolResultBlock::ToolReference { tool_name } => {
                        references.push(ChatContentPart::tool_reference(tool_name))
                    }
                }
            }
            let text = text.join("\n");
            if references.is_empty() {
                ChatContent::Text(text)
            } else {
                if !text.is_empty() {
                    references.push(ChatContentPart::text(text));
                }
                ChatContent::Parts(references)
            }
        }
    };
    messages.push(ChatMessage::tool_response(content, id));
    // Match Python's rendering of image-bearing results for templates whose tool role is text-only.
    if !images.is_empty() {
        messages.push(ChatMessage::user(ChatContent::Parts(images)));
    }
}

impl TryFrom<ClientTool> for ChatTool {
    type Error = ApiError;

    fn try_from(tool: ClientTool) -> Result<Self, ApiError> {
        if let Some(kind) = tool.kind
            && kind != "custom"
        {
            return Err(invalid_request!(
                param = "tools",
                "tool type '{kind}' is not supported; only custom tools are supported"
            ));
        }
        if tool.name.is_empty()
            || tool.name.len() > 128
            || !tool.name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(invalid_request!(param = "tools", "Invalid tool name"));
        }
        let mut input_schema = tool
            .input_schema
            .ok_or_else(|| invalid_request!(param = "tools", "Tool input_schema is required"))?;
        let schema_type = input_schema.entry("type").or_insert_with(|| Value::from("object"));
        if schema_type.as_str() != Some("object") {
            return Err(invalid_request!(
                param = "tools",
                "Tool input schemas must have type object"
            ));
        }
        Ok(Self {
            name: tool.name,
            description: tool.description,
            parameters: Value::Object(input_schema),
            strict: tool.strict,
            defer_loading: tool.defer_loading,
        })
    }
}

impl From<OutputEffort> for EffortValue {
    fn from(effort: OutputEffort) -> Self {
        Self::from(match effort {
            OutputEffort::Low => "low",
            OutputEffort::Medium => "medium",
            OutputEffort::High => "high",
            OutputEffort::XHigh => "xhigh",
            OutputEffort::Max => "max",
        })
    }
}

impl SystemContent {
    /// Move the tool changes into `tool_changes` and return the text the message shows.
    fn split_tool_changes(self, tool_changes: &mut Vec<ToolChange>) -> TextContent {
        let blocks = match self {
            Self::Text(text) => return TextContent::Text(text),
            Self::Blocks(blocks) => blocks,
        };
        TextContent::Blocks(
            blocks
                .into_iter()
                .filter_map(|block| match block {
                    SystemBlock::Text { text, .. } => Some(TextBlock::Text {
                        text,
                        cache_control: None,
                    }),
                    SystemBlock::ToolAddition { tool, .. } => {
                        tool_changes.push(ToolChange::Addition(tool));
                        None
                    }
                    SystemBlock::ToolRemoval { tool, .. } => {
                        tool_changes.push(ToolChange::Removal(tool));
                        None
                    }
                })
                .collect(),
        )
    }
}

impl TextContent {
    /// Strip leading billing header lines and return whether content remains.
    fn strip_billing_headers(&mut self) -> bool {
        fn strip_leading_billing_header(text: &mut String) -> bool {
            if text.starts_with("x-anthropic-billing-header:") {
                if let Some(header_line_end) = text.find('\n') {
                    text.replace_range(..=header_line_end, "");
                } else {
                    text.clear();
                }
            }
            !text.is_empty()
        }

        match self {
            Self::Text(text) => strip_leading_billing_header(text),
            Self::Blocks(blocks) => {
                blocks
                    .retain_mut(|TextBlock::Text { text, .. }| strip_leading_billing_header(text));
                !blocks.is_empty()
            }
        }
    }

    fn into_content(self) -> ChatContent {
        match self {
            Self::Text(text) => ChatContent::Text(text),
            Self::Blocks(blocks) => parts_to_content(
                blocks
                    .into_iter()
                    .map(|TextBlock::Text { text, .. }| ChatContentPart::text(text))
                    .collect(),
            ),
        }
    }
}
