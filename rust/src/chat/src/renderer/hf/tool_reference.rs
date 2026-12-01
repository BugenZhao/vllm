// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Whether a chat template renders `tool_reference` parts, probed once per
//! template by rendering one.
//!
//! Python decides it from the template source (`"tool_reference" in
//! chat_template`). Rendering checks what matters to the model: that the
//! template shows the definition of the tool a reference names.

use serde_json::json;

use super::error::TemplateError;
use super::format::{ProbeContext, probe_message, probe_tool, text_parts};
use super::template::TemplateContext;
use super::{
    TemplateContent, TemplateContentPart, TemplateMessage, TemplateTool, TemplateToolCall,
    TemplateToolDefinition, TemplateToolFunction,
};

/// Text in the referenced probe tool's description, checked for in the prompt.
const PROBE_TOOL_REFERENCE: &str = "PROBE_TOOL_REFERENCE";

/// Whether the template, given a deferred tool, shows its definition where a
/// tool response references it: the definition appears in the prompt more
/// often than when the tool response does not reference it.
pub(super) fn probe_renders_tool_references(
    render: &impl Fn(TemplateContext<'_>) -> Result<String, TemplateError>,
    ctx: &ProbeContext<'_>,
) -> bool {
    let called = probe_tool();
    let referenced = TemplateTool {
        tool_type: "function",
        function: TemplateToolDefinition {
            name: "probe_lookup".to_string(),
            description: Some(PROBE_TOOL_REFERENCE.to_string()),
            parameters: json!({"type": "object", "properties": {}}),
            strict: None,
            defer_loading: Some(true),
        },
    };
    let tools = [called, referenced];
    let render_with_result = |result: TemplateContent| {
        let messages = [
            probe_message("user", text_parts(&["PROBE_USER"])),
            TemplateMessage {
                tool_calls: Some(vec![TemplateToolCall {
                    // 9 alphanumeric characters: Mistral templates reject other IDs.
                    id: "call00000".to_string(),
                    r#type: "function",
                    function: TemplateToolFunction {
                        name: tools[0].function.name.clone(),
                        arguments: json!({}),
                    },
                }]),
                ..probe_message("assistant", text_parts(&[""]))
            },
            TemplateMessage {
                tool_call_id: Some("call00000".to_string()),
                ..probe_message("tool", result)
            },
        ];
        render(TemplateContext {
            messages: &messages,
            add_generation_prompt: true,
            continue_final_message: false,
            tools: Some(&tools),
            documents: None,
            template_kwargs: ctx.template_kwargs,
            special_tokens: ctx.special_tokens,
        })
        .ok()
        .map(|prompt| prompt.matches(PROBE_TOOL_REFERENCE).count())
    };
    let with_reference = render_with_result(TemplateContent::OpenAi(vec![
        TemplateContentPart::ToolReference {
            name: "probe_lookup".to_string(),
        },
    ]));
    let without_reference = render_with_result(text_parts(&["PROBE_TOOL"]));
    matches!(
        (with_reference, without_reference),
        (Some(with_reference), Some(without_reference)) if with_reference > without_reference
    )
}

#[cfg(test)]
mod tests {
    use super::super::template::CompiledChatTemplate;
    use super::*;
    use crate::renderer::hf::ChatTemplateContentFormatOption;

    fn renders_tool_references(template: &str) -> bool {
        CompiledChatTemplate::new(
            template.to_string(),
            ChatTemplateContentFormatOption::Auto,
            None,
            &ProbeContext::default(),
        )
        .unwrap()
        .renders_tool_references(&ProbeContext::default())
    }

    #[test]
    fn glm_5_3_renders_tool_references() {
        assert!(renders_tool_references(include_str!(
            "../glm5_next/fixtures/glm_5_3.jinja"
        )));
    }

    #[test]
    fn qwen3_does_not_render_tool_references() {
        assert!(!renders_tool_references(include_str!(
            "../../../tests/templates/qwen3.jinja"
        )));
    }

    /// Mentioning `tool_reference` is not enough: the template must show the
    /// referenced tool's definition.
    #[test]
    fn a_template_that_only_mentions_tool_reference_does_not() {
        assert!(!renders_tool_references(
            "{%- for m in messages -%}\
             {%- if m.content is not string and m.content[0].type == 'tool_reference' -%}\
             [tool_reference {{ m.content[0].name }}]\
             {%- elif m.content is string -%}{{ m.content }}\
             {%- else -%}{%- for p in m.content -%}{{ p.text }}{%- endfor -%}{%- endif -%}\
             {%- endfor -%}"
        ));
    }
}
