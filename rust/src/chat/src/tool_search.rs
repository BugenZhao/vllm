// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Tool search results for renderers that render tool references.
//!
//! A tool search result reaches the chat request as the loaded tools' schema
//! lines, which every renderer can show. A renderer that renders
//! `tool_reference` parts gets the result as references instead, so the
//! schemas appear the way its model was trained to see them.

use std::collections::HashSet;

use crate::request::{ChatContent, ChatContentPart, ChatMessage, ChatRequest, ChatTool};

/// How a renderer renders `tool_reference` parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolReferenceSupport {
    /// It does not: tool search results stay schema lines.
    None,
    /// It shows the definition of a referenced tool it lists. A result whose
    /// loaded tools are all declared becomes references; any other stays
    /// schema lines, never mixed, as Python decides for templates that
    /// render references.
    Declared,
    /// It shows the definition of any referenced tool, listing deferred tools
    /// only where they are referenced. Every result becomes references, and
    /// the tools the searches loaded join its tool list as deferred tools.
    Native,
}

impl ChatRequest {
    /// This request as a renderer with `support` renders it, or `None` when
    /// that is the request as is.
    pub(crate) fn with_tool_search_results_as_references(
        &self,
        support: ToolReferenceSupport,
    ) -> Option<Self> {
        let tool_search = &self.tool_context.tool_search;
        // References need tools to resolve against: a request whose tool list
        // is empty, or emptied by `tool_choice: none`, keeps schema lines, as
        // Python writes them when the template gets no tools.
        if support == ToolReferenceSupport::None
            || tool_search.results.is_empty()
            || self.tools().is_empty()
        {
            return None;
        }
        let declared = self.tools().iter().map(|tool| tool.name.as_str()).collect::<HashSet<_>>();
        let mut request = self.clone();
        for result in &tool_search.results {
            let Some(ChatMessage::ToolResponse { content, .. }) =
                request.messages.get_mut(result.message_index)
            else {
                continue;
            };
            if support == ToolReferenceSupport::Declared
                && !result.tool_names.iter().all(|name| declared.contains(name.as_str()))
            {
                continue;
            }
            *content = ChatContent::Parts(
                result.tool_names.iter().cloned().map(ChatContentPart::tool_reference).collect(),
            );
        }
        if support == ToolReferenceSupport::Native {
            request.tool_context.effective_tools.extend(tool_search.loaded_tools.iter().map(
                |tool| ChatTool {
                    defer_loading: Some(true),
                    ..tool.clone()
                },
            ));
        }
        Some(request)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::request::{ResolvedToolContext, ToolSearch, ToolSearchResult};

    fn tool(name: &str, defer_loading: Option<bool>) -> ChatTool {
        ChatTool {
            name: name.to_string(),
            description: None,
            parameters: json!({"type": "object"}),
            strict: None,
            defer_loading,
        }
    }

    /// Two results, as the Responses converter writes them: one loaded only a
    /// declared (deferred) tool, one also an undeclared tool. Between them, an
    /// ordinary tool result reuses the second result's call id.
    fn request_with_two_results() -> ChatRequest {
        let messages = vec![
            ChatMessage::user("hi"),
            ChatMessage::tool_response("declared schema", "c1"),
            ChatMessage::tool_response("file contents", "c2"),
            ChatMessage::tool_response("declared and loaded schemas", "c2"),
        ];
        let tool_context = ResolvedToolContext::new_with_tool_search(
            &messages,
            vec![tool("tool_search", None), tool("declared", Some(true))],
            ToolSearch {
                function_declared: true,
                loaded_tools: vec![tool("loaded", None)],
                results: vec![
                    ToolSearchResult {
                        message_index: 1,
                        tool_names: vec!["declared".to_string()],
                    },
                    ToolSearchResult {
                        message_index: 3,
                        tool_names: vec!["declared".to_string(), "loaded".to_string()],
                    },
                ],
            },
            None,
            true,
        )
        .unwrap();
        ChatRequest {
            messages,
            tool_context,
            ..ChatRequest::for_test()
        }
    }

    fn results(request: &ChatRequest) -> Vec<String> {
        request.messages[1..]
            .iter()
            .map(|message| match message {
                ChatMessage::ToolResponse {
                    content: ChatContent::Text(text),
                    ..
                } => text.clone(),
                ChatMessage::ToolResponse {
                    content: ChatContent::Parts(parts),
                    ..
                } => format!("{parts:?}"),
                message => panic!("not a tool response: {message:?}"),
            })
            .collect()
    }

    fn listed(request: &ChatRequest) -> Vec<(String, Option<bool>)> {
        (request.tools().iter())
            .map(|tool| (tool.name.clone(), tool.defer_loading))
            .collect()
    }

    #[test]
    fn search_results_become_references_per_support() {
        let request = request_with_two_results();

        assert_eq!(
            request.with_tool_search_results_as_references(ToolReferenceSupport::None),
            None
        );

        // Never mixed: the second result loaded an undeclared tool, so it stays
        // schema lines, and the undeclared tool stays unlisted.
        let declared = request
            .with_tool_search_results_as_references(ToolReferenceSupport::Declared)
            .unwrap();
        assert_eq!(
            results(&declared),
            [
                r#"[ToolReference { name: "declared" }]"#,
                "file contents",
                "declared and loaded schemas"
            ]
        );
        assert_eq!(listed(&declared), listed(&request));

        // Every result becomes references, and the loaded tool is listed as a
        // deferred tool for the renderer to show where it is referenced.
        let native = request
            .with_tool_search_results_as_references(ToolReferenceSupport::Native)
            .unwrap();
        assert_eq!(
            results(&native),
            [
                r#"[ToolReference { name: "declared" }]"#,
                "file contents",
                r#"[ToolReference { name: "declared" }, ToolReference { name: "loaded" }]"#
            ]
        );
        let mut expected = listed(&request);
        expected.push(("loaded".to_string(), Some(true)));
        assert_eq!(listed(&native), expected);
    }

    /// Without a tool list, results cannot be references; they stay schema
    /// lines, as Python writes them when the template gets no tools. This
    /// also keeps a native renderer's tool preamble from appearing with the
    /// first search.
    #[test]
    fn search_results_stay_schema_lines_without_tools() {
        let mut excluded = request_with_two_results();
        excluded.tool_context.tool_choice = crate::request::ChatToolChoice::None;
        excluded.tool_context.exclude_initial_tools_if_none();
        let mut undeclared = request_with_two_results();
        undeclared.tool_context.initial_tools.clear();
        undeclared.tool_context.effective_tools.clear();

        for request in [excluded, undeclared] {
            assert_eq!(
                request.with_tool_search_results_as_references(ToolReferenceSupport::Native),
                None
            );
        }
    }
}
