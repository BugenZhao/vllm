// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Function tools of a Responses request, including `namespace` tools and the
//! tools declared by `additional_tools` input items.
//!
//! Mirrors the Python frontend (`get_function_tools` and
//! `build_responses_tool_call_name_map` in `vllm/tool_parsers/utils.py`,
//! `_resolve_named_tool_choice` in `responses/protocol.py`): the model sees
//! each namespaced function as one flat `<namespace>__<name>` function tool,
//! and a call of that flat name is reported with the function name and its
//! namespace. The flat spelling is defined only by [`ToolIdentity::flat_name`].
//!
//! A client-executed `tool_search` tool is shown as a `tool_search` function.
//! The tools a `tool_search_output` input item loaded can be called, but the
//! prompt shows them only in that search result, as schema lines.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use itertools::Itertools as _;
use serde_json_fmt::JsonFormat;
use vllm_chat::ChatTool;

use super::types::{
    NamespaceTool, NamespacedTool, ResponseInputItem, ResponsesInput, ResponsesTool,
    ToolSearchExecution, ToolSearchTool,
};
use crate::error::{ApiError, bail_invalid_request};

const NAMESPACE_TOOL_SEPARATOR: &str = "__";

/// Move the tools of `additional_tools` input items into the request tools.
///
/// Mirrors the Python `hoist_additional_tools_items` validator and
/// `_merge_additional_tools` in `responses/protocol.py`. Clients such as Codex
/// declare tools through these items rather than the top-level `tools`, and
/// everything after this reads the request tools, so it runs first. The items
/// leave the input, and their tools follow the top-level ones in input order,
/// one definition per function: a repeated function replaces the earlier
/// definition in place, so the latest one wins (a client resending its
/// history carries every redefinition). A namespace that is already present
/// takes the new description and gains only its new functions. Duplicates
/// within the top-level `tools` alone are kept.
pub(super) fn hoist_additional_tools(input: &mut ResponsesInput, tools: &mut Vec<ResponsesTool>) {
    let ResponsesInput::Items(items) = input else {
        return;
    };
    let mut declared = Vec::new();
    items.retain_mut(|item| match item {
        ResponseInputItem::AdditionalTools(item) => {
            declared.append(&mut item.tools);
            false
        }
        _ => true,
    });
    for tool in declared {
        merge_declared_tool(tools, tool);
    }
}

/// Add one tool of an `additional_tools` item to the request tools.
fn merge_declared_tool(tools: &mut Vec<ResponsesTool>, declared: ResponsesTool) {
    match declared {
        ResponsesTool::Function(function) => {
            let existing = tools.iter_mut().find(|tool| {
                matches!(tool, ResponsesTool::Function(existing) if existing.name == function.name)
            });
            let function = ResponsesTool::Function(function);
            match existing {
                Some(existing) => *existing = function,
                None => tools.push(function),
            }
        }
        ResponsesTool::Namespace(NamespaceTool {
            name,
            description,
            tools: functions,
        }) => {
            let mut new_functions = Vec::new();
            for function in functions {
                let NamespacedTool::Function(declared) = &function;
                let existing = namespaces_named(tools, &name)
                    .flat_map(|namespace| namespace.tools.iter_mut())
                    .chain(&mut new_functions)
                    .find(|NamespacedTool::Function(existing)| existing.name == declared.name);
                match existing {
                    Some(existing) => *existing = function,
                    None => new_functions.push(function),
                }
            }
            let first = namespaces_named(tools, &name).next();
            match first {
                Some(namespace) => {
                    namespace.description = description;
                    namespace.tools.extend(new_functions);
                }
                None => tools.push(ResponsesTool::Namespace(NamespaceTool {
                    name,
                    description,
                    tools: new_functions,
                })),
            }
        }
        // A tool search tool has no name to merge by.
        tool_search @ ResponsesTool::ToolSearch(_) => tools.push(tool_search),
    }
}

/// The namespace tools named `name`, in request order.
fn namespaces_named<'a>(
    tools: &'a mut [ResponsesTool],
    name: &str,
) -> impl Iterator<Item = &'a mut NamespaceTool> {
    tools.iter_mut().filter_map(move |tool| match tool {
        ResponsesTool::Namespace(namespace) if namespace.name == name => Some(namespace),
        _ => None,
    })
}

/// The function name the model calls a client-executed tool search by.
pub(super) const TOOL_SEARCH_NAME: &str = "tool_search";

/// A function tool as the client names it: a namespace tool's function
/// carries its namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ToolIdentity<'a> {
    pub namespace: Option<&'a str>,
    pub name: &'a str,
}

impl<'a> ToolIdentity<'a> {
    /// The name the model sees: `<namespace>__<name>`, or the bare name.
    pub(super) fn flat_name(self) -> Cow<'a, str> {
        match self.namespace {
            Some(namespace) => Cow::Owned(format!(
                "{namespace}{NAMESPACE_TOOL_SEPARATOR}{}",
                self.name
            )),
            None => Cow::Borrowed(self.name),
        }
    }
}

/// Request-local map from the flat names of namespaced functions back to
/// their identities, for reporting calls and resolving `tool_choice`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ResponsesToolNames {
    /// Flat name of each namespaced function -> byte length of its namespace.
    /// Like Python, a later function with the same flat name wins.
    namespaced: HashMap<String, usize>,
    /// Whether the request declares a client-executed `tool_search` tool,
    /// whose calls are reported as `tool_search_call` items.
    client_tool_search: bool,
}

impl ResponsesToolNames {
    /// Convert the request tools to the function tools the model is shown, in
    /// request order, and the tools loaded by tool search (`loaded`, in input
    /// order) to the ones it can call besides, together with the names to map
    /// calls back.
    ///
    /// Like Python's `_undeclared_tools`, a loaded tool never replaces a
    /// request tool of the same name. A tool loaded again replaces its earlier
    /// definition in place, so the latest one wins; another tool loaded under
    /// a name an earlier one took is skipped.
    pub(super) fn convert(
        tools: &[ResponsesTool],
        loaded: &[ResponsesTool],
    ) -> Result<ConvertedTools, ApiError> {
        let mut names = Self::default();
        let mut request_tools = Vec::with_capacity(tools.len());
        for tool in tools {
            match tool {
                ResponsesTool::ToolSearch(tool_search) => {
                    request_tools.push(tool_search_function(tool_search)?);
                    names.client_tool_search = true;
                }
                tool => {
                    for (chat_tool, namespace_len) in flatten(tool) {
                        names.record(&chat_tool, namespace_len);
                        request_tools.push(chat_tool);
                    }
                }
            }
        }
        let declared = request_tools.iter().map(|tool| tool.name.as_str()).collect::<HashSet<_>>();
        let mut loaded_tools = Vec::new();
        // Index in `loaded_tools` and namespace length of each loaded name.
        let mut loaded_names = HashMap::new();
        for tool in loaded {
            for (chat_tool, namespace_len) in flatten(tool) {
                if declared.contains(chat_tool.name.as_str()) {
                    continue;
                }
                match loaded_names.get(&chat_tool.name) {
                    Some(&(index, len)) if len == namespace_len => loaded_tools[index] = chat_tool,
                    Some(_) => {}
                    None => {
                        names.record(&chat_tool, namespace_len);
                        loaded_names
                            .insert(chat_tool.name.clone(), (loaded_tools.len(), namespace_len));
                        loaded_tools.push(chat_tool);
                    }
                }
            }
        }
        Ok(ConvertedTools {
            request_tools,
            loaded_tools,
            names,
        })
    }

    /// Record the namespace of a shown namespaced function.
    fn record(&mut self, tool: &ChatTool, namespace_len: Option<usize>) {
        if let Some(namespace_len) = namespace_len {
            self.namespaced.insert(tool.name.clone(), namespace_len);
        }
    }

    /// Whether a called tool name is the client-executed tool search.
    pub(super) fn is_tool_search(&self, called_name: &str) -> bool {
        self.client_tool_search && called_name == TOOL_SEARCH_NAME
    }

    /// The identity of a called tool name. Names of other tools pass through
    /// without a namespace.
    pub(super) fn decode<'a>(&self, called_name: &'a str) -> ToolIdentity<'a> {
        match self.namespaced.get(called_name) {
            Some(&namespace_len) => ToolIdentity {
                namespace: Some(&called_name[..namespace_len]),
                name: &called_name[namespace_len + NAMESPACE_TOOL_SEPARATOR.len()..],
            },
            None => ToolIdentity {
                namespace: None,
                name: called_name,
            },
        }
    }

    /// Resolve a named tool choice to the name the model sees, among the
    /// tools it is shown (`shown`, deduplicated).
    ///
    /// An exact tool name (including a flat `<namespace>__<name>`) wins;
    /// otherwise a function name defined in exactly one namespace selects
    /// that function.
    pub(super) fn resolve_choice(
        &self,
        name: String,
        shown: &[&ChatTool],
    ) -> Result<String, ApiError> {
        if shown.iter().any(|tool| tool.name == name) {
            return Ok(name);
        }
        let mut candidates = shown
            .iter()
            .filter(|tool| {
                let identity = self.decode(&tool.name);
                identity.namespace.is_some() && identity.name == name
            })
            .map(|tool| tool.name.clone())
            .collect_vec();
        match candidates.len() {
            0 => bail_invalid_request!(
                param = "tool_choice",
                "Tool choice 'function' not found in 'tools' parameter."
            ),
            1 => Ok(candidates.pop().expect("one candidate")),
            _ => bail_invalid_request!(
                param = "tool_choice",
                "Tool choice '{name}' is ambiguous: it is defined in more than one namespace ({}). \
                 Select it by its full '<namespace>__<name>' name.",
                candidates.iter().join(", ")
            ),
        }
    }
}

/// The function tools of a Responses request, as the model is shown them.
pub(super) struct ConvertedTools {
    /// The request's tools, in request order.
    pub request_tools: Vec<ChatTool>,
    /// The tools that tool search results in the input loaded and the request
    /// does not declare, which the model can call but the prompt does not list.
    pub loaded_tools: Vec<ChatTool>,
    pub names: ResponsesToolNames,
}

/// The functions a `tool_search_output` item loaded, in order, named as the
/// model calls them. A tool search cannot load another tool search tool.
pub(super) fn loaded_functions(tools: &[ResponsesTool]) -> Result<Vec<ChatTool>, ApiError> {
    if tools.iter().any(|tool| matches!(tool, ResponsesTool::ToolSearch(_))) {
        bail_invalid_request!(
            param = "input",
            "tool_search_output can load only function and namespace tools."
        );
    }
    Ok(tools.iter().flat_map(flatten).map(|(tool, _)| tool).collect())
}

/// The tool message of a search result: one JSON schema per loaded function,
/// as Python's `render_loaded_tools` writes them (a Responses function tool
/// without `strict` and `defer_loading`, dumped by `json.dumps`).
pub(super) fn schema_lines(tools: &[ChatTool]) -> String {
    let format = JsonFormat::new()
        .comma(", ")
        .expect("literal comma separator is valid JSON")
        .colon(": ")
        .expect("literal colon separator is valid JSON")
        .ascii(false);
    tools
        .iter()
        .map(|tool| {
            let mut schema = serde_json::Map::new();
            schema.insert("name".to_string(), tool.name.clone().into());
            if !tool.parameters.is_null() {
                schema.insert("parameters".to_string(), tool.parameters.clone());
            }
            schema.insert("type".to_string(), "function".into());
            if let Some(description) = &tool.description {
                schema.insert("description".to_string(), description.clone().into());
            }
            format.format_to_string(&schema).expect("a JSON object serializes")
        })
        .join("\n")
}

/// The flat function tools of one function or namespace tool, each with the
/// byte length of its namespace when it has one.
fn flatten(tool: &ResponsesTool) -> Vec<(ChatTool, Option<usize>)> {
    match tool {
        ResponsesTool::Function(function) => vec![(ChatTool::from(function.clone()), None)],
        ResponsesTool::Namespace(namespace) => namespace
            .tools
            .iter()
            .map(|NamespacedTool::Function(function)| {
                let flat_name = ToolIdentity {
                    namespace: Some(&namespace.name),
                    name: &function.name,
                }
                .flat_name()
                .into_owned();
                let tool = ChatTool {
                    name: flat_name,
                    ..ChatTool::from(function.clone())
                };
                (tool, Some(namespace.name.len()))
            })
            .collect(),
        ResponsesTool::ToolSearch(_) => {
            unreachable!("tool search tools are converted or rejected before flattening")
        }
    }
}

/// The function a client-executed tool search is shown to the model as, like
/// Python's `tool_search_as_function_dict`: the tool's own description and
/// parameters, or a default search by `query`. Server-executed tool search is
/// rejected: this frontend executes no tools.
fn tool_search_function(tool_search: &ToolSearchTool) -> Result<ChatTool, ApiError> {
    if tool_search.execution != Some(ToolSearchExecution::Client) {
        bail_invalid_request!(
            param = "tools",
            "Only client-executed tool search is supported; set `execution` to \"client\"."
        );
    }
    let description = tool_search.description.clone().unwrap_or_else(|| {
        "Search for tools that are not loaded yet and load the matching ones.".to_string()
    });
    let parameters = tool_search.parameters.clone().unwrap_or_else(|| {
        serde_json::json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to search the available tools for."
                }
            },
            "required": ["query"]
        })
    });
    Ok(ChatTool {
        name: TOOL_SEARCH_NAME.to_string(),
        description: Some(description),
        parameters,
        strict: None,
        defer_loading: None,
    })
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use serde_json::json;
    use thiserror_ext::AsReport as _;

    use super::*;
    use crate::routes::openai::utils::types::Function;

    fn request_tools(tools: serde_json::Value) -> Vec<ResponsesTool> {
        serde_json::from_value(tools).expect("deserialize tools")
    }

    fn namespace(name: &str, functions: &[&str]) -> serde_json::Value {
        json!({
            "type": "namespace",
            "name": name,
            "description": "Grouped tools.",
            "tools": functions
                .iter()
                .map(|function| json!({"type": "function", "name": function}))
                .collect::<Vec<_>>(),
        })
    }

    #[test]
    fn namespaced_functions_are_shown_flat_in_request_order() {
        let tools = request_tools(json!([
            {"type": "function", "name": "lookup", "description": "Top level."},
            {
                "type": "namespace",
                "name": "crm",
                "description": "CRM tools.",
                "tools": [{
                    "type": "function",
                    "name": "get_contact",
                    "description": "Get a contact.",
                    "parameters": {"type": "object"},
                    "strict": true
                }]
            }
        ]));

        let shown = ResponsesToolNames::convert(&tools, &[]).unwrap().request_tools;

        let names = shown.iter().map(|tool| tool.name.as_str()).collect::<Vec<_>>();
        assert_eq!(names, ["lookup", "crm__get_contact"]);
        assert_eq!(shown[1].description.as_deref(), Some("Get a contact."));
        assert_eq!(shown[1].parameters, json!({"type": "object"}));
        assert_eq!(shown[1].strict, Some(true));
    }

    /// Like Python's `tool_search_as_function_dict`: a client tool search is
    /// the `tool_search` function, with its own description and parameters or
    /// a default search by `query`.
    #[test]
    fn client_tool_search_is_shown_as_a_function() {
        let shown = |tool| {
            let tools = request_tools(json!([tool]));
            let shown = ResponsesToolNames::convert(&tools, &[]).unwrap().request_tools;
            let [tool] = <[ChatTool; 1]>::try_from(shown).expect("one tool");
            tool
        };

        expect![[r#"
            Tool {
                name: "tool_search",
                description: Some(
                    "Search for tools that are not loaded yet and load the matching ones.",
                ),
                parameters: Object {
                    "type": String("object"),
                    "properties": Object {
                        "query": Object {
                            "type": String("string"),
                            "description": String("What to search the available tools for."),
                        },
                    },
                    "required": Array [
                        String("query"),
                    ],
                },
                strict: None,
                defer_loading: None,
            }
        "#]]
        .assert_debug_eq(&shown(
            json!({"type": "tool_search", "execution": "client"}),
        ));
        let parameters = json!({"type": "object", "properties": {"q": {"type": "string"}}});
        let own = shown(json!({
            "type": "tool_search",
            "execution": "client",
            "description": "Find tools",
            "parameters": parameters,
        }));
        assert_eq!(own.description.as_deref(), Some("Find tools"));
        assert_eq!(own.parameters, parameters);
    }

    #[test]
    fn custom_tools_inside_a_namespace_are_rejected() {
        let error = serde_json::from_value::<Vec<ResponsesTool>>(json!([{
            "type": "namespace",
            "name": "crm",
            "description": "CRM tools.",
            "tools": [{"type": "custom", "name": "raw"}]
        }]))
        .expect_err("custom tool inside a namespace");

        let report = error.to_report_string();
        assert!(report.contains("unknown variant `custom`"), "{report}");
    }

    #[test]
    fn called_flat_names_resolve_to_the_namespaced_function() {
        let names = ResponsesToolNames::convert(
            &request_tools(json!([
            {"type": "function", "name": "lookup"},
            namespace("mcp__computer_use", &["get_app_state"]),
            ])),
            &[],
        )
        .unwrap()
        .names;

        assert_eq!(
            names.decode("mcp__computer_use__get_app_state"),
            ToolIdentity {
                namespace: Some("mcp__computer_use"),
                name: "get_app_state",
            }
        );
        let bare = |name| ToolIdentity {
            namespace: None,
            name,
        };
        assert_eq!(names.decode("lookup"), bare("lookup"));
        assert_eq!(names.decode("get_app_state"), bare("get_app_state"));
    }

    #[test]
    fn named_tool_choice_resolves_exact_then_unique_function_names() {
        let tools = request_tools(json!([
            {"type": "function", "name": "lookup"},
            namespace("crm", &["get_contact", "lookup", "search"]),
            namespace("docs", &["search"]),
        ]));
        let converted = ResponsesToolNames::convert(&tools, &[]).unwrap();
        let shown = converted.request_tools.iter().collect_vec();
        let resolve = |name: &str| converted.names.resolve_choice(name.to_string(), &shown);

        assert_eq!(resolve("lookup").unwrap(), "lookup");
        assert_eq!(resolve("crm__lookup").unwrap(), "crm__lookup");
        assert_eq!(resolve("get_contact").unwrap(), "crm__get_contact");
        assert_eq!(resolve("docs__search").unwrap(), "docs__search");

        let invalid_tool_choice = |name: &str| {
            let error = resolve(name).expect_err("invalid tool choice");
            let ApiError::InvalidRequest { message, param } = error else {
                panic!("unexpected error: {error:?}");
            };
            assert_eq!(param, Some("tool_choice"));
            message
        };
        assert_eq!(
            invalid_tool_choice("search"),
            "Tool choice 'search' is ambiguous: it is defined in more than one namespace \
             (crm__search, docs__search). Select it by its full '<namespace>__<name>' name."
        );
        assert_eq!(
            invalid_tool_choice("missing"),
            "Tool choice 'function' not found in 'tools' parameter."
        );
    }

    fn additional_tools(tools: serde_json::Value) -> serde_json::Value {
        json!({"type": "additional_tools", "id": "at_1", "role": "developer", "tools": tools})
    }

    fn function(name: &str, description: &str) -> serde_json::Value {
        json!({"type": "function", "name": name, "description": description})
    }

    fn clock(description: &str, functions: serde_json::Value) -> serde_json::Value {
        json!({"type": "namespace", "name": "clock", "description": description, "tools": functions})
    }

    /// Hoist the `additional_tools` items of `input` into `tools`.
    fn hoist(
        input: serde_json::Value,
        tools: serde_json::Value,
    ) -> (ResponsesInput, Vec<ResponsesTool>) {
        let mut input = serde_json::from_value(input).expect("deserialize input");
        let mut tools = request_tools(tools);
        hoist_additional_tools(&mut input, &mut tools);
        (input, tools)
    }

    /// Each tool as `name: description`, with a namespace's functions nested.
    fn summary(tools: &[ResponsesTool]) -> Vec<String> {
        let function = |function: &Function| {
            format!(
                "{}: {}",
                function.name,
                function.description.as_deref().unwrap_or_default()
            )
        };
        tools
            .iter()
            .map(|tool| match tool {
                ResponsesTool::Function(f) => function(f),
                ResponsesTool::Namespace(namespace) => format!(
                    "{}: {} [{}]",
                    namespace.name,
                    namespace.description,
                    namespace
                        .tools
                        .iter()
                        .map(|NamespacedTool::Function(f)| function(f))
                        .join(", ")
                ),
                ResponsesTool::ToolSearch(_) => "tool_search".to_string(),
            })
            .collect()
    }

    #[test]
    fn additional_tools_items_leave_the_input_after_top_level_tools() {
        let (input, tools) = hoist(
            json!([
                additional_tools(json!([clock("", json!([function("sleep", "")]))])),
                {"role": "user", "content": "hi"},
                additional_tools(json!([function("get_time", "")])),
            ]),
            json!([function("get_weather", "")]),
        );

        let ResponsesInput::Items(items) = input else {
            panic!("item list");
        };
        assert!(
            matches!(&items[..], [ResponseInputItem::Message(_)]),
            "{items:?}"
        );
        expect![[r#"
            [
                "get_weather: ",
                "clock:  [sleep: ]",
                "get_time: ",
            ]
        "#]]
        .assert_debug_eq(&summary(&tools));
    }

    #[test]
    fn repeated_additional_tools_are_offered_once() {
        // A namespace split across items is merged, so a named choice of a
        // repeated namespaced function stays unambiguous.
        let (_, tools) = hoist(
            json!([
                additional_tools(json!([clock("", json!([function("sleep", "")]))])),
                additional_tools(json!([function("get_weather", "")])),
                {"role": "user", "content": "hi"},
                additional_tools(json!([clock("", json!([function("sleep", "")]))])),
                additional_tools(json!([clock("", json!([function("timer", "")]))])),
            ]),
            json!([function("get_weather", "")]),
        );

        expect![[r#"
            [
                "get_weather: ",
                "clock:  [sleep: , timer: ]",
            ]
        "#]]
        .assert_debug_eq(&summary(&tools));
    }

    #[test]
    fn additional_tools_redefinitions_replace_in_place() {
        let (_, tools) = hoist(
            json!([
                additional_tools(json!([clock(
                    "v1",
                    json!([function("sleep", "v1"), function("timer", "v1")])
                )])),
                additional_tools(json!([function("get_weather", "v2")])),
                {"role": "user", "content": "hi"},
                additional_tools(json!([clock(
                    "v2",
                    json!([function("sleep", "v2"), function("sleep", "v3")])
                )])),
            ]),
            json!([function("get_weather", "v1"), function("get_time", "v1")]),
        );

        expect![[r#"
            [
                "get_weather: v2",
                "get_time: v1",
                "clock: v2 [sleep: v3, timer: v1]",
            ]
        "#]]
        .assert_debug_eq(&summary(&tools));
    }
}
