// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Function tools of a Responses request, including `namespace` tools, the
//! client-executed `tool_search` tool, and the tools declared by
//! `additional_tools` input items or loaded by `tool_search_output` items.
//!
//! Mirrors the Python frontend (`get_function_tools`,
//! `tool_search_as_function_dict` and `build_responses_tool_call_name_map` in
//! `vllm/tool_parsers/utils.py`, `_resolve_named_tool_choice` in
//! `responses/protocol.py`): the model sees each namespaced function as one
//! flat `<namespace>__<name>` function tool, and a call of that flat name is
//! reported with the function name and its namespace. The flat spelling is
//! defined only by [`ToolIdentity::flat_name`]. The `tool_search` tool is a
//! `tool_search` function, whose calls are reported as `tool_search_call`
//! items. A `custom` tool is shown as a function with one string argument,
//! `input`, and a call of it is reported with that argument as its text input.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::mem;

use itertools::Itertools as _;
use serde_json::{Map, Value, json};
use vllm_chat::ChatTool;

use super::types::{
    CustomTool, CustomToolFormat, CustomToolGrammar, NamespaceTool, NamespacedTool,
    ResponseInputItem, ResponsesInput, ResponsesTool, ToolSearchTool,
};
use crate::error::{ApiError, bail_invalid_request};
use crate::routes::openai::utils::types::Function;

const NAMESPACE_TOOL_SEPARATOR: &str = "__";

/// Name of the function a `tool_search` tool is shown as.
pub(super) const TOOL_SEARCH_NAME: &str = "tool_search";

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
        // Unnamed, so a second one is kept and rejected as a duplicate name.
        ResponsesTool::ToolSearch(_) => tools.push(declared),
        declared @ (ResponsesTool::Function(_) | ResponsesTool::Custom(_)) => {
            let existing = tools.iter_mut().find(|tool| match (&**tool, &declared) {
                (ResponsesTool::Function(a), ResponsesTool::Function(b)) => a.name == b.name,
                (ResponsesTool::Custom(a), ResponsesTool::Custom(b)) => a.name == b.name,
                _ => false,
            });
            match existing {
                Some(existing) => *existing = declared,
                None => tools.push(declared),
            }
        }
        ResponsesTool::Namespace(NamespaceTool {
            name,
            description,
            tools: functions,
        }) => {
            let mut new_functions = Vec::new();
            for function in functions {
                // Like Python, a tool is keyed by its type and name.
                let existing = namespaces_named(tools, &name)
                    .flat_map(|namespace| namespace.tools.iter_mut())
                    .chain(&mut new_functions)
                    .find(|existing| {
                        mem::discriminant(&**existing) == mem::discriminant(&function)
                            && existing.name() == function.name()
                    });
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
        // Hosted tools have no name to merge on.
        hosted => tools.push(hosted),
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
/// their identities, and the names of `custom` tools, for reporting calls and
/// resolving `tool_choice`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ResponsesToolNames {
    /// Flat name of each namespaced function -> byte length of its namespace.
    /// Like Python, a later function with the same flat name wins.
    namespaced: HashMap<String, usize>,
    /// Whether the request has a `tool_search` tool, whose function calls are
    /// tool search calls.
    tool_search: bool,
    /// Names the model calls `custom` tools by, namespaced ones flattened.
    custom: HashSet<String>,
    /// Called name of each tool a `tool_search_output` loaded -> its type and
    /// namespace. Like Python's `_undeclared_tools`, the first loaded tool of
    /// a name keeps it: a later loaded tool of another type or namespace is
    /// skipped, so a call's identity always matches the tool's definition.
    loaded: HashMap<String, LoadedTool>,
}

/// What a loaded tool of a called name is, for [`ResponsesToolNames::load`].
#[derive(Debug, Clone, PartialEq)]
struct LoadedTool {
    custom: bool,
    namespace: Option<String>,
}

/// How a loaded tool's called name relates to the tools seen before it.
enum LoadedName {
    /// The first loaded tool of the name, or a repeat of it.
    New,
    /// The name of a declared tool, which keeps its definition.
    Declared,
    /// The name of an earlier loaded tool of another type or namespace.
    Taken,
}

impl ResponsesToolNames {
    /// Convert the request tools to the function tools the model is shown, in
    /// request order, together with the names to map calls back.
    pub(super) fn convert(tools: &[ResponsesTool]) -> (Vec<ChatTool>, Self) {
        let mut names = Self::default();
        let chat_tools = names.convert_tools(tools, &[]);
        (chat_tools, names)
    }

    /// Convert the tools a `tool_search_output` item loaded like the request
    /// tools, and record their names. A flat name the request already
    /// declares keeps the declared tool's identity, as the declared tool keeps
    /// its definition. A name loaded earlier as another tool keeps that tool.
    ///
    /// Returns the function tools, and the loaded tools a tool choice can
    /// name: like Python's `_undeclared_tools`, neither skipped tools nor
    /// tools named like a declared one.
    pub(super) fn load(
        &mut self,
        tools: &[ResponsesTool],
        declared: &[ChatTool],
    ) -> Result<(Vec<ChatTool>, Vec<ResponsesTool>), ApiError> {
        if tools.iter().any(|tool| matches!(tool, ResponsesTool::ToolSearch(_))) {
            bail_invalid_request!(
                param = "input",
                "tool_search_output items cannot load a tool_search tool."
            );
        }
        // `kept` is converted, so a declared name keeps its declared
        // identity; `undeclared` is what a tool choice can name.
        let mut kept = Vec::with_capacity(tools.len());
        let mut undeclared = Vec::with_capacity(tools.len());
        for tool in tools {
            match tool {
                ResponsesTool::Function(Function { name, .. })
                | ResponsesTool::Custom(CustomTool { name, .. }) => {
                    let custom = matches!(tool, ResponsesTool::Custom(_));
                    match self.classify_loaded(name, custom, None, declared) {
                        LoadedName::New => {
                            kept.push(tool.clone());
                            undeclared.push(tool.clone());
                        }
                        LoadedName::Declared => kept.push(tool.clone()),
                        LoadedName::Taken => {}
                    }
                }
                ResponsesTool::Namespace(namespace) => {
                    let mut kept_members = Vec::new();
                    let mut undeclared_members = Vec::new();
                    for member in &namespace.tools {
                        let called_name = ToolIdentity {
                            namespace: Some(&namespace.name),
                            name: member.name(),
                        }
                        .flat_name();
                        let custom = matches!(member, NamespacedTool::Custom(_));
                        match self.classify_loaded(
                            &called_name,
                            custom,
                            Some(&namespace.name),
                            declared,
                        ) {
                            LoadedName::New => {
                                kept_members.push(member.clone());
                                undeclared_members.push(member.clone());
                            }
                            LoadedName::Declared => kept_members.push(member.clone()),
                            LoadedName::Taken => {}
                        }
                    }
                    for (list, members) in [
                        (&mut kept, kept_members),
                        (&mut undeclared, undeclared_members),
                    ] {
                        if !members.is_empty() {
                            list.push(ResponsesTool::Namespace(NamespaceTool {
                                tools: members,
                                ..namespace.clone()
                            }));
                        }
                    }
                }
                // Hosted tools are skipped by the conversion.
                _ => kept.push(tool.clone()),
            }
        }
        Ok((self.convert_tools(&kept, declared), undeclared))
    }

    /// Whether a loaded tool called `called_name` is the first loaded tool of
    /// that name (or a repeat of it), names a declared tool, or names an
    /// earlier loaded tool of another type or namespace.
    fn classify_loaded(
        &mut self,
        called_name: &str,
        custom: bool,
        namespace: Option<&str>,
        declared: &[ChatTool],
    ) -> LoadedName {
        if declared.iter().any(|tool| tool.name == called_name) {
            return LoadedName::Declared;
        }
        let tool = LoadedTool {
            custom,
            namespace: namespace.map(str::to_owned),
        };
        if *self.loaded.entry(called_name.to_owned()).or_insert_with(|| tool.clone()) == tool {
            LoadedName::New
        } else {
            LoadedName::Taken
        }
    }

    /// Convert `tools` to function tools, recording the flat names of
    /// namespaced functions except those in `declared`.
    fn convert_tools(&mut self, tools: &[ResponsesTool], declared: &[ChatTool]) -> Vec<ChatTool> {
        let mut chat_tools = Vec::with_capacity(tools.len());
        for tool in tools {
            match tool {
                ResponsesTool::Function(function) => {
                    chat_tools.push(ChatTool::from(function.clone()));
                }
                ResponsesTool::Custom(tool) => {
                    if !declared.iter().any(|declared| declared.name == tool.name) {
                        self.custom.insert(tool.name.clone());
                    }
                    chat_tools.push(custom_tool_function(tool));
                }
                ResponsesTool::Namespace(namespace) => {
                    for tool in &namespace.tools {
                        let identity = ToolIdentity {
                            namespace: Some(&namespace.name),
                            name: tool.name(),
                        };
                        let flat_name = identity.flat_name().into_owned();
                        let chat_tool = match tool {
                            NamespacedTool::Function(function) => ChatTool::from(function.clone()),
                            NamespacedTool::Custom(tool) => custom_tool_function(tool),
                        };
                        if !declared.iter().any(|tool| tool.name == flat_name) {
                            self.namespaced.insert(flat_name.clone(), namespace.name.len());
                            if matches!(tool, NamespacedTool::Custom(_)) {
                                self.custom.insert(flat_name.clone());
                            }
                        }
                        chat_tools.push(ChatTool {
                            name: flat_name,
                            ..chat_tool
                        });
                    }
                }
                ResponsesTool::ToolSearch(tool_search) => {
                    self.tool_search = true;
                    chat_tools.push(tool_search_function(tool_search));
                }
                // Hosted tools never run here, so the model is not shown them.
                ResponsesTool::ApplyPatch(_)
                | ResponsesTool::CodeInterpreter(_)
                | ResponsesTool::Computer(_)
                | ResponsesTool::ComputerUsePreview(_)
                | ResponsesTool::FileSearch(_)
                | ResponsesTool::ImageGeneration(_)
                | ResponsesTool::LocalShell(_)
                | ResponsesTool::Mcp(_)
                | ResponsesTool::ProgrammaticToolCalling(_)
                | ResponsesTool::Shell(_)
                | ResponsesTool::WebSearch(_)
                | ResponsesTool::WebSearch20250826(_)
                | ResponsesTool::WebSearchPreview(_)
                | ResponsesTool::WebSearchPreview20250311(_) => {}
            }
        }
        chat_tools
    }

    /// Whether a call of `called_name` is a tool search call.
    pub(super) fn is_tool_search(&self, called_name: &str) -> bool {
        self.tool_search && called_name == TOOL_SEARCH_NAME
    }

    /// Whether a called tool name is a `custom` tool's.
    pub(super) fn is_custom(&self, called_name: &str) -> bool {
        self.custom.contains(called_name)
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

    /// Resolve a named tool choice to the name the model sees, among `tools`:
    /// the request tools, then the tools its `tool_search_output` items
    /// loaded.
    ///
    /// An exact tool name (including a flat `<namespace>__<name>`) wins;
    /// otherwise a function name defined in exactly one namespace selects
    /// that function. A function loaded again counts once.
    pub(super) fn resolve_choice<'a>(
        &self,
        name: String,
        tools: impl IntoIterator<Item = &'a ResponsesTool> + Clone,
    ) -> Result<String, ApiError> {
        let is_exact = self.namespaced.contains_key(&name)
            || self.is_custom(&name)
            || self.is_tool_search(&name)
            || tools.clone().into_iter().any(
                |tool| matches!(tool, ResponsesTool::Function(function) if function.name == name),
            );
        if is_exact {
            return Ok(name);
        }
        let mut candidates = tools
            .into_iter()
            .filter_map(|tool| match tool {
                ResponsesTool::Namespace(namespace) => Some(namespace),
                _ => None,
            })
            .flat_map(|namespace| {
                namespace.tools.iter().filter(|tool| tool.name() == name).map(|_| {
                    ToolIdentity {
                        namespace: Some(&namespace.name),
                        name: &name,
                    }
                    .flat_name()
                    .into_owned()
                })
            })
            .unique()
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

/// The function a `tool_search` tool is shown as: its own description and
/// schema, or Python's defaults when they are omitted or empty.
fn tool_search_function(tool: &ToolSearchTool) -> ChatTool {
    let description = tool.description.as_deref().filter(|text| !text.is_empty());
    let parameters = tool.parameters.as_ref().filter(|schema| !schema.is_empty());
    ChatTool {
        name: TOOL_SEARCH_NAME.to_string(),
        description: Some(
            description
                .unwrap_or("Search for tools that are not loaded yet and load the matching ones.")
                .to_string(),
        ),
        parameters: parameters.map_or_else(
            || {
                json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "What to search the available tools for.",
                        }
                    },
                    "required": ["query"],
                })
            },
            |schema| Value::Object(schema.clone()),
        ),
        strict: None,
        defer_loading: None,
    }
}

/// Name of the single string argument of the function a `custom` tool is
/// shown as.
const CUSTOM_TOOL_INPUT_KEY: &str = "input";

/// The function a `custom` tool is shown as: one string argument carrying
/// the tool's free-form input. A grammar format is written into the
/// description, as Python does; nothing constrains the input to it.
fn custom_tool_function(tool: &CustomTool) -> ChatTool {
    let description = match &tool.format {
        Some(CustomToolFormat::Grammar(CustomToolGrammar { syntax, definition })) => {
            let guidance = format!(
                "The `{CUSTOM_TOOL_INPUT_KEY}` argument must match this {} grammar:\n{definition}",
                syntax.as_str()
            );
            Some(match &tool.description {
                Some(description) if !description.is_empty() => {
                    format!("{description}\n\n{guidance}")
                }
                _ => guidance,
            })
        }
        Some(CustomToolFormat::Text) | None => tool.description.clone(),
    };
    ChatTool {
        name: tool.name.clone(),
        description,
        parameters: json!({
            "type": "object",
            "properties": {
                CUSTOM_TOOL_INPUT_KEY: {
                    "type": "string",
                    "description": "The text payload for this tool."
                }
            },
            "required": [CUSTOM_TOOL_INPUT_KEY],
            "additionalProperties": false
        }),
        strict: None,
        defer_loading: tool.defer_loading,
    }
}

/// The arguments of a replayed `custom_tool_call` with this input, spelled as
/// Python's `json.dumps` writes them, so a template that prints arguments
/// verbatim renders the same prompt.
pub(super) fn encode_custom_tool_input(input: &str) -> String {
    format!("{{\"{CUSTOM_TOOL_INPUT_KEY}\": {}}}", Value::from(input))
}

/// The input of a completed `custom` tool call. Arguments without a string
/// `input` pass through as the input.
fn decode_custom_tool_input(arguments: &str) -> String {
    match serde_json::from_str::<Map<String, Value>>(arguments) {
        Ok(mut object) => match object.remove(CUSTOM_TOOL_INPUT_KEY) {
            Some(Value::String(input)) => input,
            _ => arguments.to_owned(),
        },
        Err(_) => arguments.to_owned(),
    }
}

/// Decodes the input of a streamed `custom` tool call from its arguments, so
/// streamed input deltas stay a prefix of the final input.
///
/// Input is decoded while the arguments start as `{"input": "`, up to the
/// last complete escape; arguments of any other shape stream no input until
/// the call ends.
#[derive(Debug)]
pub(super) struct CustomToolInputDecoder {
    /// The arguments received so far.
    arguments: String,
    /// The input decoded so far.
    input: String,
    /// End of the arguments decoded into `input`, `Some(0)` until the input
    /// string opens, `None` once decoding stops.
    end: Option<usize>,
}

impl CustomToolInputDecoder {
    pub(super) fn new() -> Self {
        Self {
            arguments: String::new(),
            input: String::new(),
            end: Some(0),
        }
    }

    /// Append an arguments delta, returning the newly decoded input.
    pub(super) fn push(&mut self, delta: &str) -> String {
        self.arguments.push_str(delta);
        let Some(mut end) = self.end else {
            return String::new();
        };
        if end == 0 {
            match input_string_start(&self.arguments) {
                InputStart::Pending => return String::new(),
                InputStart::At(start) => end = start,
                InputStart::Mismatch => {
                    self.end = None;
                    return String::new();
                }
            }
        }
        let (cut, closed) = complete_string_prefix(&self.arguments[end..]);
        match serde_json::from_str::<String>(&format!("\"{}\"", &self.arguments[end..end + cut])) {
            Ok(chunk) => {
                self.input.push_str(&chunk);
                self.end = (!closed).then_some(end + cut);
                chunk
            }
            Err(_) => {
                self.end = None;
                String::new()
            }
        }
    }

    /// Finish the call with its final arguments, by default the streamed
    /// ones. Returns the input delta still to stream, if any, and the input.
    /// Like Python, input that does not extend the streamed input is resent
    /// in full.
    pub(super) fn finish(self, final_arguments: Option<&str>) -> (Option<String>, String) {
        let input = decode_custom_tool_input(final_arguments.unwrap_or(&self.arguments));
        let delta = match input.strip_prefix(self.input.as_str()) {
            Some("") => None,
            Some(rest) => Some(rest.to_owned()),
            None => Some(input.clone()),
        };
        (delta, input)
    }
}

/// Where the text of the `input` string starts in shim arguments.
enum InputStart {
    /// The arguments so far can still start as `{"input": "`.
    Pending,
    /// Byte offset of the string's text.
    At(usize),
    Mismatch,
}

/// Match the `{"input": "` head of shim arguments, with any JSON whitespace
/// between its tokens.
fn input_string_start(arguments: &str) -> InputStart {
    let mut rest = arguments;
    for token in ["{", "\"input\"", ":", "\""] {
        rest = rest.trim_start_matches([' ', '\t', '\n', '\r']);
        match rest.strip_prefix(token) {
            Some(after) => rest = after,
            None if token.starts_with(rest) => return InputStart::Pending,
            None => return InputStart::Mismatch,
        }
    }
    InputStart::At(arguments.len() - rest.len())
}

/// Length of the prefix of JSON string text that ends after the last
/// complete character or escape, and whether the string closes right after
/// it. A high surrogate escape is held back until its pair arrives.
fn complete_string_prefix(text: &str) -> (usize, bool) {
    let bytes = text.as_bytes();
    let mut end = 0;
    while end < bytes.len() {
        let len = match bytes[end] {
            b'"' => return (end, true),
            b'\\' => match bytes.get(end + 1) {
                Some(b'u') if text.get(end + 2..end + 4).is_some_and(is_high_surrogate_prefix) => {
                    12
                }
                Some(b'u') => 6,
                _ => 2,
            },
            _ => 1,
        };
        if end + len > bytes.len() {
            break;
        }
        end += len;
    }
    (end, false)
}

/// Whether the first two hex digits of a `\u` escape make a high surrogate
/// (`D800`..=`DBFF`).
fn is_high_surrogate_prefix(digits: &str) -> bool {
    matches!(
        digits.as_bytes(),
        [b'd' | b'D', b'8' | b'9' | b'a' | b'b' | b'A' | b'B']
    )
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

        let (shown, _) = ResponsesToolNames::convert(&tools);

        let names = shown.iter().map(|tool| tool.name.as_str()).collect::<Vec<_>>();
        assert_eq!(names, ["lookup", "crm__get_contact"]);
        assert_eq!(shown[1].description.as_deref(), Some("Get a contact."));
        assert_eq!(shown[1].parameters, json!({"type": "object"}));
        assert_eq!(shown[1].strict, Some(true));
    }

    /// Like Python, a namespace's custom tool is a function under its flat
    /// name, whose calls are custom calls reported with the namespace.
    #[test]
    fn custom_tools_inside_a_namespace_use_their_flat_names() {
        let tools = request_tools(json!([{
            "type": "namespace",
            "name": "crm",
            "description": "CRM tools.",
            "tools": [
                {"type": "function", "name": "get_contact"},
                {"type": "custom", "name": "raw_query", "description": "Run SQL."}
            ]
        }]));

        let (shown, names) = ResponsesToolNames::convert(&tools);

        let shown = shown
            .iter()
            .map(|tool| (tool.name.as_str(), tool.parameters["required"].clone()))
            .collect_vec();
        assert_eq!(
            shown,
            [
                ("crm__get_contact", Value::Null),
                ("crm__raw_query", json!(["input"]))
            ]
        );
        assert!(names.is_custom("crm__raw_query") && !names.is_custom("raw_query"));
        assert!(!names.is_custom("crm__get_contact"));
        assert_eq!(
            names.decode("crm__raw_query"),
            ToolIdentity {
                namespace: Some("crm"),
                name: "raw_query"
            }
        );
        assert_eq!(
            names.resolve_choice("raw_query".to_owned(), &tools).expect("resolve"),
            "crm__raw_query"
        );

        // A tool search loads them the same way.
        let (_, mut names) = ResponsesToolNames::convert(&[]);
        let loaded = names
            .load(
                &request_tools(json!([{
                    "type": "namespace",
                    "name": "files",
                    "description": "Files.",
                    "tools": [{"type": "custom", "name": "edit"}]
                }])),
                &[],
            )
            .unwrap()
            .0;
        assert_eq!(loaded[0].name, "files__edit");
        assert!(names.is_custom("files__edit"));
    }

    /// Like Python, namespace members are merged by type and name: a custom
    /// tool does not replace a function of the same name.
    #[test]
    fn declared_namespace_tools_merge_by_type_and_name() {
        let namespace = |tools: Value| json!({"type": "namespace", "name": "crm", "description": "CRM.", "tools": tools});
        let (_, tools) = hoist(
            json!([additional_tools(json!([
                namespace(json!([{"type": "function", "name": "q", "description": "old"}])),
                namespace(json!([
                    {"type": "custom", "name": "q", "description": "custom"},
                    {"type": "function", "name": "q", "description": "new"}
                ]))
            ]))]),
            json!([]),
        );

        assert_eq!(summary(&tools), ["crm: CRM. [q: new, custom q: custom]"]);
    }

    #[test]
    fn custom_tools_are_shown_as_single_string_functions() {
        let tools = request_tools(json!([{
            "type": "custom",
            "name": "apply_patch",
            "description": "Edit files.",
            "format": {"type": "text"},
            "defer_loading": true
        }, {
            "type": "custom",
            "name": "sql",
            "format": {"type": "grammar", "syntax": "regex", "definition": "SELECT .*"}
        }, {
            "type": "custom",
            "name": "math",
            "description": "Evaluate.",
            "format": {"type": "grammar", "syntax": "lark", "definition": "start: NUMBER"}
        }]));

        let (shown, names) = ResponsesToolNames::convert(&tools);

        expect![[r#"
            [
                Tool {
                    name: "apply_patch",
                    description: Some(
                        "Edit files.",
                    ),
                    parameters: Object {
                        "type": String("object"),
                        "properties": Object {
                            "input": Object {
                                "type": String("string"),
                                "description": String("The text payload for this tool."),
                            },
                        },
                        "required": Array [
                            String("input"),
                        ],
                        "additionalProperties": Bool(false),
                    },
                    strict: None,
                    defer_loading: Some(
                        true,
                    ),
                },
                Tool {
                    name: "sql",
                    description: Some(
                        "The `input` argument must match this regex grammar:\nSELECT .*",
                    ),
                    parameters: Object {
                        "type": String("object"),
                        "properties": Object {
                            "input": Object {
                                "type": String("string"),
                                "description": String("The text payload for this tool."),
                            },
                        },
                        "required": Array [
                            String("input"),
                        ],
                        "additionalProperties": Bool(false),
                    },
                    strict: None,
                    defer_loading: None,
                },
                Tool {
                    name: "math",
                    description: Some(
                        "Evaluate.\n\nThe `input` argument must match this lark grammar:\nstart: NUMBER",
                    ),
                    parameters: Object {
                        "type": String("object"),
                        "properties": Object {
                            "input": Object {
                                "type": String("string"),
                                "description": String("The text payload for this tool."),
                            },
                        },
                        "required": Array [
                            String("input"),
                        ],
                        "additionalProperties": Bool(false),
                    },
                    strict: None,
                    defer_loading: None,
                },
            ]
        "#]]
        .assert_debug_eq(&shown);
        assert!(names.is_custom("apply_patch") && !names.is_custom("lookup"));
        assert_eq!(
            names.resolve_choice("apply_patch".to_owned(), &tools).expect("resolve"),
            "apply_patch"
        );
    }

    #[test]
    fn custom_tool_input_round_trips_through_its_arguments() {
        for input in ["", "*** Begin Patch\n\"quoted\" \\ \u{e9} \u{1f600}\u{1}"] {
            let arguments = encode_custom_tool_input(input);
            assert_eq!(decode_custom_tool_input(&arguments), input, "{arguments}");
        }
        expect![[r#"{"input": "a\"b\nc"}"#]].assert_eq(&encode_custom_tool_input("a\"b\nc"));
        // Arguments without a string `input` are the input.
        for arguments in ["raw text", "{\"input\": 1}", "[\"x\"]"] {
            assert_eq!(decode_custom_tool_input(arguments), arguments);
        }
    }

    /// Stream `arguments` in chunks of `chunk_len` bytes (at char
    /// boundaries), returning the streamed input deltas and the final input.
    fn stream_custom_input(arguments: &str, chunk_len: usize) -> (Vec<String>, String) {
        let mut decoder = CustomToolInputDecoder::new();
        let mut deltas = Vec::new();
        let mut start = 0;
        while start < arguments.len() {
            let mut end = (start + chunk_len).min(arguments.len());
            while !arguments.is_char_boundary(end) {
                end += 1;
            }
            deltas.push(decoder.push(&arguments[start..end]));
            start = end;
        }
        let (rest, input) = decoder.finish(None);
        deltas.extend(rest);
        (deltas, input)
    }

    #[test]
    fn streamed_custom_input_is_a_prefix_of_the_final_input() {
        let arguments = r#"{"input": "a\"b\n\u00e9 \ud83d\ude00 é"}"#;
        for chunk_len in 1..=arguments.len() {
            let (deltas, input) = stream_custom_input(arguments, chunk_len);
            assert_eq!(input, "a\"b\n\u{e9} \u{1f600} \u{e9}");
            assert_eq!(
                deltas.concat(),
                input,
                "chunk length {chunk_len}: {deltas:?}"
            );
        }
        expect![[r#"
            [
                "",
                "",
                "a",
                "\"b",
                "\n",
                "é ",
                "",
                "",
                "😀",
                " é",
                "",
            ]
        "#]]
        .assert_debug_eq(&stream_custom_input(arguments, 4).0);
        // Arguments of another shape stream their input when the call ends.
        expect![[r#"
            (
                [
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "ab",
                ],
                "ab",
            )
        "#]]
        .assert_debug_eq(&stream_custom_input(r#"{"note": 1, "input": "ab"}"#, 4));
        expect![[r#"
            (
                [
                    "",
                    "",
                    "",
                    "",
                    "*** Begin Patch",
                ],
                "*** Begin Patch",
            )
        "#]]
        .assert_debug_eq(&stream_custom_input("*** Begin Patch", 4));
    }

    #[test]
    fn called_flat_names_resolve_to_the_namespaced_function() {
        let (_, names) = ResponsesToolNames::convert(&request_tools(json!([
            {"type": "function", "name": "lookup"},
            namespace("mcp__computer_use", &["get_app_state"]),
        ])));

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
        let (_, names) = ResponsesToolNames::convert(&tools);
        let resolve = |name: &str| names.resolve_choice(name.to_string(), &tools);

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

    /// A `tool_search` tool is a `tool_search` function with Python's default
    /// description and schema, or with its own; calls of it are tool search
    /// calls, and a named choice selects it.
    #[test]
    fn tool_search_is_shown_as_a_function() {
        let tools = request_tools(json!([
            {"type": "tool_search", "execution": "client"},
            {"type": "function", "name": "jira_search", "defer_loading": true},
            namespace("catalog", &["tool_search"]),
        ]));
        let (shown, names) = ResponsesToolNames::convert(&tools);

        expect![[r#"
            [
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
                },
                Tool {
                    name: "jira_search",
                    description: None,
                    parameters: Null,
                    strict: None,
                    defer_loading: Some(
                        true,
                    ),
                },
                Tool {
                    name: "catalog__tool_search",
                    description: None,
                    parameters: Null,
                    strict: None,
                    defer_loading: None,
                },
            ]
        "#]]
        .assert_debug_eq(&shown);
        assert!(names.is_tool_search("tool_search"));
        assert!(!names.is_tool_search("catalog__tool_search"));
        assert_eq!(
            names.resolve_choice("tool_search".to_string(), &tools).unwrap(),
            "tool_search"
        );

        let own = request_tools(json!([{
            "type": "tool_search",
            "execution": "client",
            "description": "Find tools",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        }]));
        let (shown, _) = ResponsesToolNames::convert(&own);
        assert_eq!(shown[0].description.as_deref(), Some("Find tools"));
        assert_eq!(
            shown[0].parameters,
            json!({"type": "object", "properties": {"q": {"type": "string"}}})
        );

        // Without a `tool_search` tool, a function of that name is ordinary.
        let (_, names) = ResponsesToolNames::convert(&request_tools(
            json!([{"type": "function", "name": "tool_search"}]),
        ));
        assert!(!names.is_tool_search("tool_search"));
    }

    /// This frontend runs no tool search itself.
    #[test]
    fn tool_search_tools_must_be_client_executed() {
        for (tool, expected) in [
            (json!({"type": "tool_search"}), "missing field `execution`"),
            (
                json!({"type": "tool_search", "execution": "server"}),
                "unknown variant `server`, expected `client`",
            ),
        ] {
            let error = serde_json::from_value::<Vec<ResponsesTool>>(json!([tool]))
                .expect_err("server-executed tool search");
            let report = error.to_report_string();
            assert!(report.contains(expected), "{report}");
        }
    }

    #[test]
    fn loaded_custom_tools_preserve_declared_functions() {
        let declared = request_tools(json!([{"type": "function", "name": "lookup"}]));
        let (shown, mut names) = ResponsesToolNames::convert(&declared);
        names
            .load(
                &request_tools(json!([
                    {"type": "custom", "name": "lookup"},
                    {"type": "custom", "name": "edit"},
                ])),
                &shown,
            )
            .unwrap();
        assert!(!names.is_custom("lookup"));
        assert!(names.is_custom("edit"));
    }

    /// Like Python's `_undeclared_tools`, the first loaded tool of a called
    /// name keeps it: a later one of another type or namespace is skipped, in
    /// the same search result or a later one, and a repeat is kept.
    #[test]
    fn a_loaded_name_keeps_its_first_tool() {
        let (_, mut names) = ResponsesToolNames::convert(&[]);
        // Each tool as its name, with `(custom)` for a custom tool's function.
        let mut load = |tools: Value| {
            names
                .load(&request_tools(tools), &[])
                .unwrap()
                .0
                .into_iter()
                .map(
                    |tool| match tool.parameters["required"] == json!(["input"]) {
                        true => format!("{} (custom)", tool.name),
                        false => tool.name,
                    },
                )
                .collect_vec()
        };
        let get_weather = json!({"type": "function", "name": "get_weather"});
        assert_eq!(
            load(json!([
                {"type": "custom", "name": "get_weather"},
                get_weather,
                {"type": "function", "name": "gh__open_pr"},
                namespace("gh", &["open_pr", "close_pr"]),
            ])),
            ["get_weather (custom)", "gh__open_pr", "gh__close_pr"]
        );
        assert_eq!(
            load(json!([get_weather, {"type": "custom", "name": "get_weather"}])),
            ["get_weather (custom)"]
        );
        assert!(names.is_custom("get_weather"));
        assert_eq!(
            names.decode("gh__open_pr"),
            ToolIdentity {
                namespace: None,
                name: "gh__open_pr"
            }
        );
        assert_eq!(names.decode("gh__close_pr").namespace, Some("gh"));
    }

    /// Loaded namespaced functions report their namespace, unless the request
    /// declares the flat name as a function of its own.
    #[test]
    fn loaded_namespaced_functions_report_their_namespace() {
        let declared = request_tools(json!([{"type": "function", "name": "gh__open_pr"}]));
        let (declared_shown, mut names) = ResponsesToolNames::convert(&declared);
        let loaded = names
            .load(
                &request_tools(json!([
                    namespace("gh", &["open_pr", "close_pr"]),
                    {"type": "function", "name": "jira_search"},
                    {"type": "web_search"},
                ])),
                &declared_shown,
            )
            .unwrap()
            .0;

        let loaded_names = loaded.iter().map(|tool| tool.name.as_str()).collect::<Vec<_>>();
        assert_eq!(loaded_names, ["gh__open_pr", "gh__close_pr", "jira_search"]);
        let bare = |name| ToolIdentity {
            namespace: None,
            name,
        };
        assert_eq!(names.decode("gh__open_pr"), bare("gh__open_pr"));
        assert_eq!(
            names.decode("gh__close_pr"),
            ToolIdentity {
                namespace: Some("gh"),
                name: "close_pr",
            }
        );

        let error = names
            .load(
                &request_tools(json!([{"type": "tool_search", "execution": "client"}])),
                &declared_shown,
            )
            .expect_err("tool search tool in a search result");
        assert!(matches!(
            error,
            ApiError::InvalidRequest {
                param: Some("input"),
                ..
            }
        ));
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
        let custom = |custom: &CustomTool| {
            format!(
                "custom {}: {}",
                custom.name,
                custom.description.as_deref().unwrap_or_default()
            )
        };
        tools
            .iter()
            .map(|tool| match tool {
                ResponsesTool::Function(f) => function(f),
                ResponsesTool::Custom(c) => custom(c),
                ResponsesTool::Namespace(namespace) => format!(
                    "{}: {} [{}]",
                    namespace.name,
                    namespace.description,
                    namespace
                        .tools
                        .iter()
                        .map(|tool| match tool {
                            NamespacedTool::Function(f) => function(f),
                            NamespacedTool::Custom(c) => custom(c),
                        })
                        .join(", ")
                ),
                ResponsesTool::ToolSearch(_) => "tool_search".to_string(),
                hosted => format!("{hosted:?}"),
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

    #[test]
    fn additional_custom_tools_replace_custom_tools_of_the_same_name() {
        let custom = |description: &str| json!({"type": "custom", "name": "apply_patch", "description": description});
        let (_, tools) = hoist(
            json!([
                additional_tools(json!([custom("v2"), function("apply_patch", "v1")])),
                {"role": "user", "content": "hi"},
            ]),
            json!([custom("v1")]),
        );

        expect![[r#"
            [
                "custom apply_patch: v2",
                "apply_patch: v1",
            ]
        "#]]
        .assert_debug_eq(&summary(&tools));
    }
}
