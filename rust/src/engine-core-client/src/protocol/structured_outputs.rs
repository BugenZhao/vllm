// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use enum_as_inner::EnumAsInner;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::error::{Error, Result};

mod nesting;
mod xgrammar;

/// Structured-output backend selected for EngineCore grammar compilation.
///
/// Python vLLM stores this in `StructuredOutputsParams._backend` after request
/// validation. The Rust frontend has no request-level selection: every
/// request uses the server's configured backend, set when the request is
/// lowered to [`EngineCoreStructuredOutputsParams`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StructuredOutputBackend {
    /// The server default. Python's `auto` maps here: the Rust frontend has no
    /// per-request fallback to another backend.
    #[default]
    #[serde(alias = "auto")]
    Xgrammar,
    Guidance,
    Outlines,
}

impl StructuredOutputBackend {
    /// Reject a constraint this backend cannot compile, or would accept but
    /// enforce only in part, as Python's request validation for the backend
    /// does.
    pub fn check_supported(self, constraint: &StructuredOutputConstraint) -> Result<()> {
        use StructuredOutputBackend::*;
        use StructuredOutputConstraint::*;

        let unsupported = |message: &str| {
            Err(Error::InvalidStructuredOutputsParams {
                message: message.to_string(),
            })
        };
        match (self, constraint) {
            (Xgrammar, Json(schema)) if xgrammar::has_unsupported_json_features(schema) => {
                unsupported("The provided JSON schema contains features not supported by xgrammar.")
            }
            (Guidance, StructuralTag(tag)) if !is_legacy_structural_tag(tag) => unsupported(
                "The guidance structured outputs backend only supports structural tags \
                 with `structures` and `triggers`.",
            ),
            (Outlines, JsonObject) => unsupported(
                "Outlines structured outputs backend does not support json_object specifications",
            ),
            (Outlines, Grammar(_)) => unsupported(
                "Outlines structured outputs backend does not support grammar specifications",
            ),
            (Outlines, StructuralTag(_)) => unsupported(
                "Outlines structured outputs backend does not support structural_tag \
                 specifications",
            ),
            _ => Ok(()),
        }
    }
}

/// Whether a structural tag uses the legacy `structures`/`triggers` shape, the
/// only one the guidance backend reads.
fn is_legacy_structural_tag(tag: &str) -> bool {
    serde_json::from_str::<Value>(tag)
        .is_ok_and(|tag| tag.get("structures").is_some() && tag.get("triggers").is_some())
}

/// The single structured-output constraint selected for a request.
#[derive(Debug, Clone, PartialEq, EnumAsInner)]
pub enum StructuredOutputConstraint {
    /// JSON schema constraining the output.
    Json(Map<String, Value>),
    /// Regular expression the output must match.
    Regex(String),
    /// List of allowed output strings (the model must produce one of these).
    Choice(Vec<String>),
    /// Context-free grammar (in EBNF-like notation) the output must conform to.
    Grammar(String),
    /// Output must be valid JSON (free-form, no schema).
    JsonObject,
    /// Structural tag configuration (JSON-encoded string).
    StructuralTag(String),
}

/// Additional structured-output options that do not select the constraint mode.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StructuredOutputOptions {
    /// Disable any additional whitespace in guided JSON output.
    pub disable_any_whitespace: bool,
    /// Disable `additionalProperties` in JSON schema output.
    pub disable_additional_properties: bool,
    /// Custom whitespace pattern for guided JSON output.
    pub whitespace_pattern: Option<String>,
}

/// Parameters for configuring structured outputs (guided decoding).
///
/// This is the semantic Rust representation: exactly one constraint mode is
/// always selected. The Python/msgpack product-shaped representation is kept in
/// the private wire type below and used only at serde boundaries.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/sampling_params.py#L36-L107>
#[derive(Debug, Clone, PartialEq)]
pub struct StructuredOutputsParams {
    pub constraint: StructuredOutputConstraint,
    pub options: StructuredOutputOptions,
}

impl StructuredOutputsParams {
    pub fn json(schema: Map<String, Value>) -> Self {
        Self::from_constraint(StructuredOutputConstraint::Json(schema))
    }

    pub fn regex(regex: impl Into<String>) -> Self {
        Self::from_constraint(StructuredOutputConstraint::Regex(regex.into()))
    }

    pub fn choice(choice: Vec<String>) -> Self {
        Self::from_constraint(StructuredOutputConstraint::Choice(choice))
    }

    pub fn grammar(grammar: impl Into<String>) -> Self {
        Self::from_constraint(StructuredOutputConstraint::Grammar(grammar.into()))
    }

    pub fn json_object() -> Self {
        Self::from_constraint(StructuredOutputConstraint::JsonObject)
    }

    pub fn structural_tag(structural_tag: impl Into<String>) -> Self {
        Self::from_constraint(StructuredOutputConstraint::StructuralTag(
            structural_tag.into(),
        ))
    }

    fn from_constraint(constraint: StructuredOutputConstraint) -> Self {
        Self {
            constraint,
            options: StructuredOutputOptions::default(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        match &self.constraint {
            StructuredOutputConstraint::Grammar(grammar) if grammar.trim().is_empty() => {
                Err(Error::InvalidStructuredOutputsParams {
                    message: "structured_outputs.grammar cannot be an empty string".to_string(),
                })
            }
            StructuredOutputConstraint::Json(schema) => nesting::check_json_schema(schema),
            StructuredOutputConstraint::Choice(choice) if choice.is_empty() => {
                Err(Error::InvalidStructuredOutputsParams {
                    message: "structured_outputs.choice cannot be empty".to_string(),
                })
            }
            // NUL is never meaningful in a regex and the regex-to-grammar
            // conversion does not handle it; Python rejects it for every backend.
            StructuredOutputConstraint::Regex(regex) if regex.contains('\0') => {
                Err(Error::InvalidStructuredOutputsParams {
                    message: "structured_outputs.regex must not contain a NUL character ('\\x00')"
                        .to_string(),
                })
            }
            StructuredOutputConstraint::StructuralTag(tag) if tag.trim().is_empty() => {
                Err(Error::InvalidStructuredOutputsParams {
                    message: "structured_outputs.structural_tag cannot be an empty string"
                        .to_string(),
                })
            }
            StructuredOutputConstraint::StructuralTag(tag) => {
                let tag = serde_json::from_str::<Value>(tag).map_err(|_| {
                    Error::InvalidStructuredOutputsParams {
                        message: "Invalid structural tag specification.".to_string(),
                    }
                })?;
                nesting::check_structural_tag(&tag)
            }
            _ => Ok(()),
        }
    }
}

/// Structured-output parameters of an EngineCore request: the request's
/// constraint plus the backend selected to compile it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineCoreStructuredOutputsParams {
    #[serde(flatten)]
    pub params: StructuredOutputsParams,
    /// Python's internal `_backend`.
    #[serde(rename = "_backend")]
    pub backend: StructuredOutputBackend,
}

impl EngineCoreStructuredOutputsParams {
    /// Select `backend` for `params`, rejecting constraints that are invalid or
    /// that the backend cannot enforce.
    pub fn new(params: StructuredOutputsParams, backend: StructuredOutputBackend) -> Result<Self> {
        params.validate()?;
        backend.check_supported(&params.constraint)?;
        Ok(Self { params, backend })
    }
}

/// Wire-compatible structured-output payload used by Python engine-core.
///
/// Python models `StructuredOutputsParams` as a product-shaped dataclass with
/// several optional constraint fields, then validates that exactly one of those
/// fields is present. Rust exposes [`StructuredOutputsParams`] as an enum-backed
/// domain type instead, while using this private wire type for ser/de.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct WireStructuredOutputsParams {
    /// A schema object, or a JSON string of one.
    json: Option<Value>,
    regex: Option<String>,
    choice: Option<Vec<String>>,
    grammar: Option<String>,
    json_object: Option<bool>,
    #[serde(skip_serializing_if = "crate::protocol::is_false")]
    disable_any_whitespace: bool,
    #[serde(skip_serializing_if = "crate::protocol::is_false")]
    disable_additional_properties: bool,
    whitespace_pattern: Option<String>,
    structural_tag: Option<String>,
}

/// Parse the wire form of a JSON schema.
fn parse_json_schema(schema: Value) -> Result<Map<String, Value>> {
    match schema {
        Value::Object(schema) => Ok(schema),
        Value::String(schema) => {
            serde_json::from_str(&schema).map_err(|error| Error::InvalidStructuredOutputsParams {
                message: format!("Invalid JSON grammar specification: {error}"),
            })
        }
        _ => Err(Error::InvalidStructuredOutputsParams {
            message: "structured_outputs.json must be a JSON object or a string".to_string(),
        }),
    }
}

impl TryFrom<WireStructuredOutputsParams> for StructuredOutputsParams {
    type Error = Error;

    fn try_from(raw: WireStructuredOutputsParams) -> Result<Self> {
        use StructuredOutputConstraint::*;

        let mut constraint = None;

        macro_rules! insert_constraint {
            ($name:literal, $value:expr) => {
                if let Some(value) = $value {
                    if let Some((existing, _)) = constraint {
                        return Err(Error::InvalidStructuredOutputsParams {
                            message: format!(
                                "multiple structured output constraints specified: {existing}, {}",
                                $name
                            ),
                        });
                    }
                    constraint = Some(($name, value));
                }
            };
        }

        insert_constraint!(
            "json",
            raw.json.map(parse_json_schema).transpose()?.map(Json)
        );
        insert_constraint!("regex", raw.regex.map(Regex));
        insert_constraint!("choice", raw.choice.map(Choice));
        insert_constraint!("grammar", raw.grammar.map(Grammar));
        match raw.json_object {
            Some(true) => {
                insert_constraint!("json_object", Some(JsonObject))
            }
            Some(false) => {
                return Err(Error::InvalidStructuredOutputsParams {
                    message: "structured_outputs.json_object must be true if set; omit structured_outputs to disable structured outputs".to_string(),
                });
            }
            None => {}
        }
        insert_constraint!("structural_tag", raw.structural_tag.map(StructuralTag));

        let params = Self {
            constraint: constraint.map(|(_, c)| c).ok_or_else(|| {
                Error::InvalidStructuredOutputsParams {
                    message: "missing structured output constraint".to_string(),
                }
            })?,
            options: StructuredOutputOptions {
                disable_any_whitespace: raw.disable_any_whitespace,
                disable_additional_properties: raw.disable_additional_properties,
                whitespace_pattern: raw.whitespace_pattern,
            },
        };
        params.validate()?;
        Ok(params)
    }
}

impl From<StructuredOutputsParams> for WireStructuredOutputsParams {
    fn from(params: StructuredOutputsParams) -> Self {
        let mut raw = Self {
            disable_any_whitespace: params.options.disable_any_whitespace,
            disable_additional_properties: params.options.disable_additional_properties,
            whitespace_pattern: params.options.whitespace_pattern,
            ..Self::default()
        };

        match params.constraint {
            StructuredOutputConstraint::Json(schema) => raw.json = Some(Value::Object(schema)),
            StructuredOutputConstraint::Regex(regex) => raw.regex = Some(regex),
            StructuredOutputConstraint::Choice(choice) => raw.choice = Some(choice),
            StructuredOutputConstraint::Grammar(grammar) => raw.grammar = Some(grammar),
            StructuredOutputConstraint::JsonObject => raw.json_object = Some(true),
            StructuredOutputConstraint::StructuralTag(structural_tag) => {
                raw.structural_tag = Some(structural_tag);
            }
        }

        raw
    }
}

impl Serialize for StructuredOutputsParams {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        WireStructuredOutputsParams::from(self.clone()).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for StructuredOutputsParams {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        WireStructuredOutputsParams::deserialize(deserializer)?
            .try_into()
            .map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_outputs_ignores_request_backend() {
        let params: StructuredOutputsParams = serde_json::from_value(serde_json::json!({
            "json_object": true,
            "_backend": "outlines",
        }))
        .unwrap();

        assert_eq!(params.constraint, StructuredOutputConstraint::JsonObject);
        let value = serde_json::to_value(params).unwrap();
        assert!(value.get("_backend").is_none());
    }

    #[test]
    fn structured_outputs_rejects_missing_constraint() {
        let error =
            serde_json::from_value::<StructuredOutputsParams>(serde_json::json!({})).unwrap_err();

        assert!(error.to_string().contains("missing structured output constraint"));
    }

    #[test]
    fn structured_outputs_rejects_multiple_constraints() {
        let error = serde_json::from_value::<StructuredOutputsParams>(serde_json::json!({
            "json": {"type": "object"},
            "regex": ".*",
        }))
        .unwrap_err();

        assert!(
            error
                .to_string()
                .contains("multiple structured output constraints specified: json, regex")
        );
    }

    #[test]
    fn structured_outputs_rejects_json_object_false() {
        let error = serde_json::from_value::<StructuredOutputsParams>(serde_json::json!({
            "json_object": false,
        }))
        .unwrap_err();

        assert!(error.to_string().contains("json_object must be true"));
    }

    #[test]
    fn engine_core_receives_json_string_as_an_object() {
        let params = serde_json::from_value(serde_json::json!({
            "json": r#"{"type": "object", "properties": {"b": {}, "a": {}}}"#,
        }))
        .unwrap();
        let params =
            EngineCoreStructuredOutputsParams::new(params, StructuredOutputBackend::Xgrammar)
                .unwrap();

        let bytes = rmp_serde::to_vec_named(&params).unwrap();
        let payload: Value = rmp_serde::from_slice(&bytes).unwrap();
        expect_test::expect![[
            r#"{"json":{"type":"object","properties":{"b":{},"a":{}}},"_backend":"xgrammar"}"#
        ]]
        .assert_eq(&payload.to_string());
    }

    #[test]
    fn structured_outputs_rejects_json_other_than_an_object() {
        for (schema, expected) in [
            (serde_json::json!("  "), "EOF while parsing"),
            (serde_json::json!("not json"), "expected ident"),
            (serde_json::json!("true"), "invalid type: boolean `true`"),
            (serde_json::json!(true), "must be a JSON object or a string"),
            (
                serde_json::json!([true]),
                "must be a JSON object or a string",
            ),
            (serde_json::json!(1), "must be a JSON object or a string"),
        ] {
            let error = serde_json::from_value::<StructuredOutputsParams>(
                serde_json::json!({"json": schema}),
            )
            .unwrap_err();
            assert!(error.to_string().contains(expected), "{schema}: {error}");
        }
    }

    #[test]
    fn validate_rejects_empty_grammar_from_constructor() {
        let error = StructuredOutputsParams::grammar("  ").validate().unwrap_err();
        assert!(error.to_string().contains("grammar cannot be an empty string"));
    }

    #[test]
    fn validate_rejects_empty_choice() {
        let error = StructuredOutputsParams::choice(vec![]).validate().unwrap_err();
        assert!(error.to_string().contains("choice cannot be empty"));
    }

    #[test]
    fn validate_rejects_nul_in_regex() {
        let error = StructuredOutputsParams::regex("a\0b").validate().unwrap_err();
        assert!(error.to_string().contains("must not contain a NUL character"));
    }

    #[test]
    fn backend_rejects_json_features_xgrammar_ignores() {
        let params: StructuredOutputsParams = serde_json::from_value(serde_json::json!({
            "json": { "type": "array", "uniqueItems": true },
        }))
        .unwrap();
        assert!(
            EngineCoreStructuredOutputsParams::new(
                params.clone(),
                StructuredOutputBackend::Guidance
            )
            .is_ok(),
            "guidance enforces {params:?}"
        );
        let error =
            EngineCoreStructuredOutputsParams::new(params, StructuredOutputBackend::Xgrammar)
                .unwrap_err();
        assert!(error.to_string().contains("not supported by xgrammar"));
    }

    #[test]
    fn backend_rejects_constraint_kinds_it_cannot_compile() {
        use StructuredOutputBackend::*;

        let legacy_tag = serde_json::json!({
            "structures": [{ "begin": "<f>", "schema": {}, "end": "</f>" }],
            "triggers": ["<f>"],
        })
        .to_string();
        let format_tag = serde_json::json!({
            "type": "structural_tag",
            "format": { "type": "any_text" },
        })
        .to_string();
        let grammar = StructuredOutputsParams::grammar("root ::= \"a\"");
        let cases = [
            (
                Xgrammar,
                StructuredOutputsParams::structural_tag(&format_tag),
                None,
            ),
            (
                Xgrammar,
                StructuredOutputsParams::structural_tag(&legacy_tag),
                None,
            ),
            (
                Guidance,
                StructuredOutputsParams::structural_tag(&legacy_tag),
                None,
            ),
            (
                Guidance,
                StructuredOutputsParams::structural_tag(&format_tag),
                Some("only supports structural tags with `structures` and `triggers`"),
            ),
            (Guidance, grammar.clone(), None),
            (
                Outlines,
                StructuredOutputsParams::json_object(),
                Some("does not support json_object"),
            ),
            (Outlines, grammar, Some("does not support grammar")),
            (
                Outlines,
                StructuredOutputsParams::structural_tag(&legacy_tag),
                Some("does not support structural_tag"),
            ),
            (
                Outlines,
                StructuredOutputsParams::choice(vec!["a".into()]),
                None,
            ),
        ];
        for (backend, params, expected) in cases {
            let result = EngineCoreStructuredOutputsParams::new(params.clone(), backend);
            match expected {
                None => assert!(result.is_ok(), "{backend:?} {params:?}: {result:?}"),
                Some(expected) => {
                    let error = result.unwrap_err().to_string();
                    assert!(error.contains(expected), "{backend:?} {params:?}: {error}");
                }
            }
        }
    }

    #[test]
    fn validate_rejects_empty_structural_tag() {
        let error = StructuredOutputsParams::structural_tag("\n\t").validate().unwrap_err();
        assert!(error.to_string().contains("structural_tag cannot be an empty string"));
    }

    /// An array schema whose objects nest `depth` levels deep.
    fn schema_nested(depth: usize) -> Value {
        (1..depth).fold(
            serde_json::json!({ "type": "string" }),
            |items, _| serde_json::json!({ "type": "array", "items": items }),
        )
    }

    #[test]
    fn validate_caps_json_schema_nesting() {
        for (depth, accepted) in [(64, true), (65, false)] {
            let schema = schema_nested(depth);
            for schema in [Value::String(schema.to_string()), schema] {
                let result = serde_json::from_value::<StructuredOutputsParams>(
                    serde_json::json!({ "json": schema }),
                );
                if accepted {
                    assert!(result.is_ok(), "depth {depth}: {result:?}");
                } else {
                    let error = result.unwrap_err();
                    assert!(
                        error.to_string().contains(
                            "The JSON schema is nested too deeply: objects and arrays may nest \
                             at most 64 levels"
                        ),
                        "depth {depth}: {error}"
                    );
                }
            }
        }
    }

    #[test]
    fn validate_caps_structural_tag_nesting_with_wrapper_allowance() {
        let tag = |depth: usize| {
            let format = serde_json::json!({
                "type": "json_schema",
                "json_schema": schema_nested(depth - 2),
            });
            serde_json::json!({ "type": "structural_tag", "format": format }).to_string()
        };

        assert!(StructuredOutputsParams::structural_tag(tag(80)).validate().is_ok());
        let error = StructuredOutputsParams::structural_tag(tag(81)).validate().unwrap_err();
        assert!(error.to_string().contains("nested too deeply"));
    }

    #[test]
    fn validate_rejects_malformed_structural_tag() {
        let error = StructuredOutputsParams::structural_tag(r#"{"type": "structural_tag""#)
            .validate()
            .unwrap_err();
        assert!(error.to_string().contains("Invalid structural tag specification."));
    }

    #[test]
    fn validate_accepts_non_empty_grammar() {
        assert!(StructuredOutputsParams::grammar("root ::= \"a\"").validate().is_ok());
    }

    #[test]
    fn engine_structured_outputs_serializes_through_raw_shape() {
        let params = EngineCoreStructuredOutputsParams::new(
            StructuredOutputsParams::structural_tag(r#"{"type":"structural_tag"}"#),
            StructuredOutputBackend::Xgrammar,
        )
        .unwrap();

        let value = serde_json::to_value(&params).unwrap();

        assert_eq!(value["structural_tag"], r#"{"type":"structural_tag"}"#);
        assert_eq!(value["_backend"], "xgrammar");
        assert!(value.get("json").is_none());

        let bytes = rmp_serde::to_vec_named(&params).unwrap();
        let decoded: EngineCoreStructuredOutputsParams = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(decoded, params);
    }
}
