// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! HTTP middleware CLI options shared by the OpenAI frontend and the render
//! server, like Python's `init_entrypoints_middleware`, which every role's app
//! applies.

use clap::Args;
use educe::Educe;
use serde::Deserialize;
use serde_with::{DefaultOnNull, OneOrMany, serde_as};
use vllm_server::CorsConfig;

use super::{JsonStringList, parse_json};

/// CORS, API-key authentication and request-ID header options, shared by the
/// OpenAI frontend and the render server.
#[serde_as]
#[derive(Educe, Clone, Args, PartialEq, Eq, Deserialize)]
#[educe(Debug)]
pub struct HttpMiddlewareArgs {
    /// If specified, API server will add X-Request-Id header to responses.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    #[serde(default)]
    pub enable_request_id_headers: bool,

    /// If provided, the server will require one of these keys to be presented
    /// in the Authorization header; repeat the flag for several keys. Like
    /// Python, `VLLM_API_KEY` sets a single key.
    #[educe(Debug(ignore))]
    #[arg(long, env = "VLLM_API_KEY", hide_env_values = true)]
    #[serde_as(as = "DefaultOnNull<OneOrMany<_>>")]
    #[serde(default)]
    pub api_key: Vec<String>,

    /// CORS allowed origins as a JSON list. Defaults to `[]` (no cross-origin access).
    #[arg(long, value_parser = parse_json::<JsonStringList>, value_name = "JSON", default_value = "[]")]
    #[serde(default = "default_cors_origins")]
    pub allowed_origins: JsonStringList,

    /// CORS allowed methods as a JSON list. `["*"]` allows the standard set.
    #[arg(long, value_parser = parse_json::<JsonStringList>, value_name = "JSON", default_value = r#"["*"]"#)]
    #[serde(default = "default_cors_wildcard")]
    pub allowed_methods: JsonStringList,

    /// CORS allowed request headers as a JSON list. `["*"]` mirrors the request.
    #[arg(long, value_parser = parse_json::<JsonStringList>, value_name = "JSON", default_value = r#"["*"]"#)]
    #[serde(default = "default_cors_wildcard")]
    pub allowed_headers: JsonStringList,

    /// Allow CORS credentials (cookies, authorization headers).
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    #[serde(default)]
    pub allow_credentials: bool,
}

impl HttpMiddlewareArgs {
    pub(super) fn cors_config(&self) -> CorsConfig {
        CorsConfig {
            allow_origins: self.allowed_origins.0.clone(),
            allow_methods: self.allowed_methods.0.clone(),
            allow_headers: self.allowed_headers.0.clone(),
            allow_credentials: self.allow_credentials,
        }
    }
}

fn default_cors_wildcard() -> JsonStringList {
    JsonStringList(vec!["*".to_string()])
}

fn default_cors_origins() -> JsonStringList {
    JsonStringList(Vec::new())
}
