// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;
use thiserror_ext::AsReport as _;
use tracing::warn;

use crate::state::AppState;

/// Releases the remote prefill of a P/D decode request (`kv_transfer_params`
/// with `do_remote_prefill`) that never reaches the engine.
///
/// The prefill node keeps the request's KV blocks pinned until the decode
/// side reads them, or until the connector's timeout. Armed when the request
/// arrives and disarmed once the engine has accepted it, the guard notifies
/// the engine when dropped armed, on an early error return or when the client
/// disconnects first, so that the KV connector frees them at once.
pub(crate) struct RemotePrefillGuard(Option<RemotePrefill>);

struct RemotePrefill {
    state: Arc<AppState>,
    request_id: String,
    kv_transfer_params: Value,
    data_parallel_rank: Option<u32>,
}

impl RemotePrefillGuard {
    /// Arm the guard if `kv_transfer_params` asks for a remote prefill and the
    /// engine has a KV connector that consumes remote KV: only such a
    /// connector pulls from, and releases, a remote prefill.
    pub(crate) fn arm(
        state: &Arc<AppState>,
        request_id: &str,
        data_parallel_rank: Option<u32>,
        kv_transfer_params: Option<&HashMap<String, Value>>,
    ) -> Self {
        let remote_prefill = kv_transfer_params
            .filter(|_| state.llm().info().is_kv_consumer)
            .filter(|params| params.get("do_remote_prefill").and_then(Value::as_bool) == Some(true))
            .map(|params| RemotePrefill {
                state: state.clone(),
                request_id: request_id.to_owned(),
                kv_transfer_params: Value::Object(params.clone().into_iter().collect()),
                data_parallel_rank,
            });
        Self(remote_prefill)
    }

    /// The engine has accepted the request, so its KV connector releases the
    /// remote prefill when the request finishes or is aborted.
    pub(crate) fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for RemotePrefillGuard {
    fn drop(&mut self) {
        let Some(RemotePrefill {
            state,
            request_id,
            kv_transfer_params,
            data_parallel_rank,
        }) = self.0.take()
        else {
            return;
        };
        tokio::spawn(async move {
            if let Err(error) = state
                .llm()
                .notify_kv_transfer_request_rejected(
                    &request_id,
                    kv_transfer_params,
                    data_parallel_rank,
                )
                .await
            {
                warn!(
                    %request_id,
                    error = %error.as_report(),
                    "failed to notify the KV connector about a rejected request"
                );
            }
        });
    }
}
