// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `vllm-rs render` authenticates guarded routes like Python's render server,
//! with `VLLM_API_KEY` as one key.

use std::net::TcpListener;
use std::time::Duration;

use anyhow::{Context as _, Result};
use reqwest::{Client, StatusCode};
use serde_json::json;
use tokio::process::{Child, Command};
use tokio::time::{sleep, timeout};

/// A local model directory with a word-level tokenizer and a plain chat
/// template, enough for the render server to start.
fn model_dir() -> Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let files = [
        (
            "config.json",
            json!({"model_type": "qwen2", "vocab_size": 2}),
        ),
        (
            "tokenizer_config.json",
            json!({"chat_template": "{{ messages[0].content }}"}),
        ),
        (
            "tokenizer.json",
            json!({
                "version": "1.0",
                "model": {"type": "WordLevel", "vocab": {"<unk>": 0, "hello": 1}, "unk_token": "<unk>"},
            }),
        ),
    ];
    for (name, contents) in files {
        std::fs::write(dir.path().join(name), contents.to_string())?;
    }
    Ok(dir)
}

async fn wait_for_server(child: &mut Child, base: &str) -> Result<Client> {
    let client = Client::new();
    timeout(Duration::from_secs(15), async {
        loop {
            if let Some(status) = child.try_wait()? {
                anyhow::bail!("server exited during startup: {status}");
            }
            if client
                .get(format!("{base}/health"))
                .send()
                .await
                .is_ok_and(|response| response.status().is_success())
            {
                return Ok(client);
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .context("server did not become healthy")?
}

#[tokio::test]
async fn render_takes_vllm_api_key_as_one_key() -> Result<()> {
    let model = model_dir()?;
    let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_vllm-rs"))
        .arg("render")
        .arg(model.path())
        .args(["--port", &port.to_string()])
        .env("VLLM_API_KEY", "fixture key")
        .env("HF_HUB_OFFLINE", "1")
        .kill_on_drop(true)
        .spawn()?;
    let base = format!("http://127.0.0.1:{port}");
    let client = wait_for_server(&mut child, &base).await?;

    let mut statuses = Vec::new();
    for authorization in [None, Some("Bearer fixture"), Some("Bearer fixture key")] {
        let mut request = client.get(format!("{base}/v1/models"));
        if let Some(authorization) = authorization {
            request = request.header("authorization", authorization);
        }
        statuses.push(request.send().await?.status());
    }
    assert_eq!(
        statuses,
        [
            StatusCode::UNAUTHORIZED,
            StatusCode::UNAUTHORIZED,
            StatusCode::OK
        ]
    );
    Ok(())
}
