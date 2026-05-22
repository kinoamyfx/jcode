use super::*;
use crate::provider::openai::stream::OpenAIResponsesStream;

pub(super) async fn run_stream_with_retries(
    client: Client,
    api_base: String,
    auth: ProviderAuth,
    request: Value,
    tx: mpsc::Sender<Result<StreamEvent>>,
    model: String,
) {
    let mut last_error = None;

    for attempt in 0..MAX_RETRIES {
        if attempt > 0 {
            let delay = RETRY_BASE_DELAY_MS * (1 << (attempt - 1));
            tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
            crate::logging::info(&format!(
                "Retrying OpenAI Responses API request using {} (attempt {}/{})",
                auth.label(),
                attempt + 1,
                MAX_RETRIES
            ));
        }

        match stream_response(
            client.clone(),
            api_base.clone(),
            auth.clone(),
            request.clone(),
            tx.clone(),
            model.clone(),
        )
        .await
        {
            Ok(()) => return,
            Err(err) => {
                let error_str = err.to_string().to_lowercase();
                if is_retryable_error(&error_str) && attempt + 1 < MAX_RETRIES {
                    crate::logging::info(&format!(
                        "Transient OpenAI Responses API error, will retry: {}",
                        err
                    ));
                    last_error = Some(err);
                    continue;
                }

                let _ = tx.send(Err(err)).await;
                return;
            }
        }
    }

    if let Some(err) = last_error {
        let _ = tx
            .send(Err(anyhow::anyhow!(
                "Failed after {} retries: {}",
                MAX_RETRIES,
                err
            )))
            .await;
    }
}

fn is_retryable_error(error_str: &str) -> bool {
    crate::provider::is_transient_transport_error(error_str)
        || error_str.contains("stream error")
        || error_str.contains("eof")
        || error_str.contains("5")
            && (error_str.contains("50")
                || error_str.contains("502")
                || error_str.contains("503")
                || error_str.contains("504")
                || error_str.contains("internal server error"))
        || error_str.contains("overloaded")
}

async fn stream_response(
    client: Client,
    api_base: String,
    auth: ProviderAuth,
    request: Value,
    tx: mpsc::Sender<Result<StreamEvent>>,
    model: String,
) -> Result<()> {
    use crate::message::ConnectionPhase;

    let _ = tx
        .send(Ok(StreamEvent::ConnectionPhase {
            phase: ConnectionPhase::Connecting,
        }))
        .await;

    let url = format!("{}/responses", api_base.trim_end_matches('/'));
    let request_started = std::time::Instant::now();
    let response = auth
        .apply(
            client
                .post(&url)
                .header("Content-Type", "application/json")
                .header("Accept-Encoding", "identity")
                .json(&request),
        )
        .await?
        .send()
        .await
        .with_context(|| {
            format!(
                "Failed to send OpenAI Responses API request\n  endpoint: {}\n  model: {}\n  auth: {}\nHint: check network connectivity, DNS/TLS, and that the base URL includes the API version (usually /v1).",
                url,
                model,
                auth.label()
            )
        })?;

    crate::logging::info(&format!(
        "OpenAI Responses API HTTP connection established in {}ms (status={})",
        request_started.elapsed().as_millis(),
        response.status()
    ));

    if !response.status().is_success() {
        let status = response.status();
        let body = crate::util::http_error_body(response, "HTTP error").await;
        anyhow::bail!(
            "OpenAI Responses API request failed\n  endpoint: {}\n  model: {}\n  auth: {}\n  status: {}\n  response: {}\nHint: verify the selected model exists, your key has access, and the endpoint supports POST /responses with streaming.",
            url,
            model,
            auth.label(),
            status,
            body
        );
    }

    let _ = tx
        .send(Ok(StreamEvent::ConnectionPhase {
            phase: ConnectionPhase::WaitingForResponse,
        }))
        .await;
    let _ = tx
        .send(Ok(StreamEvent::ConnectionType {
            connection: "https/sse".to_string(),
        }))
        .await;

    let mut stream = OpenAIResponsesStream::new(response.bytes_stream());
    let mut saw_message_end = false;
    let mut saw_stream_activity = false;
    const SSE_CHUNK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);

    loop {
        let event = match tokio::time::timeout(SSE_CHUNK_TIMEOUT, stream.next()).await {
            Ok(Some(Ok(event))) => event,
            Ok(Some(Err(err))) => anyhow::bail!(
                "OpenAI Responses API stream error\n  endpoint: {}\n  model: {}\n  auth: {}\n  error: {}",
                url,
                model,
                auth.label(),
                err
            ),
            Ok(None) => break,
            Err(_) => anyhow::bail!(
                "OpenAI Responses API stream timeout\n  endpoint: {}\n  model: {}\n  auth: {}\n  timeout: no data received for 180 seconds",
                url,
                model,
                auth.label()
            ),
        };

        if matches!(event, StreamEvent::MessageEnd { .. }) {
            saw_message_end = true;
        }
        if is_responses_stream_activity_event(&event) {
            saw_stream_activity = true;
        }
        let is_error = matches!(event, StreamEvent::Error { .. });
        if tx.send(Ok(event)).await.is_err() {
            return Ok(());
        }
        if is_error {
            return Ok(());
        }
    }

    if !saw_message_end {
        if saw_stream_activity {
            crate::logging::warn(&format!(
                "OpenAI Responses API stream ended without completion marker after activity; synthesizing message end (endpoint={}, model={}, auth={})",
                url,
                model,
                auth.label()
            ));
            if tx
                .send(Ok(StreamEvent::MessageEnd { stop_reason: None }))
                .await
                .is_err()
            {
                return Ok(());
            }
            return Ok(());
        }

        anyhow::bail!(
            "OpenAI Responses API stream ended before message completion marker\n  endpoint: {}\n  model: {}\n  auth: {}",
            url,
            model,
            auth.label()
        );
    }

    Ok(())
}

fn is_responses_stream_activity_event(event: &StreamEvent) -> bool {
    match event {
        StreamEvent::TextDelta(text) | StreamEvent::ThinkingDelta(text) => !text.is_empty(),
        StreamEvent::ToolInputDelta(delta) => !delta.is_empty(),
        StreamEvent::ToolResult { content, .. } => !content.is_empty(),
        StreamEvent::GeneratedImage { .. }
        | StreamEvent::ToolUseStart { .. }
        | StreamEvent::ToolUseEnd
        | StreamEvent::ThinkingEnd
        | StreamEvent::ThinkingDone { .. }
        | StreamEvent::Compaction { .. }
        | StreamEvent::NativeToolCall { .. } => true,
        StreamEvent::TokenUsage {
            input_tokens,
            output_tokens,
            cache_read_input_tokens,
            cache_creation_input_tokens,
        } => {
            input_tokens.is_some()
                || output_tokens.is_some()
                || cache_read_input_tokens.is_some()
                || cache_creation_input_tokens.is_some()
        }
        StreamEvent::ThinkingStart
        | StreamEvent::MessageEnd { .. }
        | StreamEvent::ConnectionType { .. }
        | StreamEvent::ConnectionPhase { .. }
        | StreamEvent::StatusDetail { .. }
        | StreamEvent::Error { .. }
        | StreamEvent::SessionId(_)
        | StreamEvent::UpstreamProvider { .. } => false,
    }
}
