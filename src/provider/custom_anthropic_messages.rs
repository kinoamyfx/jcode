use super::{EventStream, Provider};
use crate::message::{ContentBlock, Message, Role, StreamEvent, ToolDefinition};
use anyhow::{Context, Result};
use async_trait::async_trait;
use futures::StreamExt;
use jcode_provider_core::anthropic_strip_1m_suffix as strip_1m_suffix;
use reqwest::Client;
use reqwest::header::HeaderName;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

const DEFAULT_MODEL: &str = "claude-opus-4-6";
const DEFAULT_MAX_TOKENS: u32 = 32_768;
const API_VERSION: &str = "2023-06-01";
const MAX_RETRIES: u32 = 3;
const RETRY_BASE_DELAY_MS: u64 = 1000;

#[derive(Clone)]
enum CustomAuth {
    Bearer {
        token: String,
        label: String,
    },
    HeaderValue {
        header_name: HeaderName,
        value: String,
        label: String,
    },
    None {
        label: String,
    },
}

impl CustomAuth {
    fn from_profile(
        profile_name: &str,
        profile: &crate::config::NamedProviderConfig,
    ) -> Result<Self> {
        let key_env = profile
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let key_label = key_env.unwrap_or("inline api_key").to_string();
        let key = key_env
            .and_then(|name| load_named_profile_api_key(name, profile))
            .or_else(|| profile.api_key.clone());

        match profile.auth {
            crate::config::NamedProviderAuth::None => Ok(Self::None {
                label: "local endpoint (no auth)".to_string(),
            }),
            crate::config::NamedProviderAuth::Bearer => Ok(Self::Bearer {
                token: key.ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} not found for Anthropic Messages profile '{}'",
                        key_label,
                        profile_name
                    )
                })?,
                label: key_label,
            }),
            crate::config::NamedProviderAuth::Header => Ok(Self::HeaderValue {
                header_name: HeaderName::from_bytes(
                    profile
                        .auth_header
                        .as_deref()
                        .unwrap_or("x-api-key")
                        .as_bytes(),
                )?,
                value: key.ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} not found for Anthropic Messages profile '{}'",
                        key_label,
                        profile_name
                    )
                })?,
                label: key_label,
            }),
        }
    }

    fn apply(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self {
            Self::Bearer { token, .. } => req.bearer_auth(token),
            Self::HeaderValue {
                header_name, value, ..
            } => req.header(header_name, value),
            Self::None { .. } => req,
        }
    }

    fn label(&self) -> &str {
        match self {
            Self::Bearer { label, .. } | Self::HeaderValue { label, .. } | Self::None { label } => {
                label
            }
        }
    }
}

fn load_named_profile_api_key(
    env_key: &str,
    profile: &crate::config::NamedProviderConfig,
) -> Option<String> {
    if let Some(env_file) = profile
        .env_file
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return crate::provider_catalog::load_api_key_from_env_or_config(env_key, env_file);
    }

    std::env::var(env_key)
        .ok()
        .map(|key| key.trim().to_string())
        .filter(|key| !key.is_empty())
}

fn configured_max_tokens() -> u32 {
    std::env::var("JCODE_ANTHROPIC_MAX_TOKENS")
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_MAX_TOKENS)
}

pub struct CustomAnthropicMessagesProvider {
    client: Client,
    profile_id: String,
    display_name: String,
    api_base: String,
    auth: CustomAuth,
    model: Arc<RwLock<String>>,
    reasoning_effort: Arc<RwLock<Option<String>>>,
    static_models: Vec<String>,
    static_context_limits: HashMap<String, usize>,
    max_tokens: u32,
    /// Snapshotted from the profile at construction so we can both honor the
    /// per-profile knob and emit a one-shot warning on construction when the
    /// user picked a native_* mode that ccsa cannot actually implement.
    compaction_strategy: crate::provider::custom_openai_responses::CustomCompactionStrategy,
}

impl CustomAnthropicMessagesProvider {
    pub fn new_named(
        profile_name: &str,
        profile: &crate::config::NamedProviderConfig,
    ) -> Result<Self> {
        if !matches!(
            profile.provider_type,
            crate::config::NamedProviderType::AnthropicMessagesApi
        ) {
            anyhow::bail!(
                "Provider profile '{}' is not an Anthropic Messages API profile",
                profile_name
            );
        }

        let api_base =
            crate::provider_catalog::normalize_api_base(&profile.base_url).ok_or_else(|| {
                anyhow::anyhow!("Provider profile '{}' has invalid base_url", profile_name)
            })?;
        let model = profile
            .default_model
            .as_deref()
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .unwrap_or(DEFAULT_MODEL)
            .to_string();
        let static_models = profile
            .models
            .iter()
            .map(|model| model.id.trim())
            .filter(|id| !id.is_empty())
            .map(ToString::to_string)
            .collect::<Vec<_>>();
        let static_context_limits = profile
            .models
            .iter()
            .filter_map(|model| {
                let id = model.id.trim();
                if id.is_empty() {
                    return None;
                }
                model
                    .context_window
                    .map(|limit| (id.to_ascii_lowercase(), limit))
            })
            .collect::<HashMap<_, _>>();

        Ok(Self {
            client: crate::provider::shared_http_client(),
            profile_id: profile_name.to_string(),
            display_name: profile_name.to_string(),
            api_base,
            auth: CustomAuth::from_profile(profile_name, profile)?,
            model: Arc::new(RwLock::new(model)),
            reasoning_effort: Arc::new(RwLock::new(Self::reasoning_effort_from_profile(profile))),
            static_models,
            static_context_limits,
            max_tokens: configured_max_tokens(),
            compaction_strategy: {
                let strategy =
                    crate::provider::custom_openai_responses::CustomCompactionStrategy::from_profile(
                        profile,
                    );
                if !matches!(
                    strategy,
                    crate::provider::custom_openai_responses::CustomCompactionStrategy::Jcode
                ) {
                    // ccsa cannot honor native_* because Anthropic Messages has no
                    // server-managed compaction. Warn loudly at construction time
                    // (one-shot) so config drift is visible rather than silently
                    // swallowed on every request.
                    crate::logging::warn(&format!(
                        "Provider profile '{}' (anthropic-messages) requested compaction_strategy='{}' but Anthropic Messages has no server-managed compaction; ccsa will fall back to jcode summarization.",
                        profile_name,
                        profile
                            .compaction_strategy
                            .as_deref()
                            .unwrap_or("<unset>")
                    ));
                }
                strategy
            },
        })
    }

    pub fn route_parts(&self) -> (String, String, String) {
        (
            self.display_name.clone(),
            format!("anthropic-messages-api:{}", self.profile_id),
            format!("{} · messages", self.api_base),
        )
    }

    /// Resolve reasoning_effort with precedence:
    /// `profile.reasoning_effort` > global `provider.anthropic_reasoning_effort`
    /// > legacy global `provider.openai_reasoning_effort`. ccsa serializes
    /// effort into Anthropic's `thinking.budget_tokens`, not OpenAI's
    /// `reasoning.effort`, but historically the only configured knob was the
    /// OpenAI one. P3-G2 adds the per-profile field so users can mix multiple
    /// ccsa profiles with different effort defaults without smearing them via
    /// the shared global.
    fn reasoning_effort_from_profile(
        profile: &crate::config::NamedProviderConfig,
    ) -> Option<String> {
        let cfg = crate::config::config();
        let raw = profile
            .reasoning_effort
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| cfg.provider.anthropic_reasoning_effort.clone())
            .or_else(|| cfg.provider.openai_reasoning_effort.clone())?;
        Self::normalize_reasoning_effort(&raw)
    }

    fn normalize_reasoning_effort(raw: &str) -> Option<String> {
        let value = raw.trim().to_ascii_lowercase();
        if value.is_empty() {
            return None;
        }
        match value.as_str() {
            "none" | "low" | "medium" | "high" | "xhigh" => Some(value),
            other => {
                crate::logging::info(&format!(
                    "Warning: Unsupported Anthropic Messages effort '{}'; expected none|low|medium|high|xhigh. Using 'xhigh'.",
                    other
                ));
                Some("xhigh".to_string())
            }
        }
    }

    fn format_messages(&self, messages: &[Message]) -> Vec<ApiMessage> {
        let mut tool_use_ids: HashSet<String> = HashSet::new();
        let mut tool_result_ids: HashSet<String> = HashSet::new();

        for message in messages {
            for block in &message.content {
                match block {
                    ContentBlock::ToolUse { id, .. } => {
                        tool_use_ids.insert(id.clone());
                    }
                    ContentBlock::ToolResult { tool_use_id, .. } => {
                        tool_result_ids.insert(tool_use_id.clone());
                    }
                    _ => {}
                }
            }
        }

        let dangling: HashSet<_> = tool_use_ids.difference(&tool_result_ids).cloned().collect();
        if !dangling.is_empty() {
            crate::logging::info(&format!(
                "[custom-anthropic-messages] Repairing {} dangling tool_use(s) by injecting synthetic tool_results",
                dangling.len()
            ));
        }

        let mut result: Vec<ApiMessage> = Vec::new();
        for message in messages {
            let role = match message.role {
                Role::User => "user",
                Role::Assistant => "assistant",
            };
            let content = self.format_content_blocks(&message.content);

            if !content.is_empty() {
                result.push(ApiMessage {
                    role: role.to_string(),
                    content,
                });
            }

            if matches!(message.role, Role::Assistant) {
                let mut synthetic_results = Vec::new();
                for block in &message.content {
                    if let ContentBlock::ToolUse { id, .. } = block
                        && dangling.contains(id)
                    {
                        synthetic_results.push(ApiContentBlock::ToolResult {
                            tool_use_id: crate::message::sanitize_tool_id(id),
                            content: ToolResultContent::Text(
                                "[Session interrupted before tool execution completed]".to_string(),
                            ),
                            is_error: true,
                        });
                    }
                }
                if !synthetic_results.is_empty() {
                    result.push(ApiMessage {
                        role: "user".to_string(),
                        content: synthetic_results,
                    });
                }
            }
        }

        let mut merged: Vec<ApiMessage> = Vec::new();
        for message in result {
            if let Some(last) = merged.last_mut()
                && last.role == message.role
            {
                last.content.extend(message.content);
                continue;
            }
            merged.push(message);
        }

        merged
    }

    fn format_content_blocks(&self, blocks: &[ContentBlock]) -> Vec<ApiContentBlock> {
        let mut result = Vec::new();
        for block in blocks {
            match block {
                ContentBlock::Text { text, .. } => {
                    result.push(ApiContentBlock::Text {
                        text: text.clone(),
                        cache_control: None,
                    });
                }
                ContentBlock::ToolUse { id, name, input } => {
                    result.push(ApiContentBlock::ToolUse {
                        id: crate::message::sanitize_tool_id(id),
                        name: name.clone(),
                        input: if input.is_object() {
                            input.clone()
                        } else {
                            serde_json::json!({})
                        },
                        cache_control: None,
                    });
                }
                ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                } => {
                    result.push(ApiContentBlock::ToolResult {
                        tool_use_id: crate::message::sanitize_tool_id(tool_use_id),
                        content: ToolResultContent::Text(content.clone()),
                        is_error: is_error.unwrap_or(false),
                    });
                }
                ContentBlock::Image { media_type, data } => {
                    let image_block = ToolResultContentBlock::Image {
                        source: ApiImageSource {
                            kind: "base64".to_string(),
                            media_type: media_type.clone(),
                            data: data.clone(),
                        },
                    };
                    if let Some(ApiContentBlock::ToolResult { content, .. }) = result.last_mut() {
                        match content {
                            ToolResultContent::Text(text) => {
                                let text_block = ToolResultContentBlock::Text {
                                    text: std::mem::take(text),
                                };
                                *content = ToolResultContent::Blocks(vec![text_block, image_block]);
                            }
                            ToolResultContent::Blocks(blocks) => {
                                blocks.push(image_block);
                            }
                        }
                    } else {
                        result.push(ApiContentBlock::Image {
                            source: ApiImageSource {
                                kind: "base64".to_string(),
                                media_type: media_type.clone(),
                                data: data.clone(),
                            },
                        });
                    }
                }
                _ => {}
            }
        }
        result
    }

    fn format_tools(&self, tools: &[ToolDefinition]) -> Vec<ApiTool> {
        let len = tools.len();
        tools
            .iter()
            .enumerate()
            .map(|(index, tool)| ApiTool {
                name: tool.name.clone(),
                description: tool.description.clone(),
                input_schema: tool.input_schema.clone(),
                cache_control: if index == len.saturating_sub(1) {
                    Some(CacheControlParam::ephemeral())
                } else {
                    None
                },
            })
            .collect()
    }

    fn build_request(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
        system_static: &str,
        system_dynamic: &str,
    ) -> ApiRequest {
        let model = self.model();
        let api_model = strip_1m_suffix(&model).to_string();
        let api_messages = add_message_cache_breakpoint(self.format_messages(messages));
        let api_tools = self.format_tools(tools);

        ApiRequest {
            model: api_model,
            max_tokens: self.max_tokens,
            system: build_system_param_split(system_static, system_dynamic),
            messages: api_messages,
            tools: if api_tools.is_empty() {
                None
            } else {
                Some(api_tools)
            },
            thinking: self
                .reasoning_effort()
                .as_deref()
                .and_then(|effort| Self::thinking_from_effort(effort, self.max_tokens)),
            stream: true,
        }
    }

    /// Map a normalized reasoning effort string to an Anthropic `thinking` payload.
    ///
    /// Returns `None` for `"none"` or when the configured `max_tokens` budget would
    /// be smaller than the requested thinking budget (Anthropic requires
    /// `max_tokens > thinking.budget_tokens`). When the requested budget would
    /// overflow `max_tokens`, the budget is clamped to leave room for the response.
    fn thinking_from_effort(effort: &str, max_tokens: u32) -> Option<ApiThinking> {
        // Anthropic minimum budget is 1024 tokens; below that the API rejects the request.
        const MIN_BUDGET: u32 = 1024;
        // Leave at least this many output tokens for the final response after thinking.
        const MIN_RESPONSE_TOKENS: u32 = 512;

        let desired: u32 = match effort {
            // "minimal" / "low" / "none" -> disable extended thinking entirely.
            "none" | "minimal" | "low" => return None,
            "medium" => 8_192,
            "high" => 16_384,
            // jcode's "xhigh" maps to Anthropic's high-end budget. 32k is a safe ceiling
            // (Anthropic supports up to 64k with `output-128k-2025-02-19` beta).
            "xhigh" => 32_768,
            _ => return None,
        };

        let cap = max_tokens.saturating_sub(MIN_RESPONSE_TOKENS);
        if cap < MIN_BUDGET {
            // Not enough headroom in max_tokens to enable thinking safely.
            return None;
        }
        let budget = desired.min(cap);
        Some(ApiThinking {
            thinking_type: "enabled",
            budget_tokens: budget,
        })
    }

    fn complete_with_system_parts(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
        system_static: &str,
        system_dynamic: &str,
    ) -> Result<EventStream> {
        let model = self.model();
        let request = self.build_request(messages, tools, system_static, system_dynamic);
        let (tx, rx) = mpsc::channel::<Result<StreamEvent>>(100);
        let client = self.client.clone();
        let api_base = self.api_base.clone();
        let auth = self.auth.clone();
        let profile_id = self.profile_id.clone();

        tokio::spawn(async move {
            if tx
                .send(Ok(StreamEvent::ConnectionType {
                    connection: "https/sse".to_string(),
                }))
                .await
                .is_err()
            {
                return;
            }
            run_stream_with_retries(client, api_base, auth, request, tx, model, profile_id).await;
        });

        Ok(Box::pin(ReceiverStream::new(rx)))
    }
}

#[async_trait]
impl Provider for CustomAnthropicMessagesProvider {
    async fn complete(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
        system: &str,
        _resume_session_id: Option<&str>,
    ) -> Result<EventStream> {
        self.complete_with_system_parts(messages, tools, system, "")
    }

    async fn complete_split(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
        system_static: &str,
        system_dynamic: &str,
        _resume_session_id: Option<&str>,
    ) -> Result<EventStream> {
        self.complete_with_system_parts(messages, tools, system_static, system_dynamic)
    }

    fn name(&self) -> &str {
        &self.profile_id
    }

    fn model(&self) -> String {
        self.model
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn supports_image_input(&self) -> bool {
        true
    }

    fn reasoning_effort(&self) -> Option<String> {
        self.reasoning_effort
            .try_read()
            .ok()
            .and_then(|effort| effort.clone())
    }

    fn set_reasoning_effort(&self, effort: &str) -> Result<()> {
        let normalized = Self::normalize_reasoning_effort(effort);
        let mut current = self.reasoning_effort.try_write().map_err(|_| {
            anyhow::anyhow!("Cannot change reasoning effort while a request is in progress")
        })?;
        *current = normalized;
        Ok(())
    }

    fn available_efforts(&self) -> Vec<&'static str> {
        vec!["none", "low", "medium", "high", "xhigh"]
    }

    fn set_model(&self, model: &str) -> Result<()> {
        let model = model.trim();
        if model.is_empty() {
            anyhow::bail!("Anthropic Messages model cannot be empty");
        }
        if !self.static_models.is_empty() && !self.static_models.iter().any(|known| known == model)
        {
            anyhow::bail!(
                "Model {} not configured for provider profile {}",
                model,
                self.profile_id
            );
        }
        *self
            .model
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = model.to_string();
        Ok(())
    }

    fn available_models_display(&self) -> Vec<String> {
        let mut models = self.static_models.clone();
        let current = self.model();
        if !current.trim().is_empty() && !models.iter().any(|model| model == &current) {
            models.insert(0, current);
        }
        models
    }

    fn available_models_for_switching(&self) -> Vec<String> {
        self.available_models_display()
    }

    fn model_routes(&self) -> Vec<crate::provider::ModelRoute> {
        let (provider, api_method, detail) = self.route_parts();
        self.available_models_display()
            .into_iter()
            .filter(|model| crate::provider::is_listable_model_name(model))
            .map(|model| crate::provider::ModelRoute {
                model,
                provider: provider.clone(),
                api_method: api_method.clone(),
                available: true,
                detail: detail.clone(),
                cheapness: None,
            })
            .collect()
    }

    async fn prefetch_models(&self) -> Result<()> {
        Ok(())
    }

    async fn invalidate_credentials(&self) {}

    fn supports_compaction(&self) -> bool {
        true
    }

    fn uses_jcode_compaction(&self) -> bool {
        // ccsa always uses jcode summarization compaction: Anthropic Messages
        // has no equivalent server-managed compaction path. If the profile
        // asked for native_*, we already emitted a one-shot warning in
        // `new_named`; here we just keep the dispatcher on the jcode path.
        let _ = self.compaction_strategy; // snapshot retained for debug/info parity
        true
    }

    fn context_window(&self) -> usize {
        let model = self.model();
        let normalized = model.trim().to_ascii_lowercase();
        if let Some(limit) = self.static_context_limits.get(&normalized) {
            return *limit;
        }
        crate::provider::context_limit_for_model_with_provider(&model, Some(self.name()))
            .unwrap_or(crate::provider::DEFAULT_CONTEXT_LIMIT)
    }

    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(Self {
            client: self.client.clone(),
            profile_id: self.profile_id.clone(),
            display_name: self.display_name.clone(),
            api_base: self.api_base.clone(),
            auth: self.auth.clone(),
            model: Arc::new(RwLock::new(self.model())),
            reasoning_effort: Arc::new(RwLock::new(self.reasoning_effort())),
            static_models: self.static_models.clone(),
            static_context_limits: self.static_context_limits.clone(),
            max_tokens: self.max_tokens,
            compaction_strategy: self.compaction_strategy,
        })
    }
}

async fn run_stream_with_retries(
    client: Client,
    api_base: String,
    auth: CustomAuth,
    request: ApiRequest,
    tx: mpsc::Sender<Result<StreamEvent>>,
    model: String,
    profile_id: String,
) {
    let mut last_error = None;

    for attempt in 0..MAX_RETRIES {
        if attempt > 0 {
            let delay = RETRY_BASE_DELAY_MS * (1 << (attempt - 1));
            let _ = tx
                .send(Ok(StreamEvent::ConnectionPhase {
                    phase: crate::message::ConnectionPhase::Retrying {
                        attempt: attempt + 1,
                        max: MAX_RETRIES,
                    },
                }))
                .await;
            tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
            crate::logging::info(&format!(
                "Retrying custom Anthropic Messages API request (profile={}, auth={}, attempt {}/{})",
                profile_id,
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
            profile_id.clone(),
        )
        .await
        {
            Ok(()) => return,
            Err(err) => {
                let error_str = err.to_string().to_lowercase();
                if is_retryable_error(&error_str) && attempt + 1 < MAX_RETRIES {
                    crate::logging::info(&format!(
                        "Transient custom Anthropic Messages API error, will retry: {}",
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

async fn stream_response(
    client: Client,
    api_base: String,
    auth: CustomAuth,
    request: ApiRequest,
    tx: mpsc::Sender<Result<StreamEvent>>,
    model: String,
    profile_id: String,
) -> Result<()> {
    use crate::message::ConnectionPhase;

    let _ = tx
        .send(Ok(StreamEvent::ConnectionPhase {
            phase: ConnectionPhase::Connecting,
        }))
        .await;

    let url = format!("{}/messages", api_base.trim_end_matches('/'));
    let connect_start = std::time::Instant::now();
    let response = auth
        .apply(
            client
                .post(&url)
                .header("anthropic-version", API_VERSION)
                .header("anthropic-beta", anthropic_beta_header(&model))
                .header("content-type", "application/json")
                .header("accept", "text/event-stream")
                .json(&request),
        )
        .send()
        .await
        .with_context(|| {
            format!(
                "Failed to send custom Anthropic Messages API request\n  endpoint: {}\n  profile: {}\n  model: {}\n  auth: {}\nHint: check network connectivity and that the base URL includes the API version (usually /v1).",
                url,
                profile_id,
                model,
                auth.label()
            )
        })?;

    crate::logging::info(&format!(
        "Custom Anthropic Messages API HTTP connection established in {}ms (status={})",
        connect_start.elapsed().as_millis(),
        response.status()
    ));

    if !response.status().is_success() {
        let status = response.status();
        let error_text = crate::util::http_error_body(response, "HTTP error").await;
        anyhow::bail!(
            "Custom Anthropic Messages API request failed\n  endpoint: {}\n  profile: {}\n  model: {}\n  auth: {}\n  status: {}\n  response: {}",
            url,
            profile_id,
            model,
            auth.label(),
            status,
            error_text
        );
    }

    let _ = tx
        .send(Ok(StreamEvent::ConnectionPhase {
            phase: ConnectionPhase::WaitingForResponse,
        }))
        .await;

    let mut stream = response.bytes_stream();
    let mut buffer = String::new();
    let mut current_tool_use: Option<ToolUseAccumulator> = None;
    let mut input_tokens: Option<u64> = None;
    let mut output_tokens: Option<u64> = None;
    let mut cache_read_input_tokens: Option<u64> = None;
    let mut cache_creation_input_tokens: Option<u64> = None;

    const SSE_CHUNK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);

    loop {
        let chunk = match tokio::time::timeout(SSE_CHUNK_TIMEOUT, stream.next()).await {
            Ok(Some(chunk_result)) => chunk_result.context("Error reading stream chunk")?,
            Ok(None) => break,
            Err(_) => anyhow::bail!(
                "Custom Anthropic Messages API stream timeout\n  endpoint: {}\n  profile: {}\n  model: {}\n  auth: {}\n  timeout: no data received for 180 seconds",
                url,
                profile_id,
                model,
                auth.label()
            ),
        };
        buffer.push_str(&String::from_utf8_lossy(&chunk));

        while let Some(event) = parse_sse_event(&mut buffer) {
            let events = process_sse_event(
                &event,
                &mut current_tool_use,
                &mut input_tokens,
                &mut output_tokens,
                &mut cache_read_input_tokens,
                &mut cache_creation_input_tokens,
            );
            for stream_event in events {
                if let StreamEvent::Error { ref message, .. } = stream_event
                    && is_retryable_error(&message.to_lowercase())
                {
                    anyhow::bail!("Retryable stream error: {}", message);
                }
                if tx.send(Ok(stream_event)).await.is_err() {
                    return Ok(());
                }
            }
        }
    }

    if input_tokens.is_some() || output_tokens.is_some() {
        let _ = tx
            .send(Ok(StreamEvent::TokenUsage {
                input_tokens,
                output_tokens,
                cache_read_input_tokens,
                cache_creation_input_tokens,
            }))
            .await;
    }

    Ok(())
}

fn anthropic_beta_header(model: &str) -> &'static str {
    // Extended thinking itself is GA on supported Claude models and does not
    // require a beta flag in the standard Anthropic Messages API. We still emit
    // `interleaved-thinking-2025-05-14` so that newer Claude 4.x / 3.7 models
    // (and OpenAI-compatible Anthropic-routing gateways) will interleave
    // `thinking` blocks with tool calls when our request includes a `thinking`
    // payload. Older models simply ignore the unknown beta.
    if model.ends_with("[1m]") {
        "prompt-caching-2024-07-31,context-1m-2025-08-07,interleaved-thinking-2025-05-14"
    } else {
        "prompt-caching-2024-07-31,interleaved-thinking-2025-05-14"
    }
}

fn is_retryable_error(error_str: &str) -> bool {
    crate::provider::is_transient_transport_error(error_str)
        || error_str.contains("500 internal server error")
        || error_str.contains("502 bad gateway")
        || error_str.contains("503 service unavailable")
        || error_str.contains("504 gateway timeout")
        || error_str.contains("overloaded")
        || error_str.contains("429 too many requests")
        || error_str.contains("rate limit")
        || error_str.contains("rate_limit")
        || error_str.contains("api_error")
        || error_str.contains("internal server error")
}

#[derive(Default)]
struct ToolUseAccumulator {
    input_json: String,
}

fn parse_sse_event(buffer: &mut String) -> Option<SseEvent> {
    let event_end = buffer.find("\n\n")?;
    let event_str = buffer[..event_end].to_string();
    buffer.drain(..event_end + 2);

    let mut event_type = String::new();
    let mut data = String::new();

    for line in event_str.lines() {
        if let Some(rest) = line.strip_prefix("event: ") {
            event_type = rest.to_string();
        } else if let Some(rest) = crate::util::sse_data_line(line) {
            data = rest.to_string();
        }
    }

    if event_type.is_empty() && data.is_empty() {
        return None;
    }

    Some(SseEvent { event_type, data })
}

struct SseEvent {
    event_type: String,
    data: String,
}

fn process_sse_event(
    event: &SseEvent,
    current_tool_use: &mut Option<ToolUseAccumulator>,
    input_tokens: &mut Option<u64>,
    output_tokens: &mut Option<u64>,
    cache_read_input_tokens: &mut Option<u64>,
    cache_creation_input_tokens: &mut Option<u64>,
) -> Vec<StreamEvent> {
    let mut events = Vec::new();

    match event.event_type.as_str() {
        "message_start" => {
            if let Ok(parsed) = serde_json::from_str::<MessageStartEvent>(&event.data)
                && let Some(usage) = parsed.message.usage
            {
                *input_tokens = usage.input_tokens.map(|tokens| tokens as u64);
                *cache_read_input_tokens =
                    usage.cache_read_input_tokens.map(|tokens| tokens as u64);
                *cache_creation_input_tokens = usage
                    .cache_creation_input_tokens
                    .map(|tokens| tokens as u64);
            }
        }
        "content_block_start" => {
            if let Ok(parsed) = serde_json::from_str::<ContentBlockStartEvent>(&event.data) {
                match parsed.content_block {
                    ApiContentBlockStart::Text { .. } => {}
                    ApiContentBlockStart::ToolUse { id, name } => {
                        *current_tool_use = Some(ToolUseAccumulator::default());
                        events.push(StreamEvent::ToolUseStart { id, name });
                    }
                }
            }
        }
        "content_block_delta" => {
            if let Ok(parsed) = serde_json::from_str::<ContentBlockDeltaEvent>(&event.data) {
                match parsed.delta {
                    ApiDelta::TextDelta { text } => {
                        events.push(StreamEvent::TextDelta(text));
                    }
                    ApiDelta::InputJsonDelta { partial_json } => {
                        if let Some(tool) = current_tool_use {
                            tool.input_json.push_str(&partial_json);
                        }
                        events.push(StreamEvent::ToolInputDelta(partial_json));
                    }
                }
            }
        }
        "content_block_stop" => {
            if let Some(tool) = current_tool_use.take() {
                if tool.input_json.trim().is_empty() {
                    crate::logging::warn(
                        "[custom-anthropic-messages] tool_use ended with empty input_json_delta stream",
                    );
                }
                events.push(StreamEvent::ToolUseEnd);
            }
        }
        "message_delta" => {
            if let Ok(parsed) = serde_json::from_str::<MessageDeltaEvent>(&event.data) {
                if let Some(usage) = parsed.usage {
                    *output_tokens = usage.output_tokens.map(|tokens| tokens as u64);
                }
                if let Some(stop_reason) = parsed.delta.stop_reason {
                    events.push(StreamEvent::MessageEnd {
                        stop_reason: Some(stop_reason),
                    });
                }
            }
        }
        "message_stop" | "ping" => {}
        "error" => {
            let message = crate::util::summarize_provider_error_message(&event.data);
            crate::logging::error(&format!(
                "Custom Anthropic Messages stream error: {}",
                message
            ));
            events.push(StreamEvent::Error {
                message,
                retry_after_secs: None,
            });
        }
        _ => {}
    }

    events
}

#[derive(Serialize, Clone)]
struct ApiRequest {
    model: String,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<ApiSystem>,
    messages: Vec<ApiMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<ApiTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<ApiThinking>,
    stream: bool,
}

/// Anthropic Messages API native extended-thinking payload.
/// Docs: https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking
#[derive(Serialize, Clone)]
struct ApiThinking {
    #[serde(rename = "type")]
    thinking_type: &'static str,
    budget_tokens: u32,
}

#[derive(Serialize, Clone)]
#[serde(untagged)]
enum ApiSystem {
    Blocks(Vec<ApiSystemBlock>),
}

#[derive(Serialize, Clone)]
struct ApiSystemBlock {
    #[serde(rename = "type")]
    block_type: &'static str,
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<CacheControlParam>,
}

#[derive(Serialize, Clone)]
struct CacheControlParam {
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    ttl: Option<&'static str>,
}

impl CacheControlParam {
    fn ephemeral() -> Self {
        Self {
            kind: "ephemeral",
            ttl: None,
        }
    }
}

fn build_system_param_split(static_part: &str, dynamic_part: &str) -> Option<ApiSystem> {
    let has_static = !static_part.is_empty();
    let has_dynamic = !dynamic_part.is_empty();
    if !has_static && !has_dynamic {
        return None;
    }

    let mut blocks = Vec::new();
    if has_static {
        blocks.push(ApiSystemBlock {
            block_type: "text",
            text: static_part.to_string(),
            cache_control: Some(CacheControlParam::ephemeral()),
        });
    }
    if has_dynamic {
        blocks.push(ApiSystemBlock {
            block_type: "text",
            text: dynamic_part.to_string(),
            cache_control: None,
        });
    }
    Some(ApiSystem::Blocks(blocks))
}

fn add_message_cache_breakpoint(mut messages: Vec<ApiMessage>) -> Vec<ApiMessage> {
    if messages.len() < 3 {
        return messages;
    }

    let mut assistant_indices = Vec::with_capacity(2);
    for (index, message) in messages.iter().enumerate().rev() {
        if message.role == "assistant" {
            assistant_indices.push(index);
            if assistant_indices.len() == 2 {
                break;
            }
        }
    }

    for index in assistant_indices {
        if let Some(message) = messages.get_mut(index) {
            for block in message.content.iter_mut().rev() {
                match block {
                    ApiContentBlock::Text { cache_control, .. }
                    | ApiContentBlock::ToolUse { cache_control, .. } => {
                        *cache_control = Some(CacheControlParam::ephemeral());
                        break;
                    }
                    _ => {}
                }
            }
        }
    }

    messages
}

#[derive(Serialize, Clone)]
struct ApiMessage {
    role: String,
    content: Vec<ApiContentBlock>,
}

#[derive(Serialize, Clone)]
#[serde(tag = "type")]
enum ApiContentBlock {
    #[serde(rename = "text")]
    Text {
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlParam>,
    },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlParam>,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        tool_use_id: String,
        content: ToolResultContent,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        is_error: bool,
    },
    #[serde(rename = "image")]
    Image { source: ApiImageSource },
}

#[derive(Serialize, Clone)]
#[serde(untagged)]
enum ToolResultContent {
    Text(String),
    Blocks(Vec<ToolResultContentBlock>),
}

#[derive(Serialize, Clone)]
#[serde(tag = "type")]
enum ToolResultContentBlock {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image")]
    Image { source: ApiImageSource },
}

#[derive(Serialize, Clone)]
struct ApiImageSource {
    #[serde(rename = "type")]
    kind: String,
    media_type: String,
    data: String,
}

#[derive(Serialize, Clone)]
struct ApiTool {
    name: String,
    description: String,
    input_schema: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<CacheControlParam>,
}

#[derive(Deserialize)]
struct MessageStartEvent {
    message: MessageStartMessage,
}

#[derive(Deserialize)]
struct MessageStartMessage {
    usage: Option<UsageInfo>,
}

#[derive(Deserialize)]
struct ContentBlockStartEvent {
    #[serde(rename = "index")]
    _index: u32,
    content_block: ApiContentBlockStart,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum ApiContentBlockStart {
    #[serde(rename = "text")]
    Text {
        #[serde(rename = "text")]
        _text: String,
    },
    #[serde(rename = "tool_use")]
    ToolUse { id: String, name: String },
}

#[derive(Deserialize)]
struct ContentBlockDeltaEvent {
    #[serde(rename = "index")]
    _index: u32,
    delta: ApiDelta,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum ApiDelta {
    #[serde(rename = "text_delta")]
    TextDelta { text: String },
    #[serde(rename = "input_json_delta")]
    InputJsonDelta { partial_json: String },
}

#[derive(Deserialize)]
struct MessageDeltaEvent {
    delta: MessageDeltaDelta,
    usage: Option<UsageInfo>,
}

#[derive(Deserialize)]
struct MessageDeltaDelta {
    stop_reason: Option<String>,
}

#[derive(Deserialize)]
struct UsageInfo {
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
    cache_read_input_tokens: Option<u32>,
    cache_creation_input_tokens: Option<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_anthropic_stream_error_summarizes_json_wrapped_html() {
        let event = SseEvent {
            event_type: "error".to_string(),
            data: r#"{"error":{"message":"<!DOCTYPE html><html><head><title>Bad gateway</title></head><body><h1>Bad gateway</h1><p>Error code: 502</p><p>Ray ID: abc123</p><span>sub2api.funopc.dev</span><footer>cloudflare</footer></body></html>","type":"upstream_error"}}"#
                .to_string(),
        };
        let mut current_tool_use = None;
        let mut input_tokens = None;
        let mut output_tokens = None;
        let mut cache_read_input_tokens = None;
        let mut cache_creation_input_tokens = None;

        let events = process_sse_event(
            &event,
            &mut current_tool_use,
            &mut input_tokens,
            &mut output_tokens,
            &mut cache_read_input_tokens,
            &mut cache_creation_input_tokens,
        );

        let message = match events.as_slice() {
            [StreamEvent::Error { message, .. }] => message,
            other => panic!("expected single error event, got {other:?}"),
        };
        assert!(message.contains("upstream_error"), "{message}");
        assert!(
            message.contains("upstream returned HTML error page"),
            "{message}"
        );
        assert!(message.contains("Cloudflare 502 Bad Gateway"), "{message}");
        assert!(message.contains("host sub2api.funopc.dev"), "{message}");
        assert!(!message.contains("<!DOCTYPE"), "{message}");
        assert!(!message.contains("<html"), "{message}");
    }

    #[test]
    fn custom_anthropic_tool_input_delta_is_preserved() {
        let mut current_tool_use = None;
        let mut input_tokens = None;
        let mut output_tokens = None;
        let mut cache_read_input_tokens = None;
        let mut cache_creation_input_tokens = None;

        let start = SseEvent {
            event_type: "content_block_start".to_string(),
            data: r#"{"index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"goal"}}"#
                .to_string(),
        };
        let delta = SseEvent {
            event_type: "content_block_delta".to_string(),
            data: r#"{"index":1,"delta":{"type":"input_json_delta","partial_json":"{\"action\":\"list\"}"}}"#
                .to_string(),
        };
        let stop = SseEvent {
            event_type: "content_block_stop".to_string(),
            data: r#"{"index":1}"#.to_string(),
        };

        let mut events = Vec::new();
        for event in [&start, &delta, &stop] {
            events.extend(process_sse_event(
                event,
                &mut current_tool_use,
                &mut input_tokens,
                &mut output_tokens,
                &mut cache_read_input_tokens,
                &mut cache_creation_input_tokens,
            ));
        }

        assert!(matches!(
            events.first(),
            Some(StreamEvent::ToolUseStart { id, name }) if id == "toolu_1" && name == "goal"
        ));
        assert!(matches!(
            events.get(1),
            Some(StreamEvent::ToolInputDelta(delta)) if delta == "{\"action\":\"list\"}"
        ));
        assert!(matches!(events.get(2), Some(StreamEvent::ToolUseEnd)));
    }

    // -------------------------------------------------------------------------
    // Request-body coverage for ccsa.
    //
    // These tests are the regression net for the silent-failure pattern where
    // /effort appeared to apply on the UI but never made it into the actual
    // Anthropic Messages API request body. They MUST assert on the wire-level
    // JSON shape, not on internal getter values.
    // -------------------------------------------------------------------------

    use crate::config::{
        NamedProviderAuth, NamedProviderConfig, NamedProviderModelConfig, NamedProviderType,
    };
    use crate::message::{ContentBlock, Message, Role};

    fn fresh_ccsa_profile() -> NamedProviderConfig {
        NamedProviderConfig {
            provider_type: NamedProviderType::AnthropicMessagesApi,
            base_url: "https://example.test/v1".to_string(),
            auth: NamedProviderAuth::None,
            default_model: Some("claude-test".to_string()),
            models: vec![NamedProviderModelConfig {
                id: "claude-test".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn make_ccsa_provider() -> CustomAnthropicMessagesProvider {
        CustomAnthropicMessagesProvider::new_named("ccsa-test", &fresh_ccsa_profile())
            .expect("custom ccsa provider should construct from fixture profile")
    }

    fn sample_user_msgs() -> Vec<Message> {
        vec![Message {
            role: Role::User,
            content: vec![ContentBlock::Text {
                text: "ping".to_string(),
                cache_control: None,
            }],
            timestamp: None,
            tool_duration_ms: None,
        }]
    }

    fn body_json(req: &ApiRequest) -> serde_json::Value {
        serde_json::to_value(req).expect("ApiRequest should serialize")
    }

    #[test]
    fn ccsa_effort_high_serializes_thinking_payload_with_budget_tokens() {
        let provider = make_ccsa_provider();
        provider
            .set_reasoning_effort("high")
            .expect("set_reasoning_effort('high') should succeed");

        let req = provider.build_request(&sample_user_msgs(), &[], "", "");
        let body = body_json(&req);

        let thinking = body
            .get("thinking")
            .unwrap_or_else(|| panic!("missing `thinking` block; body={body}"));
        assert_eq!(
            thinking.get("type").and_then(|v| v.as_str()),
            Some("enabled"),
            "thinking.type must be 'enabled' for ccsa, body={body}"
        );
        let budget = thinking
            .get("budget_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or_else(|| panic!("missing thinking.budget_tokens; body={body}"));
        assert!(
            budget >= 1024,
            "thinking.budget_tokens must be >= Anthropic minimum 1024, got {budget}"
        );
        assert!(
            body.get("output_config").is_none(),
            "ccsa must NOT send legacy output_config; body={body}"
        );
    }

    #[test]
    fn ccsa_effort_none_omits_thinking_payload() {
        let provider = make_ccsa_provider();
        provider
            .set_reasoning_effort("none")
            .expect("set_reasoning_effort('none') should succeed");

        let req = provider.build_request(&sample_user_msgs(), &[], "", "");
        let body = body_json(&req);

        assert!(
            body.get("thinking").is_none(),
            "ccsa must omit `thinking` when effort=none; body={body}"
        );
    }

    #[test]
    fn ccsa_effort_levels_produce_distinct_budgets() {
        // Regression guard: a budget mapping bug that returned the same number
        // for every effort level would mean /effort has no observable effect.
        let provider = make_ccsa_provider();

        provider.set_reasoning_effort("medium").unwrap();
        let medium_req = provider.build_request(&sample_user_msgs(), &[], "", "");
        let medium = body_json(&medium_req)["thinking"]["budget_tokens"]
            .as_u64()
            .expect("medium thinking budget");

        provider.set_reasoning_effort("high").unwrap();
        let high_req = provider.build_request(&sample_user_msgs(), &[], "", "");
        let high = body_json(&high_req)["thinking"]["budget_tokens"]
            .as_u64()
            .expect("high thinking budget");

        provider.set_reasoning_effort("xhigh").unwrap();
        let xhigh_req = provider.build_request(&sample_user_msgs(), &[], "", "");
        let xhigh = body_json(&xhigh_req)["thinking"]["budget_tokens"]
            .as_u64()
            .expect("xhigh thinking budget");

        assert!(
            medium < high && high < xhigh,
            "effort levels must produce monotonically increasing budgets, got medium={medium} high={high} xhigh={xhigh}"
        );
    }

    #[test]
    fn ccsa_beta_header_advertises_interleaved_thinking_for_default_model() {
        // The wire-level beta header must include `interleaved-thinking-*` so
        // newer Claude models will interleave thinking with tool calls when
        // our request body carries a `thinking` payload. The unit-level boundary
        // here is the header builder; the integration-level wiring is exercised
        // by send-path tests once a mock HTTP layer exists.
        let header = super::anthropic_beta_header("claude-test");
        assert!(
            header.contains("interleaved-thinking-"),
            "anthropic-beta header must include interleaved-thinking-*; got {header}"
        );
        assert!(
            header.contains("prompt-caching-"),
            "anthropic-beta header must keep prompt-caching beta; got {header}"
        );
    }

    #[test]
    fn ccsa_thinking_budget_is_clamped_against_max_tokens() {
        // When max_tokens is too small to leave room for the response after
        // thinking, the provider must drop the `thinking` block rather than
        // sending an invalid (Anthropic-rejected) payload.
        let tiny =
            CustomAnthropicMessagesProvider::thinking_from_effort("xhigh", /*max_tokens=*/ 256);
        assert!(
            tiny.is_none(),
            "thinking must be disabled when max_tokens<1024+512 headroom"
        );

        let comfortable =
            CustomAnthropicMessagesProvider::thinking_from_effort("medium", 32_768);
        let budget = comfortable.expect("medium @ 32k should produce thinking");
        assert_eq!(budget.thinking_type, "enabled");
        assert!(budget.budget_tokens >= 1024);
    }

    #[test]
    fn ccsa_compaction_strategy_semantics_are_jcode_regardless_of_config() {
        // ccsa always uses jcode summarization; Anthropic Messages has no
        // server-managed compaction. The trait method `uses_jcode_compaction`
        // is hard-coded to `true` (see provider impl). This test guards the
        // *intent classification*: any non-jcode strategy value must be
        // recognized as "non-jcode" so the warn-and-fall-back branch fires.
        use crate::provider::custom_openai_responses::CustomCompactionStrategy;

        assert!(matches!(
            CustomCompactionStrategy::from_config(None),
            CustomCompactionStrategy::Jcode
        ));
        assert!(!matches!(
            CustomCompactionStrategy::from_config(Some("native_auto")),
            CustomCompactionStrategy::Jcode
        ));
        assert!(!matches!(
            CustomCompactionStrategy::from_config(Some("native_explicit")),
            CustomCompactionStrategy::Jcode
        ));
    }
}
