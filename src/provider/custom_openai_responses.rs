use super::{EventStream, Provider};
use crate::message::{Message, StreamEvent, ToolDefinition};
use crate::provider::openai::stream::OpenAIResponsesStream;
use crate::provider::openai_request::{build_responses_input, build_tools};
use anyhow::{Context, Result};
use async_trait::async_trait;
use futures::StreamExt;
use reqwest::Client;
use reqwest::header::HeaderName;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

const DEFAULT_MODEL: &str = "gpt-5.5";
const MAX_RETRIES: u32 = 3;
const RETRY_BASE_DELAY_MS: u64 = 1000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NativeCompactionMode {
    Auto,
    Off,
}

impl NativeCompactionMode {
    fn from_config(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "disabled" | "none" => Self::Off,
            "auto" | "explicit" | "manual" | "" => Self::Auto,
            other => {
                crate::logging::warn(&format!(
                    "Unknown OpenAI Responses native compaction mode '{}'; using auto. Use: auto or off.",
                    other
                ));
                Self::Auto
            }
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
        }
    }
}

/// Per-profile compaction strategy for the *custom* provider family (ccs/ccsa).
/// See `NamedProviderConfig::compaction_strategy` for the rationale: each
/// custom-provider profile independently defaults to "jcode" so users get
/// jcode's deterministic summarization compaction unless that specific profile
/// explicitly opts into a native path. Living at the profile layer lets users
/// run two ccs profiles side-by-side, one on native and one on jcode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CustomCompactionStrategy {
    /// Use jcode's own summarization compaction; suppress any native-mode
    /// advertising even if the upstream API supports it.
    Jcode,
    /// Defer to OpenAI Responses native auto/explicit compaction (ccs only).
    NativeAuto,
    /// Same as NativeAuto but lets the picker present an "explicit" trigger.
    NativeExplicit,
}

impl CustomCompactionStrategy {
    pub(crate) fn from_config(raw: Option<&str>) -> Self {
        let Some(value) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
            return Self::Jcode;
        };
        match value.to_ascii_lowercase().as_str() {
            "jcode" | "summary" | "default" => Self::Jcode,
            "native_auto" | "native-auto" | "auto" => Self::NativeAuto,
            "native_explicit" | "native-explicit" | "explicit" => Self::NativeExplicit,
            other => {
                crate::logging::warn(&format!(
                    "Unknown profile compaction_strategy '{}'; falling back to 'jcode'. Use: jcode | native_auto | native_explicit.",
                    other
                ));
                Self::Jcode
            }
        }
    }

    /// Snapshot the strategy from a named-provider profile.
    pub(crate) fn from_profile(profile: &crate::config::NamedProviderConfig) -> Self {
        Self::from_config(profile.compaction_strategy.as_deref())
    }
}

#[derive(Debug, Clone)]
enum CustomAuth {
    AuthorizationBearer {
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
            .filter(|v| !v.is_empty());
        let key_label = key_env.unwrap_or("inline api_key").to_string();
        let key = key_env
            .and_then(|name| load_named_profile_api_key(name, profile))
            .or_else(|| profile.api_key.clone());

        match profile.auth {
            crate::config::NamedProviderAuth::None => Ok(Self::None {
                label: "local endpoint (no auth)".to_string(),
            }),
            crate::config::NamedProviderAuth::Bearer => Ok(Self::AuthorizationBearer {
                token: key.ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} not found for OpenAI Responses profile '{}'",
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
                        .unwrap_or("api-key")
                        .as_bytes(),
                )?,
                value: key.ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} not found for OpenAI Responses profile '{}'",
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
            Self::AuthorizationBearer { token, .. } => req.bearer_auth(token),
            Self::HeaderValue {
                header_name, value, ..
            } => req.header(header_name, value),
            Self::None { .. } => req,
        }
    }

    fn label(&self) -> &str {
        match self {
            Self::AuthorizationBearer { label, .. }
            | Self::HeaderValue { label, .. }
            | Self::None { label } => label,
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

fn configured_max_output_tokens() -> Option<u32> {
    let raw = std::env::var("JCODE_OPENAI_MAX_OUTPUT_TOKENS")
        .ok()
        .or_else(|| std::env::var("JCODE_OPENROUTER_MAX_TOKENS").ok());
    let Some(raw) = raw else {
        return Some(32_000);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return Some(32_000);
    }
    match trimmed.parse::<u32>() {
        Ok(0) => None,
        Ok(value) => Some(value),
        Err(_) => {
            crate::logging::warn(&format!(
                "Ignoring invalid OpenAI Responses max_output_tokens '{}'; expected a positive integer, 0, or auto",
                raw
            ));
            Some(32_000)
        }
    }
}

pub struct CustomOpenAiResponsesApiProvider {
    client: Client,
    profile_id: String,
    display_name: String,
    api_base: String,
    auth: CustomAuth,
    model: Arc<RwLock<String>>,
    static_models: Vec<String>,
    static_context_limits: HashMap<String, usize>,
    max_output_tokens: Option<u32>,
    reasoning_effort: Arc<RwLock<Option<String>>>,
    service_tier: Arc<RwLock<Option<String>>>,
    native_compaction_mode: NativeCompactionMode,
    native_compaction_threshold_tokens: usize,
    compaction_strategy: CustomCompactionStrategy,
    /// Snapshot of `profile.prompt_cache_key` at construction time. Consulted
    /// by `prompt_cache_key()` after the env var override and before the
    /// legacy global `provider.prompt_cache_key` fallback.
    prompt_cache_key_override: Option<String>,
    /// Snapshot of `profile.prompt_cache_retention` at construction time.
    /// Consulted by `prompt_cache_retention()` after the env var override and
    /// before the legacy global `provider.prompt_cache_retention` fallback.
    prompt_cache_retention_override: Option<String>,
}

impl CustomOpenAiResponsesApiProvider {
    pub fn new_named(
        profile_name: &str,
        profile: &crate::config::NamedProviderConfig,
    ) -> Result<Self> {
        if !matches!(
            profile.provider_type,
            crate::config::NamedProviderType::OpenAiResponsesApi
        ) {
            anyhow::bail!(
                "Provider profile '{}' is not an OpenAI Responses API profile",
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
            .map(|m| m.id.trim())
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
            static_models,
            static_context_limits,
            max_output_tokens: configured_max_output_tokens(),
            reasoning_effort: Arc::new(RwLock::new(Self::reasoning_effort_from_profile(profile))),
            service_tier: Arc::new(RwLock::new(Self::service_tier_from_profile(profile))),
            native_compaction_mode: {
                // The per-profile `compaction_strategy` overrides the legacy
                // global `openai_native_compaction_mode` for ccs. When the
                // profile asks for "jcode" we clamp the native mode to Off so
                // the info panel / `/compact` UI never advertises a native
                // path we will not actually take. When the profile opts into
                // native_*, the auto/explicit toggle reads from the profile's
                // `native_compaction_mode` field first, falling back to the
                // legacy global field for backward compatibility.
                let strategy = CustomCompactionStrategy::from_profile(profile);
                if matches!(strategy, CustomCompactionStrategy::Jcode) {
                    NativeCompactionMode::Off
                } else {
                    let raw = profile
                        .native_compaction_mode
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| {
                            crate::config::config()
                                .provider
                                .openai_native_compaction_mode
                                .clone()
                        });
                    NativeCompactionMode::from_config(&raw)
                }
            },
            native_compaction_threshold_tokens: profile
                .native_compaction_threshold_tokens
                .unwrap_or_else(|| {
                    crate::config::config()
                        .provider
                        .openai_native_compaction_threshold_tokens
                })
                .max(1000),
            compaction_strategy: CustomCompactionStrategy::from_profile(profile),
            prompt_cache_key_override: profile
                .prompt_cache_key
                .clone()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            prompt_cache_retention_override: profile
                .prompt_cache_retention
                .clone()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
        })
    }

    pub fn route_parts(&self) -> (String, String, String) {
        (
            self.display_name.clone(),
            format!("openai-responses-api:{}", self.profile_id),
            format!("{} · responses", self.api_base),
        )
    }

    /// Resolve reasoning_effort with profile-first precedence:
    /// `profile.reasoning_effort` > legacy global `provider.openai_reasoning_effort`.
    /// The global layer remains for backward compatibility so existing
    /// configs keep working without churn until users migrate to the
    /// per-profile field.
    fn reasoning_effort_from_profile(
        profile: &crate::config::NamedProviderConfig,
    ) -> Option<String> {
        let raw = profile
            .reasoning_effort
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| crate::config::config().provider.openai_reasoning_effort.clone())?;
        Self::normalize_reasoning_effort(&raw)
    }

    /// Resolve service_tier with profile-first precedence:
    /// `profile.service_tier` > legacy global `provider.openai_service_tier`.
    fn service_tier_from_profile(profile: &crate::config::NamedProviderConfig) -> Option<String> {
        let raw = profile
            .service_tier
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| crate::config::config().provider.openai_service_tier.clone())?;
        match Self::normalize_service_tier(&raw) {
            Ok(value) => value,
            Err(err) => {
                crate::logging::warn(&format!(
                    "{}; ignoring configured service tier override",
                    err
                ));
                None
            }
        }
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
                    "Warning: Unsupported OpenAI Responses API reasoning effort '{}'; expected none|low|medium|high|xhigh. Using 'xhigh'.",
                    other
                ));
                Some("xhigh".to_string())
            }
        }
    }

    fn normalize_service_tier(raw: &str) -> Result<Option<String>> {
        let value = raw.trim().to_ascii_lowercase();
        if value.is_empty() {
            return Ok(None);
        }
        match value.as_str() {
            "fast" | "priority" => Ok(Some("priority".to_string())),
            "flex" => Ok(Some("flex".to_string())),
            "default" | "auto" | "none" | "off" => Ok(None),
            other => anyhow::bail!(
                "Unsupported OpenAI Responses API service tier '{}'; expected priority|fast|flex|default|off",
                other
            ),
        }
    }

    /// Resolve prompt_cache_retention with precedence:
    /// `JCODE_OPENAI_PROMPT_CACHE_RETENTION` env > `profile.prompt_cache_retention`
    /// > legacy global `provider.prompt_cache_retention`. If nothing is
    /// configured, fall back to the model-default behavior (24h for models
    /// that support extended retention).
    fn prompt_cache_retention(&self, model: &str) -> Option<String> {
        let configured = std::env::var("JCODE_OPENAI_PROMPT_CACHE_RETENTION")
            .ok()
            .or_else(|| self.prompt_cache_retention_override.clone())
            .or_else(|| {
                crate::config::config()
                    .provider
                    .prompt_cache_retention
                    .clone()
            })
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        match configured.as_deref() {
            Some("in_memory") | Some("24h") => return configured,
            Some(other) => {
                crate::logging::info(&format!(
                    "Warning: Unsupported JCODE_OPENAI_PROMPT_CACHE_RETENTION '{}'; expected 'in_memory' or '24h'",
                    other
                ));
                return None;
            }
            None => {}
        }

        crate::provider::openai::OpenAIProvider::supports_extended_prompt_cache_retention(model)
            .then_some("24h".to_string())
    }

    /// Resolve prompt_cache_key with precedence:
    /// `JCODE_OPENAI_PROMPT_CACHE_KEY` env > `profile.prompt_cache_key`
    /// > legacy global `provider.prompt_cache_key`.
    fn prompt_cache_key(&self) -> Option<String> {
        std::env::var("JCODE_OPENAI_PROMPT_CACHE_KEY")
            .ok()
            .or_else(|| self.prompt_cache_key_override.clone())
            .or_else(|| crate::config::config().provider.prompt_cache_key.clone())
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
    }

    fn native_compaction_threshold_for_context_window(
        &self,
        context_window: usize,
    ) -> Option<usize> {
        (self.native_compaction_mode != NativeCompactionMode::Off).then(|| {
            self.native_compaction_threshold_tokens
                .max(1000)
                .min(context_window.max(1000))
        })
    }

    fn build_request(&self, messages: &[Message], tools: &[ToolDefinition], system: &str) -> Value {
        let model = self.model();
        let input = build_responses_input(messages);
        let api_tools = build_tools(tools);
        let mut request = json!({
            "model": model,
            "instructions": system,
            "input": input,
            "tools": api_tools,
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "stream": true,
            "store": false,
        });

        if let Some(max_tokens) = self.max_output_tokens {
            request["max_output_tokens"] = json!(max_tokens);
        }
        if let Some(effort) = self.reasoning_effort()
            && effort != "none"
        {
            request["reasoning"] = json!({ "effort": effort });
        }
        if let Some(service_tier) = self.service_tier() {
            request["service_tier"] = json!(service_tier);
        }
        if let Some(retention) = self.prompt_cache_retention(&model) {
            request["prompt_cache_retention"] = json!(retention);
        }
        if let Some(cache_key) = self.prompt_cache_key() {
            request["prompt_cache_key"] = json!(cache_key);
        }
        if let Some(compact_threshold) =
            self.native_compaction_threshold_for_context_window(self.context_window())
        {
            request["context_management"] = json!([
                {
                    "type": "compaction",
                    "compact_threshold": compact_threshold,
                }
            ]);
        }

        request
    }
}

#[async_trait]
impl Provider for CustomOpenAiResponsesApiProvider {
    async fn complete(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
        system: &str,
        _resume_session_id: Option<&str>,
    ) -> Result<EventStream> {
        let model = self.model();
        let request = self.build_request(messages, tools, system);
        let (tx, rx) = mpsc::channel::<Result<StreamEvent>>(100);
        let client = self.client.clone();
        let api_base = self.api_base.clone();
        let auth = self.auth.clone();

        tokio::spawn(async move {
            run_stream_with_retries(client, api_base, auth, request, tx, model).await;
        });

        Ok(Box::pin(ReceiverStream::new(rx)))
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

    fn set_model(&self, model: &str) -> Result<()> {
        let model = model.trim();
        if model.is_empty() {
            anyhow::bail!("OpenAI Responses model cannot be empty");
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

    fn service_tier(&self) -> Option<String> {
        self.service_tier
            .try_read()
            .ok()
            .and_then(|tier| tier.clone())
    }

    fn set_service_tier(&self, service_tier: &str) -> Result<()> {
        let normalized = Self::normalize_service_tier(service_tier)?;
        let mut current = self.service_tier.try_write().map_err(|_| {
            anyhow::anyhow!("Cannot change service tier while a request is in progress")
        })?;
        *current = normalized;
        Ok(())
    }

    fn available_service_tiers(&self) -> Vec<&'static str> {
        vec!["priority", "flex"]
    }

    fn native_compaction_mode(&self) -> Option<String> {
        // Mirror the openrouter convention: only advertise a mode when native
        // compaction is actually active. Returning `Some("off")` previously
        // confused the info panel and `/compact` selector into thinking the
        // provider was running a real native-compaction strategy.
        //
        // When the custom-provider strategy is "jcode" we additionally suppress
        // any advertising even if the legacy `openai_native_compaction_mode`
        // config still says auto/explicit, so the info panel agrees with the
        // actual code path that runs (jcode summarization).
        if matches!(self.compaction_strategy, CustomCompactionStrategy::Jcode) {
            return None;
        }
        (self.native_compaction_mode != NativeCompactionMode::Off)
            .then(|| self.native_compaction_mode.as_str().to_string())
    }

    fn native_compaction_threshold_tokens(&self) -> Option<usize> {
        if matches!(self.compaction_strategy, CustomCompactionStrategy::Jcode) {
            return None;
        }
        (self.native_compaction_mode != NativeCompactionMode::Off)
            .then_some(self.native_compaction_threshold_tokens)
    }

    fn supports_compaction(&self) -> bool {
        true
    }

    fn uses_jcode_compaction(&self) -> bool {
        // ccs defaults to jcode compaction; only opt out when the user has
        // explicitly selected a native_* strategy. See
        // `CustomCompactionStrategy::from_config`.
        matches!(self.compaction_strategy, CustomCompactionStrategy::Jcode)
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
            static_models: self.static_models.clone(),
            static_context_limits: self.static_context_limits.clone(),
            max_output_tokens: self.max_output_tokens,
            reasoning_effort: Arc::new(RwLock::new(self.reasoning_effort())),
            service_tier: Arc::new(RwLock::new(self.service_tier())),
            native_compaction_mode: self.native_compaction_mode,
            native_compaction_threshold_tokens: self.native_compaction_threshold_tokens,
            compaction_strategy: self.compaction_strategy,
            prompt_cache_key_override: self.prompt_cache_key_override.clone(),
            prompt_cache_retention_override: self.prompt_cache_retention_override.clone(),
        })
    }
}

async fn run_stream_with_retries(
    client: Client,
    api_base: String,
    auth: CustomAuth,
    request: Value,
    tx: mpsc::Sender<Result<StreamEvent>>,
    model: String,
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
                "Retrying custom OpenAI Responses API request using {} (attempt {}/{})",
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
                        "Transient custom OpenAI Responses API error, will retry: {}",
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
        || (error_str.contains("5")
            && (error_str.contains("50")
                || error_str.contains("502")
                || error_str.contains("503")
                || error_str.contains("504")
                || error_str.contains("internal server error")))
        || error_str.contains("overloaded")
}

async fn stream_response(
    client: Client,
    api_base: String,
    auth: CustomAuth,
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
        .send()
        .await
        .with_context(|| {
            format!(
                "Failed to send custom OpenAI Responses API request\n  endpoint: {}\n  model: {}\n  auth: {}\nHint: check network connectivity, DNS/TLS, and that the base URL includes the API version (usually /v1).",
                url,
                model,
                auth.label()
            )
        })?;

    crate::logging::info(&format!(
        "Custom OpenAI Responses API HTTP connection established in {}ms (status={})",
        request_started.elapsed().as_millis(),
        response.status()
    ));

    if !response.status().is_success() {
        let status = response.status();
        let body = crate::util::http_error_body(response, "HTTP error").await;
        anyhow::bail!(
            "Custom OpenAI Responses API request failed\n  endpoint: {}\n  model: {}\n  auth: {}\n  status: {}\n  response: {}\nHint: verify the selected model exists, your key has access, and the endpoint supports POST /responses with streaming.",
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
                "Custom OpenAI Responses API stream error\n  endpoint: {}\n  model: {}\n  auth: {}\n  error: {}",
                url,
                model,
                auth.label(),
                err
            ),
            Ok(None) => break,
            Err(_) => anyhow::bail!(
                "Custom OpenAI Responses API stream timeout\n  endpoint: {}\n  model: {}\n  auth: {}\n  timeout: no data received for 180 seconds",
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
                "Custom OpenAI Responses API stream ended without completion marker after activity; synthesizing message end (endpoint={}, model={}, auth={})",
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
            "Custom OpenAI Responses API stream ended before message completion marker\n  endpoint: {}\n  model: {}\n  auth: {}",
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

#[cfg(test)]
mod tests {
    //! Request-body coverage for the custom OpenAI Responses API provider (ccs).
    //!
    //! These tests guard against silent regressions where the user-facing knobs
    //! (`/effort`, `/service-tier`, native compaction) appear to apply on the
    //! UI but never actually make it into the JSON request body.
    use super::*;
    use crate::config::{
        NamedProviderAuth, NamedProviderConfig, NamedProviderModelConfig, NamedProviderType,
    };
    use crate::message::{ContentBlock, Message, Role};

    fn fresh_profile() -> NamedProviderConfig {
        NamedProviderConfig {
            provider_type: NamedProviderType::OpenAiResponsesApi,
            base_url: "https://example.test/v1".to_string(),
            auth: NamedProviderAuth::None,
            default_model: Some("gpt-5-test".to_string()),
            models: vec![NamedProviderModelConfig {
                id: "gpt-5-test".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn make_provider() -> CustomOpenAiResponsesApiProvider {
        CustomOpenAiResponsesApiProvider::new_named("ccs-test", &fresh_profile())
            .expect("custom ccs provider should construct from fixture profile")
    }

    fn sample_user_messages() -> Vec<Message> {
        vec![Message {
            role: Role::User,
            content: vec![ContentBlock::Text {
                text: "hello".to_string(),
                cache_control: None,
            }],
            timestamp: None,
            tool_duration_ms: None,
        }]
    }

    #[test]
    fn effort_high_serializes_into_reasoning_effort_in_request_body() {
        let provider = make_provider();
        provider
            .set_reasoning_effort("high")
            .expect("set_reasoning_effort('high') should succeed");
        let body = provider.build_request(&sample_user_messages(), &[], "system");

        let effort = body
            .get("reasoning")
            .and_then(|r| r.get("effort"))
            .and_then(|e| e.as_str());
        assert_eq!(
            effort,
            Some("high"),
            "ccs must serialize reasoning.effort='high' into request body, got: {body}"
        );
    }

    #[test]
    fn effort_none_omits_reasoning_block_entirely() {
        let provider = make_provider();
        provider
            .set_reasoning_effort("none")
            .expect("set_reasoning_effort('none') should succeed");
        let body = provider.build_request(&sample_user_messages(), &[], "system");

        assert!(
            body.get("reasoning").is_none(),
            "ccs must omit `reasoning` from request body when effort=none, got: {body}"
        );
    }

    #[test]
    fn service_tier_priority_serializes_into_request_body() {
        let provider = make_provider();
        provider
            .set_service_tier("priority")
            .expect("set_service_tier('priority') should succeed");
        let body = provider.build_request(&sample_user_messages(), &[], "system");

        assert_eq!(
            body.get("service_tier").and_then(|v| v.as_str()),
            Some("priority"),
            "ccs must serialize service_tier='priority' into request body, got: {body}"
        );
    }

    #[test]
    fn switching_effort_levels_updates_subsequent_request_bodies() {
        // Regression guard: in the old code path a stale Arc could cause an
        // earlier effort value to persist into later request bodies after a
        // model switch. We assert that consecutive builds reflect the most
        // recent setter call.
        let provider = make_provider();
        provider.set_reasoning_effort("medium").unwrap();
        let first = provider.build_request(&sample_user_messages(), &[], "sys");
        provider.set_reasoning_effort("xhigh").unwrap();
        let second = provider.build_request(&sample_user_messages(), &[], "sys");

        assert_eq!(
            first
                .get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(|e| e.as_str()),
            Some("medium")
        );
        assert_eq!(
            second
                .get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(|e| e.as_str()),
            Some("xhigh")
        );
    }

    #[test]
    fn custom_compaction_strategy_defaults_to_jcode() {
        // The whole point of the new knob: an unset config field means
        // "use jcode summarization compaction", not "fall through to whatever
        // openai_native_compaction_mode happens to say".
        assert_eq!(
            CustomCompactionStrategy::from_config(None),
            CustomCompactionStrategy::Jcode
        );
        assert_eq!(
            CustomCompactionStrategy::from_config(Some("")),
            CustomCompactionStrategy::Jcode
        );
        assert_eq!(
            CustomCompactionStrategy::from_config(Some("jcode")),
            CustomCompactionStrategy::Jcode
        );
        assert_eq!(
            CustomCompactionStrategy::from_config(Some("native_auto")),
            CustomCompactionStrategy::NativeAuto
        );
        assert_eq!(
            CustomCompactionStrategy::from_config(Some("native_explicit")),
            CustomCompactionStrategy::NativeExplicit
        );
        // Garbage falls back to jcode (the safe default), not to native.
        assert_eq!(
            CustomCompactionStrategy::from_config(Some("bogus-value")),
            CustomCompactionStrategy::Jcode
        );
    }

    #[test]
    fn ccs_jcode_strategy_hides_native_compaction_from_trait_methods() {
        // Construct with the jcode strategy baked in and assert the trait
        // surface exposed to the rest of jcode (info panel, /compact picker,
        // dispatcher short-circuit) all agree we are running jcode compaction.
        let mut provider = make_provider();
        provider.compaction_strategy = CustomCompactionStrategy::Jcode;
        provider.native_compaction_mode = NativeCompactionMode::Off;

        assert!(
            provider.uses_jcode_compaction(),
            "jcode strategy must report uses_jcode_compaction=true so the dispatcher takes the summarization path"
        );
        assert_eq!(
            provider.native_compaction_mode(),
            None,
            "jcode strategy must not advertise any native mode to the info panel / picker"
        );
        assert_eq!(
            provider.native_compaction_threshold_tokens(),
            None,
            "jcode strategy must not advertise a native threshold"
        );
    }

    #[test]
    fn ccs_native_auto_strategy_keeps_native_compaction_advertised() {
        // The escape hatch: when the user explicitly opts in, ccs still
        // surfaces the native compaction surface so the info panel and
        // /compact UI reflect reality.
        let mut provider = make_provider();
        provider.compaction_strategy = CustomCompactionStrategy::NativeAuto;
        provider.native_compaction_mode = NativeCompactionMode::Auto;

        assert!(
            !provider.uses_jcode_compaction(),
            "native_auto strategy must NOT report uses_jcode_compaction; the OpenAI server handles it"
        );
        assert_eq!(
            provider.native_compaction_mode().as_deref(),
            Some("auto"),
            "native_auto strategy must advertise mode=auto"
        );
        assert!(
            provider.native_compaction_threshold_tokens().is_some(),
            "native_auto strategy must advertise a threshold"
        );
    }
}
