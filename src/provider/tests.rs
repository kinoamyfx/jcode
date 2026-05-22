use super::*;
use crate::provider::models::{ensure_model_allowed_for_subscription, filtered_display_models};

fn with_clean_provider_test_env<T>(f: impl FnOnce() -> T) -> T {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    let prev_home = std::env::var_os("JCODE_HOME");
    let prev_subscription =
        std::env::var_os(crate::subscription_catalog::JCODE_SUBSCRIPTION_ACTIVE_ENV);
    let mut profile_env_keys = vec![
        "OPENROUTER_API_KEY",
        "DEEPSEEK_API_KEY",
        "KIMI_API_KEY",
        "JCODE_OPENROUTER_API_BASE",
        "JCODE_OPENROUTER_API_KEY_NAME",
        "JCODE_OPENROUTER_ENV_FILE",
        "JCODE_OPENROUTER_CACHE_NAMESPACE",
        "JCODE_OPENROUTER_PROVIDER_FEATURES",
        "JCODE_OPENROUTER_ALLOW_NO_AUTH",
        "JCODE_OPENROUTER_MODEL_CATALOG",
        "JCODE_OPENROUTER_MODEL",
        "JCODE_OPENROUTER_STATIC_MODELS",
        "JCODE_OPENAI_COMPAT_PROTOCOL",
        "JCODE_ANTHROPIC_API_BASE",
        "JCODE_ANTHROPIC_API_KEY_NAME",
        "JCODE_ANTHROPIC_ENV_FILE",
        "JCODE_ANTHROPIC_ALLOW_NO_AUTH",
        "JCODE_ANTHROPIC_AUTH_HEADER",
        "JCODE_ANTHROPIC_AUTH_HEADER_NAME",
        "JCODE_ANTHROPIC_MODEL",
        "JCODE_ANTHROPIC_STATIC_MODELS",
        "JCODE_OPENAI_COMPAT_API_BASE",
        "JCODE_OPENAI_COMPAT_API_KEY_NAME",
        "JCODE_OPENAI_COMPAT_ENV_FILE",
        "JCODE_OPENAI_COMPAT_DEFAULT_MODEL",
        "JCODE_OPENAI_COMPAT_LOCAL_ENABLED",
        "OPENAI_COMPAT_API_KEY",
        "OPENAI_API_KEY",
        "JCODE_NAMED_PROVIDER_PROFILE",
        "JCODE_PROVIDER_PROFILE_ACTIVE",
        "JCODE_PROVIDER_PROFILE_NAME",
    ];
    for profile in crate::provider_catalog::openai_compatible_profiles() {
        if !profile_env_keys.contains(&profile.api_key_env) {
            profile_env_keys.push(profile.api_key_env);
        }
    }
    let saved_profile_env = profile_env_keys
        .into_iter()
        .map(|key| (key, std::env::var_os(key)))
        .collect::<Vec<_>>();
    crate::env::set_var("JCODE_HOME", temp.path());
    for (key, _) in &saved_profile_env {
        crate::env::remove_var(key);
    }
    crate::subscription_catalog::clear_runtime_env();
    crate::auth::claude::set_active_account_override(None);
    crate::auth::codex::set_active_account_override(None);

    let result = f();

    crate::auth::claude::set_active_account_override(None);
    crate::auth::codex::set_active_account_override(None);
    if let Some(prev_home) = prev_home {
        crate::env::set_var("JCODE_HOME", prev_home);
    } else {
        crate::env::remove_var("JCODE_HOME");
    }
    if let Some(prev_subscription) = prev_subscription {
        crate::env::set_var(
            crate::subscription_catalog::JCODE_SUBSCRIPTION_ACTIVE_ENV,
            prev_subscription,
        );
    } else {
        crate::env::remove_var(crate::subscription_catalog::JCODE_SUBSCRIPTION_ACTIVE_ENV);
    }
    for (key, value) in saved_profile_env {
        if let Some(value) = value {
            crate::env::set_var(key, value);
        } else {
            crate::env::remove_var(key);
        }
    }
    crate::subscription_catalog::clear_runtime_env();
    result
}

fn enter_test_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime")
}

fn with_env_var<T>(key: &str, value: &str, f: impl FnOnce() -> T) -> T {
    let prev = std::env::var_os(key);
    crate::env::set_var(key, value);
    let result = f();
    if let Some(prev) = prev {
        crate::env::set_var(key, prev);
    } else {
        crate::env::remove_var(key);
    }
    result
}

fn save_test_openai_compatible_login_config(default_model: &str) {
    let env_file = crate::provider_catalog::OPENAI_COMPAT_PROFILE.env_file;
    crate::provider_catalog::save_env_value_to_env_file(
        "JCODE_OPENAI_COMPAT_API_BASE",
        env_file,
        Some("https://example-openai-compatible.test/v1"),
    )
    .expect("save api base");
    crate::provider_catalog::save_env_value_to_env_file(
        "OPENAI_COMPAT_API_KEY",
        env_file,
        Some("sk-test-openai-compatible"),
    )
    .expect("save api key");
    crate::provider_catalog::save_env_value_to_env_file(
        "JCODE_OPENAI_COMPAT_DEFAULT_MODEL",
        env_file,
        Some(default_model),
    )
    .expect("save default model");
}

fn save_test_openrouter_model_cache(namespace: &str, source_api_base: &str, model_ids: &[&str]) {
    let jcode_home = std::env::var_os("JCODE_HOME").expect("test JCODE_HOME should be set");
    let cache_dir = std::path::PathBuf::from(jcode_home).join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create model cache dir");
    let cache = jcode_provider_openrouter::DiskCache {
        cached_at: jcode_provider_openrouter::current_unix_secs().expect("current unix time"),
        source_api_base: Some(source_api_base.to_string()),
        models: model_ids
            .iter()
            .map(|id| jcode_provider_openrouter::ModelInfo {
                id: (*id).to_string(),
                name: String::new(),
                context_length: None,
                pricing: jcode_provider_openrouter::ModelPricing::default(),
                created: None,
            })
            .collect(),
    };
    let path = cache_dir.join(format!("{namespace}_models.json"));
    std::fs::write(
        path,
        serde_json::to_string(&cache).expect("serialize model cache"),
    )
    .expect("write model cache");
}

fn clear_openai_compatible_runtime_env() {
    for key in [
        "JCODE_OPENAI_COMPAT_API_BASE",
        "JCODE_OPENAI_COMPAT_API_KEY_NAME",
        "JCODE_OPENAI_COMPAT_ENV_FILE",
        "JCODE_OPENAI_COMPAT_DEFAULT_MODEL",
        "JCODE_OPENAI_COMPAT_LOCAL_ENABLED",
        "OPENAI_COMPAT_API_KEY",
        "JCODE_OPENROUTER_CACHE_NAMESPACE",
    ] {
        crate::env::remove_var(key);
    }
}

fn assert_openai_compatible_route_available(provider: &MultiProvider, model: &str) {
    let routes = provider.model_routes();
    assert!(
        routes.iter().any(|route| {
            route.provider == "OpenAI-compatible"
                && matches!(
                    route.api_method.as_str(),
                    "openai-compatible" | "openai-compatible:openai-compatible"
                )
                && route.model == model
                && route.available
        }),
        "configured OpenAI-compatible model should be immediately visible after API-key setup; routes: {routes:?}"
    );
}

#[test]
fn openai_compatible_api_key_setup_makes_configured_model_route_available() {
    with_clean_provider_test_env(|| {
        save_test_openai_compatible_login_config("glm-test-login-flow");

        assert!(
            crate::provider_catalog::openai_compatible_profile_is_configured(
                crate::provider_catalog::OPENAI_COMPAT_PROFILE,
            )
        );

        let provider = MultiProvider::new();
        assert_openai_compatible_route_available(&provider, "glm-test-login-flow");

        provider
            .set_model_on_openai_compatible_profile(
                crate::provider_catalog::OPENAI_COMPAT_PROFILE,
                "glm-test-login-flow",
            )
            .expect("configured OpenAI-compatible model should select without requiring another provider login");

        assert_eq!(provider.model(), "glm-test-login-flow");
    });
}

#[test]
fn openai_compatible_api_key_setup_survives_process_restart_without_relogin() {
    with_clean_provider_test_env(|| {
        save_test_openai_compatible_login_config("restart-visible-model");

        // Simulate a fresh process: the login command wrote the config file, but
        // none of the runtime env vars from the login process remain populated.
        clear_openai_compatible_runtime_env();

        let resolved = crate::provider_catalog::resolve_openai_compatible_profile(
            crate::provider_catalog::OPENAI_COMPAT_PROFILE,
        );
        assert_eq!(
            resolved.api_base,
            "https://example-openai-compatible.test/v1"
        );
        assert_eq!(
            resolved.default_model.as_deref(),
            Some("restart-visible-model")
        );
        assert!(
            crate::provider_catalog::openai_compatible_profile_is_configured(
                crate::provider_catalog::OPENAI_COMPAT_PROFILE,
            )
        );

        let provider = MultiProvider::new();
        assert_openai_compatible_route_available(&provider, "restart-visible-model");
        provider
            .set_model_on_openai_compatible_profile(
                crate::provider_catalog::OPENAI_COMPAT_PROFILE,
                "restart-visible-model",
            )
            .expect("saved credentials should be selectable after a fresh process restart");
        assert_eq!(provider.model(), "restart-visible-model");
    });
}

#[test]
fn configured_openai_compatible_profile_routes_use_live_cache_when_not_active_provider() {
    with_clean_provider_test_env(|| {
        crate::provider_catalog::save_env_value_to_env_file(
            "OPENROUTER_API_KEY",
            "openrouter.env",
            Some("sk-test-openrouter"),
        )
        .expect("save openrouter key");
        crate::provider_catalog::save_env_value_to_env_file(
            "OPENCODE_API_KEY",
            "opencode.env",
            Some("oc-test-opencode"),
        )
        .expect("save opencode key");
        save_test_openrouter_model_cache(
            "opencode",
            "https://opencode.ai/zen/v1",
            &["kimi-k2.6", "zen-live-only-model"],
        );

        let provider = MultiProvider::new();
        let routes = provider.model_routes();
        let opencode_routes = routes
            .iter()
            .filter(|route| route.provider == "OpenCode Zen")
            .collect::<Vec<_>>();

        assert!(
            opencode_routes
                .iter()
                .any(|route| route.model == "zen-live-only-model"
                    && route.api_method == "openai-compatible:opencode"
                    && !route
                        .detail
                        .contains("fallback: static provider model list")),
            "non-active configured direct profile should expose its live /models cache, routes: {opencode_routes:?}"
        );
        assert!(
            !opencode_routes.iter().any(|route| route.model == "glm-4.7"),
            "static fallback models should drop out once a live profile catalog is available, routes: {opencode_routes:?}"
        );
    });
}

#[test]
fn named_responses_api_profile_is_listed_and_selectable() {
    with_clean_provider_test_env(|| {
        let config_path = crate::config::Config::path().expect("config path");
        std::fs::create_dir_all(config_path.parent().expect("config parent"))
            .expect("create config parent");
        std::fs::write(
            &config_path,
            r#"
            [providers.responses-gateway]
            type = "openai-responses-api"
            base_url = "http://localhost:8765/v1"
            auth = "none"
            default_model = "gpt-5.5"

            [[providers.responses-gateway.models]]
            id = "gpt-5.5"
            context_window = 400000
            "#,
        )
        .expect("write config");
        crate::config::Config::invalidate_cache();

        let provider = MultiProvider::new();
        let routes = provider.model_routes();
        assert!(
            routes.iter().any(|route| {
                route.model == "gpt-5.5"
                    && route.provider == "responses-gateway"
                    && route.api_method == "openai-responses-api:responses-gateway"
                    && route.available
            }),
            "registered Responses API provider should be visible in model picker routes: {routes:?}"
        );

        provider
            .set_model("responses-gateway:gpt-5.5")
            .expect("registered Responses API provider should be selectable");

        assert_eq!(
            provider.active_provider(),
            ActiveProvider::CustomOpenAiResponses
        );
        assert_eq!(provider.model(), "gpt-5.5");
        let active_route = provider
            .custom_openai_responses_provider()
            .map(|provider| provider.route_parts())
            .expect("active custom provider route");
        assert_eq!(active_route.1, "openai-responses-api:responses-gateway");

        crate::config::Config::invalidate_cache();
    });
}

#[test]
fn named_anthropic_messages_profile_is_listed_and_selectable() {
    with_clean_provider_test_env(|| {
        let config_path = crate::config::Config::path().expect("config path");
        std::fs::create_dir_all(config_path.parent().expect("config parent"))
            .expect("create config parent");
        std::fs::write(
            &config_path,
            r#"
            [providers.claude-gateway]
            type = "anthropic-messages-api"
            base_url = "http://localhost:8766/v1"
            auth = "none"
            default_model = "claude-sonnet-4-6"
            requires_api_key = false

            [[providers.claude-gateway.models]]
            id = "claude-sonnet-4-6"
            context_window = 200000
            "#,
        )
        .expect("write config");
        crate::config::Config::invalidate_cache();

        let provider = MultiProvider::new();
        let routes = provider.model_routes();
        assert!(
            routes.iter().any(|route| {
                route.model == "claude-sonnet-4-6"
                    && route.provider == "claude-gateway"
                    && route.api_method == "anthropic-messages-api:claude-gateway"
                    && route.available
            }),
            "registered Anthropic Messages provider should be visible in model picker routes: {routes:?}"
        );

        provider
            .set_model("claude-gateway:claude-sonnet-4-6")
            .expect("registered Anthropic Messages provider should be selectable");

        assert_eq!(
            provider.active_provider(),
            ActiveProvider::CustomAnthropicMessages
        );
        assert_eq!(provider.model(), "claude-sonnet-4-6");
        let active_route = provider
            .custom_anthropic_messages_provider()
            .map(|provider| provider.route_parts())
            .expect("active custom provider route");
        assert_eq!(active_route.1, "anthropic-messages-api:claude-gateway");
        assert_eq!(provider.context_window(), 200_000);

        crate::config::Config::invalidate_cache();
    });
}

#[test]
fn named_anthropic_messages_profile_uses_config_context_and_hides_openrouter_fallback() {
    with_clean_provider_test_env(|| {
        let config_path = crate::config::Config::path().expect("config path");
        std::fs::create_dir_all(config_path.parent().expect("config parent"))
            .expect("create config parent");
        std::fs::write(
            &config_path,
            r#"
            [provider]
            default_provider = "ccsa"
            default_model = "gemini-3.5-flash"

            [providers.ccsa]
            type = "anthropic-messages-api"
            base_url = "http://127.0.0.1:5000/v1"
            auth = "none"
            default_model = "claude-sonnet-4-6"
            requires_api_key = false

            [[providers.ccsa.models]]
            id = "claude-sonnet-4-6"
            context_window = 800000

            [[providers.ccsa.models]]
            id = "gemini-3.5-flash"
            context_window = 800000
            "#,
        )
        .expect("write config");
        crate::config::Config::invalidate_cache();

        crate::env::set_var("OPENROUTER_API_KEY", "test-openrouter-key");
        crate::env::set_var("JCODE_OPENROUTER_PROVIDER_FEATURES", "1");

        let provider = MultiProvider::new();

        assert_eq!(
            provider.active_provider(),
            ActiveProvider::CustomAnthropicMessages
        );
        assert_eq!(provider.name(), "ccsa");
        assert_eq!(provider.model(), "gemini-3.5-flash");
        assert_eq!(provider.context_window(), 800_000);
        assert_eq!(
            crate::provider::context_limit_for_model_with_provider(
                "gemini-3.5-flash",
                Some("ccsa")
            ),
            Some(800_000)
        );
        provider
            .set_model("gemini-3.5-flash")
            .expect("unqualified current-profile model should stay on ccsa");
        assert_eq!(
            provider.active_provider(),
            ActiveProvider::CustomAnthropicMessages
        );
        assert_eq!(provider.name(), "ccsa");
        assert_eq!(provider.model(), "gemini-3.5-flash");
        assert_eq!(provider.context_window(), 800_000);
        assert_eq!(
            provider.available_efforts(),
            vec!["none", "low", "medium", "high", "xhigh"]
        );
        provider
            .set_reasoning_effort("xhigh")
            .expect("ccsa Anthropic Messages provider should accept native effort");
        assert_eq!(provider.reasoning_effort().as_deref(), Some("xhigh"));

        // Regression guard for P0-B1: a model switch within the same named
        // profile must NOT silently drop the runtime reasoning effort the
        // user just configured. Before the snapshot/reapply fix in
        // set_model_on_named_provider_profile, the model picker rebuilt
        // CustomAnthropicMessagesProvider from NamedProviderConfig defaults
        // and effort fell back to None.
        provider
            .set_model("claude-sonnet-4-6")
            .expect("switch to sibling ccsa model should succeed");
        assert_eq!(provider.model(), "claude-sonnet-4-6");
        assert_eq!(
            provider.reasoning_effort().as_deref(),
            Some("xhigh"),
            "model switch within ccsa must preserve user-chosen reasoning effort"
        );

        let routes = provider.model_routes();
        assert!(
            routes.iter().any(|route| {
                route.model == "gemini-3.5-flash"
                    && route.provider == "ccsa"
                    && route.api_method == "anthropic-messages-api:ccsa"
                    && route.available
            }),
            "ccsa route should be present: {routes:?}"
        );
        assert!(
            !routes
                .iter()
                .any(|route| { route.api_method == "openrouter" }),
            "active ccsa picker must not leak OpenRouter fallback routes: {routes:?}"
        );

        crate::config::Config::invalidate_cache();
    });
}

#[test]
fn default_named_responses_profile_reapplies_config_over_stale_openrouter_env() {
    with_clean_provider_test_env(|| {
        let config_path = crate::config::Config::path().expect("config path");
        std::fs::create_dir_all(config_path.parent().expect("config parent"))
            .expect("create config parent");
        std::fs::write(
            &config_path,
            r#"
            [provider]
            default_provider = "ccs"
            default_model = "gpt-5.5"

            [providers.ccs]
            type = "openai-responses-api"
            base_url = "http://127.0.0.1:5000/v1"
            auth = "none"
            default_model = "gpt-5.5"
            requires_api_key = false

            [[providers.ccs.models]]
            id = "gpt-5.5"
            "#,
        )
        .expect("write config");
        crate::config::Config::invalidate_cache();

        crate::env::set_var("JCODE_NAMED_PROVIDER_PROFILE", "ccs");
        crate::env::set_var("JCODE_PROVIDER_PROFILE_ACTIVE", "1");
        crate::env::set_var("JCODE_PROVIDER_PROFILE_NAME", "ccs");
        crate::env::set_var("JCODE_OPENROUTER_ALLOW_NO_AUTH", "1");
        crate::env::set_var("JCODE_OPENROUTER_API_BASE", "https://openrouter.ai/api/v1");
        crate::env::set_var("JCODE_OPENROUTER_PROVIDER_FEATURES", "1");
        crate::env::remove_var("JCODE_OPENAI_COMPAT_PROTOCOL");

        let provider = MultiProvider::new();
        assert_eq!(provider.model(), "gpt-5.5");
        assert_eq!(provider.name(), "ccs");
        assert_eq!(
            std::env::var("JCODE_OPENROUTER_API_BASE").ok().as_deref(),
            Some("http://127.0.0.1:5000/v1")
        );
        assert_eq!(
            std::env::var("JCODE_OPENAI_COMPAT_PROTOCOL")
                .ok()
                .as_deref(),
            Some("responses")
        );

        let routes = provider.model_routes();
        assert!(
            routes.iter().any(|route| {
                route.model == "gpt-5.5"
                    && route.provider == "ccs"
                    && route.api_method == "openai-responses-api:ccs"
                    && route.available
            }),
            "default named Responses profile should be exposed as a ccs route: {routes:?}"
        );
        assert!(
            !routes.iter().any(|route| {
                route.api_method == "openrouter"
                    && matches!(route.provider.as_str(), "OpenAI" | "Anthropic" | "auto")
            }),
            "ccs Responses profile must not leak OpenRouter fallback routes: {routes:?}"
        );

        let forked = provider.fork();
        let forked_routes = forked.model_routes();
        assert!(
            forked_routes.iter().any(|route| {
                route.model == "gpt-5.5"
                    && route.provider == "ccs"
                    && route.api_method == "openai-responses-api:ccs"
                    && route.available
            }),
            "forked remote/session provider should preserve the ccs Responses route: {forked_routes:?}"
        );
        assert!(
            !forked_routes.iter().any(|route| {
                route.api_method == "openrouter"
                    && matches!(route.provider.as_str(), "OpenAI" | "Anthropic" | "auto")
            }),
            "forked ccs provider must not become a generic OpenRouter provider: {forked_routes:?}"
        );

        crate::config::Config::invalidate_cache();
    });
}

#[test]
fn default_named_responses_profile_hides_stale_generic_and_unconfigured_builtin_routes() {
    with_clean_provider_test_env(|| {
        save_test_openai_compatible_login_config("gpt-5.5");
        let config_path = crate::config::Config::path().expect("config path");
        std::fs::create_dir_all(config_path.parent().expect("config parent"))
            .expect("create config parent");
        std::fs::write(
            &config_path,
            r#"
            [provider]
            default_provider = "ccs"
            default_model = "gpt-5.5"

            [providers.ccs]
            type = "openai-responses-api"
            base_url = "http://127.0.0.1:5000/v1"
            auth = "none"
            default_model = "gpt-5.5"
            requires_api_key = false

            [[providers.ccs.models]]
            id = "gpt-5.5"
            "#,
        )
        .expect("write config");
        crate::config::Config::invalidate_cache();

        let provider = MultiProvider::new();
        let routes = provider.model_routes();

        assert!(
            routes.iter().any(|route| {
                route.model == "gpt-5.5"
                    && route.provider == "ccs"
                    && route.api_method == "openai-responses-api:ccs"
                    && route.available
            }),
            "default named Responses profile should expose the selectable ccs route: {routes:?}"
        );
        assert!(
            !routes.iter().any(|route| {
                route.model == "gpt-5.5"
                    && route.provider == "OpenAI-compatible"
                    && route.api_method.starts_with("openai-compatible")
            }),
            "ccs should win over stale generic OpenAI-compatible gpt-5.5 routes: {routes:?}"
        );
        assert!(
            !routes.iter().any(|route| !route.available
                && matches!(route.provider.as_str(), "OpenAI" | "Anthropic")),
            "unconfigured built-in placeholders should not pollute a direct ccs picker: {routes:?}"
        );
        assert!(
            !routes.iter().any(|route| route.api_method == "openrouter"),
            "ccs Responses profile must not leak OpenRouter routes: {routes:?}"
        );

        crate::config::Config::invalidate_cache();
    });
}

#[test]
fn default_named_responses_profile_exposes_openai_native_controls() {
    with_clean_provider_test_env(|| {
        let config_path = crate::config::Config::path().expect("config path");
        std::fs::create_dir_all(config_path.parent().expect("config parent"))
            .expect("create config parent");
        std::fs::write(
            &config_path,
            r#"
            [provider]
            default_provider = "ccs"
            default_model = "gpt-5.5"
            openai_reasoning_effort = "low"
            openai_service_tier = "off"
            openai_native_compaction_threshold_tokens = 210000

            [providers.ccs]
            type = "openai-responses-api"
            base_url = "http://127.0.0.1:5000/v1"
            auth = "none"
            default_model = "gpt-5.5"
            requires_api_key = false
            # Opt back into the OpenAI server-managed native compaction so the
            # info-panel / picker control surface stays exercised. Without
            # this, the new per-profile default ("jcode") would hide the
            # native mode entirely, which is its own regression test below.
            compaction_strategy = "native_auto"

            [[providers.ccs.models]]
            id = "gpt-5.5"
            context_window = 400000
            "#,
        )
        .expect("write config");
        crate::config::Config::invalidate_cache();

        let provider = MultiProvider::new();
        assert_eq!(
            provider.active_provider(),
            ActiveProvider::CustomOpenAiResponses
        );
        assert_eq!(
            provider.available_efforts(),
            vec!["none", "low", "medium", "high", "xhigh"]
        );
        assert_eq!(provider.reasoning_effort().as_deref(), Some("low"));
        provider
            .set_reasoning_effort("xhigh")
            .expect("ccs Responses provider should accept native OpenAI effort");
        assert_eq!(provider.reasoning_effort().as_deref(), Some("xhigh"));

        assert_eq!(provider.available_service_tiers(), vec!["priority", "flex"]);
        assert_eq!(provider.service_tier(), None);
        provider
            .set_service_tier("fast")
            .expect("ccs Responses provider should accept native OpenAI fast mode");
        assert_eq!(provider.service_tier().as_deref(), Some("priority"));

        assert_eq!(provider.native_compaction_mode().as_deref(), Some("auto"));
        assert_eq!(provider.native_compaction_threshold_tokens(), Some(210_000));
        assert_eq!(provider.context_window(), 400_000);
        assert!(provider.supports_compaction());
        assert!(!provider.uses_jcode_compaction());

        crate::config::Config::invalidate_cache();
    });
}

#[test]
fn default_named_responses_profile_uses_jcode_compaction_when_strategy_unset() {
    // Regression guard for the new per-profile default: ccs profiles without
    // an explicit `compaction_strategy` field must take the jcode summarization
    // path. The info-panel / `/compact` picker must hide the native surface
    // entirely so users don't see (and try to use) a path the dispatcher will
    // not actually take.
    with_clean_provider_test_env(|| {
        let config_path = crate::config::Config::path().expect("config path");
        std::fs::create_dir_all(config_path.parent().expect("config parent"))
            .expect("create config parent");
        std::fs::write(
            &config_path,
            r#"
            [provider]
            default_provider = "ccs"
            default_model = "gpt-5.5"
            # Note: openai_native_compaction_mode is still "auto" by default at
            # the global layer. The profile-level default must override it to
            # "jcode" anyway -- that's the whole point of the new knob.

            [providers.ccs]
            type = "openai-responses-api"
            base_url = "http://127.0.0.1:5000/v1"
            auth = "none"
            default_model = "gpt-5.5"
            requires_api_key = false
            # compaction_strategy intentionally omitted -> must default to jcode.

            [[providers.ccs.models]]
            id = "gpt-5.5"
            context_window = 400000
            "#,
        )
        .expect("write config");
        crate::config::Config::invalidate_cache();

        let provider = MultiProvider::new();
        assert_eq!(
            provider.active_provider(),
            ActiveProvider::CustomOpenAiResponses
        );

        assert!(
            provider.uses_jcode_compaction(),
            "ccs default must take the jcode compaction path so the dispatcher summarizes \
             instead of expecting OpenAI's server to manage context"
        );
        assert_eq!(
            provider.native_compaction_mode(),
            None,
            "ccs default must NOT advertise a native mode in the info panel / picker"
        );
        assert_eq!(
            provider.native_compaction_threshold_tokens(),
            None,
            "ccs default must NOT advertise a native threshold"
        );
        assert!(
            provider.supports_compaction(),
            "ccs still supports compaction overall (just via the jcode path)"
        );

        crate::config::Config::invalidate_cache();
    });
}

fn test_multi_provider_with_cursor() -> MultiProvider {
    MultiProvider {
        claude: RwLock::new(None),
        anthropic: RwLock::new(None),
        openai: RwLock::new(None),
        copilot_api: RwLock::new(None),
        antigravity: RwLock::new(None),
        gemini: RwLock::new(None),
        cursor: RwLock::new(Some(Arc::new(cursor::CursorCliProvider::new()))),
        bedrock: RwLock::new(None),
        openrouter: RwLock::new(None),
        custom_openai_responses: RwLock::new(None),
        custom_anthropic_messages: RwLock::new(None),
        active: RwLock::new(ActiveProvider::Cursor),
        use_claude_cli: false,
        startup_notices: RwLock::new(Vec::new()),
        forced_provider: None,
    }
}

include!("tests/auth_refresh.rs");
include!("tests/model_resolution.rs");
include!("tests/fallback_failover.rs");
include!("tests/catalog_subscription.rs");
