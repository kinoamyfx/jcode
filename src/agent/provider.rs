use super::*;

impl Agent {
    pub fn set_premium_mode(&self, mode: crate::provider::copilot::PremiumMode) {
        self.provider.set_premium_mode(mode);
    }

    pub fn premium_mode(&self) -> crate::provider::copilot::PremiumMode {
        self.provider.premium_mode()
    }

    pub fn provider_fork(&self) -> Arc<dyn Provider> {
        self.provider.fork()
    }

    pub fn provider_handle(&self) -> Arc<dyn Provider> {
        Arc::clone(&self.provider)
    }

    pub fn available_models(&self) -> Vec<&'static str> {
        self.provider.available_models()
    }

    pub fn available_models_for_switching(&self) -> Vec<String> {
        self.provider.available_models_for_switching()
    }

    pub fn available_models_display(&self) -> Vec<String> {
        self.provider.available_models_display()
    }

    pub fn model_routes(&self) -> Vec<crate::provider::ModelRoute> {
        self.provider.model_routes()
    }

    pub fn registry(&self) -> Registry {
        self.registry.clone()
    }

    pub async fn compaction_mode(&self) -> crate::config::CompactionMode {
        self.registry.compaction().read().await.mode()
    }

    #[cfg(test)]
    pub(crate) fn compaction_for_tests(
        &self,
    ) -> Arc<tokio::sync::RwLock<crate::compaction::CompactionManager>> {
        self.registry.compaction()
    }

    pub async fn set_compaction_mode(&self, mode: crate::config::CompactionMode) -> Result<()> {
        let compaction = self.registry.compaction();
        let mut manager = compaction.write().await;
        manager.set_mode(mode);
        Ok(())
    }

    pub fn provider_messages(&mut self) -> Vec<Message> {
        self.session.messages_for_provider()
    }

    pub fn set_model(&mut self, model: &str) -> Result<()> {
        self.set_model_from_provider_state_event(
            model,
            crate::provider::ProviderModelSelectionSource::User,
        )
    }

    pub(crate) fn set_model_from_auth(&mut self, model: &str) -> Result<()> {
        self.set_model_from_provider_state_event(
            model,
            crate::provider::ProviderModelSelectionSource::Auth,
        )
    }

    fn set_model_from_provider_state_event(
        &mut self,
        model: &str,
        source: crate::provider::ProviderModelSelectionSource,
    ) -> Result<()> {
        crate::provider::set_model_with_auth_refresh(self.provider.as_ref(), model)?;
        let resolved_model = self.provider.model();
        self.session.model = Some(resolved_model.clone());
        self.session.provider_key = self.current_provider_key();
        let event = crate::provider::ProviderStateEvent::selected_model(source, resolved_model);
        self.provider_runtime_state.apply(event);
        self.sync_compaction_budget_from_provider();
        self.log_env_snapshot("set_model");
        Ok(())
    }

    pub(super) fn restore_model_from_session(&mut self) {
        let Some(model) = self.session.model.clone() else {
            self.session.model = Some(self.provider.model());
            return;
        };

        if model.trim().is_empty() {
            self.session.model = Some(self.provider.model());
            return;
        }

        if let Err(e) = self.restore_session_model(&model) {
            crate::logging::error(&format!(
                "Failed to restore session model '{}': {}",
                model, e
            ));
        }
    }

    fn restore_session_model(&mut self, model: &str) -> Result<()> {
        let candidates =
            session_model_restore_candidates(model, self.session.provider_key.as_deref());
        let mut errors = Vec::new();

        for candidate in candidates {
            match crate::provider::set_model_with_auth_refresh(
                self.provider.as_ref(),
                &candidate.model_spec,
            ) {
                Ok(()) => {
                    let resolved_model = self.provider.model();
                    self.session.model = Some(resolved_model.clone());
                    self.session.provider_key = candidate
                        .provider_key
                        .or_else(|| self.provider.session_provider_key());
                    let event = crate::provider::ProviderStateEvent::selected_model(
                        crate::provider::ProviderModelSelectionSource::Startup,
                        resolved_model,
                    );
                    self.provider_runtime_state.apply(event);
                    self.sync_compaction_budget_from_provider();
                    return Ok(());
                }
                Err(err) => errors.push(format!("{}: {}", candidate.model_spec, err)),
            }
        }

        Err(anyhow::anyhow!(
            "no restore candidate succeeded ({})",
            errors.join("; ")
        ))
    }

    pub(crate) fn provider_model_selection_generation(&self) -> u64 {
        self.provider_runtime_state.selection_generation()
    }

    pub(crate) fn user_selected_provider_model_after(&self, generation: u64) -> bool {
        self.provider_runtime_state.user_selected_after(generation)
    }

    pub fn restore_reasoning_effort_from_session(&mut self) {
        if let Some(effort) = self.session.reasoning_effort.clone() {
            if let Err(e) = self.provider.set_reasoning_effort(&effort) {
                crate::logging::error(&format!(
                    "Failed to restore session reasoning effort '{}': {}",
                    effort, e
                ));
            }
        } else {
            self.session.reasoning_effort = self.provider.reasoning_effort();
        }
    }

    pub fn set_reasoning_effort(&mut self, effort: &str) -> Result<Option<String>> {
        self.provider.set_reasoning_effort(effort)?;
        let current = self.provider.reasoning_effort();
        self.session.reasoning_effort = current.clone();
        self.log_env_snapshot("set_reasoning_effort");
        self.session.save()?;
        Ok(current)
    }

    pub fn subagent_model(&self) -> Option<String> {
        self.session.subagent_model.clone()
    }

    pub fn set_subagent_model(&mut self, model: Option<String>) -> Result<()> {
        self.session.subagent_model = model;
        self.log_env_snapshot("set_subagent_model");
        self.session.save()?;
        Ok(())
    }

    pub fn session_provider_key(&self) -> Option<String> {
        self.session.provider_key.clone()
    }

    pub fn current_provider_key(&self) -> Option<String> {
        self.provider.session_provider_key()
    }

    pub fn set_session_provider_key(&mut self, provider_key: Option<String>) {
        self.session.provider_key = provider_key;
    }

    pub fn rename_session_title(&mut self, title: Option<String>) -> Result<String> {
        self.session.rename_title(title);
        self.log_env_snapshot("rename_session");
        self.session.save()?;
        Ok(self.session.display_title_or_name().to_string())
    }

    pub fn autoreview_enabled(&self) -> Option<bool> {
        self.session.autoreview_enabled
    }

    pub fn set_autoreview_enabled(&mut self, enabled: bool) -> Result<()> {
        self.session.autoreview_enabled = Some(enabled);
        self.log_env_snapshot("set_autoreview_enabled");
        self.session.save()?;
        Ok(())
    }

    pub fn autojudge_enabled(&self) -> Option<bool> {
        self.session.autojudge_enabled
    }

    pub fn set_autojudge_enabled(&mut self, enabled: bool) -> Result<()> {
        self.session.autojudge_enabled = Some(enabled);
        self.log_env_snapshot("set_autojudge_enabled");
        self.session.save()?;
        Ok(())
    }

    /// Set the working directory for this session
    pub fn set_working_dir(&mut self, dir: &str) {
        if self.session.working_dir.as_deref() == Some(dir) {
            return;
        }
        self.session.working_dir = Some(dir.to_string());
        self.session.refresh_initial_session_context_message();
        self.log_env_snapshot("working_dir");
    }

    /// Get the working directory for this session
    pub fn working_dir(&self) -> Option<&str> {
        self.session.working_dir.as_deref()
    }

    /// Get the stored messages (for transcript export)
    pub fn messages(&self) -> &[StoredMessage] {
        &self.session.messages
    }
}

#[derive(Debug, Clone)]
struct SessionModelRestoreCandidate {
    model_spec: String,
    provider_key: Option<String>,
}

fn session_model_restore_candidates(
    model: &str,
    session_provider_key: Option<&str>,
) -> Vec<SessionModelRestoreCandidate> {
    let model = model.trim();
    if model.is_empty() {
        return Vec::new();
    }

    let cfg = crate::config::config();
    if model_has_explicit_restore_provider(model, &cfg) {
        return vec![SessionModelRestoreCandidate {
            model_spec: model.to_string(),
            provider_key: session_provider_key
                .and_then(normalize_restore_provider_key)
                .map(ToOwned::to_owned),
        }];
    }

    let mut candidates = Vec::new();
    let session_provider_key = session_provider_key.and_then(normalize_restore_provider_key);
    let default_provider_key = cfg
        .provider
        .default_provider
        .as_deref()
        .and_then(normalize_restore_provider_key);
    let default_candidate =
        default_provider_key.and_then(|key| provider_scoped_restore_candidate(key, model, &cfg));

    let session_key_is_ambiguous_openrouter = session_provider_key
        .map(|key| key.eq_ignore_ascii_case("openrouter"))
        .unwrap_or(false);
    let default_supports_model = default_provider_key
        .map(|key| config_provider_key_supports_model(key, model, &cfg))
        .unwrap_or(false);
    let default_candidate = if default_supports_model {
        default_candidate
    } else {
        None
    };
    let prefer_config_default_first = default_supports_model
        && (session_provider_key.is_none()
            || (session_key_is_ambiguous_openrouter
                && default_provider_key
                    .map(|key| config_provider_key_is_direct_openai_compatible(key, &cfg))
                    .unwrap_or(false)));

    if prefer_config_default_first && let Some(candidate) = default_candidate.clone() {
        push_restore_candidate(&mut candidates, candidate);
    }

    if let Some(candidate) =
        session_provider_key.and_then(|key| provider_scoped_restore_candidate(key, model, &cfg))
    {
        push_restore_candidate(&mut candidates, candidate);
    }

    if !prefer_config_default_first && let Some(candidate) = default_candidate {
        push_restore_candidate(&mut candidates, candidate);
    }

    push_restore_candidate(
        &mut candidates,
        SessionModelRestoreCandidate {
            model_spec: model.to_string(),
            provider_key: None,
        },
    );

    candidates
}

fn push_restore_candidate(
    candidates: &mut Vec<SessionModelRestoreCandidate>,
    candidate: SessionModelRestoreCandidate,
) {
    if !candidates
        .iter()
        .any(|existing| existing.model_spec == candidate.model_spec)
    {
        candidates.push(candidate);
    }
}

fn normalize_restore_provider_key(value: &str) -> Option<&str> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

fn model_has_explicit_restore_provider(model: &str, cfg: &crate::config::Config) -> bool {
    if crate::provider::explicit_model_provider_prefix(model).is_some() {
        return true;
    }

    let Some((prefix, rest)) = model.split_once(':') else {
        return false;
    };
    if rest.trim().is_empty() {
        return false;
    }

    find_named_provider_key(cfg, prefix).is_some()
        || crate::provider_catalog::openai_compatible_profile_by_id(prefix).is_some()
}

fn provider_scoped_restore_candidate(
    provider_key: &str,
    model: &str,
    cfg: &crate::config::Config,
) -> Option<SessionModelRestoreCandidate> {
    if let Some(named_key) = find_named_provider_key(cfg, provider_key) {
        return Some(SessionModelRestoreCandidate {
            model_spec: format!("{}:{}", named_key, model),
            provider_key: Some(named_key),
        });
    }

    let normalized = provider_key.trim().to_ascii_lowercase();
    if crate::provider_catalog::openai_compatible_profile_by_id(&normalized).is_some()
        || crate::provider::provider_from_model_key(&normalized).is_some()
    {
        return Some(SessionModelRestoreCandidate {
            model_spec: format!("{}:{}", normalized, model),
            provider_key: Some(normalized),
        });
    }

    None
}

fn find_named_provider_key(cfg: &crate::config::Config, provider_key: &str) -> Option<String> {
    let trimmed = provider_key.trim();
    if cfg.providers.contains_key(trimmed) {
        return Some(trimmed.to_string());
    }

    cfg.providers
        .keys()
        .find(|key| key.eq_ignore_ascii_case(trimmed))
        .cloned()
}

fn config_provider_key_is_direct_openai_compatible(
    provider_key: &str,
    cfg: &crate::config::Config,
) -> bool {
    if let Some(named_key) = find_named_provider_key(cfg, provider_key)
        && let Some(profile) = cfg.providers.get(&named_key)
    {
        return matches!(
            profile.provider_type,
            crate::config::NamedProviderType::OpenAiCompatible
                | crate::config::NamedProviderType::OpenAiResponsesApi
                | crate::config::NamedProviderType::AnthropicMessagesApi
        );
    }

    crate::provider_catalog::openai_compatible_profile_by_id(provider_key).is_some()
}

fn config_provider_key_supports_model(
    provider_key: &str,
    model: &str,
    cfg: &crate::config::Config,
) -> bool {
    let model = model.trim();
    if let Some(named_key) = find_named_provider_key(cfg, provider_key)
        && let Some(profile) = cfg.providers.get(&named_key)
    {
        let default_matches = profile
            .default_model
            .as_deref()
            .map(str::trim)
            .is_some_and(|default| default == model);
        let listed = profile
            .models
            .iter()
            .any(|candidate| candidate.id.trim() == model);
        return default_matches
            || listed
            || (profile.default_model.is_none() && profile.models.is_empty());
    }

    cfg.provider
        .default_model
        .as_deref()
        .map(str::trim)
        .map(|default| default == model)
        .unwrap_or(true)
}
