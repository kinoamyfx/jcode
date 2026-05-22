pub use jcode_core::util::*;

/// Read an HTTP error body without hiding failures behind an empty string.
///
/// This is useful after a non-success status when the response is about to be
/// converted into an error. If reading the body itself fails, the returned text
/// preserves that failure so callers can include it in their error message.
pub async fn http_error_body(response: reqwest::Response, context: &str) -> String {
    match response.text().await {
        Ok(body) => summarize_provider_error_message(&body),
        Err(err) => format!("<failed to read {context} response body: {err}>"),
    }
}

/// Convert noisy upstream provider error payloads into a bounded user-facing
/// summary. In particular, HTML gateway/challenge pages are summarized instead
/// of being rendered verbatim in the TUI.
pub fn summarize_provider_error_message(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "<empty response body>".to_string();
    }

    if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return summarize_json_error_value(&value)
            .unwrap_or_else(|| truncate_error_text(&value.to_string()));
    }

    summarize_error_text(trimmed)
}

fn summarize_json_error_value(value: &serde_json::Value) -> Option<String> {
    let error = value.get("error").unwrap_or(value);
    let message = error
        .get("message")
        .and_then(|value| value.as_str())
        .or_else(|| value.get("message").and_then(|value| value.as_str()))
        .or_else(|| find_first_string_field(value, "message"));
    let detail = message
        .map(summarize_error_text)
        .or_else(|| find_first_html_string(value).map(|html| summarize_html_error_page(html)))?;

    let mut labels = Vec::new();
    for key in ["type", "code"] {
        if let Some(label) = error
            .get(key)
            .and_then(|value| value.as_str())
            .map(str::trim)
            .filter(|value| !value.is_empty())
            && !detail
                .to_ascii_lowercase()
                .contains(&label.to_ascii_lowercase())
            && !labels
                .iter()
                .any(|existing: &&str| existing.eq_ignore_ascii_case(label))
        {
            labels.push(label);
        }
    }

    if labels.is_empty() {
        Some(detail)
    } else {
        Some(format!("{}: {}", labels.join("/"), detail))
    }
}

fn find_first_string_field<'a>(value: &'a serde_json::Value, field: &str) -> Option<&'a str> {
    match value {
        serde_json::Value::Object(map) => {
            if let Some(text) = map.get(field).and_then(|value| value.as_str()) {
                return Some(text);
            }
            map.values()
                .find_map(|value| find_first_string_field(value, field))
        }
        serde_json::Value::Array(values) => values
            .iter()
            .find_map(|value| find_first_string_field(value, field)),
        _ => None,
    }
}

fn find_first_html_string(value: &serde_json::Value) -> Option<&str> {
    match value {
        serde_json::Value::String(text) if looks_like_html(text) => Some(text),
        serde_json::Value::Object(map) => map.values().find_map(find_first_html_string),
        serde_json::Value::Array(values) => values.iter().find_map(find_first_html_string),
        _ => None,
    }
}

fn summarize_error_text(text: &str) -> String {
    if looks_like_html(text) {
        summarize_html_error_page(text)
    } else {
        truncate_error_text(text)
    }
}

fn looks_like_html(text: &str) -> bool {
    let trimmed = text.trim_start();
    let lower = trimmed.to_ascii_lowercase();
    lower.starts_with("<!doctype html")
        || lower.starts_with("<html")
        || lower.contains("</html>")
        || (lower.contains("<title") && lower.contains("</title>"))
        || (lower.contains("cloudflare") && lower.contains('<'))
}

fn summarize_html_error_page(html: &str) -> String {
    let title = extract_html_title(html)
        .map(|value| collapse_whitespace(&decode_html_entities(&strip_html_tags(&value))))
        .filter(|value| !value.is_empty());
    let text = collapse_whitespace(&decode_html_entities(&strip_html_tags(html)));
    let lower = text.to_ascii_lowercase();

    let mut details = Vec::new();
    if let Some(status) = infer_html_error_status(&lower, title.as_deref()) {
        details.push(status);
    } else if let Some(title) = title {
        details.push(format!("title: {}", truncate_error_text(&title)));
    }

    if let Some(host) = extract_probable_host(&text) {
        details.push(format!("host {}", host));
    }
    if let Some(ray_id) = extract_cloudflare_ray_id(&text) {
        details.push(format!("Ray ID {}", ray_id));
    }

    if details.is_empty() {
        "upstream returned HTML error page".to_string()
    } else {
        format!("upstream returned HTML error page ({})", details.join("; "))
    }
}

fn infer_html_error_status(lower_text: &str, title: Option<&str>) -> Option<String> {
    let cloudflare = lower_text.contains("cloudflare");
    let status = if lower_text.contains("502") && lower_text.contains("bad gateway") {
        Some("502 Bad Gateway")
    } else if lower_text.contains("503") && lower_text.contains("service unavailable") {
        Some("503 Service Unavailable")
    } else if lower_text.contains("504") && lower_text.contains("gateway timeout") {
        Some("504 Gateway Timeout")
    } else if lower_text.contains("500") && lower_text.contains("internal server error") {
        Some("500 Internal Server Error")
    } else if lower_text.contains("403") && lower_text.contains("forbidden") {
        Some("403 Forbidden")
    } else if lower_text.contains("404") && lower_text.contains("not found") {
        Some("404 Not Found")
    } else {
        title
    }?;

    if cloudflare && !status.to_ascii_lowercase().contains("cloudflare") {
        Some(format!("Cloudflare {}", status))
    } else {
        Some(status.to_string())
    }
}

fn extract_html_title(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let title_start = lower.find("<title")?;
    let after_open = html[title_start..].find('>')? + title_start + 1;
    let title_end = lower[after_open..].find("</title>")? + after_open;
    Some(html[after_open..title_end].to_string())
}

fn strip_html_tags(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    for ch in html.chars() {
        match ch {
            '<' => {
                in_tag = true;
                out.push(' ');
            }
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn decode_html_entities(text: &str) -> String {
    text.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn extract_probable_host(text: &str) -> Option<String> {
    let mut candidates =
        text.split(|ch: char| !(ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '_')));
    candidates.find_map(|candidate| {
        let candidate = candidate
            .trim_matches(|ch: char| matches!(ch, '.' | '-' | '_'))
            .to_ascii_lowercase();
        if candidate.contains('.')
            && !candidate.contains("cloudflare")
            && !candidate.contains("w3.org")
            && candidate
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-'))
            && candidate.split('.').all(|part| !part.is_empty())
        {
            Some(candidate)
        } else {
            None
        }
    })
}

fn extract_cloudflare_ray_id(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let ray_idx = lower.find("ray id")?;
    let after = &text[ray_idx + "ray id".len()..];
    let after = after.trim_start_matches(|ch: char| ch == ':' || ch.is_whitespace());
    let id: String = after
        .chars()
        .take_while(|ch| ch.is_ascii_alphanumeric())
        .collect();
    (!id.is_empty()).then_some(id)
}

fn truncate_error_text(text: &str) -> String {
    const MAX_ERROR_TEXT_BYTES: usize = 1200;
    let trimmed = text.trim();
    if trimmed.len() <= MAX_ERROR_TEXT_BYTES {
        return trimmed.to_string();
    }
    format!(
        "{}... (truncated, {} bytes total)",
        truncate_str(trimmed, MAX_ERROR_TEXT_BYTES),
        trimmed.len()
    )
}

/// Format an anyhow error including its full cause chain.
///
/// This preserves actionable upstream details such as HTTP status/body instead of
/// only showing the outermost context message.
pub fn format_error_chain(err: &anyhow::Error) -> String {
    let mut parts = Vec::new();
    for cause in err.chain() {
        let text = cause.to_string();
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }
        if parts.last().is_some_and(|prev: &String| prev == trimmed) {
            continue;
        }
        parts.push(trimmed.to_string());
    }

    match parts.len() {
        0 => "unknown error".to_string(),
        1 => parts.remove(0),
        _ => parts.join(": "),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_error_chain_includes_nested_causes() {
        let err =
            anyhow::anyhow!("HTTP 400: invalid argument").context("Gemini generateContent failed");
        assert_eq!(
            format_error_chain(&err),
            "Gemini generateContent failed: HTTP 400: invalid argument"
        );
    }

    #[test]
    fn test_format_error_chain_deduplicates_repeated_messages() {
        let err = anyhow::anyhow!("same").context("same");
        assert_eq!(format_error_chain(&err), "same");
    }

    #[test]
    fn test_summarize_provider_error_message_summarizes_json_wrapped_html() {
        let body = r#"{"error":{"message":"<!DOCTYPE html><html><head><title>Bad gateway</title></head><body><h1>Bad gateway</h1><p>Error code: 502</p><p>Ray ID: abc123</p><span>sub2api.funopc.dev</span><footer>cloudflare</footer></body></html>","type":"upstream_error"}}"#;
        let summary = summarize_provider_error_message(body);
        assert!(summary.contains("upstream_error"), "{summary}");
        assert!(
            summary.contains("upstream returned HTML error page"),
            "{summary}"
        );
        assert!(summary.contains("Cloudflare 502 Bad Gateway"), "{summary}");
        assert!(summary.contains("host sub2api.funopc.dev"), "{summary}");
        assert!(summary.contains("Ray ID abc123"), "{summary}");
        assert!(!summary.contains("<!DOCTYPE"), "{summary}");
        assert!(!summary.contains("<html"), "{summary}");
    }

    #[test]
    fn test_summarize_provider_error_message_preserves_json_error_message() {
        let body = r#"{"error":{"message":"model not found","type":"invalid_request_error","code":"model_not_found"}}"#;
        assert_eq!(
            summarize_provider_error_message(body),
            "invalid_request_error/model_not_found: model not found"
        );
    }
}
