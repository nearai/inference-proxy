use std::env;
use tracing::warn;

const DEFAULT_GEMMA4_ALLOWED_MEDIA_DOMAIN: &str = "prod-files-secure.s3.us-west-2.amazonaws.com";
/// Default `OHTTP_MAX_INFLIGHT`: high enough not to refuse normal relay
/// traffic, while still bounding it.
pub const DEFAULT_OHTTP_MAX_INFLIGHT: usize = 128;
/// Default minimum E2EE protocol version accepted (`VLLM_PROXY_MIN_E2EE_VERSION`).
pub const DEFAULT_MIN_E2EE_VERSION: u8 = 1;
/// Allowed hostnames for `WEB_CONTEXT_SEARCH_URL` in production mode.
pub const ALLOWED_WEB_CONTEXT_SEARCH_HOSTS: &[&str] = &["api.search.brave.com"];

/// Validate `WEB_CONTEXT_SEARCH_URL`.
///
/// Production (`dev_mode == false`) requires `https://` on an allowlisted host
/// with default port and no userinfo, so unmeasured runtime configuration cannot
/// redirect server-side search traffic to an arbitrary endpoint.
/// In `dev_mode == true`, loopback `http`/`https` URLs are also accepted for
/// local development and integration tests.
pub fn validate_web_context_search_url(raw: &str, dev_mode: bool) -> anyhow::Result<()> {
    let parsed = url::Url::parse(raw.trim())
        .map_err(|_| anyhow::anyhow!("WEB_CONTEXT_SEARCH_URL must be a valid URL"))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        anyhow::bail!("WEB_CONTEXT_SEARCH_URL must not contain userinfo");
    }
    let host_allowlisted = matches!(
        parsed.host(),
        Some(url::Host::Domain(domain))
            if ALLOWED_WEB_CONTEXT_SEARCH_HOSTS
                .iter()
                .any(|allowed| domain.eq_ignore_ascii_case(allowed))
    );
    let port_default_https = parsed.port().is_none() || parsed.port() == Some(443);
    if parsed.scheme() == "https" && host_allowlisted && port_default_https {
        return Ok(());
    }
    if dev_mode {
        let is_loopback = match parsed.host() {
            Some(url::Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
            Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
            Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
            None => false,
        };
        if matches!(parsed.scheme(), "http" | "https") && is_loopback {
            return Ok(());
        }
    }
    anyhow::bail!(
        "WEB_CONTEXT_SEARCH_URL must use https on an allowlisted host ({})",
        ALLOWED_WEB_CONTEXT_SEARCH_HOSTS.join(", ")
    );
}

fn env_or(name: &str, default: &str) -> String {
    env::var(name).unwrap_or_else(|_| default.to_string())
}

fn rate_limit_trusted_proxies() -> anyhow::Result<Vec<ipnet::IpNet>> {
    if env_bool("RATE_LIMIT_NO_TRUST_PROXY") {
        return Ok(Vec::new());
    }
    let value = env_or("RATE_LIMIT_TRUSTED_PROXIES", "");
    if value.trim().is_empty() {
        return Ok(Vec::new());
    }
    value
        .split(',')
        .map(|entry| {
            let entry = entry.trim();
            entry
                .parse::<ipnet::IpNet>()
                .or_else(|_| entry.parse::<std::net::IpAddr>().map(ipnet::IpNet::from))
                .map_err(|_| {
                    anyhow::anyhow!(
                        "RATE_LIMIT_TRUSTED_PROXIES requires comma-separated IP addresses or CIDRs"
                    )
                })
        })
        .collect()
}

fn env_int(name: &str, default: usize) -> usize {
    env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Parse an optional numeric variable, failing loudly on garbage (unlike
/// `env_int`, which silently falls back to the default).
fn env_parse<T>(name: &str, default: T) -> anyhow::Result<T>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    match env::var(name) {
        Ok(raw) if !raw.trim().is_empty() => raw
            .trim()
            .parse::<T>()
            .map_err(|e| anyhow::anyhow!("{name}: {e}")),
        _ => Ok(default),
    }
}

fn parse_bool(v: &str) -> bool {
    matches!(v.to_lowercase().as_str(), "1" | "true" | "yes")
}

/// `VLLM_PROXY_INLINE_MEDIA` (default off) and its limits.
fn media_inline_from_env() -> anyhow::Result<crate::media_inline::MediaInlineConfig> {
    let d = crate::media_inline::MediaInlineConfig::default();
    let secs = |name: &str, default: std::time::Duration| -> anyhow::Result<std::time::Duration> {
        let v: u64 = env_parse(name, default.as_secs())?;
        if v == 0 {
            anyhow::bail!("{name} must be > 0");
        }
        Ok(std::time::Duration::from_secs(v))
    };
    Ok(crate::media_inline::MediaInlineConfig {
        enabled: env_bool("VLLM_PROXY_INLINE_MEDIA"),
        timeout: secs("VLLM_PROXY_INLINE_MEDIA_TIMEOUT_SECS", d.timeout)?,
        request_deadline: secs("VLLM_PROXY_INLINE_MEDIA_DEADLINE_SECS", d.request_deadline)?,
        max_items: env_parse("VLLM_PROXY_INLINE_MEDIA_MAX_ITEMS", d.max_items)?,
        max_image_bytes: env_parse("VLLM_PROXY_INLINE_MEDIA_MAX_IMAGE_BYTES", d.max_image_bytes)?,
        max_audio_bytes: env_parse("VLLM_PROXY_INLINE_MEDIA_MAX_AUDIO_BYTES", d.max_audio_bytes)?,
        max_total_bytes: env_parse("VLLM_PROXY_INLINE_MEDIA_MAX_TOTAL_BYTES", d.max_total_bytes)?,
        max_image_pixels: env_parse(
            "VLLM_PROXY_INLINE_MEDIA_MAX_IMAGE_PIXELS",
            d.max_image_pixels,
        )?,
        max_redirects: env_parse("VLLM_PROXY_INLINE_MEDIA_MAX_REDIRECTS", d.max_redirects)?,
        max_concurrency: env_parse("VLLM_PROXY_INLINE_MEDIA_MAX_CONCURRENCY", d.max_concurrency)?,
        ..d
    })
}

/// `VLLM_PROXY_REQUEST_GUARD` (default on) and its limits; see `request_guard.rs`.
fn request_guard_from_env() -> anyhow::Result<crate::request_guard::RequestGuardConfig> {
    let d = crate::request_guard::RequestGuardConfig::default();
    let max_logit_bias_value: f64 =
        env_parse("VLLM_PROXY_MAX_LOGIT_BIAS_VALUE", d.max_logit_bias_value)?;
    if !max_logit_bias_value.is_finite() || max_logit_bias_value < 0.0 {
        anyhow::bail!("VLLM_PROXY_MAX_LOGIT_BIAS_VALUE must be a finite number >= 0");
    }
    Ok(crate::request_guard::RequestGuardConfig {
        enabled: env_bool_optional("VLLM_PROXY_REQUEST_GUARD").unwrap_or(d.enabled),
        max_top_logprobs: env_parse("VLLM_PROXY_MAX_TOP_LOGPROBS", d.max_top_logprobs)?,
        max_n: env_parse("VLLM_PROXY_MAX_N", d.max_n)?,
        max_logit_bias_entries: env_parse(
            "VLLM_PROXY_MAX_LOGIT_BIAS_ENTRIES",
            d.max_logit_bias_entries,
        )?,
        max_logit_bias_value,
        max_stop_sequences: env_parse("VLLM_PROXY_MAX_STOP_SEQUENCES", d.max_stop_sequences)?,
        max_stop_chars: env_parse("VLLM_PROXY_MAX_STOP_SEQUENCE_CHARS", d.max_stop_chars)?,
        max_stop_token_ids: env_parse("VLLM_PROXY_MAX_STOP_TOKEN_IDS", d.max_stop_token_ids)?,
        vocab_size: env_parse("VLLM_PROXY_VOCAB_SIZE", d.vocab_size)?,
        max_model_chars: env_parse("VLLM_PROXY_MAX_MODEL_NAME_CHARS", d.max_model_chars)?,
        max_content_part_uuid_chars: env_parse(
            "VLLM_PROXY_MAX_CONTENT_PART_UUID_CHARS",
            d.max_content_part_uuid_chars,
        )?,
        strip_content_part_uuids: env_bool_optional("VLLM_PROXY_STRIP_CONTENT_PART_UUIDS")
            .unwrap_or(d.strip_content_part_uuids),
        max_image_n: env_parse("VLLM_PROXY_MAX_IMAGE_N", d.max_image_n)?,
        max_image_side: env_parse("VLLM_PROXY_MAX_IMAGE_SIDE", d.max_image_side)?,
        max_image_steps: env_parse("VLLM_PROXY_MAX_IMAGE_STEPS", d.max_image_steps)?,
        regex: crate::structured_regex::RegexLimits {
            max_nested_product: env_parse(
                "VLLM_PROXY_MAX_REGEX_NESTED_PRODUCT",
                d.regex.max_nested_product,
            )?,
            max_star_repeat: env_parse(
                "VLLM_PROXY_MAX_REGEX_STAR_REPEAT",
                d.regex.max_star_repeat,
            )?,
            max_bound: env_parse("VLLM_PROXY_MAX_REGEX_BOUND", d.regex.max_bound)?,
            max_chars: env_parse("VLLM_PROXY_MAX_REGEX_CHARS", d.regex.max_chars)?,
        },
        allow_grammar: env_bool_optional("VLLM_PROXY_ALLOW_GRAMMAR").unwrap_or(d.allow_grammar),
        reject_local_media_urls: env_bool_optional("VLLM_PROXY_REJECT_LOCAL_MEDIA_URLS")
            .unwrap_or(d.reject_local_media_urls),
        // Unset = the default list; set (even empty) = exactly that list.
        stripped_fields: match env::var("VLLM_PROXY_STRIPPED_REQUEST_FIELDS") {
            Ok(raw) => crate::request_guard::parse_field_list(&raw),
            Err(_) => d.stripped_fields,
        },
    })
}

fn env_bool(name: &str) -> bool {
    env::var(name).map(|v| parse_bool(&v)).unwrap_or(false)
}

/// `VLLM_PROXY_PRIORITY_SIZE_TIERS`: unset or blank = off, malformed = startup error.
fn priority_size_tiers_from_env() -> anyhow::Result<Option<crate::priority::SizeTiers>> {
    const NAME: &str = "VLLM_PROXY_PRIORITY_SIZE_TIERS";
    match env::var(NAME) {
        Ok(raw) if !raw.trim().is_empty() => crate::priority::SizeTiers::parse(&raw)
            .map(Some)
            .map_err(|e| anyhow::anyhow!("{NAME}: {e}")),
        _ => Ok(None),
    }
}

fn env_bool_optional(name: &str) -> Option<bool> {
    env::var(name).ok().map(|v| parse_bool(&v))
}

/// What a setting of [`UNSUPPORTED_SETTINGS`] takes: it decides which values,
/// besides the ones every setting shares, leave it off ([`is_off`]).
#[derive(Clone, Copy)]
enum Kind {
    /// Text or a flag.
    Text,
    /// An integer: zero is off, however it is written (`00`).
    Int,
    /// A number: zero is off, however it is written (`0.0`).
    Number,
    /// A transport: `http` is off.
    Transport,
}

/// Settings the proxy does not support, by exact name. Ignoring one that is
/// switched on would silently run something else than what was configured, so
/// [`refuse_unsupported_settings`] fails startup instead.
const UNSUPPORTED_SETTINGS: [(&str, Kind); 44] = {
    use Kind::{Int, Number, Text, Transport};
    [
        ("VLLM_PROXY_MODEL_LIST_FILE", Text),
        ("VLLM_BACKEND_TOKEN", Text),
        ("VLLM_BACKEND_PRIORITY", Int),
        ("VLLM_PROXY_ADMISSION_MAX_INFLIGHT", Int),
        ("VLLM_PROXY_ADMISSION_START_INFLIGHT", Int),
        ("VLLM_PROXY_ADMISSION_RAMP_STEP", Int),
        ("VLLM_PROXY_ADMISSION_RAMP_INTERVAL_SECS", Int),
        ("VLLM_PROXY_ADMISSION_TTFT_P95_MAX_MS", Int),
        ("VLLM_PROXY_ADMISSION_BACKPRESSURE_SECS", Int),
        ("VLLM_PROXY_ADMISSION_QUEUE_SATURATED_AT", Int),
        ("VLLM_PROXY_ADMISSION_RETRY_AFTER_SECS", Int),
        ("VLLM_PROXY_ADMISSION_TIER_BORROWING", Text),
        ("VLLM_PROXY_ADMISSION_LONG_MAX_INFLIGHT_PER_HOST", Int),
        ("VLLM_PROXY_ADMISSION_LONG_RESERVED_INFLIGHT", Int),
        ("VLLM_BACKEND_LONG_CONTEXT_URLS", Text),
        ("VLLM_BACKEND_LONG_CONTEXT_PROBE_URLS", Text),
        ("VLLM_BACKEND_LONG_CONTEXT_ABOVE_TOKENS", Int),
        ("VLLM_BACKEND_TIER_STRICT", Text),
        ("VLLM_BACKEND_PROBE_URLS", Text),
        ("VLLM_BACKEND_PROBE_INTERVAL_SECS", Int),
        ("VLLM_BACKEND_AFFINITY_HOLD_AT_LIMIT", Text),
        ("VLLM_PROXY_SSE_KEEPALIVE_SECS", Int),
        ("VLLM_PROXY_STREAM_ERROR_PEEK_MS", Int),
        ("VLLM_PROXY_STREAM_COMMIT_MS", Int),
        ("VLLM_PROXY_FIRST_TOKEN_DEADLINE_MS", Int),
        ("VLLM_PROXY_FIRST_TOKEN_DEADLINE_PER_1K_TOKENS_MS", Int),
        ("VLLM_PROXY_FIRST_TOKEN_DEADLINE_MAX_MS", Int),
        ("VLLM_PROXY_MODELS_DOCUMENT_URL", Text),
        ("VLLM_PROXY_CAPACITY_REQUESTS_PER_MINUTE", Int),
        ("VLLM_PROXY_DISCOUNT_TO_USER", Number),
        ("VLLM_PROXY_REASONING_OFF_EFFORT", Text),
        ("VLLM_PROXY_USAGE_REPORT_TIMEOUT_SECS", Int),
        ("VLLM_PROXY_USAGE_REPORT_MAX_ATTEMPTS", Int),
        ("VLLM_PROXY_USAGE_REPORT_INITIAL_BACKOFF_MS", Int),
        ("VLLM_PROXY_USAGE_REPORT_DEADLINE_SECS", Int),
        ("VLLM_PROXY_USAGE_REPORT_MAX_IN_FLIGHT", Int),
        ("VLLM_PROXY_USAGE_REPORT_MAX_QUEUED", Int),
        ("VLLM_PROXY_USAGE_REPORT_SHUTDOWN_DRAIN_SECS", Int),
        ("VLLM_PROXY_USAGE_REPORT_TRANSPORT", Transport),
        ("VLLM_PROXY_USAGE_REPORT_SQS_URL", Text),
        ("VLLM_PROXY_USAGE_REPORT_SQS_REGION", Text),
        ("VLLM_PROXY_USAGE_REPORT_SQS_ENDPOINT", Text),
        ("VLLM_PROXY_USAGE_REPORT_ALLOW_INSECURE_ENDPOINTS", Text),
        ("VLLM_PROXY_AWS_CREDENTIALS_URL", Text),
    ]
};

/// Whether `value` leaves an unsupported setting of this kind off.
fn is_off(kind: Kind, value: &str) -> bool {
    let value = value.trim();
    value.is_empty()
        || ["0", "false", "no", "off"]
            .iter()
            .any(|off| value.eq_ignore_ascii_case(off))
        || match kind {
            Kind::Text => false,
            Kind::Int => value.parse::<u64>() == Ok(0),
            Kind::Number => value.parse::<f64>() == Ok(0.0),
            Kind::Transport => value == "http",
        }
}

/// Fail when a setting of [`UNSUPPORTED_SETTINGS`] is switched on. `lookup`
/// reads a variable. The value is never part of the error.
fn refuse_unsupported_settings(lookup: impl Fn(&str) -> Option<String>) -> anyhow::Result<()> {
    for (name, kind) in UNSUPPORTED_SETTINGS {
        if lookup(name).is_some_and(|value| !is_off(kind, &value)) {
            anyhow::bail!("{name} is not supported: unset it");
        }
    }
    Ok(())
}

fn is_gemma4_model_name(model_name: &str) -> bool {
    let name = model_name.to_ascii_lowercase();
    ["gemma-4", "gemma4"].iter().any(|needle| {
        name.match_indices(needle).any(|(idx, _)| {
            name[idx + needle.len()..]
                .chars()
                .next()
                .map(|c| !c.is_ascii_alphanumeric())
                .unwrap_or(true)
        })
    })
}

fn parse_allowed_media_domains(value: &str) -> Vec<String> {
    value
        .split(',')
        .filter_map(normalize_allowed_media_domain)
        .collect()
}

fn normalize_allowed_media_domain(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('.');
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(url) = reqwest::Url::parse(trimmed) {
        return url.host_str().map(normalize_host);
    }
    Some(normalize_host(trimmed))
}

fn normalize_host(host: &str) -> String {
    host.trim().trim_end_matches('.').to_ascii_lowercase()
}

#[derive(Debug, Clone)]
pub struct Config {
    pub model_name: String,
    /// Accepted admin tokens. Parsed from `TOKEN` (comma-separated) so multiple
    /// tokens can be active at once during a rotation.
    pub tokens: Vec<String>,
    /// One caller label per entry of `tokens`, in the same order, from
    /// `TOKEN_LABELS` (comma-separated). Empty when the variable is unset:
    /// every token is then `unlabeled`. See [`Config::config_token_caller`].
    pub token_labels: Vec<&'static str>,

    // Backend URLs
    pub vllm_base_url: String,
    pub chat_completions_url: String,
    pub completions_url: String,
    pub tokenize_url: String,
    pub metrics_url: String,
    pub models_url: String,
    pub images_url: String,
    pub images_edits_url: String,
    pub transcriptions_url: String,
    pub embeddings_url: String,
    pub rerank_url: String,
    pub score_url: String,

    // Connection pool
    pub max_keepalive: usize,
    /// How long to keep an idle HTTP connection in the pool before closing it.
    /// Must be shorter than the upstream's keepalive_timeout to avoid
    /// reusing connections the server has already closed (which surfaces as
    /// `error sending request for url ...` transport errors). 0 disables
    /// pooling entirely.
    pub pool_idle_timeout_secs: u64,

    // Request size limits
    pub max_request_size: usize,
    pub max_image_request_size: usize,
    pub max_audio_request_size: usize,

    // Pre-dispatch image validation (reject unfetchable/non-image inputs before
    // they reach the engine — nearai/infra#159, #172). Env vars:
    //   VLLM_PROXY_IMAGE_VALIDATION_DISABLED=1          disable (default: on)
    //   VLLM_PROXY_IMAGE_VALIDATION_TIMEOUT_SECS=5      per-fetch timeout
    //   VLLM_PROXY_IMAGE_VALIDATION_MAX_BYTES=8192      head bytes read to sniff
    //   VLLM_PROXY_IMAGE_VALIDATION_MAX_CONCURRENCY=8   global concurrent fetches
    //   VLLM_PROXY_IMAGE_VALIDATION_ALLOW_PRIVATE_HOSTS=1  permit private/loopback
    //       image hosts (tests / trusted internal deployments; default: off)
    //   VLLM_PROXY_IMAGE_VALIDATION_ALLOWED_DOMAINS=example.com,cdn.example.com
    //       exact remote image_url host allowlist. If unset, falls back to
    //       VLLM_ALLOWED_MEDIA_DOMAINS when present so deployments can mirror
    //       vLLM's --allowed-media-domains policy. Gemma-4 defaults to the
    //       current vLLM default domain because its backend already enforces it.
    //   VLLM_PROXY_IMAGE_VALIDATION_REJECT_NON_RGB=0|1  force broad non-RGB
    //       rejection. By default Gemma-4 model names reject only observed
    //       one-channel crash inputs; broader RGBA/CMYK/palette rejection is
    //       opt-in until real-engine verification covers those classes.
    // NOTE: the validation fetcher bypasses system proxies (no_proxy) and uses
    // rustls/webpki-roots. Deployments whose outbound HTTP requires an egress
    // proxy (HTTPS_PROXY) or a custom CA that the engine trusts but rustls does
    // not should set _DISABLED=1 — otherwise remote-image requests 400 on a
    // connect/TLS error while the engine itself fetches fine.
    pub image_validation_enabled: bool,
    pub image_validation_timeout_secs: u64,
    pub image_validation_max_bytes: usize,
    pub image_validation_max_concurrency: usize,
    pub image_validation_allow_private_hosts: bool,
    pub image_validation_allowed_domains: Vec<String>,
    pub image_validation_reject_non_rgb_images: bool,
    pub image_validation_reject_single_channel_images: bool,
    /// Fetch remote `image_url` / `audio_url` in the proxy and forward `data:`
    /// URLs (`VLLM_PROXY_INLINE_MEDIA*`). The SSRF host rules and the domain
    /// allowlist are taken from image validation, see [`Config::media_inline`].
    pub media_inline: crate::media_inline::MediaInlineConfig,

    // Cache
    pub chat_cache_expiration_secs: u64,
    /// TTL for cached nonce-less attestation reports (seconds).
    pub attestation_cache_ttl_secs: u64,
    pub attestation_max_inflight: usize,

    // TLS certificate binding
    pub tls_cert_path: Option<String>,

    // Modes
    pub dev_mode: bool,
    pub gpu_no_hw_mode: bool,

    // Version
    pub git_rev: String,

    // Rate limiting
    pub rate_limit_per_second: u64,
    pub rate_limit_burst_size: u32,
    /// Peers allowed to supply forwarding headers for the per-IP limiter.
    pub rate_limit_trusted_proxies: Vec<ipnet::IpNet>,

    // Timeouts
    pub timeout_secs: u64,
    /// Maximum idle time between upstream SSE chunks after the first
    /// generation-progress event. Zero disables the watchdog. This deliberately
    /// does not bound queueing, prefill, or metadata-only role events;
    /// `timeout_secs` remains the total reqwest request bound.
    pub stream_idle_timeout_secs: u64,
    pub timeout_tokenize_secs: u64,

    // Cloud API for sk- key validation
    pub cloud_api_url: Option<String>,
    /// Maximum attempts (initial + retries) for `POST /v1/check_api_key`.
    /// 1 disables retry. Retries are issued only on transport errors and 5xx.
    pub cloud_api_auth_max_attempts: usize,
    /// Initial backoff between auth retries; doubles each attempt with full jitter.
    pub cloud_api_auth_initial_backoff_ms: u64,
    /// Per-attempt timeout for `POST /v1/check_api_key`.
    pub cloud_api_auth_timeout_secs: u64,
    /// Shared service-token presented to cloud-api on the `/v1/internal/usage`
    /// path. Required for usage reporting: when set AND the auth response carried
    /// `organization_id + workspace_id + api_key_id`, the reporter posts to
    /// `/v1/internal/usage` with this token as `Bearer` and the subject identity
    /// in the body. When unset (or the auth response is missing identity fields),
    /// usage reporting is skipped — cloud-api removed the legacy `Bearer sk-…`
    /// `/v1/usage` endpoint, so there is no fallback.
    pub cloud_api_usage_token: Option<String>,

    // Compose-manager attestation (deployment actions attestation)
    pub compose_manager_url: Option<String>,

    // GPU evidence delegation (host-level NVML serialization)
    /// HTTP base URL of another inference-proxy on the same host that
    /// owns NVML evidence collection (e.g. `http://vllm-proxy-leader:8000`).
    /// When set, this proxy forwards GPU evidence requests to the
    /// delegate's `POST /internal/gpu_evidence` endpoint instead of
    /// calling NVML locally. The intent is to serialize NVML access
    /// across the *host*, not just within one process — multiple
    /// inference-proxy instances sharing the same physical GPUs were
    /// observed to race at the firmware level (see #107). When unset,
    /// the proxy collects evidence locally via the SDK or Python path.
    pub gpu_evidence_delegate_url: Option<String>,
    /// Per-attempt timeout for the delegate HTTP call. Default 30s —
    /// the delegate's own evidence collection plus its NVML wait
    /// dominates this; we want enough headroom to not surface as
    /// timeouts under contended load.
    pub gpu_evidence_delegate_timeout_secs: u64,

    // OpenAI Chat Compatibility Checks
    // Validates that hosted models (qwen, glm, etc.) send OpenAI-compliant responses:
    // - /v1/models API format
    // - /v1/chat/completions with tool_calls (streaming & non-streaming)
    // Only enable for models serving OpenAI-compatible chat API. Disable for:
    // - Image generation models (FLUX, etc.)
    // - Embedding models
    // - Reranker models
    // - Cohere or other non-OpenAI-compliant APIs
    pub openai_chat_compatibility_check_enabled: bool,
    pub startup_check_retries: usize,
    pub startup_check_retry_delay_secs: u64,
    pub startup_check_timeout_secs: u64,

    // Multi-backend support
    /// All backend base URLs (derived from VLLM_BACKEND_URLS or VLLM_BASE_URL).
    pub backend_urls: Vec<String>,
    /// Number of independent vLLM data-parallel engines behind this proxy.
    /// When set, append-only chat conversations are pinned to one rank so
    /// their turns reuse that engine's local prefix cache.
    pub vllm_data_parallel_size: Option<usize>,
    /// Pin append-only chat conversations to one backend of `backend_urls`
    /// so their turns reuse that engine's prefix cache instead of being
    /// re-prefilled on whichever backend has the fewest connections. Bounded
    /// by `backend_affinity_max_imbalance`; no effect with a single backend.
    pub backend_conversation_affinity: bool,
    /// Max extra in-flight requests the pinned backend may carry over the
    /// least-loaded healthy backend before a turn is rebalanced (and the
    /// conversation re-pinned) to the least-loaded backend.
    pub backend_affinity_max_imbalance: u32,
    /// Health check interval in seconds (only used when multiple backends).
    pub health_check_interval_secs: u64,
    /// Consecutive failures before marking a backend unhealthy.
    pub health_check_max_failures: u32,
    /// Health check timeout in seconds.
    pub health_check_timeout_secs: u64,

    // OHTTP Gateway (RFC 9458)
    pub ohttp_enabled: bool,
    /// Process-wide cap on `POST /ohttp` requests in flight
    /// (`OHTTP_MAX_INFLIGHT`, default 128; 0 = no cap). A slot is taken
    /// before reading the outer body and held until the relayed response is sent;
    /// past the cap the relay answers 429 with `Retry-After`. See
    /// `routes::ohttp::OhttpRelayLimit`.
    pub ohttp_max_inflight: usize,
    pub ohttp_buffer_budget: usize,
    pub ohttp_max_response_size: usize,
    /// Listen port for the proxy (used by OHTTP handler for loopback requests).
    pub listen_port: u16,
    /// Interface to bind (`LISTEN_ADDR`, default `0.0.0.0`).
    pub listen_addr: String,
    /// Path probed on each backend by the pool health checker and by
    /// `/healthz` (`VLLM_BACKEND_HEALTH_PATH`, default `/health`, the engine's
    /// lightweight route).
    pub backend_health_path: String,
    /// This proxy does not run inside a TEE (`NON_TEE_DEPLOYMENT=1`): no
    /// dstack guest agent, no hardware evidence, dev signing keys. Effects:
    /// `/healthz` skips the dstack probe, the attestation cache refresh is not
    /// started, and `/v1/attestation/report`, `/v1/signature/{id}` and
    /// `/internal/gpu_evidence` answer 404 so nothing unverifiable is
    /// advertised. Inference routes are unaffected.
    pub non_tee_deployment: bool,
    /// Rewrite the engine's queue-full rejection (HTTP 503 / SSE error event
    /// `"The request queue is full."`) to 429 (`VLLM_PROXY_MAP_QUEUE_FULL_TO_429`),
    /// for callers that treat 429 as back-pressure and 5xx as an outage. Off
    /// by default: cloud-api's peer fallback keys on the 503.
    pub map_queue_full_to_429: bool,
    /// The engine behind this proxy runs the *lowest* `priority` first
    /// (`VLLM_PROXY_PRIORITY_LOWER_FIRST`): vLLM's `--scheduling-policy
    /// priority`. The proxy then writes the negated value, so callers keep
    /// one meaning (higher = more important) on SGLang and vLLM alike. Off by
    /// default: SGLang runs the highest first.
    pub priority_lower_first: bool,
    /// Size-based priority bonus (`VLLM_PROXY_PRIORITY_SIZE_TIERS`, e.g.
    /// `16000:10,65536:5,*:0`). `None` (unset or empty) leaves `priority`
    /// exactly as the caller class set it; see `priority.rs`.
    pub priority_size_tiers: Option<crate::priority::SizeTiers>,
    /// Content part types and media modalities refused on forwarded JSON routes
    /// (`VLLM_PROXY_REJECTED_CONTENT_PART_TYPES`, e.g. `video_url,input_audio,file`).
    pub rejected_content_part_types: Vec<String>,
    /// POST route paths omitted from the router (`VLLM_PROXY_DISABLED_ROUTES`,
    /// e.g. `/v1/audio/transcriptions,/v1/images/edits`). Every entry must match
    /// a path in `routes::POST_ROUTES`; disabled paths return 404 before body
    /// buffering or dispatch (including inner OHTTP loopback requests).
    pub disabled_routes: Vec<String>,
    /// The engine-side LoRA adapter this process's `MODEL_NAME` is served by
    /// (`VLLM_PROXY_BACKEND_LORA`; unset or empty = none). SGLang picks an
    /// adapter from a `lora_path` field, not from the `model` id, so the proxy
    /// sets it on the chat, completions and embeddings bodies it forwards
    /// (`model_guard::apply_backend_lora`).
    /// Clients may never send one themselves (`guard_request_body`).
    pub backend_lora: Option<String>,
    /// A body `model` must be `MODEL_NAME` byte for byte (404
    /// `model_not_found`; 400 for a non-string), instead of being served
    /// whatever it says (`VLLM_PROXY_STRICT_REQUEST_MODEL`, default off).
    /// Required by `VLLM_PROXY_BACKEND_LORA`: SGLang resolves `base:adapter`
    /// in `model` to an adapter. LoRA selector keys are refused either way.
    pub strict_request_model: bool,
    /// Request field guard (`request_guard.rs`): bounds on sampling fields,
    /// `model` and content parts, and engine-internal fields stripped. On by
    /// default (`VLLM_PROXY_REQUEST_GUARD=0` turns it off).
    pub request_guard: crate::request_guard::RequestGuardConfig,
    /// Organizations whose cloud-api keys may use this deployment
    /// (`VLLM_PROXY_ALLOWED_ORG_IDS`, comma-separated organization ids). Empty
    /// = every valid key. Config-token callers are not affected.
    pub allowed_org_ids: Vec<String>,
    /// Retry a chat/completions request once on another healthy backend when
    /// the connection to the chosen one fails before anything was sent
    /// (`VLLM_BACKEND_CONNECT_FAILOVER`). HTTP errors, queue-full included,
    /// are never retried.
    pub backend_connect_failover: bool,
    /// Pool proxy: at most this many chat and text completions in flight per
    /// backend (`VLLM_BACKEND_MAX_INFLIGHT`, 0 = unbounded). A request that
    /// finds every healthy backend at the bound is refused with 429
    /// `overloaded` instead of being sent, so more load cannot slow every
    /// stream. Size it at the concurrency where the engine's per-token latency
    /// is still acceptable, and keep the engine's own `--max-num-seqs` at or
    /// above it.
    pub backend_max_inflight: Option<u32>,
    /// Replica state publishing (`REPLICA_STATE_*`), `None` when off or
    /// invalid (an invalid value is logged and disables only this feature).
    pub replica_state: Option<crate::replica_state::config::ReplicaStateConfig>,

    // Endpoint URL overrides (Some = explicitly set, bypasses backend pool)
    pub images_url_override: Option<String>,
    pub images_edits_url_override: Option<String>,
    pub transcriptions_url_override: Option<String>,
    pub rerank_url_override: Option<String>,
    pub score_url_override: Option<String>,

    /// `/v1/rerank` in-flight limits (`rerank_limit.rs`):
    /// `VLLM_PROXY_RERANK_MAX_INFLIGHT_PER_WORKSPACE` (default 2),
    /// `_DIRECT` (16, all Cloud API keys together) and `_TRUSTED` (16, all
    /// config tokens together). Each must be at least 1.
    pub rerank_limits: crate::rerank_limit::RerankLimits,

    /// Path to the dstack guest agent unix socket. Probed by `/healthz` so
    /// upstream load balancers can detach this instance when the socket is
    /// unreachable (otherwise `/v1/attestation/report` silently 500s while
    /// `/v1/models` still passes). Default: `/var/run/dstack.sock`.
    pub dstack_socket_path: String,

    // Agent loop (server-side web_context_search tool)
    /// Brave LLM Context API endpoint. When unset, requests advertising the
    /// `{"type":"web_context_search"}` tool are rejected with 400. All
    /// tool execution happens inside the CVM; the query is the only thing
    /// that egresses, going directly to Brave under TLS.
    pub web_context_search_url: Option<String>,
    /// Brave subscription token for the LLM Context endpoint. Sent as
    /// `X-Subscription-Token`. Required when `web_context_search_url` is set.
    pub web_context_search_api_key: Option<String>,
    /// Hard cap on tool-call iterations within a single chat completion.
    /// Once hit, the loop emits a synthetic terminator chunk and stops.
    pub agent_loop_max_iterations: u32,
    /// Per-tool-call timeout for the Brave HTTP request.
    pub web_context_search_timeout_secs: u64,
    /// Minimum E2EE protocol version accepted (`VLLM_PROXY_MIN_E2EE_VERSION`,
    /// 1..=4, default 1).
    pub min_e2ee_version: u8,
}

impl Config {
    pub fn from_env() -> anyhow::Result<Self> {
        // A value that is not valid UTF-8 is still set.
        refuse_unsupported_settings(|name| {
            env::var_os(name).map(|value| value.to_string_lossy().into_owned())
        })?;
        let model_name = env::var("MODEL_NAME")
            .map_err(|_| anyhow::anyhow!("MODEL_NAME environment variable is required"))?;
        let raw_tokens = env::var("TOKEN")
            .map_err(|_| anyhow::anyhow!("TOKEN environment variable is required"))?;
        let tokens: Vec<String> = raw_tokens
            .split(',')
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect();
        if tokens.is_empty() {
            anyhow::bail!("TOKEN must contain at least one non-empty token");
        }
        let token_labels = parse_token_labels(env::var("TOKEN_LABELS").ok().as_deref(), &tokens)?;

        let vllm_base_url = env_or("VLLM_BASE_URL", "http://localhost:8000");
        let base = vllm_base_url.trim_end_matches('/');

        // Multi-backend: VLLM_BACKEND_URLS takes precedence over VLLM_BASE_URL
        let backend_urls: Vec<String> = env::var("VLLM_BACKEND_URLS")
            .ok()
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.split(',')
                    .map(|u| u.trim().trim_end_matches('/').to_string())
                    .filter(|u| !u.is_empty())
                    .collect()
            })
            .unwrap_or_else(|| vec![vllm_base_url.clone()]);
        if backend_urls.is_empty() {
            anyhow::bail!("VLLM_BACKEND_URLS is set but contains no valid URLs");
        }

        let vllm_data_parallel_size = match env::var("VLLM_DATA_PARALLEL_SIZE") {
            Ok(raw) => {
                let value = raw.trim().parse::<usize>().map_err(|_| {
                    anyhow::anyhow!("VLLM_DATA_PARALLEL_SIZE must be a positive integer")
                })?;
                if value == 0 {
                    anyhow::bail!("VLLM_DATA_PARALLEL_SIZE must be a positive integer");
                }
                Some(value)
            }
            Err(env::VarError::NotPresent) => None,
            Err(env::VarError::NotUnicode(_)) => {
                anyhow::bail!("VLLM_DATA_PARALLEL_SIZE must be valid UTF-8")
            }
        };
        if vllm_data_parallel_size.is_some() && backend_urls.len() != 1 {
            anyhow::bail!(
                "VLLM_DATA_PARALLEL_SIZE requires exactly one vLLM backend; multiple VLLM_BACKEND_URLS have independent prefix caches"
            );
        }

        let backend_conversation_affinity = env_bool("VLLM_BACKEND_CONVERSATION_AFFINITY");
        if backend_conversation_affinity && vllm_data_parallel_size.is_some() {
            anyhow::bail!(
                "VLLM_BACKEND_CONVERSATION_AFFINITY and VLLM_DATA_PARALLEL_SIZE are mutually exclusive; data-parallel affinity already pins conversations inside the single backend"
            );
        }
        let backend_affinity_max_imbalance =
            u32::try_from(env_int("VLLM_BACKEND_AFFINITY_MAX_IMBALANCE", 8)).map_err(|_| {
                anyhow::anyhow!("VLLM_BACKEND_AFFINITY_MAX_IMBALANCE exceeds the u32 range")
            })?;

        // Track which endpoint URLs are explicitly overridden (should bypass pool)
        let images_url_override = env::var("VLLM_IMAGES_URL").ok().filter(|s| !s.is_empty());
        let images_edits_url_override = env::var("VLLM_IMAGES_EDITS_URL")
            .ok()
            .filter(|s| !s.is_empty());
        let transcriptions_url_override = env::var("VLLM_TRANSCRIPTIONS_URL")
            .ok()
            .filter(|s| !s.is_empty());
        let rerank_url_override = env::var("VLLM_RERANK_URL").ok().filter(|s| !s.is_empty());
        let score_url_override = env::var("VLLM_SCORE_URL").ok().filter(|s| !s.is_empty());

        let images_url = images_url_override
            .clone()
            .unwrap_or_else(|| format!("{base}/v1/images/generations"));
        let images_edits_url = images_edits_url_override
            .clone()
            .unwrap_or_else(|| format!("{base}/v1/images/edits"));
        let transcriptions_url = transcriptions_url_override
            .clone()
            .unwrap_or_else(|| format!("{base}/v1/audio/transcriptions"));
        let rerank_url = rerank_url_override
            .clone()
            .unwrap_or_else(|| format!("{base}/v1/rerank"));
        let score_url = score_url_override
            .clone()
            .unwrap_or_else(|| format!("{base}/v1/score"));

        let listen_port: u16 = env::var("LISTEN_PORT")
            .unwrap_or_else(|_| "8000".to_string())
            .parse()
            .map_err(|_| anyhow::anyhow!("LISTEN_PORT must be a valid port number"))?;
        let listen_addr = env_or("LISTEN_ADDR", "0.0.0.0");
        let listen_ip: std::net::IpAddr = listen_addr
            .parse()
            .map_err(|_| anyhow::anyhow!("LISTEN_ADDR must be an IP address"))?;
        // The OHTTP gateway re-dispatches decoded requests to 127.0.0.1 on
        // the listen port, so it needs a bind that loopback can reach.
        if env_bool("OHTTP_ENABLED") && !(listen_ip.is_unspecified() || listen_ip.is_loopback()) {
            anyhow::bail!(
                "OHTTP_ENABLED requires LISTEN_ADDR to be unspecified (0.0.0.0/::) or loopback"
            );
        }
        let backend_health_path = env_or("VLLM_BACKEND_HEALTH_PATH", "/health");
        if !backend_health_path.starts_with('/') {
            anyhow::bail!("VLLM_BACKEND_HEALTH_PATH must start with '/'");
        }
        let allowed_org_ids: Vec<String> = env::var("VLLM_PROXY_ALLOWED_ORG_IDS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let backend_lora = env::var("VLLM_PROXY_BACKEND_LORA")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let strict_request_model = env_bool("VLLM_PROXY_STRICT_REQUEST_MODEL");
        if backend_lora.is_some() && !strict_request_model {
            anyhow::bail!(
                "VLLM_PROXY_BACKEND_LORA requires VLLM_PROXY_STRICT_REQUEST_MODEL=1: without it a request `model` of `base:adapter` would select any adapter on the engine"
            );
        }
        let rejected_content_part_types = crate::content_policy::parse_rejected_types(
            &env::var("VLLM_PROXY_REJECTED_CONTENT_PART_TYPES").unwrap_or_default(),
        );
        let ohttp_enabled = env_bool("OHTTP_ENABLED");
        let disabled_routes =
            parse_disabled_routes(&env::var("VLLM_PROXY_DISABLED_ROUTES").unwrap_or_default())?;
        if ohttp_enabled
            && disabled_routes
                .iter()
                .any(|p| p == crate::routes::ROUTE_OHTTP_RELAY)
        {
            anyhow::bail!(
                "VLLM_PROXY_DISABLED_ROUTES cannot include {} while OHTTP_ENABLED is set; disable OHTTP_ENABLED instead",
                crate::routes::ROUTE_OHTTP_RELAY
            );
        }

        let git_rev = std::fs::read_to_string("/etc/.GIT_REV")
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "unknown".to_string());

        // Handle TLS certificate path with logging
        let tls_cert_path = env::var("TLS_CERT_PATH")
            .ok()
            .filter(|s| !s.is_empty())
            .and_then(|path| {
                if std::path::Path::new(&path).exists() {
                    Some(path)
                } else {
                    warn!(
                        error_kind = "tls_cert_missing",
                        "TLS_CERT_PATH is set but file does not exist"
                    );
                    None
                }
            });

        let cloud_api_url = env::var("CLOUD_API_URL")
            .ok()
            .filter(|s| !s.is_empty())
            .map(|s| s.trim_end_matches('/').to_string());

        let compose_manager_url = env::var("COMPOSE_MANAGER_URL")
            .ok()
            .filter(|s| !s.is_empty())
            .map(|s| s.trim_end_matches('/').to_string());

        let image_validation_reject_non_rgb_override =
            env_bool_optional("VLLM_PROXY_IMAGE_VALIDATION_REJECT_NON_RGB");
        let image_validation_reject_single_channel_images =
            image_validation_reject_non_rgb_override
                .unwrap_or_else(|| is_gemma4_model_name(&model_name));
        let image_validation_reject_non_rgb_images =
            image_validation_reject_non_rgb_override.unwrap_or(false);
        let image_validation_allowed_domains =
            env::var("VLLM_PROXY_IMAGE_VALIDATION_ALLOWED_DOMAINS")
                .ok()
                .map(|s| parse_allowed_media_domains(&s))
                .or_else(|| {
                    env::var("VLLM_ALLOWED_MEDIA_DOMAINS")
                        .ok()
                        .map(|s| parse_allowed_media_domains(&s))
                })
                .unwrap_or_else(|| {
                    if is_gemma4_model_name(&model_name) {
                        vec![DEFAULT_GEMMA4_ALLOWED_MEDIA_DOMAIN.to_string()]
                    } else {
                        Vec::new()
                    }
                });

        let backend_connect_failover = env_bool("VLLM_BACKEND_CONNECT_FAILOVER");
        let backend_max_inflight = match env_parse::<u32>("VLLM_BACKEND_MAX_INFLIGHT", 0)? {
            0 => None,
            bound => Some(bound),
        };

        let replica_state =
            match crate::replica_state::config::ReplicaStateConfig::from_lookup(|k| {
                env::var(k).ok()
            }) {
                Ok(rs) => rs,
                Err(e) => {
                    tracing::error!(
                        error = %e,
                        "Replica state publishing disabled: invalid REPLICA_STATE_* configuration"
                    );
                    None
                }
            };
        let config = Config {
            model_name,
            tokens,
            token_labels,
            vllm_base_url: vllm_base_url.clone(),
            chat_completions_url: format!("{base}/v1/chat/completions"),
            completions_url: format!("{base}/v1/completions"),
            tokenize_url: format!("{base}/tokenize"),
            metrics_url: format!("{base}/metrics"),
            models_url: format!("{base}/v1/models"),
            images_url,
            images_edits_url,
            transcriptions_url,
            embeddings_url: format!("{base}/v1/embeddings"),
            rerank_url,
            score_url,
            cloud_api_url,
            cloud_api_auth_max_attempts: env_int("CLOUD_API_AUTH_MAX_ATTEMPTS", 3),
            cloud_api_auth_initial_backoff_ms: env_int("CLOUD_API_AUTH_INITIAL_BACKOFF_MS", 100)
                as u64,
            cloud_api_auth_timeout_secs: env_int("CLOUD_API_AUTH_TIMEOUT_SECS", 5) as u64,
            cloud_api_usage_token: env::var("CLOUD_API_USAGE_TOKEN")
                .ok()
                .filter(|s| !s.is_empty()),
            compose_manager_url,
            gpu_evidence_delegate_url: env::var("GPU_EVIDENCE_DELEGATE_URL")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| s.trim_end_matches('/').to_string()),
            gpu_evidence_delegate_timeout_secs: env_int("GPU_EVIDENCE_DELEGATE_TIMEOUT_SECS", 30)
                as u64,
            tls_cert_path,
            max_keepalive: env_int("VLLM_PROXY_MAX_KEEPALIVE", 100),
            pool_idle_timeout_secs: env_int("VLLM_PROXY_POOL_IDLE_TIMEOUT_SECS", 60) as u64,
            max_request_size: env_int("VLLM_PROXY_MAX_REQUEST_SIZE", 10 * 1024 * 1024),
            max_image_request_size: env_int("VLLM_PROXY_MAX_IMAGE_REQUEST_SIZE", 50 * 1024 * 1024),
            max_audio_request_size: env_int("VLLM_PROXY_MAX_AUDIO_REQUEST_SIZE", 100 * 1024 * 1024),
            image_validation_enabled: !env_bool("VLLM_PROXY_IMAGE_VALIDATION_DISABLED"),
            image_validation_timeout_secs: env_int("VLLM_PROXY_IMAGE_VALIDATION_TIMEOUT_SECS", 5)
                as u64,
            image_validation_max_bytes: env_int("VLLM_PROXY_IMAGE_VALIDATION_MAX_BYTES", 8192),
            image_validation_max_concurrency: env_int(
                "VLLM_PROXY_IMAGE_VALIDATION_MAX_CONCURRENCY",
                8,
            ),
            image_validation_allow_private_hosts: env_bool(
                "VLLM_PROXY_IMAGE_VALIDATION_ALLOW_PRIVATE_HOSTS",
            ),
            image_validation_allowed_domains,
            image_validation_reject_non_rgb_images,
            image_validation_reject_single_channel_images,
            media_inline: media_inline_from_env()?,
            chat_cache_expiration_secs: env_int("CHAT_CACHE_EXPIRATION", 1200) as u64,
            attestation_cache_ttl_secs: env_int("ATTESTATION_CACHE_TTL", 300) as u64,
            attestation_max_inflight: env_parse(
                "ATTESTATION_MAX_INFLIGHT",
                crate::attestation::DEFAULT_ATTESTATION_MAX_INFLIGHT,
            )?,
            dev_mode: env_bool("DEV"),
            gpu_no_hw_mode: env_bool("GPU_NO_HW_MODE"),
            git_rev,
            rate_limit_per_second: env_int("RATE_LIMIT_PER_SECOND", 100) as u64,
            rate_limit_burst_size: env_int("RATE_LIMIT_BURST_SIZE", 200) as u32,
            rate_limit_trusted_proxies: rate_limit_trusted_proxies()?,
            timeout_secs: env_int("VLLM_PROXY_TIMEOUT_SECS", 3600) as u64,
            stream_idle_timeout_secs: env_int("VLLM_PROXY_STREAM_IDLE_TIMEOUT_SECS", 0) as u64,
            timeout_tokenize_secs: 10,
            openai_chat_compatibility_check_enabled: env_bool("OPENAI_CHAT_COMPATIBILITY_CHECK"),
            startup_check_retries: env_int("STARTUP_CHECK_RETRIES", 3),
            startup_check_retry_delay_secs: env_int("STARTUP_CHECK_RETRY_DELAY_SECS", 5) as u64,
            startup_check_timeout_secs: env_int("STARTUP_CHECK_TIMEOUT_SECS", 30) as u64,
            backend_urls,
            vllm_data_parallel_size,
            backend_conversation_affinity,
            backend_affinity_max_imbalance,
            health_check_interval_secs: env_int("HEALTH_CHECK_INTERVAL_SECS", 5) as u64,
            health_check_max_failures: env_int("HEALTH_CHECK_MAX_FAILURES", 3) as u32,
            health_check_timeout_secs: env_int("HEALTH_CHECK_TIMEOUT_SECS", 3) as u64,
            ohttp_enabled,
            ohttp_max_inflight: env_parse("OHTTP_MAX_INFLIGHT", DEFAULT_OHTTP_MAX_INFLIGHT)?,
            ohttp_buffer_budget: env_parse("OHTTP_BUFFER_BUDGET_BYTES", 256 * 1024 * 1024)?,
            ohttp_max_response_size: env_parse("OHTTP_MAX_RESPONSE_BYTES", 32 * 1024 * 1024)?,
            listen_port,
            listen_addr,
            backend_health_path,
            non_tee_deployment: env_bool("NON_TEE_DEPLOYMENT"),
            map_queue_full_to_429: env_bool("VLLM_PROXY_MAP_QUEUE_FULL_TO_429"),
            priority_lower_first: env_bool("VLLM_PROXY_PRIORITY_LOWER_FIRST"),
            priority_size_tiers: priority_size_tiers_from_env()?,
            rejected_content_part_types,
            disabled_routes,
            backend_lora,
            strict_request_model,
            request_guard: request_guard_from_env()?,
            allowed_org_ids,
            backend_connect_failover,
            backend_max_inflight,
            replica_state,
            images_url_override,
            images_edits_url_override,
            transcriptions_url_override,
            rerank_url_override,
            score_url_override,
            rerank_limits: crate::rerank_limit::RerankLimits {
                per_workspace: env_parse(
                    "VLLM_PROXY_RERANK_MAX_INFLIGHT_PER_WORKSPACE",
                    crate::rerank_limit::DEFAULT_MAX_IN_FLIGHT_PER_WORKSPACE,
                )?,
                direct: env_parse(
                    "VLLM_PROXY_RERANK_MAX_INFLIGHT_DIRECT",
                    crate::rerank_limit::DEFAULT_MAX_IN_FLIGHT_DIRECT,
                )?,
                trusted: env_parse(
                    "VLLM_PROXY_RERANK_MAX_INFLIGHT_TRUSTED",
                    crate::rerank_limit::DEFAULT_MAX_IN_FLIGHT_TRUSTED,
                )?,
            },
            dstack_socket_path: env_or("DSTACK_SOCKET_PATH", "/var/run/dstack.sock"),
            web_context_search_url: env::var("WEB_CONTEXT_SEARCH_URL")
                .ok()
                .filter(|s| !s.is_empty()),
            web_context_search_api_key: env::var("WEB_CONTEXT_SEARCH_API_KEY")
                .ok()
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    env::var("BRAVE_LLM_CONTEXT_API_KEY")
                        .ok()
                        .filter(|s| !s.is_empty())
                }),
            // `env_int` returns `usize`; on 64-bit hosts a user-supplied value
            // > u32::MAX would silently wrap. `try_from` surfaces it as a
            // config error instead so a typo can't become a tiny iteration cap.
            agent_loop_max_iterations: u32::try_from(env_int("AGENT_LOOP_MAX_ITERATIONS", 5))
                .map_err(|_| anyhow::anyhow!("AGENT_LOOP_MAX_ITERATIONS exceeds the u32 range"))?,
            web_context_search_timeout_secs: env_int("WEB_CONTEXT_SEARCH_TIMEOUT_SECS", 30) as u64,
            min_e2ee_version: env_parse("VLLM_PROXY_MIN_E2EE_VERSION", DEFAULT_MIN_E2EE_VERSION)?,
        };

        // Validate attestation cache TTL (TTL/2 is used as refresh interval, so TTL < 2 would cause a busy loop)
        if !(1..=tokio::sync::Semaphore::MAX_PERMITS).contains(&config.attestation_max_inflight) {
            anyhow::bail!(
                "ATTESTATION_MAX_INFLIGHT must be between 1 and {}",
                tokio::sync::Semaphore::MAX_PERMITS
            );
        }
        if config.attestation_cache_ttl_secs < 2 {
            anyhow::bail!(
                "ATTESTATION_CACHE_TTL must be at least 2 (got {})",
                config.attestation_cache_ttl_secs
            );
        }

        // A rerank limit of 0 would refuse every request of its pool.
        for (name, value) in [
            (
                "VLLM_PROXY_RERANK_MAX_INFLIGHT_PER_WORKSPACE",
                config.rerank_limits.per_workspace,
            ),
            (
                "VLLM_PROXY_RERANK_MAX_INFLIGHT_DIRECT",
                config.rerank_limits.direct,
            ),
            (
                "VLLM_PROXY_RERANK_MAX_INFLIGHT_TRUSTED",
                config.rerank_limits.trusted,
            ),
        ] {
            if value == 0 {
                anyhow::bail!("{name} must be at least 1");
            }
        }

        // Validate startup check configuration
        if config.startup_check_retries == 0 {
            anyhow::bail!("STARTUP_CHECK_RETRIES must be at least 1");
        }
        if config.startup_check_timeout_secs == 0 {
            anyhow::bail!("STARTUP_CHECK_TIMEOUT_SECS must be greater than 0");
        }

        if !matches!(config.min_e2ee_version, 1..=4) {
            anyhow::bail!(
                "VLLM_PROXY_MIN_E2EE_VERSION must be between 1 and 4 (got {})",
                config.min_e2ee_version
            );
        }

        // Agent loop: URL and key must both be set or both unset; iteration cap must be positive.
        if config.web_context_search_url.is_some() != config.web_context_search_api_key.is_some() {
            anyhow::bail!(
                "WEB_CONTEXT_SEARCH_URL and WEB_CONTEXT_SEARCH_API_KEY or BRAVE_LLM_CONTEXT_API_KEY must both be set or both unset"
            );
        }
        if let Some(ref url) = config.web_context_search_url {
            validate_web_context_search_url(url, config.dev_mode)?;
        }
        if config.agent_loop_max_iterations == 0 {
            anyhow::bail!("AGENT_LOOP_MAX_ITERATIONS must be at least 1");
        }
        if config.web_context_search_timeout_secs == 0 {
            anyhow::bail!("WEB_CONTEXT_SEARCH_TIMEOUT_SECS must be greater than 0");
        }

        Ok(config)
    }

    /// The caller label of the config token `token` presents, or `None` when it
    /// is not one of `tokens`. Every token is compared, so the time taken does
    /// not depend on which one matched.
    pub fn config_token_caller(&self, token: &str) -> Option<&'static str> {
        let mut matched = None;
        for (index, trusted) in self.tokens.iter().enumerate() {
            if crate::auth::token_eq(token, trusted) && matched.is_none() {
                matched = Some(index);
            }
        }
        matched.map(|index| {
            self.token_labels
                .get(index)
                .copied()
                .unwrap_or(crate::auth::CALLER_UNLABELED)
        })
    }

    /// Replica state publishing settings, `None` unless `REPLICA_STATE_REDIS_URL`
    /// is set to a valid configuration.
    pub fn replica_state(&self) -> Option<&crate::replica_state::config::ReplicaStateConfig> {
        self.replica_state.as_ref()
    }

    /// Media inlining policy with the SSRF host rules and the domain allowlist
    /// shared with image validation.
    pub fn media_inline(&self) -> crate::media_inline::MediaInlineConfig {
        crate::media_inline::MediaInlineConfig {
            allow_private_hosts: self.image_validation_allow_private_hosts,
            allowed_domains: self.image_validation_allowed_domains.clone(),
            ..self.media_inline.clone()
        }
    }

    /// Build the runtime config for pre-dispatch image validation.
    pub fn image_validation(&self) -> crate::image_validation::ImageValidationConfig {
        crate::image_validation::ImageValidationConfig {
            enabled: self.image_validation_enabled,
            timeout: std::time::Duration::from_secs(self.image_validation_timeout_secs),
            max_bytes: self.image_validation_max_bytes,
            max_concurrency: self.image_validation_max_concurrency,
            allow_private_hosts: self.image_validation_allow_private_hosts,
            allowed_domains: self.image_validation_allowed_domains.clone(),
            reject_non_rgb_images: self.image_validation_reject_non_rgb_images,
            reject_single_channel_images: self.image_validation_reject_single_channel_images,
        }
    }
}

/// Longest caller label `TOKEN_LABELS` accepts.
const MAX_TOKEN_LABEL_LEN: usize = 32;

/// Parse `TOKEN_LABELS`: one label per non-empty `TOKEN` entry, in order.
/// Unset or blank means no labels (every token is `unlabeled`), so a
/// deployment without the variable runs exactly as before. A label is
/// lowercase ASCII letters, digits, `-` and `_`, starts with a letter or
/// digit, is at most 32 bytes, is not one of the values the proxy uses for
/// other callers, and is never equal to a token. The labels are leaked once at
/// startup so request paths can carry them as `&'static str` metric labels.
fn parse_token_labels(raw: Option<&str>, tokens: &[String]) -> anyhow::Result<Vec<&'static str>> {
    let Some(raw) = raw.map(str::trim).filter(|raw| !raw.is_empty()) else {
        return Ok(Vec::new());
    };
    let labels: Vec<&str> = raw.split(',').map(str::trim).collect();
    if labels.len() != tokens.len() {
        anyhow::bail!(
            "TOKEN_LABELS has {} entries but TOKEN has {} tokens: give exactly one label per token, in the same order",
            labels.len(),
            tokens.len()
        );
    }
    labels
        .into_iter()
        .enumerate()
        .map(|(index, label)| {
            let well_formed = !label.is_empty()
                && label.len() <= MAX_TOKEN_LABEL_LEN
                && label
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
                && label
                    .bytes()
                    .next()
                    .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
            if !well_formed {
                anyhow::bail!(
                    "TOKEN_LABELS entry {} is not a valid label: use 1-{MAX_TOKEN_LABEL_LEN} lowercase letters, digits, '-' or '_'",
                    index + 1
                );
            }
            if tokens.iter().any(|token| token == label) {
                anyhow::bail!("TOKEN_LABELS entry {} must not be a token", index + 1);
            }
            if crate::auth::RESERVED_CALLERS.contains(&label) {
                anyhow::bail!(
                    "TOKEN_LABELS entry {} is a reserved caller value ({label})",
                    index + 1
                );
            }
            Ok(&*Box::leak(label.to_string().into_boxed_str()))
        })
        .collect()
}

fn parse_disabled_routes(raw: &str) -> anyhow::Result<Vec<String>> {
    let mut out = Vec::new();
    for entry in raw.split(',') {
        let path = entry.trim();
        if path.is_empty() {
            continue;
        }
        if !crate::routes::POST_ROUTES.iter().any(|r| r.path == path) {
            anyhow::bail!("VLLM_PROXY_DISABLED_ROUTES contains unknown POST route: {path}");
        }
        if !out.iter().any(|existing: &String| existing == path) {
            out.push(path.to_string());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    // Serialize env-modifying tests to avoid races
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_env_vars<F, R>(vars: &[(&str, &str)], f: F) -> R
    where
        F: FnOnce() -> R,
    {
        let _guard = ENV_LOCK.lock().unwrap();
        // Capture old values
        let old_values: Vec<(&str, Option<String>)> =
            vars.iter().map(|(k, _)| (*k, env::var(k).ok())).collect();
        // Set new values
        for (k, v) in vars {
            env::set_var(k, v);
        }
        let result = f();
        // Restore old values
        for (k, old) in &old_values {
            match old {
                Some(v) => env::set_var(k, v),
                None => env::remove_var(k),
            }
        }
        result
    }

    #[test]
    fn rate_limit_proxy_configuration() {
        let load = |peers, disabled| {
            with_env_vars(
                &[
                    ("RATE_LIMIT_TRUSTED_PROXIES", peers),
                    ("RATE_LIMIT_NO_TRUST_PROXY", disabled),
                ],
                rate_limit_trusted_proxies,
            )
        };
        assert!(load("", "0").unwrap().is_empty());
        assert_eq!(load("192.0.2.2, 2001:db8::/64", "0").unwrap().len(), 2);
        assert!(load("192.0.2.2", "1").unwrap().is_empty());
        assert!(load("invalid", "0").is_err());
    }

    #[test]
    fn test_ohttp_max_inflight_default_override_and_garbage() {
        let base = [("MODEL_NAME", "m"), ("TOKEN", "t")];
        let with = |value: &'static str| {
            let mut vars = base.to_vec();
            vars.push(("OHTTP_MAX_INFLIGHT", value));
            with_env_vars(&vars, Config::from_env)
        };
        // Empty = unset: the default cap.
        assert_eq!(
            with("").unwrap().ohttp_max_inflight,
            DEFAULT_OHTTP_MAX_INFLIGHT
        );
        assert_eq!(with("16").unwrap().ohttp_max_inflight, 16);
        // 0 turns the cap off.
        assert_eq!(with("0").unwrap().ohttp_max_inflight, 0);
        let err = with("lots").unwrap_err().to_string();
        assert!(err.contains("OHTTP_MAX_INFLIGHT"), "{err}");
    }

    #[test]
    fn attestation_max_inflight_configuration() {
        let load = |limit| {
            with_env_vars(
                &[
                    ("TOKEN", "t"),
                    ("MODEL_NAME", "m"),
                    ("ATTESTATION_MAX_INFLIGHT", limit),
                ],
                Config::from_env,
            )
        };
        assert_eq!(
            load("").unwrap().attestation_max_inflight,
            crate::attestation::DEFAULT_ATTESTATION_MAX_INFLIGHT
        );
        assert_eq!(load("2").unwrap().attestation_max_inflight, 2);
        for invalid in ["0", "invalid", &usize::MAX.to_string()] {
            assert!(load(invalid)
                .unwrap_err()
                .to_string()
                .contains("ATTESTATION_MAX_INFLIGHT"));
        }
    }

    #[test]
    fn test_rerank_limits_default_override_and_invalid() {
        let base = [("MODEL_NAME", "m"), ("TOKEN", "t")];
        let with = |extra: &[(&'static str, &'static str)]| {
            let mut vars = base.to_vec();
            vars.extend_from_slice(extra);
            with_env_vars(&vars, Config::from_env)
        };
        assert_eq!(
            with(&[]).unwrap().rerank_limits,
            crate::rerank_limit::RerankLimits::default()
        );
        let config = with(&[
            ("VLLM_PROXY_RERANK_MAX_INFLIGHT_PER_WORKSPACE", "4"),
            ("VLLM_PROXY_RERANK_MAX_INFLIGHT_DIRECT", "32"),
            ("VLLM_PROXY_RERANK_MAX_INFLIGHT_TRUSTED", "8"),
        ])
        .unwrap();
        assert_eq!(
            config.rerank_limits,
            crate::rerank_limit::RerankLimits {
                per_workspace: 4,
                direct: 32,
                trusted: 8,
            }
        );
        for name in [
            "VLLM_PROXY_RERANK_MAX_INFLIGHT_PER_WORKSPACE",
            "VLLM_PROXY_RERANK_MAX_INFLIGHT_DIRECT",
            "VLLM_PROXY_RERANK_MAX_INFLIGHT_TRUSTED",
        ] {
            let err = with(&[(name, "0")]).unwrap_err().to_string();
            assert!(err.contains(name));
            let err = with(&[(name, "many")]).unwrap_err().to_string();
            assert!(err.contains(name));
        }
    }

    #[test]
    fn test_backend_lora_requires_strict_request_model() {
        let base = [("MODEL_NAME", "m"), ("TOKEN", "t")];
        let with = |extra: &[(&'static str, &'static str)]| {
            let mut vars = base.to_vec();
            vars.extend_from_slice(extra);
            with_env_vars(&vars, Config::from_env)
        };
        let lora = ("VLLM_PROXY_BACKEND_LORA", "abliterated");
        let strict = ("VLLM_PROXY_STRICT_REQUEST_MODEL", "1");
        let off = ("VLLM_PROXY_STRICT_REQUEST_MODEL", "");
        let error = with(&[lora, off]).unwrap_err().to_string();
        assert!(error.contains("VLLM_PROXY_STRICT_REQUEST_MODEL"), "{error}");
        let config = with(&[lora, strict]).unwrap();
        assert_eq!(config.backend_lora.as_deref(), Some("abliterated"));
        assert!(config.strict_request_model);
        // Neither is on by default.
        let config = with(&[off]).unwrap();
        assert!(config.backend_lora.is_none() && !config.strict_request_model);
    }

    #[test]
    fn test_config_requires_model_name() {
        with_env_vars(&[("TOKEN", "test")], || {
            env::remove_var("MODEL_NAME");
            let result = Config::from_env();
            assert!(result.is_err());
            assert!(result.unwrap_err().to_string().contains("MODEL_NAME"));
        });
    }

    #[test]
    fn test_config_requires_token() {
        with_env_vars(&[("MODEL_NAME", "test")], || {
            env::remove_var("TOKEN");
            let result = Config::from_env();
            assert!(result.is_err());
            assert!(result.unwrap_err().to_string().contains("TOKEN"));
        });
    }

    #[test]
    fn test_config_rejects_empty_token() {
        with_env_vars(&[("MODEL_NAME", "test"), ("TOKEN", "")], || {
            let result = Config::from_env();
            assert!(result.is_err());
            assert!(result
                .unwrap_err()
                .to_string()
                .contains("at least one non-empty token"));
        });
    }

    #[test]
    fn test_config_rejects_token_list_of_only_empties() {
        with_env_vars(&[("MODEL_NAME", "test"), ("TOKEN", " , , ")], || {
            let result = Config::from_env();
            assert!(result.is_err());
            assert!(result
                .unwrap_err()
                .to_string()
                .contains("at least one non-empty token"));
        });
    }

    #[test]
    fn test_config_token_labels_default_to_unlabeled() {
        with_env_vars(&[("MODEL_NAME", "test"), ("TOKEN", "tok-a,tok-b")], || {
            env::remove_var("TOKEN_LABELS");
            let config = Config::from_env().unwrap();
            assert!(config.token_labels.is_empty());
            assert_eq!(config.config_token_caller("tok-a"), Some("unlabeled"));
            assert_eq!(config.config_token_caller("tok-b"), Some("unlabeled"));
            assert_eq!(config.config_token_caller("tok-c"), None);
            assert_eq!(config.config_token_caller(""), None);
        });
        // Blank is the same as unset.
        with_env_vars(
            &[
                ("MODEL_NAME", "test"),
                ("TOKEN", "tok-a"),
                ("TOKEN_LABELS", "  "),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert_eq!(config.config_token_caller("tok-a"), Some("unlabeled"));
            },
        );
    }

    #[test]
    fn test_config_token_labels_follow_token_order() {
        with_env_vars(
            &[
                ("MODEL_NAME", "test"),
                ("TOKEN", "tok-a, ,tok-b,tok-c"),
                ("TOKEN_LABELS", "cloud-api, gateway ,probe"),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert_eq!(config.token_labels, vec!["cloud-api", "gateway", "probe"]);
                assert_eq!(config.config_token_caller("tok-a"), Some("cloud-api"));
                assert_eq!(config.config_token_caller("tok-b"), Some("gateway"));
                assert_eq!(config.config_token_caller("tok-c"), Some("probe"));
                assert_eq!(config.config_token_caller("tok-d"), None);
            },
        );
    }

    #[test]
    fn test_config_token_labels_rejects_bad_values() {
        for (tokens, labels, expected) in [
            ("tok-a,tok-b", "cloud-api", "exactly one label per token"),
            ("tok-a", "cloud-api,gateway", "exactly one label per token"),
            ("tok-a,tok-b", "cloud-api,", "not a valid label"),
            ("tok-a", "Cloud-API", "not a valid label"),
            ("tok-a", "-ops", "not a valid label"),
            ("tok-a", "ops team", "not a valid label"),
            (
                "tok-a",
                "a234567890123456789012345678901234",
                "not a valid label",
            ),
            ("tok-a", "api_key", "reserved"),
            ("tok-a", "unknown", "reserved"),
            ("tok-a", "unlabeled", "reserved"),
            ("secret1", "secret1", "must not be a token"),
        ] {
            with_env_vars(
                &[
                    ("MODEL_NAME", "test"),
                    ("TOKEN", tokens),
                    ("TOKEN_LABELS", labels),
                ],
                || {
                    let error = Config::from_env().unwrap_err().to_string();
                    assert!(error.contains(expected), "{labels}: {error}");
                    assert!(!error.contains("secret1"), "{error}");
                },
            );
        }
    }

    #[test]
    fn test_config_parses_multiple_tokens() {
        with_env_vars(
            &[("MODEL_NAME", "test"), ("TOKEN", "tok-a, tok-b ,tok-c")],
            || {
                let config = Config::from_env().unwrap();
                assert_eq!(config.tokens, vec!["tok-a", "tok-b", "tok-c"]);
            },
        );
    }

    fn optional_env_cleanup() {
        for key in [
            "VLLM_BACKEND_URLS",
            "VLLM_DATA_PARALLEL_SIZE",
            "VLLM_BACKEND_HEALTH_PATH",
            "NON_TEE_DEPLOYMENT",
            "VLLM_PROXY_MAP_QUEUE_FULL_TO_429",
            "VLLM_PROXY_PRIORITY_LOWER_FIRST",
            "VLLM_PROXY_PRIORITY_SIZE_TIERS",
            "VLLM_PROXY_REJECTED_CONTENT_PART_TYPES",
            "VLLM_PROXY_DISABLED_ROUTES",
            "VLLM_PROXY_ALLOWED_ORG_IDS",
            "VLLM_BACKEND_CONNECT_FAILOVER",
            "VLLM_BACKEND_MAX_INFLIGHT",
            "LISTEN_ADDR",
        ] {
            env::remove_var(key);
        }
    }

    #[test]
    fn replica_state_is_parsed_by_config_and_invalid_values_only_disable_it() {
        let base = [
            ("MODEL_NAME", "m"),
            ("TOKEN", "t"),
            ("VLLM_BACKEND_URLS", "http://a:8000"),
            ("REPLICA_STATE_REDIS_URL", "redis://r:6379"),
            ("REPLICA_STATE_HOST_ID", "gpu01"),
        ];
        with_env_vars(&base, || {
            let config = Config::from_env().unwrap();
            let rs = config.replica_state().expect("replica state configured");
            assert_eq!(rs.host_id, "gpu01");
        });
        with_env_vars(&[("MODEL_NAME", "m"), ("TOKEN", "t")], || {
            assert!(Config::from_env().unwrap().replica_state().is_none());
        });
    }

    #[test]
    fn test_optional_settings_default_to_off() {
        with_env_vars(&[("MODEL_NAME", "m"), ("TOKEN", "t")], || {
            optional_env_cleanup();
            let config = Config::from_env().unwrap();
            assert_eq!(config.listen_addr, "0.0.0.0");
            assert_eq!(config.backend_health_path, "/health");
            assert!(!config.non_tee_deployment);
            assert!(!config.map_queue_full_to_429);
            assert!(!config.priority_lower_first);
            assert!(config.priority_size_tiers.is_none());
            assert!(config.rejected_content_part_types.is_empty());
            assert!(config.disabled_routes.is_empty());
            assert!(config.allowed_org_ids.is_empty());
            assert!(!config.backend_connect_failover);
            assert_eq!(config.backend_urls, vec!["http://localhost:8000"]);
        });
    }

    #[test]
    fn test_optional_settings_parse() {
        with_env_vars(
            &[
                ("MODEL_NAME", "m"),
                ("TOKEN", "t"),
                ("VLLM_BACKEND_HEALTH_PATH", "/healthz"),
                ("NON_TEE_DEPLOYMENT", "1"),
                ("VLLM_PROXY_MAP_QUEUE_FULL_TO_429", "1"),
                ("VLLM_PROXY_PRIORITY_LOWER_FIRST", "1"),
                ("VLLM_BACKEND_CONNECT_FAILOVER", "1"),
                (
                    "VLLM_PROXY_REJECTED_CONTENT_PART_TYPES",
                    "video_url, input_audio",
                ),
                (
                    "VLLM_PROXY_DISABLED_ROUTES",
                    "/v1/audio/transcriptions, /v1/images/edits , /v1/audio/transcriptions",
                ),
                ("LISTEN_ADDR", "127.0.0.1"),
                ("VLLM_PROXY_ALLOWED_ORG_IDS", " org-a, org-b ,,"),
            ],
            || {
                env::remove_var("VLLM_BACKEND_URLS");
                env::remove_var("VLLM_DATA_PARALLEL_SIZE");
                let config = Config::from_env().unwrap();
                assert_eq!(config.allowed_org_ids, vec!["org-a", "org-b"]);
                assert_eq!(config.backend_health_path, "/healthz");
                assert!(config.non_tee_deployment);
                assert!(config.map_queue_full_to_429);
                assert!(config.priority_lower_first);
                assert!(config.backend_connect_failover);
                assert_eq!(
                    config.rejected_content_part_types,
                    vec!["video_url", "input_audio"]
                );
                assert_eq!(
                    config.disabled_routes,
                    vec!["/v1/audio/transcriptions", "/v1/images/edits"]
                );
                assert_eq!(config.listen_addr, "127.0.0.1");
                optional_env_cleanup();
            },
        );
    }

    #[test]
    fn test_disabled_routes_rejects_unknown_path() {
        let err = parse_disabled_routes("/v1/audio/transcriptions,/v1/does-not-exist").unwrap_err();
        assert!(err.to_string().contains("/v1/does-not-exist"), "{err}");
    }

    #[test]
    fn test_disabled_routes_rejects_ohttp_when_enabled() {
        with_env_vars(
            &[
                ("MODEL_NAME", "m"),
                ("TOKEN", "t"),
                ("OHTTP_ENABLED", "1"),
                ("VLLM_PROXY_DISABLED_ROUTES", "/ohttp"),
            ],
            || {
                let err = Config::from_env().unwrap_err();
                assert!(err.to_string().contains("/ohttp"), "{err}");
                assert!(err.to_string().contains("OHTTP_ENABLED"), "{err}");
                optional_env_cleanup();
            },
        );
        with_env_vars(
            &[
                ("MODEL_NAME", "m"),
                ("TOKEN", "t"),
                ("OHTTP_ENABLED", "0"),
                ("VLLM_PROXY_DISABLED_ROUTES", "/ohttp"),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert!(!config.ohttp_enabled);
                assert_eq!(config.disabled_routes, vec!["/ohttp"]);
                optional_env_cleanup();
            },
        );
    }

    #[test]
    fn test_priority_size_tiers_env() {
        let base = [("MODEL_NAME", "m"), ("TOKEN", "t")];
        let with = |value: &'static str| {
            let mut vars = base.to_vec();
            vars.push(("VLLM_PROXY_PRIORITY_SIZE_TIERS", value));
            vars
        };
        with_env_vars(&with("16000:10, 65536:5, *:0"), || {
            let config = Config::from_env().unwrap();
            let tiers = config.priority_size_tiers.unwrap();
            assert_eq!(tiers.classify(16000), (0, 10));
            assert_eq!(tiers.classify(65536), (1, 5));
            assert_eq!(tiers.classify(65537), (2, 0));
            optional_env_cleanup();
        });
        with_env_vars(&with("  "), || {
            assert!(Config::from_env().unwrap().priority_size_tiers.is_none());
            optional_env_cleanup();
        });
        with_env_vars(&with("16000:10"), || {
            let err = Config::from_env().unwrap_err().to_string();
            assert!(err.contains("VLLM_PROXY_PRIORITY_SIZE_TIERS"), "{err}");
            optional_env_cleanup();
        });
    }

    #[test]
    fn test_listen_addr_and_health_path_are_validated() {
        with_env_vars(
            &[
                ("MODEL_NAME", "m"),
                ("TOKEN", "t"),
                ("LISTEN_ADDR", "not-an-ip"),
            ],
            || {
                optional_env_cleanup();
                env::set_var("LISTEN_ADDR", "not-an-ip");
                let err = Config::from_env().unwrap_err().to_string();
                assert!(err.contains("LISTEN_ADDR"), "{err}");
                env::set_var("LISTEN_ADDR", "10.0.0.5");
                env::set_var("OHTTP_ENABLED", "1");
                let err = Config::from_env().unwrap_err().to_string();
                assert!(err.contains("OHTTP_ENABLED requires"), "{err}");
                env::set_var("LISTEN_ADDR", "::1");
                assert!(
                    Config::from_env().is_ok(),
                    "loopback v6 bind is fine with OHTTP"
                );
                env::remove_var("OHTTP_ENABLED");
                env::remove_var("LISTEN_ADDR");
                env::set_var("VLLM_BACKEND_HEALTH_PATH", "healthz");
                let err = Config::from_env().unwrap_err().to_string();
                assert!(err.contains("VLLM_BACKEND_HEALTH_PATH"), "{err}");
                optional_env_cleanup();
            },
        );
    }

    #[test]
    fn test_config_single_token_backward_compatible() {
        with_env_vars(&[("MODEL_NAME", "test"), ("TOKEN", "only-one")], || {
            let config = Config::from_env().unwrap();
            assert_eq!(config.tokens, vec!["only-one"]);
        });
    }

    #[test]
    fn test_config_default_values() {
        with_env_vars(&[("MODEL_NAME", "my-model"), ("TOKEN", "secret")], || {
            // Remove optional vars to test defaults
            env::remove_var("VLLM_BASE_URL");
            env::remove_var("VLLM_BACKEND_URLS");
            env::remove_var("VLLM_DATA_PARALLEL_SIZE");
            env::remove_var("VLLM_IMAGES_URL");
            env::remove_var("VLLM_IMAGES_EDITS_URL");
            env::remove_var("VLLM_TRANSCRIPTIONS_URL");
            env::remove_var("VLLM_RERANK_URL");
            env::remove_var("VLLM_SCORE_URL");
            env::remove_var("DEV");
            env::remove_var("GPU_NO_HW_MODE");
            env::remove_var("CHAT_CACHE_EXPIRATION");
            env::remove_var("VLLM_ALLOWED_MEDIA_DOMAINS");
            env::remove_var("VLLM_PROXY_IMAGE_VALIDATION_ALLOWED_DOMAINS");
            env::remove_var("VLLM_PROXY_IMAGE_VALIDATION_REJECT_NON_RGB");
            env::remove_var("VLLM_PROXY_STREAM_IDLE_TIMEOUT_SECS");
            env::remove_var("WEB_CONTEXT_SEARCH_URL");
            env::remove_var("WEB_CONTEXT_SEARCH_API_KEY");
            env::remove_var("BRAVE_LLM_CONTEXT_API_KEY");

            let config = Config::from_env().unwrap();

            assert_eq!(config.model_name, "my-model");
            assert_eq!(config.tokens, vec!["secret"]);
            assert_eq!(config.vllm_base_url, "http://localhost:8000");
            assert_eq!(
                config.chat_completions_url,
                "http://localhost:8000/v1/chat/completions"
            );
            assert_eq!(
                config.completions_url,
                "http://localhost:8000/v1/completions"
            );
            assert_eq!(config.tokenize_url, "http://localhost:8000/tokenize");
            assert_eq!(config.metrics_url, "http://localhost:8000/metrics");
            assert_eq!(config.models_url, "http://localhost:8000/v1/models");
            assert_eq!(config.max_request_size, 10 * 1024 * 1024);
            assert_eq!(config.max_image_request_size, 50 * 1024 * 1024);
            assert_eq!(config.max_audio_request_size, 100 * 1024 * 1024);
            assert_eq!(config.chat_cache_expiration_secs, 1200);
            assert!(!config.dev_mode);
            assert!(!config.gpu_no_hw_mode);
            assert_eq!(config.backend_urls, vec!["http://localhost:8000"]);
            assert_eq!(config.vllm_data_parallel_size, None);
            assert!(config.images_url_override.is_none());
            assert!(config.rerank_url_override.is_none());
            assert!(config.image_validation_allowed_domains.is_empty());
            assert!(!config.image_validation_reject_non_rgb_images);
            assert!(!config.image_validation_reject_single_channel_images);
            assert_eq!(config.stream_idle_timeout_secs, 0);
        });
    }

    #[test]
    fn test_stream_idle_timeout_env_override() {
        with_env_vars(
            &[
                ("MODEL_NAME", "test-model"),
                ("TOKEN", "tok"),
                ("VLLM_PROXY_STREAM_IDLE_TIMEOUT_SECS", "20"),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert_eq!(config.stream_idle_timeout_secs, 20);
            },
        );
    }

    #[test]
    fn test_image_validation_env_vars_override_defaults() {
        with_env_vars(
            &[
                ("MODEL_NAME", "plain-model"),
                ("TOKEN", "tok"),
                ("VLLM_PROXY_IMAGE_VALIDATION_DISABLED", "1"),
                ("VLLM_PROXY_IMAGE_VALIDATION_TIMEOUT_SECS", "7"),
                ("VLLM_PROXY_IMAGE_VALIDATION_MAX_BYTES", "1234"),
                ("VLLM_PROXY_IMAGE_VALIDATION_MAX_CONCURRENCY", "3"),
                ("VLLM_PROXY_IMAGE_VALIDATION_ALLOW_PRIVATE_HOSTS", "true"),
                (
                    "VLLM_PROXY_IMAGE_VALIDATION_ALLOWED_DOMAINS",
                    " https://CDN.Example.COM, images.example.com. ",
                ),
                ("VLLM_PROXY_IMAGE_VALIDATION_REJECT_NON_RGB", "1"),
            ],
            || {
                let config = Config::from_env().unwrap();

                assert!(!config.image_validation_enabled);
                assert_eq!(config.image_validation_timeout_secs, 7);
                assert_eq!(config.image_validation_max_bytes, 1234);
                assert_eq!(config.image_validation_max_concurrency, 3);
                assert!(config.image_validation_allow_private_hosts);
                assert_eq!(
                    config.image_validation_allowed_domains,
                    vec!["cdn.example.com", "images.example.com"]
                );
                assert!(config.image_validation_reject_non_rgb_images);
                assert!(config.image_validation_reject_single_channel_images);

                let image_validation = config.image_validation();
                assert!(!image_validation.enabled);
                assert_eq!(image_validation.timeout, std::time::Duration::from_secs(7));
                assert_eq!(image_validation.max_bytes, 1234);
                assert_eq!(image_validation.max_concurrency, 3);
                assert!(image_validation.allow_private_hosts);
                assert_eq!(
                    image_validation.allowed_domains,
                    vec!["cdn.example.com", "images.example.com"]
                );
                assert!(image_validation.reject_non_rgb_images);
                assert!(image_validation.reject_single_channel_images);
            },
        );
    }

    #[test]
    fn test_image_validation_allowed_domains_fallback_and_gemma_default() {
        with_env_vars(
            &[
                ("MODEL_NAME", "plain-model"),
                ("TOKEN", "tok"),
                (
                    "VLLM_ALLOWED_MEDIA_DOMAINS",
                    "prod-files-secure.s3.us-west-2.amazonaws.com, CDN.GeneralContext.COM",
                ),
            ],
            || {
                env::remove_var("VLLM_PROXY_IMAGE_VALIDATION_ALLOWED_DOMAINS");
                let config = Config::from_env().unwrap();
                assert_eq!(
                    config.image_validation_allowed_domains,
                    vec![
                        "prod-files-secure.s3.us-west-2.amazonaws.com",
                        "cdn.generalcontext.com"
                    ]
                );
            },
        );

        with_env_vars(
            &[("MODEL_NAME", "google/gemma-4-31B-it"), ("TOKEN", "tok")],
            || {
                env::remove_var("VLLM_ALLOWED_MEDIA_DOMAINS");
                env::remove_var("VLLM_PROXY_IMAGE_VALIDATION_ALLOWED_DOMAINS");
                let config = Config::from_env().unwrap();
                assert_eq!(
                    config.image_validation_allowed_domains,
                    vec![DEFAULT_GEMMA4_ALLOWED_MEDIA_DOMAIN]
                );
            },
        );

        with_env_vars(
            &[
                ("MODEL_NAME", "google/gemma-4-31B-it"),
                ("TOKEN", "tok"),
                ("VLLM_PROXY_IMAGE_VALIDATION_ALLOWED_DOMAINS", ""),
                (
                    "VLLM_ALLOWED_MEDIA_DOMAINS",
                    "prod-files-secure.s3.us-west-2.amazonaws.com",
                ),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert!(config.image_validation_allowed_domains.is_empty());
            },
        );
    }

    #[test]
    fn test_config_accepts_brave_llm_context_api_key_alias() {
        with_env_vars(
            &[
                ("MODEL_NAME", "model"),
                ("TOKEN", "tok"),
                (
                    "WEB_CONTEXT_SEARCH_URL",
                    "https://api.search.brave.com/res/v1/llm/context",
                ),
                ("WEB_CONTEXT_SEARCH_API_KEY", ""),
                ("BRAVE_LLM_CONTEXT_API_KEY", "brave-alias-key"),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert_eq!(
                    config.web_context_search_api_key.as_deref(),
                    Some("brave-alias-key")
                );
            },
        );
    }

    #[test]
    fn test_gemma4_enables_single_channel_guard_by_default_with_env_override() {
        with_env_vars(
            &[
                ("MODEL_NAME", "RedHatAI/gemma-4-31B-it-FP8-Dynamic"),
                ("TOKEN", "tok"),
                ("VLLM_PROXY_IMAGE_VALIDATION_REJECT_NON_RGB", "0"),
            ],
            || {
                env::remove_var("VLLM_PROXY_IMAGE_VALIDATION_REJECT_NON_RGB");
                let config = Config::from_env().unwrap();
                assert!(config.image_validation_reject_single_channel_images);
                assert!(!config.image_validation_reject_non_rgb_images);

                env::set_var("VLLM_PROXY_IMAGE_VALIDATION_REJECT_NON_RGB", "1");
                let config = Config::from_env().unwrap();
                assert!(config.image_validation_reject_single_channel_images);
                assert!(config.image_validation_reject_non_rgb_images);

                env::set_var("VLLM_PROXY_IMAGE_VALIDATION_REJECT_NON_RGB", "0");
                let config = Config::from_env().unwrap();
                assert!(!config.image_validation_reject_single_channel_images);
                assert!(!config.image_validation_reject_non_rgb_images);
            },
        );
    }

    #[test]
    fn test_gemma4_guard_does_not_match_gemma_4b() {
        with_env_vars(
            &[("MODEL_NAME", "google/gemma-4b-it"), ("TOKEN", "tok")],
            || {
                env::remove_var("VLLM_PROXY_IMAGE_VALIDATION_REJECT_NON_RGB");

                let config = Config::from_env().unwrap();

                assert!(!config.image_validation_reject_single_channel_images);
                assert!(!config.image_validation_reject_non_rgb_images);
            },
        );
    }

    #[test]
    fn test_config_backend_urls() {
        with_env_vars(
            &[
                ("MODEL_NAME", "model"),
                ("TOKEN", "tok"),
                (
                    "VLLM_BACKEND_URLS",
                    "http://b1:8000, http://b2:8000 , http://b3:8000/",
                ),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert_eq!(
                    config.backend_urls,
                    vec!["http://b1:8000", "http://b2:8000", "http://b3:8000"]
                );
                // vllm_base_url should still be set for backward compat
                assert!(!config.vllm_base_url.is_empty());
            },
        );
    }

    #[test]
    fn test_config_backend_urls_fallback_to_base() {
        with_env_vars(
            &[
                ("MODEL_NAME", "model"),
                ("TOKEN", "tok"),
                ("VLLM_BASE_URL", "http://myhost:9000"),
            ],
            || {
                env::remove_var("VLLM_BACKEND_URLS");
                let config = Config::from_env().unwrap();
                assert_eq!(config.backend_urls, vec!["http://myhost:9000"]);
            },
        );
    }

    #[test]
    fn test_config_parses_vllm_data_parallel_size() {
        with_env_vars(
            &[
                ("MODEL_NAME", "model"),
                ("TOKEN", "tok"),
                ("VLLM_DATA_PARALLEL_SIZE", "4"),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert_eq!(config.vllm_data_parallel_size, Some(4));
            },
        );
    }

    #[test]
    fn test_config_rejects_invalid_vllm_data_parallel_size() {
        for invalid in ["0", "not-a-number", ""] {
            with_env_vars(
                &[
                    ("MODEL_NAME", "model"),
                    ("TOKEN", "tok"),
                    ("VLLM_DATA_PARALLEL_SIZE", invalid),
                ],
                || {
                    let error = Config::from_env().unwrap_err().to_string();
                    assert!(error.contains("VLLM_DATA_PARALLEL_SIZE"));
                },
            );
        }
    }

    #[test]
    fn test_config_rejects_dp_affinity_with_multiple_backends() {
        with_env_vars(
            &[
                ("MODEL_NAME", "model"),
                ("TOKEN", "tok"),
                ("VLLM_DATA_PARALLEL_SIZE", "4"),
                ("VLLM_BACKEND_URLS", "http://backend-a,http://backend-b"),
            ],
            || {
                let error = Config::from_env().unwrap_err().to_string();
                assert!(error.contains("requires exactly one vLLM backend"));
            },
        );
    }

    #[test]
    fn test_config_backend_conversation_affinity_defaults_off() {
        with_env_vars(
            &[
                ("MODEL_NAME", "model"),
                ("TOKEN", "tok"),
                ("VLLM_BACKEND_URLS", "http://backend-a,http://backend-b"),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert!(!config.backend_conversation_affinity);
                assert_eq!(config.backend_affinity_max_imbalance, 8);
            },
        );
    }

    #[test]
    fn test_config_parses_backend_conversation_affinity() {
        with_env_vars(
            &[
                ("MODEL_NAME", "model"),
                ("TOKEN", "tok"),
                ("VLLM_BACKEND_URLS", "http://backend-a,http://backend-b"),
                ("VLLM_BACKEND_CONVERSATION_AFFINITY", "true"),
                ("VLLM_BACKEND_AFFINITY_MAX_IMBALANCE", "3"),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert!(config.backend_conversation_affinity);
                assert_eq!(config.backend_affinity_max_imbalance, 3);
            },
        );
    }

    #[test]
    fn test_config_rejects_backend_affinity_combined_with_dp_affinity() {
        with_env_vars(
            &[
                ("MODEL_NAME", "model"),
                ("TOKEN", "tok"),
                ("VLLM_DATA_PARALLEL_SIZE", "4"),
                ("VLLM_BACKEND_CONVERSATION_AFFINITY", "1"),
            ],
            || {
                let error = Config::from_env().unwrap_err().to_string();
                assert!(error.contains("mutually exclusive"));
            },
        );
    }

    #[test]
    fn test_config_url_overrides_tracked() {
        with_env_vars(
            &[
                ("MODEL_NAME", "model"),
                ("TOKEN", "tok"),
                (
                    "VLLM_IMAGES_URL",
                    "http://image-service/v1/images/generations",
                ),
                ("VLLM_RERANK_URL", "http://rerank-service/v1/rerank"),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert_eq!(
                    config.images_url_override.as_deref(),
                    Some("http://image-service/v1/images/generations")
                );
                assert_eq!(
                    config.rerank_url_override.as_deref(),
                    Some("http://rerank-service/v1/rerank")
                );
                assert!(config.score_url_override.is_none());
            },
        );
    }

    #[test]
    fn test_config_custom_base_url() {
        with_env_vars(
            &[
                ("MODEL_NAME", "model"),
                ("TOKEN", "tok"),
                ("VLLM_BASE_URL", "http://gpu-server:9000"),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert_eq!(
                    config.chat_completions_url,
                    "http://gpu-server:9000/v1/chat/completions"
                );
                assert_eq!(config.metrics_url, "http://gpu-server:9000/metrics");
            },
        );
    }

    #[test]
    fn test_config_url_overrides() {
        with_env_vars(
            &[
                ("MODEL_NAME", "model"),
                ("TOKEN", "tok"),
                (
                    "VLLM_IMAGES_URL",
                    "http://image-service/v1/images/generations",
                ),
                ("VLLM_RERANK_URL", "http://rerank-service/v1/rerank"),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert_eq!(
                    config.images_url,
                    "http://image-service/v1/images/generations"
                );
                assert_eq!(config.rerank_url, "http://rerank-service/v1/rerank");
            },
        );
    }

    #[test]
    fn test_config_dev_mode_flags() {
        with_env_vars(
            &[
                ("MODEL_NAME", "model"),
                ("TOKEN", "tok"),
                ("DEV", "1"),
                ("GPU_NO_HW_MODE", "true"),
            ],
            || {
                let config = Config::from_env().unwrap();
                assert!(config.dev_mode);
                assert!(config.gpu_no_hw_mode);
            },
        );
    }

    #[test]
    fn test_env_bool_variants() {
        for val in &["1", "true", "yes", "True", "YES"] {
            with_env_vars(&[("_TEST_BOOL", val)], || {
                assert!(env_bool("_TEST_BOOL"), "Expected true for '{val}'");
            });
        }
        for val in &["0", "false", "no", "anything"] {
            with_env_vars(&[("_TEST_BOOL", val)], || {
                assert!(!env_bool("_TEST_BOOL"), "Expected false for '{val}'");
            });
        }
    }

    #[test]
    fn test_env_int_fallback() {
        env::remove_var("_TEST_INT_NONEXISTENT");
        assert_eq!(env_int("_TEST_INT_NONEXISTENT", 42), 42);

        with_env_vars(&[("_TEST_INT_INVALID", "not_a_number")], || {
            assert_eq!(env_int("_TEST_INT_INVALID", 42), 42);
        });

        with_env_vars(&[("_TEST_INT_VALID", "99")], || {
            assert_eq!(env_int("_TEST_INT_VALID", 42), 99);
        });
    }

    #[test]
    fn test_backend_max_inflight_parses() {
        with_env_vars(&[("MODEL_NAME", "m"), ("TOKEN", "t")], || {
            assert_eq!(Config::from_env().unwrap().backend_max_inflight, None);
        });
        with_env_vars(
            &[
                ("MODEL_NAME", "m"),
                ("TOKEN", "t"),
                ("VLLM_BACKEND_MAX_INFLIGHT", "0"),
            ],
            || assert_eq!(Config::from_env().unwrap().backend_max_inflight, None),
        );
        with_env_vars(
            &[
                ("MODEL_NAME", "m"),
                ("TOKEN", "t"),
                ("VLLM_BACKEND_MAX_INFLIGHT", "96"),
            ],
            || assert_eq!(Config::from_env().unwrap().backend_max_inflight, Some(96)),
        );
    }

    /// `refuse_unsupported_settings` with `name` set to `value` and nothing else.
    fn check_only(name: &str, value: &str) -> anyhow::Result<()> {
        refuse_unsupported_settings(|asked| (asked == name).then(|| value.to_string()))
    }

    #[test]
    fn test_an_unsupported_setting_may_be_unset_or_off() {
        assert!(refuse_unsupported_settings(|_| None).is_ok());
        for (name, kind) in UNSUPPORTED_SETTINGS {
            let off_for_this_kind: &[&str] = match kind {
                Kind::Text => &[],
                Kind::Int => &["00", "+0"],
                Kind::Number => &["0.0", "0.0000", "00"],
                Kind::Transport => &["http", " http "],
            };
            for off in ["", " ", "\t\n", "0", " 0 ", "false", "False", "no", "NO"]
                .iter()
                .chain(&["off", "OFF", " Off "])
                .chain(off_for_this_kind)
            {
                assert!(check_only(name, off).is_ok(), "{name}={off:?}");
            }
        }
    }

    #[test]
    fn test_an_unsupported_setting_that_is_on_is_refused_by_name_only() {
        // The whole message: it names the variable and has no room for a value.
        let refused = |name: &str, value: &str| {
            let error = check_only(name, value).unwrap_err().to_string();
            assert_eq!(
                error,
                format!("{name} is not supported: unset it"),
                "{value:?}"
            );
            assert!(!error.contains("hunter2"), "{error}");
        };
        for (name, _) in UNSUPPORTED_SETTINGS {
            for value in [
                "1",
                "true",
                "-1",
                "0.5",
                "none",
                " hunter2 ",
                "http://hunter2",
            ] {
                refused(name, value);
            }
        }
        // What is off for one kind is a value for another.
        refused("VLLM_BACKEND_TOKEN", "00");
        refused("VLLM_BACKEND_PRIORITY", "0.0");
        refused("VLLM_PROXY_MODELS_DOCUMENT_URL", "http");
        refused("VLLM_PROXY_USAGE_REPORT_TRANSPORT", "00");
        refused("VLLM_PROXY_USAGE_REPORT_TRANSPORT", "HTTP");
    }

    #[test]
    fn test_supported_settings_are_never_refused() {
        for name in [
            "MODEL_NAME",
            "TOKEN",
            "TOKEN_LABELS",
            "LISTEN_ADDR",
            "LISTEN_PORT",
            "CLOUD_API_URL",
            "CLOUD_API_USAGE_TOKEN",
            "NON_TEE_DEPLOYMENT",
            "HEALTH_CHECK_INTERVAL_SECS",
            "REPLICA_STATE_REDIS_URL",
            "VLLM_BASE_URL",
            "VLLM_BACKEND_URLS",
            "VLLM_BACKEND_HEALTH_PATH",
            "VLLM_BACKEND_CONNECT_FAILOVER",
            "VLLM_BACKEND_MAX_INFLIGHT",
            "VLLM_BACKEND_CONVERSATION_AFFINITY",
            "VLLM_BACKEND_AFFINITY_MAX_IMBALANCE",
            "VLLM_DATA_PARALLEL_SIZE",
            "VLLM_PROXY_MAP_QUEUE_FULL_TO_429",
            "VLLM_PROXY_PRIORITY_LOWER_FIRST",
            "VLLM_PROXY_PRIORITY_SIZE_TIERS",
            "VLLM_PROXY_ALLOWED_ORG_IDS",
            "VLLM_PROXY_REJECTED_CONTENT_PART_TYPES",
            "VLLM_PROXY_DISABLED_ROUTES",
            "VLLM_PROXY_STRICT_REQUEST_MODEL",
            "VLLM_PROXY_BACKEND_LORA",
            "VLLM_PROXY_STREAM_IDLE_TIMEOUT_SECS",
            "VLLM_PROXY_INLINE_MEDIA",
            "VLLM_PROXY_RERANK_MAX_INFLIGHT_DIRECT",
            // Names are matched whole.
            "VLLM_BACKEND_TOKEN_A",
            "VLLM_PROXY_USAGE_REPORT_",
        ] {
            assert!(check_only(name, "1").is_ok(), "{name}");
        }
    }

    #[test]
    fn test_from_env_refuses_an_unsupported_setting_first() {
        const NAME: &str = "VLLM_PROXY_ADMISSION_MAX_INFLIGHT";
        with_env_vars(&[("MODEL_NAME", "m"), ("TOKEN", "t"), (NAME, "0")], || {
            assert!(Config::from_env().is_ok());
            env::set_var(NAME, "48");
            let refused = format!("{NAME} is not supported: unset it");
            assert_eq!(Config::from_env().unwrap_err().to_string(), refused);
            // Before anything else is read.
            env::remove_var("MODEL_NAME");
            assert_eq!(Config::from_env().unwrap_err().to_string(), refused);
            // A value that is not valid UTF-8 is set too.
            #[cfg(unix)]
            {
                use std::os::unix::ffi::OsStrExt;
                env::set_var(NAME, std::ffi::OsStr::from_bytes(b"\xff"));
                assert_eq!(Config::from_env().unwrap_err().to_string(), refused);
            }
        });
    }

    #[test]
    fn test_validate_web_context_search_url() {
        // Production mode allows only https on the allowlisted host with default port.
        assert!(validate_web_context_search_url(
            "https://api.search.brave.com/res/v1/llm/context",
            false
        )
        .is_ok());
        assert!(validate_web_context_search_url(
            "https://API.SEARCH.BRAVE.COM:443/res/v1/llm/context",
            false
        )
        .is_ok());
        for bad in [
            "http://api.search.brave.com/res/v1/llm/context",
            "https://evil.example/res/v1/llm/context",
            "https://api.search.brave.com.evil.example/res/v1/llm/context",
            "https://api.search.brave.com:8443/res/v1/llm/context",
            "https://user:pass@api.search.brave.com/res/v1/llm/context",
            "http://127.0.0.1:8080/res/v1/llm/context",
            "http://localhost:8080/res/v1/llm/context",
            "not-a-url",
        ] {
            assert!(
                validate_web_context_search_url(bad, false).is_err(),
                "prod mode must reject {bad}"
            );
        }

        // Dev mode additionally allows loopback endpoints for local testing.
        assert!(validate_web_context_search_url("http://127.0.0.1:8080/context", true).is_ok());
        assert!(validate_web_context_search_url("http://localhost:8080/context", true).is_ok());
        assert!(validate_web_context_search_url("http://[::1]:8080/context", true).is_ok());
        assert!(validate_web_context_search_url("https://evil.example/context", true).is_err());
        assert!(
            validate_web_context_search_url("http://user@127.0.0.1:8080/context", true).is_err()
        );
    }

    #[test]
    fn test_min_e2ee_version_config() {
        with_env_vars(&[("MODEL_NAME", "m"), ("TOKEN", "t")], || {
            env::remove_var("VLLM_PROXY_MIN_E2EE_VERSION");
            assert_eq!(Config::from_env().unwrap().min_e2ee_version, 1);

            for v in ["1", "2", "3", "4"] {
                env::set_var("VLLM_PROXY_MIN_E2EE_VERSION", v);
                assert_eq!(
                    Config::from_env().unwrap().min_e2ee_version,
                    v.parse::<u8>().unwrap()
                );
            }
            for bad in ["0", "5", "abc"] {
                env::set_var("VLLM_PROXY_MIN_E2EE_VERSION", bad);
                assert!(
                    Config::from_env().is_err(),
                    "VLLM_PROXY_MIN_E2EE_VERSION={bad} must fail"
                );
            }
            env::remove_var("VLLM_PROXY_MIN_E2EE_VERSION");
        });
    }
}
