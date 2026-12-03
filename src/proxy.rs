use std::sync::Arc;

use axum::body::Body;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use sha2::{Digest, Sha256};
use tracing::{debug, error, info, warn};

use crate::cache::{ChatCache, SignatureOwner};
use crate::error::AppError;
use crate::signing::SigningPair;
use crate::{AppState, TracingIds};

/// SSE comment line emitted by the optional stream keep-alive
/// (`VLLM_PROXY_SSE_KEEPALIVE_SECS`). Per the SSE spec, lines starting with
/// `:` are ignored by consumers.
pub const SSE_KEEPALIVE_COMMENT: &[u8] = b": keep-alive\n\n";

#[cfg(test)]
#[path = "proxy_upstream_error_tests.rs"]
mod proxy_upstream_error_tests;
#[cfg(test)]
#[path = "proxy_validation_error_tests.rs"]
mod proxy_validation_error_tests;

/// Parsed upstream error info for logging and re-wrapping.
pub struct UpstreamErrorInfo {
    pub message: String,
    pub error_type: String,
}

/// Parse an upstream error body to extract message and type.
/// Handles both vLLM flat format (`{"object":"error","message":"...","type":"..."}`)
/// and nested format (`{"error":{"message":"...","type":"..."}}`).
/// Returns None if the body is not parseable JSON with the expected fields.
///
/// The extracted message is sanitized to strip user data from validation error
/// details (the `'input'` and `'ctx'` fields in Python-formatted validation dicts).
pub fn parse_upstream_error(body: &[u8]) -> Option<UpstreamErrorInfo> {
    let json: serde_json::Value = serde_json::from_slice(body).ok()?;

    // Try nested format first: {"error": {"message": "...", "type": "..."}}
    if let Some(error_obj) = json.get("error").filter(|v| v.is_object()) {
        let message = error_obj.get("message")?.as_str()?.to_string();
        let error_type = error_obj
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        return Some(UpstreamErrorInfo {
            message: sanitize_validation_errors(&message),
            error_type,
        });
    }

    // Try vLLM flat format: {"message": "...", "type": "...", "object": "error"}
    let message = json.get("message")?.as_str()?.to_string();
    let error_type = json
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    Some(UpstreamErrorInfo {
        message: sanitize_validation_errors(&message),
        error_type,
    })
}

/// Regex to extract 'type' values from Python-formatted validation error dicts.
/// Handles both single-quoted and double-quoted strings.
static VALIDATION_TYPE_RE: std::sync::LazyLock<regex::Regex> =
    std::sync::LazyLock::new(|| regex::Regex::new(r#"'type':\s*(?:'([^']+)'|"([^"]+)")"#).unwrap());

/// Regex to extract 'msg' values from Python-formatted validation error dicts.
/// Handles both single-quoted and double-quoted strings.
static VALIDATION_MSG_RE: std::sync::LazyLock<regex::Regex> =
    std::sync::LazyLock::new(|| regex::Regex::new(r#"'msg':\s*(?:'([^']*)'|"([^"]*)")"#).unwrap());

/// Regex to extract error type from pydantic v2 bracket sections: [type=missing, ...]
static PYDANTIC_V2_TYPE_RE: std::sync::LazyLock<regex::Regex> =
    std::sync::LazyLock::new(|| regex::Regex::new(r"type=(\w+)").unwrap());

/// Sanitize validation error messages to prevent leaking user conversation content.
///
/// Backend validation errors (from SGLang/vLLM) include `'input'` and `'ctx'` fields
/// containing the original request data, which may include user messages, AI responses,
/// and other sensitive conversation content. This function strips those fields while
/// preserving useful error type and message information.
pub fn sanitize_validation_errors(message: &str) -> String {
    // Check for sensitive fields in both Python dict format ('input':, 'ctx':)
    // and pydantic v2 format (input_value=, input_type=)
    let has_python_dict_fields = message.contains("'input':") || message.contains("'ctx':");
    let has_pydantic_v2_fields =
        message.contains("input_value=") || message.contains("input_type=");

    if !has_python_dict_fields && !has_pydantic_v2_fields {
        return message.to_string();
    }

    message
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();

            // Skip stack traces, HTTP method lines, and pydantic v2 "For further information" URLs
            if trimmed.starts_with("File \"")
                || trimmed.starts_with("POST ")
                || trimmed.starts_with("GET ")
                || trimmed.starts_with("For further information visit")
            {
                return None;
            }

            // Python dict format: lines with 'input' or 'ctx' fields
            if trimmed.contains("'input':") || trimmed.contains("'ctx':") {
                let error_type = VALIDATION_TYPE_RE
                    .captures(trimmed)
                    .and_then(|c| c.get(1).or_else(|| c.get(2)))
                    .map(|m| m.as_str());
                let error_msg = VALIDATION_MSG_RE
                    .captures(trimmed)
                    .and_then(|c| c.get(1).or_else(|| c.get(2)))
                    .map(|m| m.as_str());

                let sanitized = match (error_type, error_msg) {
                    (Some(t), Some(m)) => format!("  {}: {}", t, m),
                    (Some(t), None) => format!("  {}", t),
                    _ => "  (validation error)".to_string(),
                };
                Some(sanitized)
            } else if trimmed.contains("input_value=") || trimmed.contains("input_type=") {
                // Pydantic v2 format: "Field required [type=missing, input_value={...}, input_type=dict]"
                // Extract only the description and error type, discard input_value which contains user data
                let desc = trimmed.split('[').next().unwrap_or("").trim();
                // Guard: if desc itself contains sensitive data (unexpected format), use placeholder
                let desc = if desc.contains("input_value=") || desc.contains("input_type=") {
                    "(validation error)"
                } else {
                    desc
                };
                let error_type = PYDANTIC_V2_TYPE_RE
                    .captures(trimmed)
                    .and_then(|c| c.get(1))
                    .map(|m| m.as_str());
                match error_type {
                    Some(t) => Some(format!("  {} [type={}]", desc, t)),
                    None => Some(format!("  {}", desc)),
                }
            } else {
                Some(line.to_string())
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Render an upstream URL for logs without caller-controlled credential/query data.
pub(crate) fn sanitized_upstream_url_for_logs(url: &str) -> String {
    match url::Url::parse(url) {
        Ok(mut parsed) => {
            let _ = parsed.set_username("");
            let _ = parsed.set_password(None);
            parsed.set_query(None);
            parsed.set_fragment(None);
            parsed.to_string()
        }
        Err(_) => "<invalid upstream url>".to_string(),
    }
}

/// Parse an upstream error body, log it, and return the parsed info.
pub(crate) fn log_upstream_error(
    status: reqwest::StatusCode,
    url: &str,
    body: &[u8],
    tracing_ids: Option<&TracingIds>,
) -> Option<UpstreamErrorInfo> {
    let info = parse_upstream_error(body);
    let upstream_url = sanitized_upstream_url_for_logs(url);
    let (request_id, org_id, workspace_id) = match tracing_ids {
        Some(ids) => (
            ids.request_id.as_str(),
            ids.org_id_or_empty(),
            ids.workspace_id_or_empty(),
        ),
        None => ("", "", ""),
    };
    warn!(
        request_id = %request_id,
        org_id = %org_id,
        workspace_id = %workspace_id,
        upstream_request_id = tracing_ids.and_then(TracingIds::upstream_request_id_for_logs),
        upstream_status = %status,
        upstream_url = %upstream_url,
        upstream_error_parseable = info.is_some(),
        upstream_error_body_bytes = body.len(),
        "Backend returned non-success status"
    );
    info
}

/// Map an upstream error to the status we return downstream, downgrading a
/// backend 5xx to **400** when the failure is really a *client media-fetch 4xx*.
///
/// vLLM/SGLang fetch caller-supplied image/video URLs server-side and wrap a
/// failed fetch as a generic HTTP 500 whose JSON `message` is the aiohttp
/// `ClientResponseError.__str__` — `NNN, message='...', url='...'` (or the
/// requests form `NNN Client Error: ... for url: ...`). When that embedded
/// fetch status is a 4xx the fault is the caller's URL (e.g. Wikimedia 403s a
/// default User-Agent), not our backend: forwarding the 500 makes cloud-api
/// retry the identical request across providers and ultimately surface a
/// misleading 502 "model unavailable" (nearai/cloud-api#606).
///
/// We normalize to **400**, never the raw 4xx: cloud-api maps upstream
/// 401/403/407 to 5xx (it assumes those signal *our* backend credentials), so
/// returning the literal 403 would just round-trip back into a 502.
/// Takes the already-parsed [`UpstreamErrorInfo`] (from [`log_upstream_error`])
/// to avoid re-parsing/sanitizing the body on the error path.
pub(crate) fn effective_error_status(
    upstream_status: u16,
    info: Option<&UpstreamErrorInfo>,
    map_queue_full_to_429: bool,
) -> StatusCode {
    let passthrough = StatusCode::from_u16(upstream_status).unwrap_or(StatusCode::BAD_GATEWAY);
    // Only reinterpret server errors; a genuine 4xx is already correct.
    if !(500..600).contains(&upstream_status) {
        return passthrough;
    }
    // The engine's admission rejection is back-pressure, not an outage:
    // SGLang answers `--max-queued-requests` overflow with 503 and the
    // message "The request queue is full." (HTTP body, or an SSE error event
    // carrying `code: 503`). Aggregators score 5xx against uptime and treat
    // 429 as "retry elsewhere", which is the intended semantics.
    if map_queue_full_to_429
        && upstream_status == 503
        && info.is_some_and(|info| message_is_queue_full(&info.message))
    {
        return StatusCode::TOO_MANY_REQUESTS;
    }
    match info {
        Some(info)
            if message_is_client_fetch_4xx(&info.message)
                || message_is_allowed_media_domain_error(&info.message) =>
        {
            StatusCode::BAD_REQUEST
        }
        _ => passthrough,
    }
}

/// Engine admission rejection. SGLang (`_abort_on_queued_limit`): the waiting
/// queue is full, or — with priority scheduling — a queued request was
/// displaced by a higher-priority arrival before it started. vLLM
/// (`QueueOverflowError` for `--max-num-queued-reqs`, `MaxQueuedTokensError`
/// for `--max-num-queued-tokens`, both 503).
fn message_is_queue_full(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    message.contains("queue is full")
        || message.contains("aborted by a higher priority request")
        || message.contains("engine is currently busy and cannot accept new requests")
        || message.contains("engine has reached its prefill token backlog limit")
}

/// Unified upstream JSON error extractor used across streaming, reassembly,
/// first-event peek, plain JSON, and agent-loop paths so error detection,
/// abort emission, and signing decisions always agree.
pub(crate) fn extract_json_error(value: &serde_json::Value) -> Option<serde_json::Value> {
    if let Some(err) = value.get("error").filter(|v| !v.is_null()) {
        if err.is_object() {
            return Some(err.clone());
        }
        let message = match err {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        return Some(serde_json::json!({
            "message": message,
            "type": "upstream_error",
        }));
    }
    if value.get("object").and_then(serde_json::Value::as_str) == Some("error") {
        return Some(value.clone());
    }
    None
}

/// Exact media-type essence check for `text/event-stream` (ignoring optional
/// `; charset=...` parameters).
pub(crate) fn content_type_is_event_stream(headers: &reqwest::header::HeaderMap) -> bool {
    headers
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|ct| ct.split(';').next())
        .map(str::trim)
        .is_some_and(|essence| essence.eq_ignore_ascii_case("text/event-stream"))
}

/// True when an upstream HTTP status represents a guaranteed pre-execution
/// rejection (admission backpressure or client validation error).
fn is_pre_execution_upstream_status(status: StatusCode) -> bool {
    status == StatusCode::TOO_MANY_REQUESTS
        || status == StatusCode::SERVICE_UNAVAILABLE
        || status.is_client_error()
}

/// Maximum bytes buffered while peeking the first complete SSE event.
const MAX_FIRST_EVENT_PEEK_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FirstEventPeekStatus {
    NeedMore,
    CompleteDataLine,
    CompleteNonDataLine,
}

fn is_sse_preamble_line(trimmed: &str) -> bool {
    trimmed.is_empty()
        || trimmed.starts_with(':')
        || trimmed.starts_with("event:")
        || trimmed.starts_with("id:")
        || trimmed.starts_with("retry:")
}

fn first_sse_event_peek_status(buf: &[u8]) -> FirstEventPeekStatus {
    let mut offset = 0;
    while let Some(rel_nl) = buf[offset..].iter().position(|&b| b == b'\n') {
        let line_end = offset + rel_nl;
        let line_bytes = &buf[offset..line_end];
        offset = line_end + 1;
        let Ok(line) = std::str::from_utf8(line_bytes) else {
            return FirstEventPeekStatus::CompleteNonDataLine;
        };
        let trimmed = line.trim_end_matches('\r');
        if is_sse_preamble_line(trimmed) {
            continue;
        }
        if trimmed.starts_with("data:") {
            return FirstEventPeekStatus::CompleteDataLine;
        }
        return FirstEventPeekStatus::CompleteNonDataLine;
    }
    if buf.len() >= MAX_FIRST_EVENT_PEEK_BYTES {
        FirstEventPeekStatus::CompleteNonDataLine
    } else {
        FirstEventPeekStatus::NeedMore
    }
}

/// If `chunk` begins with an SSE `data:` event whose payload carries an
/// error (`{"error": ...}` or `{"object": "error", ...}`), return that error
/// object. Used by the bounded first-event peek in `proxy_streaming_request`:
/// an engine that rejects a request at admission emits
/// `data: {"error": {..., "code": 503}}` as the very first event of an
/// otherwise well-formed HTTP 200 SSE stream.
pub(crate) fn first_sse_error_event(chunk: &[u8]) -> Option<serde_json::Value> {
    let text = std::str::from_utf8(chunk).ok()?;
    let first_data = text
        .lines()
        .map(str::trim_end)
        .find(|line| !is_sse_preamble_line(line))?;
    let payload = first_data.strip_prefix("data:")?.trim();
    let event: serde_json::Value = serde_json::from_str(payload).ok()?;
    extract_json_error(&event)
}

/// True when an upstream error `message` describes a client media-URL fetch that
/// the remote host answered with an explicit **4xx**. Anchored on `url=` /
/// `for url:` so only genuine outbound-URL fetches qualify (the only per-request
/// outbound HTTP the engine performs), never an incidental 4-something elsewhere.
fn message_is_client_fetch_4xx(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    if !lower.contains("url=") && !lower.contains("for url:") {
        return false;
    }
    // The pattern only matches 4xx codes, so a match is sufficient — no need to
    // capture/parse the number back out.
    static FETCH_4XX: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        // aiohttp ClientResponseError str:  `NNN, message=`
        // aiohttp exception status field:   `status=NNN`
        // requests/urllib:                  `NNN client error:`
        regex::Regex::new(r"\b4\d\d, message=|status=4\d\d\b|\b4\d\d client error:")
            .expect("static regex compiles")
    });
    FETCH_4XX.is_match(&lower)
}

/// True when an upstream error `message` describes a media URL rejected because
/// its domain is not on the allowlist. vLLM wraps this client-side validation
/// failure as a generic 500, so without this check cloud-api would retry the
/// identical request and surface a misleading 502 "model unavailable".
fn message_is_allowed_media_domain_error(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains("url must be from one of the allowed domains")
}

/// Reports usage to the cloud API for billing.
///
/// Posts to `POST {cloud_api_url}/v1/internal/usage` with `Authorization:
/// Bearer {cloud_api_usage_token}` (a shared infrastructure secret) and carries
/// `organization_id` + `workspace_id` + `api_key_id` in the body so cloud-api
/// can attribute the usage. The legacy `sk-`-authenticated `POST /v1/usage`
/// path has been removed from cloud-api, so reporting is skipped (with an error
/// log) when the usage token or any identity field is missing — rather than
/// posting to a deleted endpoint.
#[derive(Clone)]
pub struct UsageReporter {
    pub http_client: reqwest::Client,
    /// cloud-api's base URL. Required over HTTP; the SQS transport does not
    /// post to cloud-api and carries none.
    pub cloud_api_url: Option<String>,
    pub model_name: String,
    /// Shared infrastructure token for the service-token reporting path.
    /// Required: usage is reported only via `/v1/internal/usage`. cloud-api
    /// removed the legacy `sk-`-authenticated `POST /v1/usage` endpoint, so
    /// reporting is skipped (with an error log) when this or any identity
    /// field below is missing.
    pub cloud_api_usage_token: Option<String>,
    pub org_id: Option<String>,
    pub workspace_id: Option<String>,
    pub api_key_id: Option<String>,
    /// The deployment's `discount_to_user` (`VLLM_PROXY_DISCOUNT_TO_USER`),
    /// sent on every report so cloud-api bills the price the models document
    /// publishes. `None` = list price, and the field is not sent.
    pub discount_to_user: Option<f64>,
    /// `model` label of the report metrics: `None` unless `model_name` is an
    /// entry of a model list (`model_metrics.rs`).
    pub model_label: crate::model_metrics::ModelLabel,
    /// Safe correlation context for logs and the Cloud API request. None of
    /// these values are emitted as metric labels.
    pub request_id: Option<String>,
    pub request_source: crate::auth::RequestSource,
    /// The process's report delivery (`usage_report.rs`): the timeout, the
    /// retries, the cap on reports in flight and the queue behind it.
    pub delivery: Arc<crate::usage_report::UsageReportDelivery>,
}

impl UsageReporter {
    /// Whether the service-token reporting path can be used. False when the
    /// usage token isn't configured or the auth response was missing identity
    /// fields; in that case usage reporting is skipped (the legacy `sk-`-bearer
    /// `/v1/usage` endpoint no longer exists on cloud-api).
    #[cfg(test)]
    fn can_use_service_token_path(&self) -> bool {
        self.service_path_unavailable_reason().is_none()
    }

    /// The usage token is what cloud-api's HTTP endpoint needs. The SQS
    /// transport does not post to cloud-api and does not need it, so only the
    /// HTTP transport checks it.
    fn service_path_unavailable_reason(&self) -> Option<UsageReportOutcome> {
        if self.delivery.is_http()
            && self
                .cloud_api_usage_token
                .as_deref()
                .is_none_or(str::is_empty)
        {
            Some(UsageReportOutcome::MissingUsageToken)
        } else if [&self.org_id, &self.workspace_id, &self.api_key_id]
            .into_iter()
            .any(|value| value.as_deref().is_none_or(str::is_empty))
        {
            Some(UsageReportOutcome::MissingAuthIdentity)
        } else {
            None
        }
    }
}

/// Terminal state of one direct-key usage-reporting flow. Values are bounded
/// and intentionally exclude tenant or request identifiers, so they are safe
/// as metric labels.
///
/// With retries (`usage_report.rs`) the HTTP and transport values are the
/// outcome of the report's last attempt. `QueueFull` and `DeadlineExceeded`
/// only occur with a cap on reports in flight or an overall deadline: the
/// report was dropped before the billing API answered it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UsageReportOutcome {
    Accepted,
    Http4xx,
    Http5xx,
    HttpOther,
    Timeout,
    ConnectError,
    TransportError,
    MissingUsageToken,
    MissingAuthIdentity,
    InvalidBody,
    MissingBillableUsage,
    MissingResponseId,
    QueueFull,
    DeadlineExceeded,
    /// SQS transport only (`usage_report/sqs_sender.rs`): throttled, retried.
    SqsThrottled,
    /// SQS transport only: access denied or credentials refused. Final.
    SqsDenied,
    /// SQS transport only: invalid parameter, missing queue or an unusable
    /// body. Final.
    SqsInvalid,
    /// SQS transport only: a 5xx answer, retried.
    Sqs5xx,
    /// SQS transport only: credentials could not be had or were refused
    /// (endpoint failure, expired, skewed or unknown to the service), retried
    /// with fresh credentials.
    SqsCredentials,
    /// SQS transport only: an answer that names no known error, retried.
    SqsUnknown,
}

impl UsageReportOutcome {
    /// Whether an attempt that ended like this is worth another. The SQS
    /// sender's answers are decided here; HTTP keeps its own rule
    /// (`http_sender::retry_reason`), because a 429 and an unbuildable request
    /// are told apart by the status and error, which these labels do not carry.
    /// An outcome not listed is final: a new one is not retried until it is.
    pub(crate) fn is_retryable(self) -> bool {
        matches!(
            self,
            Self::Timeout
                | Self::ConnectError
                | Self::TransportError
                | Self::Http5xx
                | Self::SqsThrottled
                | Self::SqsCredentials
                // A freshly issued session can be briefly denied: retried
                // with fresh credentials, and final once the attempts run out.
                | Self::SqsDenied
                | Self::SqsUnknown
                | Self::Sqs5xx
        )
    }

    pub(crate) fn as_label(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Http4xx => "http_4xx",
            Self::Http5xx => "http_5xx",
            Self::HttpOther => "http_other",
            Self::Timeout => "timeout",
            Self::ConnectError => "connect_error",
            Self::TransportError => "transport_error",
            Self::MissingUsageToken => "missing_usage_token",
            Self::MissingAuthIdentity => "missing_auth_identity",
            Self::InvalidBody => "invalid_body",
            Self::MissingBillableUsage => "missing_billable_usage",
            Self::MissingResponseId => "missing_response_id",
            Self::QueueFull => "queue_full",
            Self::DeadlineExceeded => "deadline_exceeded",
            Self::SqsThrottled => "sqs_throttled",
            Self::SqsDenied => "sqs_denied",
            Self::SqsInvalid => "sqs_invalid",
            Self::Sqs5xx => "sqs_5xx",
            Self::SqsCredentials => "sqs_credentials",
            Self::SqsUnknown => "sqs_unknown",
        }
    }
}

pub(crate) fn classify_usage_http_status(status: reqwest::StatusCode) -> UsageReportOutcome {
    if status.is_success() {
        UsageReportOutcome::Accepted
    } else if status.is_client_error() {
        UsageReportOutcome::Http4xx
    } else if status.is_server_error() {
        UsageReportOutcome::Http5xx
    } else {
        UsageReportOutcome::HttpOther
    }
}

pub(crate) fn classify_usage_request_error(error: &reqwest::Error) -> UsageReportOutcome {
    if error.is_timeout() {
        UsageReportOutcome::Timeout
    } else if error.is_connect() {
        UsageReportOutcome::ConnectError
    } else {
        UsageReportOutcome::TransportError
    }
}

/// Count a report's final outcome, with the duration of the request that
/// decided it when there was one (the last attempt, with retries).
pub(crate) fn record_usage_report_outcome(
    reporter: &UsageReporter,
    outcome: UsageReportOutcome,
    duration: Option<std::time::Duration>,
) {
    let labels = [
        ("outcome", outcome.as_label()),
        ("auth_path", reporter.request_source.auth_path.as_label()),
        (
            "ingress_route",
            reporter.request_source.ingress_route.as_label(),
        ),
    ];
    match reporter.model_label {
        None => metrics::counter!("inference_proxy_usage_reports_total", &labels),
        Some(model) => metrics::counter!(
            "inference_proxy_usage_reports_total",
            crate::model_metrics::with_model(&labels, model)
        ),
    }
    .increment(1);
    if let Some(duration) = duration {
        match reporter.model_label {
            None => metrics::histogram!("inference_proxy_usage_report_duration_seconds", &labels),
            Some(model) => metrics::histogram!(
                "inference_proxy_usage_report_duration_seconds",
                crate::model_metrics::with_model(&labels, model)
            ),
        }
        .record(duration.as_secs_f64());
    }
}

/// What kind of usage to extract from the response, and the `inference_type`
/// label to report it under.
#[derive(Clone, Default)]
pub enum UsageType {
    /// Extract prompt_tokens / completion_tokens from the `usage` object.
    #[default]
    ChatCompletion,
    /// Count items in the `data` array (for image generation).
    ImageGeneration,
    /// Input-token-billed, output-less kinds. They share the embeddings
    /// response shape (top-level `usage.prompt_tokens`, no completion
    /// tokens) and differ only in the reported label, so cloud-api records
    /// the correct `inference_type` instead of mislabeling them as
    /// `chat_completion`.
    Embedding,
    Rerank,
    Score,
    /// Privacy-filter responses report input usage per classified item under
    /// `data[].usage.input_tokens` rather than in a top-level usage object.
    PrivacyClassify,
    /// Transcription responses report audio duration rather than token usage.
    AudioTranscription,
}

/// Shape of the reassembled non-streaming response when `proxy_json_request`
/// converts an upstream SSE stream back into a single JSON body.
///
/// `/v1/chat/completions` and `/v1/completions` both stream when forwarded
/// internally, but the SSE chunk shape and the final response shape differ:
/// chat completions carry `choices[].delta.{role,content,...}` and reassemble
/// to `{object: "chat.completion", choices: [{message: {...}}]}`, whereas
/// text completions carry `choices[].text` and reassemble to
/// `{object: "text_completion", choices: [{text: "..."}]}`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResponseShape {
    #[default]
    ChatCompletion,
    TextCompletion,
}

/// Owner recorded on a signature cached for a request: the organization and
/// workspace of a direct customer key. A reporter exists only for direct-key
/// requests, so a request without one stores an entry without an owner, which
/// only configured `TOKEN` callers can read.
pub(crate) fn signature_owner(reporter: Option<&UsageReporter>) -> Option<SignatureOwner> {
    let reporter = reporter?;
    SignatureOwner::new(reporter.org_id.as_deref(), reporter.workspace_id.as_deref())
}

/// Build a `UsageReporter` if the request was authenticated with a cloud API
/// key. The reporter captures the subject identity (`org_id` / `workspace_id` /
/// `api_key_id`) from the auth response plus the configured shared
/// `cloud_api_usage_token`, so usage can be reported via the service-token
/// `/v1/internal/usage` path. Returns `None` for non-`sk-` (proxy-token) requests.
pub fn make_usage_reporter(
    auth: &crate::auth::RequireAuth,
    state: &AppState,
) -> Option<UsageReporter> {
    usage_reporter(
        auth,
        state,
        &state.config.model_name,
        state.config.discount_to_user,
        None,
    )
}

/// `make_usage_reporter` for a chat/completions request: usage is billed
/// under the id of the model the request was served as, at that model's
/// discount (the process's single model, or the list entry the body selected).
pub fn make_usage_reporter_for(
    auth: &crate::auth::RequireAuth,
    state: &AppState,
    model: &crate::model_list::ModelView<'_>,
) -> Option<UsageReporter> {
    usage_reporter(auth, state, model.id, model.discount_to_user, model.label)
}

/// Whether a reporter may exist: over HTTP the report is posted to cloud-api,
/// so there must be its URL. The SQS transport sends to the queue and needs none.
fn may_report(cloud_api_url: Option<&str>, is_http: bool) -> bool {
    cloud_api_url.is_some() || !is_http
}

pub(crate) fn usage_reporter(
    auth: &crate::auth::RequireAuth,
    state: &AppState,
    model_name: &str,
    discount_to_user: Option<f64>,
    model_label: crate::model_metrics::ModelLabel,
) -> Option<UsageReporter> {
    // Gate: a reporter exists only for direct sk- requests. The key value
    // itself is no longer stored — usage is attributed via the identity fields
    // below, not the sk-.
    auth.cloud_api_key.as_ref()?;
    let cloud_api_url = state.config.cloud_api_url.clone();
    if !may_report(
        cloud_api_url.as_deref(),
        state.usage_report_delivery.is_http(),
    ) {
        return None;
    }
    Some(UsageReporter {
        http_client: state.http_client.clone(),
        cloud_api_url,
        model_name: model_name.to_string(),
        cloud_api_usage_token: state.config.cloud_api_usage_token.clone(),
        org_id: auth.org_id.clone(),
        workspace_id: auth.workspace_id.clone(),
        api_key_id: auth.api_key_id.clone(),
        discount_to_user,
        model_label,
        request_id: auth.request_id.clone(),
        request_source: auth.request_source,
        delivery: state.usage_report_delivery.clone(),
    })
}

/// Read the provider's cached-prompt counter, bounded to the non-negative prompt total.
fn cached_tokens(usage: &serde_json::Value, prompt_tokens: i64) -> Option<i64> {
    usage
        .get("prompt_tokens_details")?
        .get("cached_tokens")?
        .as_i64()
        .map(|tokens| tokens.clamp(0, prompt_tokens.max(0)))
}

/// Build the `/v1/internal/usage` request body for a parsed response, or
/// `None` when there is nothing billable to report. Pure (no I/O) so it can
/// be unit-tested directly; `prepare_direct_usage` wraps it before the
/// fire-and-forget send.
pub(crate) fn build_usage_body(
    usage_type: &UsageType,
    response_data: &serde_json::Value,
    model_name: &str,
    id: &str,
) -> Option<serde_json::Value> {
    match usage_type {
        UsageType::ChatCompletion => {
            let usage = response_data.get("usage")?;
            let input = usage
                .get("prompt_tokens")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let output = usage
                .get("completion_tokens")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            if input < 0 || output < 0 || (input == 0 && output == 0) {
                return None;
            }
            Some(serde_json::json!({
                "type": "chat_completion",
                "model": model_name,
                "input_tokens": input,
                "output_tokens": output,
                "cache_read_tokens": cached_tokens(usage, input).unwrap_or(0),
                "id": id,
            }))
        }
        UsageType::ImageGeneration => {
            let count = response_data
                .get("data")
                .and_then(|d| d.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            if count == 0 {
                return None;
            }
            Some(serde_json::json!({
                "type": "image_generation",
                "model": model_name,
                "image_count": count,
                "id": id,
            }))
        }
        UsageType::Embedding => input_only_usage_body("embedding", response_data, model_name, id),
        UsageType::Rerank => input_only_usage_body("rerank", response_data, model_name, id),
        UsageType::Score => input_only_usage_body("score", response_data, model_name, id),
        UsageType::PrivacyClassify => {
            let input = response_data
                .get("data")?
                .as_array()?
                .iter()
                .filter_map(|item| item.pointer("/usage/input_tokens")?.as_i64())
                .filter(|tokens| *tokens > 0)
                .fold(0_i64, i64::saturating_add);
            if input == 0 {
                return None;
            }
            Some(serde_json::json!({
                "type": "privacy_classify",
                "model": model_name,
                "input_tokens": input,
                "id": id,
            }))
        }
        UsageType::AudioTranscription => {
            // JSON responses carry usage.seconds; verbose JSON carries the
            // input duration at the top level, sometimes as a string.
            let seconds = match response_data.get("usage") {
                Some(usage) if usage.get("type").and_then(|v| v.as_str()) == Some("duration") => {
                    usage.get("seconds")?.as_f64()?
                }
                Some(_) => return None,
                None => {
                    let duration = response_data.get("duration")?;
                    duration.as_f64().or_else(|| {
                        duration
                            .as_str()
                            .and_then(|value| value.parse::<f64>().ok())
                    })?
                }
            };
            if !seconds.is_finite() || seconds <= 0.0 || seconds.ceil() > i32::MAX as f64 {
                return None;
            }
            Some(serde_json::json!({
                "type": "audio_transcription",
                "model": model_name,
                "duration_seconds": seconds.ceil() as i32,
                "id": id,
            }))
        }
    }
}

// Keep direct-key response headers aligned with cloud-api's external usage
// namespace. The usage endpoint derives its stored inference_id from `id`.
const EXTERNAL_USAGE_ID_NAMESPACE: uuid::Uuid =
    uuid::Uuid::from_u128(0x1966acaf_9f95_5dab_b8f0_03a51c091314);

/// The `inference-id` cloud-api stores for a usage report with this `id`.
pub(crate) fn inference_id_for(id: &str) -> uuid::Uuid {
    uuid::Uuid::new_v5(&EXTERNAL_USAGE_ID_NAMESPACE, id.as_bytes())
}

pub(crate) fn prepare_direct_usage(
    response_data: &serde_json::Value,
    id: &str,
    opts: &ProxyOpts,
) -> Result<Option<(uuid::Uuid, serde_json::Value)>, AppError> {
    let Some(reporter) = opts.usage_reporter.as_ref() else {
        return Ok(None);
    };
    if reporter.service_path_unavailable_reason().is_some() {
        return Err(AppError::BillingUnavailable);
    }
    let usage_body = if id.is_empty() {
        None
    } else {
        build_usage_body(&opts.usage_type, response_data, &reporter.model_name, id)
    };
    let Some(usage_body) = usage_body else {
        return Err(AppError::UpstreamParsed {
            status: StatusCode::BAD_GATEWAY,
            message: "Upstream response did not include billable usage".into(),
            error_type: "upstream_usage_missing".into(),
        });
    };
    Ok(Some((inference_id_for(id), usage_body)))
}

pub(crate) fn add_direct_inference_id(response: &mut Response, inference_id: Option<uuid::Uuid>) {
    if let Some(inference_id) = inference_id {
        response.headers_mut().insert(
            "inference-id",
            axum::http::HeaderValue::from_str(&inference_id.to_string())
                .expect("UUID contains only header-safe ASCII"),
        );
    }
}

/// Refuse a direct-key request whose usage could not be reported, before
/// any work is dispatched. Trusted callers have no reporter and pass.
pub(crate) fn ensure_direct_billing_available(
    reporter: Option<&UsageReporter>,
) -> Result<(), AppError> {
    if reporter.is_some_and(|reporter| reporter.service_path_unavailable_reason().is_some()) {
        return Err(AppError::BillingUnavailable);
    }
    Ok(())
}

/// Request-scoped billing ID for a direct-key streaming response and the
/// `inference-id` header value cloud-api derives from it. A stream's headers
/// leave before the provider's chat ID is known, so the usage report carries
/// this ID instead; signing and the signature cache keep the provider ID.
/// `None` for trusted callers (no reporter).
pub(crate) fn direct_stream_billing_id(
    reporter: Option<&UsageReporter>,
) -> Result<Option<(String, uuid::Uuid)>, AppError> {
    ensure_direct_billing_available(reporter)?;
    if reporter.is_none() {
        return Ok(None);
    }
    let billing_id = format!("stream-{}", uuid::Uuid::new_v4().simple());
    let inference_id = inference_id_for(&billing_id);
    Ok(Some((billing_id, inference_id)))
}

/// Build the body for an input-token-billed, output-less kind
/// (`embedding`/`rerank`/`score`): the input token count comes from the
/// top-level `usage.prompt_tokens`, and only that count is reported under
/// the given `inference_type` label.
fn input_only_usage_body(
    type_label: &str,
    response_data: &serde_json::Value,
    model_name: &str,
    id: &str,
) -> Option<serde_json::Value> {
    let input = response_data
        .get("usage")?
        .get("prompt_tokens")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    if input <= 0 {
        return None;
    }
    Some(serde_json::json!({
        "type": type_label,
        "model": model_name,
        "input_tokens": input,
        "id": id,
    }))
}

/// Engine-only image diagnostics are not part of the customer response.
fn remove_image_diagnostics(response_data: &mut serde_json::Value) {
    fn remove_fields(value: &mut serde_json::Value) {
        if let Some(object) = value.as_object_mut() {
            for field in ["file_path", "peak_memory_mb", "inference_time_s"] {
                object.remove(field);
            }
        }
    }
    remove_fields(response_data);
    if let Some(items) = response_data.get_mut("data").and_then(|v| v.as_array_mut()) {
        for item in items {
            remove_fields(item);
        }
    }
}

fn set_direct_response_model(response_data: &mut serde_json::Value, opts: &ProxyOpts) {
    if opts.usage_reporter.is_none() {
        return;
    }
    if let Some(object) = response_data.as_object_mut() {
        if matches!(opts.usage_type, UsageType::ChatCompletion) || object.contains_key("model") {
            object.insert(
                "model".to_string(),
                serde_json::Value::String(opts.model_name.clone()),
            );
        }
    }
}

/// Report chat-completion usage when both cumulative token counts and a
/// provider response ID are available. Missing pieces become explicit terminal
/// outcomes instead of silent gaps in the direct-key reporting funnel.
pub(crate) fn report_chat_usage_if_present(
    reporter: &UsageReporter,
    usage: Option<(i64, i64)>,
    response_id: Option<&str>,
) -> bool {
    let Some((input, output)) = usage else {
        record_usage_report_outcome(reporter, UsageReportOutcome::MissingBillableUsage, None);
        warn!(
            request_id = %reporter.request_id.as_deref().unwrap_or(""),
            org_id = %reporter.org_id.as_deref().unwrap_or(""),
            workspace_id = %reporter.workspace_id.as_deref().unwrap_or(""),
            api_key_id = %reporter.api_key_id.as_deref().unwrap_or(""),
            model = %reporter.model_name,
            auth_path = reporter.request_source.auth_path.as_label(),
            ingress_route = reporter.request_source.ingress_route.as_label(),
            "Skipping direct-key usage report: no cumulative token usage was observed"
        );
        return false;
    };
    let Some(id) = response_id else {
        record_usage_report_outcome(reporter, UsageReportOutcome::MissingResponseId, None);
        warn!(
            request_id = %reporter.request_id.as_deref().unwrap_or(""),
            org_id = %reporter.org_id.as_deref().unwrap_or(""),
            workspace_id = %reporter.workspace_id.as_deref().unwrap_or(""),
            api_key_id = %reporter.api_key_id.as_deref().unwrap_or(""),
            model = %reporter.model_name,
            input_tokens = input,
            output_tokens = output,
            auth_path = reporter.request_source.auth_path.as_label(),
            ingress_route = reporter.request_source.ingress_route.as_label(),
            "Skipping direct-key usage report: provider response ID was not observed"
        );
        return false;
    };

    let body = serde_json::json!({
        "type": "chat_completion",
        "model": reporter.model_name,
        "input_tokens": input,
        "output_tokens": output,
        "id": id,
    });
    spawn_usage_report(reporter, body);
    true
}

/// Report token usage to cloud-api when a streaming response finalizes — even if
/// it did NOT complete cleanly (client disconnect, upstream error, or no `[DONE]`).
/// Billing must not depend on a clean `[DONE]`: the tokens were
/// already produced. The caller keeps signing/caching gated on clean completion;
/// a partial response cannot be verified, but it was still billed.
///
/// The reporter only exists for direct `sk-` requests
/// (`RequireAuth.cloud_api_key`); cloud-api's own `InterceptStream` is not in
/// that path, so this is the sole biller and there is no double-billing.
pub(crate) fn report_stream_usage_on_finalize(
    usage_reporter: &Option<UsageReporter>,
    usage: Option<((i64, i64), Option<i64>)>,
    billing_id: Option<&str>,
    completed_cleanly: bool,
    log_ids: (&str, &str, &str),
) {
    let (log_request_id, log_org_id, log_workspace_id) = log_ids;
    let Some(reporter) = usage_reporter else {
        return;
    };
    match (usage, billing_id) {
        (Some(((input, output), cache_read_tokens)), Some(id))
            if input >= 0 && output >= 0 && (input > 0 || output > 0) =>
        {
            let body = serde_json::json!({
                "type": "chat_completion",
                "model": reporter.model_name,
                "input_tokens": input,
                "output_tokens": output,
                "cache_read_tokens": cache_read_tokens.unwrap_or(0).clamp(0, input),
                "id": id,
            });
            spawn_usage_report(reporter, body);
            if !completed_cleanly {
                info!(
                    request_id = %log_request_id,
                    org_id = %log_org_id,
                    workspace_id = %log_workspace_id,
                    input_tokens = input,
                    output_tokens = output,
                    "Reported usage for interrupted stream"
                );
            }
        }
        // Missing or invalid usage is recorded without sending a report.
        (usage, billing_id) => {
            let valid_usage = usage.map(|(usage, _)| usage).filter(|(input, output)| {
                *input >= 0 && *output >= 0 && (*input > 0 || *output > 0)
            });
            report_chat_usage_if_present(reporter, valid_usage, billing_id);
        }
    }
}

/// Complete a usage event for cloud-api's `/v1/internal/usage`: the subject
/// identity it attributes the usage to (`organization_id`, `workspace_id`,
/// `api_key_id`) and, when the deployment has one, the top-level
/// `discount_to_user` it bills at, the same value `/v1/models` publishes.
/// Pure (no I/O) so it can be unit-tested. `spawn_usage_report` calls it only
/// after `service_path_unavailable_reason` confirmed all three identity fields
/// are present. A body that is not a JSON object is left untouched and its
/// JSON kind returned, so the caller can drop it.
pub(crate) fn complete_usage_body(
    reporter: &UsageReporter,
    body: &mut serde_json::Value,
) -> Result<(), &'static str> {
    let map = match body {
        serde_json::Value::Object(map) => map,
        serde_json::Value::Null => return Err("null"),
        serde_json::Value::Bool(_) => return Err("bool"),
        serde_json::Value::Number(_) => return Err("number"),
        serde_json::Value::String(_) => return Err("string"),
        serde_json::Value::Array(_) => return Err("array"),
    };
    let identity = [
        ("organization_id", &reporter.org_id),
        ("workspace_id", &reporter.workspace_id),
        ("api_key_id", &reporter.api_key_id),
    ];
    for (field, value) in identity {
        if let Some(value) = value {
            map.insert(field.to_string(), serde_json::Value::String(value.clone()));
        }
    }
    if let Some(discount) = reporter.discount_to_user {
        map.insert(
            "discount_to_user".to_string(),
            serde_json::Value::from(discount),
        );
    }
    Ok(())
}

/// Fire-and-forget POST of a usage event to cloud-api's `/v1/internal/usage`
/// (service-token authenticated). The legacy `sk-`-authenticated `/v1/usage`
/// endpoint has been removed from cloud-api, so when the service-token path is
/// unavailable (missing usage token or identity fields) we log an error and
/// skip — never post to the deleted endpoint.
///
/// The report is checked and completed here and then handed to the process's
/// `UsageReportDelivery`, which sends it off the request path: once, with a
/// 5 second timeout, unless `VLLM_PROXY_USAGE_REPORT_*` says otherwise.
pub(crate) fn spawn_usage_report(reporter: &UsageReporter, mut body: serde_json::Value) {
    if let Some(outcome) = reporter.service_path_unavailable_reason() {
        record_usage_report_outcome(reporter, outcome, None);
        // No fallback exists anymore. This is a misconfiguration (usage token
        // not set) or an auth response missing identity fields — surface it
        // loudly rather than silently dropping billing.
        error!(
            has_usage_token = reporter.cloud_api_usage_token.is_some(),
            has_org = reporter.org_id.is_some(),
            has_workspace = reporter.workspace_id.is_some(),
            has_api_key_id = reporter.api_key_id.is_some(),
            request_id = %reporter.request_id.as_deref().unwrap_or(""),
            org_id = %reporter.org_id.as_deref().unwrap_or(""),
            workspace_id = %reporter.workspace_id.as_deref().unwrap_or(""),
            api_key_id = %reporter.api_key_id.as_deref().unwrap_or(""),
            model = %reporter.model_name,
            auth_path = reporter.request_source.auth_path.as_label(),
            ingress_route = reporter.request_source.ingress_route.as_label(),
            outcome = outcome.as_label(),
            "Skipping usage report: service-token path unavailable and the legacy \
             /v1/usage endpoint is removed — usage NOT billed"
        );
        return;
    }

    // Add the subject identity cloud-api's `/v1/internal/usage` handler
    // attributes the usage to, and the configured discount.
    if let Err(body_kind) = complete_usage_body(reporter, &mut body) {
        record_usage_report_outcome(reporter, UsageReportOutcome::InvalidBody, None);
        // Today every call site builds the body via `serde_json::json!({…})`
        // so it's always an object. Guard against a future caller passing
        // something else: drop the report rather than send un-attributable
        // bytes to cloud-api, which would silently fail to write a usage row.
        warn!(
            body_kind = %body_kind,
            request_id = %reporter.request_id.as_deref().unwrap_or(""),
            org_id = %reporter.org_id.as_deref().unwrap_or(""),
            workspace_id = %reporter.workspace_id.as_deref().unwrap_or(""),
            api_key_id = %reporter.api_key_id.as_deref().unwrap_or(""),
            model = %reporter.model_name,
            auth_path = reporter.request_source.auth_path.as_label(),
            ingress_route = reporter.request_source.ingress_route.as_label(),
            "Skipping usage report: body is not a JSON object — identity fields \
             can't be injected, refusing to send unattributable report"
        );
        return;
    }

    // Serialized once: a retry sends exactly the bytes of the first attempt.
    let payload = match serde_json::to_vec(&body) {
        Ok(payload) => bytes::Bytes::from(payload),
        Err(_error) => {
            record_usage_report_outcome(reporter, UsageReportOutcome::InvalidBody, None);
            warn!(
                request_id = %reporter.request_id.as_deref().unwrap_or(""),
                org_id = %reporter.org_id.as_deref().unwrap_or(""),
                workspace_id = %reporter.workspace_id.as_deref().unwrap_or(""),
                api_key_id = %reporter.api_key_id.as_deref().unwrap_or(""),
                model = %reporter.model_name,
                auth_path = reporter.request_source.auth_path.as_label(),
                ingress_route = reporter.request_source.ingress_route.as_label(),
                "Skipping usage report: body could not be serialized"
            );
            return;
        }
    };
    reporter.delivery.submit(crate::usage_report::Job {
        body: payload,
        completed_at: std::time::Instant::now(),
        emitted_at: std::time::SystemTime::now(),
        reporter: reporter.clone(),
    });
}

/// Options for proxy requests that need signing.
pub struct ProxyOpts {
    pub signing: Arc<SigningPair>,
    pub cache: Arc<ChatCache>,
    /// Prefix for auto-generated IDs (e.g., "chatcmpl", "img", "emb").
    pub id_prefix: String,
    /// Model name included in the signed text.
    pub model_name: String,
    /// `model` label of the completed-request metrics: `None` unless
    /// `model_name` is an entry of a model list (`model_metrics.rs`).
    pub model_label: crate::model_metrics::ModelLabel,
    /// Gateway list mode: what a stream that fails after its 200 is counted
    /// under (`model_metrics::count_stream_error`). `None` for a process that
    /// serves one model and on every route but chat/completions.
    pub model_request: Option<crate::model_metrics::ModelRequest>,
    /// If set, report usage to the cloud API after a successful response.
    pub usage_reporter: Option<UsageReporter>,
    /// What kind of usage to extract from the response.
    pub usage_type: UsageType,
    /// Pre-computed SHA-256 hex hash of the original request body.
    /// When set, this hash is used in the signature instead of hashing the
    /// (possibly decrypted/modified) body that is forwarded to the backend.
    /// This matches the Python proxy behavior where signatures cover the
    /// original client-sent body, not the decrypted version.
    pub request_hash: Option<String>,
    /// Applied to response JSON after signing, before sending to client.
    pub response_transform: Option<crate::encryption::ResponseTransform>,
    /// Applied to each SSE chunk JSON before forwarding to client.
    pub chunk_transform: Option<crate::encryption::ChunkTransform>,
    /// Optional terminal SSE event builder emitted immediately before `[DONE]`
    /// (used by E2EE v4 to emit the authenticated `encrypted_end` frame).
    pub stream_end_transform: Option<crate::encryption::StreamEndTransform>,
    /// Optional active E2EE session handle used to commit replay nonces at
    /// dispatch / generation boundaries so post-generation errors never release
    /// a consumed nonce.
    pub replay_enc: Option<crate::encryption::ActiveEncryption>,
    /// RAII guard for backend connection tracking. For streaming requests,
    /// this is moved into the spawned task so active_conns stays incremented
    /// for the full duration of the stream (not just until the handler returns).
    pub backend_guard: Option<crate::backend_pool::BackendGuard>,
    /// Maximum idle time between upstream SSE chunks. Zero disables the
    /// watchdog. Kept per-request so routes can apply the configured value to
    /// both native streaming and internally reassembled JSON requests.
    pub stream_idle_timeout_secs: u64,
    /// Emit `: keep-alive` SSE comments to the client whenever the upstream
    /// stream has been silent for this many seconds (0 = off). Comments are
    /// not part of the signed/hashed response bytes.
    pub sse_keepalive_secs: u64,
    /// See `Config::map_queue_full_to_429`.
    pub map_queue_full_to_429: bool,
    /// See `Config::stream_error_peek_ms` (streaming requests only).
    pub stream_error_peek_ms: u64,
    /// See `Config::stream_commit_ms` (streaming requests only).
    pub stream_commit_ms: u64,
    /// Shape of the reassembled response when forwarding an SSE stream as
    /// a non-streaming JSON body. Defaults to `ChatCompletion`; the
    /// `/v1/completions` route sets this to `TextCompletion`.
    pub response_shape: ResponseShape,
    /// Tracing correlation IDs (request_id / org_id / workspace_id) parsed by
    /// `request_id_middleware`. When `Some`, the corresponding headers are
    /// forwarded to the upstream engine and emitted on the per-request log
    /// line. Direct completion and authenticated passthrough routes pass the selected
    /// request ID; tenant IDs appear only on trusted config-token paths.
    pub tracing_ids: Option<TracingIds>,
    /// Optional vLLM data-parallel engine rank. Chat routes derive this from a
    /// stable conversation prefix when `VLLM_DATA_PARALLEL_SIZE` is configured.
    pub upstream_data_parallel_rank: Option<usize>,
    /// Lane admission permit (gateway mode, `admission.rs`). Holds one budget
    /// slot until the response is complete; the streaming path moves it into
    /// the pump task next to `backend_guard`. `None` when admission is off.
    pub admission: Option<crate::admission::Permit>,
    /// Retry once on another healthy backend when the connection to the
    /// chosen one fails before anything was sent (`VLLM_BACKEND_CONNECT_FAILOVER`).
    pub connect_failover: Option<ConnectFailover>,
    /// Deadline for the upstream's first event (gateway mode,
    /// `VLLM_PROXY_FIRST_TOKEN_DEADLINE_MS`). `Some` replaces the commit
    /// window for this streaming request: the handler waits for the upstream
    /// verdict until the deadline and refuses with 429 rather than commit a
    /// 200 the caller is about to cancel. `None` everywhere else.
    pub first_token_deadline: Option<FirstTokenDeadline>,
}

/// A streaming request's first-token deadline, built once per request by the
/// route (`proxy::first_token_deadline`).
#[derive(Clone, Copy, Debug)]
pub struct FirstTokenDeadline {
    /// Arrival at the proxy, so authentication and pre-dispatch validation
    /// count against the deadline (`RequestStart`). A connection fail-over
    /// does not restart it: the caller's clock does not restart either.
    pub started_at: std::time::Instant,
    /// The computed budget: base + slope × estimated prompt tokens.
    pub budget: std::time::Duration,
    /// The estimate the budget was computed from, for the refusal log line.
    pub estimated_tokens: u64,
    /// `Retry-After` value on the refusal.
    pub retry_after_secs: u64,
    /// `model` label of the refusal counter (`model_metrics.rs`).
    pub model: crate::model_metrics::ModelLabel,
}

impl FirstTokenDeadline {
    /// What is left of the budget, or `None` once it has passed.
    fn remaining(&self) -> Option<std::time::Duration> {
        self.budget.checked_sub(self.started_at.elapsed())
    }

    fn expired(&self) -> bool {
        self.remaining().is_none()
    }

    /// The 429 the caller gets instead of a 200 it would have cancelled.
    fn refusal(&self) -> AppError {
        crate::model_metrics::model_counter!(self.model, "first_token_deadline_refusals_total")
            .increment(1);
        info!(
            model = self.model,
            deadline_ms = self.budget.as_millis() as u64,
            waited_ms = self.started_at.elapsed().as_millis() as u64,
            estimated_tokens = self.estimated_tokens,
            "First-token deadline passed, refusing"
        );
        AppError::Overloaded {
            reason: "first_token_deadline",
            retry_after_secs: self.retry_after_secs,
        }
    }
}

/// Settle a first-token deadline that has just passed against a verdict the
/// streaming task may be handing over at that very moment, and say which one
/// won: `Some(verdict)` means the upstream did (the task is past its hand-off
/// and already pumping the stream, so the request is served), `None` means the
/// request is refused.
///
/// The closing of the channel is what makes the election atomic — the timeout
/// alone is not enough, because the task's `send` can still succeed between
/// the receiver's last poll and the handler giving up. After `close()` every
/// `send` fails, and `try_recv` still returns a value sent before it. The flag
/// is stored first so a failing `send` always observes it: the task then drops
/// the upstream attempt instead of reading the drop as a client disconnect.
///
/// The flag needs its own fence: `close()` publishes with a relaxed store, so
/// seeing the channel closed is not on its own an acquire of the store above
/// it. Both sides fence (`deadline_refused` on the task side), which orders
/// the two in the global `SeqCst` order whatever the target.
fn elect_over_deadline(
    start_rx: &mut tokio::sync::oneshot::Receiver<Result<(), AppError>>,
    refused: &std::sync::atomic::AtomicBool,
) -> Option<Result<(), AppError>> {
    refused.store(true, std::sync::atomic::Ordering::SeqCst);
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    start_rx.close();
    start_rx.try_recv().ok()
}

/// Whether the handler gave up on this request's first-token deadline. The
/// fence is the other half of `elect_over_deadline`'s.
fn deadline_refused(refused: &std::sync::atomic::AtomicBool) -> bool {
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    refused.load(std::sync::atomic::Ordering::SeqCst)
}

/// The first-token deadline for a chat/completions request, or `None` when it
/// does not get one: the feature is off, the request is not a stream, or its
/// computed deadline is above the cap (those keep the commit window and the
/// keep-alives). `estimate` is the request's input estimate, already computed
/// for the tier decision. The deadline itself is a stream timing of the
/// process; `model` supplies the lane whose `Retry-After` the refusal carries.
pub fn first_token_deadline(
    state: &AppState,
    model: &crate::model_list::ModelView<'_>,
    started_at: std::time::Instant,
    estimate: Option<crate::context_tier::Estimate>,
    is_stream: bool,
) -> Option<FirstTokenDeadline> {
    if !is_stream {
        return None;
    }
    let estimated_tokens = estimate?.tokens();
    Some(FirstTokenDeadline {
        started_at,
        budget: state.config.first_token_deadline(estimated_tokens)?,
        estimated_tokens,
        // Same wait the lane's own refusals advertise; the engine's queue
        // drains in seconds.
        retry_after_secs: model
            .admission
            .config()
            .map_or(2, |config| config.retry_after.as_secs().max(1)),
        model: model.label,
    })
}

/// Where a chat/completions request may be re-sent when the connection to
/// its backend fails.
pub struct ConnectFailover {
    pub pool: Arc<crate::backend_pool::BackendPool>,
    /// Route path appended to the replacement backend's base URL.
    pub path: &'static str,
    /// Index of the backend the request is currently placed on.
    pub index: usize,
    /// Context tier the replacement must belong to (`None` = the whole pool,
    /// see `context_tier.rs`).
    pub tier: Option<crate::context_tier::ContextTier>,
    /// `Config::backend_tier_strict`: whether `tier` is re-resolved
    /// (`context_tier::recheck_restriction`) to `None` once it empties, or
    /// stays pinned so an empty tier is refused instead.
    pub strict: bool,
    /// `Config::admission_retry_after_secs`: `Retry-After` for the 503
    /// `AppError::tier_unavailable` refusal below, when admission is off and
    /// there is no `Permit` to carry it instead.
    pub retry_after_secs: u64,
    /// `Config::backend_max_inflight`: the replacement is bound like the
    /// first placement.
    pub max_conns: Option<u32>,
    /// Conversation to re-pin onto the replacement backend once it answers.
    pub affinity: Option<(
        Arc<crate::backend_affinity::BackendConversationAffinity>,
        crate::backend_affinity::ConversationKey,
    )>,
}

fn build_upstream_request(
    client: &reqwest::Client,
    url: &str,
    body: Bytes,
    opts: &ProxyOpts,
) -> reqwest::RequestBuilder {
    let req = apply_tracing_headers(
        client
            .post(url)
            .header("content-type", "application/json")
            .header("accept", "text/event-stream"),
        opts.tracing_ids.as_ref(),
    );
    apply_data_parallel_rank_header(req, opts.upstream_data_parallel_rank).body(body)
}

fn upstream_unreachable() -> AppError {
    AppError::UpstreamParsed {
        status: StatusCode::BAD_GATEWAY,
        message: "No inference backend is reachable".to_string(),
        error_type: "upstream_unreachable".to_string(),
    }
}

/// A request that never got a response: a connection that could not be
/// established is 502, a timeout 504; anything else stays a generic 500.
fn transport_error(error: reqwest::Error) -> AppError {
    if error.is_connect() {
        upstream_unreachable()
    } else if error.is_timeout() {
        AppError::UpstreamParsed {
            status: StatusCode::GATEWAY_TIMEOUT,
            message: "Upstream request timed out".to_string(),
            error_type: "upstream_request_timeout".to_string(),
        }
    } else {
        AppError::Internal(error.into())
    }
}

fn mark_backend_unreachable(pool: &crate::backend_pool::BackendPool, index: usize) {
    // Nothing listens there right now: take it out of rotation until the
    // health checker sees it answer again.
    if let Some(backend) = pool.backends().get(index) {
        if backend
            .healthy
            .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            warn!(
                backend = %sanitized_upstream_url_for_logs(&backend.base_url),
                "Backend marked unhealthy after a connection failure"
            );
        }
    }
}

/// Send the request to `url`. When the connection fails before anything was
/// sent and `opts.connect_failover` is set, retry once on another healthy
/// backend: `url` and `opts.backend_guard` then point at the replacement.
/// Nothing else is retried here — an HTTP error, queue-full included, means
/// the engine saw the request and the caller decides.
async fn send_upstream(
    client: &reqwest::Client,
    url: &mut String,
    body: Bytes,
    opts: &mut ProxyOpts,
    endpoint: &'static str,
) -> Result<reqwest::Response, AppError> {
    let upstream_start = std::time::Instant::now();
    // The lane's time-to-first-token clock starts here. The engine sends the
    // SSE response headers only once it has something to say, so measuring
    // from the response would skip exactly the wait we care about: queueing
    // and prefill. Idempotent, so a fail-over keeps the original start.
    if let Some(permit) = opts.admission.as_ref() {
        permit.mark_dispatched();
    }
    let first = build_upstream_request(client, url, body.clone(), opts)
        .send()
        .await;
    let response = match first {
        Ok(response) => response,
        Err(error) if error.is_connect() && opts.connect_failover.is_some() => {
            let (pool, path, failed, tier, strict, retry_after_secs, max_conns, affinity) = {
                let failover = opts.connect_failover.as_ref().expect("checked above");
                (
                    failover.pool.clone(),
                    failover.path,
                    failover.index,
                    failover.tier,
                    failover.strict,
                    failover.retry_after_secs,
                    failover.max_conns,
                    failover.affinity.clone(),
                )
            };
            mark_backend_unreachable(&pool, failed);
            // The host is out of rotation either way, but a connection that
            // failed after the request's first-token deadline is not retried
            // elsewhere: the handler has refused it, or is about to, so the
            // retry would only make another engine work for nobody.
            if opts
                .first_token_deadline
                .is_some_and(|deadline| deadline.expired())
            {
                return Err(terminal_transport_error(error, opts.admission.as_ref()));
            }
            // The failed host may have been its tier's last one: re-resolve
            // the restriction now that it is out of the rotation, so the
            // request falls back to the other tier instead of being refused
            // (non-strict). Strict mode never lifts it (see
            // `recheck_restriction`); the check below refuses instead.
            let tier =
                tier.and_then(|tier| crate::context_tier::recheck_restriction(&pool, tier, strict));
            // Re-resolve destination limits after failure. Borrowing keeps
            // configured host counts; legacy mode follows healthy counts.
            let limits = opts
                .admission
                .as_ref()
                .and_then(|permit| permit.backend_limits(&pool));
            let next = {
                let avoid = |index: usize| {
                    opts.admission
                        .as_ref()
                        .is_some_and(|permit| permit.backend_saturated(index))
                };
                let engine = |index: usize| opts.admission.as_ref().and_then(|p| p.engine(index));
                let policy = crate::backend_pool::Policy {
                    max_conns,
                    max_conns_by_backend: limits.as_deref(),
                    requested_tier: opts.admission.as_ref().map(|p| p.requested_tier()),
                    avoid: &avoid,
                    engine: &engine,
                    tier,
                    hold_pin_at_limit: false,
                };
                pool.select_excluding(failed, &policy)
            };
            let Some(next) = next else {
                // Strict mode kept `tier` pinned above even though it is now
                // empty: a healthy host elsewhere in the pool is not
                // somewhere this request may go. Refuse deterministically
                // rather than falling through to the generic host-share or
                // exhausted cases below, which would either misreport the
                // reason or (admission off) return a 502 that counts against
                // upstream uptime the way a 429/503 does not.
                //
                // Gated on `strict` explicitly, not just on `tier` being
                // `Some`: non-strict already lifts `tier` to `None` above
                // whenever `recheck_restriction` saw the tier empty, but a
                // concurrent request can empty it again between that check
                // and `select_excluding` above, which would otherwise trip
                // this block in non-strict mode too and refuse instead of
                // falling through to the pre-existing host-share/exhausted
                // handling below.
                if strict && tier.is_some_and(|t| pool.healthy_count_in(Some(t)) == 0) {
                    crate::model_metrics::model_counter!(pool.model(), "backend_failover_total", "outcome" => "refused")
                        .increment(1);
                    warn!(
                        tier = tier.map_or("none", crate::context_tier::ContextTier::as_str),
                        backend = %sanitized_upstream_url_for_logs(url),
                        "Context tier has no healthy backend after fail-over, refusing"
                    );
                    return Err(match opts.admission.as_ref() {
                        Some(permit) => {
                            permit.abandon();
                            AppError::from(permit.reject_tier_unavailable())
                        }
                        None => AppError::tier_unavailable(retry_after_secs),
                    });
                }
                if pool.has_healthy_other_than(failed) {
                    if let Some(permit) = opts.admission.as_ref() {
                        // Somewhere to go, but every candidate is at its share
                        // or steered around: that is admission, not an outage.
                        // Nothing waited on an engine here either.
                        permit.abandon();
                        return Err(AppError::from(permit.reject_host_share()));
                    }
                    if max_conns.is_some() {
                        // Pool proxy bounded per backend (`VLLM_BACKEND_MAX_INFLIGHT`)
                        // and every other healthy backend is at the bound: the
                        // same 429 the first placement gives when all are full,
                        // not a 502 that counts against upstream uptime.
                        crate::model_metrics::model_counter!(pool.model(), "backend_failover_total", "outcome" => "refused")
                            .increment(1);
                        crate::model_metrics::model_counter!(pool.model(), "admission_rejections_total", "reason" => "host_share")
                            .increment(1);
                        return Err(AppError::Overloaded {
                            reason: "host_share",
                            retry_after_secs,
                        });
                    }
                }
                crate::model_metrics::model_counter!(pool.model(), "backend_failover_total", "outcome" => "exhausted").increment(1);
                warn!(
                    backend = %sanitized_upstream_url_for_logs(url),
                    error_kind = "connect",
                    "Backend unreachable and no other healthy backend to fail over to"
                );
                abandon_without_dispatch(opts.admission.as_ref());
                return Err(upstream_unreachable());
            };
            if next.backend.tier == crate::context_tier::ContextTier::Base {
                if let Some(permit) = opts.admission.as_ref() {
                    if let Err(rejected) = permit.count_as_base() {
                        permit.abandon();
                        return Err(AppError::from(rejected));
                    }
                }
            }
            crate::model_metrics::model_counter!(pool.model(), "backend_failover_total", "outcome" => "retried").increment(1);
            warn!(
                failed_backend = %sanitized_upstream_url_for_logs(url),
                next_backend = %sanitized_upstream_url_for_logs(&next.backend.base_url),
                error_kind = "connect",
                "Backend unreachable, failing over"
            );
            *url = next.backend.url(path);
            if let Some(failover) = opts.connect_failover.as_mut() {
                failover.index = next.index;
            }
            if let Some(permit) = opts.admission.as_ref() {
                permit.attach_backend(next.index);
            }
            opts.backend_guard = Some(next.guard);
            match build_upstream_request(client, url, body, opts).send().await {
                Ok(response) => {
                    if let Some((affinity, key)) = affinity {
                        // Later turns follow the request, not the dead host.
                        affinity.repin(key, next.index);
                    }
                    response
                }
                Err(error) if error.is_connect() => {
                    mark_backend_unreachable(&pool, next.index);
                    crate::model_metrics::model_counter!(pool.model(), "backend_failover_total", "outcome" => "exhausted")
                        .increment(1);
                    warn!(
                        backend = %sanitized_upstream_url_for_logs(url),
                        error_kind = "connect",
                        "Fail-over backend unreachable too"
                    );
                    abandon_without_dispatch(opts.admission.as_ref());
                    return Err(upstream_unreachable());
                }
                Err(error) => {
                    if !error.is_connect() {
                        if let Some(ref enc) = opts.replay_enc {
                            enc.commit_replay();
                        }
                    }
                    return Err(terminal_transport_error(error, opts.admission.as_ref()));
                }
            }
        }
        Err(error) => {
            if !error.is_connect() {
                if let Some(ref enc) = opts.replay_enc {
                    enc.commit_replay();
                }
            }
            return Err(terminal_transport_error(error, opts.admission.as_ref()));
        }
    };
    metrics::histogram!("upstream_request_duration_seconds", "endpoint" => endpoint)
        .record(upstream_start.elapsed().as_secs_f64());
    Ok(response)
}

/// A connection that was never established means the request did not wait on
/// an engine: no time-to-first-token observation for it.
fn abandon_without_dispatch(permit: Option<&crate::admission::Permit>) {
    if let Some(permit) = permit {
        permit.abandon();
    }
}

/// Classify a transport failure and keep the admission observation honest: a
/// connect failure is not a wait on an engine, a timeout is.
fn terminal_transport_error(
    error: reqwest::Error,
    permit: Option<&crate::admission::Permit>,
) -> AppError {
    if error.is_connect() {
        abandon_without_dispatch(permit);
    }
    transport_error(error)
}

/// The engine answered a lane request with an error instead of generating:
/// no TTFT observation for it, and an admission rejection (queue full,
/// priority abort) tells the admission controller which backend is saturated.
/// A 429 whose parsed error type is exactly `overloaded` (the shape of
/// `AppError::Overloaded`, which a CVM proxy answers with when it is full)
/// counts as one too. `status` and `error_type` are `None` for an SSE error
/// event, which has no HTTP status of its own.
fn note_engine_error(
    permit: Option<&crate::admission::Permit>,
    message: Option<&str>,
    status: Option<u16>,
    error_type: Option<&str>,
) {
    let Some(permit) = permit else {
        return;
    };
    permit.abandon();
    if message.is_some_and(message_is_queue_full) || is_overloaded_rejection(status, error_type) {
        permit.observe_backpressure();
    }
}

fn is_overloaded_rejection(status: Option<u16>, error_type: Option<&str>) -> bool {
    status == Some(429) && error_type == Some("overloaded")
}

/// Apply upstream tracing headers to a `reqwest::RequestBuilder`. No-op when
/// `tracing_ids` is `None`.
pub(crate) fn apply_tracing_headers(
    mut req: reqwest::RequestBuilder,
    tracing_ids: Option<&TracingIds>,
) -> reqwest::RequestBuilder {
    let Some(ids) = tracing_ids else {
        return req;
    };
    for (k, v) in ids.upstream_headers() {
        req = req.header(k, v);
    }
    req
}

/// Apply vLLM's request-scoped data-parallel rank override. The proxy derives
/// this value itself; it is never copied from an untrusted client header.
pub(crate) fn apply_data_parallel_rank_header(
    req: reqwest::RequestBuilder,
    rank: Option<usize>,
) -> reqwest::RequestBuilder {
    let Some(rank) = rank else {
        return req;
    };
    metrics::counter!(
        "vllm_dp_affinity_requests_total",
        "rank" => rank.to_string()
    )
    .increment(1);
    req.header(
        crate::vllm_dp_affinity::DATA_PARALLEL_RANK_HEADER,
        rank.to_string(),
    )
}

/// Owned `(request_id, org_id, workspace_id)` strings for emission on the
/// per-request log line. Each value defaults to `""` when absent — matches the
/// pre-refactor behavior so existing Datadog queries keep working.
fn log_ids_or_empty(tracing_ids: &Option<TracingIds>) -> (String, String, String) {
    match tracing_ids {
        Some(ids) => (
            ids.request_id.clone(),
            ids.org_id_or_empty().to_string(),
            ids.workspace_id_or_empty().to_string(),
        ),
        None => (String::new(), String::new(), String::new()),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RequestMetricLabels {
    pub(crate) auth_path: &'static str,
    pub(crate) ingress_route: &'static str,
    pub(crate) tenant_context: &'static str,
    pub(crate) request_id_origin: &'static str,
    pub(crate) caller: &'static str,
}

pub(crate) fn request_metric_labels(tracing_ids: Option<&TracingIds>) -> RequestMetricLabels {
    match tracing_ids {
        Some(ids) => {
            let tenant_context = match (
                ids.request_source.map(|source| source.auth_path),
                ids.org_id.is_some(),
                ids.workspace_id.is_some(),
            ) {
                (Some(crate::auth::AuthPath::CloudApiKey), true, true) => "verified",
                (Some(crate::auth::AuthPath::CloudApiKey), true, false)
                | (Some(crate::auth::AuthPath::CloudApiKey), false, true) => "verified_partial",
                (Some(crate::auth::AuthPath::TrustedConfigToken), true, _)
                | (Some(crate::auth::AuthPath::TrustedConfigToken), _, true) => "trusted_headers",
                (Some(crate::auth::AuthPath::TrustedConfigToken), false, false) => {
                    "trusted_no_tenant"
                }
                (_, false, false) => "absent",
                _ => "present_unknown",
            };
            RequestMetricLabels {
                auth_path: ids
                    .request_source
                    .map(|source| source.auth_path.as_label())
                    .unwrap_or("unknown"),
                ingress_route: ids
                    .request_source
                    .map(|source| source.ingress_route.as_label())
                    .unwrap_or("unknown"),
                tenant_context,
                request_id_origin: if ids.request_id_inbound {
                    "inbound"
                } else {
                    "generated"
                },
                caller: ids
                    .request_source
                    .map(|source| source.caller)
                    .unwrap_or(crate::auth::CALLER_UNKNOWN),
            }
        }
        None => RequestMetricLabels {
            auth_path: "unknown",
            ingress_route: "unknown",
            tenant_context: "unknown",
            request_id_origin: "unknown",
            caller: crate::auth::CALLER_UNKNOWN,
        },
    }
}

pub(crate) fn tenant_context_label(tracing_ids: Option<&TracingIds>) -> &'static str {
    request_metric_labels(tracing_ids).tenant_context
}

fn record_completed_request_metrics(
    model_label: crate::model_metrics::ModelLabel,
    labels: RequestMetricLabels,
    input_tokens: i64,
    total_duration_ms: u128,
    mode: &'static str,
) {
    let common_labels = [
        ("auth_path", labels.auth_path),
        ("ingress_route", labels.ingress_route),
        ("tenant_context", labels.tenant_context),
        ("request_id_origin", labels.request_id_origin),
        ("caller", labels.caller),
        ("mode", mode),
    ];
    let Some(model) = model_label else {
        metrics::counter!("inference_proxy_completed_requests_total", &common_labels).increment(1);
        metrics::counter!("inference_proxy_input_tokens_total", &common_labels)
            .increment(input_tokens.max(0) as u64);
        metrics::histogram!("inference_proxy_input_tokens", &common_labels)
            .record(input_tokens.max(0) as f64);
        metrics::histogram!("inference_proxy_request_duration_seconds", &common_labels)
            .record(total_duration_ms as f64 / 1_000.0);
        return;
    };
    // One entry of a model list: the same series, told apart by `model`.
    let labels = crate::model_metrics::with_model(&common_labels, model);
    metrics::counter!("inference_proxy_completed_requests_total", labels.clone()).increment(1);
    metrics::counter!("inference_proxy_input_tokens_total", labels.clone())
        .increment(input_tokens.max(0) as u64);
    metrics::histogram!("inference_proxy_input_tokens", labels.clone())
        .record(input_tokens.max(0) as f64);
    metrics::histogram!("inference_proxy_request_duration_seconds", labels)
        .record(total_duration_ms as f64 / 1_000.0);
}

/// Record one successfully finalized inference response using only bounded
/// metric dimensions. Verified tenant IDs remain structured-log fields and
/// are never copied into metric labels.
pub(crate) fn record_completed_request(
    tracing_ids: Option<&TracingIds>,
    model_name: &str,
    response_id: &str,
    input_tokens: i64,
    output_tokens: i64,
    total_duration: std::time::Duration,
    mode: &'static str,
) {
    record_completed_request_for(
        None,
        tracing_ids,
        model_name,
        response_id,
        input_tokens,
        output_tokens,
        total_duration,
        mode,
    );
}

/// `record_completed_request` with the `model` label of the metrics
/// (`ProxyOpts::model_label`): `None` everywhere but in a model list.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_completed_request_for(
    model_label: crate::model_metrics::ModelLabel,
    tracing_ids: Option<&TracingIds>,
    model_name: &str,
    _response_id: &str,
    input_tokens: i64,
    output_tokens: i64,
    total_duration: std::time::Duration,
    mode: &'static str,
) {
    let source_labels = request_metric_labels(tracing_ids);
    if let Some(ids) = tracing_ids {
        // This line stands for the request: its guard writes no other.
        ids.record.mark_completion_logged();
    }
    let total_ms = total_duration.as_millis();
    let (request_id, org_id, workspace_id) = match tracing_ids {
        Some(ids) => (
            ids.request_id.as_str(),
            ids.org_id_or_empty(),
            ids.workspace_id_or_empty(),
        ),
        None => ("", "", ""),
    };
    let upstream_request_id = tracing_ids.and_then(TracingIds::upstream_request_id_for_logs);
    record_completed_request_metrics(model_label, source_labels, input_tokens, total_ms, mode);
    info!(
        request_id = %request_id,
        org_id = %org_id,
        workspace_id = %workspace_id,
        model = %model_name.to_lowercase(),
        input_tokens,
        output_tokens,
        total_duration_ms = total_ms,
        auth_path = source_labels.auth_path,
        ingress_route = source_labels.ingress_route,
        tenant_context = source_labels.tenant_context,
        request_id_origin = source_labels.request_id_origin,
        caller = source_labels.caller,
        upstream_request_id,
        mode,
        "request completed"
    );
}

/// Proxy a non-streaming JSON request to the backend using internal streaming.
///
/// Sends the request to the backend with `stream: true` injected, consumes
/// the SSE stream to reassemble a complete non-streaming response, then signs
/// and returns it. This approach has two advantages over a plain blocking POST:
///
/// 1. **Cancellation**: When the downstream connection drops (e.g. cloud-api
///    timeout), the byte stream is dropped, closing the TCP connection to the
///    backend. The backend (SGLang/vLLM) detects the closed connection and
///    aborts generation, preventing zombie requests from consuming GPU.
///
/// 2. **Idle watchdog**: After the first upstream generation-progress event
///    arrives, a stream that stops producing further chunks fails as a typed
///    504 before any downstream response is sent. Queueing, prefill, and
///    metadata-only role events remain bounded only by the ordinary total
///    reqwest timeout. vLLM can emit the assistant role and then legitimately
///    stay byte-silent while hidden reasoning is generated.
pub async fn proxy_json_request(
    client: &reqwest::Client,
    url: &str,
    request_body: Vec<u8>,
    opts: ProxyOpts,
) -> Result<Response, AppError> {
    let encrypted = opts.response_transform.is_some();
    proxy_json_request_inner(client, url, request_body, opts)
        .await
        .map_err(|err| err.for_encrypted_request(encrypted))
}

async fn proxy_json_request_inner(
    client: &reqwest::Client,
    url: &str,
    request_body: Vec<u8>,
    mut opts: ProxyOpts,
) -> Result<Response, AppError> {
    // Hash the ORIGINAL request body for signing (before we inject stream: true).
    let request_sha256 = opts
        .request_hash
        .take()
        .unwrap_or_else(|| hex::encode(Sha256::digest(&request_body)));

    // Inject stream: true and stream_options.include_usage only for completion
    // endpoints (chat/text). Non-completion JSON routes (embeddings, rerank,
    // score, image generation) must be forwarded as native JSON.
    let forward_body = if matches!(opts.usage_type, UsageType::ChatCompletion) {
        inject_streaming(&request_body)?
    } else {
        request_body
    };

    let upstream_start = std::time::Instant::now();
    let mut url = url.to_string();
    let response = send_upstream(
        client,
        &mut url,
        Bytes::from(forward_body),
        &mut opts,
        "json_via_stream",
    )
    .await?;

    let status = response.status();
    if !status.is_success() {
        let body = response.bytes().await.unwrap_or_else(|_| Bytes::from("{}"));
        let info = log_upstream_error(status, &url, &body, opts.tracing_ids.as_ref());
        note_engine_error(
            opts.admission.as_ref(),
            info.as_ref().map(|i| i.message.as_str()),
            Some(status.as_u16()),
            info.as_ref().map(|i| i.error_type.as_str()),
        );
        let effective =
            effective_error_status(status.as_u16(), info.as_ref(), opts.map_queue_full_to_429);
        if !is_pre_execution_upstream_status(effective) {
            if let Some(ref enc) = opts.replay_enc {
                enc.commit_replay();
            }
        }
        return Err(AppError::Upstream {
            status: effective,
            body,
        });
    }

    // Check if the backend actually returned SSE. Some backends may ignore
    // stream: true and return a plain JSON response (e.g. non-chat endpoints
    // routed here, or backends that don't support streaming). In that case,
    // fall back to the original non-streaming flow.
    let is_sse = content_type_is_event_stream(response.headers());

    let mut response_data = if is_sse {
        // Consume the SSE stream and reassemble into a non-streaming response.
        let mut assembler = StreamingResponseAssembler::new(opts.response_shape);
        let mut stream_parser = SseParser::new();
        {
            use futures_util::StreamExt;
            let mut byte_stream = std::pin::pin!(response.bytes_stream());
            let mut received_upstream_progress = false;
            loop {
                let next_chunk = if opts.stream_idle_timeout_secs == 0
                    || !received_upstream_progress
                {
                    byte_stream.next().await
                } else {
                    match tokio::time::timeout(
                        std::time::Duration::from_secs(opts.stream_idle_timeout_secs),
                        byte_stream.next(),
                    )
                    .await
                    {
                        Ok(chunk) => chunk,
                        Err(_) => {
                            let tenant_context = tenant_context_label(opts.tracing_ids.as_ref());
                            metrics::counter!(
                                "upstream_stream_incomplete_total",
                                "reason" => "idle_timeout",
                                "mode" => "json_via_stream",
                                "tenant_context" => tenant_context
                            )
                            .increment(1);
                            let (request_id, org_id, workspace_id) =
                                log_ids_or_empty(&opts.tracing_ids);
                            warn!(
                                request_id = %request_id,
                                org_id = %org_id,
                                workspace_id = %workspace_id,
                                model = %opts.model_name.to_lowercase(),
                                timeout_secs = opts.stream_idle_timeout_secs,
                                "Upstream SSE stream exceeded the idle timeout"
                            );
                            if let Some(ref enc) = opts.replay_enc {
                                enc.commit_replay();
                            }
                            return Err(AppError::UpstreamParsed {
                                status: StatusCode::GATEWAY_TIMEOUT,
                                message: "Upstream response stream timed out".to_string(),
                                error_type: "upstream_stream_idle_timeout".to_string(),
                            });
                        }
                    }
                };
                let Some(chunk) = next_chunk else {
                    break;
                };
                let chunk = chunk.map_err(|e| {
                    if let Some(ref enc) = opts.replay_enc {
                        enc.commit_replay();
                    }
                    if e.is_timeout() {
                        AppError::UpstreamParsed {
                            status: StatusCode::GATEWAY_TIMEOUT,
                            message: "Upstream response stream timed out".to_string(),
                            error_type: "upstream_request_timeout".to_string(),
                        }
                    } else {
                        AppError::Internal(e.into())
                    }
                })?;
                received_upstream_progress |= stream_parser.process_chunk(&chunk);
                if let Some(error) = stream_parser.take_error_event() {
                    note_engine_error(
                        opts.admission.as_ref(),
                        error.get("message").and_then(|m| m.as_str()),
                        None,
                        None,
                    );
                }
                if stream_parser.seen_generation_output {
                    if let Some(ref enc) = opts.replay_enc {
                        enc.commit_replay();
                    }
                    if let Some(permit) = opts.admission.as_ref() {
                        permit.observe_generation_started();
                    }
                }
                assembler.process_chunk(&chunk);
            }
        }
        stream_parser.finish();
        // If the stream surfaced an upstream error chunk (e.g. SGLang queue-full
        // abort), propagate it as a real upstream error. Otherwise the empty
        // `choices: []` final chunk would be signed and returned as HTTP 200,
        // hiding the failure from cloud-api's retry logic.
        if let Some(err) = assembler.take_error() {
            let status_code = err
                .get("code")
                .and_then(|v| v.as_u64())
                .and_then(|c| u16::try_from(c).ok())
                .and_then(|c| StatusCode::from_u16(c).ok())
                .unwrap_or(StatusCode::BAD_GATEWAY);
            let body_bytes = Bytes::from(
                serde_json::to_vec(&serde_json::json!({ "error": err }))
                    .map_err(|e| AppError::Internal(e.into()))?,
            );
            let reqwest_status = reqwest::StatusCode::from_u16(status_code.as_u16())
                .unwrap_or(reqwest::StatusCode::BAD_GATEWAY);
            let info =
                log_upstream_error(reqwest_status, &url, &body_bytes, opts.tracing_ids.as_ref());
            note_engine_error(
                opts.admission.as_ref(),
                info.as_ref().map(|i| i.message.as_str()),
                Some(status_code.as_u16()),
                info.as_ref().map(|i| i.error_type.as_str()),
            );
            let mut effective = effective_error_status(
                status_code.as_u16(),
                info.as_ref(),
                opts.map_queue_full_to_429,
            );
            if opts.replay_enc.is_some()
                && stream_parser.seen_generation_output
                && is_pre_execution_upstream_status(effective)
            {
                // Generation already produced output and committed the v4
                // replay nonce. Never surface a retryable 429/503 (or
                // pre-execution 4xx) that could cause a caller or gateway to
                // execute the same request on another proxy instance.
                effective = StatusCode::BAD_GATEWAY;
            }
            if !is_pre_execution_upstream_status(effective) {
                if let Some(ref enc) = opts.replay_enc {
                    enc.commit_replay();
                }
            }
            return Err(AppError::Upstream {
                // A client media-fetch failure can arrive as an SSE error chunk
                // with code:500 + `403, message='…', url='…'` — downgrade to 400
                // here too so it isn't retried/masked as a 502 (cloud-api#606).
                status: effective,
                body: body_bytes,
            });
        }
        // Any non-error 200 SSE outcome (complete or truncated) permanently
        // commits the replay nonce before downstream transform / billing / signing.
        if let Some(ref enc) = opts.replay_enc {
            enc.commit_replay();
        }
        if (opts.stream_idle_timeout_secs > 0 || opts.response_transform.is_some())
            && !stream_parser.seen_done
        {
            metrics::counter!(
                "upstream_stream_incomplete_total",
                "reason" => "missing_done",
                "mode" => "json_via_stream",
                "tenant_context" => tenant_context_label(opts.tracing_ids.as_ref())
            )
            .increment(1);
            let (request_id, org_id, workspace_id) = log_ids_or_empty(&opts.tracing_ids);
            warn!(
                request_id = %request_id,
                org_id = %org_id,
                workspace_id = %workspace_id,
                model = %opts.model_name.to_lowercase(),
                "Upstream SSE stream ended without [DONE]"
            );
            return Err(AppError::UpstreamParsed {
                status: StatusCode::BAD_GATEWAY,
                message: "Upstream response stream ended before completion".to_string(),
                error_type: "upstream_stream_incomplete".to_string(),
            });
        }
        if stream_parser.seen_done && stream_parser.finish_reason.is_none() {
            metrics::counter!(
                "upstream_stream_incomplete_total",
                "reason" => "missing_finish_reason",
                "mode" => "json_via_stream",
                "tenant_context" => tenant_context_label(opts.tracing_ids.as_ref())
            )
            .increment(1);
            let (request_id, org_id, workspace_id) = log_ids_or_empty(&opts.tracing_ids);
            warn!(
                request_id = %request_id,
                org_id = %org_id,
                workspace_id = %workspace_id,
                model = %opts.model_name.to_lowercase(),
                "Upstream stream terminated without declaring a finish reason"
            );
        }
        assembler.into_response(&opts.id_prefix)
    } else {
        // Backend returned plain JSON — process as before.
        let response_bytes = response.bytes().await.map_err(|e| {
            if let Some(ref enc) = opts.replay_enc {
                enc.commit_replay();
            }
            AppError::Internal(e.into())
        })?;
        let mut data: serde_json::Value = serde_json::from_slice(&response_bytes).map_err(|e| {
            if let Some(ref enc) = opts.replay_enc {
                enc.commit_replay();
            }
            AppError::Internal(e.into())
        })?;
        if let Some(error) = extract_json_error(&data) {
            // An error body on a 2xx: an engine rejection, not a completion.
            let code = error
                .get("code")
                .and_then(|v| v.as_u64())
                .and_then(|c| u16::try_from(c).ok())
                .filter(|c| (400..600).contains(c))
                .unwrap_or(502);
            let info = log_upstream_error(
                reqwest::StatusCode::from_u16(code).unwrap_or(reqwest::StatusCode::BAD_GATEWAY),
                &url,
                &response_bytes,
                opts.tracing_ids.as_ref(),
            );
            note_engine_error(
                opts.admission.as_ref(),
                info.as_ref().map(|i| i.message.as_str()),
                Some(code),
                info.as_ref().map(|i| i.error_type.as_str()),
            );
            let effective = effective_error_status(code, info.as_ref(), opts.map_queue_full_to_429);
            if !is_pre_execution_upstream_status(effective) {
                if let Some(ref enc) = opts.replay_enc {
                    enc.commit_replay();
                }
            }
            return Err(AppError::Upstream {
                status: effective,
                body: response_bytes,
            });
        }
        if let Some(ref enc) = opts.replay_enc {
            enc.commit_replay();
        }
        if let Some(permit) = opts.admission.as_ref() {
            // The whole completion arrived at once: that is its generation start.
            permit.observe_generation_started();
        }
        // Generate an ID if not present or blank.
        if data
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .is_none()
        {
            let id = format!(
                "{}-{}",
                opts.id_prefix,
                &uuid::Uuid::new_v4().to_string().replace('-', "")[..24]
            );
            if let Some(obj) = data.as_object_mut() {
                obj.insert("id".to_string(), serde_json::Value::String(id));
            }
        }
        // Completion usage only: embeddings, rerank, score and image bodies
        // also land here and stay exactly as the engine sent them.
        if matches!(opts.usage_type, UsageType::ChatCompletion) {
            if let Some(usage) = data.get_mut("usage") {
                mirror_reasoning_usage(usage);
            }
        }
        data
    };

    set_direct_response_model(&mut response_data, &opts);

    // Prepare the report while plaintext usage is available. Submit it only
    // after the response has been transformed, signed, and constructed.
    let chat_id = response_data["id"].as_str().unwrap_or("").to_string();
    let prepared_usage = prepare_direct_usage(&response_data, &chat_id, &opts)?;
    if matches!(opts.usage_type, UsageType::ImageGeneration) {
        remove_image_diagnostics(&mut response_data);
    }

    // Keep plaintext usage values for bounded completion metrics after every
    // fallible transform, serialization, and signing step has succeeded.
    let input_tokens = response_data
        .pointer("/usage/prompt_tokens")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    let output_tokens = response_data
        .pointer("/usage/completion_tokens")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);

    // Apply response transform (e.g., encryption) before hashing/signing.
    if let Some(transform) = opts.response_transform.take() {
        transform(&mut response_data)?;
    }

    // Serialize with compact separators (matching Python's separators=(",",":"))
    let final_body =
        serde_json::to_string(&response_data).map_err(|e| AppError::Internal(e.into()))?;
    let response_sha256 = hex::encode(Sha256::digest(final_body.as_bytes()));

    // Sign and cache
    let text = format!("{}:{request_sha256}:{response_sha256}", opts.model_name);
    let signed = opts.signing.sign_chat(&text).map_err(|e| {
        error!(error_kind = "signing", "Signing failed");
        AppError::Internal(e)
    })?;
    let signed_json = serde_json::to_string(&signed).map_err(|e| AppError::Internal(e.into()))?;
    opts.cache.set_chat(
        &chat_id,
        &signed_json,
        signature_owner(opts.usage_reporter.as_ref()),
    );

    record_completed_request_for(
        opts.model_label,
        opts.tracing_ids.as_ref(),
        &opts.model_name,
        &chat_id,
        input_tokens,
        output_tokens,
        upstream_start.elapsed(),
        "json_via_stream",
    );

    let mut response = (
        StatusCode::OK,
        [("content-type", "application/json")],
        final_body,
    )
        .into_response();
    if let Some((inference_id, usage_body)) = prepared_usage {
        add_direct_inference_id(&mut response, Some(inference_id));
        spawn_usage_report(
            opts.usage_reporter
                .as_ref()
                .expect("prepared direct usage has a reporter"),
            usage_body,
        );
    }
    Ok(response)
}

/// Parse a JSON request body, which must be an object. The routes and
/// `inject_streaming` index the body by key, which panics on any other JSON
/// value (`[]`, `"x"`, `1`) and silently turns `null` into an object, so
/// those are a 400 here, before anything is dispatched.
pub fn parse_json_object(body: &[u8]) -> Result<serde_json::Value, AppError> {
    let json: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| AppError::BadRequest(format!("Invalid JSON: {e}")))?;
    if !json.is_object() {
        return Err(AppError::BadRequest(
            "Request body must be a JSON object".to_string(),
        ));
    }
    Ok(json)
}

/// Remove the `rid` (SGLang) and `request_id` body fields from a direct
/// `sk-` request, so the backend assigns its own id. No-op on a non-object
/// body.
pub fn strip_client_request_ids(body: &mut serde_json::Value) {
    if let Some(obj) = body.as_object_mut() {
        obj.remove("rid");
        obj.remove("request_id");
    }
}

/// Inject `"stream": true` and `"stream_options": {"include_usage": true}`
/// into a JSON request body for internal streaming.
fn inject_streaming(body: &[u8]) -> Result<Vec<u8>, AppError> {
    let mut json = parse_json_object(body)?;
    json["stream"] = true.into();
    json["stream_options"] = serde_json::json!({"include_usage": true});
    serde_json::to_vec(&json).map_err(|e| AppError::Internal(e.into()))
}

fn merge_logprobs(slot: &mut Option<serde_json::Value>, incoming: &serde_json::Value) {
    let Some(existing) = slot.as_mut().and_then(|v| v.as_object_mut()) else {
        *slot = Some(incoming.clone());
        return;
    };
    let Some(inc_obj) = incoming.as_object() else {
        *slot = Some(incoming.clone());
        return;
    };
    for key in ["content", "refusal"] {
        if let Some(inc_arr) = inc_obj.get(key).and_then(|v| v.as_array()) {
            match existing.get_mut(key).and_then(|v| v.as_array_mut()) {
                Some(ex_arr) => ex_arr.extend(inc_arr.iter().cloned()),
                None => {
                    existing.insert(key.to_string(), serde_json::Value::Array(inc_arr.clone()));
                }
            }
        }
    }
    // Text-completion logprobs (`tokens`, `token_logprobs`, `top_logprobs`, `text_offset`).
    for key in ["tokens", "token_logprobs", "top_logprobs", "text_offset"] {
        if let Some(inc_arr) = inc_obj.get(key).and_then(|v| v.as_array()) {
            match existing.get_mut(key).and_then(|v| v.as_array_mut()) {
                Some(ex_arr) => ex_arr.extend(inc_arr.iter().cloned()),
                None => {
                    existing.insert(key.to_string(), serde_json::Value::Array(inc_arr.clone()));
                }
            }
        }
    }
}

/// Reassembles streaming SSE chunks into a single non-streaming response.
///
/// Processes `data:` lines from the SSE stream. The capture rules and final
/// envelope shape depend on `shape`:
/// - `ChatCompletion`: concatenates `delta.content` / `delta.reasoning_content`,
///   merges `delta.tool_calls` by index, and emits a `chat.completion` object
///   with `choices[].message`.
/// - `TextCompletion`: concatenates `choices[].text` and emits a
///   `text_completion` object with `choices[].text`.
struct StreamingResponseAssembler {
    line_buffer: String,
    /// Trailing bytes of a character split across chunks.
    utf8_carry: Vec<u8>,
    id: Option<String>,
    model: Option<String>,
    created: Option<i64>,
    /// Per-choice state, keyed by choice index.
    choices: Vec<ChoiceAssembler>,
    usage: Option<serde_json::Value>,
    metadata: Option<serde_json::Value>,
    shape: ResponseShape,
    /// First `event["error"]` object seen in the stream. SGLang aborts (e.g.
    /// `--max-queued-requests` overflow) emit `data: {"error": {...}}` then
    /// continue with `[DONE]` plus an empty-choices/zero-usage chunk, so the
    /// upstream returns HTTP 200 with a valid SSE shape. Capturing this lets
    /// the caller surface a real upstream error instead of returning a
    /// phantom HTTP 200 + empty choices.
    error: Option<serde_json::Value>,
    /// Unknown top-level fields seen in the stream (e.g. sglang `sglext`),
    /// preserved verbatim so they survive reassembly. Last-writer-wins.
    top_extra: serde_json::Map<String, serde_json::Value>,
}

/// Accumulates delta fields for a single choice.
struct ChoiceAssembler {
    role: Option<String>,
    content: String,
    reasoning_content: String,
    tool_calls: Vec<serde_json::Value>,
    finish_reason: Option<String>,
    logprobs: Option<serde_json::Value>,
    /// Unknown per-choice and per-delta fields, preserved verbatim and emitted
    /// as choice-level siblings of `message`. This is how `delta.hidden_states`
    /// (sglang `return_hidden_states`) survives reassembly — it maps onto the
    /// native non-streaming `choices[].hidden_states`. Last-writer-wins, which
    /// for sglang is the final hidden-states chunk (last-token states), since
    /// the proxy forces `stream:true` upstream.
    extra: serde_json::Map<String, serde_json::Value>,
}

/// Appends `chunk` to `text`. A character split across chunks is held in
/// `carry` until its remaining bytes arrive; bytes that can never form a
/// character become U+FFFD.
fn push_utf8_chunk(text: &mut String, carry: &mut Vec<u8>, chunk: &[u8]) {
    let joined;
    let mut bytes: &[u8] = if carry.is_empty() {
        chunk
    } else {
        carry.extend_from_slice(chunk);
        joined = std::mem::take(carry);
        &joined
    };
    loop {
        match std::str::from_utf8(bytes) {
            Ok(valid) => {
                text.push_str(valid);
                return;
            }
            Err(error) => {
                let (valid, rest) = bytes.split_at(error.valid_up_to());
                text.push_str(std::str::from_utf8(valid).unwrap_or_default());
                match error.error_len() {
                    Some(invalid_len) => {
                        text.push(char::REPLACEMENT_CHARACTER);
                        bytes = &rest[invalid_len..];
                    }
                    None => {
                        carry.extend_from_slice(rest);
                        return;
                    }
                }
            }
        }
    }
}

/// Merge preserved unknown fields into an assembled object, without
/// overwriting fields we already populated.
fn merge_extra(target: &mut serde_json::Value, extra: serde_json::Map<String, serde_json::Value>) {
    if extra.is_empty() {
        return;
    }
    if let Some(obj) = target.as_object_mut() {
        for (k, v) in extra {
            obj.entry(k).or_insert(v);
        }
    }
}

/// Fold one chunk's `choices[].logprobs` into what the earlier chunks left.
///
/// A chunk carries the logprobs of its own tokens only, and with speculative
/// decoding one chunk is several tokens, so every array is extended, in
/// order: `content` and `refusal` (chat), `tokens`, `token_logprobs`,
/// `top_logprobs` and `text_offset` (legacy completions). `text_offset` is
/// appended as is: vLLM sends offsets from the start of the whole text, not
/// of the chunk. A non-array field takes the latest non-null value.
fn merge_logprobs(acc: &mut Option<serde_json::Value>, incoming: &serde_json::Value) {
    let (Some(serde_json::Value::Object(acc)), serde_json::Value::Object(incoming)) =
        (acc.as_mut(), incoming)
    else {
        *acc = Some(incoming.clone());
        return;
    };
    for (key, value) in incoming {
        match (acc.get_mut(key), value) {
            (_, serde_json::Value::Null) => {}
            (Some(serde_json::Value::Array(existing)), serde_json::Value::Array(more)) => {
                existing.extend(more.iter().cloned());
            }
            _ => {
                acc.insert(key.clone(), value.clone());
            }
        }
    }
}

impl StreamingResponseAssembler {
    fn new(shape: ResponseShape) -> Self {
        Self {
            line_buffer: String::new(),
            utf8_carry: Vec::new(),
            id: None,
            model: None,
            created: None,
            choices: Vec::new(),
            usage: None,
            metadata: None,
            shape,
            error: None,
            top_extra: serde_json::Map::new(),
        }
    }

    /// Returns the upstream error chunk captured during stream processing, if any.
    fn take_error(&mut self) -> Option<serde_json::Value> {
        self.error.take()
    }

    fn process_chunk(&mut self, chunk: &[u8]) {
        push_utf8_chunk(&mut self.line_buffer, &mut self.utf8_carry, chunk);

        while let Some(newline_pos) = self.line_buffer.find('\n') {
            let line_end =
                if newline_pos > 0 && self.line_buffer.as_bytes()[newline_pos - 1] == b'\r' {
                    newline_pos - 1
                } else {
                    newline_pos
                };

            let line = &self.line_buffer[..line_end];
            let data = line
                .strip_prefix("data: ")
                .or_else(|| line.strip_prefix("data:"))
                .unwrap_or("")
                .trim();

            if !data.is_empty() && data != "[DONE]" {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(data) {
                    self.ingest_event(&parsed);
                }
            }

            self.line_buffer.drain(..newline_pos + 1);
        }
    }

    fn ingest_event(&mut self, event: &serde_json::Value) {
        // Capture the first upstream error chunk. SGLang surfaces aborts
        // (queue-full, priority-disabled, waiting timeout) by emitting
        // `data: {"error": {"object":"error","message":"...","type":"...","code":<http_status>}}`
        // mid-stream while keeping the SSE response otherwise well-formed.
        if self.error.is_none() {
            if let Some(err) = extract_json_error(event) {
                self.error = Some(err);
            }
        }

        // Capture top-level fields from the first event.
        if self.id.is_none() {
            self.id = event.get("id").and_then(|v| v.as_str()).map(String::from);
        }
        if self.model.is_none() {
            self.model = event
                .get("model")
                .and_then(|v| v.as_str())
                .map(String::from);
        }
        if self.created.is_none() {
            self.created = event.get("created").and_then(|v| v.as_i64());
        }
        if self.metadata.is_none() {
            if let Some(m) = event.get("metadata").filter(|v| v.is_object()) {
                self.metadata = Some(m.clone());
            }
        }

        // Capture usage (typically in the final chunk with empty choices).
        if let Some(u) = event.get("usage").filter(|v| v.is_object()) {
            let mut usage = u.clone();
            let prompt_tokens = usage
                .get("prompt_tokens")
                .and_then(|value| value.as_i64())
                .unwrap_or(0);
            if cached_tokens(&usage, prompt_tokens).is_none() {
                if let Some(retained_cached_tokens) = self
                    .usage
                    .as_ref()
                    .and_then(|previous| cached_tokens(previous, prompt_tokens))
                {
                    if !usage["prompt_tokens_details"].is_object() {
                        usage["prompt_tokens_details"] = serde_json::json!({});
                    }
                    usage["prompt_tokens_details"]["cached_tokens"] = retained_cached_tokens.into();
                }
            }
            self.usage = Some(usage);
        }

        // Preserve unknown top-level fields (e.g. sglang `sglext`) verbatim,
        // so they survive reassembly instead of being silently dropped.
        if let Some(obj) = event.as_object() {
            for (k, v) in obj {
                if v.is_null()
                    || matches!(
                        k.as_str(),
                        "id" | "object"
                            | "model"
                            | "created"
                            | "choices"
                            | "usage"
                            | "metadata"
                            | "error"
                    )
                {
                    continue;
                }
                self.top_extra.insert(k.clone(), v.clone());
            }
        }

        // Process choices/deltas.
        if let Some(choices) = event.get("choices").and_then(|v| v.as_array()) {
            for choice in choices {
                let index = choice.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

                // Grow the choices vec if needed.
                while self.choices.len() <= index {
                    self.choices.push(ChoiceAssembler::new());
                }
                let ca = &mut self.choices[index];

                match self.shape {
                    ResponseShape::ChatCompletion => {
                        if let Some(delta) = choice.get("delta").filter(|v| v.is_object()) {
                            if let Some(role) = delta.get("role").and_then(|v| v.as_str()) {
                                if ca.role.is_none() {
                                    ca.role = Some(role.to_string());
                                }
                            }
                            if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                                ca.content.push_str(c);
                            }
                            // Some upstream parsers (vLLM `qwen3` reasoning parser) emit
                            // `delta.reasoning` instead of the standard `delta.reasoning_content`;
                            // accept either so non-streaming clients of Qwen reasoning models
                            // see reasoning text in the assembled response.
                            if let Some(r) = delta
                                .get("reasoning_content")
                                .and_then(|v| v.as_str())
                                .or_else(|| delta.get("reasoning").and_then(|v| v.as_str()))
                            {
                                ca.reasoning_content.push_str(r);
                            }
                            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                                ca.merge_tool_calls(tcs);
                            }
                            // Preserve unknown delta fields (e.g. sglang
                            // `delta.hidden_states` from return_hidden_states),
                            // hoisted to choice level to match the native
                            // non-streaming `choices[].hidden_states` shape.
                            if let Some(delta_obj) = delta.as_object() {
                                for (k, v) in delta_obj {
                                    if v.is_null()
                                        || matches!(
                                            k.as_str(),
                                            "role"
                                                | "content"
                                                | "reasoning"
                                                | "reasoning_content"
                                                | "tool_calls"
                                        )
                                    {
                                        continue;
                                    }
                                    ca.extra.insert(k.clone(), v.clone());
                                }
                            }
                        }
                    }
                    ResponseShape::TextCompletion => {
                        // vLLM/SGLang text-completion SSE chunks emit incremental
                        // tokens at `choices[].text` (no `delta` wrapper).
                        if let Some(t) = choice.get("text").and_then(|v| v.as_str()) {
                            ca.content.push_str(t);
                        }
                    }
                }

                if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                    ca.finish_reason = Some(fr.to_string());
                }
                if let Some(lp) = choice.get("logprobs").filter(|v| !v.is_null()) {
                    merge_logprobs(&mut ca.logprobs, lp);
                }

                // Preserve unknown choice-level fields (e.g. `matched_stop`, or
                // a per-choice `hidden_states`) verbatim.
                if let Some(obj) = choice.as_object() {
                    for (k, v) in obj {
                        if v.is_null()
                            || matches!(
                                k.as_str(),
                                "index"
                                    | "delta"
                                    | "text"
                                    | "finish_reason"
                                    | "logprobs"
                                    | "message"
                            )
                        {
                            continue;
                        }
                        ca.extra.insert(k.clone(), v.clone());
                    }
                }
            }
        }
    }

    /// Build the final non-streaming response JSON. The `object` field and
    /// per-choice shape depend on `self.shape`.
    fn into_response(self, id_prefix: &str) -> serde_json::Value {
        let id = self.id.unwrap_or_else(|| {
            format!(
                "{}-{}",
                id_prefix,
                &uuid::Uuid::new_v4().to_string().replace('-', "")[..24]
            )
        });

        let shape = self.shape;
        let choices: Vec<serde_json::Value> = self
            .choices
            .into_iter()
            .enumerate()
            .map(|(i, ca)| ca.into_choice_json(i, shape))
            .collect();

        let object = match shape {
            ResponseShape::ChatCompletion => "chat.completion",
            ResponseShape::TextCompletion => "text_completion",
        };

        let mut resp = serde_json::json!({
            "id": id,
            "object": object,
            "choices": choices,
        });

        if let Some(model) = self.model {
            resp["model"] = model.into();
        }
        if let Some(created) = self.created {
            resp["created"] = created.into();
        }
        if let Some(mut usage) = self.usage {
            mirror_reasoning_usage(&mut usage);
            resp["usage"] = usage;
        }
        if let Some(metadata) = self.metadata {
            resp["metadata"] = metadata;
        }

        // Re-attach any unknown top-level provider fields (e.g. sglang `sglext`).
        merge_extra(&mut resp, self.top_extra);

        resp
    }
}

impl ChoiceAssembler {
    fn new() -> Self {
        Self {
            role: None,
            content: String::new(),
            reasoning_content: String::new(),
            tool_calls: Vec::new(),
            finish_reason: None,
            logprobs: None,
            extra: serde_json::Map::new(),
        }
    }

    /// Merge streaming tool_call deltas by index.
    ///
    /// First delta for an index carries `id`, `type`, `function.name`.
    /// Subsequent deltas for the same index append to `function.arguments`.
    fn merge_tool_calls(&mut self, deltas: &[serde_json::Value]) {
        for tc_delta in deltas {
            let idx = tc_delta.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

            while self.tool_calls.len() <= idx {
                self.tool_calls.push(serde_json::json!({
                    "id": "",
                    "type": "function",
                    "function": {"name": "", "arguments": ""}
                }));
            }

            let existing = &mut self.tool_calls[idx];

            if let Some(id) = tc_delta.get("id").and_then(|v| v.as_str()) {
                existing["id"] = id.into();
            }
            if let Some(t) = tc_delta.get("type").and_then(|v| v.as_str()) {
                existing["type"] = t.into();
            }
            if let Some(func) = tc_delta.get("function").filter(|v| v.is_object()) {
                if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                    if !name.is_empty() {
                        existing["function"]["name"] = name.into();
                    }
                }
                if let Some(args) = func.get("arguments").and_then(|v| v.as_str()) {
                    let prev = existing["function"]["arguments"].as_str().unwrap_or("");
                    let mut combined = prev.to_string();
                    combined.push_str(args);
                    existing["function"]["arguments"] = combined.into();
                }
            }
        }
    }

    fn into_choice_json(self, index: usize, shape: ResponseShape) -> serde_json::Value {
        match shape {
            ResponseShape::ChatCompletion => {
                let mut message = serde_json::json!({
                    "role": self.role.unwrap_or_else(|| "assistant".to_string()),
                });

                // Include content/reasoning_content: use null when empty (matches SGLang behavior).
                if self.content.is_empty() {
                    message["content"] = serde_json::Value::Null;
                } else {
                    message["content"] = self.content.into();
                }

                if !self.reasoning_content.is_empty() {
                    message["reasoning_content"] = self.reasoning_content.into();
                }

                if !self.tool_calls.is_empty() {
                    message["tool_calls"] = self.tool_calls.into();
                }

                let mut choice = serde_json::json!({
                    "index": index,
                    "message": message,
                    "finish_reason": self.finish_reason,
                    "logprobs": self.logprobs,
                });
                // Re-attach preserved per-choice fields (e.g. hidden_states)
                // as siblings of `message`, matching native sglang.
                merge_extra(&mut choice, self.extra);
                choice
            }
            ResponseShape::TextCompletion => {
                let mut choice = serde_json::json!({
                    "index": index,
                    "text": self.content,
                    "finish_reason": self.finish_reason,
                    "logprobs": self.logprobs,
                });
                merge_extra(&mut choice, self.extra);
                choice
            }
        }
    }
}

/// How long to wait for the upstream's first SSE event before handing the
/// stream over, when to wait at all.
pub(crate) enum FirstEvent {
    /// The bounded error peek (`VLLM_PROXY_STREAM_ERROR_PEEK_MS`). A first
    /// token slower than this just times out and the stream goes on.
    Peek(std::time::Duration),
    /// Until it arrives: the request carries a first-token deadline, and this
    /// event is what that deadline is about. The response headers are not
    /// enough — an engine can send its 200 before it has generated anything
    /// (vLLM does), which would satisfy a deadline with silence. Unbounded on
    /// purpose: the handler ends this wait by dropping the future when the
    /// deadline passes.
    Deadline,
}

/// Bounded default first-event peek for E2EE v4 streams when
/// `VLLM_PROXY_STREAM_ERROR_PEEK_MS` is 0, so immediate admission rejections
/// (for example queue-full 503 on the first SSE event) convert to an HTTP error,
/// release the replay nonce, and allow gateway failover without blocking long
/// prefills past the gateway response-header timeout.
const E2EE_V4_DEFAULT_STREAM_ERROR_PEEK_MS: u64 = 500;

impl FirstEvent {
    pub(crate) fn for_peek_ms(stream_error_peek_ms: u64, is_v4: bool) -> Option<Self> {
        if stream_error_peek_ms > 0 {
            return Some(Self::Peek(std::time::Duration::from_millis(
                stream_error_peek_ms,
            )));
        }
        if is_v4 {
            return Some(Self::Peek(std::time::Duration::from_millis(
                E2EE_V4_DEFAULT_STREAM_ERROR_PEEK_MS,
            )));
        }
        None
    }

    fn wait_for(opts: &ProxyOpts) -> Option<Self> {
        if opts.first_token_deadline.is_some() {
            return Some(Self::Deadline);
        }
        Self::for_peek_ms(
            opts.stream_error_peek_ms,
            opts.stream_end_transform.is_some(),
        )
    }
}

/// Open the upstream stream, or produce the error that must decide the
/// response. The wait for the first event lives here (see `FirstEvent`): an
/// engine that rejects at admission (queue full, priority abort) still answers
/// HTTP 200 and puts `data: {"error": …}` first; surfacing that as a real error
/// status lets clients retry elsewhere instead of consuming a 200 that fails
/// mid-stream. A slow first token simply times the peek out and the stream
/// proceeds unchanged. Dropping this future drops the upstream connection with
/// it.
async fn open_upstream_stream(
    client: &reqwest::Client,
    url: &mut String,
    request_body: Vec<u8>,
    opts: &mut ProxyOpts,
) -> Result<UpstreamByteStream, AppError> {
    let response = send_upstream(client, url, Bytes::from(request_body), opts, "streaming").await?;

    let status = response.status();
    if !status.is_success() {
        let body = response.bytes().await.unwrap_or_else(|_| Bytes::from("{}"));
        let info = log_upstream_error(status, url, &body, opts.tracing_ids.as_ref());
        note_engine_error(
            opts.admission.as_ref(),
            info.as_ref().map(|i| i.message.as_str()),
            Some(status.as_u16()),
            info.as_ref().map(|i| i.error_type.as_str()),
        );
        let effective =
            effective_error_status(status.as_u16(), info.as_ref(), opts.map_queue_full_to_429);
        if !is_pre_execution_upstream_status(effective) {
            if let Some(ref enc) = opts.replay_enc {
                enc.commit_replay();
            }
        }
        return Err(AppError::Upstream {
            status: effective,
            body,
        });
    }

    if opts.chunk_transform.is_some() {
        let reject = if opts.stream_end_transform.is_some() {
            // E2EE v4 strictly requires `text/event-stream` media-type essence.
            !content_type_is_event_stream(response.headers())
        } else {
            // Legacy v1-v3 streams must never pass through JSON bodies verbatim.
            let ct = response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            ct.contains("json")
        };
        if reject {
            if let Some(ref enc) = opts.replay_enc {
                enc.commit_replay();
            }
            return Err(AppError::UpstreamParsed {
                status: StatusCode::BAD_GATEWAY,
                message: "Upstream did not return text/event-stream for encrypted stream"
                    .to_string(),
                error_type: "upstream_error".to_string(),
            });
        }
    }

    let wait = FirstEvent::wait_for(opts);
    peek_first_sse_stream(
        response,
        url,
        wait,
        opts.map_queue_full_to_429,
        opts.admission.as_ref(),
        opts.tracing_ids.as_ref(),
        opts.replay_enc.as_ref(),
    )
    .await
}

/// Peek the first SSE event of an HTTP 200 upstream stream before committing
/// the v4 replay nonce or returning HTTP 200 to the caller. Converts immediate
/// pre-execution SSE rejections (e.g. queue-full 503/429) into
/// `Err(AppError::Upstream)` without committing the nonce, and chains any
/// peeked chunks back onto the returned byte stream.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn peek_first_sse_stream(
    response: reqwest::Response,
    url: &str,
    wait: Option<FirstEvent>,
    map_queue_full_to_429: bool,
    admission: Option<&crate::admission::Permit>,
    tracing_ids: Option<&TracingIds>,
    replay_enc: Option<&crate::encryption::ActiveEncryption>,
) -> Result<UpstreamByteStream, AppError> {
    let mut byte_stream = response.bytes_stream();
    let mut peeked_chunks: Vec<Bytes> = Vec::new();
    if let Some(wait) = wait {
        use futures_util::StreamExt;
        let deadline = match wait {
            FirstEvent::Peek(bound) => Some(tokio::time::Instant::now() + bound),
            FirstEvent::Deadline => None,
        };
        let mut peek_buf: Vec<u8> = Vec::new();
        let mut saw_stream_error = false;
        let mut saw_empty_eof = false;

        loop {
            let next_chunk = match deadline {
                Some(dl) => tokio::time::timeout_at(dl, byte_stream.next()).await,
                None => Ok(byte_stream.next().await),
            };
            match next_chunk {
                Ok(Some(Ok(chunk))) => {
                    if chunk.is_empty() {
                        continue;
                    }
                    peeked_chunks.push(chunk.clone());
                    peek_buf.extend_from_slice(&chunk);
                    if first_sse_event_peek_status(&peek_buf) != FirstEventPeekStatus::NeedMore {
                        break;
                    }
                }
                Ok(Some(Err(_))) => {
                    saw_stream_error = true;
                    break;
                }
                Ok(None) => {
                    saw_empty_eof = peeked_chunks.is_empty();
                    break;
                }
                Err(_elapsed) => break,
            }
        }

        if let Some(err) = first_sse_error_event(&peek_buf) {
            let code = err
                .get("code")
                .and_then(|v| v.as_u64())
                .and_then(|c| u16::try_from(c).ok())
                .filter(|c| (400..600).contains(c))
                .unwrap_or(502);
            let body = Bytes::from(
                serde_json::to_vec(&serde_json::json!({ "error": err }))
                    .map_err(|e| AppError::Internal(e.into()))?,
            );
            let info = log_upstream_error(
                reqwest::StatusCode::from_u16(code).unwrap_or(reqwest::StatusCode::BAD_GATEWAY),
                url,
                &body,
                tracing_ids,
            );
            note_engine_error(
                admission,
                info.as_ref().map(|i| i.message.as_str()),
                Some(code),
                info.as_ref().map(|i| i.error_type.as_str()),
            );
            metrics::counter!("upstream_stream_first_event_errors_total").increment(1);
            let effective = effective_error_status(code, info.as_ref(), map_queue_full_to_429);
            if !is_pre_execution_upstream_status(effective) {
                if let Some(enc) = replay_enc {
                    enc.commit_replay();
                }
            }
            return Err(AppError::Upstream {
                status: effective,
                body,
            });
        }

        if saw_stream_error {
            if let Some(enc) = replay_enc {
                enc.commit_replay();
            }
            warn!(
                error_kind = "upstream_read",
                "Upstream stream failed before its first event"
            );
            return Err(AppError::UpstreamParsed {
                status: StatusCode::BAD_GATEWAY,
                message: "Upstream response stream failed before completion".to_string(),
                error_type: "upstream_stream_incomplete".to_string(),
            });
        }

        if saw_empty_eof {
            if let Some(enc) = replay_enc {
                enc.commit_replay();
            }
            return Err(AppError::UpstreamParsed {
                status: StatusCode::BAD_GATEWAY,
                message: "Upstream response stream ended before completion".to_string(),
                error_type: "upstream_stream_incomplete".to_string(),
            });
        }
    }

    // Stream accepted on HTTP 200 without a first-event rejection: commit the
    // replay nonce permanently before streaming any chunks to the caller.
    if let Some(enc) = replay_enc {
        enc.commit_replay();
    }

    // Re-attach peeked chunks so the pump sees the complete stream.
    Ok(Box::pin(futures_util::stream::StreamExt::chain(
        futures_util::stream::iter(peeked_chunks.into_iter().map(Ok)),
        byte_stream,
    )))
}

/// The upstream body, boxed so the peeked first chunk can be re-attached
/// without naming the combinator's type.
pub(crate) type UpstreamByteStream =
    std::pin::Pin<Box<dyn futures_util::Stream<Item = reqwest::Result<Bytes>> + Send>>;

/// Body of a failure the client can no longer be told about with a status code.
const LATE_STREAM_ERROR: &[u8] = br#"{"error":{"message":"Upstream request failed","type":"upstream_error","param":null,"code":null}}"#;

/// Render a late upstream failure as the terminal SSE event pair an engine
/// would have sent on an already-committed 200: the same sanitized body
/// `AppError` produces for a status response, then `[DONE]`.
async fn late_error_event(err: AppError) -> Bytes {
    use http_body_util::BodyExt;
    let body = axum::response::IntoResponse::into_response(err)
        .into_body()
        .collect()
        .await
        .map(|collected| collected.to_bytes())
        .unwrap_or_else(|_| Bytes::from_static(LATE_STREAM_ERROR));
    let mut frame = Vec::with_capacity(body.len() + 24);
    frame.extend_from_slice(b"data: ");
    frame.extend_from_slice(&body);
    frame.extend_from_slice(b"\n\ndata: [DONE]\n\n");
    Bytes::from(frame)
}

/// Proxy a streaming SSE request. Hashes all chunks, signs at end, caches signature.
///
/// The upstream decides the HTTP status, as long as it answers within
/// `stream_commit_ms`. That window exists because an engine sends its SSE
/// response headers only together with its first event (SGLang kick-starts the
/// generator before returning the stream), so a long prefill is complete
/// silence on the wire — a 192k-token prompt measured 23.6 s of it — and an
/// aggregator that cancels a silent provider fails the request over to someone
/// else. Once the window expires this commits `200 text/event-stream` itself
/// and the keep-alive comments start, which is what tells the aggregator the
/// request is still being worked on.
///
/// The trade is deliberate: an upstream failure arriving after the commit can
/// no longer be a status code and is delivered as a terminal SSE `error` event
/// instead. Engine rejections arrive in milliseconds, well inside any sane
/// window, but a genuine validation error can be slow when it follows the
/// tokenization of a very large prompt (a context-length 400 measured 13.9 s on
/// a 1.2M-token body), so size the window above the errors a deployment
/// actually produces. Zero — the default, and every in-CVM deployment — keeps
/// the old behavior: nothing reaches the client until the upstream has answered.
pub async fn proxy_streaming_request(
    client: &reqwest::Client,
    url: &str,
    request_body: Vec<u8>,
    opts: ProxyOpts,
) -> Result<Response, AppError> {
    let encrypted = opts.chunk_transform.is_some();
    proxy_streaming_request_inner(client, url, request_body, opts)
        .await
        .map_err(|err| err.for_encrypted_request(encrypted))
}

async fn proxy_streaming_request_inner(
    client: &reqwest::Client,
    url: &str,
    request_body: Vec<u8>,
    mut opts: ProxyOpts,
) -> Result<Response, AppError> {
    // A request under a first-token deadline is never committed early: it is
    // either answered by the upstream within the deadline or refused, and the
    // caller's own deadline is not extended by keep-alives anyway.
    let deadline = opts.first_token_deadline;
    if let Some(deadline) = deadline {
        if deadline.expired() {
            // Authentication and pre-dispatch validation already spent the
            // budget: refuse without touching an engine. Dropping `opts` here
            // releases the backend guard and the (undispatched) permit.
            return Err(deadline.refusal());
        }
    }

    let request_sha256 = opts
        .request_hash
        .take()
        .unwrap_or_else(|| hex::encode(Sha256::digest(&request_body)));

    // The response header must be known before the provider's SSE ID arrives.
    // Billing uses this request-scoped ID; signature caching still uses the
    // provider ID parsed from the stream.
    let (billing_id, inference_id) = match direct_stream_billing_id(opts.usage_reporter.as_ref())? {
        Some((billing_id, inference_id)) => (Some(billing_id), Some(inference_id)),
        None => (None, None),
    };

    let commit_after = if deadline.is_some() {
        0
    } else {
        opts.stream_commit_ms
    };
    let keepalive_secs = opts.sse_keepalive_secs;
    let client = client.clone();
    let mut url = url.to_string();
    let replay_enc_for_deadline = opts.replay_enc.clone();
    let default_stream_object = match opts.response_shape {
        ResponseShape::TextCompletion => "text_completion",
        ResponseShape::ChatCompletion => "chat.completion.chunk",
    };

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    // Carries the upstream's verdict back while it can still become a status
    // code. Dropping the receiver is the "already committed" signal the task
    // below watches for.
    let (start_tx, mut start_rx) = tokio::sync::oneshot::channel::<Result<(), AppError>>();
    // Set by the handler when it gives up on the first-token deadline, always
    // before `start_rx` is dropped: the task must then drop the upstream
    // attempt instead of reading that drop as "the response was committed"
    // (and the dropped body channel as a client disconnect).
    let refused = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let task_refused = refused.clone();

    // Consume upstream and forward chunks. Uses select! on tx.closed() to
    // detect client disconnect while waiting for upstream data, preventing
    // resource leaks from abandoned connections. Instrumented with the request
    // span: a spawned task does not inherit it, and opening the upstream (the
    // connect failures and fail-overs, and every failure before the first
    // event) happens in here now, where those lines are only useful with the
    // request_id on them.
    let task = async move {
        let upstream_start = std::time::Instant::now();
        let mut start_tx = Some(start_tx);
        let mut committed = false;

        // Opening the upstream stream is itself a wait — the engine answers
        // only when it has something to say. Keep-alives run here too, from
        // the moment the response is committed, so the client is not left
        // staring at a silent socket for the whole prefill.
        let encrypted = opts.chunk_transform.is_some();
        let opened = {
            let open = open_upstream_stream(&client, &mut url, request_body, &mut opts);
            tokio::pin!(open);
            let mut keepalive =
                tokio::time::interval(std::time::Duration::from_secs(keepalive_secs.max(1)));
            keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            keepalive.tick().await;
            loop {
                tokio::select! {
                    // Biased so that a handler that is already gone is seen
                    // before `open` is polled: a request refused on its
                    // deadline before this task's first poll never reaches an
                    // engine at all. The arm disables itself once committed,
                    // so it cannot starve the others. The order settles every
                    // tie deterministically, feature on or off: handler gone,
                    // upstream verdict, client disconnect, keep-alive — a tick
                    // that is ready at the same instant as a disconnect can no
                    // longer swallow its log line and counter.
                    biased;
                    _ = async {
                        start_tx
                            .as_mut()
                            .expect("kept until the verdict is sent")
                            .closed()
                            .await
                    }, if !committed => {
                        if deadline_refused(&task_refused) {
                            // The handler answered 429 on the first-token
                            // deadline. Dropping `open` here aborts the
                            // upstream request so the engine stops working on
                            // it, and returning releases the backend guard
                            // and the admission permit with `opts`. Not a
                            // client disconnect: nothing is logged or counted.
                            return;
                        }
                        committed = true;
                        keepalive.reset();
                    }
                    opened = &mut open => break opened,
                    _ = tx.closed(), if committed => {
                        info!("Client disconnected before the upstream answered");
                        metrics::counter!("stream_client_disconnects_total").increment(1);
                        return;
                    }
                    _ = keepalive.tick(), if committed && keepalive_secs > 0 => {
                        if tx
                            .send(Ok(Bytes::from_static(SSE_KEEPALIVE_COMMENT)))
                            .await
                            .is_err()
                        {
                            return;
                        }
                        metrics::counter!("sse_keepalive_comments_total").increment(1);
                    }
                }
            }
        };

        // The deadline can pass while the upstream is being opened, and the
        // hand-off below is the election (see `elect_over_deadline`): a send
        // that fails can only have failed on the channel the handler closed
        // after setting the flag, so the load then sees it and this request is
        // refused; a send that succeeds is picked up by the handler's own
        // `try_recv` and the stream is served. Nothing is reported for a
        // refused request — no usage, no late error, no disconnect. This first
        // check is only an early exit; a return here leaves nothing sent, so
        // the handler refuses.
        if deadline_refused(&task_refused) {
            return;
        }

        // List mode: what a failure of this stream is counted under
        // (`model_metrics::count_stream_error`), decided once, as the
        // upstream answers. Nothing when the client is already gone by then:
        // it left on its 200 or before any status was sent, and that is a
        // disconnect, not a failed stream.
        let stream_errors = opts.model_request.filter(|_| !tx.is_closed());

        let byte_stream = match opened {
            Ok(stream) => {
                let delivered = start_tx
                    .take()
                    .is_some_and(|sender| sender.send(Ok(())).is_ok());
                if !delivered && deadline_refused(&task_refused) {
                    return;
                }
                stream
            }
            Err(err) => {
                let undelivered = match start_tx.take() {
                    Some(sender) => sender
                        .send(Err(err))
                        .err()
                        .and_then(|verdict| verdict.err()),
                    None => Some(err),
                };
                if let Some(err) = undelivered {
                    if deadline_refused(&task_refused) {
                        return;
                    }
                    // Too late for a status line: the client already has a 200.
                    metrics::counter!("stream_late_upstream_errors_total").increment(1);
                    crate::model_metrics::count_stream_error(stream_errors);
                    let sanitized = err.for_encrypted_request(encrypted);
                    let event_bytes = if let Some(ref end_tx) = opts.stream_end_transform {
                        let meta = crate::encryption::StreamEndMetadata {
                            id: None,
                            object: Some(default_stream_object.to_string()),
                            created: None,
                            model: Some(opts.model_name.clone()),
                        };
                        let (code, err_type) = match &sanitized {
                            AppError::Upstream { status, .. } => {
                                (Some(status.as_u16()), "upstream_error")
                            }
                            AppError::UpstreamParsed {
                                status, error_type, ..
                            } => (Some(status.as_u16()), error_type.as_str()),
                            AppError::Overloaded { .. } => (Some(429), "overloaded"),
                            _ => (Some(502), "upstream_error"),
                        };
                        if let Ok(abort_val) = end_tx.build_abort(&meta, code, err_type) {
                            if let Ok(serialized) = serde_json::to_string(&abort_val) {
                                Bytes::from(format!("data: {serialized}\n\ndata: [DONE]\n\n"))
                            } else {
                                late_error_event(sanitized).await
                            }
                        } else {
                            late_error_event(sanitized).await
                        }
                    } else {
                        late_error_event(sanitized).await
                    };
                    let _ = tx.send(Ok(event_bytes)).await;
                }
                return;
            }
        };

        // Capture log fields before any partial moves from opts.
        let (log_request_id, log_org_id, log_workspace_id) = log_ids_or_empty(&opts.tracing_ids);
        let completion_tracing_ids = opts.tracing_ids.clone();

        let signing = opts.signing;
        let cache = opts.cache;
        let usage_reporter = opts.usage_reporter;
        let model_name = opts.model_name;
        let model_label = opts.model_label;
        let chunk_transform = opts.chunk_transform;
        let stream_end_transform = opts.stream_end_transform;
        let backend_guard = opts.backend_guard;
        let admission = opts.admission;
        let stream_idle_timeout_secs = opts.stream_idle_timeout_secs;
        let sse_keepalive_secs = keepalive_secs;

        use futures_util::StreamExt;

        let _guard = StreamingGuard::new();
        // Keep backend_guard alive for the full duration of the stream
        // so active_conns tracking is accurate for least-connections selection.
        let _backend_guard = backend_guard;
        // Same for the admission permit: the budget slot is held until the
        // stream ends, and the first chunk is its TTFT sample.
        let admission = admission;

        let mut byte_stream = std::pin::pin!(byte_stream);
        let mut hasher = Sha256::new();
        let mut parser = SseParser::new();
        let mut upstream_error = false;
        let mut error_event_seen = false;
        let mut downstream_closed = false;
        let mut incomplete_reason = None;
        let mut received_upstream_progress = false;
        let mut transformer = SseTransformer::new(chunk_transform)
            .with_stream_end_transform(stream_end_transform)
            .with_served_model(usage_reporter.as_ref().map(|_| model_name.clone()))
            .with_default_object(default_stream_object);

        // Keep-alive comments while the upstream is silent (queueing, long
        // prefill, grammar compilation): SSE consumers ignore comment lines,
        // but intermediaries with a read timeout would otherwise cancel the
        // request. Reset on every upstream chunk; the first tick is immediate
        // and consumed here so the first comment waits a full period.
        let mut keepalive =
            tokio::time::interval(std::time::Duration::from_secs(sse_keepalive_secs.max(1)));
        keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        keepalive.tick().await;
        // Idle watchdog deadline, measured from the last upstream chunk so the
        // keep-alive ticks (which also wake this loop) cannot push it back.
        let idle_timeout = std::time::Duration::from_secs(stream_idle_timeout_secs);
        let mut last_upstream_chunk = tokio::time::Instant::now();

        loop {
            tokio::select! {
                chunk = byte_stream.next() => {
                    match chunk {
                        Some(Ok(chunk)) => {
                            keepalive.reset();
                            last_upstream_chunk = tokio::time::Instant::now();
                            received_upstream_progress |= parser.process_chunk(&chunk);
                            // An engine rejection that arrived after the peek
                            // window (or split across chunks) is already on a
                            // committed 200; admission still learns about it,
                            // and it is not a generation event.
                            if let Some(error) = parser.take_error_event() {
                                metrics::counter!(
                                    "upstream_stream_error_events_total",
                                    "phase" => "after_headers"
                                )
                                .increment(1);
                                error_event_seen = true;
                                note_engine_error(
                                    admission.as_ref(),
                                    error.get("message").and_then(|m| m.as_str()),
                                    None,
                                    None,
                                );
                            }
                            if parser.seen_generation_output {
                                if let Some(permit) = admission.as_ref() {
                                    permit.observe_generation_started();
                                }
                            }

                            // Normalize (and encrypt, if active) the chunk, then hash
                            // what the client actually receives for signatures.
                            let to_send = match transformer.process_chunk(&chunk) {
                                Ok(transformed) => transformed,
                                Err(err) => {
                                    error!(error_kind = "transform", "Stream transform failed");
                                    upstream_error = true;
                                    incomplete_reason = Some("transform_error");
                                    if transformer.is_v4() {
                                        if !err.emitted.is_empty() {
                                            let mut prefix = err.emitted.to_vec();
                                            if !prefix.ends_with(b"\n\n")
                                                && !prefix.ends_with(b"\r\n\r\n")
                                            {
                                                if prefix.ends_with(b"\r\n") {
                                                    prefix.extend_from_slice(b"\r\n");
                                                } else if prefix.ends_with(b"\n") {
                                                    prefix.push(b'\n');
                                                } else {
                                                    prefix.extend_from_slice(b"\n\n");
                                                }
                                            }
                                            let prefix = Bytes::from(prefix);
                                            hasher.update(&prefix);
                                            if tx.send(Ok(prefix)).await.is_err() {
                                                downstream_closed = true;
                                                break;
                                            }
                                        }
                                        if let Some(abort_bytes) =
                                            transformer.emit_abort_bytes(Some(502), "upstream_error")
                                        {
                                            hasher.update(&abort_bytes);
                                            let _ = tx.send(Ok(abort_bytes)).await;
                                        }
                                    } else {
                                        let _ = tx
                                            .send(Err(std::io::Error::other(
                                                "Stream transform failed",
                                            )))
                                            .await;
                                    }
                                    break;
                                }
                            };
                            if !to_send.is_empty() {
                                hasher.update(&to_send);
                                if tx.send(Ok(to_send)).await.is_err() {
                                    downstream_closed = true;
                                    break;
                                }
                            }
                            if transformer.aborted {
                                error_event_seen = true;
                                break;
                            }
                        }
                        Some(Err(_)) => {
                            error!(error_kind = "upstream_read", "Error reading upstream stream");
                            upstream_error = true;
                            incomplete_reason = Some("upstream_read_error");
                            if let Some(abort_bytes) =
                                transformer.emit_abort_bytes(Some(502), "upstream_stream_error")
                            {
                                hasher.update(&abort_bytes);
                                let _ = tx.send(Ok(abort_bytes)).await;
                            } else {
                                let _ = tx.send(Err(std::io::Error::other("Upstream stream failed"))).await;
                            }
                            break;
                        }
                        None => break, // stream ended
                    }
                }
                _ = tx.closed() => {
                    info!("Client disconnected, aborting upstream stream processing");
                    metrics::counter!("stream_client_disconnects_total").increment(1);
                    downstream_closed = true;
                    break;
                }
                _ = keepalive.tick(), if sse_keepalive_secs > 0 => {
                    // Not hashed: comments are transport padding, not response content.
                    if tx.send(Ok(Bytes::from_static(SSE_KEEPALIVE_COMMENT))).await.is_err() {
                        downstream_closed = true;
                        break;
                    }
                    metrics::counter!("sse_keepalive_comments_total").increment(1);
                }
                _ = tokio::time::sleep_until(last_upstream_chunk + idle_timeout),
                    if stream_idle_timeout_secs > 0 && received_upstream_progress => {
                    warn!(
                        request_id = %log_request_id,
                        org_id = %log_org_id,
                        workspace_id = %log_workspace_id,
                        model = %model_name.to_lowercase(),
                        timeout_secs = stream_idle_timeout_secs,
                        "Upstream SSE stream exceeded the idle timeout"
                    );
                    upstream_error = true;
                    incomplete_reason = Some("idle_timeout");
                    if let Some(abort_bytes) =
                        transformer.emit_abort_bytes(Some(504), "upstream_stream_idle_timeout")
                    {
                        hasher.update(&abort_bytes);
                        let _ = tx.send(Ok(abort_bytes)).await;
                    } else {
                        let _ = tx.send(Err(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "Upstream response stream timed out",
                        ))).await;
                    }
                    break;
                }
            }
        }

        parser.finish();

        // Flush any remaining buffered content in the transformer
        if !upstream_error && !downstream_closed && !transformer.aborted {
            match transformer.flush() {
                Ok(flushed) if !flushed.is_empty() => {
                    hasher.update(&flushed);
                    if tx.send(Ok(flushed)).await.is_err() {
                        downstream_closed = true;
                    }
                }
                Err(_) => {
                    error!(error_kind = "transform", "Stream transform flush failed");
                    upstream_error = true;
                    incomplete_reason = Some("transform_error");
                    if let Some(abort_bytes) =
                        transformer.emit_abort_bytes(Some(502), "upstream_error")
                    {
                        hasher.update(&abort_bytes);
                        let _ = tx.send(Ok(abort_bytes)).await;
                    } else {
                        let _ = tx
                            .send(Err(std::io::Error::other("Stream transform failed")))
                            .await;
                    }
                }
                _ => {}
            }
            if transformer.aborted {
                error_event_seen = true;
            }
        }

        // Under E2EE v4, an upstream EOF without `[DONE]` always emits an
        // authenticated `encrypted_abort` frame (regardless of idle watchdog
        // configuration) so clients distinguish upstream truncation from
        // tampering. On non-v4 streams with the watchdog enabled, preserve
        // the explicit downstream body error.
        if !upstream_error && !downstream_closed && !parser.seen_done && !transformer.aborted {
            if transformer.is_v4() {
                incomplete_reason = Some("missing_done");
                if let Some(abort_bytes) =
                    transformer.emit_abort_bytes(Some(502), "upstream_stream_incomplete")
                {
                    hasher.update(&abort_bytes);
                    let _ = tx.send(Ok(abort_bytes)).await;
                }
            } else if stream_idle_timeout_secs > 0 {
                incomplete_reason = Some("missing_done");
                let _ = tx
                    .send(Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "Upstream response stream ended before [DONE]",
                    )))
                    .await;
            }
        }

        let completed_cleanly = !upstream_error
            && !downstream_closed
            && parser.seen_done
            && !error_event_seen
            && !transformer.aborted
            && (!transformer.is_v4() || transformer.clean_end_emitted);
        // Once per stream: its 200 is out and it then failed, on an engine
        // error event or by not completing. A client that left in the middle
        // is not a failure of the stream.
        if error_event_seen || (!completed_cleanly && !downstream_closed) {
            crate::model_metrics::count_stream_error(stream_errors);
        }
        if !completed_cleanly && !downstream_closed {
            let reason = incomplete_reason.unwrap_or("missing_done");
            metrics::counter!(
                "upstream_stream_incomplete_total",
                "reason" => reason,
                "mode" => "streaming_request",
                "tenant_context" => tenant_context_label(opts.tracing_ids.as_ref())
            )
            .increment(1);
            warn!(
                request_id = %log_request_id,
                org_id = %log_org_id,
                workspace_id = %log_workspace_id,
                model = %model_name.to_lowercase(),
                reason,
                mode = "streaming_request",
                "Upstream stream did not complete"
            );
        } else if completed_cleanly && parser.finish_reason.is_none() {
            metrics::counter!(
                "upstream_stream_incomplete_total",
                "reason" => "missing_finish_reason",
                "mode" => "streaming_request",
                "tenant_context" => tenant_context_label(opts.tracing_ids.as_ref())
            )
            .increment(1);
            warn!(
                request_id = %log_request_id,
                org_id = %log_org_id,
                workspace_id = %log_workspace_id,
                model = %model_name.to_lowercase(),
                mode = "streaming_request",
                "Upstream stream terminated without declaring a finish reason"
            );
        }

        // Bill for the tokens the backend already produced, even when the stream
        // did NOT finish cleanly. With continuous_usage_stats
        // forced on cloud-key streaming (routes/chat.rs, routes/completions.rs),
        // `parser.usage` holds the running cumulative counts from the last chunk
        // we saw — the best figure at the point of interruption. Signing/caching
        // stays gated on a clean [DONE] below.
        report_stream_usage_on_finalize(
            &usage_reporter,
            parser.usage.map(|usage| (usage, parser.cached_tokens)),
            billing_id.as_deref(),
            completed_cleanly,
            (&log_request_id, &log_org_id, &log_workspace_id),
        );

        // Only sign and cache for a fully completed stream
        if completed_cleanly {
            let response_sha256 = hex::encode(hasher.finalize());
            if let Some(ref id) = parser.chat_id {
                let text = format!("{model_name}:{request_sha256}:{response_sha256}");
                let signature_cached = match signing.sign_chat(&text) {
                    Ok(signed) => match serde_json::to_string(&signed) {
                        Ok(signed_json) => {
                            cache.set_chat(
                                id,
                                &signed_json,
                                signature_owner(usage_reporter.as_ref()),
                            );
                            true
                        }
                        Err(_) => {
                            error!(
                                error_kind = "serialization",
                                "Failed to serialize streaming signature"
                            );
                            false
                        }
                    },
                    Err(_) => {
                        error!(
                            error_kind = "signing",
                            "Signing failed for streaming response"
                        );
                        false
                    }
                };

                if signature_cached {
                    let (input_tokens, output_tokens) = parser.usage.unwrap_or((0, 0));
                    record_completed_request_for(
                        model_label,
                        completion_tracing_ids.as_ref(),
                        &model_name,
                        id,
                        input_tokens,
                        output_tokens,
                        upstream_start.elapsed(),
                        "streaming_request",
                    );
                }
            } else {
                error!("Chat id could not be extracted from the completed streaming response");
            }
        } else {
            info!(
                upstream_error,
                downstream_closed,
                seen_done = parser.seen_done,
                "Skipping streaming signature cache: stream did not complete cleanly"
            );
        }
    };
    tokio::spawn(tracing::Instrument::instrument(
        task,
        tracing::Span::current(),
    ));

    // The upstream gets `commit_after` to prove itself; past that the response
    // is committed and any failure becomes a stream event instead of a status.
    // Under a first-token deadline the wait is bounded by the deadline
    // instead: the caller's own timer is already running, and a 200 it cancels
    // is booked against us as a timeout while a 429 is not.
    let verdict = if let Some(deadline) = deadline {
        match tokio::time::timeout(deadline.remaining().unwrap_or_default(), &mut start_rx).await {
            Ok(received) => Some(received),
            Err(_elapsed) => match elect_over_deadline(&mut start_rx, &refused) {
                Some(verdict) => Some(Ok(verdict)),
                None => {
                    // The streaming task was already spawned and may have dispatched
                    // bytes to the upstream engine; commit the replay nonce and return
                    // a non-retryable 504 for v4 so no caller or gateway retries on
                    // another proxy instance.
                    if let Some(ref enc) = replay_enc_for_deadline {
                        enc.commit_replay();
                        let _ = deadline.refusal();
                        return Err(AppError::UpstreamParsed {
                            status: StatusCode::GATEWAY_TIMEOUT,
                            message: "Upstream did not respond before deadline".to_string(),
                            error_type: "upstream_request_timeout".to_string(),
                        });
                    }
                    return Err(deadline.refusal());
                }
            },
        }
    } else if commit_after > 0 {
        match tokio::time::timeout(std::time::Duration::from_millis(commit_after), start_rx).await {
            Ok(received) => Some(received),
            Err(_elapsed) => {
                metrics::counter!("stream_committed_before_upstream_total").increment(1);
                debug!(
                    commit_after_ms = commit_after,
                    "Committing the SSE response before the upstream answered"
                );
                None
            }
        }
    } else {
        Some(start_rx.await)
    };
    match verdict {
        Some(Ok(Ok(()))) => {}
        Some(Ok(Err(err))) => return Err(err),
        Some(Err(_recv)) => {
            return Err(AppError::Internal(anyhow::anyhow!(
                "streaming task ended before the upstream answered"
            )))
        }
        None => {}
    }

    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let body = Body::from_stream(stream);

    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(body)
        .unwrap();
    add_direct_inference_id(&mut response, inference_id);
    Ok(response)
}

/// Copy the engine's top-level `usage.reasoning_tokens` into
/// `usage.completion_tokens_details.reasoning_tokens`, where OpenAI's usage
/// object puts it and where OpenAI-compatible clients and SDKs read it. SGLang
/// reports the count only at the top level, so those clients otherwise see
/// none.
///
/// Additive, and it never invents a count:
/// - it acts only when the top-level `reasoning_tokens` is a non-negative
///   integer (`0` is a real count and is mirrored as `0`); when it is absent,
///   null, negative, fractional or not a number, `usage` is left untouched;
/// - the top-level `reasoning_tokens` stays for existing readers;
/// - a missing `completion_tokens_details` is created as
///   `{"reasoning_tokens": n}`; an existing object gains `reasoning_tokens`
///   only when it has none, so a provider's own value is never overwritten;
///   a `completion_tokens_details` that is not an object is left alone.
///
/// Every caller runs it before the response is hashed and signed, so the
/// signature covers the bytes that carry both fields.
pub(crate) fn mirror_reasoning_usage(usage: &mut serde_json::Value) {
    let Some(usage) = usage.as_object_mut() else {
        return;
    };
    let Some(reasoning_tokens) = usage.get("reasoning_tokens").and_then(|v| v.as_u64()) else {
        return;
    };
    let details = usage
        .entry("completion_tokens_details")
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
    if let Some(details) = details.as_object_mut() {
        details
            .entry("reasoning_tokens")
            .or_insert_with(|| serde_json::Value::from(reasoning_tokens));
    }
}

/// Normalize OpenAI-compat chat completion streaming chunks emitted by upstream
/// reasoning parsers that use the non-standard `delta.reasoning` field
/// (vLLM `qwen3` parser as of v0.10) so downstream clients see the standard
/// `delta.reasoning_content` field consistently across reasoning models.
/// If both fields are present the existing `reasoning_content` is kept.
///
/// A chunk that carries a `usage` object (the final usage chunk, or every
/// chunk with `continuous_usage_stats`) also gets its reasoning count mirrored
/// into `completion_tokens_details` (see [`mirror_reasoning_usage`]);
/// `usage: null` is left as is.
pub(crate) fn normalize_chat_chunk(val: &mut serde_json::Value) {
    if let Some(usage) = val.get_mut("usage") {
        mirror_reasoning_usage(usage);
    }
    let Some(choices) = val.get_mut("choices").and_then(|c| c.as_array_mut()) else {
        return;
    };
    for choice in choices {
        let Some(delta) = choice.get_mut("delta").and_then(|d| d.as_object_mut()) else {
            continue;
        };
        if delta.contains_key("reasoning") && !delta.contains_key("reasoning_content") {
            if let Some(v) = delta.remove("reasoning") {
                delta.insert("reasoning_content".to_string(), v);
            }
        }
    }
}

#[derive(Debug)]
struct ChunkTransformError {
    emitted: Bytes,
    #[allow(dead_code)]
    error: AppError,
}

impl ChunkTransformError {
    fn new(output: String, error: AppError) -> Self {
        Self {
            emitted: Bytes::from(output),
            error,
        }
    }
}

/// Line-buffered SSE transformer that handles data split across chunk boundaries.
/// Always normalizes chat completion chunks (`delta.reasoning` → `delta.reasoning_content`,
/// reasoning count mirrored into `usage.completion_tokens_details`)
/// and optionally applies an additional transform (e.g. encryption).
/// Fail-closed: if a data line contains JSON that cannot be transformed, the stream errors.
struct SseTransformer {
    /// Raw bytes of the line still being received. Kept as bytes because a
    /// network chunk can end in the middle of a multi-byte character; a line
    /// is only decoded once its newline has arrived.
    line_buffer: Vec<u8>,
    extra_transform: Option<crate::encryption::ChunkTransform>,
    stream_end_transform: Option<crate::encryption::StreamEndTransform>,
    served_model: Option<String>,
    default_object: &'static str,
    last_meta: crate::encryption::StreamEndMetadata,
    error_seen: bool,
    terminal_emitted: bool,
    clean_end_emitted: bool,
    aborted: bool,
    /// Trailing newline count emitted so far (clamped to 2; starts at 2 because
    /// start-of-stream is a valid SSE record boundary). Ensures synthetic v4
    /// terminal frames (`encrypted_end`/`encrypted_abort`) always start on a
    /// clean record boundary even after partial/unterminated upstream chunks.
    trailing_newlines: u8,
}

impl SseTransformer {
    fn new(extra_transform: Option<crate::encryption::ChunkTransform>) -> Self {
        Self {
            line_buffer: Vec::new(),
            extra_transform,
            stream_end_transform: None,
            served_model: None,
            default_object: "chat.completion.chunk",
            last_meta: crate::encryption::StreamEndMetadata::default(),
            error_seen: false,
            terminal_emitted: false,
            clean_end_emitted: false,
            aborted: false,
            trailing_newlines: 2,
        }
    }

    fn push_output(&mut self, output: &mut String, text: &str) {
        output.push_str(text);
        for b in text.bytes() {
            match b {
                b'\n' => self.trailing_newlines = self.trailing_newlines.saturating_add(1).min(2),
                b'\r' => {}
                _ => self.trailing_newlines = 0,
            }
        }
    }

    fn push_record_boundary(&mut self, output: &mut String) {
        while self.trailing_newlines < 2 {
            output.push('\n');
            self.trailing_newlines += 1;
        }
    }

    fn with_stream_end_transform(
        mut self,
        stream_end_transform: Option<crate::encryption::StreamEndTransform>,
    ) -> Self {
        self.stream_end_transform = stream_end_transform;
        self
    }

    fn with_served_model(mut self, served_model: Option<String>) -> Self {
        self.served_model = served_model;
        self
    }

    fn with_default_object(mut self, default_object: &'static str) -> Self {
        self.default_object = default_object;
        self
    }

    fn is_v4(&self) -> bool {
        self.stream_end_transform.is_some()
    }

    fn is_error_event(parsed: &serde_json::Value) -> bool {
        extract_json_error(parsed).is_some()
    }

    fn effective_meta(&self) -> crate::encryption::StreamEndMetadata {
        let mut meta = self.last_meta.clone();
        if meta.object.is_none() {
            meta.object = Some(self.default_object.to_string());
        }
        meta
    }

    fn capture_meta(&mut self, parsed: &serde_json::Value) {
        if Self::is_error_event(parsed) {
            self.error_seen = true;
            return;
        }
        if let Some(id) = parsed.get("id").and_then(|v| v.as_str()) {
            self.last_meta.id = Some(id.to_string());
        }
        if let Some(obj) = parsed.get("object").and_then(|v| v.as_str()) {
            self.last_meta.object = Some(obj.to_string());
        }
        if let Some(created) = parsed.get("created").and_then(|v| v.as_i64()) {
            self.last_meta.created = Some(created);
        }
        if let Some(model) = parsed.get("model").and_then(|v| v.as_str()) {
            self.last_meta.model = Some(model.to_string());
        }
    }

    fn emit_stream_end_if_needed(&mut self, output: &mut String) -> Result<(), AppError> {
        if self.error_seen || self.aborted || self.terminal_emitted {
            return Ok(());
        }
        if let Some(ref end_tx) = self.stream_end_transform {
            let meta = self.effective_meta();
            let end_value = end_tx.build_end(&meta)?;
            let serialized =
                serde_json::to_string(&end_value).map_err(|e| AppError::Internal(e.into()))?;
            self.push_record_boundary(output);
            output.push_str("data: ");
            output.push_str(&serialized);
            output.push_str("\n\n");
            self.trailing_newlines = 2;
            self.terminal_emitted = true;
            self.clean_end_emitted = true;
        }
        Ok(())
    }

    fn emit_stream_abort_if_needed(
        &mut self,
        parsed_err: &serde_json::Value,
        output: &mut String,
    ) -> Result<bool, AppError> {
        let Some(ref end_tx) = self.stream_end_transform else {
            return Ok(false);
        };
        self.aborted = true;
        if self.terminal_emitted {
            return Ok(true);
        }
        let err_obj = extract_json_error(parsed_err).unwrap_or_else(|| parsed_err.clone());
        let code = err_obj
            .get("code")
            .and_then(|v| v.as_u64())
            .and_then(|c| u16::try_from(c).ok());
        let err_type = err_obj
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("upstream_error");
        let meta = self.effective_meta();
        let abort_value = end_tx.build_abort(&meta, code, err_type)?;
        let serialized =
            serde_json::to_string(&abort_value).map_err(|e| AppError::Internal(e.into()))?;
        self.push_record_boundary(output);
        output.push_str("data: ");
        output.push_str(&serialized);
        output.push_str("\n\ndata: [DONE]\n\n");
        self.trailing_newlines = 2;
        self.terminal_emitted = true;
        Ok(true)
    }

    /// Emit a single authenticated `encrypted_abort` frame followed by `[DONE]`
    /// on any out-of-band mid-stream failure (read error, idle timeout, transform
    /// error, or missing `[DONE]`). Returns `None` if not v4 or if a terminal
    /// frame was already emitted.
    fn emit_abort_bytes(&mut self, code: Option<u16>, err_type: &str) -> Option<Bytes> {
        let end_tx = self.stream_end_transform.as_ref()?;
        self.aborted = true;
        if self.terminal_emitted {
            return None;
        }
        let meta = self.effective_meta();
        let abort_value = end_tx.build_abort(&meta, code, err_type).ok()?;
        let serialized = serde_json::to_string(&abort_value).ok()?;
        let mut out = String::new();
        self.push_record_boundary(&mut out);
        out.push_str("data: ");
        out.push_str(&serialized);
        out.push_str("\n\ndata: [DONE]\n\n");
        self.trailing_newlines = 2;
        self.terminal_emitted = true;
        Some(Bytes::from(out))
    }

    fn normalize_chunk(&self, parsed: &mut serde_json::Value) {
        normalize_chat_chunk(parsed);
        if let (Some(model), Some(object)) = (&self.served_model, parsed.as_object_mut()) {
            if let Some(current) = object.get_mut("model") {
                *current = serde_json::Value::String(model.clone());
            }
        }
    }

    /// Feed raw bytes into the buffer and return all complete transformed lines.
    /// Incomplete lines are buffered for the next call. On error, returns any
    /// already-transformed output produced earlier in the same chunk so callers
    /// can flush events whose sequence numbers have already advanced.
    fn process_chunk(&mut self, chunk: &[u8]) -> Result<Bytes, ChunkTransformError> {
        if self.stream_end_transform.is_some() && self.terminal_emitted {
            return Ok(Bytes::new());
        }
        self.line_buffer.extend_from_slice(chunk);

        let mut output = String::new();
        let strict_encrypted_sse = self.stream_end_transform.is_some();

        while let Some(newline_pos) = self.line_buffer.iter().position(|&b| b == b'\n') {
            // Extract the complete line including the newline. Only a complete
            // line is decoded, so a character split across chunks is whole here.
            let line_bytes: Vec<u8> = self.line_buffer.drain(..=newline_pos).collect();
            let full_line = match String::from_utf8(line_bytes) {
                Ok(line) => line,
                Err(e) => {
                    return Err(ChunkTransformError::new(
                        output,
                        AppError::Internal(anyhow::anyhow!(
                            "Received invalid UTF-8 in SSE stream: {}",
                            e.utf8_error()
                        )),
                    ));
                }
            };

            let trimmed = full_line.trim_end_matches(['\n', '\r']);
            if strict_encrypted_sse && self.terminal_emitted {
                // Once a complete v4 terminal pair (`encrypted_end` + `[DONE]\n\n`
                // or `encrypted_abort` + `[DONE]\n\n`) has been emitted, discard
                // any trailing bytes or blank lines from the upstream stream.
                continue;
            }
            let data = trimmed
                .strip_prefix("data: ")
                .or_else(|| trimmed.strip_prefix("data:"));

            if let Some(data) = data {
                let data = data.trim();
                if data == "[DONE]" {
                    if let Err(err) = self.emit_stream_end_if_needed(&mut output) {
                        return Err(ChunkTransformError::new(output, err));
                    }
                    if strict_encrypted_sse {
                        // Emit a complete canonical `[DONE]\n\n` record regardless
                        // of whether upstream split the blank separator across chunks.
                        self.push_record_boundary(&mut output);
                        self.push_output(&mut output, "data: [DONE]\n\n");
                        self.terminal_emitted = true;
                        break;
                    }
                    self.push_output(&mut output, &full_line);
                    continue;
                }
                if !data.is_empty() {
                    let mut parsed: serde_json::Value = match serde_json::from_str(data) {
                        Ok(val) => val,
                        Err(e) => {
                            return Err(ChunkTransformError::new(
                                output,
                                AppError::Internal(anyhow::anyhow!(
                                    "Failed to parse SSE data line: {e}"
                                )),
                            ));
                        }
                    };
                    self.normalize_chunk(&mut parsed);
                    self.capture_meta(&parsed);
                    let ending = &full_line[trimmed.len()..];
                    if Self::is_error_event(&parsed) {
                        match self.emit_stream_abort_if_needed(&parsed, &mut output) {
                            Ok(true) => break,
                            Ok(false) => {}
                            Err(err) => return Err(ChunkTransformError::new(output, err)),
                        }
                    }
                    if let Some(ref extra) = self.extra_transform {
                        if let Err(err) = (extra)(&mut parsed) {
                            return Err(ChunkTransformError::new(output, err));
                        }
                    }
                    let re_serialized = match serde_json::to_string(&parsed) {
                        Ok(s) => s,
                        Err(e) => {
                            return Err(ChunkTransformError::new(
                                output,
                                AppError::Internal(e.into()),
                            ));
                        }
                    };
                    self.push_output(&mut output, "data: ");
                    self.push_output(&mut output, &re_serialized);
                    self.push_output(&mut output, ending);
                    continue;
                }
            }
            if strict_encrypted_sse && !trimmed.is_empty() {
                // Under E2EE v4, never forward arbitrary non-data lines out of the TEE.
                if trimmed.starts_with(':') {
                    continue;
                }
                return Err(ChunkTransformError::new(
                    output,
                    AppError::Internal(anyhow::anyhow!(
                        "Unexpected non-data SSE line in encrypted stream"
                    )),
                ));
            }
            // Pass through non-data lines and empty lines
            self.push_output(&mut output, &full_line);
        }

        Ok(Bytes::from(output))
    }

    /// Flush any remaining buffered content at stream end.
    /// A well-formed SSE stream always ends lines with `\n`, but if the backend
    /// sends a final line without one, this ensures it is still transformed and
    /// forwarded so the signature hash (which covers all raw bytes) matches
    /// what the client receives.
    fn flush(&mut self) -> Result<Bytes, AppError> {
        if self.line_buffer.is_empty()
            || (self.stream_end_transform.is_some() && self.terminal_emitted)
        {
            self.line_buffer.clear();
            return Ok(Bytes::new());
        }
        let strict_encrypted_sse = self.stream_end_transform.is_some();
        let remaining = String::from_utf8(std::mem::take(&mut self.line_buffer)).map_err(|e| {
            AppError::Internal(anyhow::anyhow!(
                "Received invalid UTF-8 in SSE stream: {}",
                e.utf8_error()
            ))
        })?;
        let trimmed = remaining.trim_end_matches(['\n', '\r']);
        let data = trimmed
            .strip_prefix("data: ")
            .or_else(|| trimmed.strip_prefix("data:"));

        if let Some(data) = data {
            let data = data.trim();
            if data == "[DONE]" {
                let mut output = String::new();
                self.emit_stream_end_if_needed(&mut output)?;
                if strict_encrypted_sse {
                    self.push_record_boundary(&mut output);
                    self.push_output(&mut output, "data: [DONE]\n\n");
                    self.terminal_emitted = true;
                } else {
                    self.push_output(&mut output, &remaining);
                }
                return Ok(Bytes::from(output));
            }
            if !data.is_empty() {
                let mut parsed: serde_json::Value = serde_json::from_str(data).map_err(|e| {
                    AppError::Internal(anyhow::anyhow!("Failed to parse SSE data line: {e}"))
                })?;
                self.normalize_chunk(&mut parsed);
                self.capture_meta(&parsed);
                let mut output = String::new();
                let ending = &remaining[trimmed.len()..];
                if Self::is_error_event(&parsed)
                    && self.emit_stream_abort_if_needed(&parsed, &mut output)?
                {
                    return Ok(Bytes::from(output));
                }
                if let Some(ref extra) = self.extra_transform {
                    (extra)(&mut parsed)?;
                }
                let re_serialized =
                    serde_json::to_string(&parsed).map_err(|e| AppError::Internal(e.into()))?;
                self.push_output(&mut output, "data: ");
                self.push_output(&mut output, &re_serialized);
                self.push_output(&mut output, ending);
                return Ok(Bytes::from(output));
            }
        }
        if strict_encrypted_sse && !trimmed.is_empty() {
            return Err(AppError::Internal(anyhow::anyhow!(
                "Unexpected trailing non-data bytes in encrypted SSE stream"
            )));
        }
        let mut output = String::new();
        self.push_output(&mut output, &remaining);
        Ok(Bytes::from(output))
    }
}

/// Proxy a multipart request. Caller provides pre-computed request hash covering all field bytes.
pub async fn proxy_multipart_request(
    client: &reqwest::Client,
    url: &str,
    form: reqwest::multipart::Form,
    request_sha256: &str,
    opts: ProxyOpts,
) -> Result<Response, AppError> {
    let encrypted = opts.response_transform.is_some();
    proxy_multipart_request_inner(client, url, form, request_sha256, opts)
        .await
        .map_err(|err| err.for_encrypted_request(encrypted))
}

async fn proxy_multipart_request_inner(
    client: &reqwest::Client,
    url: &str,
    form: reqwest::multipart::Form,
    request_sha256: &str,
    mut opts: ProxyOpts,
) -> Result<Response, AppError> {
    let upstream_start = std::time::Instant::now();
    let req = apply_tracing_headers(client.post(url).multipart(form), opts.tracing_ids.as_ref());
    let response = req.send().await.map_err(|e| AppError::Internal(e.into()))?;
    metrics::histogram!("upstream_request_duration_seconds", "endpoint" => "multipart")
        .record(upstream_start.elapsed().as_secs_f64());

    let status = response.status();
    if !status.is_success() {
        let body = response.bytes().await.unwrap_or_else(|_| Bytes::from("{}"));
        let info = log_upstream_error(status, url, &body, opts.tracing_ids.as_ref());
        return Err(AppError::Upstream {
            status: effective_error_status(
                status.as_u16(),
                info.as_ref(),
                opts.map_queue_full_to_429,
            ),
            body,
        });
    }

    let response_bytes = response
        .bytes()
        .await
        .map_err(|e| AppError::Internal(e.into()))?;

    let mut response_data: serde_json::Value =
        serde_json::from_slice(&response_bytes).map_err(|e| AppError::Internal(e.into()))?;

    let response_id = match response_data.get("id").and_then(|v| v.as_str()) {
        Some(id) => id.to_string(),
        None => {
            let id = format!(
                "{}-{}",
                opts.id_prefix,
                &uuid::Uuid::new_v4().to_string().replace('-', "")[..24]
            );
            if let Some(obj) = response_data.as_object_mut() {
                obj.insert("id".to_string(), serde_json::Value::String(id.clone()));
            }
            id
        }
    };

    // A direct-key transcription without a positive duration cannot be
    // settled. Return an upstream error instead of a free successful result.
    if opts.usage_reporter.is_some()
        && matches!(opts.usage_type, UsageType::AudioTranscription)
        && build_usage_body(
            &opts.usage_type,
            &response_data,
            &opts.model_name,
            &response_id,
        )
        .is_none()
    {
        return Err(AppError::UpstreamParsed {
            status: StatusCode::BAD_GATEWAY,
            message: "Upstream response did not include billable audio duration".into(),
            error_type: "upstream_usage_missing".into(),
        });
    }

    set_direct_response_model(&mut response_data, &opts);

    // Prepare the report while plaintext usage is available. Submit it only
    // after the response has been transformed, signed, and constructed.
    let prepared_usage = prepare_direct_usage(&response_data, &response_id, &opts)?;
    if matches!(opts.usage_type, UsageType::ImageGeneration) {
        remove_image_diagnostics(&mut response_data);
    }
    let input_tokens = response_data
        .pointer("/usage/prompt_tokens")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    let output_tokens = response_data
        .pointer("/usage/completion_tokens")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);

    // Apply response transform (e.g., encryption) before hashing/signing.
    // The signature covers the response bytes the client actually receives.
    if let Some(transform) = opts.response_transform.take() {
        transform(&mut response_data)?;
    }

    // Serialize with compact separators (matching Python's separators=(",",":"))
    let final_body =
        serde_json::to_string(&response_data).map_err(|e| AppError::Internal(e.into()))?;
    let response_sha256 = hex::encode(Sha256::digest(final_body.as_bytes()));

    // Sign and cache
    let text = format!("{}:{request_sha256}:{response_sha256}", opts.model_name);
    let signed = opts.signing.sign_chat(&text).map_err(|e| {
        error!(error_kind = "signing", "Signing failed");
        AppError::Internal(e)
    })?;
    let signed_json = serde_json::to_string(&signed).map_err(|e| AppError::Internal(e.into()))?;
    opts.cache.set_chat(
        &response_id,
        &signed_json,
        signature_owner(opts.usage_reporter.as_ref()),
    );

    record_completed_request_for(
        opts.model_label,
        opts.tracing_ids.as_ref(),
        &opts.model_name,
        &response_id,
        input_tokens,
        output_tokens,
        upstream_start.elapsed(),
        "multipart",
    );

    let mut response = (
        StatusCode::OK,
        [("content-type", "application/json")],
        final_body,
    )
        .into_response();
    if let Some((inference_id, usage_body)) = prepared_usage {
        add_direct_inference_id(&mut response, Some(inference_id));
        spawn_usage_report(
            opts.usage_reporter
                .as_ref()
                .expect("prepared direct usage has a reporter"),
            usage_body,
        );
    }
    Ok(response)
}

/// Simple proxy without signing (for tokenize, metrics, models).
pub async fn proxy_simple(
    client: &reqwest::Client,
    url: &str,
    method: reqwest::Method,
    body: Option<&[u8]>,
    content_type: &str,
    timeout: Option<std::time::Duration>,
    tracing_ids: Option<&TracingIds>,
) -> Result<Response, AppError> {
    let mut builder = client.request(method, url);

    if let Some(body) = body {
        builder = builder
            .header("content-type", "application/json")
            .body(body.to_vec());
    }

    if let Some(timeout) = timeout {
        builder = builder.timeout(timeout);
    }
    builder = apply_tracing_headers(builder, tracing_ids);

    let upstream_start = std::time::Instant::now();
    let response = builder
        .send()
        .await
        .map_err(|e| AppError::Internal(e.into()))?;
    metrics::histogram!("upstream_request_duration_seconds", "endpoint" => "simple")
        .record(upstream_start.elapsed().as_secs_f64());

    let status = response.status();
    if !status.is_success() {
        let body = response.bytes().await.unwrap_or_else(|_| Bytes::from("{}"));
        let info = log_upstream_error(status, url, &body, tracing_ids);
        return Err(AppError::Upstream {
            status: effective_error_status(status.as_u16(), info.as_ref(), false),
            body,
        });
    }

    let response_bytes = response
        .bytes()
        .await
        .map_err(|e| AppError::Internal(e.into()))?;

    Ok(Response::builder()
        .status(StatusCode::OK)
        .header("content-type", content_type)
        .body(Body::from(response_bytes))
        .unwrap())
}

#[derive(Clone, Copy)]
pub(crate) struct CompletionContext {
    pub(crate) started_at: std::time::Instant,
    pub(crate) mode: &'static str,
}

/// Sign already-fetched JSON response bytes, cache the signature, and return a JSON response.
/// Used by privacy classification after it assembles the upstream body.
pub(crate) async fn sign_and_cache_json_response(
    response_bytes: &[u8],
    request_sha256: &str,
    mut opts: ProxyOpts,
    status: StatusCode,
    completion: Option<CompletionContext>,
) -> Result<Response, AppError> {
    // Parse JSON; if the backend sent content-type: application/json but the body
    // is empty or not valid JSON, wrap it in an empty object so we can still
    // generate an ID, sign, and cache.
    let mut response_data: serde_json::Value = match serde_json::from_slice(response_bytes) {
        Ok(data) => data,
        Err(_) => {
            debug!(
                error_kind = "invalid_json",
                "Response body not valid JSON, wrapping in empty object"
            );
            serde_json::json!({})
        }
    };

    let chat_id = match response_data.get("id").and_then(|v| v.as_str()) {
        Some(id) => id.to_string(),
        None => {
            let id = format!(
                "{}-{}",
                opts.id_prefix,
                &uuid::Uuid::new_v4().to_string().replace('-', "")[..24]
            );
            if let Some(obj) = response_data.as_object_mut() {
                obj.insert("id".to_string(), serde_json::Value::String(id.clone()));
            }
            debug!(id = %id, "Generated response ID");
            id
        }
    };

    set_direct_response_model(&mut response_data, &opts);

    // Prepare the report while plaintext usage is available. Submit it only
    // after the response has been transformed, signed, and constructed.
    let prepared_usage = prepare_direct_usage(&response_data, &chat_id, &opts)?;
    let input_tokens = response_data
        .pointer("/usage/prompt_tokens")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    let output_tokens = response_data
        .pointer("/usage/completion_tokens")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);

    // Apply response transform (e.g., encryption) before hashing/signing.
    // The signature covers the response bytes the client actually receives.
    if let Some(transform) = opts.response_transform.take() {
        transform(&mut response_data)?;
    }

    // Serialize with compact separators (matching Python's separators=(",",":"))
    let final_body =
        serde_json::to_string(&response_data).map_err(|e| AppError::Internal(e.into()))?;
    let response_sha256 = hex::encode(Sha256::digest(final_body.as_bytes()));

    // Sign and cache
    let text = format!("{}:{request_sha256}:{response_sha256}", opts.model_name);
    let signed = opts.signing.sign_chat(&text).map_err(|e| {
        error!(error_kind = "signing", "Signing failed");
        AppError::Internal(e)
    })?;
    let signed_json = serde_json::to_string(&signed).map_err(|e| AppError::Internal(e.into()))?;
    opts.cache.set_chat(
        &chat_id,
        &signed_json,
        signature_owner(opts.usage_reporter.as_ref()),
    );

    if let Some(completion) = completion {
        record_completed_request_for(
            opts.model_label,
            opts.tracing_ids.as_ref(),
            &opts.model_name,
            &chat_id,
            input_tokens,
            output_tokens,
            completion.started_at.elapsed(),
            completion.mode,
        );
    }

    let mut response = Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Body::from(final_body))
        .unwrap();
    if let Some((inference_id, usage_body)) = prepared_usage {
        add_direct_inference_id(&mut response, Some(inference_id));
        spawn_usage_report(
            opts.usage_reporter
                .as_ref()
                .expect("prepared direct usage has a reporter"),
            usage_body,
        );
    }
    Ok(response)
}

/// Drop guard that tracks the streaming_connections gauge.
/// Increments on creation, decrements on drop — guarantees they stay paired.
pub(crate) struct StreamingGuard;

impl StreamingGuard {
    pub(crate) fn new() -> Self {
        metrics::gauge!("streaming_connections").increment(1);
        Self
    }
}

impl Drop for StreamingGuard {
    fn drop(&mut self) {
        metrics::gauge!("streaming_connections").decrement(1);
    }
}

/// Line-buffered SSE parser that handles data split across chunk boundaries.
/// Extracts `chat_id` from the first JSON chunk and detects the `[DONE]` marker.
pub struct SseParser {
    line_buffer: String,
    /// Trailing bytes of a character split across chunks.
    utf8_carry: Vec<u8>,
    pub chat_id: Option<String>,
    pub seen_done: bool,
    /// Whether the stream has emitted client-visible generation progress.
    /// A role-only chat chunk is metadata, not progress: vLLM emits it before
    /// hidden reasoning and may then remain byte-silent for an unbounded time.
    pub seen_generation_progress: bool,
    /// Whether the model has produced output (content, reasoning, tool
    /// calls, or completion text): the time-to-first-token event. Role-only
    /// chunks, usage-only chunks, errors and `[DONE]` do not count.
    pub seen_generation_output: bool,
    /// Token usage extracted from the final SSE chunk (prompt_tokens, completion_tokens).
    pub usage: Option<(i64, i64)>,
    pub finish_reason: Option<String>,
    cached_tokens: Option<i64>,
    /// The first `data: {"error": …}` event seen, until taken.
    error_event: Option<serde_json::Value>,
}

impl Default for SseParser {
    fn default() -> Self {
        Self::new()
    }
}

impl SseParser {
    pub fn new() -> Self {
        Self {
            line_buffer: String::new(),
            utf8_carry: Vec::new(),
            chat_id: None,
            seen_done: false,
            seen_generation_progress: false,
            seen_generation_output: false,
            usage: None,
            finish_reason: None,
            cached_tokens: None,
            error_event: None,
        }
    }

    /// The engine's error event, if one arrived (taken once).
    pub fn take_error_event(&mut self) -> Option<serde_json::Value> {
        self.error_event.take()
    }

    pub fn process_chunk(&mut self, chunk: &[u8]) -> bool {
        push_utf8_chunk(&mut self.line_buffer, &mut self.utf8_carry, chunk);

        let mut chunk_has_generation_progress = false;

        // Process all complete lines in the buffer.
        // We extract state changes from borrowed data first, then mutate,
        // to avoid allocating a String copy of each line.
        while let Some(newline_pos) = self.line_buffer.find('\n') {
            let line_end =
                if newline_pos > 0 && self.line_buffer.as_bytes()[newline_pos - 1] == b'\r' {
                    newline_pos - 1
                } else {
                    newline_pos
                };

            // Borrow the line from the buffer, extract what we need, then release the borrow
            let (
                is_done,
                extracted_id,
                extracted_usage,
                has_generation_progress,
                has_generation_output,
                extracted_finish,
                error_event,
            ) = {
                let line = &self.line_buffer[..line_end];
                let data = line
                    .strip_prefix("data: ")
                    .or_else(|| line.strip_prefix("data:"))
                    .unwrap_or(line)
                    .trim();

                if data.is_empty() {
                    (false, None, None, false, false, None, None)
                } else if data == "[DONE]" {
                    (true, None, None, true, false, None, None)
                } else if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(data) {
                    let id = if self.chat_id.is_none() {
                        parsed
                            .get("id")
                            .and_then(|id| id.as_str().map(String::from))
                    } else {
                        None
                    };
                    // Capture usage from any chunk that has it (typically the final one)
                    let usage = parsed
                        .get("usage")
                        .filter(|u| u.is_object())
                        .and_then(|usage| {
                            let input = usage
                                .get("prompt_tokens")
                                .and_then(|v| v.as_i64())
                                .unwrap_or(0);
                            let output = usage
                                .get("completion_tokens")
                                .and_then(|v| v.as_i64())
                                .unwrap_or(0);
                            if input > 0 || output > 0 {
                                Some(((input, output), cached_tokens(usage, input)))
                            } else {
                                None
                            }
                        });
                    let progress = sse_value_has_generation_progress(&parsed);
                    let output = sse_value_has_generation_output(&parsed);
                    let finish =
                        parsed
                            .get("choices")
                            .and_then(|c| c.as_array())
                            .and_then(|choices| {
                                choices.iter().find_map(|choice| {
                                    choice
                                        .get("finish_reason")
                                        .and_then(|v| v.as_str())
                                        .map(String::from)
                                })
                            });
                    let error_event = if self.error_event.is_none() {
                        extract_json_error(&parsed)
                    } else {
                        None
                    };
                    (false, id, usage, progress, output, finish, error_event)
                } else {
                    (false, None, None, false, false, None, None)
                }
            };
            if has_generation_output {
                self.seen_generation_output = true;
            }
            if let Some(error_event) = error_event {
                self.error_event = Some(error_event);
            }

            if is_done {
                self.seen_done = true;
            }
            if let Some(id) = extracted_id {
                self.chat_id = Some(id);
            }
            if let Some((usage, cached_tokens)) = extracted_usage {
                self.usage = Some(usage);
                self.cached_tokens = cached_tokens
                    .or_else(|| self.cached_tokens.map(|tokens| tokens.min(usage.0.max(0))));
            }
            if let Some(finish) = extracted_finish {
                self.finish_reason = Some(finish);
            }
            if has_generation_progress {
                self.seen_generation_progress = true;
                chunk_has_generation_progress = true;
            }

            // Remove the processed line in-place (no allocation, just memmove)
            self.line_buffer.drain(..newline_pos + 1);
        }

        chunk_has_generation_progress
    }

    /// Dispatch a final unterminated SSE line at end-of-stream. SSE permits
    /// the last event line to omit its newline, including `data: [DONE]`.
    pub fn finish(&mut self) {
        if !self.line_buffer.is_empty() {
            let _ = self.process_chunk(b"\n");
        }
    }
}

/// The model produced output: a chat delta with content, reasoning or tool
/// calls, or completion text. Unlike `sse_value_has_generation_progress`
/// this excludes errors, usage-only chunks, `finish_reason`-only chunks and
/// unknown schemas, so it marks the first token rather than any activity.
fn sse_value_has_generation_output(value: &serde_json::Value) -> bool {
    if extract_json_error(value).is_some() {
        return false;
    }
    let Some(choices) = value.get("choices").and_then(serde_json::Value::as_array) else {
        return false;
    };
    choices.iter().any(|choice| {
        if choice.get("text").is_some_and(json_value_has_payload) {
            return true;
        }
        choice
            .get("delta")
            .and_then(serde_json::Value::as_object)
            .is_some_and(|delta| {
                [
                    "content",
                    "reasoning_content",
                    "reasoning",
                    "tool_calls",
                    "function_call",
                ]
                .iter()
                .any(|key| delta.get(*key).is_some_and(json_value_has_payload))
            })
    })
}

fn sse_value_has_generation_progress(value: &serde_json::Value) -> bool {
    if value.get("error").is_some_and(|error| !error.is_null())
        || value.get("usage").is_some_and(|usage| !usage.is_null())
    {
        return true;
    }

    let Some(choices) = value.get("choices").and_then(serde_json::Value::as_array) else {
        // Non-chat streaming protocols (for example Responses API events) do
        // not use `choices`. Conservatively treat every parsed data event as
        // progress so unknown-but-forwarded schemas retain the historical
        // watchdog behavior. Known chat metadata is classified below.
        return true;
    };

    choices.iter().any(|choice| {
        if choice
            .get("finish_reason")
            .is_some_and(|reason| !reason.is_null())
        {
            return true;
        }
        if choice.get("text").is_some_and(json_value_has_payload) {
            return true;
        }
        choice
            .get("delta")
            .and_then(serde_json::Value::as_object)
            .is_some_and(|delta| {
                delta
                    .iter()
                    .any(|(key, value)| key != "role" && json_value_has_payload(value))
            })
    })
}

fn json_value_has_payload(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(value) => *value,
        serde_json::Value::Number(_) => true,
        serde_json::Value::String(value) => !value.is_empty(),
        serde_json::Value::Array(value) => !value.is_empty(),
        serde_json::Value::Object(value) => !value.is_empty(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::{AuthPath, IngressRouteKind, RequestSource};
    use crate::cache::ChatCache;
    use crate::encryption::ChunkTransform;
    use crate::signing::{EcdsaContext, Ed25519Context, SigningPair};

    #[test]
    fn strip_client_request_ids_removes_backend_id_fields() {
        let mut body = serde_json::json!({
            "model": "m",
            "messages": [],
            "rid": "client-chosen-123",
            "request_id": "client-chosen-456",
            "temperature": 0.5,
        });
        strip_client_request_ids(&mut body);
        assert!(body.get("rid").is_none());
        assert!(body.get("request_id").is_none());
        // Unrelated fields are untouched.
        assert_eq!(body["model"], "m");
        assert_eq!(body["temperature"], 0.5);

        // No-op on a non-object body.
        let mut array = serde_json::json!([1, 2, 3]);
        strip_client_request_ids(&mut array);
        assert_eq!(array, serde_json::json!([1, 2, 3]));
    }

    #[test]
    fn request_metric_labels_preserve_only_bounded_source_dimensions() {
        let tracing_ids = Some(TracingIds {
            request_id: uuid::Uuid::new_v4().to_string(),
            upstream_request_id: uuid::Uuid::new_v4().to_string(),
            request_id_inbound: true,
            org_id: Some("not-emitted-as-a-label".to_string()),
            workspace_id: None,
            request_source: Some(RequestSource {
                auth_path: AuthPath::TrustedConfigToken,
                ingress_route: IngressRouteKind::LongIndexed,
                caller: crate::auth::CALLER_UNLABELED,
            }),
            forward_tenant_headers: true,
            record: Default::default(),
        });

        let labels = request_metric_labels(tracing_ids.as_ref());
        assert_eq!(labels.auth_path, "trusted_config_token");
        assert_eq!(labels.ingress_route, "long_indexed");
        assert_eq!(labels.tenant_context, "trusted_headers");
        assert_eq!(labels.request_id_origin, "inbound");
        assert_eq!(labels.caller, "unlabeled");

        let direct_ids = Some(TracingIds {
            request_id: uuid::Uuid::new_v4().to_string(),
            upstream_request_id: uuid::Uuid::new_v4().to_string(),
            request_id_inbound: false,
            org_id: Some("org-verified-but-not-a-metric-label".to_string()),
            workspace_id: Some("workspace-verified-but-not-a-metric-label".to_string()),
            request_source: Some(RequestSource {
                auth_path: AuthPath::CloudApiKey,
                ingress_route: IngressRouteKind::Canonical,
                caller: crate::auth::CALLER_API_KEY,
            }),
            forward_tenant_headers: false,
            record: Default::default(),
        });
        let direct_labels = request_metric_labels(direct_ids.as_ref());
        assert_eq!(direct_labels.auth_path, "cloud_api_key");
        assert_eq!(direct_labels.ingress_route, "canonical");
        assert_eq!(direct_labels.tenant_context, "verified");
        assert_eq!(direct_labels.request_id_origin, "generated");
        assert_eq!(direct_labels.caller, "api_key");
        assert_eq!(request_metric_labels(None).caller, "unknown");

        let trusted_without_tenant = Some(TracingIds {
            request_id: uuid::Uuid::new_v4().to_string(),
            upstream_request_id: uuid::Uuid::new_v4().to_string(),
            request_id_inbound: false,
            org_id: None,
            workspace_id: None,
            request_source: Some(RequestSource {
                auth_path: AuthPath::TrustedConfigToken,
                ingress_route: IngressRouteKind::Canonical,
                caller: crate::auth::CALLER_UNLABELED,
            }),
            forward_tenant_headers: true,
            record: Default::default(),
        });
        assert_eq!(
            request_metric_labels(trusted_without_tenant.as_ref()).tenant_context,
            "trusted_no_tenant"
        );
    }

    #[test]
    fn tenant_context_label_separates_customer_streams_from_probes() {
        let customer = Some(TracingIds {
            request_id: uuid::Uuid::new_v4().to_string(),
            upstream_request_id: uuid::Uuid::new_v4().to_string(),
            request_id_inbound: true,
            org_id: Some("org".to_string()),
            workspace_id: Some("workspace".to_string()),
            request_source: Some(RequestSource {
                auth_path: AuthPath::CloudApiKey,
                ingress_route: IngressRouteKind::Canonical,
                caller: crate::auth::CALLER_API_KEY,
            }),
            forward_tenant_headers: false,
            record: Default::default(),
        });

        let probe = Some(TracingIds {
            request_id: uuid::Uuid::new_v4().to_string(),
            upstream_request_id: uuid::Uuid::new_v4().to_string(),
            request_id_inbound: false,
            org_id: None,
            workspace_id: None,
            request_source: None,
            forward_tenant_headers: false,
            record: Default::default(),
        });

        assert_eq!(tenant_context_label(customer.as_ref()), "verified");
        assert_eq!(
            tenant_context_label(probe.as_ref()),
            "absent",
            "health probes carry no tenant, so an incomplete-stream count must be \
             separable from customer traffic"
        );
        assert_eq!(tenant_context_label(None), "unknown");
    }

    fn reporter_with(
        usage_token: Option<&str>,
        org_id: Option<&str>,
        workspace_id: Option<&str>,
        api_key_id: Option<&str>,
    ) -> UsageReporter {
        UsageReporter {
            http_client: reqwest::Client::new(),
            cloud_api_url: Some("http://cloud-api.invalid".to_string()),
            model_name: "test-model".to_string(),
            cloud_api_usage_token: usage_token.map(String::from),
            org_id: org_id.map(String::from),
            workspace_id: workspace_id.map(String::from),
            api_key_id: api_key_id.map(String::from),
            discount_to_user: None,
            model_label: None,
            request_id: Some("550e8400-e29b-41d4-a716-446655440000".to_string()),
            request_source: RequestSource {
                auth_path: AuthPath::CloudApiKey,
                ingress_route: IngressRouteKind::Canonical,
                caller: crate::auth::CALLER_API_KEY,
            },
            delivery: Default::default(),
        }
    }

    #[test]
    fn test_can_use_service_token_path_requires_all_fields() {
        // Token + all three identity fields: green light.
        assert!(
            reporter_with(Some("tok"), Some("org"), Some("ws"), Some("key"),)
                .can_use_service_token_path()
        );

        // Token missing: reporting is skipped (no legacy fallback) even if
        // identity is fully populated.
        assert!(
            !reporter_with(None, Some("org"), Some("ws"), Some("key")).can_use_service_token_path()
        );

        // Any identity field missing: reporting is skipped. Mirrors the
        // "older cloud-api hasn't shipped /v1/check_api_key changes yet"
        // case where the auth response returned `None`s.
        for (org, ws, key) in [
            (None, Some("ws"), Some("key")),
            (Some("org"), None, Some("key")),
            (Some("org"), Some("ws"), None),
        ] {
            assert!(
                !reporter_with(Some("tok"), org, ws, key).can_use_service_token_path(),
                "missing identity field should disable service-token path: \
                 org={org:?} ws={ws:?} key={key:?}"
            );
        }

        // Nothing configured: reporting is skipped.
        assert!(!reporter_with(None, None, None, None).can_use_service_token_path());
    }

    /// The reporter's cloud-api URL is required over HTTP and not over SQS.
    #[test]
    fn the_reporter_gate_needs_cloud_api_only_over_http() {
        assert!(may_report(Some("https://cloud"), true));
        assert!(!may_report(None, true));
        assert!(may_report(None, false));
        assert!(may_report(Some("https://cloud"), false));
    }

    /// The SQS transport sends to the queue: it needs neither cloud-api's URL
    /// nor its usage token, but the identity of the report is still required.
    /// The HTTP transport keeps requiring the token.
    #[test]
    fn the_sqs_transport_reports_without_cloud_api_url_or_usage_token() {
        use crate::usage_report::{
            SqsSettings, UsageReportDelivery, UsageReportPolicy, UsageReportTransport,
        };
        let sqs = UsageReportDelivery::for_transport(
            UsageReportPolicy::default(),
            &UsageReportTransport::Sqs(SqsSettings {
                queue_url: "https://sqs.example/123/usage".to_string(),
                region: "us-east-1".to_string(),
                endpoint: None,
                credentials_url: "http://127.0.0.1:9".to_string(),
            }),
        );
        let mut queued = reporter_with(None, Some("org"), Some("ws"), Some("key"));
        queued.cloud_api_url = None;
        queued.delivery = sqs;
        assert!(queued.can_use_service_token_path());

        let mut without_identity = queued.clone();
        without_identity.org_id = None;
        assert!(!without_identity.can_use_service_token_path());

        let http = reporter_with(None, Some("org"), Some("ws"), Some("key"));
        assert!(http.delivery.is_http());
        assert!(!http.can_use_service_token_path());
    }

    #[test]
    fn complete_usage_body_adds_identity_and_the_configured_discount() {
        let usage = || {
            build_usage_body(
                &UsageType::ChatCompletion,
                &serde_json::json!({"usage": {"prompt_tokens": 12, "completion_tokens": 7}}),
                "test-model",
                "chatcmpl-1",
            )
            .unwrap()
        };
        let mut reporter = reporter_with(Some("tok"), Some("org"), Some("ws"), Some("key"));

        // No discount configured: identity only, no `discount_to_user` at all.
        let mut body = usage();
        complete_usage_body(&reporter, &mut body).unwrap();
        assert_eq!(body["organization_id"], "org");
        assert_eq!(body["workspace_id"], "ws");
        assert_eq!(body["api_key_id"], "key");
        assert!(body.get("discount_to_user").is_none(), "{body}");

        // Configured: a top-level JSON number next to the identity, and the
        // usage itself untouched (cloud-api applies it after pricing).
        reporter.discount_to_user = Some(0.15);
        let mut body = usage();
        complete_usage_body(&reporter, &mut body).unwrap();
        assert_eq!(body["organization_id"], "org");
        assert_eq!(body["workspace_id"], "ws");
        assert_eq!(body["api_key_id"], "key");
        assert!(body["discount_to_user"].is_f64(), "{body}");
        assert_eq!(body["discount_to_user"].as_f64(), Some(0.15));
        assert_eq!(body["input_tokens"], 12);
        assert_eq!(body["output_tokens"], 7);
        assert_eq!(body["id"], "chatcmpl-1");
        assert!(
            serde_json::to_string(&body)
                .unwrap()
                .contains(r#""discount_to_user":0.15"#),
            "{body}"
        );
    }

    #[test]
    fn complete_usage_body_refuses_a_body_that_is_not_an_object() {
        let mut reporter = reporter_with(Some("tok"), Some("org"), Some("ws"), Some("key"));
        reporter.discount_to_user = Some(0.15);
        for (mut body, kind) in [
            (serde_json::Value::Null, "null"),
            (serde_json::json!(true), "bool"),
            (serde_json::json!(1), "number"),
            (serde_json::json!("usage"), "string"),
            (serde_json::json!([]), "array"),
        ] {
            let before = body.clone();
            assert_eq!(complete_usage_body(&reporter, &mut body), Err(kind));
            assert_eq!(body, before, "a refused body is left untouched");
        }
    }

    #[test]
    fn usage_report_outcomes_are_bounded_and_status_classification_is_stable() {
        assert_eq!(
            classify_usage_http_status(reqwest::StatusCode::OK),
            UsageReportOutcome::Accepted
        );
        assert_eq!(
            classify_usage_http_status(reqwest::StatusCode::UNAUTHORIZED),
            UsageReportOutcome::Http4xx
        );
        assert_eq!(
            classify_usage_http_status(reqwest::StatusCode::SERVICE_UNAVAILABLE),
            UsageReportOutcome::Http5xx
        );
        assert_eq!(
            classify_usage_http_status(reqwest::StatusCode::TEMPORARY_REDIRECT),
            UsageReportOutcome::HttpOther
        );

        let labels = [
            UsageReportOutcome::Accepted,
            UsageReportOutcome::Http4xx,
            UsageReportOutcome::Http5xx,
            UsageReportOutcome::HttpOther,
            UsageReportOutcome::Timeout,
            UsageReportOutcome::ConnectError,
            UsageReportOutcome::TransportError,
            UsageReportOutcome::MissingUsageToken,
            UsageReportOutcome::MissingAuthIdentity,
            UsageReportOutcome::InvalidBody,
            UsageReportOutcome::MissingBillableUsage,
            UsageReportOutcome::MissingResponseId,
            UsageReportOutcome::QueueFull,
            UsageReportOutcome::DeadlineExceeded,
            UsageReportOutcome::SqsThrottled,
            UsageReportOutcome::SqsDenied,
            UsageReportOutcome::SqsInvalid,
            UsageReportOutcome::Sqs5xx,
            UsageReportOutcome::SqsCredentials,
            UsageReportOutcome::SqsUnknown,
        ]
        .map(UsageReportOutcome::as_label);
        assert_eq!(labels.len(), 20);
        assert!(labels.iter().all(|label| !label.is_empty()));
    }

    #[test]
    fn test_build_usage_body_chat_completion() {
        let resp = serde_json::json!({
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 7,
                "prompt_tokens_details": {"cached_tokens": 9}
            }
        });
        let body = build_usage_body(&UsageType::ChatCompletion, &resp, "m", "id-1").unwrap();
        assert_eq!(body["type"], "chat_completion");
        assert_eq!(body["model"], "m");
        assert_eq!(body["input_tokens"], 12);
        assert_eq!(body["output_tokens"], 7);
        assert_eq!(body["cache_read_tokens"], 9);
        assert_eq!(body["id"], "id-1");
    }

    #[test]
    fn test_build_usage_body_image_generation() {
        let resp = serde_json::json!({"data": [{}, {}, {}]});
        let body = build_usage_body(&UsageType::ImageGeneration, &resp, "m", "id-2").unwrap();
        assert_eq!(body["type"], "image_generation");
        assert_eq!(body["image_count"], 3);
        assert!(body.get("input_tokens").is_none());
    }

    #[test]
    fn audio_usage_requires_positive_finite_duration() {
        let resp = serde_json::json!({"usage": {"type": "duration", "seconds": 1.25}});
        let body = build_usage_body(&UsageType::AudioTranscription, &resp, "m", "trans-1")
            .expect("positive duration is billable");
        assert_eq!(body["type"], "audio_transcription");
        assert_eq!(body["duration_seconds"], 2);
        assert_eq!(body["id"], "trans-1");

        for duration in [serde_json::json!(1.25), serde_json::json!("1.25")] {
            let resp = serde_json::json!({"text": "synthetic", "duration": duration});
            let body = build_usage_body(&UsageType::AudioTranscription, &resp, "m", "trans-2")
                .expect("verbose transcription duration is billable");
            assert_eq!(body["duration_seconds"], 2);
        }

        for seconds in [0.0, -1.0, f64::MAX] {
            let resp = serde_json::json!({"usage": {"type": "duration", "seconds": seconds}});
            assert!(build_usage_body(&UsageType::AudioTranscription, &resp, "m", "x").is_none());
        }
        assert!(build_usage_body(
            &UsageType::AudioTranscription,
            &serde_json::json!({}),
            "m",
            "x"
        )
        .is_none());
        assert!(build_usage_body(
            &UsageType::AudioTranscription,
            &serde_json::json!({"usage": {"type": "tokens", "seconds": 1}}),
            "m",
            "x"
        )
        .is_none());
        for duration in [
            serde_json::json!(0),
            serde_json::json!(-1),
            serde_json::json!("NaN"),
            serde_json::json!("not-a-number"),
            serde_json::json!(i32::MAX as f64 + 1.0),
        ] {
            let resp = serde_json::json!({"duration": duration});
            assert!(build_usage_body(&UsageType::AudioTranscription, &resp, "m", "x").is_none());
        }
        assert!(build_usage_body(
            &UsageType::AudioTranscription,
            &serde_json::json!({"duration": 1, "usage": {"type": "tokens", "seconds": 1}}),
            "m",
            "x"
        )
        .is_none());
    }

    #[test]
    fn image_response_drops_engine_diagnostics() {
        let mut response = serde_json::json!({
            "data": [{"b64_json": "image", "file_path": "/engine/image.jpg", "peak_memory_mb": 10}],
            "peak_memory_mb": 10,
            "inference_time_s": 1.5,
            "id": "img-1"
        });
        remove_image_diagnostics(&mut response);
        assert_eq!(
            response,
            serde_json::json!({"data": [{"b64_json": "image"}], "id": "img-1"})
        );
    }

    #[test]
    fn test_build_usage_body_input_only_kinds_label_and_shape() {
        // embedding / rerank / score share the embeddings response shape
        // (top-level usage.prompt_tokens, no completion tokens) and report
        // input-only usage under their own label.
        let resp = serde_json::json!({
            "usage": {"prompt_tokens": 42, "total_tokens": 42}
        });
        for (ty, label) in [
            (UsageType::Embedding, "embedding"),
            (UsageType::Rerank, "rerank"),
            (UsageType::Score, "score"),
        ] {
            let body = build_usage_body(&ty, &resp, "m", "id-3").unwrap();
            assert_eq!(body["type"], label, "wrong label for {label}");
            assert_eq!(body["input_tokens"], 42);
            // No output_tokens for input-only kinds — cloud-api's wire
            // variant carries input_tokens only.
            assert!(
                body.get("output_tokens").is_none(),
                "{label} must not report output_tokens"
            );
            assert_eq!(body["id"], "id-3");
        }
    }

    /// The election has to be decided by the channel, not by the timer: a
    /// verdict handed over before the close is served, anything later is not.
    #[test]
    fn a_verdict_sent_before_the_deadline_election_wins_it() {
        let (start_tx, mut start_rx) = tokio::sync::oneshot::channel::<Result<(), AppError>>();
        let refused = std::sync::atomic::AtomicBool::new(false);
        start_tx.send(Ok(())).expect("the receiver is alive");

        assert!(matches!(
            elect_over_deadline(&mut start_rx, &refused),
            Some(Ok(()))
        ));
        // The flag is set eagerly; the task only acts on it when its hand-off
        // failed, which this one did not.
        assert!(refused.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn a_refused_deadline_election_fails_every_later_hand_off() {
        let (start_tx, mut start_rx) = tokio::sync::oneshot::channel::<Result<(), AppError>>();
        let refused = std::sync::atomic::AtomicBool::new(false);

        assert!(elect_over_deadline(&mut start_rx, &refused).is_none());
        // Whatever the task does next it cannot deliver a verdict, and the
        // failure is exactly where it reads the refusal.
        assert!(start_tx.send(Ok(())).is_err());
        assert!(refused.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn first_token_deadline_refusal_is_a_counted_429() {
        let deadline = FirstTokenDeadline {
            started_at: std::time::Instant::now(),
            budget: std::time::Duration::from_millis(8_500),
            estimated_tokens: 1_234,
            retry_after_secs: 2,
            model: None,
        };
        assert!(deadline.remaining().is_some());

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let refusal = metrics::with_local_recorder(&recorder, || deadline.refusal());
        assert!(
            handle
                .render()
                .contains("first_token_deadline_refusals_total 1"),
            "{}",
            handle.render()
        );

        let response = axum::response::IntoResponse::into_response(refusal);
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            response
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("2")
        );
    }

    #[test]
    fn test_build_usage_body_privacy_classify_sums_nested_input_tokens() {
        let resp = serde_json::json!({
            "data": [
                {"index": 0, "usage": {"input_tokens": 12}},
                {"index": 1, "usage": {"input_tokens": 30}}
            ]
        });
        let body =
            build_usage_body(&UsageType::PrivacyClassify, &resp, "privacy-model", "id-4").unwrap();
        assert_eq!(body["type"], "privacy_classify");
        assert_eq!(body["model"], "privacy-model");
        assert_eq!(body["input_tokens"], 42);
        assert_eq!(body["id"], "id-4");
    }

    #[test]
    fn test_build_usage_body_returns_none_when_nothing_billable() {
        // No usage object at all.
        assert!(
            build_usage_body(&UsageType::Embedding, &serde_json::json!({}), "m", "x").is_none()
        );
        // Zero tokens.
        let zero = serde_json::json!({"usage": {"prompt_tokens": 0}});
        assert!(build_usage_body(&UsageType::Rerank, &zero, "m", "x").is_none());
        // Chat with both token counts zero.
        let zero_chat = serde_json::json!({"usage": {"prompt_tokens": 0, "completion_tokens": 0}});
        assert!(build_usage_body(&UsageType::ChatCompletion, &zero_chat, "m", "x").is_none());
        let negative_input =
            serde_json::json!({"usage": {"prompt_tokens": -1, "completion_tokens": 2}});
        assert!(build_usage_body(&UsageType::ChatCompletion, &negative_input, "m", "x").is_none());
        let negative_output =
            serde_json::json!({"usage": {"prompt_tokens": 2, "completion_tokens": -1}});
        assert!(build_usage_body(&UsageType::ChatCompletion, &negative_output, "m", "x").is_none());
        let negative_input_only = serde_json::json!({"usage": {"prompt_tokens": -1}});
        assert!(build_usage_body(&UsageType::Embedding, &negative_input_only, "m", "x").is_none());
        // Empty image data array.
        let no_images = serde_json::json!({"data": []});
        assert!(build_usage_body(&UsageType::ImageGeneration, &no_images, "m", "x").is_none());
        let no_privacy_usage = serde_json::json!({"data": [{"spans": []}]});
        assert!(
            build_usage_body(&UsageType::PrivacyClassify, &no_privacy_usage, "m", "x").is_none()
        );
    }

    /// Build a ProxyOpts with fixed signing keys for deterministic tests.
    fn test_proxy_opts() -> ProxyOpts {
        let ecdsa_key: [u8; 32] = [
            0xac, 0x09, 0x74, 0xbe, 0xc3, 0x9a, 0x17, 0xe3, 0x6b, 0xa4, 0xa6, 0xb4, 0xd2, 0x38,
            0xff, 0x94, 0x4b, 0xac, 0xb3, 0x5e, 0x5d, 0xc4, 0xaf, 0x0f, 0x33, 0x47, 0xe5, 0x87,
            0x31, 0x79, 0x67, 0x0f,
        ];
        let ed25519_key: [u8; 32] = [
            0x9d, 0x61, 0xb1, 0x9d, 0xef, 0xfd, 0x5a, 0x60, 0xba, 0x84, 0x4a, 0xf4, 0x92, 0xec,
            0x2c, 0xc4, 0x44, 0x49, 0xc5, 0x69, 0x7b, 0x32, 0x69, 0x19, 0x70, 0x3b, 0xac, 0x03,
            0x1c, 0xae, 0x7f, 0x60,
        ];
        let ecdsa = EcdsaContext::from_key_bytes(&ecdsa_key).unwrap();
        let ed25519 = Ed25519Context::from_key_bytes(&ed25519_key).unwrap();
        let signing = Arc::new(SigningPair { ecdsa, ed25519 });
        let cache = Arc::new(ChatCache::new("test-model", 1200));
        ProxyOpts {
            signing,
            cache,
            id_prefix: "test".to_string(),
            model_name: "test-model".to_string(),
            model_label: None,
            model_request: None,
            usage_reporter: None,
            usage_type: UsageType::default(),
            request_hash: None,
            response_transform: None,
            chunk_transform: None,
            stream_end_transform: None,
            replay_enc: None,
            backend_guard: None,
            stream_idle_timeout_secs: 0,
            sse_keepalive_secs: 0,
            map_queue_full_to_429: false,
            stream_error_peek_ms: 0,
            stream_commit_ms: 0,
            response_shape: ResponseShape::default(),
            tracing_ids: None,
            upstream_data_parallel_rank: None,
            admission: None,
            connect_failover: None,
            first_token_deadline: None,
        }
    }

    #[test]
    fn direct_inference_header_uses_the_billing_record_id() {
        let mut opts = test_proxy_opts();
        opts.usage_reporter = Some(reporter_with(
            Some("token"),
            Some("org"),
            Some("workspace"),
            Some("key"),
        ));
        let response = serde_json::json!({"usage": {"prompt_tokens": 2, "completion_tokens": 1}});
        let (inference_id, usage_body) = prepare_direct_usage(&response, "resp-test", &opts)
            .expect("billable direct response is accepted")
            .expect("billable direct response has a report");
        assert_eq!(
            inference_id.to_string(),
            "9bd82ba0-6696-532a-b1df-732f2702bf69"
        );
        assert_eq!(usage_body["id"], "resp-test");

        let mut http_response = Response::new(Body::empty());
        add_direct_inference_id(&mut http_response, Some(inference_id));
        assert_eq!(
            http_response.headers().get("inference-id").unwrap(),
            inference_id.to_string().as_str()
        );
        opts.usage_reporter = None;
        assert!(prepare_direct_usage(&response, "resp-test", &opts)
            .unwrap()
            .is_none());
    }

    #[test]
    fn direct_stream_billing_id_matches_its_header_and_report() {
        assert!(direct_stream_billing_id(None).unwrap().is_none());

        let mut opts = test_proxy_opts();
        opts.usage_reporter = Some(reporter_with(
            Some("token"),
            Some("org"),
            Some("workspace"),
            Some("key"),
        ));
        let (billing_id, inference_id) = direct_stream_billing_id(opts.usage_reporter.as_ref())
            .unwrap()
            .expect("direct request has a billing id");
        assert!(billing_id.starts_with("stream-"));
        // The report prepared under this ID maps to the same header value.
        let response = serde_json::json!({"usage": {"prompt_tokens": 2, "completion_tokens": 1}});
        let (prepared_id, usage_body) = prepare_direct_usage(&response, &billing_id, &opts)
            .unwrap()
            .expect("billable direct response has a report");
        assert_eq!(prepared_id, inference_id);
        assert_eq!(usage_body["id"], billing_id.as_str());
        // Every request gets its own.
        let (other_id, _) = direct_stream_billing_id(opts.usage_reporter.as_ref())
            .unwrap()
            .unwrap();
        assert_ne!(other_id, billing_id);
    }

    #[test]
    fn direct_stream_billing_id_refuses_unreportable_usage() {
        let reporter = reporter_with(Some("token"), Some("org"), Some("workspace"), None);
        assert!(matches!(
            direct_stream_billing_id(Some(&reporter)),
            Err(AppError::BillingUnavailable)
        ));
        assert!(matches!(
            ensure_direct_billing_available(Some(&reporter)),
            Err(AppError::BillingUnavailable)
        ));
        assert!(ensure_direct_billing_available(None).is_ok());
    }

    #[test]
    fn direct_response_without_billable_usage_is_refused() {
        let mut opts = test_proxy_opts();
        opts.usage_reporter = Some(reporter_with(
            Some("token"),
            Some("org"),
            Some("workspace"),
            Some("key"),
        ));
        let response = serde_json::json!({"usage": {"prompt_tokens": -1, "completion_tokens": 1}});
        assert!(matches!(
            prepare_direct_usage(&response, "resp-test", &opts),
            Err(AppError::UpstreamParsed {
                status: StatusCode::BAD_GATEWAY,
                ..
            })
        ));
    }

    #[test]
    fn test_apply_data_parallel_rank_header() {
        let client = reqwest::Client::new();
        let request = apply_data_parallel_rank_header(
            client.post("http://example.invalid/v1/chat/completions"),
            Some(3),
        )
        .build()
        .unwrap();
        assert_eq!(
            request
                .headers()
                .get(crate::vllm_dp_affinity::DATA_PARALLEL_RANK_HEADER)
                .unwrap(),
            "3"
        );

        let request = apply_data_parallel_rank_header(
            client.post("http://example.invalid/v1/chat/completions"),
            None,
        )
        .build()
        .unwrap();
        assert!(request
            .headers()
            .get(crate::vllm_dp_affinity::DATA_PARALLEL_RANK_HEADER)
            .is_none());
    }

    #[tokio::test]
    async fn test_sign_and_cache_json_empty_body() {
        let opts = test_proxy_opts();
        let request_sha256 = hex::encode(Sha256::digest(b"test-request"));

        let result =
            sign_and_cache_json_response(b"", &request_sha256, opts, StatusCode::OK, None).await;

        let resp = result.expect("empty body should not return error");
        assert_eq!(resp.status(), StatusCode::OK);

        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
        // Should have a generated ID starting with the prefix
        let id = parsed["id"].as_str().unwrap();
        assert!(id.starts_with("test-"), "id should start with prefix: {id}");
    }

    #[tokio::test]
    async fn test_sign_and_cache_json_invalid_json_body() {
        let opts = test_proxy_opts();
        let request_sha256 = hex::encode(Sha256::digest(b"test-request"));

        let result = sign_and_cache_json_response(
            b"this is not json",
            &request_sha256,
            opts,
            StatusCode::OK,
            None,
        )
        .await;

        let resp = result.expect("invalid JSON should not return error");
        assert_eq!(resp.status(), StatusCode::OK);

        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let id = parsed["id"].as_str().unwrap();
        assert!(id.starts_with("test-"), "id should start with prefix: {id}");
    }

    #[tokio::test]
    async fn test_sign_and_cache_json_valid_body_with_id() {
        let opts = test_proxy_opts();
        let cache = opts.cache.clone();
        let request_sha256 = hex::encode(Sha256::digest(b"test-request"));
        let body = br#"{"id":"existing-id","text":"hello"}"#;

        let result =
            sign_and_cache_json_response(body, &request_sha256, opts, StatusCode::OK, None).await;

        let resp = result.expect("valid JSON should succeed");
        assert_eq!(resp.status(), StatusCode::OK);

        let resp_body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
        assert_eq!(parsed["id"], "existing-id");

        // Signature should be cached under "existing-id"
        assert!(cache
            .get_chat("existing-id", crate::cache::SignatureReader::Trusted)
            .is_some());
    }

    #[tokio::test]
    async fn test_sign_and_cache_json_valid_body_without_id() {
        let opts = test_proxy_opts();
        let cache = opts.cache.clone();
        let request_sha256 = hex::encode(Sha256::digest(b"test-request"));
        let body = br#"{"text":"hello"}"#;

        let result =
            sign_and_cache_json_response(body, &request_sha256, opts, StatusCode::OK, None).await;

        let resp = result.expect("valid JSON without id should succeed");
        let resp_body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
        let id = parsed["id"].as_str().unwrap();
        assert!(id.starts_with("test-"), "should generate id with prefix");

        // Signature should be cached under the generated id
        assert!(cache
            .get_chat(id, crate::cache::SignatureReader::Trusted)
            .is_some());
    }

    #[test]
    fn signature_owner_comes_from_the_direct_key_reporter() {
        assert!(signature_owner(None).is_none());
        let reporter = reporter_with(Some("tok"), Some("org-a"), Some("ws-a"), Some("key"));
        assert_eq!(
            signature_owner(Some(&reporter)),
            SignatureOwner::new(Some("org-a"), Some("ws-a"))
        );
        let partial = reporter_with(Some("tok"), Some("org-a"), None, Some("key"));
        assert!(signature_owner(Some(&partial)).is_none());
    }

    #[tokio::test]
    async fn test_sign_and_cache_json_records_direct_key_owner() {
        use crate::cache::SignatureReader;

        let mut opts = test_proxy_opts();
        opts.usage_reporter = Some(reporter_with(
            Some("tok"),
            Some("org-a"),
            Some("ws-a"),
            Some("key-a"),
        ));
        let cache = opts.cache.clone();
        let request_sha256 = hex::encode(Sha256::digest(b"test-request"));
        let body =
            br#"{"id":"owned-id","text":"hello","usage":{"prompt_tokens":2,"completion_tokens":1}}"#;

        let _ = sign_and_cache_json_response(body, &request_sha256, opts, StatusCode::OK, None)
            .await
            .expect("valid JSON should succeed");

        let same = SignatureOwner::new(Some("org-a"), Some("ws-a")).unwrap();
        let other = SignatureOwner::new(Some("org-b"), Some("ws-b")).unwrap();
        assert!(cache
            .get_chat("owned-id", SignatureReader::Owner(&same))
            .is_some());
        assert!(cache
            .get_chat("owned-id", SignatureReader::Owner(&other))
            .is_none());
        assert!(cache
            .get_chat("owned-id", SignatureReader::Trusted)
            .is_some());
    }

    #[tokio::test]
    async fn test_sign_and_cache_json_preserves_status_code() {
        let opts = test_proxy_opts();
        let request_sha256 = hex::encode(Sha256::digest(b"test"));
        let body = br#"{"id":"s1"}"#;

        let resp =
            sign_and_cache_json_response(body, &request_sha256, opts, StatusCode::CREATED, None)
                .await
                .unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);
    }

    #[tokio::test]
    async fn direct_usage_is_submitted_only_after_response_construction() {
        use crate::usage_report::{
            AttemptLog, Job, Refused, SendOutcome, TransportKind, UsageReportDelivery, UsageSender,
        };
        use futures_util::future::BoxFuture;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountPrepared(Arc<AtomicUsize>);

        impl UsageSender for CountPrepared {
            fn kind(&self) -> TransportKind {
                TransportKind::Http
            }

            fn prepare(&self, _job: &mut Job) -> Result<(), Refused> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }

            fn send<'a>(
                &'a self,
                _job: &'a Job,
                _timeout: std::time::Duration,
            ) -> BoxFuture<'a, (SendOutcome, AttemptLog)> {
                Box::pin(async {
                    (
                        SendOutcome::Accepted,
                        AttemptLog {
                            answer: Ok(reqwest::StatusCode::OK),
                            outcome: UsageReportOutcome::Accepted,
                            duration: std::time::Duration::ZERO,
                        },
                    )
                })
            }
        }

        let prepared = Arc::new(AtomicUsize::new(0));
        let mut reporter =
            reporter_with(Some("token"), Some("org"), Some("workspace"), Some("key"));
        reporter.delivery = UsageReportDelivery::with_sender(
            Default::default(),
            Arc::new(CountPrepared(prepared.clone())),
        );
        let body = br#"{"id":"resp-test","usage":{"prompt_tokens":2,"completion_tokens":1}}"#;
        let request_sha256 = hex::encode(Sha256::digest(b"synthetic request"));

        let mut opts = test_proxy_opts();
        opts.usage_reporter = Some(reporter.clone());
        opts.response_transform = Some(Box::new(|_| {
            Err(AppError::BadRequest("synthetic transform failure".into()))
        }));
        let result =
            sign_and_cache_json_response(body, &request_sha256, opts, StatusCode::OK, None).await;
        assert!(matches!(result, Err(AppError::BadRequest(_))));
        assert_eq!(prepared.load(Ordering::SeqCst), 0);

        let mut opts = test_proxy_opts();
        opts.usage_reporter = Some(reporter);
        let response =
            sign_and_cache_json_response(body, &request_sha256, opts, StatusCode::OK, None)
                .await
                .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert!(response.headers().get("inference-id").is_some());
        assert_eq!(prepared.load(Ordering::SeqCst), 1);
    }

    /// A client that is gone before the upstream answers is a disconnect, in
    /// list mode too: an upstream failure that then arrives for it is not a
    /// failed stream of its model.
    #[tokio::test]
    async fn an_upstream_failure_for_a_client_that_already_left_is_not_a_stream_error() {
        use std::future::Future;

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);

        let mut opts = test_proxy_opts();
        opts.model_request =
            crate::model_metrics::ModelRequest::of(Some("org/model-a"), "/v1/chat/completions");
        let client = reqwest::Client::new();
        // Not a URL, so the upstream attempt fails the first time it is
        // polled: nothing here depends on a socket or on timing.
        let mut handler = Box::pin(proxy_streaming_request(
            &client,
            "not a url",
            b"{}".to_vec(),
            opts,
        ));
        // One poll: the streaming task is spawned and the handler waits for
        // the upstream's verdict. The task has not run yet, because this
        // runtime has one thread and the test has not yielded.
        let polled =
            std::future::poll_fn(|cx| std::task::Poll::Ready(handler.as_mut().poll(cx))).await;
        assert!(polled.is_pending());
        // The client hangs up before any status was sent.
        drop(handler);

        // The task's first run finds the handler gone and the upstream
        // failed, both at once: too late for a status, so a late error.
        let late_error = "stream_late_upstream_errors_total 1";
        for _ in 0..400 {
            if handle.render().contains(late_error) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let rendered = handle.render();
        assert!(rendered.contains(late_error), "{rendered}");
        // ... and not a stream error of the model: nobody was sent a 200.
        assert!(
            !rendered.contains("inference_proxy_model_stream_errors_total"),
            "{rendered}"
        );
    }

    /// Verifies that the streaming task exits promptly when the client disconnects
    /// (i.e. the response body receiver is dropped) even if the upstream is still
    /// producing data. Without the `tx.closed()` branch in `select!`, the task
    /// would block on `byte_stream.next().await` indefinitely.
    #[tokio::test]
    async fn test_streaming_task_cancels_on_client_disconnect() {
        use std::time::Duration;

        // Simulate a slow upstream that hasn't sent anything yet.
        // We keep _upstream_tx alive so the upstream channel stays open — this means
        // byte_stream.next() will block forever waiting for data, which is exactly
        // the scenario that tx.closed() needs to rescue us from.
        let (_upstream_tx, upstream_rx) =
            tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(1);

        // This is the downstream channel (proxy -> client)
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);

        let handle = tokio::spawn(async move {
            use futures_util::StreamExt;
            let byte_stream = tokio_stream::wrappers::ReceiverStream::new(upstream_rx);
            let mut byte_stream = std::pin::pin!(byte_stream);

            loop {
                tokio::select! {
                    chunk = byte_stream.next() => {
                        match chunk {
                            Some(Ok(data)) => {
                                if tx.send(Ok(data)).await.is_err() {
                                    break;
                                }
                            }
                            _ => break,
                        }
                    }
                    _ = tx.closed() => {
                        // Client disconnected — exit immediately
                        break;
                    }
                }
            }
        });

        // Drop the receiver to simulate client disconnect
        drop(rx);

        // The task should exit promptly thanks to tx.closed().
        // Without the tx.closed() branch in select!, the task would block forever
        // on byte_stream.next() since _upstream_tx is alive and never sends data.
        let result = tokio::time::timeout(Duration::from_millis(100), handle).await;
        assert!(
            result.is_ok(),
            "Streaming task should exit promptly on client disconnect"
        );
    }

    async fn assert_streaming_post(socket: &mut tokio::net::TcpStream) {
        use tokio::io::AsyncReadExt;

        let mut request = Vec::new();
        let header_end = loop {
            let mut chunk = [0_u8; 1024];
            let read = socket.read(&mut chunk).await.unwrap();
            assert!(read > 0, "client closed before sending request headers");
            request.extend_from_slice(&chunk[..read]);
            assert!(request.len() <= 16 * 1024, "test request headers too large");
            if let Some(offset) = request.windows(4).position(|window| window == b"\r\n\r\n") {
                break offset + 4;
            }
        };

        let headers = std::str::from_utf8(&request[..header_end]).unwrap();
        assert!(headers.starts_with("POST / HTTP/1.1\r\n"));
        let content_length = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().unwrap())
            })
            .expect("native proxy request must include content-length");
        while request.len() < header_end + content_length {
            let mut chunk = [0_u8; 1024];
            let read = socket.read(&mut chunk).await.unwrap();
            assert!(read > 0, "client closed before sending request body");
            request.extend_from_slice(&chunk[..read]);
        }
        let body: serde_json::Value =
            serde_json::from_slice(&request[header_end..header_end + content_length]).unwrap();
        assert_eq!(
            body.get("model").and_then(|value| value.as_str()),
            Some("test-model")
        );
        assert_eq!(body.get("stream"), Some(&serde_json::Value::Bool(true)));
    }

    async fn raw_sse_server_url(body: &'static str) -> String {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            assert_streaming_post(&mut socket).await;
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n",
                )
                .await
                .unwrap();
            let encoded = format!("{:X}\r\n{}\r\n0\r\n\r\n", body.len(), body);
            socket.write_all(encoded.as_bytes()).await.unwrap();
        });

        format!("http://{address}")
    }

    async fn delayed_sse_server_url(
        body: &'static str,
        initial_delay: std::time::Duration,
    ) -> String {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            assert_streaming_post(&mut socket).await;
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n",
                )
                .await
                .unwrap();
            tokio::time::sleep(initial_delay).await;
            let encoded = format!("{:X}\r\n{}\r\n0\r\n\r\n", body.len(), body);
            socket.write_all(encoded.as_bytes()).await.unwrap();
        });

        format!("http://{address}")
    }

    async fn sse_server_url_then_stall(
        body: &'static str,
        stall_duration: std::time::Duration,
    ) -> String {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            assert_streaming_post(&mut socket).await;
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n",
                )
                .await
                .unwrap();
            let encoded = format!("{:X}\r\n{}\r\n", body.len(), body);
            socket.write_all(encoded.as_bytes()).await.unwrap();
            tokio::time::sleep(stall_duration).await;
        });

        format!("http://{address}")
    }

    async fn sse_server_url_with_delayed_tail(
        first_event: &'static str,
        tail: &'static str,
        delay: std::time::Duration,
    ) -> String {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            assert_streaming_post(&mut socket).await;
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n",
                )
                .await
                .unwrap();
            let first = format!("{:X}\r\n{}\r\n", first_event.len(), first_event);
            socket.write_all(first.as_bytes()).await.unwrap();
            tokio::time::sleep(delay).await;
            let tail = format!("{:X}\r\n{}\r\n0\r\n\r\n", tail.len(), tail);
            socket.write_all(tail.as_bytes()).await.unwrap();
        });

        format!("http://{address}")
    }

    #[tokio::test]
    async fn test_stream_idle_watchdog_does_not_limit_time_to_first_chunk() {
        let url = delayed_sse_server_url(
            "data: {\"id\":\"chat-slow-prefill\",\"choices\":[]}\n\ndata: [DONE]\n\n",
            std::time::Duration::from_secs(2),
        )
        .await;
        let mut opts = test_proxy_opts();
        opts.stream_idle_timeout_secs = 1;
        opts.request_hash = Some("request-sha256".into());
        let response = proxy_streaming_request(
            &reqwest::Client::new(),
            &url,
            br#"{"model":"test-model","stream":true}"#.to_vec(),
            opts,
        )
        .await
        .unwrap();

        let body = tokio::time::timeout(
            std::time::Duration::from_secs(4),
            axum::body::to_bytes(response.into_body(), 1024 * 1024),
        )
        .await
        .expect("valid slow-prefill response should finish")
        .expect("idle watchdog must not reject time to first chunk");
        assert!(body.ends_with(b"data: [DONE]\n\n"));
    }

    const VALID_CHAT_SSE: &str = concat!(
        "data: {\"id\":\"chat-slow-prefill\",\"model\":\"test-model\",",
        "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",",
        "\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"chat-slow-prefill\",\"model\":\"test-model\",",
        "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],",
        "\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2}}\n\n",
        "data: [DONE]\n\n"
    );

    const ROLE_ONLY_CHAT_SSE: &str = concat!(
        "data: {\"id\":\"chat-hidden-reasoning\",\"model\":\"test-model\",",
        "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",",
        "\"content\":\"\"},\"finish_reason\":null}]}\n\n"
    );

    const FINISH_CHAT_SSE: &str = concat!(
        "data: {\"id\":\"chat-hidden-reasoning\",\"model\":\"test-model\",",
        "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}],",
        "\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":4096,",
        "\"total_tokens\":4097}}\n\n",
        "data: [DONE]\n\n"
    );

    #[tokio::test]
    async fn test_native_streaming_watchdog_allows_slow_first_chunk() {
        let url = delayed_sse_server_url(VALID_CHAT_SSE, std::time::Duration::from_secs(2)).await;
        let mut opts = test_proxy_opts();
        opts.stream_idle_timeout_secs = 1;
        let response = proxy_streaming_request(
            &reqwest::Client::new(),
            &url,
            br#"{"model":"test-model","stream":true}"#.to_vec(),
            opts,
        )
        .await
        .unwrap();

        let body = tokio::time::timeout(
            std::time::Duration::from_secs(4),
            axum::body::to_bytes(response.into_body(), 1024 * 1024),
        )
        .await
        .expect("valid slow-prefill stream should finish")
        .expect("native stream watchdog must not reject time to first chunk");
        assert!(body.ends_with(b"data: [DONE]\n\n"));
    }

    #[tokio::test]
    async fn test_json_via_stream_watchdog_allows_slow_first_chunk() {
        let url = delayed_sse_server_url(VALID_CHAT_SSE, std::time::Duration::from_secs(2)).await;
        let mut opts = test_proxy_opts();
        opts.stream_idle_timeout_secs = 1;
        let response = proxy_json_request(
            &reqwest::Client::new(),
            &url,
            br#"{"model":"test-model","messages":[]}"#.to_vec(),
            opts,
        )
        .await
        .expect("JSON-via-stream watchdog must not reject time to first chunk");

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let response: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(response["id"], "chat-slow-prefill");
        assert_eq!(response["choices"][0]["message"]["content"], "ok");
        assert_eq!(response["choices"][0]["finish_reason"], "stop");
    }

    #[tokio::test]
    async fn test_fixed_hash_streaming_watchdog_ignores_role_only_hidden_reasoning_gap() {
        let url = sse_server_url_with_delayed_tail(
            ROLE_ONLY_CHAT_SSE,
            FINISH_CHAT_SSE,
            std::time::Duration::from_secs(2),
        )
        .await;
        let mut opts = test_proxy_opts();
        opts.stream_idle_timeout_secs = 1;
        opts.request_hash = Some("request-sha256".into());
        let cache = opts.cache.clone();
        let response = proxy_streaming_request(
            &reqwest::Client::new(),
            &url,
            br#"{"model":"test-model","stream":true}"#.to_vec(),
            opts,
        )
        .await
        .unwrap();

        let body = tokio::time::timeout(
            std::time::Duration::from_secs(4),
            axum::body::to_bytes(response.into_body(), 1024 * 1024),
        )
        .await
        .expect("hidden reasoning should finish after the idle threshold")
        .expect("role-only metadata must not arm the idle watchdog");
        assert!(body.ends_with(b"data: [DONE]\n\n"));
        let signed: crate::types::SignedChat = serde_json::from_str(
            &cache
                .get_chat(
                    "chat-hidden-reasoning",
                    crate::cache::SignatureReader::Trusted,
                )
                .expect("completed stream must cache its signature"),
        )
        .unwrap();
        assert!(signed.text.starts_with("test-model:request-sha256:"));
    }

    #[tokio::test]
    async fn test_native_streaming_watchdog_ignores_role_only_hidden_reasoning_gap() {
        let url = sse_server_url_with_delayed_tail(
            ROLE_ONLY_CHAT_SSE,
            FINISH_CHAT_SSE,
            std::time::Duration::from_secs(2),
        )
        .await;
        let mut opts = test_proxy_opts();
        opts.stream_idle_timeout_secs = 1;
        let response = proxy_streaming_request(
            &reqwest::Client::new(),
            &url,
            br#"{"model":"test-model","stream":true}"#.to_vec(),
            opts,
        )
        .await
        .unwrap();

        let body = tokio::time::timeout(
            std::time::Duration::from_secs(4),
            axum::body::to_bytes(response.into_body(), 1024 * 1024),
        )
        .await
        .expect("hidden reasoning should finish after the idle threshold")
        .expect("native stream role metadata must not arm the idle watchdog");
        assert!(body.ends_with(b"data: [DONE]\n\n"));
    }

    #[tokio::test]
    async fn test_json_via_stream_watchdog_ignores_role_only_hidden_reasoning_gap() {
        let url = sse_server_url_with_delayed_tail(
            ROLE_ONLY_CHAT_SSE,
            FINISH_CHAT_SSE,
            std::time::Duration::from_secs(2),
        )
        .await;
        let mut opts = test_proxy_opts();
        opts.stream_idle_timeout_secs = 1;
        let response = proxy_json_request(
            &reqwest::Client::new(),
            &url,
            br#"{"model":"test-model","messages":[]}"#.to_vec(),
            opts,
        )
        .await
        .expect("JSON-via-stream role metadata must not arm the idle watchdog");

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let response: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(response["id"], "chat-hidden-reasoning");
        assert_eq!(response["choices"][0]["finish_reason"], "length");
    }

    #[tokio::test]
    async fn test_json_via_stream_first_chunk_total_timeout_is_504() {
        let url = delayed_sse_server_url(VALID_CHAT_SSE, std::time::Duration::from_secs(2)).await;
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(1))
            .build()
            .unwrap();
        let mut opts = test_proxy_opts();
        opts.stream_idle_timeout_secs = 1;

        let result = proxy_json_request(
            &client,
            &url,
            br#"{"model":"test-model","messages":[]}"#.to_vec(),
            opts,
        )
        .await;

        assert!(matches!(
            result,
            Err(AppError::UpstreamParsed {
                status: StatusCode::GATEWAY_TIMEOUT,
                error_type,
                ..
            }) if error_type == "upstream_request_timeout"
        ));
    }

    #[tokio::test]
    async fn test_stream_idle_watchdog_fails_after_first_chunk() {
        let url = sse_server_url_then_stall(
            "data: {\"id\":\"chat-stalled\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"},\"finish_reason\":null}]}\n\n",
            std::time::Duration::from_secs(3),
        )
        .await;
        let mut opts = test_proxy_opts();
        opts.stream_idle_timeout_secs = 1;
        opts.request_hash = Some("request-sha256".into());
        let response = proxy_streaming_request(
            &reqwest::Client::new(),
            &url,
            br#"{"model":"test-model","stream":true}"#.to_vec(),
            opts,
        )
        .await
        .unwrap();

        let result = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            axum::body::to_bytes(response.into_body(), 1024 * 1024),
        )
        .await
        .expect("idle watchdog should fire before the test timeout");
        assert!(
            result.is_err(),
            "stalled stream must fail the response body"
        );
    }

    #[tokio::test]
    async fn test_missing_done_fails_downstream_body_when_watchdog_enabled() {
        let url = raw_sse_server_url("data: {\"id\":\"chat-1\",\"choices\":[]}\n\n").await;
        let mut opts = test_proxy_opts();
        opts.stream_idle_timeout_secs = 1;
        opts.request_hash = Some("request-sha256".into());
        let response = proxy_streaming_request(
            &reqwest::Client::new(),
            &url,
            br#"{"model":"test-model","stream":true}"#.to_vec(),
            opts,
        )
        .await
        .unwrap();

        let result = axum::body::to_bytes(response.into_body(), 1024 * 1024).await;
        assert!(
            result.is_err(),
            "stream without [DONE] must fail the response body"
        );
    }

    #[tokio::test]
    async fn test_done_without_trailing_newline_completes_cleanly() {
        let url =
            raw_sse_server_url("data: {\"id\":\"chat-1\",\"choices\":[]}\n\ndata: [DONE]").await;
        let mut opts = test_proxy_opts();
        opts.stream_idle_timeout_secs = 1;
        opts.request_hash = Some("request-sha256".into());
        let response = proxy_streaming_request(
            &reqwest::Client::new(),
            &url,
            br#"{"model":"test-model","stream":true}"#.to_vec(),
            opts,
        )
        .await
        .unwrap();

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .expect("valid final [DONE] line must not fail the response body");
        assert!(body.ends_with(b"data: [DONE]"));
    }

    #[test]
    fn test_sse_parser_normal_sse() {
        let mut parser = SseParser::new();
        parser.process_chunk(b"data: {\"id\":\"chat-1\",\"content\":\"hi\"}\n\ndata: [DONE]\n\n");
        assert_eq!(parser.chat_id.as_deref(), Some("chat-1"));
        assert!(parser.seen_done);
    }

    #[test]
    fn test_sse_parser_captures_finish_reason() {
        let mut parser = SseParser::new();
        parser.process_chunk(
            br#"data: {"id":"chat-1","choices":[{"delta":{"content":"hi"},"finish_reason":null}]}

"#,
        );
        assert_eq!(parser.finish_reason, None);

        parser.process_chunk(
            br#"data: {"id":"chat-1","choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]

"#,
        );
        assert!(parser.seen_done);
        assert_eq!(parser.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn test_sse_parser_done_without_finish_reason_is_distinguishable() {
        let mut parser = SseParser::new();
        parser.process_chunk(
            br#"data: {"id":"chat-1","choices":[{"delta":{"content":"half an ans"}}]}

data: [DONE]

"#,
        );

        let mut finished = SseParser::new();
        finished.process_chunk(
            br#"data: {"id":"chat-1","choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]

"#,
        );

        assert_eq!(parser.seen_done, finished.seen_done);
        assert_ne!(
            parser.finish_reason, finished.finish_reason,
            "both streams end on [DONE], so finish_reason is the only signal separating \
             a model that stopped mid-answer from one that completed"
        );
    }

    #[test]
    fn test_sse_parser_role_only_chunk_is_not_generation_progress() {
        let mut parser = SseParser::new();
        let progress = parser.process_chunk(ROLE_ONLY_CHAT_SSE.as_bytes());
        assert!(!progress);
        assert!(!parser.seen_generation_progress);
    }

    #[test]
    fn test_sse_parser_role_only_null_usage_is_not_generation_progress() {
        let mut parser = SseParser::new();
        let progress = parser.process_chunk(
            b"data: {\"id\":\"chat-1\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}],\"usage\":null}\n\n",
        );
        assert!(!progress);
        assert!(!parser.seen_generation_progress);
    }

    #[test]
    fn test_sse_parser_unknown_schema_is_generation_progress() {
        let mut parser = SseParser::new();
        let progress = parser.process_chunk(b"data: {\"token\":\"visible\"}\n\n");
        assert!(progress);
        assert!(parser.seen_generation_progress);
    }

    #[test]
    fn test_sse_parser_visible_content_is_generation_progress() {
        let mut parser = SseParser::new();
        let progress = parser.process_chunk(
            b"data: {\"id\":\"chat-1\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"visible\"},\"finish_reason\":null}]}\n\n",
        );
        assert!(progress);
        assert!(parser.seen_generation_progress);
    }

    #[test]
    fn test_sse_parser_done_split_across_chunks() {
        let mut parser = SseParser::new();
        parser.process_chunk(b"data: {\"id\":\"chat-2\"}\n\ndata: [DO");
        assert_eq!(parser.chat_id.as_deref(), Some("chat-2"));
        assert!(!parser.seen_done);

        parser.process_chunk(b"NE]\n\n");
        assert!(parser.seen_done);
    }

    #[test]
    fn test_sse_parser_id_split_across_chunks() {
        let mut parser = SseParser::new();
        parser.process_chunk(b"data: {\"id\":\"cha");
        assert!(parser.chat_id.is_none());

        parser.process_chunk(b"t-3\",\"choices\":[]}\n\n");
        assert_eq!(parser.chat_id.as_deref(), Some("chat-3"));
    }

    #[test]
    fn test_sse_parser_no_space_after_data_colon() {
        let mut parser = SseParser::new();
        parser.process_chunk(b"data:{\"id\":\"chat-4\"}\n\ndata:[DONE]\n\n");
        assert_eq!(parser.chat_id.as_deref(), Some("chat-4"));
        assert!(parser.seen_done);
    }

    #[test]
    fn test_sse_parser_crlf_line_endings() {
        let mut parser = SseParser::new();
        parser.process_chunk(b"data: {\"id\":\"chat-5\"}\r\n\r\ndata: [DONE]\r\n\r\n");
        assert_eq!(parser.chat_id.as_deref(), Some("chat-5"));
        assert!(parser.seen_done);
    }

    #[test]
    fn test_sse_parser_no_done_marker() {
        let mut parser = SseParser::new();
        parser.process_chunk(b"data: {\"id\":\"chat-6\"}\n\n");
        assert_eq!(parser.chat_id.as_deref(), Some("chat-6"));
        assert!(!parser.seen_done);
    }

    #[test]
    fn test_sse_parser_done_without_trailing_newline() {
        let mut parser = SseParser::new();
        parser.process_chunk(b"data: [DONE]");
        assert!(!parser.seen_done);

        parser.finish();
        assert!(parser.seen_done);
    }

    #[test]
    fn test_sse_parser_multiple_json_chunks() {
        let mut parser = SseParser::new();
        parser.process_chunk(b"data: {\"id\":\"chat-7\",\"delta\":\"a\"}\n\n");
        parser.process_chunk(b"data: {\"id\":\"chat-7\",\"delta\":\"b\"}\n\n");
        parser.process_chunk(b"data: [DONE]\n\n");
        // Should use the first id
        assert_eq!(parser.chat_id.as_deref(), Some("chat-7"));
        assert!(parser.seen_done);
    }

    // ── Fix 1: SseTransformer line buffering and fail-closed tests ──

    #[test]
    fn test_sse_transformer_data_split_across_chunks() {
        // Simulate a "data: {...}\n" line split across two TCP chunks
        let transform: ChunkTransform = Arc::new(|v| {
            if let Some(s) = v
                .get_mut("text")
                .and_then(|t| t.as_str().map(|s| s.to_string()))
            {
                v["text"] = serde_json::Value::String(format!("ENC:{s}"));
            }
            Ok(())
        });

        let mut transformer = SseTransformer::new(Some(transform));

        // First chunk: incomplete line
        let out1 = transformer.process_chunk(b"data: {\"text\":\"hel").unwrap();
        assert_eq!(out1.as_ref(), b""); // No complete line yet

        // Second chunk: completes the line
        let out2 = transformer.process_chunk(b"lo\"}\n").unwrap();
        let out_str = std::str::from_utf8(&out2).unwrap();
        assert!(out_str.contains("\"ENC:hello\""), "Got: {out_str}");
    }

    #[test]
    fn test_sse_transformer_multiple_lines_in_one_chunk() {
        let transform: ChunkTransform = Arc::new(|v| {
            if let Some(s) = v
                .get_mut("x")
                .and_then(|t| t.as_str().map(|s| s.to_string()))
            {
                v["x"] = serde_json::Value::String(format!("T:{s}"));
            }
            Ok(())
        });

        let mut transformer = SseTransformer::new(Some(transform));
        let chunk = b"data: {\"x\":\"a\"}\ndata: {\"x\":\"b\"}\n\n";
        let out = transformer.process_chunk(chunk).unwrap();
        let out_str = std::str::from_utf8(&out).unwrap();
        assert!(out_str.contains("\"T:a\""), "Got: {out_str}");
        assert!(out_str.contains("\"T:b\""), "Got: {out_str}");
    }

    #[test]
    fn test_sse_transformer_fail_closed_on_bad_json() {
        let transform: ChunkTransform = Arc::new(|_| Ok(()));

        let mut transformer = SseTransformer::new(Some(transform));
        // Invalid JSON in data line
        let result = transformer.process_chunk(b"data: {not json}\n");
        assert!(result.is_err(), "Should fail-closed on bad JSON");
    }

    #[test]
    fn test_sse_transformer_fail_closed_on_transform_error() {
        let transform: ChunkTransform =
            Arc::new(|_| Err(AppError::Internal(anyhow::anyhow!("transform failed"))));

        let mut transformer = SseTransformer::new(Some(transform));
        let result = transformer.process_chunk(b"data: {\"x\":1}\n");
        assert!(result.is_err(), "Should fail-closed on transform error");
    }

    #[test]
    fn test_sse_transformer_passes_through_done_and_empty_lines() {
        let transform: ChunkTransform = Arc::new(|_| Ok(()));

        let mut transformer = SseTransformer::new(Some(transform));
        let chunk = b"data: [DONE]\n\n";
        let out = transformer.process_chunk(chunk).unwrap();
        let out_str = std::str::from_utf8(&out).unwrap();
        assert!(out_str.contains("[DONE]"));
    }

    #[test]
    fn test_sse_transformer_flush_incomplete_line() {
        // Simulate a data line that arrives without a trailing newline (stream ends mid-line).
        let transform: ChunkTransform = Arc::new(|val| {
            // Uppercase the "text" field to prove the transform ran
            if let Some(t) = val
                .get_mut("text")
                .and_then(|v| v.as_str().map(|s| s.to_uppercase()))
            {
                val["text"] = serde_json::Value::String(t);
            }
            Ok(())
        });

        let mut transformer = SseTransformer::new(Some(transform));

        // Send a partial chunk with no trailing newline
        let chunk = b"data: {\"text\":\"hello\"}";
        let out = transformer.process_chunk(chunk).unwrap();
        // Should be buffered, nothing emitted yet
        assert!(
            out.is_empty(),
            "Expected buffered, got: {:?}",
            std::str::from_utf8(&out)
        );

        // Flush should emit the transformed line
        let flushed = transformer.flush().unwrap();
        let flushed_str = std::str::from_utf8(&flushed).unwrap();
        assert!(
            flushed_str.contains("HELLO"),
            "Expected transformed text, got: {flushed_str}"
        );

        // Second flush should be empty
        let flushed2 = transformer.flush().unwrap();
        assert!(flushed2.is_empty());
    }

    #[test]
    fn test_sse_transformer_flush_empty_buffer() {
        let transform: ChunkTransform = Arc::new(|_| Ok(()));

        let mut transformer = SseTransformer::new(Some(transform));
        let flushed = transformer.flush().unwrap();
        assert!(flushed.is_empty());
    }

    #[test]
    fn test_sse_transformer_flush_done_marker() {
        // A [DONE] marker buffered without trailing newline should pass through unchanged.
        let transform: ChunkTransform = Arc::new(|_| Ok(()));

        let mut transformer = SseTransformer::new(Some(transform));
        let chunk = b"data: [DONE]";
        let out = transformer.process_chunk(chunk).unwrap();
        assert!(out.is_empty());

        let flushed = transformer.flush().unwrap();
        let flushed_str = std::str::from_utf8(&flushed).unwrap();
        assert!(flushed_str.contains("[DONE]"));
    }

    // ── normalize_chat_chunk + SseTransformer normalization tests ──

    #[test]
    fn test_normalize_renames_delta_reasoning() {
        let mut v = serde_json::json!({
            "choices": [{"index": 0, "delta": {"reasoning": "Thinking..."}}]
        });
        normalize_chat_chunk(&mut v);
        assert_eq!(
            v["choices"][0]["delta"]["reasoning_content"],
            serde_json::Value::String("Thinking...".into())
        );
        assert!(v["choices"][0]["delta"].get("reasoning").is_none());
    }

    #[test]
    fn test_normalize_keeps_reasoning_content_when_both_present() {
        let mut v = serde_json::json!({
            "choices": [{"index": 0, "delta": {
                "reasoning": "raw",
                "reasoning_content": "canonical"
            }}]
        });
        normalize_chat_chunk(&mut v);
        // reasoning_content stays canonical; reasoning is left as-is (we only
        // rename when reasoning_content is absent, to avoid clobbering).
        assert_eq!(
            v["choices"][0]["delta"]["reasoning_content"],
            serde_json::Value::String("canonical".into())
        );
    }

    #[test]
    fn test_normalize_passthrough_when_no_reasoning() {
        let mut v = serde_json::json!({
            "choices": [{"index": 0, "delta": {"content": "hi"}}]
        });
        let before = v.clone();
        normalize_chat_chunk(&mut v);
        assert_eq!(v, before);
    }

    #[test]
    fn test_normalize_handles_missing_choices_or_delta() {
        // No choices array (e.g. usage-only final chunk).
        let mut v = serde_json::json!({"usage": {"prompt_tokens": 1}});
        let before = v.clone();
        normalize_chat_chunk(&mut v);
        assert_eq!(v, before);

        // Choices with no delta (text completion shape).
        let mut v = serde_json::json!({"choices": [{"text": "hello"}]});
        let before = v.clone();
        normalize_chat_chunk(&mut v);
        assert_eq!(v, before);
    }

    #[test]
    fn test_sse_transformer_character_split_across_chunks() {
        // A chunk boundary may fall inside a multi-byte character. Whatever the
        // split point, the output must equal the unsplit output.
        let stream = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"h\u{e9}llo \u{4f60}\u{597d} \u{1f44b}\"}}]}\n\ndata: [DONE]\n\n"
            .as_bytes();
        let mut whole = SseTransformer::new(None);
        let mut expected = whole.process_chunk(stream).unwrap().to_vec();
        expected.extend_from_slice(&whole.flush().unwrap());
        assert!(std::str::from_utf8(&expected)
            .unwrap()
            .contains("\u{4f60}\u{597d}"));

        for split in 1..stream.len() {
            let mut transformer = SseTransformer::new(None);
            let mut out = transformer
                .process_chunk(&stream[..split])
                .unwrap()
                .to_vec();
            out.extend_from_slice(&transformer.process_chunk(&stream[split..]).unwrap());
            out.extend_from_slice(&transformer.flush().unwrap());
            assert_eq!(out, expected, "split at byte {split}");
        }

        // One byte at a time.
        let mut transformer = SseTransformer::new(None);
        let mut out = Vec::new();
        for byte in stream {
            out.extend_from_slice(&transformer.process_chunk(&[*byte]).unwrap());
        }
        out.extend_from_slice(&transformer.flush().unwrap());
        assert_eq!(out, expected);
    }

    #[test]
    fn test_sse_transformer_invalid_utf8_line_still_fails() {
        let mut transformer = SseTransformer::new(None);
        assert!(transformer.process_chunk(b"data: \xff\xfe\n").is_err());

        // A stream that ends inside a character is invalid, too.
        let mut transformer = SseTransformer::new(None);
        assert!(transformer
            .process_chunk(b": note \xe4\xbd")
            .unwrap()
            .is_empty());
        assert!(transformer.flush().is_err());
    }

    #[test]
    fn test_sse_transformer_normalizes_without_extra_transform() {
        let mut transformer = SseTransformer::new(None);
        let chunk = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"think\"}}]}\n";
        let out = transformer.process_chunk(chunk).unwrap();
        let out_str = std::str::from_utf8(&out).unwrap();
        assert!(
            out_str.contains("\"reasoning_content\":\"think\""),
            "Got: {out_str}"
        );
        assert!(
            !out_str.contains("\"reasoning\":\"think\""),
            "Got: {out_str}"
        );
    }

    #[test]
    fn direct_stream_chunks_echo_the_served_model() {
        let mut transformer =
            SseTransformer::new(None).with_served_model(Some("served-model".to_string()));
        let out = transformer
            .process_chunk(
                b"data: {\"id\":\"chatcmpl-test\",\"model\":\"backend-alias\",\"choices\":[]}\n",
            )
            .unwrap();
        let line = std::str::from_utf8(&out).unwrap();
        let value: serde_json::Value =
            serde_json::from_str(line.trim().strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(value["model"], "served-model");
        assert_eq!(value["id"], "chatcmpl-test");
    }

    #[test]
    fn test_sse_transformer_normalize_then_extra_transform() {
        // Extra transform runs after normalization — it should see reasoning_content.
        let extra: ChunkTransform = Arc::new(|v| {
            let saw_reasoning_content = v["choices"][0]["delta"].get("reasoning_content").is_some();
            v["saw_reasoning_content"] = serde_json::Value::Bool(saw_reasoning_content);
            Ok(())
        });
        let mut transformer = SseTransformer::new(Some(extra));
        let chunk = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"x\"}}]}\n";
        let out = transformer.process_chunk(chunk).unwrap();
        let out_str = std::str::from_utf8(&out).unwrap();
        assert!(
            out_str.contains("\"saw_reasoning_content\":true"),
            "Got: {out_str}"
        );
        assert!(
            out_str.contains("\"reasoning_content\":\"x\""),
            "Got: {out_str}"
        );
    }

    // ── mirror_reasoning_usage: usage.reasoning_tokens → completion_tokens_details ──

    /// The usage object SGLang sends (`UsageInfo`): the reasoning count sits at
    /// the top level and there is no `completion_tokens_details`.
    fn sglang_usage(reasoning_tokens: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "prompt_tokens": 12,
            "total_tokens": 62,
            "completion_tokens": 50,
            "prompt_tokens_details": null,
            "reasoning_tokens": reasoning_tokens
        })
    }

    #[test]
    fn test_mirror_reasoning_usage_creates_completion_tokens_details() {
        let mut usage = sglang_usage(42.into());
        mirror_reasoning_usage(&mut usage);
        // Only the details object is added; the legacy top-level field and
        // every other key are untouched.
        let mut expected = sglang_usage(42.into());
        expected["completion_tokens_details"] = serde_json::json!({"reasoning_tokens": 42});
        assert_eq!(usage, expected);
    }

    #[test]
    fn test_mirror_reasoning_usage_mirrors_zero() {
        let mut usage = sglang_usage(0.into());
        mirror_reasoning_usage(&mut usage);
        assert_eq!(
            usage["completion_tokens_details"],
            serde_json::json!({"reasoning_tokens": 0})
        );
        assert_eq!(usage["reasoning_tokens"], 0);
    }

    #[test]
    fn test_mirror_reasoning_usage_invents_nothing_without_a_count() {
        let mut usage =
            serde_json::json!({"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7});
        let before = usage.clone();
        mirror_reasoning_usage(&mut usage);
        assert_eq!(usage, before);
    }

    #[test]
    fn test_mirror_reasoning_usage_ignores_counts_that_are_not_counts() {
        for bad in [
            serde_json::json!(null),
            serde_json::json!(-1),
            serde_json::json!(3.5),
            serde_json::json!("7"),
            serde_json::json!(true),
            serde_json::json!({"n": 7}),
        ] {
            let mut usage = sglang_usage(bad.clone());
            let before = usage.clone();
            mirror_reasoning_usage(&mut usage);
            assert_eq!(usage, before, "reasoning_tokens = {bad}");
        }
    }

    #[test]
    fn test_mirror_reasoning_usage_keeps_the_provider_value() {
        let mut usage = sglang_usage(42.into());
        usage["completion_tokens_details"] =
            serde_json::json!({"reasoning_tokens": 40, "audio_tokens": 0});
        let before = usage.clone();
        mirror_reasoning_usage(&mut usage);
        assert_eq!(usage, before);
    }

    #[test]
    fn test_mirror_reasoning_usage_fills_an_existing_details_object() {
        let mut usage = sglang_usage(42.into());
        usage["completion_tokens_details"] = serde_json::json!({"audio_tokens": 0});
        mirror_reasoning_usage(&mut usage);
        assert_eq!(
            usage["completion_tokens_details"],
            serde_json::json!({"audio_tokens": 0, "reasoning_tokens": 42})
        );
    }

    #[test]
    fn test_mirror_reasoning_usage_leaves_non_object_details_alone() {
        for details in [
            serde_json::json!(null),
            serde_json::json!(0),
            serde_json::json!("n/a"),
            serde_json::json!([42]),
        ] {
            let mut usage = sglang_usage(42.into());
            usage["completion_tokens_details"] = details.clone();
            let before = usage.clone();
            mirror_reasoning_usage(&mut usage);
            assert_eq!(usage, before, "completion_tokens_details = {details}");
        }
    }

    #[test]
    fn test_mirror_reasoning_usage_ignores_a_usage_that_is_not_an_object() {
        for mut usage in [
            serde_json::json!(null),
            serde_json::json!(7),
            serde_json::json!([]),
        ] {
            let before = usage.clone();
            mirror_reasoning_usage(&mut usage);
            assert_eq!(usage, before);
        }
    }

    #[test]
    fn test_normalize_mirrors_reasoning_tokens_in_the_usage_chunk() {
        // SGLang's final usage chunk: empty choices, top-level reasoning count.
        let mut v = serde_json::json!({
            "id": "c1",
            "object": "chat.completion.chunk",
            "choices": [],
            "usage": sglang_usage(42.into())
        });
        normalize_chat_chunk(&mut v);
        assert_eq!(v["usage"]["reasoning_tokens"], 42);
        assert_eq!(
            v["usage"]["completion_tokens_details"],
            serde_json::json!({"reasoning_tokens": 42})
        );

        // Same without a `choices` key at all.
        let mut v = serde_json::json!({"usage": sglang_usage(7.into())});
        normalize_chat_chunk(&mut v);
        assert_eq!(
            v["usage"]["completion_tokens_details"]["reasoning_tokens"],
            7
        );
    }

    #[test]
    fn test_normalize_mirrors_continuous_usage_next_to_a_delta() {
        // continuous_usage_stats: usage rides on every content chunk; both
        // normalizations apply to the same chunk.
        let mut v = serde_json::json!({
            "choices": [{"index": 0, "delta": {"reasoning": "think"}}],
            "usage": sglang_usage(3.into())
        });
        normalize_chat_chunk(&mut v);
        assert_eq!(v["choices"][0]["delta"]["reasoning_content"], "think");
        assert_eq!(
            v["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
        assert_eq!(v["usage"]["reasoning_tokens"], 3);
    }

    #[test]
    fn test_normalize_leaves_null_usage_alone() {
        let mut v = serde_json::json!({
            "id": "c1",
            "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": null}],
            "usage": null
        });
        let before = v.clone();
        normalize_chat_chunk(&mut v);
        assert_eq!(v, before);
    }

    #[test]
    fn test_sse_transformer_emits_mirrored_usage_before_the_extra_transform() {
        // The transformer output is what gets hashed and sent: it must carry
        // both fields, and the extra transform (encryption) must already see them.
        let extra: ChunkTransform = Arc::new(|v| {
            let seen = v
                .pointer("/usage/completion_tokens_details/reasoning_tokens")
                .is_some();
            v["saw_mirrored_usage"] = serde_json::Value::Bool(seen);
            Ok(())
        });
        let mut transformer = SseTransformer::new(Some(extra));
        let chunk = concat!(
            "data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":12,",
            "\"total_tokens\":62,\"completion_tokens\":50,\"prompt_tokens_details\":null,",
            "\"reasoning_tokens\":42}}\n\n"
        );
        let out = transformer.process_chunk(chunk.as_bytes()).unwrap();
        let out = std::str::from_utf8(&out).unwrap();
        let data = out
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .expect("a data line");
        let v: serde_json::Value = serde_json::from_str(data).unwrap();
        assert_eq!(v["saw_mirrored_usage"], true);
        assert_eq!(v["usage"]["reasoning_tokens"], 42);
        assert_eq!(
            v["usage"]["completion_tokens_details"],
            serde_json::json!({"reasoning_tokens": 42})
        );
    }

    #[test]
    fn test_v4_sse_transformer_normalizes_split_done_and_abort_record_boundaries() {
        use crate::encryption::v4::{
            decrypt_request_envelope, encrypt_request_envelope_for_client, E2eeReplayCache,
        };
        use crate::encryption::{EncryptionAlgo, EncryptionContext, Endpoint};
        use crate::signing::{EcdsaContext, Ed25519Context, SigningPair};

        let make_v4_transformer = |nonce_byte: u8| {
            let signing = Arc::new(SigningPair {
                ecdsa: EcdsaContext::from_key_bytes(&[0x11; 32]).unwrap(),
                ed25519: Ed25519Context::from_key_bytes(&[0x22; 32]).unwrap(),
            });
            let server_pub = signing.ed25519.signing_address_bytes.clone();
            let client_pub = Ed25519Context::from_key_bytes(&[0x33; 32])
                .unwrap()
                .signing_address_bytes;
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs();
            let (ct, _) = encrypt_request_envelope_for_client(
                &serde_json::json!({"model": "test-model", "stream": true, "messages": []}),
                Endpoint::ChatCompletions,
                "test-model",
                true,
                EncryptionAlgo::Ed25519,
                &server_pub,
                &client_pub,
                now,
                [nonce_byte; 16],
            )
            .unwrap();
            let mut body = serde_json::json!({
                "model": "test-model",
                "stream": true,
                "encrypted_request": ct,
            });
            let ctx = EncryptionContext {
                algo: EncryptionAlgo::Ed25519,
                client_pub_key: client_pub,
                version: 4,
                encrypt_all_fields: true,
            };
            let replay = E2eeReplayCache::new();
            let session = decrypt_request_envelope(
                &mut body,
                Endpoint::ChatCompletions,
                &ctx,
                &signing,
                &replay,
            )
            .unwrap();
            let (chunk_tx, end_tx) = crate::encryption::make_active_stream_transforms(
                Endpoint::ChatCompletions,
                crate::encryption::ActiveEncryption {
                    ctx,
                    v4: Some(session),
                },
                signing,
            );
            SseTransformer::new(Some(chunk_tx)).with_stream_end_transform(end_tx)
        };

        // 1. Split `data: [DONE]\n` and `\n` across chunks must still emit a
        // complete `[DONE]\n\n` record and ignore the trailing blank chunk.
        let mut tx_split = make_v4_transformer(1);
        let p1 = tx_split
            .process_chunk(b"data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n")
            .unwrap();
        let p2 = tx_split.process_chunk(b"data: [DONE]\n").unwrap();
        let p3 = tx_split.process_chunk(b"\n").unwrap();
        let full = format!(
            "{}{}{}",
            std::str::from_utf8(&p1).unwrap(),
            std::str::from_utf8(&p2).unwrap(),
            std::str::from_utf8(&p3).unwrap()
        );
        assert!(p3.is_empty());
        assert!(
            full.ends_with("\n\ndata: [DONE]\n\n"),
            "split [DONE] must emit complete record: {full:?}"
        );
        let records: Vec<&str> = full.split("\n\n").filter(|r| !r.is_empty()).collect();
        assert_eq!(records.len(), 3);
        assert_eq!(records[2], "data: [DONE]");

        // 2. Unterminated `data: [DONE]` flushed at EOF must emit complete `[DONE]\n\n`.
        let mut tx_eof_done = make_v4_transformer(2);
        let _ = tx_eof_done.process_chunk(b"data: [DONE]").unwrap();
        let flushed = tx_eof_done.flush().unwrap();
        let flushed_str = std::str::from_utf8(&flushed).unwrap();
        assert!(
            flushed_str.ends_with("\n\ndata: [DONE]\n\n"),
            "flushed [DONE] must end with complete SSE terminator: {flushed_str:?}"
        );

        // 3. Abort after `data: {...}\n` (missing blank separator) must insert a
        // blank separator so the encrypted event and encrypted_abort do not merge.
        let mut tx_half_sep = make_v4_transformer(3);
        let ev = tx_half_sep
            .process_chunk(b"data: {\"id\":\"c2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n")
            .unwrap();
        let abort = tx_half_sep
            .emit_abort_bytes(Some(502), "upstream_error")
            .unwrap();
        let combined = format!(
            "{}{}",
            std::str::from_utf8(&ev).unwrap(),
            std::str::from_utf8(&abort).unwrap()
        );
        let records: Vec<&str> = combined.split("\n\n").filter(|r| !r.is_empty()).collect();
        assert_eq!(
            records.len(),
            3,
            "expected 3 distinct SSE records: {combined:?}"
        );
        assert!(serde_json::from_str::<serde_json::Value>(
            records[0].strip_prefix("data: ").unwrap()
        )
        .is_ok());
        assert!(serde_json::from_str::<serde_json::Value>(
            records[1].strip_prefix("data: ").unwrap()
        )
        .is_ok());
        assert_eq!(records[2], "data: [DONE]");

        // 4. Abort after `flush()` emitted an unterminated event (no newline at all).
        let mut tx_no_nl = make_v4_transformer(4);
        let _ = tx_no_nl
            .process_chunk(
                b"data: {\"id\":\"c3\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"b\"}}]}",
            )
            .unwrap();
        let ev = tx_no_nl.flush().unwrap();
        let abort = tx_no_nl
            .emit_abort_bytes(Some(502), "upstream_stream_incomplete")
            .unwrap();
        let combined = format!(
            "{}{}",
            std::str::from_utf8(&ev).unwrap(),
            std::str::from_utf8(&abort).unwrap()
        );
        let records: Vec<&str> = combined.split("\n\n").filter(|r| !r.is_empty()).collect();
        assert_eq!(
            records.len(),
            3,
            "expected 3 distinct SSE records: {combined:?}"
        );
        assert!(serde_json::from_str::<serde_json::Value>(
            records[0].strip_prefix("data: ").unwrap()
        )
        .is_ok());
        assert!(serde_json::from_str::<serde_json::Value>(
            records[1].strip_prefix("data: ").unwrap()
        )
        .is_ok());
        assert_eq!(records[2], "data: [DONE]");
    }

    #[test]
    fn test_assembler_mirrors_sglang_reasoning_tokens() {
        // Non-streaming requests are streamed internally and reassembled; the
        // final SGLang usage chunk must come out with both fields.
        let events = [
            concat!(
                "data: {\"id\":\"c1\",\"model\":\"m\",\"created\":100,\"choices\":[{\"index\":0,",
                "\"delta\":{\"role\":\"assistant\",\"content\":null,",
                "\"reasoning_content\":\"2+2\"},\"finish_reason\":null}],\"usage\":null}\n\n"
            ),
            concat!(
                "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"4\"},",
                "\"finish_reason\":\"stop\"}],\"usage\":null}\n\n"
            ),
            concat!(
                "data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":12,",
                "\"total_tokens\":62,\"completion_tokens\":50,\"prompt_tokens_details\":null,",
                "\"reasoning_tokens\":42}}\n\ndata: [DONE]\n\n"
            ),
        ];
        let mut asm = StreamingResponseAssembler::new(ResponseShape::ChatCompletion);
        for event in events {
            asm.process_chunk(event.as_bytes());
        }

        let resp = asm.into_response("chatcmpl");
        let mut expected_usage = sglang_usage(42.into());
        expected_usage["completion_tokens_details"] = serde_json::json!({"reasoning_tokens": 42});
        assert_eq!(resp["usage"], expected_usage);
        assert_eq!(resp["choices"][0]["message"]["reasoning_content"], "2+2");
        assert_eq!(resp["choices"][0]["message"]["content"], "4");
    }

    #[test]
    fn test_assembler_invents_no_reasoning_count() {
        let mut asm = StreamingResponseAssembler::new(ResponseShape::ChatCompletion);
        asm.process_chunk(
            b"data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\ndata: [DONE]\n\n",
        );
        let resp = asm.into_response("chatcmpl");
        assert_eq!(
            resp["usage"],
            serde_json::json!({"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})
        );
    }

    #[test]
    fn test_assembler_accumulates_delta_reasoning_fallback() {
        // Upstream emits `delta.reasoning` (vLLM qwen3 parser); assembler should
        // still surface it as `reasoning_content` in the assembled message.
        let mut asm = StreamingResponseAssembler::new(ResponseShape::ChatCompletion);
        asm.process_chunk(
            b"data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"Step 1\"}}]}\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\" Step 2\"}}]}\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n",
        );
        asm.process_chunk(b"data: [DONE]\n");

        let resp = asm.into_response("chatcmpl");
        let msg = &resp["choices"][0]["message"];
        assert_eq!(msg["content"], serde_json::Value::String("hi".into()));
        assert_eq!(
            msg["reasoning_content"],
            serde_json::Value::String("Step 1 Step 2".into())
        );
    }

    #[test]
    fn test_sanitize_pydantic_v2_unexpected_format_no_brackets() {
        // Edge case: input_value= appears without bracket structure
        let message = "  input_value={'role': 'user', 'content': 'secret'}, input_type=dict";
        let result = sanitize_validation_errors(message);
        assert!(!result.contains("secret"), "leaked user content: {result}");
        assert!(result.contains("(validation error)"));
    }

    #[test]
    fn test_sanitize_mixed_python_dict_and_pydantic_v2() {
        // Mixed format (both SGLang and vLLM style in one message)
        let message = concat!(
            "2 errors:\n",
            "  {'type': 'value_error', 'msg': 'bad role', 'input': 'secret data'}\n",
            "  Input should be 'text' [type=literal_error, input_value='secret', input_type=str]"
        );
        let result = sanitize_validation_errors(message);
        assert!(!result.contains("secret"), "leaked data: {result}");
        assert!(result.contains("value_error: bad role"));
        assert!(result.contains("Input should be 'text' [type=literal_error]"));
    }

    // ── StreamingResponseAssembler tests ──

    #[test]
    fn test_assembler_character_split_across_chunks() {
        let event = "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"h\u{e9}llo \u{4f60}\u{597d} \u{1f30d}\"},\"finish_reason\":\"stop\"}]}\n\n"
            .as_bytes();
        // Cut at every byte offset, so each multi-byte character is split at
        // each of its inner boundaries once.
        for cut in 1..event.len() {
            let mut asm = StreamingResponseAssembler::new(ResponseShape::ChatCompletion);
            asm.process_chunk(&event[..cut]);
            asm.process_chunk(&event[cut..]);
            let resp = asm.into_response("chatcmpl");
            assert_eq!(
                resp["choices"][0]["message"]["content"], "h\u{e9}llo \u{4f60}\u{597d} \u{1f30d}",
                "cut at byte {cut}"
            );
        }
    }

    #[test]
    fn test_push_utf8_chunk_replaces_only_invalid_bytes() {
        let mut text = String::new();
        let mut carry = Vec::new();
        push_utf8_chunk(&mut text, &mut carry, b"a\xffb\xe4\xbd");
        assert_eq!(text, "a\u{fffd}b");
        assert_eq!(carry, b"\xe4\xbd");
        push_utf8_chunk(&mut text, &mut carry, b"\xa0c");
        assert_eq!(text, "a\u{fffd}b\u{4f60}c");
        assert!(carry.is_empty());
    }

    #[test]
    fn test_sse_parser_reads_usage_from_line_with_split_character() {
        let event = "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\u{4f60}\"}}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2}}\n\n"
            .as_bytes();
        let cut = event.iter().position(|&b| b >= 0x80).unwrap() + 1;
        let mut parser = SseParser::new();
        parser.process_chunk(&event[..cut]);
        parser.process_chunk(&event[cut..]);
        assert_eq!(parser.chat_id.as_deref(), Some("c1"));
        assert_eq!(parser.usage, Some((5, 2)));
    }

    #[test]
    fn test_assembler_basic_content() {
        let mut asm = StreamingResponseAssembler::new(ResponseShape::ChatCompletion);
        asm.process_chunk(
            b"data: {\"id\":\"c1\",\"model\":\"m\",\"created\":100,\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello \"},\"finish_reason\":null}]}\n\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world\"},\"finish_reason\":\"stop\"}]}\n\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"c1\",\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\ndata: [DONE]\n\n",
        );

        let resp = asm.into_response("chatcmpl");
        assert_eq!(resp["id"], "c1");
        assert_eq!(resp["object"], "chat.completion");
        assert_eq!(resp["model"], "m");
        assert_eq!(resp["created"], 100);
        assert_eq!(resp["choices"][0]["message"]["content"], "hello world");
        assert_eq!(resp["choices"][0]["message"]["role"], "assistant");
        assert_eq!(resp["choices"][0]["finish_reason"], "stop");
        assert_eq!(resp["usage"]["prompt_tokens"], 5);
        assert_eq!(resp["usage"]["completion_tokens"], 2);
    }

    #[test]
    fn test_assembler_preserves_hidden_states_and_unknown_fields() {
        // sglang `return_hidden_states` streams activations in a dedicated chunk
        // as `choices[].delta.hidden_states`. Because the proxy forces upstream
        // streaming and reassembles, the assembler must keep them (hoisted to
        // choice level, matching native non-streaming `choices[].hidden_states`),
        // plus any other unknown provider fields (top-level + per-choice).
        let mut asm = StreamingResponseAssembler::new(ResponseShape::ChatCompletion);
        asm.process_chunk(
            b"data: {\"id\":\"c1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"}}],\"sglext\":{\"spec_verify_ct\":3}}\n\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"hidden_states\":[[0.1,0.2]]},\"finish_reason\":\"stop\",\"matched_stop\":2}]}\n\n",
        );
        asm.process_chunk(b"data: [DONE]\n\n");

        let resp = asm.into_response("chatcmpl");

        // Normal content still assembles, known fields are not clobbered.
        assert_eq!(resp["choices"][0]["message"]["content"], "hi");
        assert_eq!(resp["choices"][0]["finish_reason"], "stop");
        // hidden_states preserved at CHOICE level (sibling of message), not inside it.
        assert_eq!(resp["choices"][0]["hidden_states"][0][1], 0.2);
        assert!(resp["choices"][0]["message"].get("hidden_states").is_none());
        // Other unknown fields preserved: per-choice `matched_stop` + top-level `sglext`.
        assert_eq!(resp["choices"][0]["matched_stop"], 2);
        assert_eq!(resp["sglext"]["spec_verify_ct"], 3);
    }

    #[test]
    fn test_assembler_reasoning_content() {
        let mut asm = StreamingResponseAssembler::new(ResponseShape::ChatCompletion);
        asm.process_chunk(
            b"data: {\"id\":\"r1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\",\"reasoning_content\":null}}]}\n\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"r1\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"r1\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"ing\"},\"finish_reason\":\"stop\"}]}\n\n",
        );
        asm.process_chunk(b"data: [DONE]\n\n");

        let resp = asm.into_response("chatcmpl");
        assert_eq!(
            resp["choices"][0]["message"]["reasoning_content"],
            "thinking"
        );
        // content should be null since it was empty
        assert!(resp["choices"][0]["message"]["content"].is_null());
    }

    #[test]
    fn test_assembler_tool_calls() {
        let mut asm = StreamingResponseAssembler::new(ResponseShape::ChatCompletion);
        // First tool call chunk: id + name
        asm.process_chunk(
            b"data: {\"id\":\"t1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"\"}}]}}]}\n\n",
        );
        // Arguments chunks
        asm.process_chunk(
            b"data: {\"id\":\"t1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"city\\\"\"}}]}}]}\n\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"t1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\": \\\"NYC\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        );
        asm.process_chunk(b"data: [DONE]\n\n");

        let resp = asm.into_response("chatcmpl");
        let tc = &resp["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["id"], "call_1");
        assert_eq!(tc["function"]["name"], "get_weather");
        assert_eq!(tc["function"]["arguments"], "{\"city\": \"NYC\"}");
    }

    #[test]
    fn test_assembler_generates_id_when_missing() {
        let mut asm = StreamingResponseAssembler::new(ResponseShape::ChatCompletion);
        asm.process_chunk(
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        );

        let resp = asm.into_response("chatcmpl");
        let id = resp["id"].as_str().unwrap();
        assert!(id.starts_with("chatcmpl-"), "should generate id: {id}");
    }

    #[test]
    fn test_assembler_split_across_chunks() {
        let mut asm = StreamingResponseAssembler::new(ResponseShape::ChatCompletion);
        // Split a single SSE line across two TCP chunks
        asm.process_chunk(b"data: {\"id\":\"s1\",\"choices\":[{\"inde");
        asm.process_chunk(
            b"x\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        );

        let resp = asm.into_response("chatcmpl");
        assert_eq!(resp["id"], "s1");
        assert_eq!(resp["choices"][0]["message"]["content"], "ok");
    }

    #[test]
    fn test_assembler_text_completion_shape() {
        // vLLM/SGLang `/v1/completions` SSE chunks carry incremental tokens at
        // `choices[].text` (no `delta` wrapper). The assembler must concatenate
        // them and emit `object: text_completion` with `choices[].text`.
        let mut asm = StreamingResponseAssembler::new(ResponseShape::TextCompletion);
        asm.process_chunk(
            b"data: {\"id\":\"cmpl-1\",\"object\":\"text_completion\",\"model\":\"m\",\"created\":100,\"choices\":[{\"index\":0,\"text\":\"The \",\"finish_reason\":null,\"logprobs\":null}]}\n\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"text\":\"capital \",\"finish_reason\":null,\"logprobs\":null}]}\n\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"text\":\"of France\",\"finish_reason\":\"length\",\"logprobs\":null}]}\n\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"cmpl-1\",\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3,\"total_tokens\":8}}\n\ndata: [DONE]\n\n",
        );

        let resp = asm.into_response("cmpl");
        assert_eq!(resp["id"], "cmpl-1");
        assert_eq!(resp["object"], "text_completion");
        assert_eq!(resp["model"], "m");
        assert_eq!(resp["created"], 100);
        assert_eq!(resp["choices"][0]["text"], "The capital of France");
        assert_eq!(resp["choices"][0]["finish_reason"], "length");
        assert_eq!(resp["choices"][0]["index"], 0);
        // No chat-shape fields.
        assert!(resp["choices"][0].get("message").is_none());
        assert_eq!(resp["usage"]["completion_tokens"], 3);
    }

    /// One chat SSE chunk carrying the logprobs of `tokens`, as speculative
    /// decoding emits several tokens per chunk.
    fn chat_logprobs_chunk(tokens: &[&str]) -> Vec<u8> {
        let content: Vec<serde_json::Value> = tokens
            .iter()
            .map(|t| {
                serde_json::json!({
                    "token": t, "logprob": -0.5, "bytes": t.as_bytes(),
                    "top_logprobs": [{"token": t, "logprob": -0.5, "bytes": t.as_bytes()}]
                })
            })
            .collect();
        let event = serde_json::json!({
            "id": "c1",
            "choices": [{
                "index": 0,
                "delta": {"content": tokens.concat()},
                "logprobs": {"content": content},
                "finish_reason": null
            }]
        });
        format!("data: {event}\n\n").into_bytes()
    }

    fn assemble(shape: ResponseShape, chunks: &[Vec<u8>]) -> serde_json::Value {
        let mut asm = StreamingResponseAssembler::new(shape);
        for chunk in chunks {
            asm.process_chunk(chunk);
        }
        asm.process_chunk(b"data: [DONE]\n\n");
        asm.into_response("x")
    }

    #[test]
    fn test_assembler_accumulates_chat_logprobs_across_chunks() {
        // 3 chunks x 3 tokens (speculative decoding): all 9, in order, not
        // just the last chunk's.
        let words = ["a", "b", "c", "d", "e", "f", "g", "h", "i"];
        let chunks: Vec<_> = words.chunks(3).map(chat_logprobs_chunk).collect();
        let resp = assemble(ResponseShape::ChatCompletion, &chunks);
        let content = resp["choices"][0]["logprobs"]["content"]
            .as_array()
            .unwrap();
        let tokens: Vec<_> = content
            .iter()
            .map(|e| e["token"].as_str().unwrap())
            .collect();
        assert_eq!(tokens, words);
        assert_eq!(content[4]["top_logprobs"][0]["token"], "e");
        assert_eq!(resp["choices"][0]["message"]["content"], "abcdefghi");
    }

    #[test]
    fn test_assembler_accumulates_chat_refusal_logprobs() {
        let chunk = |field: &str, token: &str| {
            let event = serde_json::json!({"choices": [{"index": 0, "delta": {},
                "logprobs": {field: [{"token": token, "logprob": -1.0}]}}]});
            format!("data: {event}\n\n").into_bytes()
        };
        let resp = assemble(
            ResponseShape::ChatCompletion,
            &[chunk("refusal", "No"), chunk("refusal", "pe")],
        );
        let refusal = &resp["choices"][0]["logprobs"]["refusal"];
        assert_eq!(refusal[0]["token"], "No");
        assert_eq!(refusal[1]["token"], "pe");
        assert_eq!(refusal.as_array().unwrap().len(), 2);
    }

    #[test]
    fn test_assembler_single_chunk_logprobs_unchanged() {
        let chunk = chat_logprobs_chunk(&["x", "y"]);
        let resp = assemble(ResponseShape::ChatCompletion, std::slice::from_ref(&chunk));
        let line = std::str::from_utf8(&chunk).unwrap();
        let event: serde_json::Value =
            serde_json::from_str(line.trim().strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(
            resp["choices"][0]["logprobs"],
            event["choices"][0]["logprobs"]
        );
    }

    #[test]
    fn test_assembler_null_or_absent_logprobs_stay_absent() {
        // Absent everywhere: the field is emitted as null, as before.
        let absent = br#"data: {"choices":[{"index":0,"delta":{"content":"a"}}]}"#;
        let null = br#"data: {"choices":[{"index":0,"delta":{"content":"b"},"logprobs":null}]}"#;
        for shape in [ResponseShape::ChatCompletion, ResponseShape::TextCompletion] {
            let resp = assemble(
                shape,
                &[
                    [&absent[..], b"\n\n"].concat(),
                    [&null[..], b"\n\n"].concat(),
                ],
            );
            assert!(resp["choices"][0]["logprobs"].is_null(), "{resp}");
        }
        // A null chunk after real logprobs neither drops nor duplicates them.
        let resp = assemble(
            ResponseShape::ChatCompletion,
            &[
                chat_logprobs_chunk(&["a"]),
                [&null[..], b"\n\n"].concat(),
                chat_logprobs_chunk(&["c"]),
            ],
        );
        let content = resp["choices"][0]["logprobs"]["content"]
            .as_array()
            .unwrap();
        assert_eq!(content.len(), 2);
        // A null array inside the logprobs object keeps what came before.
        let empty_content =
            br#"data: {"choices":[{"index":0,"delta":{},"logprobs":{"content":null}}]}"#;
        let resp = assemble(
            ResponseShape::ChatCompletion,
            &[
                chat_logprobs_chunk(&["a"]),
                [&empty_content[..], b"\n\n"].concat(),
            ],
        );
        assert_eq!(
            resp["choices"][0]["logprobs"]["content"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn test_assembler_accumulates_text_completion_logprobs_across_chunks() {
        // Legacy parallel arrays; vLLM's `text_offset` is already absolute,
        // so it is appended, not rebased.
        let words = ["a", "bb", "c", "dd", "e", "ff", "g", "hh", "i"];
        let mut offset = 0;
        let chunks: Vec<Vec<u8>> = words
            .chunks(3)
            .map(|group| {
                let offsets: Vec<usize> = group
                    .iter()
                    .map(|w| {
                        let at = offset;
                        offset += w.len();
                        at
                    })
                    .collect();
                let event = serde_json::json!({"id": "cmpl-1", "choices": [{
                    "index": 0,
                    "text": group.concat(),
                    "logprobs": {
                        "tokens": group,
                        "token_logprobs": group.iter().map(|_| -0.25).collect::<Vec<_>>(),
                        "top_logprobs": group.iter().map(|w| serde_json::json!({*w: -0.25})).collect::<Vec<_>>(),
                        "text_offset": offsets,
                    },
                    "finish_reason": null
                }]});
                format!("data: {event}\n\n").into_bytes()
            })
            .collect();
        let resp = assemble(ResponseShape::TextCompletion, &chunks);
        let choice = &resp["choices"][0];
        assert_eq!(choice["text"], "abbcddeffghhi");
        let lp = &choice["logprobs"];
        assert_eq!(lp["tokens"], serde_json::json!(words));
        assert_eq!(lp["token_logprobs"].as_array().unwrap().len(), 9);
        assert_eq!(lp["top_logprobs"][5], serde_json::json!({"ff": -0.25}));
        assert_eq!(
            lp["text_offset"],
            serde_json::json!([0, 1, 3, 4, 6, 7, 9, 10, 12])
        );
    }

    #[test]
    fn test_assembled_chat_logprobs_are_all_encrypted() {
        // Non-stream encryption runs on the assembled body: every merged
        // entry, not only the last chunk's, must be encrypted.
        let signing = test_proxy_opts().signing;
        let ctx = crate::encryption::EncryptionContext {
            algo: crate::encryption::EncryptionAlgo::Ed25519,
            client_pub_key: hex::decode(&signing.ed25519.signing_public_key).unwrap(),
            version: 1,
            encrypt_all_fields: true,
        };
        let words = ["a", "b", "c", "d", "e", "f"];
        let chunks: Vec<_> = words.chunks(3).map(chat_logprobs_chunk).collect();
        let mut resp = assemble(ResponseShape::ChatCompletion, &chunks);
        let transform = crate::encryption::make_response_transform(
            crate::encryption::Endpoint::ChatCompletions,
            ctx.clone(),
            signing.clone(),
        );
        transform(&mut resp).unwrap();
        let content = resp["choices"][0]["logprobs"]["content"]
            .as_array()
            .unwrap();
        assert_eq!(content.len(), 6);
        for (entry, word) in content.iter().zip(words) {
            let token = entry["token"].as_str().unwrap();
            assert_ne!(token, word);
            assert_eq!(
                crate::encryption::decrypt_string(token, &ctx, &signing).unwrap(),
                word
            );
            let top = entry["top_logprobs"][0]["token"].as_str().unwrap();
            assert_eq!(
                crate::encryption::decrypt_string(top, &ctx, &signing).unwrap(),
                word
            );
        }
    }

    #[test]
    fn test_assembler_text_completion_empty_emits_empty_text() {
        // Edge case: backend emits only a finish_reason chunk with no text
        // (e.g. when max_tokens forces termination at the prompt boundary).
        // Assembler must still emit a valid `text` field rather than null.
        let mut asm = StreamingResponseAssembler::new(ResponseShape::TextCompletion);
        asm.process_chunk(
            b"data: {\"id\":\"cmpl-2\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n",
        );

        let resp = asm.into_response("cmpl");
        assert_eq!(resp["object"], "text_completion");
        assert_eq!(resp["choices"][0]["text"], "");
        assert!(!resp["choices"][0]["text"].is_null());
    }

    #[test]
    fn test_assembler_text_completion_generates_id_with_cmpl_prefix() {
        let mut asm = StreamingResponseAssembler::new(ResponseShape::TextCompletion);
        asm.process_chunk(
            b"data: {\"choices\":[{\"index\":0,\"text\":\"hi\",\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        );

        let resp = asm.into_response("cmpl");
        let id = resp["id"].as_str().unwrap();
        assert!(id.starts_with("cmpl-"), "should generate id: {id}");
    }

    #[test]
    fn test_vllm_admission_rejections_are_queue_full() {
        // vllm/exceptions.py: QueueOverflowError, MaxQueuedTokensError (503).
        assert!(message_is_queue_full(
            "The engine is currently busy and cannot accept new requests. \
             Please try again later or on a different instance."
        ));
        assert!(message_is_queue_full(
            "The engine has reached its prefill token backlog limit. \
             Please try again later or on a different instance."
        ));
        assert!(!message_is_queue_full("Internal server error"));
        let info = |message: &str| UpstreamErrorInfo {
            message: message.to_string(),
            error_type: "ServiceUnavailableError".to_string(),
        };
        let busy = info("The engine is currently busy and cannot accept new requests.");
        assert_eq!(
            effective_error_status(503, Some(&busy), true),
            StatusCode::TOO_MANY_REQUESTS
        );
        assert_eq!(
            effective_error_status(503, Some(&busy), false),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[test]
    fn test_assembler_captures_sglang_queue_full_abort() {
        // SGLang's `--max-queued-requests` abort emits an error data chunk
        // mid-stream, then continues with an empty-choices/zero-usage chunk
        // and `[DONE]`. The assembler must capture the error so the caller
        // can surface it as a real upstream error instead of returning HTTP
        // 200 with empty choices.
        let mut asm = StreamingResponseAssembler::new(ResponseShape::ChatCompletion);
        asm.process_chunk(
            b"data: {\"error\":{\"object\":\"error\",\"message\":\"The request queue is full.\",\"type\":\"SERVICE_UNAVAILABLE\",\"code\":503}}\n\n",
        );
        asm.process_chunk(
            b"data: {\"id\":\"chatcmpl-abc\",\"object\":\"chat.completion.chunk\",\"model\":\"glm-5.1\",\"created\":1779313724,\"choices\":[],\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":0,\"total_tokens\":0}}\n\n",
        );
        asm.process_chunk(b"data: [DONE]\n\n");

        let err = asm.take_error().expect("error chunk must be captured");
        assert_eq!(err["code"], 503);
        assert_eq!(err["type"], "SERVICE_UNAVAILABLE");
        assert_eq!(err["message"], "The request queue is full.");
        // Subsequent take returns None.
        assert!(asm.take_error().is_none());
    }

    #[test]
    fn test_assembler_ignores_non_object_error_field() {
        // A `null` or string `error` field on a chunk must not be mistaken
        // for an upstream abort.
        let mut asm = StreamingResponseAssembler::new(ResponseShape::ChatCompletion);
        asm.process_chunk(
            b"data: {\"id\":\"c1\",\"error\":null,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        );
        assert!(asm.take_error().is_none());
        let resp = asm.into_response("chatcmpl");
        assert_eq!(resp["choices"][0]["message"]["content"], "hi");
    }

    #[test]
    fn test_assembler_keeps_first_error_chunk() {
        // If the stream emits multiple error chunks (defensive — not observed
        // in practice), keep the first so we surface the original failure.
        let mut asm = StreamingResponseAssembler::new(ResponseShape::ChatCompletion);
        asm.process_chunk(
            b"data: {\"error\":{\"object\":\"error\",\"message\":\"first\",\"type\":\"SERVICE_UNAVAILABLE\",\"code\":503}}\n\n",
        );
        asm.process_chunk(
            b"data: {\"error\":{\"object\":\"error\",\"message\":\"second\",\"type\":\"INTERNAL\",\"code\":500}}\n\n",
        );
        let err = asm.take_error().unwrap();
        assert_eq!(err["message"], "first");
    }

    #[test]
    fn test_inject_streaming() {
        let body = br#"{"messages":[{"role":"user","content":"hi"}]}"#;
        let result = inject_streaming(body).unwrap();
        let json: serde_json::Value = serde_json::from_slice(&result).unwrap();
        assert_eq!(json["stream"], true);
        assert_eq!(json["stream_options"]["include_usage"], true);
        assert_eq!(json["messages"][0]["content"], "hi");
    }

    #[test]
    fn test_inject_streaming_rejects_non_object_body() {
        // Indexing a non-object by key panics, and `null` would silently
        // become an object: both must be a 400 instead.
        for body in [
            "[]",
            r#"[{"stream":false}]"#,
            r#""hi""#,
            "42",
            "true",
            "null",
        ] {
            match inject_streaming(body.as_bytes()) {
                Err(AppError::BadRequest(message)) => {
                    assert_eq!(message, "Request body must be a JSON object", "{body}")
                }
                other => panic!("{body}: expected a bad request, got {other:?}"),
            }
        }
    }

    #[test]
    fn test_inject_streaming_preserves_existing_fields() {
        let body = br#"{"messages":[],"max_tokens":100,"temperature":0.7}"#;
        let result = inject_streaming(body).unwrap();
        let json: serde_json::Value = serde_json::from_slice(&result).unwrap();
        assert_eq!(json["stream"], true);
        assert_eq!(json["max_tokens"], 100);
        assert_eq!(json["temperature"], 0.7);
    }

    #[test]
    fn generation_output_marks_the_first_token_not_activity() {
        let mut parser = SseParser::new();
        parser.process_chunk(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n");
        assert!(!parser.seen_generation_output, "role-only chunk");
        parser.process_chunk(
            b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":0}}\n\n",
        );
        assert!(!parser.seen_generation_output, "usage-only chunk");
        parser.process_chunk(
            b"data: {\"error\":{\"message\":\"The request queue is full.\",\"code\":503}}\n\n",
        );
        assert!(!parser.seen_generation_output, "error event");
        assert!(
            parser.seen_generation_progress,
            "errors are still watchdog progress"
        );
        assert!(parser.take_error_event().is_some());
        parser.process_chunk(
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Th\"}}]}\n\n",
        );
        assert!(parser.seen_generation_output, "first reasoning token");

        let mut completions = SseParser::new();
        completions.process_chunk(b"data: {\"choices\":[{\"index\":0,\"text\":\"Hi\"}]}\n\n");
        assert!(completions.seen_generation_output);
        let mut tool = SseParser::new();
        tool.process_chunk(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"f\"}}]}}]}\n\n");
        assert!(tool.seen_generation_output);
    }

    /// The engine's SSE headers only arrive once it has something to say, so
    /// the admission clock has to start when the request goes out. Otherwise
    /// the queueing and prefill wait — the thing the lane watches for — is
    /// measured as a few milliseconds.
    #[tokio::test]
    async fn ttft_clock_starts_when_the_request_goes_out_not_when_headers_arrive() {
        use axum::routing::post;

        let delay = std::time::Duration::from_millis(300);
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move || async move {
                tokio::time::sleep(delay).await;
                axum::response::Response::builder()
                    .status(200)
                    .header("content-type", "text/event-stream")
                    .body(axum::body::Body::from("data: [DONE]\n\n"))
                    .unwrap()
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let controller = Arc::new(crate::admission::AdmissionController::new(
            Some(crate::admission::AdmissionConfig {
                max_inflight: 4,
                tier_borrowing: false,
                long_max_inflight_per_host: 0,
                long_reserved_inflight: 0,
                start_inflight: 4,
                ramp_step: 1,
                ramp_interval: std::time::Duration::from_secs(60),
                ttft_p95_max: Some(std::time::Duration::from_secs(30)),
                backpressure_ttl: std::time::Duration::from_secs(10),
                queue_saturated_at: 1,
                retry_after: std::time::Duration::from_secs(2),
            }),
            1,
            Arc::new(crate::engine_load::EngineLoad::disabled()),
        ));
        let pool = crate::backend_pool::BackendPool::new(vec![format!("http://{addr}")]);
        let mut opts = test_proxy_opts();
        opts.admission = controller.try_admit(&pool, None).unwrap();

        let mut url = format!("http://{addr}/v1/chat/completions");
        let response = send_upstream(
            &reqwest::Client::new(),
            &mut url,
            Bytes::from_static(b"{}"),
            &mut opts,
            "streaming",
        )
        .await
        .unwrap();
        assert!(response.status().is_success());

        let permit = opts.admission.as_ref().expect("admission is enabled");
        let waited = permit
            .dispatched_at()
            .expect("the request was dispatched")
            .elapsed();
        assert!(
            waited >= delay,
            "the clock must already cover the engine's silence, got {waited:?}"
        );
        server.abort();
    }

    fn overload_controller() -> Arc<crate::admission::AdmissionController> {
        Arc::new(crate::admission::AdmissionController::new(
            Some(crate::admission::AdmissionConfig {
                max_inflight: 8,
                tier_borrowing: false,
                long_max_inflight_per_host: 0,
                long_reserved_inflight: 0,
                start_inflight: 8,
                ramp_step: 1,
                ramp_interval: std::time::Duration::from_secs(60),
                ttft_p95_max: None,
                backpressure_ttl: std::time::Duration::from_secs(10),
                queue_saturated_at: 1,
                retry_after: std::time::Duration::from_secs(2),
            }),
            2,
            Arc::new(crate::engine_load::EngineLoad::disabled()),
        ))
    }

    /// What a CVM proxy that is full answers with, as the gateway parses it.
    async fn overloaded_error_type() -> String {
        use axum::response::IntoResponse;
        let response = AppError::Overloaded {
            reason: "budget",
            retry_after_secs: 2,
        }
        .into_response();
        assert_eq!(response.status(), 429);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        parse_upstream_error(&body).expect("parses").error_type
    }

    #[tokio::test]
    async fn only_a_429_of_type_overloaded_sets_backpressure() {
        let error_type = overloaded_error_type().await;
        assert_eq!(error_type, "overloaded");
        let pool =
            crate::backend_pool::BackendPool::new(vec!["http://b0".into(), "http://b1".into()]);
        for (status, error_type, saturated) in [
            (Some(429), Some("overloaded"), true),
            (Some(429), Some("rate_limited"), false),
            (Some(429), Some("unknown"), false),
            (Some(429), None, false),
            (Some(503), Some("overloaded"), false),
            (None, Some("overloaded"), false),
            (None, None, false),
        ] {
            let controller = overload_controller();
            let permit = controller.try_admit(&pool, None).unwrap().unwrap();
            permit.attach_backend(1);
            note_engine_error(
                Some(&permit),
                Some("The endpoint is at capacity. Please retry later."),
                status,
                error_type,
            );
            assert_eq!(
                controller.backend_saturated(1),
                saturated,
                "{status:?} {error_type:?}"
            );
            assert!(!controller.backend_saturated(0));
        }
    }

    #[test]
    fn selection_steers_around_a_backpressured_host_while_others_have_room() {
        let pool =
            crate::backend_pool::BackendPool::new(vec!["http://b0".into(), "http://b1".into()]);
        let controller = overload_controller();
        let held = controller.try_admit(&pool, None).unwrap().unwrap();
        held.attach_backend(1);
        note_engine_error(Some(&held), None, Some(429), Some("overloaded"));
        // Host 0 is busier, host 1 is backpressured: the one with room wins.
        pool.backends()[0]
            .lane_conns
            .store(3, std::sync::atomic::Ordering::Relaxed);
        pool.backends()[0]
            .active_conns
            .store(3, std::sync::atomic::Ordering::Relaxed);
        let permit = controller.try_admit(&pool, None).unwrap().unwrap();
        let avoid = |index: usize| permit.backend_saturated(index);
        let engine = |_: usize| None;
        let policy = crate::backend_pool::Policy {
            max_conns: Some(4),
            max_conns_by_backend: None,
            requested_tier: None,
            avoid: &avoid,
            engine: &engine,
            tier: None,
            hold_pin_at_limit: false,
        };
        let picked = pool
            .select_with_preference_bounded(None, 0, &policy)
            .expect("a host has room");
        assert_eq!(picked.index, 0);
        drop(picked);
        // Bounded placement skips an avoided host outright: with host 0 full
        // too there is no pick (the caller answers with a host-share refusal).
        pool.backends()[0]
            .lane_conns
            .store(4, std::sync::atomic::Ordering::Relaxed);
        assert!(pool
            .select_with_preference_bounded(None, 0, &policy)
            .is_none());
    }
}
