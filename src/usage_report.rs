//! Delivery of usage reports to cloud-api's `POST /v1/internal/usage`.
//!
//! `proxy::spawn_usage_report` checks, completes and serializes a report and
//! hands it over here. Each report is sent in a task of its own, outside the
//! span of the request that happened to be completing: one attempt with a 5
//! second timeout, then one log line and two metric series that say how it
//! ended. Nothing in this module is ever awaited by a handler or at shutdown.

use std::time::{Duration, Instant};

use tracing::{info, warn};

use crate::proxy::{
    classify_usage_http_status, classify_usage_request_error, record_usage_report_outcome,
    UsageReportOutcome, UsageReporter,
};

/// Timeout of a report's one attempt.
const ATTEMPT_TIMEOUT: Duration = Duration::from_secs(5);

/// The log target of the three lines a report ends with, so a filter or a
/// query on it finds them.
const FINAL_OUTCOME_TARGET: &str = "vllm_proxy_rs::proxy";

/// A report on its way to cloud-api: what `proxy::spawn_usage_report` hands
/// over.
pub(crate) struct Job {
    /// Who the report is for and where it came from: ids and labels for the
    /// log lines and the metrics, the HTTP client, and cloud-api's URL and
    /// usage token.
    pub reporter: UsageReporter,
    /// The report as serialized by the proxy.
    pub body: bytes::Bytes,
}

/// What the attempt looked like, for its log line and the metrics.
struct AttemptLog {
    /// The status cloud-api answered, `None` when nothing was answered
    /// (`outcome` says why).
    status: Option<reqwest::StatusCode>,
    outcome: UsageReportOutcome,
    duration: Duration,
}

/// Send `job` in a task of its own and return at once.
pub(crate) fn submit(job: Job) {
    tokio::spawn(async move { deliver(&job).await });
}

async fn deliver(job: &Job) {
    let reporter = &job.reporter;
    let attempt = send(job, ATTEMPT_TIMEOUT).await;
    let outcome = attempt.outcome;
    let elapsed = attempt.duration;
    record_usage_report_outcome(reporter, outcome, Some(elapsed));
    match attempt.status {
        Some(status) if outcome == UsageReportOutcome::Accepted => {
            info!(
                target: FINAL_OUTCOME_TARGET,
                request_id = %reporter.request_id.as_deref().unwrap_or(""),
                org_id = %reporter.org_id.as_deref().unwrap_or(""),
                workspace_id = %reporter.workspace_id.as_deref().unwrap_or(""),
                api_key_id = %reporter.api_key_id.as_deref().unwrap_or(""),
                model = %reporter.model_name,
                status = %status,
                duration_ms = elapsed.as_millis() as u64,
                auth_path = reporter.request_source.auth_path.as_label(),
                ingress_route = reporter.request_source.ingress_route.as_label(),
                "Direct-key usage report accepted by Cloud API"
            );
        }
        Some(status) => {
            warn!(
                target: FINAL_OUTCOME_TARGET,
                request_id = %reporter.request_id.as_deref().unwrap_or(""),
                org_id = %reporter.org_id.as_deref().unwrap_or(""),
                workspace_id = %reporter.workspace_id.as_deref().unwrap_or(""),
                api_key_id = %reporter.api_key_id.as_deref().unwrap_or(""),
                model = %reporter.model_name,
                status = %status,
                duration_ms = elapsed.as_millis() as u64,
                auth_path = reporter.request_source.auth_path.as_label(),
                ingress_route = reporter.request_source.ingress_route.as_label(),
                outcome = outcome.as_label(),
                "Usage reporting returned non-success"
            );
        }
        None => {
            warn!(
                target: FINAL_OUTCOME_TARGET,
                request_id = %reporter.request_id.as_deref().unwrap_or(""),
                org_id = %reporter.org_id.as_deref().unwrap_or(""),
                workspace_id = %reporter.workspace_id.as_deref().unwrap_or(""),
                api_key_id = %reporter.api_key_id.as_deref().unwrap_or(""),
                model = %reporter.model_name,
                duration_ms = elapsed.as_millis() as u64,
                auth_path = reporter.request_source.auth_path.as_label(),
                ingress_route = reporter.request_source.ingress_route.as_label(),
                outcome = outcome.as_label(),
                "Usage reporting failed"
            );
        }
    }
}

/// One `POST` of the report, with the usage token as the Bearer credential,
/// which gives up after `timeout`.
async fn send(job: &Job, timeout: Duration) -> AttemptLog {
    let reporter = &job.reporter;
    // `spawn_usage_report` checks the token before it hands a report over, so
    // this is not reached in practice. Should it be, nothing is sent: no
    // panic on a production path.
    let Some(token) = reporter.cloud_api_usage_token.as_deref() else {
        return AttemptLog {
            status: None,
            outcome: UsageReportOutcome::MissingUsageToken,
            duration: Duration::ZERO,
        };
    };
    let url = format!("{}/v1/internal/usage", reporter.cloud_api_url);
    let authorization = format!("Bearer {token}");
    let started_at = Instant::now();
    let mut request = reporter
        .http_client
        .post(&url)
        .header("authorization", &authorization)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(job.body.clone())
        .timeout(timeout);
    if let Some(request_id) = reporter.request_id.as_deref() {
        request = request.header("x-request-id", request_id);
    }
    // The body is not read: only the status decides.
    let answer = request.send().await.map(|response| response.status());
    let duration = started_at.elapsed();
    let outcome = match &answer {
        Ok(status) => classify_usage_http_status(*status),
        Err(error) => classify_usage_request_error(error),
    };
    AttemptLog {
        status: answer.ok(),
        outcome,
        duration,
    }
}

#[cfg(test)]
#[path = "usage_report_tests.rs"]
mod tests;
