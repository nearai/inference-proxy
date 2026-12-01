//! Delivery of usage reports against a stand-in billing API on a real socket.
//!
//! The stand-in counts the requests it is handling at once and, like the real
//! intake, stops working on a request whose caller hung up, so "accepted" here
//! means what it means in production: the write happened.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::extract::State as Shared;
use axum::http::{HeaderMap, StatusCode};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusRecorder};

use super::*;
use crate::auth::{AuthPath, IngressRouteKind, RequestSource};

/// How the stand-in answers.
enum Answers {
    /// The n-th request gets the n-th `(delay, status)`; the last one repeats.
    Script(Vec<(Duration, u16)>),
    /// One write at a time, each taking this long: an intake that serializes
    /// the writes of one organization.
    OneWriteAtATime(Duration),
}

struct Received {
    body: bytes::Bytes,
    authorization: Option<String>,
    request_id: Option<String>,
    content_type: Option<String>,
}

struct Intake {
    answers: Answers,
    /// Every request, as it arrived.
    received: Mutex<Vec<Received>>,
    /// The `id` of every report answered with a success: the writes made.
    written: Mutex<Vec<String>>,
    handling: AtomicUsize,
    most_handled_at_once: AtomicUsize,
    writer: tokio::sync::Mutex<()>,
}

/// One request being handled; it stops counting when the handler ends or is
/// dropped because its caller hung up.
struct Handling<'a>(&'a Intake);

impl<'a> Handling<'a> {
    fn start(intake: &'a Intake) -> Self {
        let now = intake.handling.fetch_add(1, Ordering::SeqCst) + 1;
        intake.most_handled_at_once.fetch_max(now, Ordering::SeqCst);
        Self(intake)
    }
}

impl Drop for Handling<'_> {
    fn drop(&mut self) {
        self.0.handling.fetch_sub(1, Ordering::SeqCst);
    }
}

async fn usage(
    Shared(intake): Shared<Arc<Intake>>,
    headers: HeaderMap,
    body: bytes::Bytes,
) -> StatusCode {
    let _handling = Handling::start(&intake);
    let header = |name: &str| {
        headers
            .get(name)
            .map(|value| value.to_str().unwrap().to_string())
    };
    let index = {
        let mut received = intake.received.lock().unwrap();
        received.push(Received {
            body: body.clone(),
            authorization: header("authorization"),
            request_id: header("x-request-id"),
            content_type: header("content-type"),
        });
        received.len() - 1
    };
    let status = match &intake.answers {
        Answers::Script(script) => {
            let (delay, status) = script[index.min(script.len() - 1)];
            tokio::time::sleep(delay).await;
            status
        }
        Answers::OneWriteAtATime(per_write) => {
            let _writer = intake.writer.lock().await;
            tokio::time::sleep(*per_write).await;
            200
        }
    };
    let status = StatusCode::from_u16(status).unwrap();
    if status.is_success() {
        let report: serde_json::Value = serde_json::from_slice(&body).unwrap();
        intake
            .written
            .lock()
            .unwrap()
            .push(report["id"].as_str().unwrap().to_string());
    }
    status
}

/// The stand-in billing API.
struct Billing {
    url: String,
    intake: Arc<Intake>,
    client: reqwest::Client,
}

impl Billing {
    async fn start(answers: Answers) -> Self {
        let intake = Arc::new(Intake {
            answers,
            received: Mutex::default(),
            written: Mutex::default(),
            handling: AtomicUsize::new(0),
            most_handled_at_once: AtomicUsize::new(0),
            writer: tokio::sync::Mutex::new(()),
        });
        let app = axum::Router::new()
            .route("/v1/internal/usage", axum::routing::post(usage))
            .with_state(intake.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self {
            url,
            intake,
            client: reqwest::Client::new(),
        }
    }

    /// Every request answers `status` at once.
    async fn answering(status: u16) -> Self {
        Self::start(Answers::Script(vec![(Duration::ZERO, status)])).await
    }

    /// No billing API at all: nothing listens where reports are sent, so
    /// every connection is refused.
    fn unreachable() -> Self {
        Self {
            // Port 1 needs privileges to bind and is not in the range the
            // system hands out, so no other test can be listening there.
            url: "http://127.0.0.1:1".to_string(),
            intake: Arc::new(Intake {
                answers: Answers::Script(Vec::new()),
                received: Mutex::default(),
                written: Mutex::default(),
                handling: AtomicUsize::new(0),
                most_handled_at_once: AtomicUsize::new(0),
                writer: tokio::sync::Mutex::new(()),
            }),
            client: reqwest::Client::new(),
        }
    }

    fn received(&self) -> usize {
        self.intake.received.lock().unwrap().len()
    }

    fn written(&self) -> Vec<String> {
        self.intake.written.lock().unwrap().clone()
    }

    fn most_handled_at_once(&self) -> usize {
        self.intake.most_handled_at_once.load(Ordering::SeqCst)
    }

    fn reporter(&self, request_id: &str) -> UsageReporter {
        UsageReporter {
            http_client: self.client.clone(),
            cloud_api_url: self.url.clone(),
            model_name: "test-model".to_string(),
            cloud_api_usage_token: Some("usage-secret".to_string()),
            org_id: Some("org-1".to_string()),
            workspace_id: Some("ws-1".to_string()),
            api_key_id: Some("key-1".to_string()),
            request_id: Some(request_id.to_string()),
            request_source: RequestSource {
                auth_path: AuthPath::CloudApiKey,
                ingress_route: IngressRouteKind::Canonical,
                caller: crate::auth::CALLER_API_KEY,
            },
        }
    }

    /// Report completion `id`, the way a finished request does.
    fn report(&self, id: &str) {
        let reporter = self.reporter(&format!("request-{id}"));
        crate::proxy::spawn_usage_report(
            &reporter,
            serde_json::json!({
                "type": "chat_completion",
                "model": reporter.model_name,
                "input_tokens": 1200,
                "output_tokens": 340,
                "cache_read_tokens": 800,
                "id": id,
            }),
        );
    }
}

/// Wait until `reports` reports have ended.
async fn delivered(recorder: &PrometheusRecorder, reports: f64) {
    for _ in 0..6_000 {
        if value(recorder, REPORTS, &[]) >= reports {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the reports did not end");
}

/// The value of every series of `family` whose labels include `labels`,
/// summed; 0 when there is none.
fn value(recorder: &PrometheusRecorder, family: &str, labels: &[&str]) -> f64 {
    recorder
        .handle()
        .render()
        .lines()
        .filter(|line| {
            let name = line.split(['{', ' ']).next().unwrap_or_default();
            name == family && labels.iter().all(|label| line.contains(label))
        })
        .map(|line| line.rsplit(' ').next().unwrap().parse::<f64>().unwrap())
        .sum()
}

/// The names of the usage-report series that exist, without their labels.
fn usage_report_families(recorder: &PrometheusRecorder) -> std::collections::BTreeSet<String> {
    recorder
        .handle()
        .render()
        .lines()
        .filter(|line| !line.starts_with('#') && line.contains("usage_report"))
        .map(|line| line.split(['{', ' ']).next().unwrap().to_string())
        .collect()
}

const REPORTS: &str = "inference_proxy_usage_reports_total";
const DURATION_COUNT: &str = "inference_proxy_usage_report_duration_seconds_count";

// ---------------------------------------------------------------------------
// One attempt
// ---------------------------------------------------------------------------

#[test]
fn an_attempt_gets_five_seconds() {
    assert_eq!(ATTEMPT_TIMEOUT, Duration::from_secs(5));
}

#[tokio::test]
async fn a_report_is_sent_once_whatever_the_answer_under_two_series() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let _metrics = metrics::set_default_local_recorder(&recorder);

    // A server error, a rate limit, a refusal and an unreachable intake all
    // end after one attempt.
    let mut intakes = Vec::new();
    for status in [200, 503, 429, 400] {
        let billing = Billing::answering(status).await;
        billing.report(&format!("chatcmpl-{status}"));
        intakes.push(billing);
    }
    Billing::unreachable().report("chatcmpl-unreachable");
    delivered(&recorder, 5.0).await;
    // Nothing follows later either.
    tokio::time::sleep(Duration::from_millis(300)).await;
    for billing in &intakes {
        assert_eq!(billing.received(), 1);
    }

    // The request: these headers, and the report with its identity as the
    // body.
    {
        let received = intakes[0].intake.received.lock().unwrap();
        assert_eq!(
            received[0].authorization.as_deref(),
            Some("Bearer usage-secret")
        );
        assert_eq!(
            received[0].content_type.as_deref(),
            Some("application/json")
        );
        assert_eq!(
            received[0].request_id.as_deref(),
            Some("request-chatcmpl-200")
        );
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&received[0].body).unwrap(),
            expected_report("chatcmpl-200")
        );
    }

    let source = "auth_path=\"cloud_api_key\",ingress_route=\"canonical\"}";
    for (outcome, count) in [
        ("accepted", 1.0),
        ("http_4xx", 2.0),
        ("http_5xx", 1.0),
        ("connect_error", 1.0),
    ] {
        let series = format!("{{outcome=\"{outcome}\",{source}");
        assert_eq!(value(&recorder, REPORTS, &[&series]), count, "{outcome}");
        assert_eq!(
            value(&recorder, DURATION_COUNT, &[&series]),
            count,
            "{outcome}"
        );
    }
    // Two families, and no other.
    assert_eq!(
        usage_report_families(&recorder),
        [
            "inference_proxy_usage_report_duration_seconds",
            "inference_proxy_usage_report_duration_seconds_count",
            "inference_proxy_usage_report_duration_seconds_sum",
            "inference_proxy_usage_reports_total",
        ]
        .map(String::from)
        .into()
    );
}

/// The report for completion `id` as `/v1/internal/usage` takes it, identity
/// included.
fn expected_report(id: &str) -> serde_json::Value {
    serde_json::json!({
        "type": "chat_completion",
        "model": "test-model",
        "input_tokens": 1200,
        "output_tokens": 340,
        "cache_read_tokens": 800,
        "id": id,
        "organization_id": "org-1",
        "workspace_id": "ws-1",
        "api_key_id": "key-1",
    })
}

#[tokio::test]
async fn an_answer_slower_than_five_seconds_is_lost() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let slow = Billing::start(Answers::Script(vec![(Duration::from_secs(7), 200)])).await;
    slow.report("chatcmpl-slow");
    delivered(&recorder, 1.0).await;

    // The caller hung up after 5 seconds and the write never happened;
    // nothing was sent again.
    assert_eq!(slow.received(), 1);
    assert_eq!(slow.written(), Vec::<String>::new());
    assert_eq!(value(&recorder, REPORTS, &["outcome=\"timeout\""]), 1.0);
}

// ---------------------------------------------------------------------------
// A wave of completions against an intake that writes one report at a time
// ---------------------------------------------------------------------------

/// The intake writes about 17 reports a second.
const PER_WRITE: Duration = Duration::from_millis(1_000 / 17);

/// 200 requests complete within a second, a few at a time, and hand over
/// their reports.
async fn wave(billing: &Billing) {
    for batch in 0..20 {
        for n in 0..10 {
            billing.report(&format!("chatcmpl-{}", batch * 10 + n));
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
}

#[tokio::test]
async fn the_tail_of_a_wave_times_out_and_is_never_written() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let billing = Billing::start(Answers::OneWriteAtATime(PER_WRITE)).await;
    wave(&billing).await;
    delivered(&recorder, 200.0).await;

    // Every report went out at once, and the intake had almost all of them
    // open at the same time.
    assert_eq!(billing.received(), 200);
    assert!(
        billing.most_handled_at_once() > 100,
        "{}",
        billing.most_handled_at_once()
    );
    // It writes about 17 a second, so only what it reached in 5 seconds was
    // accepted. The rest timed out, and their writes never happened.
    let accepted = value(&recorder, REPORTS, &["outcome=\"accepted\""]);
    let timed_out = value(&recorder, REPORTS, &["outcome=\"timeout\""]);
    assert_eq!(accepted + timed_out, 200.0);
    assert!((20.0..=140.0).contains(&accepted), "{accepted}");
    let written = billing.written().len() as f64;
    assert!(
        (accepted..=accepted + 3.0).contains(&written),
        "{written} of {accepted}"
    );
}

// ---------------------------------------------------------------------------
// Log lines
// ---------------------------------------------------------------------------

/// The log lines written on this thread, as JSON, the format production uses.
#[derive(Clone, Default)]
struct Logs(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Logs {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Keeps a `Logs` capture going until dropped.
struct LogCapture {
    _subscriber: tracing::subscriber::DefaultGuard,
    _registered: tracing::Dispatch,
}

impl Logs {
    fn capture(&self) -> LogCapture {
        let logs = self.clone();
        let subscriber = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .json()
                .with_max_level(tracing::Level::INFO)
                .with_writer(move || logs.clone())
                .finish(),
        );
        // tracing caches every callsite's interest for the whole process.
        // While exactly one subscriber is registered it derives that from the
        // calling thread's default, so a test on another thread, which has
        // none, would switch a shared callsite off for this capture as well.
        // With a second one registered it asks every registered subscriber.
        let registered = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        LogCapture {
            _subscriber: subscriber,
            _registered: registered,
        }
    }

    fn contents(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
    }

    /// Every line with this message, oldest first.
    fn lines(&self, message: &str) -> Vec<serde_json::Value> {
        self.contents()
            .lines()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .filter(|line| line["fields"]["message"] == message)
            .collect()
    }
}

/// The names of a line's fields, its message aside.
fn field_names(line: &serde_json::Value) -> std::collections::BTreeSet<&str> {
    line["fields"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .filter(|name| *name != "message")
        .collect()
}

/// Whether a line was written inside a span.
fn in_a_span(line: &serde_json::Value) -> bool {
    line.get("span").is_some() || line.get("spans").is_some()
}

/// What every line about one report carries: who it is for and where it came
/// from, as ids and labels.
const WHO: [&str; 7] = [
    "request_id",
    "org_id",
    "workspace_id",
    "api_key_id",
    "model",
    "auth_path",
    "ingress_route",
];

fn assert_who(line: &serde_json::Value, request_id: &str) {
    let fields = &line["fields"];
    assert_eq!(fields["request_id"], request_id, "{line}");
    assert_eq!(fields["org_id"], "org-1", "{line}");
    assert_eq!(fields["workspace_id"], "ws-1", "{line}");
    assert_eq!(fields["api_key_id"], "key-1", "{line}");
    assert_eq!(fields["model"], "test-model", "{line}");
    assert_eq!(fields["auth_path"], "cloud_api_key", "{line}");
    assert_eq!(fields["ingress_route"], "canonical", "{line}");
}

#[tokio::test]
async fn the_three_lines_a_report_can_end_with() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let logs = Logs::default();
    let _capture = logs.capture();
    let (accepting, refusing) = (Billing::answering(200).await, Billing::answering(503).await);
    // Handed over inside a request's span, as a handler does it.
    tracing::info_span!("request", request_id = "the-request").in_scope(|| {
        accepting.report("accepted");
        refusing.report("refused");
        Billing::unreachable().report("unreachable");
    });
    delivered(&recorder, 3.0).await;

    for (message, level, id, own) in [
        (
            "Direct-key usage report accepted by Cloud API",
            "INFO",
            "accepted",
            &["status", "duration_ms"][..],
        ),
        (
            "Usage reporting returned non-success",
            "WARN",
            "refused",
            &["status", "duration_ms", "outcome"][..],
        ),
        (
            "Usage reporting failed",
            "WARN",
            "unreachable",
            &["duration_ms", "outcome"][..],
        ),
    ] {
        let lines = logs.lines(message);
        assert_eq!(lines.len(), 1, "{message}: {}", logs.contents());
        let line = &lines[0];
        assert_eq!(line["level"], level, "{line}");
        // Under this log target, and in no request's span.
        assert_eq!(line["target"], "vllm_proxy_rs::proxy", "{line}");
        assert!(!in_a_span(line), "{line}");
        assert_who(line, &format!("request-{id}"));
        // Exactly these fields.
        let expected: std::collections::BTreeSet<&str> = WHO.iter().chain(own).copied().collect();
        assert_eq!(field_names(line), expected, "{message}");
    }
    assert_eq!(
        logs.lines("Direct-key usage report accepted by Cloud API")[0]["fields"]["status"],
        "200 OK"
    );
    assert_eq!(
        logs.lines("Usage reporting returned non-success")[0]["fields"]["outcome"],
        "http_5xx"
    );
    assert_eq!(
        logs.lines("Usage reporting failed")[0]["fields"]["outcome"],
        "connect_error"
    );
    // The bearer is in no line.
    assert!(!logs.contents().contains("usage-secret"));
}

/// A report for `billing`.
fn job(billing: &Billing) -> Job {
    Job {
        reporter: billing.reporter("request-1"),
        body: bytes::Bytes::from_static(br#"{"id":"report-1"}"#),
    }
}

/// Each kind of answer has its outcome.
#[tokio::test]
async fn attempt_outcomes() {
    let timeout = Duration::from_secs(5);
    let answers = [
        (204, UsageReportOutcome::Accepted),
        (429, UsageReportOutcome::Http4xx),
        (500, UsageReportOutcome::Http5xx),
        (503, UsageReportOutcome::Http5xx),
        (400, UsageReportOutcome::Http4xx),
        (404, UsageReportOutcome::Http4xx),
        (409, UsageReportOutcome::Http4xx),
    ];
    for (status, outcome) in answers {
        let billing = Billing::answering(status).await;
        let attempt = send(&job(&billing), timeout).await;
        assert_eq!(attempt.outcome, outcome, "status {status}");
        assert_eq!(
            attempt.status.map(|answered| answered.as_u16()),
            Some(status)
        );
        assert_eq!(billing.received(), 1);
    }

    // A timeout: the stand-in answers after the attempt has given up.
    let slow = Billing::start(Answers::Script(vec![(Duration::from_secs(30), 200)])).await;
    let attempt = send(&job(&slow), Duration::from_millis(200)).await;
    assert_eq!(attempt.outcome, UsageReportOutcome::Timeout);
    assert!(attempt.status.is_none());

    // A connection that is refused.
    let attempt = send(&job(&Billing::unreachable()), timeout).await;
    assert_eq!(attempt.outcome, UsageReportOutcome::ConnectError);
    assert!(attempt.status.is_none());
}

/// A report that gets here without a usage token is refused, not panicked on,
/// and nothing is sent.
#[tokio::test]
async fn a_report_without_a_usage_token_is_refused() {
    let billing = Billing::answering(204).await;
    let mut job = job(&billing);
    job.reporter.cloud_api_usage_token = None;
    let attempt = send(&job, Duration::from_secs(5)).await;
    assert_eq!(attempt.outcome, UsageReportOutcome::MissingUsageToken);
    assert!(attempt.status.is_none());
    assert_eq!(billing.received(), 0);
}
