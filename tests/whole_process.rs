//! A proxy as `main` runs it, configured through its environment: what it
//! sends, refuses, bills, counts and logs.
//!
//! The environment goes through `Config::from_env` and the routes and
//! middleware come from `routes::build_app`, the functions `main` calls. Only
//! the signing keys and the HTTP client are the test's own. The last tests
//! start the built binary itself.

use std::collections::BTreeSet;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use serde_json::{json, Value};
use tower::ServiceExt;
use wiremock::matchers::{any, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use vllm_proxy_rs::*;

const MODEL: &str = "example/alpha";
const CHAT: &str = routes::ROUTE_CHAT_COMPLETIONS;
const TEXT: &str = routes::ROUTE_COMPLETIONS;
const ROUTES: [&str; 2] = [CHAT, TEXT];
const CUSTOMER: &str = "sk-live-customer";

/// `Config::from_env` reads the process environment, which every test of
/// this binary shares. Everything that reads or writes it — setting the
/// variables, parsing, and building HTTP clients (they look for proxy
/// variables) — happens under this lock, inside `start`.
static ENV: Mutex<()> = Mutex::new(());

struct Proxy {
    app: axum::Router,
    state: AppState,
}

impl Proxy {
    async fn send(&self, request: Request<Body>) -> axum::response::Response {
        self.app.clone().oneshot(request).await.unwrap()
    }
}

/// A process serving one model from its environment: `env` names its backends.
fn start(env: &[(&str, &str)], metrics: Option<PrometheusHandle>) -> Proxy {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let vars: Vec<(&str, &str)> = [
        ("MODEL_NAME", MODEL),
        ("TOKEN", "test-token"),
        ("NON_TEE_DEPLOYMENT", "1"),
        ("DEV", "1"),
        ("GPU_NO_HW_MODE", "1"),
        ("CLOUD_API_AUTH_MAX_ATTEMPTS", "1"),
        ("VLLM_PROXY_IMAGE_VALIDATION_DISABLED", "1"),
    ]
    .into_iter()
    .chain(env.iter().copied())
    .collect();
    for (key, value) in &vars {
        std::env::set_var(key, value);
    }
    let config = config::Config::from_env();
    for (key, _) in &vars {
        std::env::remove_var(key);
    }
    let config = Arc::new(config.expect("valid configuration"));
    // The total request bound `main` gives its HTTP client.
    let timeout = Duration::from_secs(config.timeout_secs);

    let ecdsa_key: [u8; 32] = [
        0xac, 0x09, 0x74, 0xbe, 0xc3, 0x9a, 0x17, 0xe3, 0x6b, 0xa4, 0xa6, 0xb4, 0xd2, 0x38, 0xff,
        0x94, 0x4b, 0xac, 0xb3, 0x5e, 0x5d, 0xc4, 0xaf, 0x0f, 0x33, 0x47, 0xe5, 0x87, 0x31, 0x79,
        0x67, 0x0f,
    ];
    let ed25519_key: [u8; 32] = [
        0x9d, 0x61, 0xb1, 0x9d, 0xef, 0xfd, 0x5a, 0x60, 0xba, 0x84, 0x4a, 0xf4, 0x92, 0xec, 0x2c,
        0xc4, 0x44, 0x49, 0xc5, 0x69, 0x7b, 0x32, 0x69, 0x19, 0x70, 0x3b, 0xac, 0x03, 0x1c, 0xae,
        0x7f, 0x60,
    ];
    let backend_pool = Arc::new(backend_pool::BackendPool::new(config.backend_urls.clone()));
    let state = AppState {
        ephemeral_signers: None,
        signing: Arc::new(signing::SigningPair {
            ecdsa: signing::EcdsaContext::from_key_bytes(&ecdsa_key).unwrap(),
            ed25519: signing::Ed25519Context::from_key_bytes(&ed25519_key).unwrap(),
        }),
        cache: Arc::new(cache::ChatCache::new(
            &config.model_name,
            config.chat_cache_expiration_secs,
        )),
        attestation_cache: Arc::new(attestation::AttestationCache::new(300)),
        http_client: reqwest::Client::builder().timeout(timeout).build().unwrap(),
        metrics_handle: metrics
            .unwrap_or_else(|| PrometheusBuilder::new().build_recorder().handle()),
        tls_cert_fingerprint: Arc::new(attestation::TlsCertTracker::new(None).unwrap()),
        backend_affinity: Arc::new(backend_affinity::BackendConversationAffinity::new(
            config.backend_conversation_affinity,
            backend_pool.len(),
            config.backend_affinity_max_imbalance,
            config.chat_cache_expiration_secs,
        )),
        backend_pool,
        ohttp_gateway: None,
        ohttp_attestation_ed25519: None,
        vllm_dp_affinity: Arc::new(vllm_dp_affinity::VllmDpAffinity::new(None, 1_200)),
        api_key_cache: Default::default(),
        rerank_limiter: Default::default(),
        e2ee_replay_cache: Arc::new(vllm_proxy_rs::encryption::E2eeReplayCache::new()),
        config,
    };
    Proxy {
        app: routes::build_app(state.clone()),
        state,
    }
}

fn completion_json() -> Value {
    json!({
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": "served",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
    })
}

/// Answer `expected` chat/completions requests on `route`.
async fn mount_completions(backend: &MockServer, route: &str, expected: u64) {
    Mock::given(method("POST"))
        .and(path(route))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion_json()))
        .expect(expected)
        .mount(backend)
        .await;
}

fn body_for(model: Option<Value>) -> Value {
    let mut body = json!({
        "messages": [{"role": "user", "content": "hello"}],
        "prompt": "hello"
    });
    if let Some(model) = model {
        body["model"] = model;
    }
    body
}

fn post(route: &str, bearer: Option<&str>, body: &Value) -> Request<Body> {
    let mut request = Request::builder()
        .method("POST")
        .uri(route)
        .header("content-type", "application/json");
    if let Some(bearer) = bearer {
        request = request.header("authorization", format!("Bearer {bearer}"));
    }
    request
        .body(Body::from(serde_json::to_vec(body).unwrap()))
        .unwrap()
}

/// A request for the served model on `route` from the config token.
fn request_for(route: &str, stream: bool) -> Request<Body> {
    let mut body = body_for(Some(json!(MODEL)));
    body["stream"] = json!(stream);
    post(route, Some("test-token"), &body)
}

fn get(route: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(route)
        .body(Body::empty())
        .unwrap()
}

async fn text_body(response: axum::response::Response) -> String {
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8_lossy(&bytes).into_owned()
}

async fn json_body(response: axum::response::Response) -> Value {
    let text = text_body(response).await;
    serde_json::from_str(&text).unwrap_or_else(|_| panic!("non-JSON body: {text}"))
}

/// A mock cloud-api: `CUSTOMER` is a valid customer key, and usage reports
/// are accepted under the shared usage token.
async fn cloud_api() -> MockServer {
    let cloud = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .and(header(
            "authorization",
            format!("Bearer {CUSTOMER}").as_str(),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "valid": true,
            "organization_id": "org",
            "workspace_id": "ws",
            "api_key_id": "k"
        })))
        .mount(&cloud)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/internal/usage"))
        .and(header("authorization", "Bearer usage-secret"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&cloud)
        .await;
    cloud
}

async fn requests_to(server: &MockServer, route: &str) -> Vec<wiremock::Request> {
    server
        .received_requests()
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|request| request.url.path() == route)
        .collect()
}

/// The requests `server` got on `route`, once there are `expected` of them.
async fn requests_to_eventually(
    server: &MockServer,
    route: &str,
    expected: usize,
) -> Vec<wiremock::Request> {
    for _ in 0..250 {
        let requests = requests_to(server, route).await;
        if requests.len() >= expected {
            return requests;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("expected {expected} requests on {route}");
}

/// The usage reports posted so far, once there are `expected` of them.
async fn usage_reports(cloud: &MockServer, expected: usize) -> Vec<Value> {
    requests_to_eventually(cloud, "/v1/internal/usage", expected)
        .await
        .iter()
        .map(|report| serde_json::from_slice(&report.body).unwrap())
        .collect()
}

/// The URL of a backend that refuses every connection, for the rest of the
/// test process. Its port stays bound, so it is handed to nobody else, and
/// never listens, so a connection to it is refused at once. (A port that is
/// only picked and released can be given to a listener of another test, in
/// this process or another one, before the proxy connects to it.)
fn unreachable_backend_url() -> String {
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = socket.local_addr().unwrap();
    // Refused, and immediately: neither accepted nor left to time out.
    let refused = std::net::TcpStream::connect(address).unwrap_err();
    assert_eq!(refused.kind(), std::io::ErrorKind::ConnectionRefused);
    // Never closed: no test holds a value to tie the socket's life to.
    std::mem::forget(socket);
    format!("http://{address}")
}

/// Poll `ready` until it holds, for at most `secs` seconds.
async fn eventually(secs: u64, what: &str, mut ready: impl FnMut() -> bool) {
    for _ in 0..secs * 50 {
        if ready() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("timed out waiting for {what}");
}

// ---------------------------------------------------------------------------
// What the engine is sent
// ---------------------------------------------------------------------------

/// The message of a request its caller wants streamed.
const STREAMED: &str = "as a stream";

/// A backend for the two routes that answers a caller's own stream as one.
/// The proxy asks the engine for a stream either way, so the mock tells the
/// two apart by a message that says `STREAMED`, wherever it is.
async fn echoing_backend() -> MockServer {
    let backend = MockServer::start().await;
    for route in ROUTES {
        Mock::given(method("POST"))
            .and(path(route))
            .respond_with(|request: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&request.body).unwrap();
                let streamed = body["messages"].as_array().is_some_and(|messages| {
                    messages
                        .iter()
                        .any(|message| message["content"] == STREAMED)
                });
                if streamed {
                    sse(ONE_TOKEN_STREAM)
                } else {
                    ResponseTemplate::new(200).set_body_json(completion_json())
                }
            })
            .mount(&backend)
            .await;
    }
    backend
}

/// Post `body` to chat completions, as a stream when one of its messages says
/// `STREAMED`, and return the body its backend was sent.
async fn sent_upstream(proxy: &Proxy, backend: &MockServer, mut body: Value) -> Value {
    let stream = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .any(|message| message["content"] == STREAMED);
    body["model"] = json!(MODEL);
    body["stream"] = json!(stream);
    let response = proxy.send(post(CHAT, Some("test-token"), &body)).await;
    assert_eq!(response.status(), StatusCode::OK, "{body}");
    if stream {
        let (text, failed) = drain(response).await;
        assert!(!failed && text.contains("[DONE]"), "{text}");
    } else {
        json_body(response).await;
    }
    let request = requests_to(backend, CHAT)
        .await
        .pop()
        .expect("the backend was asked");
    serde_json::from_slice(&request.body).unwrap()
}

/// Whatever of `reasoning_effort` and `reasoning` a body carries, and
/// nothing else of it.
fn reasoning_of(body: &Value) -> Value {
    let mut fields = serde_json::Map::new();
    for key in ["reasoning_effort", "reasoning"] {
        if let Some(value) = body.get(key) {
            fields.insert(key.to_string(), value.clone());
        }
    }
    Value::Object(fields)
}

#[tokio::test]
async fn reasoning_settings_are_sent_as_they_came() {
    let backend = echoing_backend().await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let proxy = start(
        &[("VLLM_BACKEND_URLS", &backend.uri())],
        Some(handle.clone()),
    );

    for reasoning in [
        json!({"reasoning_effort": "high"}),
        json!({"reasoning": {"effort": "high"}}),
        json!({"reasoning": {"enabled": false}}),
    ] {
        let mut body = reasoning.clone();
        body["messages"] = json!([{"role": "user", "content": "hello"}]);
        let sent = sent_upstream(&proxy, &backend, body).await;
        assert_eq!(reasoning_of(&sent), reasoning);
    }

    let rendered = handle.render();
    assert!(!rendered.contains("reasoning_"), "{rendered}");
    assert!(!rendered.contains("model=\""), "{rendered}");
}

#[tokio::test]
async fn system_messages_are_sent_as_they_came() {
    let backend = echoing_backend().await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let proxy = start(
        &[("VLLM_BACKEND_URLS", &backend.uri())],
        Some(handle.clone()),
    );

    let system = |content: &str| json!({"role": "system", "content": content});
    for said in ["hello", STREAMED] {
        let user = json!({"role": "user", "content": said});
        for messages in [
            json!([system("first"), system("second"), user]),
            json!([system("first"), user, system("second")]),
            json!([user, system("second")]),
        ] {
            let sent = sent_upstream(&proxy, &backend, json!({"messages": messages})).await;
            assert_eq!(sent["messages"], messages);
        }
    }

    let rendered = handle.render();
    assert!(!rendered.contains("model=\""), "{rendered}");
}

#[tokio::test]
async fn an_unknown_post_route_is_refused_before_the_backend() {
    let backend = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(500))
        .expect(0)
        .mount(&backend)
        .await;
    let proxy = start(&[("VLLM_BACKEND_URLS", &backend.uri())], None);
    for bearer in [None, Some("test-token"), Some(CUSTOMER)] {
        let request = post("/decide/batch", bearer, &json!({"a": {}}));
        let response = proxy.send(request).await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{bearer:?}");
        let body = json_body(response).await;
        assert_eq!(body["error"]["message"], "Endpoint not found");
    }
    backend.verify().await;
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

const FIRST_EVENT: &str = "data: {\"id\":\"chatcmpl-s\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n";

const ONE_TOKEN_STREAM: &str = concat!(
    "data: {\"id\":\"chatcmpl-s\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
    "data: {\"id\":\"chatcmpl-s\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3}}\n\n",
    "data: [DONE]\n\n",
);

/// An engine that starts generating and then reports an error on its 200.
const STREAM_WITH_AN_ERROR_EVENT: &str = concat!(
    "data: {\"id\":\"chatcmpl-s\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
    "data: {\"error\":{\"message\":\"engine failure\",\"type\":\"internal_error\",\"code\":500}}\n\n",
    "data: [DONE]\n\n",
);

/// The identity of every series in a Prometheus rendering: name and labels.
fn series(rendered: &str) -> BTreeSet<String> {
    rendered
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .map(|line| line.rsplit_once(' ').unwrap().0.to_string())
        .collect()
}

fn sse(body: &str) -> ResponseTemplate {
    ResponseTemplate::new(200)
        .insert_header("content-type", "text/event-stream")
        .set_body_string(body)
}

/// Read a streamed body to its end: what arrived, and whether it ended in an
/// error instead of a clean end.
async fn drain(response: axum::response::Response) -> (String, bool) {
    let mut body = response.into_body();
    let mut text = String::new();
    while let Some(frame) = body.frame().await {
        match frame {
            Ok(frame) => {
                if let Ok(data) = frame.into_data() {
                    text.push_str(&String::from_utf8_lossy(&data));
                }
            }
            Err(_) => return (text, true),
        }
    }
    (text, false)
}

#[tokio::test]
async fn http_metrics_use_route_labels() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let proxy = start(
        &[("VLLM_BACKEND_URLS", "http://127.0.0.1:9")],
        Some(handle.clone()),
    );

    for uri in ["/v1/signature/example-1", "/example-2"] {
        proxy.send(get(uri)).await;
    }

    let rendered = handle.render();
    for expected in [
        "http_requests_total{method=\"GET\",endpoint=\"/v1/signature/{chat_id}\",",
        "http_requests_total{method=\"GET\",endpoint=\"CATCH_ALL\",",
        "http_request_duration_seconds_count{method=\"GET\",endpoint=\"/v1/signature/{chat_id}\"}",
        "http_request_duration_seconds_count{method=\"GET\",endpoint=\"CATCH_ALL\"}",
    ] {
        assert!(rendered.contains(expected), "{expected}: {rendered}");
    }
    assert!(!rendered.contains("example-"), "{rendered}");
}

#[tokio::test]
async fn answers_refusals_and_failed_streams_are_counted_without_a_model_label() {
    let backend = MockServer::start().await;
    mount_completions(&backend, CHAT, 1).await;
    Mock::given(method("POST"))
        .and(path(TEXT))
        .respond_with(sse(STREAM_WITH_AN_ERROR_EVENT))
        .expect(1)
        .mount(&backend)
        .await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let proxy = start(
        &[
            ("VLLM_BACKEND_URLS", &backend.uri()),
            ("VLLM_BACKEND_MAX_INFLIGHT", "1"),
        ],
        Some(handle.clone()),
    );

    // A 200, a refusal at the bound on each route, and a stream that fails
    // after its 200.
    let response = proxy.send(request_for(CHAT, false)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let placed = &proxy.state.backend_pool.backends()[0].completion_conns;
    placed.store(1, Ordering::Relaxed);
    for route in ROUTES {
        let response = proxy.send(request_for(route, false)).await;
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS, "{route}");
        assert_eq!(response.headers()["retry-after"], "1", "{route}");
        assert_eq!(json_body(response).await["error"]["type"], "overloaded");
    }
    placed.store(0, Ordering::Relaxed);
    let response = proxy.send(request_for(TEXT, true)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let (body, _) = drain(response).await;
    assert!(body.contains("engine failure"), "{body}");
    eventually(5, "the failed stream to be seen", || {
        handle
            .render()
            .contains("upstream_stream_error_events_total{phase=\"after_headers\"} 1")
    })
    .await;
    backend.verify().await;

    let rendered = handle.render();
    for expected in [
        "http_requests_total{method=\"POST\",endpoint=\"/v1/chat/completions\",status=\"200\"} 1",
        "http_requests_total{method=\"POST\",endpoint=\"/v1/chat/completions\",status=\"429\"} 1",
        "http_requests_total{method=\"POST\",endpoint=\"/v1/completions\",status=\"200\"} 1",
        "http_requests_total{method=\"POST\",endpoint=\"/v1/completions\",status=\"429\"} 1",
        "admission_rejections_total{reason=\"host_share\"} 2",
        "admission_selection_failures_total{requested_tier=\"base\",tier=\"fallback\",reason=\"host_limit\"} 2",
    ] {
        assert!(rendered.contains(expected), "{expected}: {rendered}");
    }
    assert!(!rendered.contains("model=\""), "{rendered}");
}

#[tokio::test]
async fn the_series_of_a_billed_request_carry_no_model_label() {
    let backend = MockServer::start().await;
    mount_completions(&backend, CHAT, 1).await;
    let cloud = cloud_api().await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let proxy = start(
        &[
            ("VLLM_BACKEND_URLS", &backend.uri()),
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
        ],
        Some(recorder.handle()),
    );
    let customer = post(CHAT, Some(CUSTOMER), &body_for(Some(json!(MODEL))));
    let response = proxy.send(customer).await;
    assert_eq!(response.status(), StatusCode::OK);
    json_body(response).await;
    usage_reports(&cloud, 1).await;
    // The report's own outcome is recorded once cloud-api has answered it.
    let mut rendered = String::new();
    for _ in 0..150 {
        rendered = text_body(proxy.send(get(routes::ROUTE_METRICS)).await).await;
        if rendered.contains("inference_proxy_usage_report_duration_seconds") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    backend.verify().await;

    let series = series(&rendered);
    let mut reports: BTreeSet<&str> = BTreeSet::new();
    for family in [
        "inference_proxy_usage_reports_total",
        "inference_proxy_usage_report_duration_seconds",
        "inference_proxy_completed_requests_total",
        "inference_proxy_input_tokens",
        "inference_proxy_request_duration_seconds",
    ] {
        assert!(
            series.iter().any(|series| series.starts_with(family)),
            "{family} missing: {series:#?}"
        );
    }
    for series in &series {
        assert!(!series.contains("model=\""), "{series}");
        if series.starts_with("inference_proxy_usage_report") {
            reports.insert(series.split(['{', ' ']).next().unwrap());
        }
    }
    // One attempt has no series of its own.
    assert!(
        reports.iter().all(|name| {
            *name == "inference_proxy_usage_reports_total"
                || name.starts_with("inference_proxy_usage_report_duration_seconds")
        }),
        "{reports:?}"
    );
}

#[tokio::test]
async fn a_connection_fail_over_is_one_response() {
    let live = MockServer::start().await;
    for route in ROUTES {
        mount_completions(&live, route, 1).await;
    }
    // The dead backend comes first: with nothing in flight the first request
    // is placed on it. It is retried on the other backend, and the second
    // request is placed there directly. One 200 either way.
    let with_another = format!("{},{}", unreachable_backend_url(), live.uri());
    // Nowhere to fail over to: one 502 each.
    let alone = unreachable_backend_url();
    for (backends, status, outcome) in [
        (
            with_another,
            StatusCode::OK,
            "backend_failover_total{outcome=\"retried\"} 1",
        ),
        (
            alone,
            StatusCode::BAD_GATEWAY,
            "backend_failover_total{outcome=\"exhausted\"} 2",
        ),
    ] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let proxy = start(
            &[
                ("VLLM_BACKEND_URLS", &backends),
                ("VLLM_BACKEND_CONNECT_FAILOVER", "1"),
            ],
            Some(handle.clone()),
        );
        for route in ROUTES {
            let response = proxy.send(request_for(route, false)).await;
            assert_eq!(response.status(), status, "{route}");
        }
        let rendered = handle.render();
        assert!(rendered.contains(outcome), "{outcome}: {rendered}");
        for route in ROUTES {
            let answered = format!(
                "http_requests_total{{method=\"POST\",endpoint=\"{route}\",status=\"{}\"}} 1",
                status.as_u16()
            );
            assert!(rendered.contains(&answered), "{answered}: {rendered}");
        }
        assert!(!rendered.contains("model=\""), "{rendered}");
        // A request that moved left no slot behind.
        for backend in proxy.state.backend_pool.backends() {
            eventually(5, "the slots to be free", || {
                backend.completion_conns.load(Ordering::Relaxed) == 0
                    && backend.active_conns.load(Ordering::Relaxed) == 0
            })
            .await;
        }
    }
    live.verify().await;
}

#[tokio::test]
async fn the_health_checker_takes_a_backend_out_and_brings_it_back() {
    // `failing` fails its first probe and passes the next ones.
    let failing = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/ready"))
        .respond_with(ResponseTemplate::new(500))
        .up_to_n_times(1)
        .mount(&failing)
        .await;
    let healthy = MockServer::start().await;
    for backend in [&failing, &healthy] {
        Mock::given(method("GET"))
            .and(path("/ready"))
            .respond_with(ResponseTemplate::new(200))
            .mount(backend)
            .await;
    }
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let proxy = start(
        &[(
            "VLLM_BACKEND_URLS",
            &format!("{},{}", failing.uri(), healthy.uri()),
        )],
        None,
    );
    let pool = &proxy.state.backend_pool;
    backend_pool::spawn_health_check(
        pool.clone(),
        proxy.state.http_client.clone(),
        Duration::from_millis(300),
        Duration::from_secs(1),
        1,
        "/ready",
    );

    let up = |index: usize| pool.backends()[index].healthy.load(Ordering::Relaxed);
    assert!(up(0) && up(1));
    eventually(5, "the failing backend to be marked down", || !up(0)).await;
    assert!(up(1));
    eventually(5, "the failing backend to come back", || up(0)).await;

    eventually(5, "the pool gauges", || {
        let rendered = handle.render();
        rendered.contains("backend_pool_size 2") && rendered.contains("backend_pool_healthy 2")
    })
    .await;
    for backend in [&failing, &healthy] {
        let probes = requests_to_eventually(backend, "/ready", 2).await;
        for probe in &probes {
            assert!(probe.headers.get("authorization").is_none());
            assert!(probe.headers.get(priority::PRIORITY_HEADER).is_none());
        }
    }
    assert!(!handle.render().contains("model=\""));
}

// ---------------------------------------------------------------------------
// Streams that fail, stall or are left
// ---------------------------------------------------------------------------

/// What `interrupted_stream_backend` does once its 200 and first event are out.
#[derive(Clone, Copy)]
enum Then {
    /// Goes silent and keeps the connection open.
    Stall,
    /// Closes the connection in the middle of the body.
    Cut,
}

/// A backend that answers every request `200 text/event-stream` with one
/// event and then stalls or cuts the connection. wiremock sends whole bodies,
/// so it can do neither.
async fn interrupted_stream_backend(then: Then) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            tokio::spawn(async move {
                // The whole request, so that closing the socket below is a
                // clean end of the connection and not a reset.
                let mut request = Vec::new();
                let mut buffer = [0_u8; 8192];
                loop {
                    match socket.read(&mut buffer).await {
                        Ok(read) if read > 0 => request.extend_from_slice(&buffer[..read]),
                        _ => return,
                    }
                    let Some(head) = request.windows(4).position(|w| w == b"\r\n\r\n") else {
                        continue;
                    };
                    let length = String::from_utf8_lossy(&request[..head])
                        .to_ascii_lowercase()
                        .lines()
                        .find_map(|line| line.strip_prefix("content-length:")?.trim().parse().ok())
                        .unwrap_or(0_usize);
                    if request.len() >= head + 4 + length {
                        break;
                    }
                }
                let start = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                     transfer-encoding: chunked\r\n\r\n{:X}\r\n{FIRST_EVENT}\r\n",
                    FIRST_EVENT.len()
                );
                if socket.write_all(start.as_bytes()).await.is_err() {
                    return;
                }
                match then {
                    Then::Stall => tokio::time::sleep(Duration::from_secs(60)).await,
                    // Long enough for the first event to be read as one.
                    Then::Cut => tokio::time::sleep(Duration::from_millis(100)).await,
                }
                // Dropping the socket ends the chunked body without its
                // terminating chunk.
            });
        }
    });
    format!("http://{address}")
}

#[tokio::test]
async fn a_stream_that_fails_after_its_200_is_still_a_200() {
    // One engine reports an error after its first event, the connection of
    // another is cut in the middle of the body, and the third's stream is
    // whole.
    let failing = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(sse(STREAM_WITH_AN_ERROR_EVENT))
        .expect(2)
        .mount(&failing)
        .await;
    let cut = interrupted_stream_backend(Then::Cut).await;
    let whole = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(sse(ONE_TOKEN_STREAM))
        .expect(2)
        .mount(&whole)
        .await;
    for (backend, is_failing, is_cut) in [
        (failing.uri(), true, false),
        (cut, false, true),
        (whole.uri(), false, false),
    ] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let proxy = start(&[("VLLM_BACKEND_URLS", &backend)], Some(handle.clone()));
        for route in ROUTES {
            let response = proxy.send(request_for(route, true)).await;
            // The status was sent before the stream failed.
            assert_eq!(response.status(), StatusCode::OK, "{route} {backend}");
            let (body, errored) = drain(response).await;
            assert!(body.contains("chatcmpl-s"), "{route}: {body}");
            assert_eq!(errored, is_cut, "{route}: {body}");
            assert_eq!(body.contains("engine failure"), is_failing, "{body}");
        }
        // Every one of them is a 200 in the response counter.
        let rendered = handle.render();
        for route in ROUTES {
            let answered = format!(
                "http_requests_total{{method=\"POST\",endpoint=\"{route}\",status=\"200\"}} 1"
            );
            assert!(rendered.contains(&answered), "{answered}: {rendered}");
        }
    }
    failing.verify().await;
    whole.verify().await;
}

#[tokio::test]
async fn a_stalled_stream_and_one_without_done_end_in_an_error() {
    // One engine goes silent after its first event, and the stream of the
    // other ends without `[DONE]`. With the idle watchdog on, both are errors
    // of the body.
    let stalled = interrupted_stream_backend(Then::Stall).await;
    let unfinished = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(sse(FIRST_EVENT))
        .expect(2)
        .mount(&unfinished)
        .await;
    for backend in [stalled, unfinished.uri()] {
        let proxy = start(
            &[
                ("VLLM_BACKEND_URLS", &backend),
                ("VLLM_PROXY_STREAM_IDLE_TIMEOUT_SECS", "1"),
            ],
            None,
        );
        for route in ROUTES {
            let response = proxy.send(request_for(route, true)).await;
            assert_eq!(response.status(), StatusCode::OK, "{route}");
            let (body, errored) = drain(response).await;
            assert!(errored && body.contains("chatcmpl-s"), "{route}: {body}");
        }
    }
    unfinished.verify().await;
}

#[tokio::test]
async fn a_client_that_leaves_is_counted_once_per_stream_and_frees_its_slot() {
    // One backend's streams stall after their first event, and the other
    // never answers.
    let stalled = interrupted_stream_backend(Then::Stall).await;
    let silent = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(sse(ONE_TOKEN_STREAM).set_delay(Duration::from_secs(30)))
        .mount(&silent)
        .await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let logs = Logs::default();
    let _logs = logs.capture();
    let bounded = |backend: &str| {
        start(
            &[
                ("VLLM_BACKEND_URLS", backend),
                ("VLLM_BACKEND_MAX_INFLIGHT", "8"),
            ],
            Some(handle.clone()),
        )
    };
    let stalled = bounded(&stalled);
    let unanswered = bounded(&silent.uri());

    for route in ROUTES {
        // Answered with a 200, then gone in the middle of the stream.
        let response = stalled.send(request_for(route, true)).await;
        assert_eq!(response.status(), StatusCode::OK, "{route}");
        let mut body = response.into_body();
        let first = body.frame().await.expect("a first event").unwrap();
        assert!(first.into_data().is_ok_and(|data| !data.is_empty()));
        drop(body);

        // Gone before any status was sent: the backend has the request, and
        // the client hangs up.
        for stream in [false, true] {
            let sent = requests_to(&silent, route).await.len();
            let pending = tokio::spawn(unanswered.app.clone().oneshot(request_for(route, stream)));
            requests_to_eventually(&silent, route, sent + 1).await;
            pending.abort();
            assert!(pending.await.unwrap_err().is_cancelled());
        }
    }

    // Both kinds of departure reached the streaming tasks: the two stalled
    // streams, and the two streaming requests that were never answered.
    eventually(5, "the disconnects to be seen", || {
        handle
            .render()
            .contains("stream_client_disconnects_total 4")
    })
    .await;
    // Every request gave its slot back.
    for proxy in [&stalled, &unanswered] {
        let backend = &proxy.state.backend_pool.backends()[0];
        eventually(5, "the slots to be free", || {
            backend.completion_conns.load(Ordering::Relaxed) == 0
                && backend.active_conns.load(Ordering::Relaxed) == 0
        })
        .await;
    }
    let before_the_answer = "Client disconnected before the upstream answered";
    let captured = logs.contents();
    assert_eq!(captured.matches(before_the_answer).count(), 2, "{captured}");
    let rendered = handle.render();
    assert!(
        !rendered.contains("stream_late_upstream_errors_total"),
        "{rendered}"
    );
    // The stalled streams were answered and are counted as such; the other
    // requests were never answered and are not counted at all.
    for route in ROUTES {
        let answered =
            format!("http_requests_total{{method=\"POST\",endpoint=\"{route}\",status=\"200\"}} 1");
        assert!(rendered.contains(&answered), "{answered}: {rendered}");
    }
    assert_eq!(
        rendered.matches("http_requests_total{").count(),
        2,
        "{rendered}"
    );
}

// ---------------------------------------------------------------------------
// The requested model
// ---------------------------------------------------------------------------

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
    /// Every log line of the proxy itself, at any level, on this thread.
    fn capture(&self) -> LogCapture {
        let logs = self.clone();
        let subscriber = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_env_filter(tracing_subscriber::EnvFilter::new("vllm_proxy_rs=trace"))
                .with_ansi(false)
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
}

/// What a caller may put in `model`: never a label, never a log line.
const REQUESTED: [&str; 2] = ["Example/ALPHA", "someone-elses/model-sentinel"];

#[tokio::test]
async fn direct_callers_are_held_to_the_served_model() {
    let backend = MockServer::start().await;
    for route in ROUTES {
        mount_completions(&backend, route, 2).await;
    }
    let cloud = cloud_api().await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let logs = Logs::default();
    let _logs = logs.capture();
    let proxy = start(
        &[
            ("VLLM_BACKEND_URLS", &backend.uri()),
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
        ],
        Some(handle.clone()),
    );

    for route in ROUTES {
        for (model, expected) in [
            (Some(json!(MODEL)), StatusCode::OK),
            (Some(json!(REQUESTED[0])), StatusCode::NOT_FOUND),
            (Some(json!(REQUESTED[1])), StatusCode::NOT_FOUND),
            (None, StatusCode::OK),
            (Some(Value::Null), StatusCode::BAD_REQUEST),
            (Some(json!(42)), StatusCode::BAD_REQUEST),
        ] {
            let request = post(route, Some(CUSTOMER), &body_for(model.clone()));
            let response = proxy.send(request).await;
            assert_eq!(response.status(), expected, "{route} {model:?}");
            json_body(response).await;
        }
    }
    backend.verify().await;
    // Accepted requests are billed under MODEL_NAME.
    let reports = usage_reports(&cloud, 4).await;
    assert_eq!(reports.len(), 4);
    assert!(reports.iter().all(|report| report["model"] == MODEL));

    let rendered = handle.render();
    let captured = logs.contents();
    assert!(captured.contains("request completed"), "{captured}");
    for requested in REQUESTED {
        assert!(!rendered.contains(requested), "{rendered}");
        assert!(!captured.contains(requested), "{captured}");
    }
}

#[tokio::test]
async fn a_trusted_caller_is_served_whatever_model_it_names() {
    for non_tee in ["1", ""] {
        let backend = MockServer::start().await;
        mount_completions(&backend, CHAT, 2).await;
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let proxy = start(
            &[
                ("VLLM_BASE_URL", &backend.uri()),
                ("NON_TEE_DEPLOYMENT", non_tee),
            ],
            Some(handle.clone()),
        );
        assert_eq!(proxy.state.config.non_tee_deployment, !non_tee.is_empty());
        for model in [MODEL, REQUESTED[1]] {
            let request = post(CHAT, Some("test-token"), &body_for(Some(json!(model))));
            let response = proxy.send(request).await;
            assert_eq!(response.status(), StatusCode::OK);
            json_body(response).await;
        }
        backend.verify().await;
        let rendered = handle.render();
        assert!(
            !rendered.contains("request_model_match_total"),
            "{rendered}"
        );
        assert!(!rendered.contains("model=\""), "{rendered}");
    }
}

// ---------------------------------------------------------------------------
// The binary
// ---------------------------------------------------------------------------

/// The built binary serving one model, until dropped.
struct Binary {
    child: std::process::Child,
    base: String,
    log: tempfile::NamedTempFile,
}

impl Drop for Binary {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Binary {
    /// `vllm-proxy-rs` on a free loopback port, just started with `env`.
    fn spawn(env: &[(&str, &str)]) -> Binary {
        let port = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let log = tempfile::NamedTempFile::new().unwrap();
        let child = std::process::Command::new(env!("CARGO_BIN_EXE_vllm-proxy-rs"))
            .env_clear()
            .envs([
                ("MODEL_NAME", MODEL),
                ("TOKEN", "test-token"),
                ("NON_TEE_DEPLOYMENT", "1"),
                ("DEV", "1"),
                ("GPU_NO_HW_MODE", "1"),
                ("LOG_FORMAT", "json"),
                ("LISTEN_ADDR", "127.0.0.1"),
                ("CLOUD_API_AUTH_MAX_ATTEMPTS", "1"),
                ("VLLM_PROXY_IMAGE_VALIDATION_DISABLED", "1"),
            ])
            .env("LISTEN_PORT", port.to_string())
            .envs(env.iter().copied())
            .stdin(std::process::Stdio::null())
            .stdout(log.reopen().unwrap())
            .stderr(log.reopen().unwrap())
            .spawn()
            .expect("the binary starts");
        Binary {
            child,
            base: format!("http://127.0.0.1:{port}"),
            log,
        }
    }

    /// `spawn`, and wait until it answers.
    async fn start(env: &[(&str, &str)]) -> Binary {
        let mut last_log = String::new();
        // The port is picked by binding and releasing it; if something else
        // takes it in between, the binary exits and another one is tried.
        for _ in 0..5 {
            let mut binary = Binary::spawn(env);
            let client = reqwest::Client::new();
            for _ in 0..400 {
                if binary.child.try_wait().unwrap().is_some() {
                    break;
                }
                let version = client.get(format!("{}/version", binary.base)).send().await;
                if version.is_ok_and(|response| response.status().is_success()) {
                    return binary;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            last_log = binary.log();
        }
        panic!("the binary did not come up: {last_log}");
    }

    /// Wait for the process to exit by itself.
    async fn exit(&mut self) -> std::process::ExitStatus {
        for _ in 0..600 {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("the process did not exit: {}", self.log());
    }

    /// Send SIGTERM, and wait for a clean exit.
    #[cfg(unix)]
    async fn terminate(&mut self) {
        let terminated = std::process::Command::new("kill")
            .args(["-TERM", &self.child.id().to_string()])
            .status()
            .unwrap();
        assert!(terminated.success());
        assert!(self.exit().await.success());
    }

    fn log(&self) -> String {
        std::fs::read_to_string(self.log.path()).unwrap()
    }

    /// How many JSON log lines have this message.
    fn logged(&self, message: &str) -> usize {
        self.log()
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter(|line| line["fields"]["message"] == message)
            .count()
    }
}

/// `main` at shutdown: it exits once the server has stopped, and does not wait
/// for a usage report the billing API has not answered yet.
#[cfg(unix)]
#[tokio::test]
async fn the_binary_does_not_wait_for_usage_reports_at_shutdown() {
    let backend = MockServer::start().await;
    mount_completions(&backend, CHAT, 1).await;
    // A cloud-api whose usage intake takes its time.
    let cloud = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "valid": true,
            "organization_id": "org",
            "workspace_id": "ws",
            "api_key_id": "k"
        })))
        .mount(&cloud)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/internal/usage"))
        .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_millis(2_500)))
        .mount(&cloud)
        .await;
    let mut binary = Binary::start(&[
        ("VLLM_BACKEND_URLS", &backend.uri()),
        ("CLOUD_API_URL", &cloud.uri()),
        ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
    ])
    .await;

    // A customer request is answered while its report is on its way.
    {
        let response = reqwest::Client::new()
            .post(format!("{}{CHAT}", binary.base))
            .bearer_auth(CUSTOMER)
            .json(&body_for(Some(json!(MODEL))))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        response.bytes().await.unwrap();
    }
    const ACCEPTED: &str = "Direct-key usage report accepted by Cloud API";
    requests_to_eventually(&cloud, "/v1/internal/usage", 1).await;
    assert_eq!(binary.logged(ACCEPTED), 0);

    binary.terminate().await;

    // Nothing was waited for and nothing was said about it.
    let log = binary.log();
    assert_eq!(binary.logged("Server shut down"), 1, "{log}");
    assert_eq!(binary.logged(ACCEPTED), 0, "{log}");
    assert!(!log.contains("Usage reports"), "{log}");
    assert!(!log.contains("Usage report delivery"), "{log}");
    // No secret and nothing of the request's content in the log.
    for unwanted in ["usage-secret", CUSTOMER, "hello"] {
        assert!(!log.contains(unwanted), "{unwanted} in the log");
    }
    backend.verify().await;
}

/// `main` with a setting it does not support: it exits with an error that
/// names the setting and not its value.
#[tokio::test]
async fn the_binary_refuses_to_start_with_an_unsupported_setting() {
    let mut binary = Binary::spawn(&[
        ("VLLM_BACKEND_URLS", "http://127.0.0.1:9"),
        ("VLLM_BACKEND_TOKEN", "hunter2"),
    ]);
    assert!(!binary.exit().await.success());
    let log = binary.log();
    assert!(
        log.contains("VLLM_BACKEND_TOKEN is not supported: unset it"),
        "{log}"
    );
    assert!(!log.contains("hunter2"), "{log}");
    assert_eq!(binary.logged("Starting vllm-proxy-rs"), 0, "{log}");
}
