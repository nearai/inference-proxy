//! Gateway list mode: one process serving several models
//! (`VLLM_PROXY_MODEL_LIST_FILE`), and what must not change for a process
//! that serves one.
//!
//! A list gateway here is the one `main` runs: the environment and the list
//! file go through `Config::from_env`, the state comes from
//! `model_list::app_state` and the routes and middleware from
//! `routes::build_app`, the two functions `main` calls. Only the signing keys
//! and the HTTP clients are the test's own. One test starts the built binary
//! itself.

use std::collections::BTreeSet;
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use serde_json::{json, Value};
use tower::ServiceExt;
use wiremock::matchers::{any, body_partial_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use vllm_proxy_rs::*;

const ALPHA: &str = "example/alpha";
const BETA: &str = "example/beta";
const GAMMA: &str = "example/gamma";
const ROUTES: [&str; 2] = [routes::ROUTE_CHAT_COMPLETIONS, routes::ROUTE_COMPLETIONS];

/// `Config::from_env` reads the process environment, which every test of
/// this binary shares. Everything that reads or writes it — setting the
/// variables, parsing, and building HTTP clients (they look for proxy
/// variables) — happens under this lock, inside `start`.
static ENV: Mutex<()> = Mutex::new(());

struct Gateway {
    app: axum::Router,
    state: AppState,
}

impl Gateway {
    fn model(&self, id: &str) -> &model_list::ServedModel {
        self.state
            .models
            .as_ref()
            .expect("list mode")
            .get(id)
            .expect("configured model")
    }
}

/// A gateway serving `list` (list mode), with `env` on top of what list mode
/// requires.
fn start_list(list: &Value, env: &[(&str, &str)], metrics: Option<PrometheusHandle>) -> Gateway {
    start(Some(list), env, metrics)
}

/// A process serving one model from its environment: `env` names it.
fn start_single(env: &[(&str, &str)], metrics: Option<PrometheusHandle>) -> Gateway {
    start(None, env, metrics)
}

fn start(list: Option<&Value>, env: &[(&str, &str)], metrics: Option<PrometheusHandle>) -> Gateway {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let file = tempfile::NamedTempFile::new().unwrap();
    let mut vars: Vec<(String, String)> = [
        ("TOKEN", "test-token"),
        ("NON_TEE_DEPLOYMENT", "1"),
        ("DEV", "1"),
        ("GPU_NO_HW_MODE", "1"),
        ("CLOUD_API_AUTH_MAX_ATTEMPTS", "1"),
        ("VLLM_PROXY_IMAGE_VALIDATION_DISABLED", "1"),
        // The pool health checkers stay out of the way unless a test is
        // about them: a probe must not land on a mock that expects none.
        ("HEALTH_CHECK_INTERVAL_SECS", "3600"),
    ]
    .iter()
    .map(|(key, value)| (key.to_string(), value.to_string()))
    .collect();
    if let Some(list) = list {
        file.as_file()
            .write_all(list.to_string().as_bytes())
            .unwrap();
        vars.push((
            model_list::MODEL_LIST_FILE_ENV.to_string(),
            file.path().to_str().unwrap().to_string(),
        ));
        // Required in list mode; a test that reads `/v1/models` names a real one.
        vars.push((
            "VLLM_PROXY_MODELS_DOCUMENT_URL".to_string(),
            "http://catalog.invalid/v1/models".to_string(),
        ));
    }
    vars.extend(
        env.iter()
            .map(|(key, value)| (key.to_string(), value.to_string())),
    );
    for (key, value) in &vars {
        std::env::set_var(key, value);
    }
    let config = config::Config::from_env();
    for (key, _) in &vars {
        std::env::remove_var(key);
    }
    let config = Arc::new(config.expect("valid configuration"));
    assert_eq!(config.model_list.is_some(), list.is_some());
    // The total request bound `main` gives its HTTP clients.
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
    let process = model_list::Process {
        config,
        signing: signing::SigningPair {
            ecdsa: signing::EcdsaContext::from_key_bytes(&ecdsa_key).unwrap(),
            ed25519: signing::Ed25519Context::from_key_bytes(&ed25519_key).unwrap(),
        },
        http_client: reqwest::Client::builder().timeout(timeout).build().unwrap(),
        metrics_handle: metrics
            .unwrap_or_else(|| PrometheusBuilder::new().build_recorder().handle()),
        backend_client: &|headers| {
            Ok(reqwest::Client::builder()
                .default_headers(headers)
                .timeout(timeout)
                .build()?)
        },
        // No policy and no timeout: what the decision backend's client needs
        // is the library's, and is tested as such.
        client_builder: &|headers| reqwest::Client::builder().default_headers(headers),
    };
    let state = if process.config.model_list.is_some() {
        model_list::app_state(process).expect("the list starts")
    } else {
        single_model_state(process)
    };
    Gateway {
        app: routes::build_app(state.clone()),
        state,
    }
}

/// The state of a process that serves one model, wired as `main` wires it.
/// (That wiring lives in the binary, so this is a copy of it, as in the
/// other test files; a list goes through `model_list::app_state` instead.)
fn single_model_state(process: model_list::Process<'_>) -> AppState {
    let model_list::Process {
        config,
        signing,
        http_client,
        metrics_handle,
        backend_client,
        client_builder: _,
    } = process;
    let mut backend_headers = reqwest::header::HeaderMap::new();
    if let Some(token) = &config.backend_token {
        backend_headers.insert(
            reqwest::header::AUTHORIZATION,
            reqwest::header::HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
        );
    }
    if let Some(priority) = config.backend_priority {
        backend_headers.insert(
            priority::PRIORITY_HEADER,
            reqwest::header::HeaderValue::from(priority),
        );
    }
    let backend_pool = Arc::new(backend_pool::BackendPool::with_long_context(
        config.backend_urls.clone(),
        config.backend_long_context_urls.clone(),
    ));
    let engine_load = Arc::new(engine_load::EngineLoad::new(
        backend_pool.len(),
        Duration::from_secs(config.backend_probe_interval_secs) * 3,
    ));
    AppState {
        signing: Arc::new(signing),
        cache: Arc::new(cache::ChatCache::new(
            &config.model_name,
            config.chat_cache_expiration_secs,
        )),
        attestation_cache: Arc::new(attestation::AttestationCache::new(300)),
        backend_client: if backend_headers.is_empty() {
            http_client.clone()
        } else {
            backend_client(backend_headers).unwrap()
        },
        http_client,
        metrics_handle,
        tls_cert_fingerprint: Arc::new(attestation::TlsCertTracker::new(None).unwrap()),
        admission: Arc::new(admission::AdmissionController::new(
            config.admission(),
            backend_pool.len(),
            engine_load,
        )),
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
        models: None,
        api_key_cache: Default::default(),
        rerank_limiter: Default::default(),
        usage_report_delivery: usage_report::UsageReportDelivery::new(config.usage_report.clone()),
        config,
    }
}

fn completion_json() -> Value {
    json!({
        "id": "chatcmpl-list-1",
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

/// A backend that must not be asked anything at all.
async fn expect_untouched(backend: &MockServer) {
    Mock::given(any())
        .respond_with(ResponseTemplate::new(500))
        .expect(0)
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

/// A chat request for `model` from the operator's config token.
fn chat(model: &str) -> Request<Body> {
    post(
        routes::ROUTE_CHAT_COMPLETIONS,
        Some("test-token"),
        &body_for(Some(json!(model))),
    )
}

/// A request for `model` on `route` whose prompt is `bytes` long: a chat
/// message or a text prompt, estimated at a quarter of that in tokens.
fn sized(route: &str, bearer: &str, model: &str, bytes: usize) -> Request<Body> {
    let body = if route == routes::ROUTE_CHAT_COMPLETIONS {
        json!({"model": model, "messages": [{"role": "user", "content": "x".repeat(bytes)}]})
    } else {
        json!({"model": model, "prompt": "x".repeat(bytes)})
    };
    post(route, Some(bearer), &body)
}

/// `get` from the operator: the gateway's own config token as bearer.
fn get_as(route: &str, bearer: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(route)
        .header("authorization", format!("Bearer {bearer}"))
        .body(Body::empty())
        .unwrap()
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

async fn assert_model_not_found(response: axum::response::Response) -> Value {
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body = json_body(response).await;
    assert_eq!(body["error"]["code"], "model_not_found", "{body}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    assert!(body["error"]["param"].is_null(), "{body}");
    body
}

/// A mock cloud-api: `key` is a valid customer key of organization `org`,
/// and usage reports are accepted under the shared usage token.
async fn cloud_api(key: &str) -> MockServer {
    let cloud = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .and(header("authorization", format!("Bearer {key}").as_str()))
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

/// The usage reports posted so far, once there are `expected` of them.
async fn usage_reports(cloud: &MockServer, expected: usize) -> Vec<Value> {
    for _ in 0..150 {
        let reports = requests_to(cloud, "/v1/internal/usage").await;
        if reports.len() >= expected {
            return reports
                .iter()
                .map(|report| serde_json::from_slice(&report.body).unwrap())
                .collect();
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("expected {expected} usage reports");
}

/// The URL of a backend that refuses every connection, for the rest of the
/// test process. Its port stays bound, so it is handed to nobody else, and
/// never listens, so a connection to it is refused at once. (A port that is
/// only picked and released can be given to a listener of another test, in
/// this process or another one, before the gateway connects to it.)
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

fn bearer_of(request: &wiremock::Request) -> Option<String> {
    request
        .headers
        .get("authorization")
        .map(|value| value.to_str().unwrap().to_string())
}

// ---------------------------------------------------------------------------
// Model selection
// ---------------------------------------------------------------------------

#[tokio::test]
async fn a_request_is_served_by_the_model_its_body_names() {
    let alpha = MockServer::start().await;
    let beta = MockServer::start().await;
    for (backend, id) in [(&alpha, ALPHA), (&beta, BETA)] {
        for route in ROUTES {
            // The body is forwarded with the id it arrived with.
            Mock::given(method("POST"))
                .and(path(route))
                .and(body_partial_json(json!({"model": id})))
                .respond_with(ResponseTemplate::new(200).set_body_json(completion_json()))
                .expect(1)
                .mount(backend)
                .await;
        }
    }
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha.uri()]},
            {"id": BETA, "backend_urls": [beta.uri()]}
        ]}),
        &[],
        None,
    );
    for id in [ALPHA, BETA] {
        for route in ROUTES {
            let request = post(route, Some("test-token"), &body_for(Some(json!(id))));
            let response = gateway.app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{id} {route}");
        }
    }
    // Each backend saw exactly its own model's two requests.
    alpha.verify().await;
    beta.verify().await;
}

#[tokio::test]
async fn an_unknown_or_missing_model_is_a_404_and_nothing_is_dispatched_or_billed() {
    let alpha = MockServer::start().await;
    let beta = MockServer::start().await;
    expect_untouched(&alpha).await;
    expect_untouched(&beta).await;
    let cloud = cloud_api("sk-live-customer").await;
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha.uri()], "admission_max_inflight": 1},
            {"id": BETA, "backend_urls": [beta.uri()], "admission_max_inflight": 1}
        ]}),
        &[
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
        ],
        None,
    );
    // Every model's budget is in use for the whole test: a request that
    // needed a slot, of any model, would be a 429 here, never a 404.
    let held = [ALPHA, BETA].map(|id| {
        let model = gateway.model(id);
        model
            .admission
            .try_admit(&model.backend_pool, None)
            .unwrap()
            .expect("admission is on")
    });
    let response = gateway.app.clone().oneshot(chat(ALPHA)).await.unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);

    // Not a configured id — another model, or a configured one in another
    // case — and no usable `model` at all.
    let unknown = [
        json!(GAMMA),
        json!("Example/Alpha"),
        json!(""),
        json!(" example/alpha"),
    ];
    let missing = [
        None,
        Some(Value::Null),
        Some(json!(7)),
        Some(json!([ALPHA])),
    ];
    for route in ROUTES {
        for bearer in ["sk-live-customer", "test-token"] {
            for model in &unknown {
                let request = post(route, Some(bearer), &body_for(Some(model.clone())));
                let response = gateway.app.clone().oneshot(request).await.unwrap();
                let body = assert_model_not_found(response).await;
                let name = model.as_str().unwrap();
                assert_eq!(
                    body["error"]["message"],
                    format!("The model `{name}` does not exist or you do not have access to it."),
                );
            }
            for model in &missing {
                let request = post(route, Some(bearer), &body_for(model.clone()));
                let response = gateway.app.clone().oneshot(request).await.unwrap();
                assert_model_not_found(response).await;
            }
        }
    }

    // The 404 comes after authentication: without a valid key the answer is
    // the same 401 whether or not the model exists, so it tells nothing.
    for route in ROUTES {
        for model in [GAMMA, ALPHA] {
            for bearer in [None, Some("sk-live-unknown"), Some("not-a-key")] {
                let request = post(route, bearer, &body_for(Some(json!(model))));
                let response = gateway.app.clone().oneshot(request).await.unwrap();
                assert_eq!(
                    response.status(),
                    StatusCode::UNAUTHORIZED,
                    "{model} {bearer:?}"
                );
            }
        }
    }
    // A body that is not JSON is still a 400, as it is for a single model.
    let request = Request::builder()
        .method("POST")
        .uri(routes::ROUTE_CHAT_COMPLETIONS)
        .header("authorization", "Bearer test-token")
        .body(Body::from("not json"))
        .unwrap();
    let response = gateway.app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    // Nothing reached a backend, and nothing was billed. No slot was asked
    // for either: the budgets were full throughout, and every answer above
    // was the 404 or the 401, with only the held slots in flight.
    alpha.verify().await;
    beta.verify().await;
    for id in [ALPHA, BETA] {
        assert_eq!(gateway.model(id).admission.inflight(), 1);
    }
    drop(held);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(requests_to(&cloud, "/v1/internal/usage").await.is_empty());
}

// ---------------------------------------------------------------------------
// Billing
// ---------------------------------------------------------------------------

#[tokio::test]
async fn usage_is_billed_under_the_selected_model_at_its_own_discount() {
    let backends = [
        MockServer::start().await,
        MockServer::start().await,
        MockServer::start().await,
    ];
    for backend in &backends {
        for route in ROUTES {
            mount_completions(backend, route, 1).await;
        }
    }
    let cloud = cloud_api("sk-live-customer").await;
    let gateway = start_list(
        &json!({"models": [
            // Its own discount, none at all, and the process-level default.
            {"id": ALPHA, "backend_urls": [backends[0].uri()], "discount_to_user": 0.3},
            {"id": BETA, "backend_urls": [backends[1].uri()], "discount_to_user": 0},
            {"id": GAMMA, "backend_urls": [backends[2].uri()]}
        ]}),
        &[
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
            ("VLLM_PROXY_DISCOUNT_TO_USER", "0.15"),
        ],
        None,
    );
    // One route at a time, so each route's reports are read on their own.
    for (round, route) in ROUTES.into_iter().enumerate() {
        for id in [ALPHA, BETA, GAMMA] {
            let request = post(route, Some("sk-live-customer"), &body_for(Some(json!(id))));
            let response = gateway.app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{route} {id}");
            json_body(response).await;
        }

        let reports = usage_reports(&cloud, 3 * (round + 1)).await;
        let reports = &reports[3 * round..];
        assert_eq!(reports.len(), 3, "{route}");
        let report_of = |id: &str| {
            reports
                .iter()
                .find(|report| report["model"] == id)
                .unwrap_or_else(|| panic!("{route}: no usage report for {id}: {reports:?}"))
        };
        for id in [ALPHA, BETA, GAMMA] {
            let report = report_of(id);
            assert_eq!(report["organization_id"], "org");
            assert_eq!(report["input_tokens"], 3);
            assert_eq!(report["output_tokens"], 1);
        }
        assert_eq!(report_of(ALPHA)["discount_to_user"].as_f64(), Some(0.3));
        assert!(report_of(BETA).get("discount_to_user").is_none());
        assert_eq!(report_of(GAMMA)["discount_to_user"].as_f64(), Some(0.15));
    }
    for backend in &backends {
        backend.verify().await;
    }
}

#[tokio::test]
async fn text_completions_are_placed_billed_and_counted_as_their_model() {
    let alpha = MockServer::start().await;
    let alpha_long = MockServer::start().await;
    let beta = MockServer::start().await;
    for backend in [&alpha, &alpha_long, &beta] {
        mount_completions(backend, routes::ROUTE_COMPLETIONS, 1).await;
    }
    let cloud = cloud_api("sk-live-customer").await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let gateway = start_list(
        &json!({"models": [
            {
                "id": ALPHA,
                "backend_urls": [alpha.uri()],
                "long_context": {"backend_urls": [alpha_long.uri()], "above_tokens": 1000},
                "discount_to_user": 0.3
            },
            {"id": BETA, "backend_urls": [beta.uri()]}
        ]}),
        &[
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
        ],
        Some(handle.clone()),
    );
    // ~100 and ~1,000 estimated tokens: under and over alpha's threshold,
    // which is alpha's alone. beta has no tier.
    for (id, bytes) in [(ALPHA, 400), (ALPHA, 4_000), (BETA, 4_000)] {
        let request = sized(routes::ROUTE_COMPLETIONS, "sk-live-customer", id, bytes);
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{id} {bytes}");
        json_body(response).await;
    }
    // Placed by alpha's own tier: one prompt on each of its tiers.
    alpha.verify().await;
    alpha_long.verify().await;
    beta.verify().await;

    // Billed under the model's id, at its discount.
    let reports = usage_reports(&cloud, 3).await;
    let of = |id: &'static str| reports.iter().filter(move |report| report["model"] == id);
    assert_eq!(of(ALPHA).count(), 2, "{reports:?}");
    assert_eq!(of(BETA).count(), 1, "{reports:?}");
    assert!(of(ALPHA).all(|report| report["discount_to_user"].as_f64() == Some(0.3)));
    assert!(of(BETA).all(|report| report.get("discount_to_user").is_none()));

    // Counted under the model's label.
    let rendered = handle.render();
    let completed = |id: &str, count: u32| {
        format!(
            "inference_proxy_completed_requests_total{{auth_path=\"cloud_api_key\",\
             ingress_route=\"missing\",tenant_context=\"verified\",\
             request_id_origin=\"generated\",caller=\"api_key\",mode=\"json_via_stream\",model=\"{id}\"}} {count}"
        )
    };
    assert!(rendered.contains(&completed(ALPHA, 2)), "{rendered}");
    assert!(rendered.contains(&completed(BETA, 1)), "{rendered}");
    for expected in [
        "backend_tier_requests_total{tier=\"base\",outcome=\"routed\",model=\"example/alpha\"} 1",
        "backend_tier_requests_total{tier=\"long\",outcome=\"routed\",model=\"example/alpha\"} 1",
    ] {
        assert!(rendered.contains(expected), "{expected}: {rendered}");
    }
    for series in series(&rendered) {
        if series.starts_with("inference_proxy_completed_requests_total")
            || series.starts_with("backend_tier_requests_total")
        {
            assert!(series.contains("model=\""), "{series}");
        }
    }
}

const ONE_TOKEN_STREAM: &str = concat!(
    "data: {\"id\":\"chatcmpl-s\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
    "data: {\"id\":\"chatcmpl-s\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3}}\n\n",
    "data: [DONE]\n\n",
);

#[tokio::test]
async fn a_stream_is_served_billed_and_refused_as_its_own_model() {
    let stream = || {
        ResponseTemplate::new(200)
            .insert_header("content-type", "text/event-stream")
            .set_body_string(ONE_TOKEN_STREAM)
    };
    // alpha's engine is slow to its first token; beta's answers at once.
    let alpha = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(routes::ROUTE_CHAT_COMPLETIONS))
        .respond_with(stream().set_delay(Duration::from_secs(30)))
        .mount(&alpha)
        .await;
    let beta = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(routes::ROUTE_CHAT_COMPLETIONS))
        .respond_with(stream())
        .expect(1)
        .mount(&beta)
        .await;
    let cloud = cloud_api("sk-live-customer").await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha.uri()], "admission_max_inflight": 2},
            {"id": BETA, "backend_urls": [beta.uri()], "discount_to_user": 0.25}
        ]}),
        &[
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
            // A stream timing: one value for the process, applied per request.
            ("VLLM_PROXY_FIRST_TOKEN_DEADLINE_MS", "1000"),
        ],
        Some(handle.clone()),
    );
    let stream_for = |model: &str| {
        post(
            routes::ROUTE_CHAT_COMPLETIONS,
            Some("sk-live-customer"),
            &json!({
                "model": model,
                "stream": true,
                "messages": [{"role": "user", "content": "hello"}]
            }),
        )
    };

    let response = gateway.app.clone().oneshot(stream_for(BETA)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers().get("content-type").unwrap(),
        "text/event-stream"
    );
    let body = text_body(response).await;
    assert!(
        body.contains("chatcmpl-s") && body.contains("[DONE]"),
        "{body}"
    );
    let reports = usage_reports(&cloud, 1).await;
    assert_eq!(reports[0]["model"], BETA);
    assert_eq!(reports[0]["input_tokens"], 2);
    assert_eq!(reports[0]["output_tokens"], 1);
    assert_eq!(reports[0]["discount_to_user"].as_f64(), Some(0.25));

    // alpha misses its first-token deadline: refused, its slot released, and
    // counted against alpha alone.
    let response = gateway
        .app
        .clone()
        .oneshot(stream_for(ALPHA))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers().get("retry-after").unwrap(), "2");
    // (The slot goes back when the streaming task sees the refusal.)
    for _ in 0..100 {
        if gateway.model(ALPHA).admission.inflight() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(gateway.model(ALPHA).admission.inflight(), 0);

    let mut rendered = handle.render();
    for _ in 0..100 {
        if rendered.contains("mode=\"streaming_request\",model=\"example/beta\"") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        rendered = handle.render();
    }
    assert!(
        rendered.contains("first_token_deadline_refusals_total{model=\"example/alpha\"} 1"),
        "{rendered}"
    );
    assert!(
        !rendered.contains("first_token_deadline_refusals_total{model=\"example/beta\"}"),
        "{rendered}"
    );
    assert!(
        rendered.contains("mode=\"streaming_request\",model=\"example/beta\"} 1"),
        "{rendered}"
    );
    assert_eq!(requests_to(&cloud, "/v1/internal/usage").await.len(), 1);
    beta.verify().await;
}

// ---------------------------------------------------------------------------
// Isolation
// ---------------------------------------------------------------------------

#[tokio::test]
async fn a_model_at_its_budget_or_without_backends_refuses_nothing_for_another() {
    let alpha = MockServer::start().await;
    let beta = MockServer::start().await;
    mount_completions(&alpha, routes::ROUTE_CHAT_COMPLETIONS, 0).await;
    mount_completions(&beta, routes::ROUTE_CHAT_COMPLETIONS, 3).await;
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha.uri()], "admission_max_inflight": 1},
            {"id": BETA, "backend_urls": [beta.uri()], "admission_max_inflight": 1},
            {"id": GAMMA, "backend_urls": [unreachable_backend_url()]}
        ]}),
        &[("VLLM_BACKEND_CONNECT_FAILOVER", "1")],
        None,
    );

    // alpha's whole budget is in flight.
    let alpha_model = gateway.model(ALPHA);
    let held = alpha_model
        .admission
        .try_admit(&alpha_model.backend_pool, None)
        .unwrap()
        .expect("admission is on");
    assert_eq!(alpha_model.admission.inflight(), 1);
    let response = gateway.app.clone().oneshot(chat(ALPHA)).await.unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(json_body(response).await["error"]["type"], "overloaded");
    // beta has its own budget, untouched by alpha's.
    assert_eq!(gateway.model(BETA).admission.inflight(), 0);
    let response = gateway.app.clone().oneshot(chat(BETA)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    // gamma's only backend is down: its request fails, its pool empties.
    let response = gateway.app.clone().oneshot(chat(GAMMA)).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(gateway.model(GAMMA).backend_pool.healthy_count(), 0);
    // beta's pool and budget are its own.
    assert_eq!(gateway.model(BETA).backend_pool.healthy_count(), 1);
    let response = gateway.app.clone().oneshot(chat(BETA)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    // An engine rejection marks alpha's backend, not beta's.
    alpha_model
        .admission
        .try_admit(&alpha_model.backend_pool, None)
        .unwrap_err();
    held.attach_backend(0);
    held.observe_backpressure();
    assert!(alpha_model.admission.backend_saturated(0));
    assert!(!gateway.model(BETA).admission.backend_saturated(0));
    drop(held);
    let response = gateway.app.clone().oneshot(chat(BETA)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    alpha.verify().await;
    beta.verify().await;
}

#[tokio::test]
async fn a_models_backend_token_and_priority_reach_only_its_own_backends() {
    let alpha = MockServer::start().await;
    let beta = MockServer::start().await;
    let gamma = MockServer::start().await;
    for backend in [&alpha, &beta, &gamma] {
        for route in ROUTES {
            mount_completions(backend, route, 2).await;
        }
        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(ResponseTemplate::new(200))
            .mount(backend)
            .await;
    }
    let cloud = cloud_api("sk-live-customer").await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [{"id": ALPHA}, {"id": BETA}, {"id": GAMMA}]
        })))
        .mount(&cloud)
        .await;
    let gateway = start_list(
        &json!({"models": [
            {
                "id": ALPHA,
                "backend_urls": [alpha.uri()],
                "backend_token_env": "VLLM_BACKEND_TOKEN_ALPHA",
                "backend_priority": -1
            },
            {
                "id": BETA,
                "backend_urls": [beta.uri()],
                "backend_token_env": "VLLM_BACKEND_TOKEN_BETA",
                "backend_priority": 5
            },
            // No token of its own and no process-level one to fall back to.
            {"id": GAMMA, "backend_urls": [gamma.uri()]}
        ]}),
        &[
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
            (
                "VLLM_PROXY_MODELS_DOCUMENT_URL",
                &format!("{}/v1/models", cloud.uri()),
            ),
            ("VLLM_BACKEND_TOKEN_ALPHA", "alpha-secret"),
            ("VLLM_BACKEND_TOKEN_BETA", "beta-secret"),
        ],
        None,
    );

    // Inference from a customer key and from the operator token, the models
    // document and the health probes: every outbound path of the process.
    for id in [ALPHA, BETA, GAMMA] {
        for route in ROUTES {
            for bearer in ["sk-live-customer", "test-token"] {
                let request = post(route, Some(bearer), &body_for(Some(json!(id))));
                let response = gateway.app.clone().oneshot(request).await.unwrap();
                assert_eq!(response.status(), StatusCode::OK, "{id} {route} {bearer}");
                json_body(response).await;
            }
        }
    }
    for route in [routes::ROUTE_V1_MODELS, routes::ROUTE_HEALTHZ] {
        let response = gateway.app.clone().oneshot(get(route)).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{route}");
    }
    usage_reports(&cloud, 6).await;

    let expected = [
        (&alpha, Some("Bearer alpha-secret"), Some("-1")),
        (&beta, Some("Bearer beta-secret"), Some("5")),
        (&gamma, None, None),
    ];
    for (backend, bearer, priority) in expected {
        let inference: Vec<_> = backend
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .filter(|request| request.method.as_str() == "POST")
            .collect();
        assert_eq!(inference.len(), 4);
        for request in &inference {
            // The model's own bearer — never the caller's, never another model's.
            assert_eq!(bearer_of(request).as_deref(), bearer);
            assert_eq!(
                request
                    .headers
                    .get(priority::PRIORITY_HEADER)
                    .map(|value| value.to_str().unwrap()),
                priority
            );
        }
        // The health probe goes out on the general client: no bearer at all.
        let probes = requests_to(backend, "/health").await;
        assert!(!probes.is_empty());
        for probe in &probes {
            assert_eq!(bearer_of(probe), None);
        }
    }
    // cloud-api sees the customer key on the key check and the usage token on
    // the reports; no backend token on anything.
    let to_cloud = cloud.received_requests().await.unwrap();
    // Each direct request revalidates the key so revocation is observed.
    let key_checks = to_cloud
        .iter()
        .filter(|request| request.url.path() == "/v1/check_api_key")
        .count();
    assert_eq!(key_checks, 6);
    assert!(to_cloud.len() >= 6, "{}", to_cloud.len());
    for request in &to_cloud {
        let expected = match request.url.path() {
            "/v1/check_api_key" => Some("Bearer sk-live-customer"),
            "/v1/internal/usage" => Some("Bearer usage-secret"),
            "/v1/models" => None,
            other => panic!("unexpected request to cloud-api: {other}"),
        };
        assert_eq!(bearer_of(request).as_deref(), expected, "{}", request.url);
        let raw = format!(
            "{:?}{}",
            request.headers,
            String::from_utf8_lossy(&request.body)
        );
        assert!(!raw.contains("alpha-secret") && !raw.contains("beta-secret"));
    }
}

#[tokio::test]
async fn each_model_keeps_its_own_tier_and_reasoning_switch() {
    let alpha = MockServer::start().await;
    let alpha_long = MockServer::start().await;
    let beta = MockServer::start().await;
    // alpha: a long-context tier above 1,000 estimated tokens, and `low` as
    // its "no reasoning". beta: one flat pool, and the default `none`.
    Mock::given(method("POST"))
        .and(path(routes::ROUTE_CHAT_COMPLETIONS))
        .and(body_partial_json(json!({"reasoning_effort": "low"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion_json()))
        .expect(1)
        .mount(&alpha)
        .await;
    Mock::given(method("POST"))
        .and(path(routes::ROUTE_CHAT_COMPLETIONS))
        .and(body_partial_json(json!({"reasoning_effort": "low"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion_json()))
        .expect(1)
        .mount(&alpha_long)
        .await;
    Mock::given(method("POST"))
        .and(path(routes::ROUTE_CHAT_COMPLETIONS))
        .and(body_partial_json(json!({"reasoning_effort": "none"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion_json()))
        .expect(2)
        .mount(&beta)
        .await;
    let cloud = cloud_api("sk-live-customer").await;
    let gateway = start_list(
        &json!({"models": [
            {
                "id": ALPHA,
                "backend_urls": [alpha.uri()],
                "long_context": {
                    "backend_urls": [alpha_long.uri()],
                    "above_tokens": 1000,
                    "strict": true
                },
                "reasoning_off_effort": "low",
                "backend_token_env": "VLLM_BACKEND_TOKEN_ALPHA"
            },
            {
                "id": BETA,
                "backend_urls": [beta.uri()],
                "backend_token_env": "VLLM_BACKEND_TOKEN_BETA"
            }
        ]}),
        &[
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
            ("VLLM_BACKEND_TOKEN_ALPHA", "alpha-secret"),
            ("VLLM_BACKEND_TOKEN_BETA", "beta-secret"),
        ],
        None,
    );
    for id in [ALPHA, BETA] {
        // ~100 and ~1,300 estimated tokens: under and over alpha's threshold.
        for bytes in [400, 4_000] {
            let request = post(
                routes::ROUTE_CHAT_COMPLETIONS,
                Some("test-token"),
                &json!({
                    "model": id,
                    "reasoning": {"enabled": false},
                    "messages": [{"role": "user", "content": "x".repeat(bytes)}]
                }),
            );
            let response = gateway.app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{id} {bytes}");
        }
    }
    alpha.verify().await;
    alpha_long.verify().await;
    beta.verify().await;
}

// ---------------------------------------------------------------------------
// Reasoning effort map (`reasoning_effort_map`)
// ---------------------------------------------------------------------------

/// An effort no map names and no engine knows: what a caller may write. It
/// passes through, and must never show up in a label or a log line.
const CALLER_EFFORT: &str = "caller-effort-sentinel";

/// The request body the gateway sent `backend` last on `route`.
async fn last_body(backend: &MockServer, route: &str) -> (Value, String) {
    let request = requests_to(backend, route)
        .await
        .pop()
        .expect("the backend was asked");
    let raw = String::from_utf8(request.body.clone()).unwrap();
    (serde_json::from_str(&raw).unwrap(), raw)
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

/// Post `body` for `model` on `route` and return what its backend was sent.
async fn sent_upstream(
    gateway: &Gateway,
    backend: &MockServer,
    route: &str,
    model: &str,
    body: &Value,
) -> (Value, String) {
    let mut body = body.clone();
    let stream = body["stream"] == true;
    let content = if stream { STREAMED } else { "hello" };
    body["model"] = json!(model);
    body["messages"] = json!([{"role": "user", "content": content}]);
    body["prompt"] = json!("hello");
    let response = gateway
        .app
        .clone()
        .oneshot(post(route, Some("test-token"), &body))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK, "{model} {body}");
    if stream {
        let (text, failed) = drain(response).await;
        assert!(!failed && text.contains("[DONE]"), "{text}");
    } else {
        json_body(response).await;
    }
    last_body(backend, route).await
}

/// The message of a request its caller wants streamed (`sent_upstream`).
const STREAMED: &str = "as a stream";

/// A backend for the two routes that answers a caller's own stream as one.
/// The gateway asks the engine for a stream either way, so the mock tells
/// the two apart by the message.
async fn reasoning_backend() -> MockServer {
    let backend = MockServer::start().await;
    for route in ROUTES {
        Mock::given(method("POST"))
            .and(path(route))
            .respond_with(|request: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&request.body).unwrap();
                if body["messages"][0]["content"] == STREAMED {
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

#[tokio::test]
async fn a_mapped_effort_reaches_its_models_engine_as_the_target_and_no_other_model() {
    let alpha = reasoning_backend().await;
    let beta = reasoning_backend().await;
    let cloud = cloud_api("sk-live-customer").await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let logs = Logs::default();
    let _logs = logs.capture();
    // alpha's engine knows `low`, `medium` and `xhigh`, and `low` is its "no
    // reasoning". beta's takes every effort, with the default `none`.
    let gateway = start_list(
        &json!({"models": [
            {
                "id": ALPHA,
                "backend_urls": [alpha.uri()],
                "reasoning_off_effort": "low",
                "reasoning_effort_map": {"high": "xhigh"},
                "backend_token_env": "VLLM_BACKEND_TOKEN_ALPHA"
            },
            {
                "id": BETA,
                "backend_urls": [beta.uri()],
                "backend_token_env": "VLLM_BACKEND_TOKEN_BETA"
            }
        ]}),
        &[
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
            ("VLLM_BACKEND_TOKEN_ALPHA", "alpha-secret"),
            ("VLLM_BACKEND_TOKEN_BETA", "beta-secret"),
        ],
        Some(handle.clone()),
    );

    // What a caller sends, what alpha's engine gets and what beta's gets.
    let cases = [
        // `high` in each request shape, and in both at once.
        (
            json!({"reasoning_effort": "high"}),
            json!({"reasoning_effort": "xhigh"}),
            json!({"reasoning_effort": "high"}),
        ),
        (
            json!({"reasoning": {"effort": "high"}}),
            json!({"reasoning_effort": "xhigh", "reasoning": {"effort": "xhigh"}}),
            json!({"reasoning_effort": "high", "reasoning": {"effort": "high"}}),
        ),
        (
            json!({"reasoning_effort": "high", "reasoning": {"effort": "high", "exclude": true}}),
            json!({"reasoning_effort": "xhigh", "reasoning": {"effort": "xhigh", "exclude": true}}),
            json!({"reasoning_effort": "high", "reasoning": {"effort": "high", "exclude": true}}),
        ),
        // A caller's own stream.
        (
            json!({"reasoning": {"effort": "high"}, "stream": true}),
            json!({"reasoning_effort": "xhigh", "reasoning": {"effort": "xhigh"}}),
            json!({"reasoning_effort": "high", "reasoning": {"effort": "high"}}),
        ),
        // Two different efforts: each field on its own.
        (
            json!({"reasoning_effort": "high", "reasoning": {"effort": "medium"}}),
            json!({"reasoning_effort": "xhigh", "reasoning": {"effort": "medium"}}),
            json!({"reasoning_effort": "high", "reasoning": {"effort": "medium"}}),
        ),
        (
            json!({"reasoning_effort": "medium", "reasoning": {"effort": "high"}}),
            json!({"reasoning_effort": "medium", "reasoning": {"effort": "xhigh"}}),
            json!({"reasoning_effort": "medium", "reasoning": {"effort": "high"}}),
        ),
        // An effort the map does not name passes through, known or not.
        (
            json!({"reasoning_effort": "medium"}),
            json!({"reasoning_effort": "medium"}),
            json!({"reasoning_effort": "medium"}),
        ),
        (
            json!({"reasoning": {"effort": "xhigh"}}),
            json!({"reasoning_effort": "xhigh", "reasoning": {"effort": "xhigh"}}),
            json!({"reasoning_effort": "xhigh", "reasoning": {"effort": "xhigh"}}),
        ),
        (
            json!({"reasoning_effort": CALLER_EFFORT}),
            json!({"reasoning_effort": CALLER_EFFORT}),
            json!({"reasoning_effort": CALLER_EFFORT}),
        ),
        (
            json!({"reasoning_effort": "HIGH", "reasoning": {"effort": "High"}}),
            json!({"reasoning_effort": "HIGH", "reasoning": {"effort": "High"}}),
            json!({"reasoning_effort": "HIGH", "reasoning": {"effort": "High"}}),
        ),
        // "Off" is still each model's off effort, however it is asked for.
        (
            json!({"reasoning": {"enabled": false}}),
            json!({"reasoning_effort": "low", "reasoning": {"enabled": false, "effort": "low"}}),
            json!({"reasoning_effort": "none", "reasoning": {"enabled": false, "effort": "none"}}),
        ),
        (
            json!({"reasoning": {"enabled": false, "effort": "high"}}),
            json!({"reasoning_effort": "low", "reasoning": {"enabled": false, "effort": "low"}}),
            json!({"reasoning_effort": "none", "reasoning": {"enabled": false, "effort": "none"}}),
        ),
        (
            json!({"reasoning_effort": "none"}),
            json!({"reasoning_effort": "low"}),
            json!({"reasoning_effort": "none"}),
        ),
        (
            json!({"reasoning": {"effort": "minimal"}}),
            json!({"reasoning_effort": "low", "reasoning": {"effort": "low"}}),
            json!({"reasoning_effort": "none", "reasoning": {"effort": "none"}}),
        ),
        (
            json!({"reasoning_effort": "minimal", "reasoning": {"effort": "high"}}),
            json!({"reasoning_effort": "low", "reasoning": {"effort": "low"}}),
            json!({"reasoning_effort": "none", "reasoning": {"effort": "none"}}),
        ),
        // No effort: none is added.
        (json!({}), json!({}), json!({})),
        (
            json!({"reasoning": {"exclude": true}}),
            json!({"reasoning": {"exclude": true}}),
            json!({"reasoning": {"exclude": true}}),
        ),
    ];
    for (sent, to_alpha, to_beta) in &cases {
        let (body, raw) = sent_upstream(&gateway, &alpha, CHAT, ALPHA, sent).await;
        assert_eq!(&reasoning_of(&body), to_alpha, "alpha, sent {sent}");
        // Nowhere in what alpha's engine is sent, in whatever field.
        assert!(!raw.contains("\"high\""), "alpha, sent {sent}: {raw}");
        let (body, _) = sent_upstream(&gateway, &beta, CHAT, BETA, sent).await;
        assert_eq!(&reasoning_of(&body), to_beta, "beta, sent {sent}");
    }

    // Text completions have no reasoning handling, with a map as without.
    let text = json!({"reasoning_effort": "high", "reasoning": {"effort": "high"}});
    for (backend, model) in [(&alpha, ALPHA), (&beta, BETA)] {
        let (body, _) = sent_upstream(&gateway, backend, TEXT, model, &text).await;
        assert_eq!(reasoning_of(&body), text, "{model}");
    }

    // The six requests the map changed, under alpha and the effort that was
    // sent. Nothing for beta, and nothing a caller wrote.
    let rendered = handle.render();
    let mapped: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with("inference_proxy_model_reasoning_effort_mapped_total"))
        .collect();
    assert_eq!(
        mapped,
        ["inference_proxy_model_reasoning_effort_mapped_total{effort=\"xhigh\",model=\"example/alpha\"} 6"],
        "{rendered}"
    );
    // The switch still counts what it applied, for both models together.
    for kind in ["disabled", "off_effort", "effort"] {
        assert!(
            rendered.contains(&format!(
                "reasoning_switch_applied_total{{kind=\"{kind}\"}}"
            )),
            "{kind}: {rendered}"
        );
    }
    let captured = logs.contents();
    for line in [
        "reasoning_effort_map={\"high\": \"xhigh\"}",
        "reasoning_effort_map={}",
    ] {
        assert!(captured.contains(line), "{line}: {captured}");
    }
    assert!(captured.contains("request completed"), "{captured}");
    for written in [CALLER_EFFORT, "HIGH", "hello", STREAMED] {
        assert!(!rendered.contains(written), "{written}: {rendered}");
        assert!(!captured.contains(written), "{written}: {captured}");
    }
    // The only efforts in the log are the ones of the two startup lines.
    assert_eq!(captured.matches("xhigh").count(), 1, "{captured}");
}

#[tokio::test]
async fn a_single_model_process_sends_efforts_as_before_and_has_no_map_series() {
    let cloud = cloud_api("sk-live-customer").await;
    let cloud_url = cloud.uri();
    // A gateway lane (a backend token: the reasoning switch is on), and a
    // proxy as it runs in a CVM (none: the body goes out as it came).
    let lane = vec![
        ("VLLM_BACKEND_TOKEN", "backend-secret"),
        ("CLOUD_API_URL", cloud_url.as_str()),
        ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
    ];
    for (env, is_lane) in [(lane, true), (vec![], false)] {
        let backend = reasoning_backend().await;
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let backend_url = backend.uri();
        let mut vars = vec![
            ("MODEL_NAME", ALPHA),
            ("VLLM_BACKEND_URLS", backend_url.as_str()),
        ];
        vars.extend(env);
        let gateway = start_single(&vars, Some(handle.clone()));
        assert!(gateway.state.models.is_none());
        assert!(gateway
            .state
            .config
            .single_model()
            .reasoning_effort_map
            .is_empty());

        // `high` reaches the engine as `high`, in both shapes.
        let (body, _) = sent_upstream(
            &gateway,
            &backend,
            CHAT,
            ALPHA,
            &json!({"reasoning_effort": "high"}),
        )
        .await;
        assert_eq!(reasoning_of(&body), json!({"reasoning_effort": "high"}));
        let (body, _) = sent_upstream(
            &gateway,
            &backend,
            CHAT,
            ALPHA,
            &json!({"reasoning": {"effort": "high"}}),
        )
        .await;
        let copied = json!({"reasoning_effort": "high", "reasoning": {"effort": "high"}});
        let untouched = json!({"reasoning": {"effort": "high"}});
        assert_eq!(
            reasoning_of(&body),
            if is_lane { copied } else { untouched },
            "lane: {is_lane}"
        );
        // "Off" on the lane is the switch's, as it was.
        let (body, _) = sent_upstream(
            &gateway,
            &backend,
            CHAT,
            ALPHA,
            &json!({"reasoning": {"enabled": false}}),
        )
        .await;
        let off =
            json!({"reasoning_effort": "none", "reasoning": {"enabled": false, "effort": "none"}});
        let untouched = json!({"reasoning": {"enabled": false}});
        assert_eq!(
            reasoning_of(&body),
            if is_lane { off } else { untouched },
            "lane: {is_lane}"
        );

        let rendered = handle.render();
        assert!(
            !rendered.contains("reasoning_effort_mapped"),
            "lane: {is_lane}: {rendered}"
        );
        assert!(
            !rendered.contains("model=\""),
            "lane: {is_lane}: {rendered}"
        );
        assert_eq!(
            rendered.contains("reasoning_switch_applied_total{kind=\"effort\"} 1")
                && rendered.contains("reasoning_switch_applied_total{kind=\"disabled\"} 1"),
            is_lane,
            "{rendered}"
        );
    }
}

// ---------------------------------------------------------------------------
// System messages (`merge_system_messages`)
// ---------------------------------------------------------------------------

/// System prompts as a caller writes them. They reach the engine, and must
/// never show up in a label or a log line.
const FIRST_PROMPT: &str = "first-system-prompt-sentinel";
const SECOND_PROMPT: &str = "second-system-prompt-sentinel";

/// The metric of the requests `merge_system_messages` rewrote.
const MERGED: &str = "inference_proxy_model_system_messages_merged_total";

/// A backend for the two routes that answers a caller's own stream as one.
/// The gateway asks the engine for a stream either way, so the mock tells
/// the two apart by a message that says `STREAMED`, wherever it is.
async fn messages_backend() -> MockServer {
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

/// Post `messages` for `model` on `route`, as a stream when one of them says
/// `STREAMED`, and return what its backend was sent: the body and its bytes.
async fn sent_messages(
    gateway: &Gateway,
    backend: &MockServer,
    route: &str,
    model: &str,
    messages: &Value,
) -> (Value, String) {
    let stream = messages
        .as_array()
        .unwrap()
        .iter()
        .any(|message| message["content"] == STREAMED);
    let body = json!({"model": model, "messages": messages, "prompt": "hello", "stream": stream});
    let response = gateway
        .app
        .clone()
        .oneshot(post(route, Some("test-token"), &body))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK, "{model} {body}");
    if stream {
        let (text, failed) = drain(response).await;
        assert!(!failed && text.contains("[DONE]"), "{text}");
    } else {
        json_body(response).await;
    }
    last_body(backend, route).await
}

fn system(content: impl Into<Value>) -> Value {
    json!({"role": "system", "content": content.into()})
}

/// The three shapes a template that takes one leading system message
/// refuses, around the user message `user`.
fn refused_shapes(user: &Value) -> [Value; 3] {
    [
        json!([system(FIRST_PROMPT), system(SECOND_PROMPT), user]),
        json!([system(FIRST_PROMPT), user, system(SECOND_PROMPT)]),
        json!([user, system(SECOND_PROMPT)]),
    ]
}

#[tokio::test]
async fn system_messages_are_merged_for_the_model_that_asks_for_it_and_for_no_other() {
    let alpha = messages_backend().await;
    let beta = messages_backend().await;
    let alpha_without = messages_backend().await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let logs = Logs::default();
    let _logs = logs.capture();
    // alpha's template takes one system message, first. beta's takes them
    // anywhere.
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha.uri()], "merge_system_messages": true},
            {"id": BETA, "backend_urls": [beta.uri()]}
        ]}),
        &[],
        Some(handle.clone()),
    );
    // The same alpha in a gateway whose list does not have the key.
    let without = start_list(
        &json!({"models": [{"id": ALPHA, "backend_urls": [alpha_without.uri()]}]}),
        &[],
        None,
    );

    let both = format!("{FIRST_PROMPT}\n\n{SECOND_PROMPT}");
    let developer = json!({"role": "developer", "content": "developer instructions"});
    let picture = json!({"role": "user", "content": [
        {"type": "text", "text": "what is on this picture?"},
        {"type": "image_url", "image_url": {"url": "https://img.example/a.png"}}
    ]});
    let call = json!({"role": "assistant", "content": null, "tool_calls": [{
        "id": "call_1",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{\"q\":\"a\"}"}
    }]});
    let tool = json!({"role": "tool", "tool_call_id": "call_1", "content": "found"});
    let mut rewritten = 0;
    // A request answered in one piece, and a caller's own stream.
    for said in ["hello", STREAMED] {
        let user = json!({"role": "user", "content": said});
        let [two_first, one_late, only_late] = refused_shapes(&user);
        // What a caller sends, and what alpha's engine gets.
        let merged = [
            (two_first, json!([system(both.as_str()), user])),
            (one_late, json!([system(both.as_str()), user])),
            (only_late, json!([system(SECOND_PROMPT), user])),
            // A string and text parts.
            (
                json!([
                    system(FIRST_PROMPT),
                    user,
                    system(json!([
                        {"type": "text", "text": "part one, "},
                        {"type": "text", "text": SECOND_PROMPT}
                    ]))
                ]),
                json!([
                    system(format!("{FIRST_PROMPT}\n\npart one, {SECOND_PROMPT}")),
                    user
                ]),
            ),
            // Every other role, in the order it was sent and as it was sent.
            (
                json!([
                    developer,
                    system(FIRST_PROMPT),
                    picture,
                    call,
                    tool,
                    system(SECOND_PROMPT),
                    developer,
                    user
                ]),
                json!([
                    system(both.as_str()),
                    developer,
                    picture,
                    call,
                    tool,
                    developer,
                    user
                ]),
            ),
        ];
        for (sent, to_alpha) in &merged {
            let (for_alpha, _) = sent_messages(&gateway, &alpha, CHAT, ALPHA, sent).await;
            assert_eq!(&for_alpha["messages"], to_alpha, "alpha, sent {sent}");
            rewritten += 1;
            let (for_beta, _) = sent_messages(&gateway, &beta, CHAT, BETA, sent).await;
            assert_eq!(&for_beta["messages"], sent, "beta");
            // The messages are all that differs between what the two engines
            // are sent, besides the model's name.
            let rest = |mut body: Value| {
                let fields = body.as_object_mut().unwrap();
                assert!(fields.remove("messages").is_some() && fields.remove("model").is_some());
                body
            };
            assert_eq!(rest(for_alpha), rest(for_beta), "sent {sent}");
        }

        // What alpha's engine gets exactly as it would without the key.
        let untouched = [
            // A system message with a part that is not text: nothing may be
            // dropped, so nothing is merged, and the engine answers.
            json!([
                system(FIRST_PROMPT),
                user,
                system(json!([
                    {"type": "text", "text": SECOND_PROMPT},
                    {"type": "image_url", "image_url": {"url": "https://img.example/a.png"}}
                ]))
            ]),
            // So is a text part with more on it than a string can carry.
            json!([
                system(json!([{
                    "type": "text",
                    "text": FIRST_PROMPT,
                    "cache_control": {"type": "ephemeral"}
                }])),
                user,
                system(SECOND_PROMPT)
            ]),
            // What the template takes already: one system message, first, of
            // either shape, or none.
            json!([system(FIRST_PROMPT), user]),
            json!([
                system(json!([
                    {"type": "text", "text": FIRST_PROMPT},
                    {"type": "text", "text": SECOND_PROMPT}
                ])),
                developer,
                picture,
                call,
                tool,
                user
            ]),
            json!([user]),
            json!([developer, user]),
        ];
        for sent in &untouched {
            let (for_alpha, raw) = sent_messages(&gateway, &alpha, CHAT, ALPHA, sent).await;
            assert_eq!(&for_alpha["messages"], sent, "alpha");
            let (_, raw_without) = sent_messages(&without, &alpha_without, CHAT, ALPHA, sent).await;
            assert_eq!(raw, raw_without, "byte for byte, sent {sent}");
        }

        // A text completion has no messages to merge: one that carries the
        // key anyway is forwarded as it is.
        let [two_first, _, _] = refused_shapes(&user);
        let (for_alpha, raw) = sent_messages(&gateway, &alpha, TEXT, ALPHA, &two_first).await;
        assert_eq!(for_alpha["messages"], two_first);
        let (_, raw_without) =
            sent_messages(&without, &alpha_without, TEXT, ALPHA, &two_first).await;
        assert_eq!(raw, raw_without);
    }

    // The requests that were rewritten, under alpha. Nothing for beta,
    // nothing for a request that was left alone, and no other label.
    assert_eq!(rewritten, 10);
    let rendered = handle.render();
    let counted: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with(MERGED))
        .collect();
    assert_eq!(
        counted,
        [format!("{MERGED}{{model=\"example/alpha\"}} 10")],
        "{rendered}"
    );
    // Each model's startup line says what it does, and nothing of a request's
    // messages is ever in a label or a log line.
    let captured = logs.contents();
    for line in ["merge_system_messages=true", "merge_system_messages=false"] {
        assert!(captured.contains(line), "{line}: {captured}");
    }
    assert!(captured.contains("request completed"), "{captured}");
    for written in [
        FIRST_PROMPT,
        SECOND_PROMPT,
        "part one",
        "developer instructions",
        "hello",
        STREAMED,
    ] {
        assert!(!rendered.contains(written), "{written}: {rendered}");
        assert!(!captured.contains(written), "{written}: {captured}");
    }
}

/// The other things the gateway does to a request still happen, each on what
/// it needs: the reasoning handling and the two repairs next to the merge,
/// and the content policy on the parts the caller sent.
#[tokio::test]
async fn the_merge_runs_next_to_the_other_rewrites_and_after_the_content_policy() {
    let alpha = messages_backend().await;
    let cloud = cloud_api("sk-live-customer").await;
    let gateway = start_list(
        &json!({"models": [{
            "id": ALPHA,
            "backend_urls": [alpha.uri()],
            "reasoning_off_effort": "low",
            "reasoning_effort_map": {"high": "xhigh"},
            "merge_system_messages": true,
            "backend_token_env": "VLLM_BACKEND_TOKEN_ALPHA"
        }]}),
        &[
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
            ("VLLM_BACKEND_TOKEN_ALPHA", "alpha-secret"),
            // A deployment that refuses text parts: only the order of the
            // policy and the merge decides what happens to one below.
            ("VLLM_PROXY_REJECTED_CONTENT_PART_TYPES", "text"),
        ],
        None,
    );
    let user = json!({"role": "user", "content": "hello"});
    let tool = json!({"role": "tool", "tool_call_id": "call_1", "content": "found"});
    let call = |arguments: &str| {
        json!({"role": "assistant", "content": null, "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": arguments}
        }]})
    };

    // One request that needs all of it: an effort the engine refuses, a
    // tool call without arguments, a schema without a name and a late
    // system message.
    let response = gateway
        .app
        .clone()
        .oneshot(post(
            CHAT,
            Some("test-token"),
            &json!({
                "model": ALPHA,
                "reasoning": {"effort": "high"},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"schema": {"type": "object"}}
                },
                "messages": [system(FIRST_PROMPT), user, call(""), tool, system(SECOND_PROMPT), user]
            }),
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let (body, _) = last_body(&alpha, CHAT).await;
    assert_eq!(
        body["messages"],
        json!([
            system(format!("{FIRST_PROMPT}\n\n{SECOND_PROMPT}")),
            user,
            call("{}"),
            tool,
            user
        ]),
        "{body}"
    );
    assert_eq!(body["reasoning_effort"], "xhigh", "{body}");
    assert_eq!(body["reasoning"]["effort"], "xhigh", "{body}");
    assert_eq!(
        body["response_format"]["json_schema"]["name"], "response_schema",
        "{body}"
    );

    // The policy judges the parts the caller sent. Merged first, this system
    // message would be a string and the request would be dispatched.
    let response = gateway
        .app
        .clone()
        .oneshot(post(
            CHAT,
            Some("test-token"),
            &json!({"model": ALPHA, "messages": [
                system(FIRST_PROMPT),
                user,
                system(json!([{"type": "text", "text": SECOND_PROMPT}]))
            ]}),
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let refusal = json_body(response).await;
    assert!(
        refusal["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("Content part type 'text'")),
        "{refusal}"
    );
    assert_eq!(requests_to(&alpha, CHAT).await.len(), 1);
}

/// An encrypted request is merged on its plaintext: two ciphertexts joined
/// by a blank line would be neither.
#[tokio::test]
async fn encrypted_system_messages_are_merged_after_they_are_decrypted() {
    let alpha = messages_backend().await;
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha.uri()], "merge_system_messages": true}
        ]}),
        &[],
        None,
    );
    let client = signing::SigningPair {
        ecdsa: signing::EcdsaContext::from_key_bytes(&[7; 32]).unwrap(),
        ed25519: signing::Ed25519Context::from_key_bytes(&[9; 32]).unwrap(),
    };
    // The client encrypts for the gateway's key.
    let for_gateway = encryption::EncryptionContext {
        algo: encryption::EncryptionAlgo::Ed25519,
        client_pub_key: hex::decode(&gateway.state.signing.ed25519.signing_public_key).unwrap(),
        version: 1,
        encrypt_all_fields: false,
    };
    let encrypted = |text: &str| encryption::encrypt_string(text, &for_gateway, &client).unwrap();
    let body = json!({"model": ALPHA, "messages": [
        system(encrypted(FIRST_PROMPT)),
        {"role": "user", "content": encrypted("hello")},
        system(encrypted(SECOND_PROMPT))
    ]});
    let request = Request::builder()
        .method("POST")
        .uri(CHAT)
        .header("content-type", "application/json")
        .header("authorization", "Bearer test-token")
        .header("x-signing-algo", "ed25519")
        .header("x-client-pub-key", &client.ed25519.signing_public_key)
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();
    let response = gateway.app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let (sent, _) = last_body(&alpha, CHAT).await;
    assert_eq!(
        sent["messages"],
        json!([
            system(format!("{FIRST_PROMPT}\n\n{SECOND_PROMPT}")),
            {"role": "user", "content": "hello"}
        ]),
        "{sent}"
    );
}

#[tokio::test]
async fn a_single_model_process_sends_system_messages_as_before_and_has_no_merge_series() {
    let cloud = cloud_api("sk-live-customer").await;
    let cloud_url = cloud.uri();
    // A gateway lane (a backend token), and a proxy as it runs in a CVM.
    let lane = vec![
        ("VLLM_BACKEND_TOKEN", "backend-secret"),
        ("CLOUD_API_URL", cloud_url.as_str()),
        ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
    ];
    for (env, is_lane) in [(lane, true), (vec![], false)] {
        let backend = messages_backend().await;
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let backend_url = backend.uri();
        let mut vars = vec![
            ("MODEL_NAME", ALPHA),
            ("VLLM_BACKEND_URLS", backend_url.as_str()),
            // No variable switches it on: these are not read.
            ("VLLM_PROXY_MERGE_SYSTEM_MESSAGES", "1"),
            ("MERGE_SYSTEM_MESSAGES", "true"),
        ];
        vars.extend(env);
        let gateway = start_single(&vars, Some(handle.clone()));
        assert!(gateway.state.models.is_none());
        assert!(!gateway.state.config.single_model().merge_system_messages);

        // The shapes a list model can have merged reach the engine as sent.
        for said in ["hello", STREAMED] {
            let user = json!({"role": "user", "content": said});
            for sent in &refused_shapes(&user) {
                let (body, _) = sent_messages(&gateway, &backend, CHAT, ALPHA, sent).await;
                assert_eq!(&body["messages"], sent, "lane: {is_lane}");
            }
        }

        let rendered = handle.render();
        assert!(
            !rendered.contains("system_messages_merged"),
            "lane: {is_lane}: {rendered}"
        );
        assert!(
            !rendered.contains("model=\""),
            "lane: {is_lane}: {rendered}"
        );
    }
}

#[tokio::test]
async fn a_tier_is_strict_for_the_model_that_says_so_on_both_routes() {
    // alpha isolates its tiers, beta does not, gamma leaves it to the
    // process — once with the variable unset and once with it set, so each
    // model's own word is on the other side of the default at least once.
    for process_default in [false, true] {
        let bases = [
            MockServer::start().await,
            MockServer::start().await,
            MockServer::start().await,
        ];
        let strict = [true, false, process_default];
        for (base, strict) in bases.iter().zip(strict) {
            for route in ROUTES {
                mount_completions(base, route, u64::from(!strict)).await;
            }
        }
        let tier = |extra: Value| {
            let mut tier = json!({
                "backend_urls": [unreachable_backend_url()],
                "above_tokens": 1000
            });
            tier.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            tier
        };
        let gateway = start_list(
            &json!({"models": [
                {"id": ALPHA, "backend_urls": [bases[0].uri()],
                 "long_context": tier(json!({"strict": true}))},
                {"id": BETA, "backend_urls": [bases[1].uri()],
                 "long_context": tier(json!({"strict": false}))},
                {"id": GAMMA, "backend_urls": [bases[2].uri()], "long_context": tier(json!({}))}
            ]}),
            &[(
                "VLLM_BACKEND_TIER_STRICT",
                if process_default { "1" } else { "" },
            )],
            None,
        );
        // Every model's long-context tier is down, and its pool knows.
        for id in [ALPHA, BETA, GAMMA] {
            gateway.model(id).backend_pool.backends()[1]
                .healthy
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
        for route in ROUTES {
            for (id, strict) in [ALPHA, BETA, GAMMA].into_iter().zip(strict) {
                // An oversized prompt belongs on the tier that is down.
                let request = sized(route, "test-token", id, 4_000);
                let response = gateway.app.clone().oneshot(request).await.unwrap();
                let context = format!("{route} {id} default={process_default}");
                if strict {
                    // Refused rather than put in front of the short requests.
                    assert_eq!(
                        response.status(),
                        StatusCode::SERVICE_UNAVAILABLE,
                        "{context}"
                    );
                    let body = json_body(response).await;
                    assert_eq!(body["error"]["type"], "tier_unavailable", "{context}");
                } else {
                    // Served by the base hosts instead.
                    assert_eq!(response.status(), StatusCode::OK, "{context}");
                }
            }
        }
        for base in &bases {
            base.verify().await;
        }
    }
}

/// Turn `turn` of one append-only conversation with `model`.
fn conversation(model: &str, turn: usize) -> Request<Body> {
    let mut messages = vec![
        json!({"role": "system", "content": "be brief"}),
        json!({"role": "user", "content": "start"}),
    ];
    for i in 0..turn {
        messages.push(json!({"role": "assistant", "content": "ok"}));
        messages.push(json!({"role": "user", "content": format!("more {i}")}));
    }
    post(
        routes::ROUTE_CHAT_COMPLETIONS,
        Some("test-token"),
        &json!({"model": model, "messages": messages}),
    )
}

#[tokio::test]
async fn a_conversation_stays_on_its_backend_within_its_own_model() {
    let alpha = [MockServer::start().await, MockServer::start().await];
    let beta = [MockServer::start().await, MockServer::start().await];
    mount_completions(&alpha[0], routes::ROUTE_CHAT_COMPLETIONS, 0).await;
    mount_completions(&alpha[1], routes::ROUTE_CHAT_COMPLETIONS, 2).await;
    mount_completions(&beta[0], routes::ROUTE_CHAT_COMPLETIONS, 1).await;
    mount_completions(&beta[1], routes::ROUTE_CHAT_COMPLETIONS, 0).await;
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha[0].uri(), alpha[1].uri()]},
            {"id": BETA, "backend_urls": [beta[0].uri(), beta[1].uri()]}
        ]}),
        &[("VLLM_BACKEND_CONVERSATION_AFFINITY", "1")],
        None,
    );

    // The first turn finds alpha's first backend busy and starts on the second.
    let busy =
        backend_pool::BackendGuard::new(gateway.model(ALPHA).backend_pool.backends()[0].clone());
    let response = gateway
        .app
        .clone()
        .oneshot(conversation(ALPHA, 0))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    drop(busy);
    // Both are idle now, and least-connections alone would take the first.
    // The conversation is pinned where its prefix is cached: the second.
    let response = gateway
        .app
        .clone()
        .oneshot(conversation(ALPHA, 1))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    // The same conversation with beta is beta's own: nothing pins it, and it
    // goes to beta's first backend, not to "backend 1" as alpha's does.
    let response = gateway
        .app
        .clone()
        .oneshot(conversation(BETA, 1))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    for backend in alpha.iter().chain(&beta) {
        backend.verify().await;
    }
}

fn engine_metrics(running: u32, queued: u32) -> String {
    format!(
        "sglang:num_running_reqs{{model_name=\"m\"}} {running}.0\nsglang:num_queue_reqs{{model_name=\"m\"}} {queued}.0\n"
    )
}

#[tokio::test]
async fn every_model_gets_a_health_checker_and_an_engine_poller_that_carry_no_bearer() {
    // alpha's one backend fails its first health probe and passes the next.
    let alpha = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(500))
        .up_to_n_times(1)
        .mount(&alpha)
        .await;
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&alpha)
        .await;
    let alpha_engine = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/metrics"))
        .respond_with(ResponseTemplate::new(200).set_body_string(engine_metrics(3, 2)))
        .mount(&alpha_engine)
        .await;
    let beta = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&beta)
        .await;
    let cloud = cloud_api("sk-live-customer").await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let gateway = start_list(
        &json!({"models": [
            {
                "id": ALPHA,
                "backend_urls": [alpha.uri()],
                "backend_probe_urls": [alpha_engine.uri()],
                "backend_token_env": "VLLM_BACKEND_TOKEN_ALPHA",
                "backend_priority": -1
            },
            {"id": BETA, "backend_urls": [beta.uri()]}
        ]}),
        &[
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
            ("VLLM_BACKEND_TOKEN_ALPHA", "alpha-secret"),
            ("HEALTH_CHECK_INTERVAL_SECS", "1"),
            ("HEALTH_CHECK_MAX_FAILURES", "1"),
            ("VLLM_BACKEND_PROBE_INTERVAL_SECS", "1"),
        ],
        Some(handle.clone()),
    );
    let (alpha_model, beta_model) = (gateway.model(ALPHA), gateway.model(BETA));

    // The poller: alpha's engine view arrives; beta, without probes, has none.
    eventually(5, "alpha's engine sample", || {
        alpha_model.admission.engine(0) == Some((3, 2))
    })
    .await;
    assert_eq!(beta_model.admission.engine(0), None);

    // The checker, for a pool of one backend too: alpha's host is taken out
    // on its failed probe and comes back on the next one.
    assert_eq!(alpha_model.backend_pool.healthy_count(), 1);
    eventually(5, "alpha's backend to be marked down", || {
        alpha_model.backend_pool.healthy_count() == 0
    })
    .await;
    assert_eq!(beta_model.backend_pool.healthy_count(), 1);
    eventually(5, "alpha's backend to come back", || {
        alpha_model.backend_pool.healthy_count() == 1
    })
    .await;

    // Both ran on the general client: neither probe carries alpha's bearer
    // or its priority.
    let health_probes = requests_to(&alpha, "/health").await;
    let engine_probes = requests_to(&alpha_engine, "/v1/metrics").await;
    assert!(health_probes.len() >= 2, "{}", health_probes.len());
    assert!(!engine_probes.is_empty());
    for probe in health_probes.iter().chain(&engine_probes) {
        assert_eq!(bearer_of(probe), None);
        assert!(probe.headers.get(priority::PRIORITY_HEADER).is_none());
    }
    assert!(!requests_to(&beta, "/health").await.is_empty());

    let rendered = handle.render();
    for expected in [
        "backend_engine_running{backend=\"0\",model=\"example/alpha\"} 3",
        "backend_engine_queued{backend=\"0\",model=\"example/alpha\"} 2",
        "backend_pool_size{model=\"example/alpha\"} 1",
        "backend_pool_healthy{model=\"example/alpha\"} 1",
        "backend_pool_size{model=\"example/beta\"} 1",
        "backend_pool_healthy{model=\"example/beta\"} 1",
    ] {
        assert!(rendered.contains(expected), "{expected}: {rendered}");
    }
    assert!(!rendered.contains("model=\"example/beta\",backend_engine"));
    assert!(!rendered.contains("backend_engine_running{backend=\"0\",model=\"example/beta\"}"));
}

// ---------------------------------------------------------------------------
// /v1/models
// ---------------------------------------------------------------------------

#[tokio::test]
async fn the_models_document_lists_every_configured_model_with_its_own_capacity_and_discount() {
    let backend = MockServer::start().await;
    expect_untouched(&backend).await;
    let source = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [
                {"id": "example/unrelated", "name": "Unrelated"},
                {"id": BETA, "name": "Beta", "discount_to_user": 0.9},
                {"id": ALPHA, "name": "Alpha", "pricing": {"prompt": "0.00000015"},
                 "openrouter": {"slug": "example/alpha"}}
            ]
        })))
        .expect(1)
        .mount(&source)
        .await;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let gateway = start_list(
        &json!({"models": [
            {
                "id": ALPHA,
                "backend_urls": [format!("{}/a", backend.uri())],
                "admission_max_inflight": 48,
                "capacity_requests_per_minute": 150,
                "discount_to_user": 0.3
            },
            {"id": BETA, "backend_urls": [format!("{}/b", backend.uri())], "admission_max_inflight": 16},
            // Configured here, but not in the catalog.
            {"id": GAMMA, "backend_urls": [format!("{}/c", backend.uri())]}
        ]}),
        &[(
            "VLLM_PROXY_MODELS_DOCUMENT_URL",
            &format!("{}/v1/models", source.uri()),
        )],
        Some(handle.clone()),
    );
    let response = gateway
        .app
        .clone()
        .oneshot(get(routes::ROUTE_V1_MODELS))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let document = json_body(response).await;
    assert_eq!(document["object"], "list");
    // The source's entries for the configured models, in the source's order.
    let data = document["data"].as_array().unwrap();
    assert_eq!(data.len(), 2, "{document}");
    assert_eq!(data[0]["id"], BETA);
    assert_eq!(data[0]["name"], "Beta");
    assert_eq!(
        data[0]["capacity"],
        json!([{"type": "concurrency", "unit": "request", "value": 16}])
    );
    // No discount configured for beta: the one in the source is not this
    // lane's, and is dropped.
    assert!(data[0].get("discount_to_user").is_none(), "{document}");
    assert_eq!(data[1]["id"], ALPHA);
    assert_eq!(data[1]["pricing"]["prompt"], "0.00000015");
    assert_eq!(data[1]["openrouter"]["slug"], "example/alpha");
    assert_eq!(
        data[1]["capacity"],
        json!([
            {"type": "concurrency", "unit": "request", "value": 48},
            {"type": "request", "unit": "request", "per": "minute", "value": 150}
        ])
    );
    assert_eq!(data[1]["discount_to_user"].as_f64(), Some(0.3));

    // The model the source does not list is left out, and counted.
    let rendered = handle.render();
    assert!(
        rendered.contains("models_document_missing_models_total{model=\"example/gamma\"} 1"),
        "{rendered}"
    );
    assert!(!rendered.contains("models_document_missing_models_total{model=\"example/alpha\"}"));
    source.verify().await;
    backend.verify().await;
}

#[tokio::test]
async fn a_listed_model_is_published_with_its_own_capacity_and_never_served() {
    const DECIDER: &str = "example/decider";
    const ABSENT: &str = "example/absent";
    let backend = MockServer::start().await;
    expect_untouched(&backend).await;
    let source = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [
                {"id": DECIDER, "name": "Decider", "output_modalities": ["decisions"],
                 "discount_to_user": 0.9},
                {"id": "example/unrelated", "name": "Unrelated"},
                {"id": ALPHA, "name": "Alpha"}
            ]
        })))
        .expect(1)
        .mount(&source)
        .await;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let gateway = start_list(
        &json!({
            "models": [
                {"id": ALPHA, "backend_urls": [backend.uri()], "admission_max_inflight": 48}
            ],
            "listed_models": [
                {
                    "id": DECIDER,
                    "capacity_concurrency": 64,
                    "capacity_requests_per_minute": 600,
                    "discount_to_user": 0.2
                },
                // Listed here, but not in the catalog.
                {"id": ABSENT}
            ]
        }),
        &[(
            "VLLM_PROXY_MODELS_DOCUMENT_URL",
            &format!("{}/v1/models", source.uri()),
        )],
        Some(handle.clone()),
    );
    let models = gateway.state.models.as_ref().expect("list mode");
    assert_eq!(models.len(), 1, "a listed model is not a served one");
    assert!(models.get(DECIDER).is_none());

    let response = gateway
        .app
        .clone()
        .oneshot(get(routes::ROUTE_V1_MODELS))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let document = json_body(response).await;
    let data = document["data"].as_array().unwrap();
    assert_eq!(data.len(), 2, "{document}");
    // The source's entry as it is, completed with the listed model's own
    // capacity and discount (the source's discount is not this lane's).
    assert_eq!(data[0]["id"], DECIDER);
    assert_eq!(data[0]["output_modalities"], json!(["decisions"]));
    assert_eq!(
        data[0]["capacity"],
        json!([
            {"type": "concurrency", "unit": "request", "value": 64},
            {"type": "request", "unit": "request", "per": "minute", "value": 600}
        ])
    );
    assert_eq!(data[0]["discount_to_user"].as_f64(), Some(0.2));
    assert_eq!(data[1]["id"], ALPHA);
    assert_eq!(
        data[1]["capacity"],
        json!([{"type": "concurrency", "unit": "request", "value": 48}])
    );

    // The listed model the source does not list is left out and counted, as
    // a served one is.
    let rendered = handle.render();
    assert!(
        rendered.contains("models_document_missing_models_total{model=\"example/absent\"} 1"),
        "{rendered}"
    );
    assert!(!rendered.contains("models_document_missing_models_total{model=\"example/decider\"}"));

    // Nothing is served for it: a request naming it is the 404 of any id the
    // process does not serve, and reaches no backend.
    for route in ROUTES {
        let request = post(route, Some("test-token"), &body_for(Some(json!(DECIDER))));
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_model_not_found(response).await;
    }
    source.verify().await;
    backend.verify().await;
}

#[tokio::test]
async fn an_unreadable_models_document_is_a_502_and_never_an_engine_list() {
    let backend = MockServer::start().await;
    expect_untouched(&backend).await;
    let failing = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(503))
        .mount(&failing)
        .await;
    let not_a_list = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"models": []})))
        .mount(&not_a_list)
        .await;
    let list = json!({"models": [
        {"id": ALPHA, "backend_urls": [format!("{}/a", backend.uri())], "discount_to_user": 0.3},
        {"id": BETA, "backend_urls": [format!("{}/b", backend.uri())]}
    ]});
    for source in [failing.uri(), not_a_list.uri(), unreachable_backend_url()] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let gateway = start_list(
            &list,
            &[(
                "VLLM_PROXY_MODELS_DOCUMENT_URL",
                &format!("{source}/v1/models"),
            )],
            Some(handle.clone()),
        );
        let response = gateway
            .app
            .clone()
            .oneshot(get(routes::ROUTE_V1_MODELS))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY, "{source}");
        let body = json_body(response).await;
        assert_eq!(body["error"]["type"], "models_document_unavailable");
        assert!(body.get("data").is_none(), "{body}");
        assert!(
            handle
                .render()
                .contains("models_document_source_failures_total 1"),
            "{}",
            handle.render()
        );
    }
    // No engine was asked for its list in the source's place.
    backend.verify().await;
}

#[tokio::test]
async fn a_model_missing_from_the_document_is_logged_when_that_changes_and_counted_every_time() {
    let backend = MockServer::start().await;
    let source = MockServer::start().await;
    let document = |ids: &[&str]| {
        let data: Vec<Value> = ids.iter().map(|id| json!({"id": id})).collect();
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"object": "list", "data": data})),
            )
    };
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let logs = Logs::default();
    let _logs = logs.capture();
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [format!("{}/a", backend.uri())]},
            {"id": GAMMA, "backend_urls": [format!("{}/c", backend.uri())]}
        ]}),
        &[(
            "VLLM_PROXY_MODELS_DOCUMENT_URL",
            &format!("{}/v1/models", source.uri()),
        )],
        Some(handle.clone()),
    );
    let listed = || async {
        let response = gateway
            .app
            .clone()
            .oneshot(get(routes::ROUTE_V1_MODELS))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        json_body(response).await["data"].as_array().unwrap().len()
    };
    let lines = |message: &str| {
        logs.contents()
            .lines()
            .filter(|line| line.contains(message) && line.contains("model=example/gamma"))
            .count()
    };
    let missing = "Configured model is not in the models document";
    let back = "Configured model is in the models document again";
    let counted = |count: u32| {
        format!("models_document_missing_models_total{{model=\"example/gamma\"}} {count}")
    };

    // The route is polled: gamma is counted on every read it is missing
    // from, and logged once.
    document(&[ALPHA]).mount(&source).await;
    for _ in 0..3 {
        assert_eq!(listed().await, 1);
    }
    assert_eq!((lines(missing), lines(back)), (1, 0), "{}", logs.contents());
    assert!(handle.render().contains(&counted(3)), "{}", handle.render());

    // Back in the document: said once, and no longer counted.
    source.reset().await;
    document(&[ALPHA, GAMMA]).mount(&source).await;
    for _ in 0..2 {
        assert_eq!(listed().await, 2);
    }
    assert_eq!((lines(missing), lines(back)), (1, 1), "{}", logs.contents());
    assert!(handle.render().contains(&counted(3)), "{}", handle.render());

    // Gone again: a new change, a new line.
    source.reset().await;
    document(&[ALPHA]).mount(&source).await;
    for _ in 0..2 {
        assert_eq!(listed().await, 1);
    }
    assert_eq!((lines(missing), lines(back)), (2, 1), "{}", logs.contents());
    assert!(handle.render().contains(&counted(5)), "{}", handle.render());
    // alpha was there throughout: never a line about it.
    assert!(!logs
        .contents()
        .lines()
        .any(|line| line.contains("models document") && line.contains("model=example/alpha")));
    assert!(!handle
        .render()
        .contains("models_document_missing_models_total{model=\"example/alpha\"}"));
}

// ---------------------------------------------------------------------------
// /healthz
// ---------------------------------------------------------------------------

#[tokio::test]
async fn healthz_is_ok_while_one_model_is_and_names_the_models_to_the_operator_only() {
    let alpha = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/healthz"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&alpha)
        .await;
    let gamma = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/healthz"))
        .respond_with(ResponseTemplate::new(503))
        .mount(&gamma)
        .await;
    let cloud = cloud_api("sk-live-customer").await;
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha.uri()]},
            {"id": BETA, "backend_urls": [unreachable_backend_url()]},
            {"id": GAMMA, "backend_urls": [gamma.uri()]}
        ]}),
        &[
            ("VLLM_BACKEND_HEALTH_PATH", "/healthz"),
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
        ],
        None,
    );
    let healthz = |bearer: Option<&'static str>| {
        let request = match bearer {
            Some(bearer) => get_as(routes::ROUTE_HEALTHZ, bearer),
            None => get(routes::ROUTE_HEALTHZ),
        };
        let app = gateway.app.clone();
        async move {
            let response = app.oneshot(request).await.unwrap();
            (response.status(), text_body(response).await)
        }
    };
    let json = |body: &str| serde_json::from_str::<Value>(body).unwrap();

    // Two of three models are down; the process still serves the third.
    // The operator, who holds the gateway's own token, sees each model.
    let (status, body) = healthz(Some("test-token")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        json(&body),
        json!({
            "status": "ok",
            "checks": {"dstack": "skipped", "backend": "ok"},
            "models": [
                {"id": ALPHA, "backend": "ok"},
                {"id": BETA, "backend": "unreachable"},
                {"id": GAMMA, "backend": "http_5xx"}
            ]
        })
    );
    // Anyone else gets the same verdict and no model: the ids are not for
    // unauthenticated callers, and a customer key is not the operator.
    for bearer in [None, Some("sk-live-customer"), Some("not-the-token")] {
        let (status, body) = healthz(bearer).await;
        assert_eq!(status, StatusCode::OK, "{bearer:?}");
        assert_eq!(
            json(&body),
            json!({"status": "ok", "checks": {"dstack": "skipped", "backend": "ok"}}),
            "{bearer:?}"
        );
        for id in [ALPHA, BETA, GAMMA, "models"] {
            assert!(!body.contains(id), "{bearer:?}: {body}");
        }
    }

    // Once a model's pool knows it has no healthy backend, it is reported
    // without being probed again.
    let before = requests_to(&gamma, "/healthz").await.len();
    for backend in gateway.model(GAMMA).backend_pool.backends() {
        backend
            .healthy
            .store(false, std::sync::atomic::Ordering::Relaxed);
    }
    let (status, body) = healthz(Some("test-token")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        json(&body)["models"][2],
        json!({"id": GAMMA, "backend": "unhealthy"})
    );
    assert_eq!(requests_to(&gamma, "/healthz").await.len(), before);

    // No model left: the process is down, for everyone.
    alpha.reset().await;
    Mock::given(method("GET"))
        .and(path("/healthz"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&alpha)
        .await;
    let (status, body) = healthz(None).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        json(&body),
        json!({"status": "unhealthy", "checks": {"dstack": "skipped", "backend": "unhealthy"}})
    );
    let (status, body) = healthz(Some("test-token")).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        json(&body),
        json!({
            "status": "unhealthy",
            "checks": {"dstack": "skipped", "backend": "unhealthy"},
            "models": [
                {"id": ALPHA, "backend": "http_5xx"},
                {"id": BETA, "backend": "unreachable"},
                {"id": GAMMA, "backend": "unhealthy"}
            ]
        })
    );
}

// ---------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------

#[tokio::test]
async fn list_mode_serves_only_the_routes_defined_for_several_models() {
    let backend = MockServer::start().await;
    expect_untouched(&backend).await;
    let gateway = start_list(
        &json!({"models": [{"id": ALPHA, "backend_urls": [backend.uri()]}]}),
        &[],
        None,
    );
    for route in [routes::ROUTE_VERSION, routes::ROUTE_METRICS] {
        let response = gateway.app.clone().oneshot(get(route)).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{route}");
    }
    // Everything that assumes the one model of a single-model process is the
    // same 404 as an undeclared route, before authentication.
    for route in [
        routes::ROUTE_ROOT,
        routes::ROUTE_V1_METRICS,
        routes::ROUTE_ATTESTATION_REPORT,
        "/v1/signature/chatcmpl-1",
        routes::ROUTE_OHTTP_CONFIG,
        routes::ROUTE_OHTTP_WELL_KNOWN,
    ] {
        let response = gateway.app.clone().oneshot(get(route)).await.unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{route}");
        let body = json_body(response).await;
        assert_eq!(body["error"]["message"], "Endpoint not found", "{route}");
    }
    for route in [
        routes::ROUTE_TOKENIZE,
        routes::ROUTE_EMBEDDINGS,
        routes::ROUTE_RERANK,
        routes::ROUTE_SCORE,
        routes::ROUTE_PRIVACY_CLASSIFY,
        routes::ROUTE_IMAGES_GENERATIONS,
        routes::ROUTE_IMAGES_EDITS,
        routes::ROUTE_AUDIO_TRANSCRIPTIONS,
        routes::ROUTE_INTERNAL_GPU_EVIDENCE,
        routes::ROUTE_OHTTP_RELAY,
        // Served only with a `decide_batch` backend.
        routes::ROUTE_DECIDE_BATCH,
    ] {
        for bearer in [None, Some("test-token")] {
            let request = post(route, bearer, &body_for(Some(json!(ALPHA))));
            let response = gateway.app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::NOT_FOUND, "{route}");
            let body = json_body(response).await;
            assert_eq!(body["error"]["message"], "Endpoint not found", "{route}");
        }
    }
    backend.verify().await;
}

// ---------------------------------------------------------------------------
// Decision batches
// ---------------------------------------------------------------------------

const DECIDER: &str = "example/decider";
const DECIDE: &str = routes::ROUTE_DECIDE_BATCH;
const CUSTOMER: &str = "sk-live-customer";

/// A list whose `/decide/batch` goes to `backend`, with room for
/// `concurrency` batches at once.
fn decision_list(backend: &str, concurrency: u32) -> Value {
    json!({
        "models": [{"id": ALPHA, "backend_urls": [unreachable_backend_url()]}],
        "listed_models": [{
            "id": DECIDER,
            "capacity_concurrency": concurrency,
            "discount_to_user": 0.25,
            "decide_batch": {
                "backend_url": backend,
                "backend_token_env": "VLLM_BACKEND_TOKEN_DECIDER"
            }
        }]
    })
}

fn start_decision_gateway(
    list: &Value,
    cloud: &MockServer,
    env: &[(&str, &str)],
    metrics: Option<PrometheusHandle>,
) -> Gateway {
    let cloud = cloud.uri();
    let mut vars = vec![
        ("CLOUD_API_URL", cloud.as_str()),
        ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
        ("VLLM_BACKEND_TOKEN_DECIDER", "decider-secret"),
        // A served model's default, which must not reach the decision model.
        ("VLLM_PROXY_DISCOUNT_TO_USER", "0.15"),
    ];
    vars.extend_from_slice(env);
    start_list(list, &vars, metrics)
}

fn decision_gateway(backend: &str, cloud: &MockServer, concurrency: u32) -> Gateway {
    start_decision_gateway(&decision_list(backend, concurrency), cloud, &[], None)
}

/// A body whose bytes a re-serialized one would not keep.
const BATCH: &str = r#"{ "b" : [ "caf\u00e9", 1.0 ],"a":{ } }"#;

/// An answer to one question, formatted as no serializer here would.
fn answer(ok: bool, usage: &str) -> String {
    format!(
        r#"{{ "results":[ {{"answers":[ {{"ok":{ok},"result":null}} ]}} ],  "meta":{{"model":"backend-name","usage":{usage}}} }}"#
    )
}

const USAGE: &str = r#"{"billed_input_tokens":130,"input_tokens":120,"output_tokens":15}"#;

fn decide(bearer: Option<&str>, body: impl Into<Body>) -> Request<Body> {
    let mut request = Request::builder().method("POST").uri(DECIDE);
    if let Some(bearer) = bearer {
        request = request.header("authorization", format!("Bearer {bearer}"));
    }
    request.body(body.into()).unwrap()
}

async fn send_batch(gateway: &Gateway) -> axum::response::Response {
    let request = decide(Some(CUSTOMER), BATCH);
    gateway.app.clone().oneshot(request).await.unwrap()
}

fn json_answer(status: u16, body: String) -> ResponseTemplate {
    ResponseTemplate::new(status).set_body_raw(body, "application/json")
}

/// A decision backend that answers every request with `response`.
async fn decision_backend(response: ResponseTemplate) -> MockServer {
    let backend = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(DECIDE))
        .respond_with(response)
        .mount(&backend)
        .await;
    backend
}

/// What a backend does with a request: wait, write these bytes as they are,
/// and close the connection, or leave it open and silent (`hold`).
#[derive(Clone)]
struct Scripted {
    wait: Duration,
    bytes: String,
    hold: bool,
}

/// A backend that reads each whole request and does what `script` says for
/// it, and the number of requests it has read.
async fn scripted_backend(
    script: impl Fn(&str) -> Scripted + Clone + Send + 'static,
) -> (String, Arc<std::sync::atomic::AtomicUsize>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let read = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = read.clone();
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let (script, counted) = (script.clone(), counted.clone());
            tokio::spawn(async move {
                let mut request = Vec::new();
                while !is_whole(&request) {
                    if socket.read_buf(&mut request).await.unwrap_or(0) == 0 {
                        return;
                    }
                }
                counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let answer = script(&String::from_utf8_lossy(&request));
                tokio::time::sleep(answer.wait).await;
                let _ = socket.write_all(answer.bytes.as_bytes()).await;
                if answer.hold {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                }
                let _ = socket.shutdown().await;
            });
        }
    });
    (format!("http://{address}"), read)
}

/// Whether `request` has its head and the body its `content-length` says.
fn is_whole(request: &[u8]) -> bool {
    let text = String::from_utf8_lossy(request);
    let Some((head, body)) = text.split_once("\r\n\r\n") else {
        return false;
    };
    let length = head
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .map_or(0, |(_, value)| value.trim().parse().unwrap());
    body.len() >= length
}

/// A backend that answers each request with `response`.
async fn raw_backend(response: &'static str, hold: bool) -> String {
    let answer = Scripted {
        wait: Duration::ZERO,
        bytes: response.to_string(),
        hold,
    };
    scripted_backend(move |_| answer.clone()).await.0
}

/// No report is posted. Reports leave off the request path, so give a wrong
/// one time to arrive.
async fn assert_nothing_billed(cloud: &MockServer) {
    tokio::time::sleep(Duration::from_millis(200)).await;
    let reports = requests_to(cloud, "/v1/internal/usage").await;
    assert!(reports.is_empty(), "{} usage reports", reports.len());
}

fn header_of(response: &axum::response::Response, name: &str) -> Option<String> {
    let value = response.headers().get(name)?;
    Some(value.to_str().unwrap().to_string())
}

#[tokio::test]
async fn a_decision_batch_passes_through_unchanged_and_is_billed_as_the_bound_model() {
    let cloud = cloud_api(CUSTOMER).await;
    let sent_back = answer(true, USAGE);
    let backend = decision_backend(
        json_answer(200, sent_back.clone()).insert_header("x-answer-id", "theirs"),
    )
    .await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let gateway = start_decision_gateway(
        &decision_list(&backend.uri(), 4),
        &cloud,
        &[],
        Some(handle.clone()),
    );

    // Two requests with the same caller id and every kind of caller header.
    let callers_id = "6f1c1f0e-5d3c-4b7e-9d58-0f7f6d1c2b3a";
    let mut inference_ids = BTreeSet::new();
    for _ in 0..2 {
        let mut request = decide(Some(CUSTOMER), BATCH);
        for (name, value) in [
            ("x-request-id", callers_id),
            ("content-type", "text/plain"),
            ("accept", "text/html"),
            ("user-agent", "caller/1.0"),
            ("cookie", "a=b"),
            ("forwarded", "for=192.0.2.1"),
            (
                "traceparent",
                "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
            ),
            ("x-api-key", "callers-key"),
            ("x-forwarded-for", "192.0.2.1"),
            ("x-org-id", "callers-org"),
            ("x-workspace-id", "callers-workspace"),
            ("x-anything", "else"),
        ] {
            request.headers_mut().insert(name, value.parse().unwrap());
        }
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            header_of(&response, "content-type").as_deref(),
            Some("application/json")
        );
        assert_eq!(header_of(&response, "x-answer-id"), None);
        inference_ids.extend(header_of(&response, "inference-id"));
        assert_eq!(text_body(response).await, sent_back);
    }

    let sent = requests_to(&backend, DECIDE).await;
    let reports = usage_reports(&cloud, 2).await;
    assert_eq!((sent.len(), reports.len()), (2, 2));
    let mut upstream_ids = BTreeSet::new();
    for request in &sent {
        assert_eq!(request.body, BATCH.as_bytes(), "the body is not rewritten");
        // Exactly these headers, with the gateway's own values.
        let names: BTreeSet<&str> = request.headers.keys().map(|name| name.as_str()).collect();
        assert_eq!(
            names,
            BTreeSet::from([
                "accept",
                "authorization",
                "content-length",
                "content-type",
                "host",
                "x-request-id"
            ])
        );
        assert_eq!(bearer_of(request).as_deref(), Some("Bearer decider-secret"));
        assert_eq!(request.headers["content-type"], "application/json");
        assert_eq!(request.headers["accept"], "*/*");
        let id = request.headers["x-request-id"].to_str().unwrap();
        uuid::Uuid::parse_str(id).expect("the server's own id");
        upstream_ids.insert(id.to_string());
    }
    // The ids billed are the ones the backend was given, one for each
    // request, and `inference-id` is the one cloud-api derives from each.
    assert_eq!(upstream_ids.len(), 2, "one id for each request");
    assert!(!upstream_ids.contains(callers_id));
    let billed_ids: BTreeSet<String> = reports
        .iter()
        .map(|report| report["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(billed_ids, upstream_ids);
    let namespace = uuid::Uuid::from_u128(0x1966acaf_9f95_5dab_b8f0_03a51c091314);
    let derived: BTreeSet<String> = upstream_ids
        .iter()
        .map(|id| uuid::Uuid::new_v5(&namespace, id.as_bytes()).to_string())
        .collect();
    assert_eq!(inference_ids, derived);
    for report in &reports {
        assert_eq!(report["type"], "chat_completion");
        assert_eq!(report["model"], DECIDER, "not the backend's name for it");
        assert_eq!(report["input_tokens"], 130, "the billed count");
        assert_eq!(report["output_tokens"], 15);
        assert_eq!(report["discount_to_user"].as_f64(), Some(0.25));
        assert_eq!(report["organization_id"], "org");
        assert_eq!(report["workspace_id"], "ws");
        assert_eq!(report["api_key_id"], "k");
    }
    let metrics = handle.render();
    assert_eq!(
        samples(&metrics, MODEL_REQUESTS),
        BTreeSet::from([responses(DECIDE, 200, DECIDER, 2)])
    );
    let completed: Vec<&str> = metrics
        .lines()
        .filter(|line| line.starts_with("inference_proxy_completed_requests_total{"))
        .collect();
    assert_eq!(completed.len(), 1, "{completed:?}");
    assert!(
        completed[0].contains("mode=\"decide_batch\"")
            && completed[0].contains("model=\"example/decider\"")
            && completed[0].ends_with(" 2"),
        "{completed:?}"
    );
}

/// Whatever the scheme, no redirect is followed, and the time a batch has is
/// the route's own unless the process's is shorter.
#[tokio::test]
async fn a_decision_backends_client_has_its_own_policy_and_time() {
    let cloud = cloud_api(CUSTOMER).await;
    for backend in ["https://decider.example", "http://127.0.0.1:8010"] {
        for (process_timeout, expected) in [("3600", 120), ("90", 90)] {
            let gateway = start_decision_gateway(
                &decision_list(backend, 1),
                &cloud,
                &[("VLLM_PROXY_TIMEOUT_SECS", process_timeout)],
                None,
            );
            let models = gateway.state.models.as_ref().unwrap();
            let decide_batch = models.decide_batch().unwrap();
            assert_eq!(decide_batch.timeout, Duration::from_secs(expected));
            // What a client does with a redirect from an https server is only
            // shown by its `Debug` text, without a TLS server to test it on.
            let client = format!("{:?}", decide_batch.client);
            assert!(
                client.contains("redirect_policy") && client.contains("Policy(None)"),
                "{backend}: {client}"
            );
        }
    }
}

#[tokio::test]
async fn a_decision_model_without_a_discount_is_billed_at_list_price() {
    let cloud = cloud_api(CUSTOMER).await;
    let backend = decision_backend(json_answer(200, answer(true, USAGE))).await;
    let mut list = decision_list(&backend.uri(), 4);
    let entry = list["listed_models"][0].as_object_mut().unwrap();
    entry.remove("discount_to_user");
    // The process-level default is for the served models.
    let gateway = start_decision_gateway(&list, &cloud, &[], None);
    assert_eq!(send_batch(&gateway).await.status(), StatusCode::OK);
    let reports = usage_reports(&cloud, 1).await;
    assert!(reports[0].get("discount_to_user").is_none(), "{reports:?}");
}

#[tokio::test]
async fn a_batch_that_answered_nothing_is_returned_and_not_billed() {
    let cloud = cloud_api(CUSTOMER).await;
    for usage in ["null", USAGE] {
        let sent_back = answer(false, usage);
        let backend = decision_backend(json_answer(200, sent_back.clone())).await;
        let response = send_batch(&decision_gateway(&backend.uri(), &cloud, 4)).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(header_of(&response, "inference-id"), None);
        assert_eq!(text_body(response).await, sent_back);
    }
    assert_nothing_billed(&cloud).await;
}

#[tokio::test]
async fn an_answer_that_cannot_be_billed_is_a_502_and_does_not_reach_the_caller() {
    let cloud = cloud_api(CUSTOMER).await;
    for response in [
        json_answer(200, answer(true, "null")),
        json_answer(200, answer(true, r#"{"billed_input_tokens":0}"#)),
        json_answer(200, r#"{"answers":"secret-answer"}"#.to_string()),
        ResponseTemplate::new(200).set_body_string("secret-answer"),
    ] {
        let backend = decision_backend(response).await;
        let gateway = decision_gateway(&backend.uri(), &cloud, 1);
        let response = send_batch(&gateway).await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        let body = text_body(response).await;
        assert!(!body.contains("secret-answer") && !body.contains("results"));
        let models = gateway.state.models.as_ref().unwrap();
        let in_flight = &models.decide_batch().unwrap().in_flight;
        assert_eq!(in_flight.available_permits(), 1, "its place is free again");
    }
    assert_nothing_billed(&cloud).await;
}

#[tokio::test]
async fn only_an_allowed_customer_key_reaches_the_decision_backend() {
    let cloud = cloud_api(CUSTOMER).await;
    let backend = MockServer::start().await;
    expect_untouched(&backend).await;
    let status = |gateway: &Gateway, bearer: Option<&str>| {
        let app = gateway.app.clone();
        let request = decide(bearer, BATCH);
        async move { app.oneshot(request).await.unwrap().status() }
    };
    let gateway = decision_gateway(&backend.uri(), &cloud, 4);
    for bearer in [
        None,
        Some("sk-live-unknown"),
        // The operator's config token.
        Some("test-token"),
        // The backend's own bearer is not a key here.
        Some("decider-secret"),
    ] {
        assert_eq!(
            status(&gateway, bearer).await,
            StatusCode::UNAUTHORIZED,
            "{bearer:?}"
        );
    }
    // A valid key of an organization this gateway does not serve.
    let gateway = start_decision_gateway(
        &decision_list(&backend.uri(), 4),
        &cloud,
        &[("VLLM_PROXY_ALLOWED_ORG_IDS", "another-org")],
        None,
    );
    assert_eq!(
        status(&gateway, Some(CUSTOMER)).await,
        StatusCode::FORBIDDEN
    );
    backend.verify().await;
    assert_nothing_billed(&cloud).await;
}

#[tokio::test]
async fn a_refused_request_passes_through_and_everything_else_is_the_gateways_answer() {
    let cloud = cloud_api(CUSTOMER).await;
    let detail = r#"{"detail":"backend-detail"}"#.to_string();
    let elsewhere = MockServer::start().await;
    expect_untouched(&elsewhere).await;
    // (backend status, status sent, its body is returned, `Retry-After` kept)
    for (status, expected, body_kept, retry_kept) in [
        (400, 400, true, false),
        (422, 422, true, false),
        // Only the status: the bodies are about the backend.
        (413, 413, false, false),
        (429, 429, false, true),
        (500, 500, false, true),
        (503, 503, false, true),
        // Between this gateway and the backend, not the caller's to act on.
        (401, 502, false, false),
        (402, 502, false, false),
        (403, 502, false, false),
        (404, 502, false, false),
        (405, 502, false, false),
        // Not followed: the target would be sent the batch.
        (302, 502, false, false),
        (307, 502, false, false),
        (308, 502, false, false),
    ] {
        let backend = decision_backend(
            json_answer(status, detail.clone())
                .insert_header("retry-after", "7")
                .insert_header("location", format!("{}{DECIDE}", elsewhere.uri())),
        )
        .await;
        let response = send_batch(&decision_gateway(&backend.uri(), &cloud, 4)).await;
        assert_eq!(response.status().as_u16(), expected, "{status}");
        assert_eq!(header_of(&response, "location"), None, "{status}");
        assert_eq!(
            header_of(&response, "retry-after").as_deref(),
            retry_kept.then_some("7"),
            "{status}"
        );
        let body = text_body(response).await;
        if body_kept {
            assert_eq!(body, detail, "{status}");
        } else {
            assert!(!body.contains("backend-detail"), "{status}: {body}");
            let body: Value = serde_json::from_str(&body).unwrap();
            let expected = match status {
                413 => "payload_too_large",
                429 => "overloaded",
                _ => "upstream_error",
            };
            assert_eq!(body["error"]["type"], expected, "{status}");
        }
        assert_eq!(requests_to(&backend, DECIDE).await.len(), 1, "{status}");
    }
    elsewhere.verify().await;

    // A success other than 200 is none, even with an answer that could be
    // billed.
    for status in [201, 202, 206] {
        let backend = decision_backend(json_answer(status, answer(true, USAGE))).await;
        let response = send_batch(&decision_gateway(&backend.uri(), &cloud, 4)).await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY, "{status}");
    }

    // A 429 always says when to come back, and an error page is not returned.
    let page = ResponseTemplate::new(429).set_body_raw("<html>backend-detail", "text/html");
    let backend = decision_backend(page).await;
    let response = send_batch(&decision_gateway(&backend.uri(), &cloud, 4)).await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(header_of(&response, "retry-after").as_deref(), Some("2"));
    let page = ResponseTemplate::new(400).set_body_raw("<html>backend-detail", "text/html");
    let backend = decision_backend(page).await;
    let response = send_batch(&decision_gateway(&backend.uri(), &cloud, 4)).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(!text_body(response).await.contains("backend-detail"));
    assert_nothing_billed(&cloud).await;
}

#[tokio::test]
async fn an_answer_that_is_missing_late_or_cut_short_keeps_what_its_status_says() {
    let cloud = cloud_api(CUSTOMER).await;
    let one_second = [("VLLM_PROXY_TIMEOUT_SECS", "1")];
    // (what the backend writes, it then stays silent, status, `Retry-After`)
    for (response, hold, expected, retry_after) in [
        // Nothing, or not HTTP.
        ("", false, 502, None),
        ("not http\r\n\r\n", false, 502, None),
        // A body shorter than it was said to be.
        (
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 99\r\n\r\n{",
            false,
            502,
            None,
        ),
        (
            "HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\ncontent-length: 99\r\n\r\n{",
            false,
            400,
            None,
        ),
        (
            "HTTP/1.1 429 Too Many Requests\r\nretry-after: 9\r\ncontent-length: 99\r\n\r\n{",
            false,
            429,
            Some("9"),
        ),
        (
            "HTTP/1.1 503 Service Unavailable\r\nretry-after: 9\r\ncontent-length: 99\r\n\r\n{",
            false,
            503,
            Some("9"),
        ),
        // Out of time, before and after the head of the answer.
        ("", true, 504, None),
        (
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 99\r\n\r\n{",
            true,
            504,
            None,
        ),
        (
            "HTTP/1.1 429 Too Many Requests\r\nretry-after: 9\r\ncontent-length: 99\r\n\r\n{",
            true,
            429,
            Some("9"),
        ),
    ] {
        let backend = raw_backend(response, hold).await;
        let list = decision_list(&backend, 1);
        let gateway = start_decision_gateway(&list, &cloud, &one_second, None);
        let sent = send_batch(&gateway).await;
        assert_eq!(sent.status().as_u16(), expected, "{response:?} {hold}");
        assert_eq!(
            header_of(&sent, "retry-after").as_deref(),
            retry_after,
            "{response:?} {hold}"
        );
        json_body(sent).await;
        // Whatever happened, the only place is free again.
        let decide_batch = gateway.state.models.as_ref().unwrap().decide_batch();
        assert_eq!(decide_batch.unwrap().in_flight.available_permits(), 1);
    }

    // Nothing listens.
    let gateway = decision_gateway(&unreachable_backend_url(), &cloud, 4);
    assert_eq!(send_batch(&gateway).await.status(), StatusCode::BAD_GATEWAY);
    assert_nothing_billed(&cloud).await;
}

#[tokio::test]
async fn a_decision_batch_the_gateway_cannot_take_is_refused_before_the_backend() {
    let cloud = cloud_api(CUSTOMER).await;
    let backend = MockServer::start().await;
    expect_untouched(&backend).await;
    let list = decision_list(&backend.uri(), 4);
    let gateway = start_decision_gateway(&list, &cloud, &[], None);
    let smaller = [("VLLM_PROXY_MAX_REQUEST_SIZE", "1000")];
    let smaller = start_decision_gateway(&list, &cloud, &smaller, None);
    for (gateway, limit) in [
        (&gateway, routes::decide::MAX_REQUEST_BYTES),
        // The process's own limit, where it is lower.
        (&smaller, 1000),
    ] {
        let request = decide(Some(CUSTOMER), vec![b' '; limit + 1]);
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE, "{limit}");
    }

    // A body that ends early is the caller's error, not a server error.
    let cut = futures_util::stream::iter([
        Ok(bytes::Bytes::from_static(b"{")),
        Err(std::io::Error::other("the caller left")),
    ]);
    let request = decide(Some(CUSTOMER), Body::from_stream(cut));
    let response = gateway.app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(!text_body(response).await.contains("left"));

    // A caller that expects an encrypted answer must not get a plain one.
    let mut request = decide(Some(CUSTOMER), BATCH);
    for (name, value) in [
        ("x-signing-algo", "ed25519".to_string()),
        ("x-client-pub-key", "aa".repeat(32)),
    ] {
        request.headers_mut().insert(name, value.parse().unwrap());
    }
    let response = gateway.app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    backend.verify().await;
    assert_nothing_billed(&cloud).await;
}

#[tokio::test]
async fn the_largest_bodies_pass_whole_and_a_larger_answer_is_refused() {
    // As documented.
    assert_eq!(routes::decide::MAX_REQUEST_BYTES, 8 * 1024 * 1024);
    assert_eq!(routes::decide::MAX_RESPONSE_BYTES, 32 * 1024 * 1024);
    let cloud = cloud_api(CUSTOMER).await;
    // Padded with white space, so each is an answer that could be billed.
    let padded = |bytes: usize| {
        let mut body = answer(true, USAGE);
        body.push_str(&" ".repeat(bytes - body.len()));
        body
    };
    let limit = routes::decide::MAX_RESPONSE_BYTES;
    for (bytes, expected) in [
        (limit, StatusCode::OK),
        (limit + 1, StatusCode::BAD_GATEWAY),
    ] {
        let backend = decision_backend(json_answer(200, padded(bytes))).await;
        let gateway = decision_gateway(&backend.uri(), &cloud, 4);
        // Larger than the framework's own default limit.
        let largest = vec![b' '; routes::decide::MAX_REQUEST_BYTES];
        let request = decide(Some(CUSTOMER), largest);
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), expected, "{bytes}");
        let sent = requests_to(&backend, DECIDE).await;
        assert_eq!(sent[0].body.len(), routes::decide::MAX_REQUEST_BYTES);
        if expected == StatusCode::OK {
            assert_eq!(text_body(response).await.len(), bytes);
        }
    }
    let reports = usage_reports(&cloud, 1).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(usage_reports(&cloud, 1).await.len(), reports.len());
    assert_eq!(
        reports.len(),
        1,
        "one report, for the answer that was returned"
    );
}

#[tokio::test]
async fn the_declared_concurrency_is_the_most_decision_batches_in_flight() {
    let cloud = cloud_api(CUSTOMER).await;
    let backend = decision_backend(
        json_answer(200, answer(true, USAGE)).set_delay(Duration::from_millis(600)),
    )
    .await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let list = decision_list(&backend.uri(), 1);
    let gateway = start_decision_gateway(&list, &cloud, &[], Some(handle.clone()));

    let in_flight = || {
        let metrics = handle.render();
        let line = metrics
            .lines()
            .find(|line| line.starts_with("decide_batch_inflight{model=\"example/decider\"}"));
        line.expect("the gauge")
            .rsplit(' ')
            .next()
            .unwrap()
            .to_string()
    };
    assert_eq!(in_flight(), "0", "from the start");
    let second = async {
        requests_to_eventually(&backend, DECIDE, 1).await;
        assert_eq!(in_flight(), "1");
        send_batch(&gateway).await
    };
    let (first, second) = tokio::join!(send_batch(&gateway), second);
    assert_eq!(in_flight(), "0");
    assert_eq!(first.status(), StatusCode::OK);
    assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(header_of(&second, "retry-after").as_deref(), Some("2"));
    assert_eq!(json_body(second).await["error"]["type"], "overloaded");
    assert_eq!(requests_to(&backend, DECIDE).await.len(), 1);

    // The place is free again, and both outcomes are counted.
    assert_eq!(send_batch(&gateway).await.status(), StatusCode::OK);
    assert_eq!(
        samples(&handle.render(), MODEL_REQUESTS),
        BTreeSet::from([
            responses(DECIDE, 200, DECIDER, 2),
            responses(DECIDE, 429, DECIDER, 1)
        ])
    );
}

#[tokio::test]
async fn a_batch_whose_caller_left_keeps_its_place_and_is_billed() {
    let cloud = cloud_api(CUSTOMER).await;
    let backend = MockServer::start().await;
    for (body, delay) in [("short", 800), ("long", 1_600)] {
        Mock::given(method("POST"))
            .and(path(DECIDE))
            .and(wiremock::matchers::body_string(body))
            .respond_with(
                json_answer(200, answer(true, USAGE)).set_delay(Duration::from_millis(delay)),
            )
            .mount(&backend)
            .await;
    }
    let gateway = decision_gateway(&backend.uri(), &cloud, 2);
    let send = |body: &'static str| {
        let app = gateway.app.clone();
        app.oneshot(decide(Some(CUSTOMER), body))
    };

    // A server drops the request when its caller leaves.
    tokio::select! {
        _ = send("short") => panic!("answered before the caller left"),
        _ = send("long") => panic!("answered before the caller left"),
        _ = requests_to_eventually(&backend, DECIDE, 2) => {}
    }
    // The backend still works on both, so there is no place for another.
    let response = send_batch(&gateway).await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_nothing_billed(&cloud).await;

    // What a shutdown waits for: every batch, not the first to end.
    let models = gateway.state.models.as_ref().unwrap();
    let decide_batch = models.decide_batch().unwrap();
    assert_eq!(decide_batch.in_flight.available_permits(), 0);
    decide_batch.idle().await;
    assert_eq!(decide_batch.in_flight.available_permits(), 2);
    let reports = usage_reports(&cloud, 2).await;
    assert_eq!(reports.len(), 2);
    for report in &reports {
        assert_eq!(report["input_tokens"], 130);
    }
    assert_eq!(requests_to(&backend, DECIDE).await.len(), 2);
    assert_eq!(
        send("short").await.unwrap().status(),
        StatusCode::OK,
        "the places are free again"
    );
}

/// `main` at shutdown: it ends such a batch, and its report, before it exits.
#[cfg(unix)]
#[tokio::test]
async fn the_binary_finishes_a_batch_whose_caller_left_before_it_exits() {
    // A usage intake that takes its time.
    let cloud = MockServer::start().await;
    let key =
        json!({"valid": true, "organization_id": "org", "workspace_id": "ws", "api_key_id": "k"});
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(key))
        .mount(&cloud)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/internal/usage"))
        .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_millis(1_000)))
        .mount(&cloud)
        .await;
    let backend = decision_backend(
        json_answer(200, answer(true, USAGE)).set_delay(Duration::from_millis(1_500)),
    )
    .await;
    let (cloud_url, catalog_url) = (cloud.uri(), format!("{}/v1/models", cloud.uri()));
    let no_proxy_there = unreachable_backend_url();
    let env = [
        ("CLOUD_API_URL", cloud_url.as_str()),
        ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
        ("VLLM_PROXY_MODELS_DOCUMENT_URL", catalog_url.as_str()),
        ("VLLM_BACKEND_TOKEN_DECIDER", "decider-secret"),
        ("VLLM_PROXY_USAGE_REPORT_MAX_IN_FLIGHT", "4"),
        ("VLLM_PROXY_USAGE_REPORT_SHUTDOWN_DRAIN_SECS", "30"),
        // A backend on this host is never reached through a proxy.
        ("HTTP_PROXY", no_proxy_there.as_str()),
        ("NO_PROXY", "127.0.0.1"),
    ];
    let local = backend.uri().replace("127.0.0.1", "localhost");
    let mut binary = Binary::start(&decision_list(&local, 1), &env).await;

    // Dropping the request closes its connection.
    let request = reqwest::Client::new()
        .post(format!("{}{DECIDE}", binary.base))
        .bearer_auth(CUSTOMER)
        .body(BATCH)
        .send();
    tokio::select! {
        _ = request => panic!("answered before the caller left"),
        _ = requests_to_eventually(&backend, DECIDE, 1) => {}
    }
    assert_nothing_billed(&cloud).await;

    binary.terminate().await;
    let reports = requests_to(&cloud, "/v1/internal/usage").await;
    assert_eq!(reports.len(), 1, "{}", binary.log());
    let accepted = binary.logged("Direct-key usage report accepted by Cloud API");
    assert_eq!(accepted.len(), 1, "{}", binary.log());
}

/// Nothing of a request or its answer is ever logged: the binary at `trace`,
/// for every way a batch can end. Every marker is something a caller or the
/// backend sends. Each request leaves one line, also when its caller left.
#[cfg(unix)]
#[tokio::test]
async fn the_binary_logs_nothing_of_a_batch_or_its_answer() {
    let http = |status: &str, kind: &str, body: &str| {
        let length = body.len();
        format!(
            "HTTP/1.1 {status}\r\ncontent-type: {kind}\r\nretry-after: 3\r\n\
             location: /marker-location\r\nx-answer: marker-answer-header\r\n\
             content-length: {length}\r\n\r\n{body}"
        )
    };
    let json = "application/json";
    let marked = |ok, usage| answer(ok, usage).replace("backend-name", "marker-answer");
    let refusal = r#"{"detail":"marker-refusal"}"#;
    let now = Duration::ZERO;
    let one_second = Duration::from_millis(1_000);
    // (case, what the backend writes and when, it stays silent after, status)
    let cases = [
        (
            "answered",
            now,
            http("200 OK", json, &marked(true, USAGE)),
            false,
            200,
        ),
        (
            "unanswered",
            now,
            http("200 OK", json, &marked(false, "null")),
            false,
            200,
        ),
        (
            "unbillable",
            now,
            http("200 OK", json, &marked(true, "null")),
            false,
            502,
        ),
        (
            "misshapen",
            now,
            http("200 OK", json, r#"{"results":"marker-answer"}"#),
            false,
            502,
        ),
        (
            "not-json",
            now,
            http("200 OK", "text/plain", "marker-answer"),
            false,
            502,
        ),
        (
            "refused",
            now,
            http("400 Bad Request", json, refusal),
            false,
            400,
        ),
        (
            "unprocessable",
            now,
            http("422 Unprocessable", json, refusal),
            false,
            422,
        ),
        (
            "page",
            now,
            http("400 Bad Request", "text/html", "marker-page"),
            false,
            400,
        ),
        (
            "large",
            now,
            http("413 Too Large", json, refusal),
            false,
            413,
        ),
        ("busy", now, http("429 Too Many", json, refusal), false, 429),
        ("failed", now, http("500 Error", json, refusal), false, 500),
        (
            "unpaid",
            now,
            http("402 Payment Required", json, refusal),
            false,
            502,
        ),
        (
            "moved",
            now,
            http("307 Temporary Redirect", json, refusal),
            false,
            502,
        ),
        (
            "garbled",
            now,
            "marker-answer\r\n\r\n".to_string(),
            false,
            502,
        ),
        ("closed", now, String::new(), false, 502),
        (
            "cut-short",
            now,
            http("200 OK", json, &marked(true, USAGE)).replacen("length: ", "length: 9", 1),
            false,
            502,
        ),
        ("late", now, String::new(), true, 504),
        (
            "left",
            one_second,
            http("200 OK", json, &marked(true, USAGE)),
            false,
            0,
        ),
        (
            "left-and-failed",
            one_second,
            http("500 Error", json, refusal),
            false,
            0,
        ),
    ];
    let script = cases.clone();
    let (backend, reached) = scripted_backend(move |request| {
        let case = script
            .iter()
            .find(|(name, ..)| request.contains(&format!("\"case\":\"{name}\"")));
        let (_, wait, bytes, hold, _) = case.expect("a known case").clone();
        Scripted { wait, bytes, hold }
    })
    .await;

    let cloud = cloud_api(CUSTOMER).await;
    let (cloud_url, catalog_url) = (cloud.uri(), format!("{}/v1/models", cloud.uri()));
    let env = [
        ("CLOUD_API_URL", cloud_url.as_str()),
        ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
        ("VLLM_PROXY_MODELS_DOCUMENT_URL", catalog_url.as_str()),
        ("VLLM_BACKEND_TOKEN_DECIDER", "decider-secret"),
        ("VLLM_PROXY_TIMEOUT_SECS", "2"),
        ("RUST_LOG", "trace"),
    ];
    let mut binary = Binary::start(&decision_list(&backend, 8), &env).await;
    let client = reqwest::Client::new();
    let send = |case: &str, key: &str, id: &str| {
        client
            .post(format!("{}{DECIDE}?q=marker-query", binary.base))
            .bearer_auth(key)
            .header("x-request-id", id)
            .header("user-agent", "marker-agent")
            .header("cookie", "marker-cookie")
            .header("x-forwarded-for", "marker-address")
            .header("x-anything", "marker-header")
            .body(format!(r#"{{"case":"{case}","text":"marker-body"}}"#))
            .send()
    };

    let new_id = || uuid::Uuid::new_v4().to_string();
    let mut expected = std::collections::BTreeMap::new();
    for (case, _, _, _, status) in &cases {
        let id = new_id();
        if case.starts_with("left") {
            let before = reached.load(std::sync::atomic::Ordering::SeqCst);
            let at_the_backend = async {
                while reached.load(std::sync::atomic::Ordering::SeqCst) == before {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            };
            tokio::select! {
                _ = send(case, CUSTOMER, &id) => panic!("answered before the caller left"),
                _ = at_the_backend => {}
            }
        } else {
            let response = send(case, CUSTOMER, &id).await.unwrap();
            assert_eq!(response.status().as_u16(), *status, "{case}");
            response.bytes().await.unwrap();
        }
        let line = match *case {
            "answered" | "unanswered" | "left" => "request completed",
            "left-and-failed" => "request cancelled",
            _ => "request finished",
        };
        expected.insert(id, line);
    }
    let refused = new_id();
    let response = send("answered", "sk-live-marker-key", &refused)
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 401);
    expected.insert(refused, "request finished");
    assert_eq!(usage_reports(&cloud, 2).await.len(), 2, "answered and left");
    tokio::time::sleep(Duration::from_millis(200)).await;
    binary.terminate().await;

    let log = binary.log();
    assert!(log.contains("\"level\":\"TRACE\""), "trace is on");
    for secret in [
        "marker-",
        CUSTOMER,
        "decider-secret",
        "usage-secret",
        "test-token",
    ] {
        let shown = log.lines().find(|line| line.contains(secret));
        assert_eq!(shown, None, "{secret}");
    }
    let lines: Vec<Value> = log
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    let mut left = std::collections::BTreeMap::new();
    for line in &lines {
        let message = line["fields"]["message"].as_str().unwrap_or_default();
        if matches!(
            message,
            "request completed" | "request finished" | "request cancelled"
        ) {
            let id = line["fields"]["request_id"].as_str().unwrap().to_string();
            if expected.contains_key(&id) {
                left.entry(id).or_insert_with(Vec::new).push(message);
            }
        }
    }
    let one_each: std::collections::BTreeMap<_, _> = expected
        .iter()
        .map(|(id, line)| (id.clone(), vec![*line]))
        .collect();
    assert_eq!(left, one_each, "one line for each request");
    // The exchange logs under its request, though it is a task of its own.
    let silent: Vec<&Value> = lines
        .iter()
        .filter(|line| line["fields"]["message"] == "Decision backend did not answer")
        .collect();
    assert!(!silent.is_empty());
    for line in silent {
        let id = line["span"]["request_id"].as_str().unwrap_or_default();
        assert!(expected.contains_key(id), "{line}");
        // Not the error itself.
        let fields: BTreeSet<&str> = line["fields"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            fields,
            BTreeSet::from(["message", "is_timeout", "is_connect"])
        );
    }
}

/// The start of the process itself: what the list may ask for depends on the
/// process's own variables.
#[tokio::test]
async fn the_binary_refuses_a_decision_backend_it_could_not_serve() {
    let list = decision_list("https://decider.example", 1);
    let cloud = ("CLOUD_API_URL", "http://127.0.0.1:8010");
    let usage = ("CLOUD_API_USAGE_TOKEN", "usage-secret");
    let sqs = [
        ("VLLM_PROXY_USAGE_REPORT_TRANSPORT", "sqs"),
        (
            "VLLM_PROXY_USAGE_REPORT_SQS_URL",
            "https://sqs.example/123/usage",
        ),
        ("VLLM_PROXY_USAGE_REPORT_SQS_REGION", "eu-west-1"),
        ("VLLM_PROXY_AWS_CREDENTIALS_URL", "http://127.0.0.1:9911"),
    ];
    let token = |value: &'static str| ("VLLM_BACKEND_TOKEN_DECIDER", value);
    let mut no_cloud = vec![token("decider-secret")];
    no_cloud.extend(sqs);
    for (env, expected) in [
        (no_cloud, "`decide_batch` requires CLOUD_API_URL"),
        (
            vec![cloud, token("decider-secret")],
            "`decide_batch` requires billing",
        ),
        // Not the gateway's own token, nor the one its usage reports carry.
        (
            vec![cloud, usage, token("test-token")],
            "needs a backend token of its own",
        ),
        (
            vec![cloud, usage, token("usage-secret")],
            "needs a backend token of its own",
        ),
        (
            vec![
                cloud,
                usage,
                ("TOKEN", "first-token, test-token"),
                token("test-token"),
            ],
            "needs a backend token of its own",
        ),
    ] {
        let printed = refused_at_startup(&list, &env).await;
        assert!(printed.contains(expected), "{printed}");
        assert!(
            !printed.contains("-secret") && !printed.contains("test-token"),
            "{printed}"
        );
    }
}

#[tokio::test]
async fn a_slow_upload_holds_no_place_in_flight() {
    let cloud = cloud_api(CUSTOMER).await;
    let backend = decision_backend(json_answer(200, answer(true, USAGE))).await;
    let gateway = decision_gateway(&backend.uri(), &cloud, 1);
    let stalled = Body::from_stream(futures_util::stream::pending::<
        Result<bytes::Bytes, std::io::Error>,
    >());
    let app = gateway.app.clone();
    let mut stalled = Box::pin(app.oneshot(decide(Some(CUSTOMER), stalled)));
    let waited = tokio::time::timeout(Duration::from_millis(400), &mut stalled).await;
    assert!(waited.is_err(), "it waits for its body");
    assert_eq!(requests_to(&cloud, "/v1/check_api_key").await.len(), 1);
    // The only place is still there for a request that has all of its body.
    assert_eq!(send_batch(&gateway).await.status(), StatusCode::OK);
}

#[tokio::test]
async fn a_single_model_process_has_no_decision_route() {
    let backend = MockServer::start().await;
    expect_untouched(&backend).await;
    let gateway = start_single(
        &[("MODEL_NAME", ALPHA), ("VLLM_BACKEND_URLS", &backend.uri())],
        None,
    );
    for bearer in [None, Some("test-token"), Some(CUSTOMER)] {
        let request = decide(bearer, BATCH);
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{bearer:?}");
        let body = json_body(response).await;
        assert_eq!(body["error"]["message"], "Endpoint not found");
    }
    backend.verify().await;
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

/// The identity of every series in a Prometheus rendering: name and labels.
fn series(rendered: &str) -> BTreeSet<String> {
    rendered
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .map(|line| line.rsplit_once(' ').unwrap().0.to_string())
        .collect()
}

/// `series` without the `model` label, and whether it had one.
fn without_model(series: &str) -> (String, bool) {
    let Some((name, labels)) = series.split_once('{') else {
        return (series.to_string(), false);
    };
    let labels: Vec<&str> = labels.trim_end_matches('}').split(',').collect();
    let kept: Vec<&str> = labels
        .iter()
        .copied()
        .filter(|label| !label.starts_with("model=\""))
        .collect();
    let had_model = kept.len() != labels.len();
    if kept.is_empty() {
        (name.to_string(), had_model)
    } else {
        (format!("{name}{{{}}}", kept.join(",")), had_model)
    }
}

/// The same traffic against a gateway: a customer request (billed), an
/// oversized request (long tier), a refusal at the budget, a scrape.
async fn exercise(
    gateway: &Gateway,
    cloud: &MockServer,
    take_budget: impl FnOnce() -> Option<admission::Permit>,
) -> String {
    let customer = post(
        routes::ROUTE_CHAT_COMPLETIONS,
        Some("sk-live-customer"),
        &body_for(Some(json!(ALPHA))),
    );
    let response = gateway.app.clone().oneshot(customer).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    json_body(response).await;
    let oversized = post(
        routes::ROUTE_CHAT_COMPLETIONS,
        Some("test-token"),
        &json!({"model": ALPHA, "messages": [{"role": "user", "content": "x".repeat(4_000)}]}),
    );
    let response = gateway.app.clone().oneshot(oversized).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    json_body(response).await;
    usage_reports(cloud, 1).await;
    // The report's own outcome is recorded once cloud-api has answered it.
    for _ in 0..150 {
        let response = gateway
            .app
            .clone()
            .oneshot(get(routes::ROUTE_METRICS))
            .await
            .unwrap();
        if text_body(response)
            .await
            .contains("inference_proxy_usage_report_duration_seconds")
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let held = take_budget().expect("admission is on");
    let response = gateway.app.clone().oneshot(chat(ALPHA)).await.unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    drop(held);

    let response = gateway
        .app
        .clone()
        .oneshot(get(routes::ROUTE_METRICS))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    text_body(response).await
}

#[tokio::test]
async fn per_model_series_carry_a_model_label_in_list_mode_and_none_for_a_single_model() {
    // One lane, configured twice with the same values: as the single model of
    // a process, and as the only entry of a list.
    let lane = [
        ("VLLM_PROXY_ADMISSION_MAX_INFLIGHT", "1"),
        ("VLLM_BACKEND_LONG_CONTEXT_ABOVE_TOKENS", "1000"),
        ("VLLM_PROXY_DISCOUNT_TO_USER", "0.3"),
        ("VLLM_BACKEND_TOKEN", "backend-secret"),
        ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
    ];

    let single = {
        let (base, long) = (MockServer::start().await, MockServer::start().await);
        mount_completions(&base, routes::ROUTE_CHAT_COMPLETIONS, 1).await;
        mount_completions(&long, routes::ROUTE_CHAT_COMPLETIONS, 1).await;
        let cloud = cloud_api("sk-live-customer").await;
        let recorder = PrometheusBuilder::new().build_recorder();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let mut env = lane.to_vec();
        let (base_url, long_url, cloud_url) = (base.uri(), long.uri(), cloud.uri());
        env.extend([
            ("MODEL_NAME", ALPHA),
            ("VLLM_BACKEND_URLS", base_url.as_str()),
            ("VLLM_BACKEND_LONG_CONTEXT_URLS", long_url.as_str()),
            ("CLOUD_API_URL", cloud_url.as_str()),
            (
                "VLLM_PROXY_MODELS_DOCUMENT_URL",
                "http://catalog.invalid/v1/models",
            ),
        ]);
        let gateway = start_single(&env, Some(recorder.handle()));
        let rendered = exercise(&gateway, &cloud, || {
            gateway
                .state
                .admission
                .try_admit(&gateway.state.backend_pool, None)
                .unwrap()
        })
        .await;
        base.verify().await;
        long.verify().await;
        rendered
    };

    let listed = {
        let (base, long) = (MockServer::start().await, MockServer::start().await);
        mount_completions(&base, routes::ROUTE_CHAT_COMPLETIONS, 1).await;
        mount_completions(&long, routes::ROUTE_CHAT_COMPLETIONS, 1).await;
        let cloud = cloud_api("sk-live-customer").await;
        let recorder = PrometheusBuilder::new().build_recorder();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let mut env = lane.to_vec();
        let cloud_url = cloud.uri();
        env.push(("CLOUD_API_URL", cloud_url.as_str()));
        let gateway = start_list(
            &json!({"models": [{
                "id": ALPHA,
                "backend_urls": [base.uri()],
                "long_context": {"backend_urls": [long.uri()]}
            }]}),
            &env,
            Some(recorder.handle()),
        );
        let rendered = exercise(&gateway, &cloud, || {
            let model = gateway.model(ALPHA);
            model
                .admission
                .try_admit(&model.backend_pool, None)
                .unwrap()
        })
        .await;
        base.verify().await;
        long.verify().await;
        rendered
    };

    // A single-model process: the series dashboards and alerts match on,
    // with no `model` label anywhere.
    let single = series(&single);
    for expected in [
        "admission_budget",
        "admission_inflight",
        "admission_inflight_base",
        "admission_long_reserve",
        "admission_rejections_total{reason=\"budget\"}",
        "admission_backend_limit{backend=\"0\",tier=\"base\"}",
        "admission_backend_inflight{backend=\"1\",tier=\"long\"}",
        "backend_tier_requests_total{tier=\"base\",outcome=\"routed\"}",
        "backend_tier_requests_total{tier=\"long\",outcome=\"routed\"}",
        "request_model_match_total{result=\"exact\"}",
    ] {
        assert!(single.contains(expected), "{expected} missing: {single:#?}");
    }
    for series in &single {
        assert!(!series.contains("model=\""), "{series}");
    }

    // The list: the very same series, each per-model one told apart by
    // `model` as its last label.
    let listed = series(&listed);
    for expected in [
        "admission_budget{model=\"example/alpha\"}",
        "admission_inflight{model=\"example/alpha\"}",
        "admission_rejections_total{reason=\"budget\",model=\"example/alpha\"}",
        "admission_backend_limit{backend=\"0\",tier=\"base\",model=\"example/alpha\"}",
        "admission_backend_inflight{backend=\"1\",tier=\"long\",model=\"example/alpha\"}",
        "backend_tier_requests_total{tier=\"long\",outcome=\"routed\",model=\"example/alpha\"}",
        "request_model_match_total{result=\"exact\"}",
    ] {
        assert!(listed.contains(expected), "{expected} missing: {listed:#?}");
    }
    let per_model = [
        "admission_",
        "backend_tier_",
        "backend_failover_",
        "backend_affinity_",
        "backend_engine_",
        "backend_pool_",
        "request_estimated_prompt_tokens",
        "first_token_deadline_refusals_total",
        "inference_proxy_usage_report",
        "inference_proxy_completed_requests_total",
        "inference_proxy_input_tokens",
        "inference_proxy_request_duration_seconds",
        LIST_ONLY,
    ];
    let mut labelled = 0;
    let mut stripped = BTreeSet::new();
    for series in &listed {
        let (plain, had_model) = without_model(series);
        let is_per_model = per_model.iter().any(|family| series.starts_with(family));
        assert_eq!(had_model, is_per_model, "{series}");
        labelled += usize::from(had_model);
        stripped.insert(plain);
    }
    assert!(labelled >= 15, "{labelled}: {listed:#?}");
    // (The pool gauges are written by the health checker on its own clock,
    // and only a list starts one for a one-backend tier.)
    let on_a_timer = |series: &String| series.starts_with("backend_pool_");
    stripped.retain(|series| !on_a_timer(series));
    // (The per-model response and stream-error counters exist for a list
    // only: a single model must have none of them, which the equality below
    // then says.)
    assert!(stripped.iter().any(|series| series.starts_with(LIST_ONLY)));
    stripped.retain(|series| !series.starts_with(LIST_ONLY));
    let single: BTreeSet<String> = single.into_iter().filter(|s| !on_a_timer(s)).collect();
    assert_eq!(stripped, single);
}

// ---------------------------------------------------------------------------
// Responses and failed streams per model (list mode only)
// ---------------------------------------------------------------------------

/// What the two list-only series start with.
const LIST_ONLY: &str = "inference_proxy_model_";
const MODEL_REQUESTS: &str = "inference_proxy_model_requests_total";
const MODEL_STREAM_ERRORS: &str = "inference_proxy_model_stream_errors_total";
const DELTA: &str = "example/delta";
const CHAT: &str = routes::ROUTE_CHAT_COMPLETIONS;
const TEXT: &str = routes::ROUTE_COMPLETIONS;

const FIRST_EVENT: &str = "data: {\"id\":\"chatcmpl-s\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n";

/// An engine that starts generating and then reports an error on its 200.
const STREAM_WITH_AN_ERROR_EVENT: &str = concat!(
    "data: {\"id\":\"chatcmpl-s\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
    "data: {\"error\":{\"message\":\"engine failure\",\"type\":\"internal_error\",\"code\":500}}\n\n",
    "data: [DONE]\n\n",
);

/// Every sample of the counter `name` in a rendering: its labels and value.
fn samples(rendered: &str, name: &str) -> BTreeSet<String> {
    rendered
        .lines()
        .filter_map(|line| line.strip_prefix(name))
        .filter(|sample| sample.starts_with('{'))
        .map(str::to_string)
        .collect()
}

/// The sample that says `model` answered `count` requests on `route` with
/// `status`.
fn responses(route: &str, status: u16, model: &str, count: u32) -> String {
    format!("{{endpoint=\"{route}\",status=\"{status}\",model=\"{model}\"}} {count}")
}

/// The sample that says `count` of `model`'s streams on `route` failed after
/// their 200.
fn stream_errors(route: &str, model: &str, count: u32) -> String {
    format!("{{endpoint=\"{route}\",model=\"{model}\"}} {count}")
}

/// The samples of `name` once they are `expected`, or what they still were
/// after five seconds. (A stream's task finishes its bookkeeping after the
/// client has its last byte.)
async fn samples_when(
    handle: &PrometheusHandle,
    name: &str,
    expected: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut seen = samples(&handle.render(), name);
    for _ in 0..250 {
        if &seen == expected {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        seen = samples(&handle.render(), name);
    }
    seen
}

/// A request for `model` on `route` from the operator's config token.
fn request_for(route: &str, model: &str, stream: bool) -> Request<Body> {
    let mut body = body_for(Some(json!(model)));
    body["stream"] = json!(stream);
    post(route, Some("test-token"), &body)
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
async fn every_response_is_counted_once_under_its_model_route_and_status() {
    // alpha answers; beta's engine fails; gamma's backend is down; delta's
    // never answers in time.
    let alpha = MockServer::start().await;
    mount_completions(&alpha, CHAT, 2).await;
    mount_completions(&alpha, TEXT, 1).await;
    let beta = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500).set_body_json(json!({
            "error": {"message": "engine failure", "type": "internal_error"}
        })))
        .expect(2)
        .mount(&beta)
        .await;
    let delta = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(completion_json())
                .set_delay(Duration::from_secs(30)),
        )
        .mount(&delta)
        .await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha.uri()], "admission_max_inflight": 1},
            {"id": BETA, "backend_urls": [beta.uri()]},
            {"id": GAMMA, "backend_urls": [unreachable_backend_url()]},
            {"id": DELTA, "backend_urls": [delta.uri()]}
        ]}),
        &[
            ("VLLM_PROXY_TIMEOUT_SECS", "1"),
            ("VLLM_PROXY_MAX_REQUEST_SIZE", "4096"),
        ],
        Some(handle.clone()),
    );
    let status_of = |request: Request<Body>| {
        let app = gateway.app.clone();
        async move { app.oneshot(request).await.unwrap().status() }
    };

    // 200. Twice on one route and once on the other, so a count on the wrong
    // route or a count shared between routes shows.
    for route in [CHAT, CHAT, TEXT] {
        let status = status_of(request_for(route, ALPHA, false)).await;
        assert_eq!(status, StatusCode::OK, "{route}");
    }
    // 429: alpha's whole budget is in flight, so the gateway refuses.
    let alpha_model = gateway.model(ALPHA);
    let held = alpha_model
        .admission
        .try_admit(&alpha_model.backend_pool, None)
        .unwrap()
        .expect("admission is on");
    for route in [CHAT, TEXT, TEXT] {
        let status = status_of(request_for(route, ALPHA, false)).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{route}");
    }
    drop(held);
    for route in ROUTES {
        // An engine's own 5xx goes out with the status it came with.
        let status = status_of(request_for(route, BETA, false)).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{route}");
        // No backend to connect to: the gateway's 502.
        let status = status_of(request_for(route, GAMMA, false)).await;
        assert_eq!(status, StatusCode::BAD_GATEWAY, "{route}");
        // No answer within the request timeout: the gateway's 504.
        let status = status_of(request_for(route, DELTA, false)).await;
        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{route}");
    }

    // Not counted, on either route: a model that is not configured or not
    // named (404), and everything refused before the model is read — no
    // valid key (401), a body over the limit (413), a body that is not JSON
    // (400).
    for route in ROUTES {
        for model in [
            Some(json!("example/unknown")),
            Some(json!("Example/Alpha")),
            None,
        ] {
            let request = post(route, Some("test-token"), &body_for(model));
            assert_model_not_found(gateway.app.clone().oneshot(request).await.unwrap()).await;
        }
        let no_key = post(route, None, &body_for(Some(json!(ALPHA))));
        assert_eq!(status_of(no_key).await, StatusCode::UNAUTHORIZED);
        let too_large = sized(route, "test-token", ALPHA, 8_192);
        assert_eq!(status_of(too_large).await, StatusCode::PAYLOAD_TOO_LARGE);
        let not_json = Request::builder()
            .method("POST")
            .uri(route)
            .header("authorization", "Bearer test-token")
            .body(Body::from("not json"))
            .unwrap();
        assert_eq!(status_of(not_json).await, StatusCode::BAD_REQUEST);
    }

    // Each response once, under the configured id of its own model, its
    // route and the status that went out — and nothing else: no model has a
    // sample for a status it did not send, and no caller's string is a label.
    let rendered = handle.render();
    let expected = BTreeSet::from([
        responses(CHAT, 200, ALPHA, 2),
        responses(TEXT, 200, ALPHA, 1),
        responses(CHAT, 429, ALPHA, 1),
        responses(TEXT, 429, ALPHA, 2),
        responses(CHAT, 500, BETA, 1),
        responses(TEXT, 500, BETA, 1),
        responses(CHAT, 502, GAMMA, 1),
        responses(TEXT, 502, GAMMA, 1),
        responses(CHAT, 504, DELTA, 1),
        responses(TEXT, 504, DELTA, 1),
    ]);
    assert_eq!(samples(&rendered, MODEL_REQUESTS), expected, "{rendered}");
    assert!(!rendered.contains(MODEL_STREAM_ERRORS), "{rendered}");
    for requested in ["example/unknown", "Example/Alpha"] {
        assert!(!rendered.contains(requested), "{rendered}");
    }
    alpha.verify().await;
    beta.verify().await;
}

#[tokio::test]
async fn the_gateways_own_refusals_are_counted_under_the_model_they_refused() {
    // alpha's engine is slow to its first token. beta's long-context tier is
    // down and strict, so an oversized prompt has nowhere to go.
    let alpha = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(sse(ONE_TOKEN_STREAM).set_delay(Duration::from_secs(30)))
        .mount(&alpha)
        .await;
    let beta = MockServer::start().await;
    expect_untouched(&beta).await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha.uri()]},
            {"id": BETA, "backend_urls": [beta.uri()], "long_context": {
                "backend_urls": [unreachable_backend_url()],
                "above_tokens": 1000,
                "strict": true
            }}
        ]}),
        &[("VLLM_PROXY_FIRST_TOKEN_DEADLINE_MS", "300")],
        Some(handle.clone()),
    );
    gateway.model(BETA).backend_pool.backends()[1]
        .healthy
        .store(false, std::sync::atomic::Ordering::Relaxed);

    for route in ROUTES {
        // A 429 instead of a 200 the caller would have cancelled.
        let request = request_for(route, ALPHA, true);
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS, "{route}");
        // A 503: the tier this prompt belongs on has no healthy backend.
        let request = sized(route, "test-token", BETA, 4_000);
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "{route}"
        );
    }

    let expected = BTreeSet::from([
        responses(CHAT, 429, ALPHA, 1),
        responses(TEXT, 429, ALPHA, 1),
        responses(CHAT, 503, BETA, 1),
        responses(TEXT, 503, BETA, 1),
    ]);
    assert_eq!(samples(&handle.render(), MODEL_REQUESTS), expected);
    // A stream refused on its deadline never had a 200, so it did not fail
    // after one: its task drops the upstream attempt and counts nothing.
    tokio::time::sleep(Duration::from_millis(200)).await;
    let rendered = handle.render();
    assert!(
        rendered.contains("first_token_deadline_refusals_total{model=\"example/alpha\"} 2"),
        "{rendered}"
    );
    assert!(!rendered.contains(MODEL_STREAM_ERRORS), "{rendered}");
    beta.verify().await;
}

#[tokio::test]
async fn a_connection_fail_over_is_still_one_response() {
    let live = MockServer::start().await;
    for route in ROUTES {
        mount_completions(&live, route, 1).await;
    }
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let gateway = start_list(
        &json!({"models": [
            // The dead backend comes first: with nothing in flight the first
            // request is placed on it.
            {"id": ALPHA, "backend_urls": [unreachable_backend_url(), live.uri()]},
            {"id": GAMMA, "backend_urls": [unreachable_backend_url()]}
        ]}),
        &[("VLLM_BACKEND_CONNECT_FAILOVER", "1")],
        Some(handle.clone()),
    );
    for route in ROUTES {
        // alpha: retried on its other backend the first time, placed there
        // directly the second. One 200 either way.
        let request = request_for(route, ALPHA, false);
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{route}");
        // gamma has nowhere to fail over to: one 502.
        let request = request_for(route, GAMMA, false);
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY, "{route}");
    }
    let rendered = handle.render();
    for expected in [
        "backend_failover_total{outcome=\"retried\",model=\"example/alpha\"} 1",
        "backend_failover_total{outcome=\"exhausted\",model=\"example/gamma\"} 2",
    ] {
        assert!(rendered.contains(expected), "{expected}: {rendered}");
    }
    let expected = BTreeSet::from([
        responses(CHAT, 200, ALPHA, 1),
        responses(TEXT, 200, ALPHA, 1),
        responses(CHAT, 502, GAMMA, 1),
        responses(TEXT, 502, GAMMA, 1),
    ]);
    assert_eq!(samples(&rendered, MODEL_REQUESTS), expected, "{rendered}");
    live.verify().await;
}

#[tokio::test]
async fn a_stream_that_fails_after_its_200_is_a_stream_error_of_its_model_and_still_a_200() {
    // alpha's engine reports an error after its first event; beta's
    // connection is cut in the middle of the body; gamma's stream is whole.
    let alpha = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(sse(STREAM_WITH_AN_ERROR_EVENT))
        .expect(2)
        .mount(&alpha)
        .await;
    let beta = interrupted_stream_backend(Then::Cut).await;
    let gamma = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(sse(ONE_TOKEN_STREAM))
        .expect(2)
        .mount(&gamma)
        .await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha.uri()]},
            {"id": BETA, "backend_urls": [beta]},
            {"id": GAMMA, "backend_urls": [gamma.uri()]}
        ]}),
        &[],
        Some(handle.clone()),
    );
    for route in ROUTES {
        for (id, cut) in [(ALPHA, false), (BETA, true), (GAMMA, false)] {
            let request = request_for(route, id, true);
            let response = gateway.app.clone().oneshot(request).await.unwrap();
            // The status was sent before the stream failed.
            assert_eq!(response.status(), StatusCode::OK, "{route} {id}");
            let (body, errored) = drain(response).await;
            assert!(body.contains("chatcmpl-s"), "{route} {id}: {body}");
            assert_eq!(errored, cut, "{route} {id}: {body}");
            assert_eq!(body.contains("engine failure"), id == ALPHA, "{body}");
        }
    }

    // One stream error per failed stream, under its own model and route;
    // gamma's whole streams are none.
    let expected = BTreeSet::from([
        stream_errors(CHAT, ALPHA, 1),
        stream_errors(TEXT, ALPHA, 1),
        stream_errors(CHAT, BETA, 1),
        stream_errors(TEXT, BETA, 1),
    ]);
    let seen = samples_when(&handle, MODEL_STREAM_ERRORS, &expected).await;
    assert_eq!(seen, expected, "{}", handle.render());
    // And every one of them is a 200 in the response counter: that is the
    // status its client was sent.
    let expected: BTreeSet<String> = ROUTES
        .into_iter()
        .flat_map(|route| [ALPHA, BETA, GAMMA].map(|id| responses(route, 200, id, 1)))
        .collect();
    let rendered = handle.render();
    assert_eq!(samples(&rendered, MODEL_REQUESTS), expected, "{rendered}");
    alpha.verify().await;
    gamma.verify().await;
}

#[tokio::test]
async fn a_stalled_stream_and_a_failure_after_the_early_commit_are_stream_errors() {
    // alpha's engine goes silent after its first event; beta's fails once the
    // gateway has committed the 200 on its own; gamma's ends without `[DONE]`.
    let alpha = interrupted_stream_backend(Then::Stall).await;
    let beta = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(500)
                .set_body_json(json!({
                    "error": {"message": "engine failure", "type": "internal_error"}
                }))
                .set_delay(Duration::from_millis(800)),
        )
        .expect(2)
        .mount(&beta)
        .await;
    let gamma = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(sse(FIRST_EVENT))
        .expect(2)
        .mount(&gamma)
        .await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha]},
            {"id": BETA, "backend_urls": [beta.uri()]},
            {"id": GAMMA, "backend_urls": [gamma.uri()]}
        ]}),
        &[
            ("VLLM_PROXY_STREAM_IDLE_TIMEOUT_SECS", "1"),
            ("VLLM_PROXY_STREAM_COMMIT_MS", "100"),
        ],
        Some(handle.clone()),
    );
    for route in ROUTES {
        // The idle watchdog ends alpha's stream with a body error.
        let request = request_for(route, ALPHA, true);
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{route}");
        let (body, errored) = drain(response).await;
        assert!(errored && body.contains("chatcmpl-s"), "{route}: {body}");

        // beta's 500 arrives after the 200: it can only be an event.
        let request = request_for(route, BETA, true);
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{route}");
        let (body, errored) = drain(response).await;
        assert!(
            !errored && body.contains("engine failure"),
            "{route}: {body}"
        );
        assert!(body.ends_with("data: [DONE]\n\n"), "{route}: {body}");

        // With the watchdog on, an end without `[DONE]` is a body error too.
        let request = request_for(route, GAMMA, true);
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{route}");
        let (body, errored) = drain(response).await;
        assert!(errored && body.contains("chatcmpl-s"), "{route}: {body}");
    }

    let expected: BTreeSet<String> = ROUTES
        .into_iter()
        .flat_map(|route| [ALPHA, BETA, GAMMA].map(|id| stream_errors(route, id, 1)))
        .collect();
    let seen = samples_when(&handle, MODEL_STREAM_ERRORS, &expected).await;
    assert_eq!(seen, expected, "{}", handle.render());
    let expected: BTreeSet<String> = ROUTES
        .into_iter()
        .flat_map(|route| [ALPHA, BETA, GAMMA].map(|id| responses(route, 200, id, 1)))
        .collect();
    let rendered = handle.render();
    assert_eq!(samples(&rendered, MODEL_REQUESTS), expected, "{rendered}");
    assert!(
        rendered.contains("stream_late_upstream_errors_total 2"),
        "{rendered}"
    );
    beta.verify().await;
    gamma.verify().await;
}

#[tokio::test]
async fn a_client_that_leaves_is_no_stream_error_and_is_counted_only_once_it_was_answered() {
    // alpha's stream stalls after its first event; beta never answers.
    let alpha = interrupted_stream_backend(Then::Stall).await;
    let beta = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(sse(ONE_TOKEN_STREAM).set_delay(Duration::from_secs(30)))
        .mount(&beta)
        .await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let gateway = start_list(
        &json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha]},
            {"id": BETA, "backend_urls": [beta.uri()]}
        ]}),
        &[],
        Some(handle.clone()),
    );

    for route in ROUTES {
        // Answered with a 200, then gone in the middle of the stream.
        let request = request_for(route, ALPHA, true);
        let response = gateway.app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{route}");
        let mut body = response.into_body();
        let first = body.frame().await.expect("a first event").unwrap();
        assert!(first.into_data().is_ok_and(|data| !data.is_empty()));
        drop(body);

        // Gone before any status was sent: beta's backend has the request,
        // so its model was resolved, and the client hangs up.
        for stream in [false, true] {
            let sent = requests_to(&beta, route).await.len();
            let request = request_for(route, BETA, stream);
            let pending = tokio::spawn(gateway.app.clone().oneshot(request));
            for _ in 0..250 {
                if requests_to(&beta, route).await.len() > sent {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            assert_eq!(requests_to(&beta, route).await.len(), sent + 1, "{route}");
            pending.abort();
            assert!(pending.await.unwrap_err().is_cancelled());
        }
    }

    // Both kinds of departure reached the streaming tasks: alpha's two
    // streams, and beta's two streaming requests.
    eventually(5, "the disconnects to be seen", || {
        handle
            .render()
            .contains("stream_client_disconnects_total 4")
    })
    .await;
    let rendered = handle.render();
    // alpha's 200s went out and are counted as such; beta's requests were
    // never answered and are not counted at all.
    let expected = BTreeSet::from([
        responses(CHAT, 200, ALPHA, 1),
        responses(TEXT, 200, ALPHA, 1),
    ]);
    assert_eq!(samples(&rendered, MODEL_REQUESTS), expected, "{rendered}");
    // A client that left is not a failed stream.
    assert!(!rendered.contains(MODEL_STREAM_ERRORS), "{rendered}");
}

#[tokio::test]
async fn http_metrics_use_route_labels() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let gateway = start_single(
        &[
            ("MODEL_NAME", ALPHA),
            ("VLLM_BACKEND_URLS", "http://127.0.0.1:9"),
        ],
        Some(handle.clone()),
    );

    for uri in ["/v1/signature/example-1", "/example-2"] {
        let request = Request::builder()
            .method("GET")
            .uri(uri)
            .body(Body::empty())
            .unwrap();
        gateway.app.clone().oneshot(request).await.unwrap();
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
async fn a_single_model_process_has_neither_per_model_response_series() {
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
    let gateway = start_single(
        &[
            ("MODEL_NAME", ALPHA),
            ("VLLM_BACKEND_URLS", &backend.uri()),
            ("VLLM_PROXY_ADMISSION_MAX_INFLIGHT", "1"),
        ],
        Some(handle.clone()),
    );

    // The traffic a list counts per model: a 200, a refusal at the budget,
    // and a stream that fails after its 200.
    let response = gateway.app.clone().oneshot(chat(ALPHA)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let held = gateway
        .state
        .admission
        .try_admit(&gateway.state.backend_pool, None)
        .unwrap()
        .expect("admission is on");
    let response = gateway.app.clone().oneshot(chat(ALPHA)).await.unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    drop(held);
    let request = request_for(TEXT, ALPHA, true);
    let response = gateway.app.clone().oneshot(request).await.unwrap();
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

    // All of it happened, and is counted where it always was ...
    let rendered = handle.render();
    for expected in [
        "http_requests_total{method=\"POST\",endpoint=\"/v1/chat/completions\",status=\"200\"} 1",
        "http_requests_total{method=\"POST\",endpoint=\"/v1/chat/completions\",status=\"429\"} 1",
        "http_requests_total{method=\"POST\",endpoint=\"/v1/completions\",status=\"200\"} 1",
        "admission_rejections_total{reason=\"budget\"} 1",
    ] {
        assert!(rendered.contains(expected), "{expected}: {rendered}");
    }
    // ... and in neither of the series a list adds, nor under any `model`.
    assert!(!rendered.contains(LIST_ONLY), "{rendered}");
    assert!(!rendered.contains("model=\""), "{rendered}");
}

// ---------------------------------------------------------------------------
// Observe before enforce (single model)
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
async fn a_single_model_lane_counts_requested_models_and_limits_direct_callers() {
    let backend = MockServer::start().await;
    for route in ROUTES {
        mount_completions(&backend, route, 2).await;
    }
    let cloud = cloud_api("sk-live-customer").await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let logs = Logs::default();
    let _logs = logs.capture();
    let gateway = start_single(
        &[
            ("MODEL_NAME", ALPHA),
            ("VLLM_BACKEND_URLS", &backend.uri()),
            ("VLLM_BACKEND_TOKEN", "backend-secret"),
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
        ],
        Some(handle.clone()),
    );

    let bodies = [
        Some(json!(ALPHA)),
        Some(json!(REQUESTED[0])),
        Some(json!(REQUESTED[1])),
        None,
        Some(Value::Null),
        Some(json!(42)),
    ];
    for route in ROUTES {
        for (model, expected_status) in bodies.iter().zip([
            StatusCode::OK,
            StatusCode::NOT_FOUND,
            StatusCode::NOT_FOUND,
            StatusCode::OK,
            StatusCode::BAD_REQUEST,
            StatusCode::BAD_REQUEST,
        ]) {
            let request = post(route, Some("sk-live-customer"), &body_for(model.clone()));
            let response = gateway.app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), expected_status, "{route} {model:?}");
            json_body(response).await;
        }
    }
    backend.verify().await;
    // Accepted requests are billed under MODEL_NAME.
    let reports = usage_reports(&cloud, 4).await;
    assert!(reports.iter().all(|report| report["model"] == ALPHA));

    let rendered = handle.render();
    for (result, count) in [
        ("exact", 2),
        ("case_differs", 2),
        ("other", 2),
        ("missing", 6),
    ] {
        let line = format!("request_model_match_total{{result=\"{result}\"}} {count}");
        assert!(rendered.contains(&line), "{line}: {rendered}");
    }
    let captured = logs.contents();
    assert!(captured.contains("request completed"), "{captured}");
    for requested in REQUESTED {
        assert!(!rendered.contains(requested), "{rendered}");
        assert!(!captured.contains(requested), "{captured}");
    }
}

#[tokio::test]
async fn a_process_that_is_not_a_lane_does_not_look_at_the_requested_model() {
    let cloud = cloud_api("sk-live-customer").await;
    let cloud_url = cloud.uri();
    // What a proxy inside a CVM looks like: no backend token. And one that
    // was given a backend token there all the same: still inside a TEE, so
    // still not a lane.
    let inside_a_cvm: [Vec<(&str, &str)>; 2] = [
        vec![],
        vec![
            ("NON_TEE_DEPLOYMENT", ""),
            ("VLLM_BACKEND_TOKEN", "backend-secret"),
            ("CLOUD_API_URL", &cloud_url),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
        ],
    ];
    for extra in inside_a_cvm {
        let backend = MockServer::start().await;
        mount_completions(&backend, routes::ROUTE_CHAT_COMPLETIONS, 2).await;
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let backend_url = backend.uri();
        let mut env = vec![
            ("MODEL_NAME", ALPHA),
            ("VLLM_BASE_URL", backend_url.as_str()),
        ];
        env.extend(extra.iter().copied());
        let gateway = start_single(&env, Some(handle.clone()));
        assert_eq!(gateway.state.config.non_tee_deployment, extra.is_empty());
        for model in [ALPHA, REQUESTED[1]] {
            let response = gateway.app.clone().oneshot(chat(model)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            json_body(response).await;
        }
        backend.verify().await;
        let rendered = handle.render();
        assert!(
            !rendered.contains("request_model_match_total"),
            "{extra:?}: {rendered}"
        );
        assert!(!rendered.contains("model=\""), "{extra:?}: {rendered}");
    }
}

#[tokio::test]
async fn list_mode_counts_refused_models_without_naming_them() {
    let backend = MockServer::start().await;
    mount_completions(&backend, routes::ROUTE_CHAT_COMPLETIONS, 1).await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let logs = Logs::default();
    let _logs = logs.capture();
    let gateway = start_list(
        &json!({"models": [{"id": ALPHA, "backend_urls": [backend.uri()]}]}),
        &[],
        Some(handle.clone()),
    );
    let response = gateway.app.clone().oneshot(chat(ALPHA)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    json_body(response).await;
    for requested in REQUESTED {
        let response = gateway.app.clone().oneshot(chat(requested)).await.unwrap();
        assert_model_not_found(response).await;
    }
    let request = post(
        routes::ROUTE_CHAT_COMPLETIONS,
        Some("test-token"),
        &body_for(None),
    );
    assert_model_not_found(gateway.app.clone().oneshot(request).await.unwrap()).await;

    let rendered = handle.render();
    for result in ["exact", "case_differs", "other", "missing"] {
        let line = format!("request_model_match_total{{result=\"{result}\"}} 1");
        assert!(rendered.contains(&line), "{line}: {rendered}");
    }
    assert!(
        rendered.contains("http_errors_total{error_type=\"model_not_found\"} 3"),
        "{rendered}"
    );
    let captured = logs.contents();
    assert!(captured.contains("Serving model"), "{captured}");
    for requested in REQUESTED {
        assert!(!rendered.contains(requested), "{rendered}");
        assert!(!captured.contains(requested), "{captured}");
    }
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------

#[tokio::test]
async fn in_list_mode_the_single_model_state_serves_nothing() {
    let seen = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(200))
        .mount(&seen)
        .await;
    let backend = MockServer::start().await;
    let cloud = cloud_api("sk-live-customer").await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    // The environment of a single-model lane, minus its name and backends:
    // in list mode all of it is defaults for the entries.
    let gateway = start_list(
        &json!({"models": [{"id": ALPHA, "backend_urls": [backend.uri()]}]}),
        &[
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
            ("VLLM_BACKEND_TOKEN", "shared-secret"),
            ("VLLM_BACKEND_PRIORITY", "-1"),
            ("VLLM_PROXY_ADMISSION_MAX_INFLIGHT", "8"),
            ("VLLM_BACKEND_CONVERSATION_AFFINITY", "1"),
            ("VLLM_PROXY_DISCOUNT_TO_USER", "0.2"),
        ],
        Some(handle.clone()),
    );
    let state = &gateway.state;

    // The model got them ...
    let model = gateway.model(ALPHA);
    assert!(model.admission.is_enabled());
    assert_eq!(model.config.discount_to_user, Some(0.2));
    model.backend_client.get(seen.uri()).send().await.unwrap();
    // ... and the process itself is no model: one backend that cannot
    // resolve, no budget, nothing to pin, nothing to bill as, and a client
    // without the bearer or the priority.
    let single_model_backends: Vec<_> = state
        .backend_pool
        .backends()
        .iter()
        .map(|backend| backend.base_url.as_str())
        .collect();
    assert_eq!(single_model_backends, [model_list::UNROUTED_BACKEND_URL]);
    assert!(model_list::UNROUTED_BACKEND_URL.ends_with(".invalid"));
    assert!(!state.admission.is_enabled());
    assert!(!state.backend_affinity.is_active());
    assert_eq!(state.config.model_name, "");
    assert!(state.config.backend_token.is_none());
    assert!(state.config.discount_to_user.is_none());
    state.backend_client.get(seen.uri()).send().await.unwrap();

    let requests = seen.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(
        bearer_of(&requests[0]).as_deref(),
        Some("Bearer shared-secret")
    );
    assert_eq!(
        requests[0]
            .headers
            .get(priority::PRIORITY_HEADER)
            .map(|value| value.to_str().unwrap()),
        Some("-1")
    );
    assert_eq!(bearer_of(&requests[1]), None);
    assert!(requests[1].headers.get(priority::PRIORITY_HEADER).is_none());

    // No lane without a model: every admission series is alpha's.
    let response = gateway
        .app
        .clone()
        .oneshot(get(routes::ROUTE_METRICS))
        .await
        .unwrap();
    let rendered = text_body(response).await;
    let admission: Vec<_> = series(&rendered)
        .into_iter()
        .filter(|series| series.starts_with("admission_"))
        .collect();
    assert!(admission.contains(&"admission_budget{model=\"example/alpha\"}".to_string()));
    for series in &admission {
        assert!(series.contains("model=\"example/alpha\""), "{series}");
    }
}

/// The built binary serving a list, until dropped.
struct Binary {
    child: std::process::Child,
    base: String,
    log: tempfile::NamedTempFile,
    _list: tempfile::NamedTempFile,
}

impl Drop for Binary {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Binary {
    /// Start `vllm-proxy-rs` on a free loopback port with `list` and `env`,
    /// and wait until it answers.
    async fn start(list: &Value, env: &[(&str, &str)]) -> Binary {
        let mut last_log = String::new();
        // The port is picked by binding and releasing it; if something else
        // takes it in between, the binary exits and another one is tried.
        for _ in 0..5 {
            let port = {
                let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
                listener.local_addr().unwrap().port()
            };
            let mut list_file = tempfile::NamedTempFile::new().unwrap();
            list_file.write_all(list.to_string().as_bytes()).unwrap();
            let log = tempfile::NamedTempFile::new().unwrap();
            let child = std::process::Command::new(env!("CARGO_BIN_EXE_vllm-proxy-rs"))
                .env_clear()
                .envs([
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
                .env(model_list::MODEL_LIST_FILE_ENV, list_file.path())
                .envs(env.iter().copied())
                .stdin(std::process::Stdio::null())
                .stdout(log.reopen().unwrap())
                .stderr(log.reopen().unwrap())
                .spawn()
                .expect("the binary starts");
            let mut binary = Binary {
                child,
                base: format!("http://127.0.0.1:{port}"),
                log,
                _list: list_file,
            };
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

    /// Send SIGTERM, and wait for a clean exit.
    #[cfg(unix)]
    async fn terminate(&mut self) {
        let terminated = std::process::Command::new("kill")
            .args(["-TERM", &self.child.id().to_string()])
            .status()
            .unwrap();
        assert!(terminated.success());
        let mut exit = None;
        for _ in 0..600 {
            exit = self.child.try_wait().unwrap();
            if exit.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(exit.expect("the process exits").success());
    }

    fn log(&self) -> String {
        std::fs::read_to_string(self.log.path()).unwrap()
    }

    /// The `fields` of every JSON log line with this message.
    fn logged(&self, message: &str) -> Vec<Value> {
        self.log()
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter(|line| line["fields"]["message"] == message)
            .map(|mut line| line["fields"].take())
            .collect()
    }
}

/// `main` itself, in list mode: the process the deploy starts, with the
/// environment and the file it is given, answering over a real socket.
#[tokio::test]
async fn the_binary_serves_a_model_list() {
    let alpha = MockServer::start().await;
    let beta = MockServer::start().await;
    for backend in [&alpha, &beta] {
        mount_completions(backend, routes::ROUTE_CHAT_COMPLETIONS, 1).await;
        Mock::given(method("GET"))
            .and(path("/healthz"))
            .respond_with(ResponseTemplate::new(200))
            .mount(backend)
            .await;
    }
    let alpha_engine = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/metrics"))
        .respond_with(ResponseTemplate::new(200).set_body_string(engine_metrics(3, 0)))
        .mount(&alpha_engine)
        .await;
    let cloud = cloud_api("sk-live-customer").await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [{"id": ALPHA, "name": "Alpha"}, {"id": BETA, "name": "Beta"}]
        })))
        .mount(&cloud)
        .await;

    let binary = Binary::start(
        &json!({"models": [
            {
                "id": ALPHA,
                "backend_urls": [alpha.uri()],
                "backend_probe_urls": [alpha_engine.uri()],
                "admission_max_inflight": 4,
                "discount_to_user": 0.3,
                "backend_token_env": "VLLM_BACKEND_TOKEN_ALPHA",
                "backend_priority": -1
            },
            {"id": BETA, "backend_urls": [beta.uri()]}
        ]}),
        &[
            ("CLOUD_API_URL", &cloud.uri()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
            (
                "VLLM_PROXY_MODELS_DOCUMENT_URL",
                &format!("{}/v1/models", cloud.uri()),
            ),
            ("VLLM_BACKEND_TOKEN_ALPHA", "alpha-secret"),
            ("VLLM_BACKEND_HEALTH_PATH", "/healthz"),
            ("HEALTH_CHECK_INTERVAL_SECS", "1"),
            ("VLLM_BACKEND_PROBE_INTERVAL_SECS", "1"),
        ],
    )
    .await;
    let client = reqwest::Client::new();
    let url = |route: &str| format!("{}{route}", binary.base);
    let chat = |bearer: &'static str, model: &'static str| {
        client
            .post(url(routes::ROUTE_CHAT_COMPLETIONS))
            .bearer_auth(bearer)
            .json(&body_for(Some(json!(model))))
            .send()
    };

    // Each model answers from its own backend; another model is a 404, and
    // so is a route that needs the one model of a single-model process.
    let response = chat("sk-live-customer", ALPHA).await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    assert_eq!(
        response.json::<Value>().await.unwrap()["choices"][0]["message"]["content"],
        "hi"
    );
    let response = chat("test-token", BETA).await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let response = chat("test-token", GAMMA).await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::NOT_FOUND);
    assert_eq!(
        response.json::<Value>().await.unwrap()["error"]["code"],
        "model_not_found"
    );
    let response = client
        .post(url(routes::ROUTE_EMBEDDINGS))
        .bearer_auth("test-token")
        .json(&json!({"model": ALPHA, "input": "x"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::NOT_FOUND);

    let models: Value = client
        .get(url(routes::ROUTE_V1_MODELS))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        models["data"],
        json!([
            {
                "id": ALPHA,
                "name": "Alpha",
                "capacity": [{"type": "concurrency", "unit": "request", "value": 4}],
                "discount_to_user": 0.3
            },
            {"id": BETA, "name": "Beta"}
        ])
    );

    // `/healthz`: the verdict for everyone, the models for the operator.
    let health = client.get(url(routes::ROUTE_HEALTHZ)).send().await.unwrap();
    assert_eq!(health.status(), reqwest::StatusCode::OK);
    assert_eq!(
        health.json::<Value>().await.unwrap(),
        json!({"status": "ok", "checks": {"dstack": "skipped", "backend": "ok"}})
    );
    let health: Value = client
        .get(url(routes::ROUTE_HEALTHZ))
        .bearer_auth("test-token")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        health["models"],
        json!([{"id": ALPHA, "backend": "ok"}, {"id": BETA, "backend": "ok"}])
    );

    // The customer's request was billed as alpha, at alpha's discount.
    let reports = usage_reports(&cloud, 1).await;
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0]["model"], ALPHA);
    assert_eq!(reports[0]["discount_to_user"].as_f64(), Some(0.3));

    // Every model's health checker and alpha's engine poller run in the
    // real process, and the scrape tells the models apart.
    let mut rendered = String::new();
    let waited_for = [
        "backend_pool_healthy{model=\"example/alpha\"} 1",
        "backend_pool_healthy{model=\"example/beta\"} 1",
        "backend_engine_running{backend=\"0\",model=\"example/alpha\"} 3",
        "inference_proxy_usage_reports_total{outcome=\"accepted\"",
    ];
    for _ in 0..300 {
        rendered = client
            .get(url(routes::ROUTE_METRICS))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        if waited_for.iter().all(|series| rendered.contains(series)) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    for expected in waited_for.into_iter().chain([
        "admission_budget{model=\"example/alpha\"} 4",
        "request_model_match_total{result=\"exact\"} 2",
        "request_model_match_total{result=\"other\"} 1",
        "http_errors_total{error_type=\"model_not_found\"} 1",
        // The HTTP metrics middleware is part of what is served.
        "http_requests_total{method=\"POST\",endpoint=\"/v1/chat/completions\",status=\"200\"} 2",
        "http_requests_total{method=\"POST\",endpoint=\"/v1/chat/completions\",status=\"404\"} 1",
    ]) {
        assert!(rendered.contains(expected), "{expected}: {rendered}");
    }
    // The process itself is no lane: no admission series without a model.
    for series in series(&rendered) {
        if series.starts_with("admission_") || series.starts_with("backend_pool_") {
            assert!(series.contains("model=\""), "{series}");
        }
    }

    // alpha's bearer and priority went to alpha's inference requests and
    // nowhere else: not to the probes, not to beta, not to cloud-api.
    let inference = requests_to(&alpha, routes::ROUTE_CHAT_COMPLETIONS).await;
    assert_eq!(inference.len(), 1);
    assert_eq!(
        bearer_of(&inference[0]).as_deref(),
        Some("Bearer alpha-secret")
    );
    assert_eq!(
        inference[0].headers.get(priority::PRIORITY_HEADER).unwrap(),
        "-1"
    );
    let probes: Vec<_> = requests_to(&alpha, "/healthz")
        .await
        .into_iter()
        .chain(requests_to(&alpha_engine, "/v1/metrics").await)
        .collect();
    assert!(probes.len() >= 3, "{}", probes.len());
    for request in probes
        .iter()
        .chain(&beta.received_requests().await.unwrap())
        .chain(&cloud.received_requests().await.unwrap())
    {
        let raw = format!(
            "{:?}{}",
            request.headers,
            String::from_utf8_lossy(&request.body)
        );
        assert!(!raw.contains("alpha-secret"), "{}", request.url);
        assert!(request.headers.get(priority::PRIORITY_HEADER).is_none());
    }

    // What the process says at startup, and what it must not say.
    let starting = binary.logged("Starting vllm-proxy-rs");
    assert_eq!(starting.len(), 1);
    assert!(starting[0].get("model").is_none(), "{}", starting[0]);
    let serving = binary.logged("Serving model");
    let served: Vec<_> = serving.iter().map(|line| line["model"].clone()).collect();
    assert_eq!(served, [ALPHA, BETA]);
    assert_eq!(serving[0]["backend_token"], true);
    assert_eq!(serving[0]["engine_probes"], true);
    assert_eq!(serving[0]["admission_max_inflight"], 4);
    assert_eq!(serving[1]["backend_token"], false);
    let enabled = binary.logged("Model list enabled");
    assert_eq!(enabled.len(), 1);
    assert_eq!(enabled[0]["models"], 2);
    assert_eq!(binary.logged("Rate limiter configured").len(), 1);
    let log = binary.log();
    for secret in [
        "alpha-secret",
        "usage-secret",
        "test-token",
        "sk-live-customer",
    ] {
        assert!(!log.contains(secret), "{secret} in the log");
    }
    alpha.verify().await;
    beta.verify().await;
}

/// Start the binary with a list it must refuse, and return what it printed
/// before it exited. One that comes up instead fails the test.
async fn refused_at_startup(list: &Value, env: &[(&str, &str)]) -> String {
    let port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };
    let mut list_file = tempfile::NamedTempFile::new().unwrap();
    list_file.write_all(list.to_string().as_bytes()).unwrap();
    let log = tempfile::NamedTempFile::new().unwrap();
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_vllm-proxy-rs"))
        .env_clear()
        .envs([
            ("TOKEN", "test-token"),
            ("NON_TEE_DEPLOYMENT", "1"),
            ("DEV", "1"),
            ("GPU_NO_HW_MODE", "1"),
            ("LISTEN_ADDR", "127.0.0.1"),
            ("VLLM_PROXY_IMAGE_VALIDATION_DISABLED", "1"),
            (
                "VLLM_PROXY_MODELS_DOCUMENT_URL",
                "http://catalog.invalid/v1/models",
            ),
        ])
        .env("LISTEN_PORT", port.to_string())
        .env(model_list::MODEL_LIST_FILE_ENV, list_file.path())
        .envs(env.iter().copied())
        .stdin(std::process::Stdio::null())
        .stdout(log.reopen().unwrap())
        .stderr(log.reopen().unwrap())
        .spawn()
        .expect("the binary starts");
    for _ in 0..400 {
        if let Some(status) = child.try_wait().unwrap() {
            let printed = std::fs::read_to_string(log.path()).unwrap();
            assert!(!status.success(), "{list}: {printed}");
            return printed;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let _ = child.kill();
    let _ = child.wait();
    panic!("the binary did not refuse {list}");
}

/// `main` itself with a `reasoning_effort_map`: served as written, or not
/// started at all.
#[tokio::test]
async fn the_binary_applies_a_reasoning_effort_map_and_refuses_one_it_cannot_serve() {
    let alpha = MockServer::start().await;
    mount_completions(&alpha, CHAT, 2).await;
    let cloud = cloud_api("sk-live-customer").await;
    let (alpha_url, cloud_url) = (alpha.uri(), cloud.uri());
    let env = [
        ("CLOUD_API_URL", cloud_url.as_str()),
        ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
        ("VLLM_BACKEND_TOKEN_ALPHA", "alpha-secret"),
    ];
    let list = |extra: Value| {
        let mut entry = json!({
            "id": ALPHA,
            "backend_urls": [alpha_url],
            "backend_token_env": "VLLM_BACKEND_TOKEN_ALPHA"
        });
        entry
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        json!({"models": [entry, {"id": BETA, "backend_urls": ["http://beta.invalid"]}]})
    };

    for (extra, expected) in [
        // A chain.
        (
            json!({"reasoning_effort_map": {"high": "xhigh", "xhigh": "max"}}),
            "\"high\" becomes \"xhigh\", which is itself a key",
        ),
        // An empty key, an empty value.
        (
            json!({"reasoning_effort_map": {"": "xhigh"}}),
            "every key and value must be 1 to 32 characters",
        ),
        (
            json!({"reasoning_effort_map": {"high": ""}}),
            "every key and value must be 1 to 32 characters",
        ),
        // Against the off handling: an off value as a key, the model's off
        // effort as a key, an off value that is not the model's as a target.
        (
            json!({"reasoning_effort_map": {"none": "low"}}),
            "\"none\" cannot be a key",
        ),
        (
            json!({"reasoning_off_effort": "low", "reasoning_effort_map": {"low": "medium"}}),
            "\"low\" cannot be a key: it is this model's `reasoning_off_effort`",
        ),
        (
            json!({"reasoning_off_effort": "low", "reasoning_effort_map": {"high": "none"}}),
            "\"high\" cannot become \"none\"",
        ),
        // Not an object of strings.
        (
            json!({"reasoning_effort_map": {"high": ["xhigh"]}}),
            "not a valid model list",
        ),
    ] {
        let printed = refused_at_startup(&list(extra.clone()), &env).await;
        assert!(
            printed.contains("VLLM_PROXY_MODEL_LIST_FILE (") && printed.contains(expected),
            "{extra}: {printed}"
        );
        assert!(!printed.contains("Serving model"), "{extra}: {printed}");
        assert!(!printed.contains("alpha-secret"), "{printed}");
    }
    // Nothing was asked of a backend by a process that did not start.
    assert!(alpha.received_requests().await.unwrap().is_empty());

    let binary = Binary::start(
        &list(json!({
            "reasoning_off_effort": "low",
            "reasoning_effort_map": {"high": "xhigh"}
        })),
        &[
            env[0],
            env[1],
            env[2],
            (
                "VLLM_PROXY_MODELS_DOCUMENT_URL",
                "http://catalog.invalid/v1/models",
            ),
            ("HEALTH_CHECK_INTERVAL_SECS", "3600"),
        ],
    )
    .await;
    let client = reqwest::Client::new();
    for reasoning in [
        json!({"reasoning_effort": "high"}),
        json!({"reasoning": {"effort": "high"}}),
    ] {
        let mut body = body_for(Some(json!(ALPHA)));
        body.as_object_mut()
            .unwrap()
            .extend(reasoning.as_object().unwrap().clone());
        let response = client
            .post(format!("{}{CHAT}", binary.base))
            .bearer_auth("test-token")
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
    }
    let sent = requests_to(&alpha, CHAT).await;
    assert_eq!(sent.len(), 2);
    for request in &sent {
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["reasoning_effort"], "xhigh", "{body}");
        assert!(
            !String::from_utf8_lossy(&request.body).contains("\"high\""),
            "{body}"
        );
    }
    let body: Value = serde_json::from_slice(&sent[1].body).unwrap();
    assert_eq!(body["reasoning"]["effort"], "xhigh", "{body}");

    let rendered = client
        .get(format!("{}{}", binary.base, routes::ROUTE_METRICS))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        rendered.contains(
            "inference_proxy_model_reasoning_effort_mapped_total{effort=\"xhigh\",model=\"example/alpha\"} 2"
        ),
        "{rendered}"
    );
    let serving = binary.logged("Serving model");
    assert_eq!(serving[0]["reasoning_effort_map"], r#"{"high": "xhigh"}"#);
    assert_eq!(serving[1]["reasoning_effort_map"], "{}");
    alpha.verify().await;
}

/// `main` itself with `merge_system_messages`: served as written, or not
/// started at all.
#[tokio::test]
async fn the_binary_merges_system_messages_and_refuses_a_value_that_is_not_a_boolean() {
    let alpha = MockServer::start().await;
    mount_completions(&alpha, CHAT, 2).await;
    let alpha_url = alpha.uri();
    let list = |value: Value| {
        json!({"models": [
            {"id": ALPHA, "backend_urls": [alpha_url], "merge_system_messages": value},
            {"id": BETA, "backend_urls": ["http://beta.invalid"]}
        ]})
    };

    for value in [
        json!("true"),
        json!("false"),
        json!(1),
        json!(null),
        json!([true]),
        json!({"enabled": true}),
    ] {
        let printed = refused_at_startup(&list(value.clone()), &[]).await;
        assert!(
            printed.contains("VLLM_PROXY_MODEL_LIST_FILE (")
                && printed.contains("not a valid model list")
                && printed.contains("expected a boolean"),
            "{value}: {printed}"
        );
        assert!(!printed.contains("Serving model"), "{value}: {printed}");
    }
    // Nothing was asked of a backend by a process that did not start.
    assert!(alpha.received_requests().await.unwrap().is_empty());

    let binary = Binary::start(
        &list(json!(true)),
        &[
            (
                "VLLM_PROXY_MODELS_DOCUMENT_URL",
                "http://catalog.invalid/v1/models",
            ),
            ("HEALTH_CHECK_INTERVAL_SECS", "3600"),
        ],
    )
    .await;
    let client = reqwest::Client::new();
    let user = json!({"role": "user", "content": "hello"});
    let late = json!([system(FIRST_PROMPT), user, system(SECOND_PROMPT)]);
    let in_place = json!([system(FIRST_PROMPT), user]);
    for messages in [&late, &in_place] {
        let response = client
            .post(format!("{}{CHAT}", binary.base))
            .bearer_auth("test-token")
            .json(&json!({"model": ALPHA, "messages": messages}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
    }
    let sent = requests_to(&alpha, CHAT).await;
    assert_eq!(sent.len(), 2);
    let body: Value = serde_json::from_slice(&sent[0].body).unwrap();
    assert_eq!(
        body["messages"],
        json!([system(format!("{FIRST_PROMPT}\n\n{SECOND_PROMPT}")), user]),
        "{body}"
    );
    let body: Value = serde_json::from_slice(&sent[1].body).unwrap();
    assert_eq!(body["messages"], in_place, "{body}");

    let rendered = client
        .get(format!("{}{}", binary.base, routes::ROUTE_METRICS))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        rendered.contains(&format!("{MERGED}{{model=\"example/alpha\"}} 1")),
        "{rendered}"
    );
    let serving = binary.logged("Serving model");
    assert_eq!(serving[0]["merge_system_messages"], true);
    assert_eq!(serving[1]["merge_system_messages"], false);
    let log = binary.log();
    for prompt in [FIRST_PROMPT, SECOND_PROMPT] {
        assert!(!log.contains(prompt), "{prompt} in the log");
    }
    alpha.verify().await;
}

// ---------------------------------------------------------------------------
// Usage report delivery (`VLLM_PROXY_USAGE_REPORT_*`)
// ---------------------------------------------------------------------------

/// The delivery series follow the rule of the usage-report series that were
/// there before them: `model` in list mode, no such label for one model.
#[tokio::test]
async fn usage_report_delivery_series_carry_the_model_label_in_list_mode_only() {
    let lane = [
        ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
        ("VLLM_PROXY_USAGE_REPORT_TIMEOUT_SECS", "30"),
        ("VLLM_PROXY_USAGE_REPORT_MAX_ATTEMPTS", "5"),
        ("VLLM_PROXY_USAGE_REPORT_INITIAL_BACKOFF_MS", "5000"),
        ("VLLM_PROXY_USAGE_REPORT_DEADLINE_SECS", "300"),
        ("VLLM_PROXY_USAGE_REPORT_MAX_IN_FLIGHT", "8"),
    ];
    for listed in [false, true] {
        let backend = MockServer::start().await;
        mount_completions(&backend, routes::ROUTE_CHAT_COMPLETIONS, 1).await;
        let cloud = cloud_api("sk-live-customer").await;
        let recorder = PrometheusBuilder::new().build_recorder();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let (backend_url, cloud_url) = (backend.uri(), cloud.uri());
        let mut env = lane.to_vec();
        env.push(("CLOUD_API_URL", cloud_url.as_str()));
        let gateway = if listed {
            start_list(
                &json!({"models": [{"id": ALPHA, "backend_urls": [backend_url]}]}),
                &env,
                Some(recorder.handle()),
            )
        } else {
            env.extend([
                ("MODEL_NAME", ALPHA),
                ("VLLM_BACKEND_URLS", backend_url.as_str()),
            ]);
            start_single(&env, Some(recorder.handle()))
        };
        // One delivery for the process, with the settings of its environment.
        let policy = gateway.state.usage_report_delivery.policy();
        assert_eq!(policy, &gateway.state.config.usage_report);
        assert_eq!((policy.max_attempts, policy.max_in_flight), (5, 8));

        let customer = post(
            routes::ROUTE_CHAT_COMPLETIONS,
            Some("sk-live-customer"),
            &body_for(Some(json!(ALPHA))),
        );
        let response = gateway.app.clone().oneshot(customer).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        json_body(response).await;
        let drained = gateway
            .state
            .usage_report_delivery
            .drain(Duration::from_secs(30))
            .await;
        assert_eq!(drained.left(), 0);
        assert_eq!(usage_reports(&cloud, 1).await.len(), 1);

        let response = gateway
            .app
            .clone()
            .oneshot(get(routes::ROUTE_METRICS))
            .await
            .unwrap();
        let rendered = text_body(response).await;
        let usage: Vec<String> = series(&rendered)
            .into_iter()
            .filter(|series| series.starts_with("inference_proxy_usage_report"))
            .collect();
        for family in [
            "inference_proxy_usage_reports_total{outcome=\"accepted\"",
            "inference_proxy_usage_report_duration_seconds_count{outcome=\"accepted\"",
            "inference_proxy_usage_report_attempts_total{outcome=\"accepted\"",
            "inference_proxy_usage_report_time_to_accepted_seconds_count",
            "inference_proxy_usage_reports_in_flight",
        ] {
            assert!(
                usage.iter().any(|series| series.starts_with(family)),
                "{family} missing: {usage:#?}"
            );
        }
        for series in &usage {
            let (_, had_model) = without_model(series);
            assert_eq!(had_model, listed, "{series}");
            assert_eq!(
                series.contains("model=\"example/alpha\""),
                listed,
                "{series}"
            );
        }
        backend.verify().await;
    }
}

/// `main` at shutdown. With a drain time, a usage report the billing API has
/// not answered yet is waited for after SIGTERM, and the process says so.
/// With no usage-report setting it exits at once, as it always has.
#[cfg(unix)]
#[tokio::test]
async fn the_binary_waits_for_pending_usage_reports_at_shutdown_only_when_told_to() {
    const ACCEPTED: &str = "Direct-key usage report accepted by Cloud API";
    const RETRYING: &str = "Usage report attempt failed, retrying";
    const DRAINED: &str = "Usage reports drained before shutdown";
    for configured in [true, false] {
        let backend = MockServer::start().await;
        mount_completions(&backend, routes::ROUTE_CHAT_COMPLETIONS, 1).await;
        // A cloud-api whose usage intake takes its time, after one failure
        // for the process that retries.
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
        if configured {
            Mock::given(method("POST"))
                .and(path("/v1/internal/usage"))
                .respond_with(ResponseTemplate::new(503))
                .up_to_n_times(1)
                .mount(&cloud)
                .await;
        }
        Mock::given(method("POST"))
            .and(path("/v1/internal/usage"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_millis(2_500)))
            .mount(&cloud)
            .await;
        let (cloud_url, catalog_url) = (cloud.uri(), format!("{}/v1/models", cloud.uri()));
        let mut env = vec![
            ("CLOUD_API_URL", cloud_url.as_str()),
            ("CLOUD_API_USAGE_TOKEN", "usage-secret"),
            ("VLLM_PROXY_MODELS_DOCUMENT_URL", catalog_url.as_str()),
        ];
        if configured {
            env.extend([
                ("VLLM_PROXY_USAGE_REPORT_MAX_ATTEMPTS", "3"),
                ("VLLM_PROXY_USAGE_REPORT_INITIAL_BACKOFF_MS", "20"),
                ("VLLM_PROXY_USAGE_REPORT_MAX_IN_FLIGHT", "4"),
                ("VLLM_PROXY_USAGE_REPORT_SHUTDOWN_DRAIN_SECS", "30"),
            ]);
        }
        let mut binary = Binary::start(
            &json!({"models": [{"id": ALPHA, "backend_urls": [backend.uri()]}]}),
            &env,
        )
        .await;

        // A customer request is answered while its report is on its way.
        {
            let response = reqwest::Client::new()
                .post(format!("{}{}", binary.base, routes::ROUTE_CHAT_COMPLETIONS))
                .bearer_auth("sk-live-customer")
                .json(&body_for(Some(json!(ALPHA))))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), reqwest::StatusCode::OK);
            response.bytes().await.unwrap();
        }
        // The attempt the intake is slow to answer is in flight: the first
        // one, or the retry after the 503.
        let attempts = if configured { 2 } else { 1 };
        let reports = requests_to_eventually(&cloud, "/v1/internal/usage", attempts).await;
        assert!(binary.logged(ACCEPTED).is_empty());

        binary.terminate().await;

        let log = binary.log();
        let at = |message: &str| log.find(message);
        assert_eq!(binary.logged("Server shut down").len(), 1, "{log}");
        if configured {
            // The retry carried the bytes of the first attempt.
            assert_eq!(reports[0].body, reports[1].body);
            // The report was accepted after the signal and before the exit.
            let accepted = binary.logged(ACCEPTED);
            assert_eq!(accepted.len(), 1, "{log}");
            assert_eq!(accepted[0]["attempts"], 2);
            // The line a report has always ended with keeps its log target.
            let targets: Vec<Value> = log
                .lines()
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .filter(|line| line["fields"]["message"] == ACCEPTED)
                .map(|mut line| line["target"].take())
                .collect();
            assert_eq!(targets, ["vllm_proxy_rs::proxy"]);
            let drained = binary.logged(DRAINED);
            assert_eq!(drained.len(), 1, "{log}");
            assert_eq!(drained[0]["pending"], 1);
            assert!(at("Shutdown signal received") < at(ACCEPTED), "{log}");
            assert!(at(ACCEPTED) < at(DRAINED), "{log}");
            assert!(at(DRAINED) < at("Server shut down"), "{log}");
            assert_eq!(binary.logged("Usage report delivery configured").len(), 1);
            // A failed attempt is logged with ids, labels and numbers only.
            let retrying = binary.logged(RETRYING);
            assert_eq!(retrying.len(), 1, "{log}");
            let fields: BTreeSet<&str> = retrying[0]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            assert_eq!(
                fields,
                BTreeSet::from([
                    "message",
                    "request_id",
                    "org_id",
                    "workspace_id",
                    "api_key_id",
                    "model",
                    "status",
                    "duration_ms",
                    "auth_path",
                    "ingress_route",
                    "outcome",
                    "attempt",
                    "max_attempts",
                    "retry_in_ms",
                ])
            );
            assert_eq!(retrying[0]["status"], "503 Service Unavailable");
            assert_eq!(retrying[0]["outcome"], "http_5xx");
        } else {
            // Nothing was waited for and nothing new was said.
            let accepted = binary.logged(ACCEPTED);
            assert!(accepted.is_empty(), "{log}");
            assert!(!log.contains("Usage reports"), "{log}");
            assert!(!log.contains("Usage report delivery"), "{log}");
        }
        // No secret and nothing of the request's content in the log.
        for unwanted in ["usage-secret", "sk-live-customer", "hello"] {
            assert!(!log.contains(unwanted), "{unwanted} in the log");
        }
        backend.verify().await;
    }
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
