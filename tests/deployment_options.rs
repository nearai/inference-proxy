//! Settings a deployment can turn on (request priority, organization
//! allowlist, content-part policy, non-TEE route hiding, queue-full mapping,
//! connection fail-over, the bound per backend), what the proxy does without
//! them, and how it opens and ends a stream.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::middleware;
use http_body_util::BodyExt;
use tower::ServiceExt;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use vllm_proxy_rs::*;

#[derive(Default)]
struct ProxyOptions {
    /// Mock cloud-api base URL, for `sk-` key requests.
    cloud_api_url: Option<String>,
    backend_health_path: Option<String>,
    non_tee_deployment: bool,
    map_queue_full_to_429: bool,
    rejected_content_part_types: Vec<String>,
    disabled_routes: Vec<String>,
    allowed_org_ids: Vec<String>,
    stream_idle_timeout_secs: u64,
    /// Backend base URLs; empty = just the mock server.
    backend_urls: Vec<String>,
    backend_conversation_affinity: bool,
    backend_connect_failover: bool,
    /// `VLLM_BACKEND_MAX_INFLIGHT`.
    backend_max_inflight: Option<u32>,
    /// `CLOUD_API_USAGE_TOKEN`: without it usage reports are skipped.
    cloud_api_usage_token: Option<String>,
}

fn build_proxy(mock_url: &str, options: ProxyOptions) -> axum::Router {
    build_proxy_with_state(mock_url, options).0
}

fn build_proxy_with_state(mock_url: &str, options: ProxyOptions) -> (axum::Router, AppState) {
    let base = mock_url.trim_end_matches('/');
    let backend_urls = if options.backend_urls.is_empty() {
        vec![mock_url.to_string()]
    } else {
        options.backend_urls.clone()
    };
    let config = config::Config {
        replica_state: None,
        model_name: "test-model".to_string(),
        tokens: vec!["test-token".to_string()],
        token_labels: vec![],
        vllm_base_url: mock_url.to_string(),
        chat_completions_url: format!("{base}/v1/chat/completions"),
        completions_url: format!("{base}/v1/completions"),
        tokenize_url: format!("{base}/tokenize"),
        metrics_url: format!("{base}/metrics"),
        models_url: format!("{base}/v1/models"),
        images_url: format!("{base}/v1/images/generations"),
        images_edits_url: format!("{base}/v1/images/edits"),
        transcriptions_url: format!("{base}/v1/audio/transcriptions"),
        embeddings_url: format!("{base}/v1/embeddings"),
        rerank_url: format!("{base}/v1/rerank"),
        score_url: format!("{base}/v1/score"),
        max_keepalive: 5,
        pool_idle_timeout_secs: 60,
        max_request_size: 1024 * 1024,
        max_image_request_size: 5 * 1024 * 1024,
        max_audio_request_size: 10 * 1024 * 1024,
        image_validation_enabled: false,
        image_validation_timeout_secs: 5,
        image_validation_max_bytes: 8192,
        image_validation_max_concurrency: 8,
        image_validation_allow_private_hosts: false,
        image_validation_allowed_domains: Vec::new(),
        image_validation_reject_non_rgb_images: false,
        image_validation_reject_single_channel_images: false,
        media_inline: Default::default(),
        chat_cache_expiration_secs: 1200,
        attestation_cache_ttl_secs: 300,
        attestation_max_inflight: 5,
        dev_mode: true,
        gpu_no_hw_mode: true,
        git_rev: "test-rev".to_string(),
        rate_limit_per_second: 100,
        rate_limit_burst_size: 200,
        rate_limit_trusted_proxies: Vec::new(),
        cloud_api_url: options.cloud_api_url.clone(),
        cloud_api_auth_max_attempts: 1,
        cloud_api_auth_initial_backoff_ms: 0,
        cloud_api_auth_timeout_secs: 5,
        cloud_api_usage_token: options.cloud_api_usage_token.clone(),
        compose_manager_url: None,
        tls_cert_path: None,
        timeout_secs: 30,
        stream_idle_timeout_secs: options.stream_idle_timeout_secs,
        timeout_tokenize_secs: 5,
        openai_chat_compatibility_check_enabled: false,
        startup_check_retries: 1,
        startup_check_retry_delay_secs: 0,
        startup_check_timeout_secs: 5,
        backend_urls: backend_urls.clone(),
        vllm_data_parallel_size: None,
        backend_conversation_affinity: options.backend_conversation_affinity,
        backend_affinity_max_imbalance: 8,
        health_check_interval_secs: 5,
        health_check_max_failures: 3,
        health_check_timeout_secs: 3,
        images_url_override: None,
        images_edits_url_override: None,
        transcriptions_url_override: None,
        rerank_url_override: None,
        score_url_override: None,
        rerank_limits: Default::default(),
        ohttp_enabled: false,
        ohttp_max_inflight: 0,
        ohttp_buffer_budget: 256 * 1024 * 1024,
        ohttp_max_response_size: 32 * 1024 * 1024,
        listen_port: 8000,
        listen_addr: "127.0.0.1".to_string(),
        backend_health_path: options
            .backend_health_path
            .unwrap_or_else(|| "/health".to_string()),
        non_tee_deployment: options.non_tee_deployment,
        map_queue_full_to_429: options.map_queue_full_to_429,
        priority_lower_first: false,
        priority_size_tiers: None,
        rejected_content_part_types: options.rejected_content_part_types,
        disabled_routes: options.disabled_routes,
        backend_lora: None,
        strict_request_model: false,
        request_guard: Default::default(),
        allowed_org_ids: options.allowed_org_ids,
        backend_connect_failover: options.backend_connect_failover,
        backend_max_inflight: options.backend_max_inflight,
        dstack_socket_path: "/nonexistent/dstack.sock".to_string(),
        gpu_evidence_delegate_url: None,
        gpu_evidence_delegate_timeout_secs: 30,
        web_context_search_api_key: None,
        web_context_search_url: None,
        agent_loop_max_iterations: 5,
        web_context_search_timeout_secs: 30,
        min_e2ee_version: 1,
    };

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
    let ecdsa = signing::EcdsaContext::from_key_bytes(&ecdsa_key).unwrap();
    let ed25519 = signing::Ed25519Context::from_key_bytes(&ed25519_key).unwrap();
    let signing_pair = signing::SigningPair { ecdsa, ed25519 };
    let metrics_handle = metrics_exporter_prometheus::PrometheusBuilder::new()
        .build_recorder()
        .handle();

    let backend_pool = Arc::new(backend_pool::BackendPool::new(backend_urls));
    let backend_affinity = Arc::new(backend_affinity::BackendConversationAffinity::new(
        config.backend_conversation_affinity,
        backend_pool.len(),
        config.backend_affinity_max_imbalance,
        1_200,
    ));
    let state = AppState {
        ephemeral_signers: None,
        api_key_cache: Default::default(),
        rerank_limiter: Default::default(),
        config: Arc::new(config),
        signing: Arc::new(signing_pair),
        cache: Arc::new(cache::ChatCache::new("test-model", 1200)),
        attestation_cache: Arc::new(attestation::AttestationCache::new(300)),
        http_client: reqwest::Client::new(),
        metrics_handle,
        tls_cert_fingerprint: Arc::new(
            attestation::TlsCertTracker::new(None).expect("tracker for None path"),
        ),
        backend_pool,
        ohttp_gateway: None,
        ohttp_attestation_ed25519: None,
        vllm_dp_affinity: Arc::new(vllm_dp_affinity::VllmDpAffinity::new(None, 1_200)),
        backend_affinity,
        e2ee_replay_cache: Arc::new(vllm_proxy_rs::encryption::E2eeReplayCache::new()),
    };
    let rate_limit_state = rate_limit::RateLimitState {
        limiter: rate_limit::build_rate_limiter(100, 200),
        trusted_proxies: Vec::new().into(),
    };
    let router = routes::build_router_with_disabled(&state.config.disabled_routes)
        .layer(middleware::from_fn(rate_limit::rate_limit_middleware))
        .layer(axum::Extension(rate_limit_state))
        .layer(middleware::from_fn(request_id_middleware))
        .with_state(state.clone());
    (router, state)
}

fn chat_request(body: serde_json::Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("authorization", "Bearer test-token")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap()
}

const COMPLETION_ROUTES: [&str; 2] = [routes::ROUTE_CHAT_COMPLETIONS, routes::ROUTE_COMPLETIONS];
async fn call(app: axum::Router, route: &str) -> axum::response::Response {
    let mut request = chat_request(serde_json::json!({"messages": [], "prompt": "hello"}));
    *request.uri_mut() = route.parse().unwrap();
    app.oneshot(request).await.unwrap()
}
fn chat_completion_json() -> serde_json::Value {
    serde_json::json!({
        "id": "chatcmpl-gw-1",
        "object": "chat.completion",
        "model": "test-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
    })
}

async fn json_body(response: axum::response::Response) -> serde_json::Value {
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| panic!("non-JSON body: {}", String::from_utf8_lossy(&bytes)))
}

// ---------------------------------------------------------------------------
// What reaches the backend: no caller token, a name for every `json_schema`
// ---------------------------------------------------------------------------

#[tokio::test]
async fn missing_json_schema_name_is_defaulted_before_backend_validation() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(wiremock::matchers::body_partial_json(serde_json::json!({
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "schema": {"type": "object"}
                }
            }
        })))
        .respond_with(ResponseTemplate::new(400).set_body_json(serde_json::json!({
            "error": {"message": "json_schema.name is required"}
        })))
        .expect(0)
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(wiremock::matchers::body_partial_json(serde_json::json!({
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "response_schema",
                    "schema": {"type": "object"}
                }
            }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .with_priority(1)
        .expect(1)
        .mount(&mock)
        .await;

    let app = build_proxy(&mock.uri(), ProxyOptions::default());
    let response = app
        .oneshot(chat_request(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": {"type": "object"}}
            }
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let received = mock.received_requests().await.unwrap();
    assert_eq!(received.len(), 1);
    assert!(received[0].headers.get("authorization").is_none());
    let forwarded: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
    assert_eq!(
        forwarded["response_format"],
        serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "response_schema",
                "schema": {"type": "object"}
            }
        })
    );
}

#[tokio::test]
async fn missing_json_schema_name_is_defaulted_on_streaming_requests() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(wiremock::matchers::body_partial_json(serde_json::json!({
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "response_schema",
                    "schema": {"type": "object"}
                }
            }
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string("data: {\"id\":\"chatcmpl-stream\"}\n\ndata: [DONE]\n\n"),
        )
        .expect(1)
        .mount(&mock)
        .await;

    let app = build_proxy(&mock.uri(), ProxyOptions::default());
    let response = app
        .oneshot(chat_request(serde_json::json!({
            "model": "test-model",
            "stream": true,
            "messages": [{"role": "user", "content": "hello"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": {"type": "object"}}
            }
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert!(String::from_utf8_lossy(&body).contains("data: [DONE]"));
}

#[tokio::test]
async fn no_authorization_reaches_the_backend() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("authorization", "Bearer test-token"))
        .respond_with(ResponseTemplate::new(500))
        .expect(0)
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .expect(1)
        .mount(&mock)
        .await;

    let app = build_proxy(&mock.uri(), ProxyOptions::default());
    let response = app
        .oneshot(chat_request(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}]
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

// ---------------------------------------------------------------------------
// Request priority: trusted callers set it by header, everyone else gets 0
// ---------------------------------------------------------------------------

fn chat_request_with(token: &str, priority_header: Option<&str>) -> Request<Body> {
    let mut builder = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("authorization", format!("Bearer {token}"))
        .header("content-type", "application/json");
    if let Some(value) = priority_header {
        builder = builder.header(priority::PRIORITY_HEADER, value);
    }
    // A client-supplied priority is always overwritten.
    builder
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "test-model",
                "priority": 999,
                "messages": [{"role": "user", "content": "hello"}]
            }))
            .unwrap(),
        ))
        .unwrap()
}

fn expect_priority(value: i64) -> Mock {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(wiremock::matchers::body_partial_json(
            serde_json::json!({"priority": value}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .expect(1)
}

#[tokio::test]
async fn trusted_caller_sets_priority_by_header_everything_else_is_zero() {
    let mock = MockServer::start().await;
    // Requests below use the proxy's config token, i.e. a trusted caller.
    for (header_value, expected) in [
        (Some("-1"), -1),
        (None, 0),         // no header: the default
        (Some("abc"), 0),  // garbage falls back to the default
        (Some("5000"), 0), // out of bounds too
    ] {
        expect_priority(expected).mount(&mock).await;
        let app = build_proxy(&mock.uri(), ProxyOptions::default());
        let response = app
            .oneshot(chat_request_with("test-token", header_value))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "header={header_value:?}");
        mock.verify().await;
        mock.reset().await;
    }
}

#[tokio::test]
async fn customer_key_cannot_set_priority() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "valid": true, "organization_id": "org", "workspace_id": "ws", "api_key_id": "k"
        })))
        .mount(&mock)
        .await;
    for header_value in [Some("5"), Some("-1"), None] {
        expect_priority(0).mount(&mock).await;
        let app = build_proxy(
            &mock.uri(),
            ProxyOptions {
                cloud_api_url: Some(mock.uri()),
                cloud_api_usage_token: Some("test-usage-token".to_string()),
                ..Default::default()
            },
        );
        let response = app
            .oneshot(chat_request_with("sk-live-customer", header_value))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "header={header_value:?}");
        mock.verify().await;
        mock.reset().await;
        Mock::given(method("POST"))
            .and(path("/v1/check_api_key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "valid": true, "organization_id": "org", "workspace_id": "ws", "api_key_id": "k"
            })))
            .mount(&mock)
            .await;
    }
}

#[tokio::test]
async fn completions_route_gets_priority_too() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/completions"))
        .and(wiremock::matchers::body_partial_json(
            serde_json::json!({"priority": -1}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "cmpl-1", "object": "text_completion", "model": "test-model",
            "choices": [{"index": 0, "text": "hi", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        })))
        .expect(1)
        .mount(&mock)
        .await;
    let app = build_proxy(&mock.uri(), ProxyOptions::default());
    let request = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("authorization", "Bearer test-token")
        .header("content-type", "application/json")
        .header(priority::PRIORITY_HEADER, "-1")
        .body(Body::from(
            serde_json::to_vec(
                &serde_json::json!({"model": "test-model", "prompt": "hi", "priority": 3}),
            )
            .unwrap(),
        ))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    mock.verify().await;
}

// ---------------------------------------------------------------------------
// VLLM_PROXY_ALLOWED_ORG_IDS: only keys of the listed organizations
// ---------------------------------------------------------------------------

async fn mount_key_check(mock: &MockServer, key: &str, org: Option<&str>) {
    let mut body = serde_json::json!({"valid": true, "workspace_id": "ws", "api_key_id": "k"});
    if let Some(org) = org {
        body["organization_id"] = serde_json::json!(org);
    }
    // The proxy presents the customer key as the bearer of the check call.
    let bearer = format!("Bearer {key}");
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .and(header("authorization", bearer.as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .mount(mock)
        .await;
}

#[tokio::test]
async fn org_allowlist_admits_listed_keys_and_refuses_others() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .expect(2) // the listed key and the config token
        .mount(&mock)
        .await;
    mount_key_check(&mock, "sk-live-listed", Some("org-listed")).await;
    mount_key_check(&mock, "sk-live-other", Some("org-other")).await;
    mount_key_check(&mock, "sk-live-noorg", None).await;

    let app = build_proxy(
        &mock.uri(),
        ProxyOptions {
            cloud_api_url: Some(mock.uri()),
            cloud_api_usage_token: Some("test-usage-token".to_string()),
            allowed_org_ids: vec!["org-listed".to_string()],
            ..Default::default()
        },
    );
    for (token, expected) in [
        ("sk-live-listed", StatusCode::OK),
        ("sk-live-other", StatusCode::FORBIDDEN),
        ("sk-live-noorg", StatusCode::FORBIDDEN),
        ("test-token", StatusCode::OK), // config token: operators are not gated
    ] {
        let response = app
            .clone()
            .oneshot(chat_request_with(token, None))
            .await
            .unwrap();
        assert_eq!(response.status(), expected, "token={token}");
        if expected == StatusCode::FORBIDDEN {
            let json = json_body(response).await;
            assert_eq!(json["error"]["type"], "forbidden");
        }
    }
    mock.verify().await;
}

#[tokio::test]
async fn empty_org_allowlist_admits_every_valid_key() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .expect(1)
        .mount(&mock)
        .await;
    mount_key_check(&mock, "sk-live-other", Some("org-other")).await;
    let app = build_proxy(
        &mock.uri(),
        ProxyOptions {
            cloud_api_url: Some(mock.uri()),
            cloud_api_usage_token: Some("test-usage-token".to_string()),
            ..Default::default()
        },
    );
    let response = app
        .oneshot(chat_request_with("sk-live-other", None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    mock.verify().await;
}

// ---------------------------------------------------------------------------
// VLLM_PROXY_REJECTED_CONTENT_PART_TYPES
// ---------------------------------------------------------------------------

#[tokio::test]
async fn rejected_content_part_types_get_400_without_dispatch() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .expect(1) // exactly the text+image request below
        .mount(&mock)
        .await;

    let app = build_proxy(
        &mock.uri(),
        ProxyOptions {
            rejected_content_part_types: vec!["video_url".to_string(), "input_audio".to_string()],
            ..Default::default()
        },
    );

    let video = serde_json::json!({
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "earlier turn"},
            {"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}}
            ]}
        ]
    });
    let response = app
        .clone()
        .oneshot(chat_request(video.clone()))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = json_body(response).await;
    assert_eq!(body["error"]["type"], "bad_request");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("'video_url' is not supported"),
        "{body}"
    );

    // Streaming variant is refused identically (before any upstream call).
    let mut streaming = video.clone();
    streaming["stream"] = serde_json::json!(true);
    let response = app.clone().oneshot(chat_request(streaming)).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    // Allowed modalities still dispatch.
    let ok = serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "a text part mentioning video_url"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
        ]}]
    });
    let response = app.oneshot(chat_request(ok)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

// ---------------------------------------------------------------------------
// /healthz in a non-TEE deployment
// ---------------------------------------------------------------------------

#[tokio::test]
async fn healthz_can_skip_dstack_and_probe_a_custom_backend_path() {
    let mock = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/healthz"))
        .respond_with(ResponseTemplate::new(200).set_body_string("{\"status\":\"ok\"}"))
        .expect(1)
        .mount(&mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&mock)
        .await;

    let app = build_proxy(
        &mock.uri(),
        ProxyOptions {
            non_tee_deployment: true,
            backend_health_path: Some("/healthz".to_string()),
            ..Default::default()
        },
    );
    let response = app
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["status"], "ok");
    assert_eq!(body["checks"]["dstack"], "skipped");
    assert_eq!(body["checks"]["backend"], "ok");
}

#[tokio::test]
async fn healthz_reports_unhealthy_without_dstack_by_default() {
    let mock = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&mock)
        .await;
    let app = build_proxy(&mock.uri(), ProxyOptions::default());
    let response = app
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = json_body(response).await;
    assert_eq!(body["checks"]["dstack"], "unreachable");
    assert_eq!(body["checks"]["backend"], "ok");
}

// ---------------------------------------------------------------------------
// Silent and stalled streams
// ---------------------------------------------------------------------------

/// Backend that sends response headers immediately, stays silent for `delay`,
/// then emits `chunks` and closes — the shape of a long prefill.
async fn spawn_silent_then_stream_backend(
    delay: Duration,
    chunks: Vec<&'static str>,
) -> (String, tokio::task::JoinHandle<()>) {
    use axum::routing::post;
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let chunks = chunks.clone();
            async move {
                let (tx, rx) =
                    tokio::sync::mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(8);
                tokio::spawn(async move {
                    tokio::time::sleep(delay).await;
                    for c in chunks {
                        if tx
                            .send(Ok(axum::body::Bytes::from_static(c.as_bytes())))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                });
                axum::response::Response::builder()
                    .status(200)
                    .header("content-type", "text/event-stream")
                    .body(axum::body::Body::from_stream(
                        tokio_stream::wrappers::ReceiverStream::new(rx),
                    ))
                    .unwrap()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

/// Backend that sends headers immediately, emits `first` after `delay`, then
/// keeps the stream open but silent for `hang` — a stalled engine.
async fn spawn_stream_then_hang_backend(
    delay: Duration,
    first: &'static str,
    hang: Duration,
) -> (String, tokio::task::JoinHandle<()>) {
    use axum::routing::post;
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        post(move || async move {
            let (tx, rx) =
                tokio::sync::mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(8);
            tokio::spawn(async move {
                tokio::time::sleep(delay).await;
                let _ = tx
                    .send(Ok(axum::body::Bytes::from_static(first.as_bytes())))
                    .await;
                tokio::time::sleep(hang).await;
                drop(tx);
            });
            axum::response::Response::builder()
                .status(200)
                .header("content-type", "text/event-stream")
                .body(axum::body::Body::from_stream(
                    tokio_stream::wrappers::ReceiverStream::new(rx),
                ))
                .unwrap()
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

#[tokio::test]
async fn the_idle_timeout_ends_a_stalled_stream() {
    let (backend, handle) = spawn_stream_then_hang_backend(
        Duration::from_millis(100),
        "data: {\"id\":\"chatcmpl-idle\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"start\"},\"finish_reason\":null}]}\n\n",
        Duration::from_secs(20),
    )
    .await;
    let app = build_proxy(
        &backend,
        ProxyOptions {
            stream_idle_timeout_secs: 2,
            ..Default::default()
        },
    );
    let started = std::time::Instant::now();
    let response = app
        .oneshot(chat_request(serde_json::json!({
            "model": "test-model",
            "stream": true,
            "messages": [{"role": "user", "content": "hello"}]
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();
    let mut text = String::new();
    let mut errored = false;
    while let Some(frame) = body.frame().await {
        match frame {
            Ok(frame) => {
                if let Ok(data) = frame.into_data() {
                    text.push_str(&String::from_utf8_lossy(&data));
                }
            }
            Err(_) => {
                errored = true;
                break;
            }
        }
    }
    let elapsed = started.elapsed();
    assert!(text.contains("\"content\":\"start\""), "{text}");
    assert!(!text.contains("[DONE]"), "{text}");
    assert!(
        errored,
        "the idle timeout must end the stream with an error"
    );
    assert!(
        elapsed < Duration::from_secs(8),
        "the 2 s idle timeout must fire; took {elapsed:?}"
    );
    handle.abort();
}

#[tokio::test]
async fn a_silent_upstream_adds_no_comments_to_the_stream() {
    let (backend, handle) = spawn_silent_then_stream_backend(
        Duration::from_millis(1300),
        vec![
            "data: {\"id\":\"chatcmpl-nk\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        ],
    )
    .await;
    let app = build_proxy(&backend, ProxyOptions::default());
    let response = app
        .oneshot(chat_request(serde_json::json!({
            "model": "test-model",
            "stream": true,
            "messages": [{"role": "user", "content": "hello"}]
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8_lossy(&bytes);
    assert!(!text.contains(": keep-alive"), "{text}");
    assert!(text.contains("data: [DONE]"), "{text}");
    handle.abort();
}

// ---------------------------------------------------------------------------
// NON_TEE_DEPLOYMENT: attestation surface is not advertised
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_tee_deployment_hides_attestation_signature_and_gpu_evidence() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .mount(&mock)
        .await;
    let app = build_proxy(
        &mock.uri(),
        ProxyOptions {
            non_tee_deployment: true,
            ..Default::default()
        },
    );

    // A completion still works and is (dev-)signed internally...
    let response = app
        .clone()
        .oneshot(chat_request(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}]
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    // ...but nothing unverifiable is offered.
    let cases = [
        ("GET", "/v1/attestation/report", false, ""),
        (
            "GET",
            "/v1/attestation/report?signing_algo=ed25519",
            false,
            "",
        ),
        ("GET", "/v1/signature/chatcmpl-gw-1", true, ""),
        (
            "POST",
            "/internal/gpu_evidence",
            true,
            r#"{"nonce":"0000000000000000000000000000000000000000000000000000000000000000"}"#,
        ),
    ];
    for (m, uri, auth, body) in cases {
        let mut req = Request::builder()
            .method(m)
            .uri(uri)
            .header("content-type", "application/json");
        if auth {
            req = req.header("authorization", "Bearer test-token");
        }
        let response = app
            .clone()
            .oneshot(req.body(Body::from(body)).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{m} {uri}");
        let json = json_body(response).await;
        assert_eq!(json["error"]["type"], "not_found", "{m} {uri}");
        assert!(
            json["error"]["message"]
                .as_str()
                .unwrap()
                .contains("does not run inside a TEE"),
            "{m} {uri}: {json}"
        );
    }
}

#[tokio::test]
async fn tee_deployment_keeps_signature_route() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .mount(&mock)
        .await;
    let app = build_proxy(&mock.uri(), ProxyOptions::default());
    let response = app
        .clone()
        .oneshot(chat_request(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}]
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    let id = body["id"].as_str().unwrap().to_string();
    let response = app
        .oneshot(
            Request::builder()
                .uri(format!("/v1/signature/{id}"))
                .header("authorization", "Bearer test-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

// ---------------------------------------------------------------------------
// Queue-full → 429
// ---------------------------------------------------------------------------

const QUEUE_FULL_BODY: &str =
    r#"{"object":"error","message":"The request queue is full.","type":"abort","code":503}"#;

#[tokio::test]
async fn queue_full_503_becomes_429_only_when_enabled() {
    for (enabled, expected) in [
        (true, StatusCode::TOO_MANY_REQUESTS),
        (false, StatusCode::SERVICE_UNAVAILABLE),
    ] {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(503).set_body_raw(QUEUE_FULL_BODY, "application/json"),
            )
            .mount(&mock)
            .await;
        let app = build_proxy(
            &mock.uri(),
            ProxyOptions {
                map_queue_full_to_429: enabled,
                ..Default::default()
            },
        );
        let response = app
            .oneshot(chat_request(serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}]
            })))
            .await
            .unwrap();
        assert_eq!(response.status(), expected, "enabled={enabled}");
        let retry_after = response
            .headers()
            .get("retry-after")
            .map(|v| v.to_str().unwrap().to_string());
        let body = json_body(response).await;
        assert_eq!(body["error"]["message"], "The request queue is full.");
        if enabled {
            // Same shape as the proxy's own refusals: clients back off once.
            assert_eq!(retry_after.as_deref(), Some("2"));
            assert_eq!(body["error"]["type"], "overloaded");
        } else {
            assert!(retry_after.is_none());
            assert_eq!(body["error"]["type"], "abort");
        }
    }
}

#[tokio::test]
async fn other_503s_are_not_rewritten() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(503).set_body_raw(
            r#"{"object":"error","message":"Model is loading","type":"ServiceUnavailable","code":503}"#,
            "application/json",
        ))
        .mount(&mock)
        .await;
    let app = build_proxy(
        &mock.uri(),
        ProxyOptions {
            map_queue_full_to_429: true,
            ..Default::default()
        },
    );
    let response = app
        .oneshot(chat_request(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}]
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

/// SGLang rejects at admission on an HTTP 200 SSE stream: the first event is
/// `data: {"error": …}` followed by a clean `[DONE]`.
fn queue_full_sse_stream() -> String {
    format!("data: {{\"error\":{QUEUE_FULL_BODY}}}\n\ndata: [DONE]\n\n")
}

#[tokio::test]
async fn streaming_forwards_the_error_event_on_200() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(queue_full_sse_stream()),
        )
        .mount(&mock)
        .await;
    let app = build_proxy(
        &mock.uri(),
        ProxyOptions {
            map_queue_full_to_429: true,
            ..Default::default()
        },
    );
    let response = app
        .oneshot(chat_request(serde_json::json!({
            "model": "test-model",
            "stream": true,
            "messages": [{"role": "user", "content": "hello"}]
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("The request queue is full."), "{text}");
    assert!(text.contains("data: [DONE]"), "{text}");
}

// ---------------------------------------------------------------------------
// Connection fail-over and the bound per backend
// ---------------------------------------------------------------------------

fn hello_body() -> serde_json::Value {
    serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}]
    })
}

/// A URL nothing listens on (the port was bound and released).
/// A backend that refuses connections at once. Nothing listens on port 1, and
/// no test server is given it (they all bind port 0), so parallel tests can't
/// take it, unlike a port picked from port 0 and then released.
fn unreachable_backend_url() -> String {
    "http://127.0.0.1:1".to_string()
}

async fn assert_overloaded(response: axum::response::Response, retry_after: &str) {
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        response
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok()),
        Some(retry_after)
    );
    let json = json_body(response).await;
    assert_eq!(json["error"]["type"], "overloaded");
}

#[tokio::test]
async fn nothing_is_refused_without_a_bound() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .expect(3)
        .mount(&mock)
        .await;
    let app = build_proxy(&mock.uri(), ProxyOptions::default());
    for _ in 0..3 {
        let response = app
            .clone()
            .oneshot(chat_request(hello_body()))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert!(response.headers().get("retry-after").is_none());
    }
    mock.verify().await;
}

#[tokio::test]
async fn connect_error_fails_over_to_another_backend_when_enabled() {
    for route in COMPLETION_ROUTES {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path(route))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
            .expect(1)
            .mount(&mock)
            .await;
        // Least-connections picks the first (dead) backend.
        let dead = unreachable_backend_url();
        let app = build_proxy(
            &mock.uri(),
            ProxyOptions {
                backend_urls: vec![dead, mock.uri()],
                backend_connect_failover: true,
                ..Default::default()
            },
        );
        assert_eq!(call(app, route).await.status(), StatusCode::OK);
        mock.verify().await;
    }
}

#[tokio::test]
async fn connect_error_is_not_retried_without_failover() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .expect(0)
        .mount(&mock)
        .await;
    let dead = unreachable_backend_url();
    let app = build_proxy(
        &mock.uri(),
        ProxyOptions {
            backend_urls: vec![dead, mock.uri()],
            ..Default::default()
        },
    );
    let response = app.oneshot(chat_request(hello_body())).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let json = json_body(response).await;
    assert_eq!(json["error"]["type"], "upstream_unreachable");
    mock.verify().await;
}

#[tokio::test]
async fn failover_never_retries_an_engine_rejection() {
    for route in COMPLETION_ROUTES {
        let rejected = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path(route))
            .respond_with(ResponseTemplate::new(503).set_body_string(QUEUE_FULL_BODY))
            .expect(1)
            .mount(&rejected)
            .await;
        let idle = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path(route))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
            .expect(0)
            .mount(&idle)
            .await;
        let app = build_proxy(
            &rejected.uri(),
            ProxyOptions {
                backend_urls: vec![rejected.uri(), idle.uri()],
                backend_connect_failover: true,
                map_queue_full_to_429: true,
                ..Default::default()
            },
        );
        assert_eq!(
            call(app, route).await.status(),
            StatusCode::TOO_MANY_REQUESTS
        );
        rejected.verify().await;
        idle.verify().await;
    }
}

#[tokio::test]
async fn failover_onto_backends_at_their_bound_is_a_429_not_a_502() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .expect(0)
        .mount(&mock)
        .await;
    let dead = unreachable_backend_url();
    let (app, state) = build_proxy_with_state(
        &mock.uri(),
        ProxyOptions {
            backend_urls: vec![dead, mock.uri()],
            backend_connect_failover: true,
            backend_max_inflight: Some(1),
            ..Default::default()
        },
    );
    // The live backend is at its bound, so placement takes the dead one; its
    // connection fails and fail-over has nowhere with room left.
    state.backend_pool.backends()[1]
        .completion_conns
        .store(1, std::sync::atomic::Ordering::Relaxed);
    let response = app.oneshot(chat_request(hello_body())).await.unwrap();
    assert_overloaded(response, "2").await;
    mock.verify().await;
}

#[tokio::test]
async fn failover_with_no_other_backend_is_a_typed_502() {
    let dead = unreachable_backend_url();
    let app = build_proxy(
        &dead,
        ProxyOptions {
            backend_urls: vec![dead.clone()],
            backend_connect_failover: true,
            ..Default::default()
        },
    );
    let response = app.oneshot(chat_request(hello_body())).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let json = json_body(response).await;
    assert_eq!(json["error"]["type"], "upstream_unreachable");
}

#[tokio::test]
async fn a_stream_holds_its_slot_under_the_bound_until_it_ends() {
    let (backend, handle) = spawn_silent_then_stream_backend(
        Duration::from_millis(900),
        vec![
            "data: {\"id\":\"chatcmpl-slot\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-slot\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3}}\n\n",
            "data: [DONE]\n\n",
        ],
    )
    .await;
    let app = build_proxy(
        &backend,
        ProxyOptions {
            backend_max_inflight: Some(1),
            ..Default::default()
        },
    );
    let stream_body = serde_json::json!({
        "model": "test-model",
        "stream": true,
        "messages": [{"role": "user", "content": "hello"}]
    });

    // Headers of the first stream arrive at once; its slot stays taken while
    // the upstream is still silent.
    let first = app
        .clone()
        .oneshot(chat_request(stream_body.clone()))
        .await
        .unwrap();
    assert_eq!(first.status(), StatusCode::OK);
    let second = app
        .clone()
        .oneshot(chat_request(stream_body.clone()))
        .await
        .unwrap();
    assert_overloaded(second, "1").await;

    // Drain the first stream; the slot is released when it ends.
    let mut body = first.into_body();
    let mut seen = String::new();
    while let Some(frame) = body.frame().await {
        if let Ok(data) = frame.unwrap().into_data() {
            seen.push_str(&String::from_utf8_lossy(&data));
        }
    }
    assert!(seen.contains("data: [DONE]"), "{seen}");
    tokio::time::sleep(Duration::from_millis(200)).await;
    let third = app.oneshot(chat_request(stream_body)).await.unwrap();
    assert_eq!(third.status(), StatusCode::OK);
    handle.abort();
}

async fn mount_chat(mock: &MockServer, expected: u64) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .expect(expected)
        .mount(mock)
        .await;
}

/// Turn `n` of one append-only conversation: the same leading messages (the
/// affinity key) with a history that grows.
fn conversation(turn: usize) -> serde_json::Value {
    let mut messages = vec![
        serde_json::json!({"role": "system", "content": "be brief"}),
        serde_json::json!({"role": "user", "content": "start"}),
    ];
    for i in 0..turn {
        messages.push(serde_json::json!({"role": "assistant", "content": "y".repeat(4_000)}));
        messages.push(serde_json::json!({"role": "user", "content": format!("more {i}")}));
    }
    serde_json::json!({"model": "test-model", "messages": messages})
}

/// The response together with the metrics recorded while it was produced.
/// Captured with a local recorder scoped around the request — safe here
/// because `#[tokio::test]` defaults to the single-threaded flavor, so nothing
/// this request touches runs on another OS thread outside the guard's scope.
async fn oneshot_with_metrics(
    app: axum::Router,
    request: Request<Body>,
) -> (axum::response::Response, String) {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let guard = metrics::set_default_local_recorder(&recorder);
    let response = app.oneshot(request).await.unwrap();
    drop(guard);
    (response, handle.render())
}

/// Two backends with one slot each. Turn 0 pins the conversation on `a`; a
/// slow turn 1 then holds `a`'s only slot while `b` is idle, and turn 2
/// arrives. Returns turn 2's response and the metrics rendered around it, once
/// `a` has been released again.
async fn conversation_with_its_backend_full(
    a: &MockServer,
    b: &MockServer,
) -> (axum::response::Response, String) {
    let app = build_proxy(
        &a.uri(),
        ProxyOptions {
            backend_urls: vec![a.uri(), b.uri()],
            backend_conversation_affinity: true,
            backend_max_inflight: Some(1),
            ..Default::default()
        },
    );
    let first = app
        .clone()
        .oneshot(chat_request(conversation(0)))
        .await
        .unwrap();
    assert_eq!(first.status(), StatusCode::OK);
    let slow = tokio::spawn({
        let app = app.clone();
        async move {
            let mut body = conversation(1);
            body["user"] = "holder".into();
            app.oneshot(chat_request(body)).await.unwrap()
        }
    });
    tokio::time::sleep(Duration::from_millis(200)).await;
    let (response, rendered) =
        oneshot_with_metrics(app.clone(), chat_request(conversation(2))).await;
    assert_eq!(slow.await.unwrap().status(), StatusCode::OK);
    (response, rendered)
}

async fn mount_holder_and_chat(mock: &MockServer, chats: u64) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(wiremock::matchers::body_partial_json(
            serde_json::json!({"user": "holder"}),
        ))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(chat_completion_json())
                .set_delay(Duration::from_millis(500)),
        )
        .expect(1)
        .mount(mock)
        .await;
    mount_chat(mock, chats).await;
}

#[tokio::test]
async fn a_pin_at_the_bound_moves_to_the_idle_backend() {
    let a = MockServer::start().await;
    let b = MockServer::start().await;
    mount_holder_and_chat(&a, 1).await;
    mount_chat(&b, 1).await;
    let (response, rendered) = conversation_with_its_backend_full(&a, &b).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        !rendered.contains("admission_rejections_total"),
        "{rendered}"
    );
    a.verify().await;
    b.verify().await;
}

// ---- /v1/models ----

#[tokio::test]
async fn models_are_the_engines_own_list() {
    let engine = MockServer::start().await;
    let list = r#"{ "object": "list", "data": [{"id": "test-model", "max_model_len": 8192}] }"#;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(list, "application/json"))
        .expect(1)
        .mount(&engine)
        .await;
    let app = build_proxy(&engine.uri(), ProxyOptions::default());
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "application/json");
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(body, list.as_bytes());
    engine.verify().await;
}

// ---- Usage reports ----

/// The first usage report the proxy posted. Reports are fire-and-forget, so
/// poll for it.
async fn usage_report(cloud_api: &MockServer) -> serde_json::Value {
    for _ in 0..100 {
        let requests = cloud_api.received_requests().await.unwrap_or_default();
        if let Some(report) = requests
            .iter()
            .find(|request| request.url.path() == "/v1/internal/usage")
        {
            return serde_json::from_slice(&report.body).unwrap();
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("no usage report was posted");
}

#[tokio::test]
async fn usage_reports_carry_the_identity_and_no_discount() {
    // One mock plays the engine and cloud-api: the key check and the usage
    // intake.
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .expect(1)
        .mount(&mock)
        .await;
    mount_key_check(&mock, "sk-live-listed", Some("org-listed")).await;
    Mock::given(method("POST"))
        .and(path("/v1/internal/usage"))
        .and(header("authorization", "Bearer usage-secret"))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&mock)
        .await;
    let app = build_proxy(
        &mock.uri(),
        ProxyOptions {
            cloud_api_url: Some(mock.uri()),
            cloud_api_usage_token: Some("usage-secret".to_string()),
            ..Default::default()
        },
    );

    let response = app
        .oneshot(chat_request_with("sk-live-listed", None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    json_body(response).await;

    let report = usage_report(&mock).await;
    assert_eq!(report["organization_id"], "org-listed");
    assert_eq!(report["workspace_id"], "ws");
    assert_eq!(report["api_key_id"], "k");
    assert_eq!(report["input_tokens"], 3);
    assert_eq!(report["output_tokens"], 1);
    assert!(report.get("discount_to_user").is_none(), "{report}");
    mock.verify().await;
}

/// The usage reports posted so far.
async fn usage_reports(cloud_api: &MockServer) -> Vec<wiremock::Request> {
    cloud_api
        .received_requests()
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|request| request.url.path() == "/v1/internal/usage")
        .collect()
}

#[tokio::test]
async fn a_failed_usage_report_is_not_sent_again() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .mount(&mock)
        .await;
    mount_key_check(&mock, "sk-live-listed", Some("org-listed")).await;
    Mock::given(method("POST"))
        .and(path("/v1/internal/usage"))
        .respond_with(ResponseTemplate::new(503))
        .mount(&mock)
        .await;
    let app = build_proxy(
        &mock.uri(),
        ProxyOptions {
            cloud_api_url: Some(mock.uri()),
            cloud_api_usage_token: Some("usage-secret".to_string()),
            ..Default::default()
        },
    );

    let response = app
        .oneshot(chat_request_with("sk-live-listed", None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    json_body(response).await;

    // One attempt: the 503 is the report's final answer.
    usage_report(&mock).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(usage_reports(&mock).await.len(), 1);
}

// ---- Reasoning object ----

/// Matches a chat body that carries no `reasoning_effort` at all.
struct NoReasoningEffort;

impl wiremock::Match for NoReasoningEffort {
    fn matches(&self, request: &wiremock::Request) -> bool {
        serde_json::from_slice::<serde_json::Value>(&request.body)
            .map(|body| body.get("reasoning_effort").is_none())
            .unwrap_or(false)
    }
}

#[tokio::test]
async fn a_reasoning_object_is_left_alone() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(NoReasoningEffort)
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .expect(1)
        .mount(&mock)
        .await;
    let app = build_proxy(&mock.uri(), ProxyOptions::default());
    let response = app
        .oneshot(chat_request(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning": {"enabled": false}
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    mock.verify().await;
}

// ---------------------------------------------------------------------------
// Opening a stream: the upstream's answer decides the status
// ---------------------------------------------------------------------------

/// Backend that withholds its response *headers* for `delay` — the shape of an
/// engine prefilling a long prompt, which sends nothing at all until it has its
/// first token — and then answers with `status` and `body`.
async fn spawn_delayed_response_backend(
    delay: Duration,
    status: u16,
    content_type: &'static str,
    body: &'static str,
) -> (String, tokio::task::JoinHandle<()>) {
    use axum::routing::post;
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        post(move || async move {
            tokio::time::sleep(delay).await;
            axum::response::Response::builder()
                .status(status)
                .header("content-type", content_type)
                .body(axum::body::Body::from(body))
                .unwrap()
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

fn stream_request() -> Request<Body> {
    chat_request(serde_json::json!({
        "model": "test-model",
        "stream": true,
        "messages": [{"role": "user", "content": "hello"}]
    }))
}

const ONE_TOKEN_STREAM: &str = concat!(
    "data: {\"id\":\"chatcmpl-c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
    "data: {\"id\":\"chatcmpl-c\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3}}\n\n",
    "data: [DONE]\n\n",
);

/// Collect the frames of a stream in arrival order.
async fn stream_frames(response: axum::response::Response) -> Vec<String> {
    let mut body = response.into_body();
    let mut frames = Vec::new();
    while let Some(frame) = body.frame().await {
        if let Ok(data) = frame.unwrap().into_data() {
            frames.push(String::from_utf8_lossy(&data).to_string());
        }
    }
    frames
}

#[tokio::test]
async fn an_upstream_failure_is_the_status_of_a_streaming_request() {
    let (backend, handle) = spawn_delayed_response_backend(
        Duration::from_millis(50),
        503,
        "application/json",
        QUEUE_FULL_BODY,
    )
    .await;
    let app = build_proxy(
        &backend,
        ProxyOptions {
            map_queue_full_to_429: true,
            ..Default::default()
        },
    );

    let response = app.oneshot(stream_request()).await.unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        response
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok()),
        Some("2")
    );
    handle.abort();
}

#[tokio::test]
async fn a_slow_upstream_still_decides_the_status() {
    // Nothing is sent until the upstream has answered, however long that takes.
    let (backend, handle) = spawn_delayed_response_backend(
        Duration::from_millis(700),
        503,
        "application/json",
        QUEUE_FULL_BODY,
    )
    .await;
    let app = build_proxy(
        &backend,
        ProxyOptions {
            map_queue_full_to_429: true,
            ..Default::default()
        },
    );

    let started = std::time::Instant::now();
    let response = app.oneshot(stream_request()).await.unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(
        started.elapsed() >= Duration::from_millis(600),
        "the handler must wait for the upstream"
    );
    handle.abort();
}

/// Backend that never answers inside a test's lifetime, reporting when it
/// accepts a request and when its handler future is dropped — which here only
/// happens when the proxy hangs up on the in-flight request.
struct NeverAnsweringBackend {
    url: String,
    arrivals: tokio::sync::mpsc::UnboundedReceiver<()>,
    hang_ups: tokio::sync::mpsc::UnboundedReceiver<()>,
    handle: tokio::task::JoinHandle<()>,
}

impl NeverAnsweringBackend {
    async fn wait(what: &str, signal: &mut tokio::sync::mpsc::UnboundedReceiver<()>) {
        tokio::time::timeout(Duration::from_secs(5), signal.recv())
            .await
            .unwrap_or_else(|_| panic!("the backend never reported {what}"))
            .expect("the reporting channel stays open");
    }
}

async fn spawn_never_answering_backend() -> NeverAnsweringBackend {
    use axum::routing::post;
    let (arrived, arrivals) = tokio::sync::mpsc::unbounded_channel();
    let (hung_up, hang_ups) = tokio::sync::mpsc::unbounded_channel();
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let arrived = arrived.clone();
            let hung_up = hung_up.clone();
            async move {
                struct ReportOnDrop(tokio::sync::mpsc::UnboundedSender<()>);
                impl Drop for ReportOnDrop {
                    fn drop(&mut self) {
                        let _ = self.0.send(());
                    }
                }
                let _report = ReportOnDrop(hung_up);
                let _ = arrived.send(());
                tokio::time::sleep(Duration::from_secs(300)).await;
                axum::response::Response::builder()
                    .status(200)
                    .header("content-type", "text/event-stream")
                    .body(axum::body::Body::from(ONE_TOKEN_STREAM))
                    .unwrap()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    NeverAnsweringBackend {
        url: format!("http://{addr}"),
        arrivals,
        hang_ups,
        handle,
    }
}

/// Backend that answers its `200 text/event-stream` headers at once and sends
/// its first SSE event only `delay` later — what an engine that opens the
/// stream before it has generated anything looks like on the wire (vLLM).
async fn spawn_late_first_event_backend(delay: Duration) -> (String, tokio::task::JoinHandle<()>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            tokio::spawn(async move {
                let mut request = [0_u8; 8192];
                let _ = socket.read(&mut request).await;
                // Headers now, body later: the two are separate writes, so the
                // proxy sees the 200 long before the first event.
                if socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n",
                    )
                    .await
                    .is_err()
                {
                    return;
                }
                tokio::time::sleep(delay).await;
                let chunked = format!(
                    "{:X}\r\n{}\r\n0\r\n\r\n",
                    ONE_TOKEN_STREAM.len(),
                    ONE_TOKEN_STREAM
                );
                let _ = socket.write_all(chunked.as_bytes()).await;
            });
        }
    });
    (format!("http://{addr}"), handle)
}

#[tokio::test]
async fn a_first_event_after_early_headers_is_delivered_once() {
    let (backend, handle) = spawn_late_first_event_backend(Duration::from_millis(200)).await;
    let app = build_proxy(&backend, ProxyOptions::default());

    let response = app.oneshot(stream_request()).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let joined = stream_frames(response).await.concat();
    // Exactly once, and the stream is complete.
    assert_eq!(joined.matches("\"content\":\"hi\"").count(), 1, "{joined}");
    assert!(joined.ends_with("data: [DONE]\n\n"), "{joined}");
    handle.abort();
}

#[tokio::test]
async fn early_headers_start_the_stream_at_once() {
    let (backend, handle) = spawn_late_first_event_backend(Duration::from_millis(2500)).await;
    let app = build_proxy(&backend, ProxyOptions::default());

    let started = std::time::Instant::now();
    let response = app.oneshot(stream_request()).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        started.elapsed() < Duration::from_millis(1500),
        "expected the status on the headers, took {:?}",
        started.elapsed()
    );
    handle.abort();
}

#[tokio::test]
async fn a_client_that_leaves_before_the_answer_drops_the_upstream() {
    let mut backend = spawn_never_answering_backend().await;
    let app = build_proxy(&backend.url, ProxyOptions::default());

    // Wait until the engine actually holds the request, then let the client go
    // away. That ends the request there and then: the upstream is dropped.
    let waiting = tokio::spawn(async move { app.oneshot(stream_request()).await });
    NeverAnsweringBackend::wait("the request", &mut backend.arrivals).await;
    waiting.abort();

    let gone = std::time::Instant::now();
    NeverAnsweringBackend::wait("a hang-up", &mut backend.hang_ups).await;
    assert!(
        gone.elapsed() < Duration::from_secs(2),
        "the upstream outlived the client disconnect"
    );
    backend.handle.abort();
}

// ---------------------------------------------------------------------------
// Reasoning usage: responses carry completion_tokens_details too
// ---------------------------------------------------------------------------

/// What an SGLang reasoning model streams back: `usage: null` on the content
/// chunks, then the reasoning count at the top level of the final `usage`.
const SGLANG_REASONING_STREAM: &str = concat!(
    "data: {\"id\":\"chatcmpl-r\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null,\"reasoning_content\":\"2+2\"},\"finish_reason\":null}],\"usage\":null}\n\n",
    "data: {\"id\":\"chatcmpl-r\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"4\"},\"finish_reason\":\"stop\"}],\"usage\":null}\n\n",
    "data: {\"id\":\"chatcmpl-r\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"total_tokens\":62,\"completion_tokens\":50,\"prompt_tokens_details\":null,\"reasoning_tokens\":42}}\n\n",
    "data: [DONE]\n\n",
);

async fn mount_reasoning_stream(mock: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            // `set_body_raw`: `set_body_string` would force `text/plain`, and a
            // non-streaming request only reassembles a `text/event-stream` answer.
            ResponseTemplate::new(200).set_body_raw(SGLANG_REASONING_STREAM, "text/event-stream"),
        )
        .expect(1)
        .mount(mock)
        .await;
}

#[tokio::test]
async fn streamed_usage_carries_reasoning_tokens_in_completion_tokens_details() {
    let mock = MockServer::start().await;
    mount_reasoning_stream(&mock).await;
    let response = build_proxy(&mock.uri(), ProxyOptions::default())
        .oneshot(stream_request())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let body = stream_frames(response).await.concat();
    let usage = body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str::<serde_json::Value>(data).unwrap())
        .find_map(|event| event.get("usage").filter(|u| u.is_object()).cloned())
        .unwrap_or_else(|| panic!("no usage chunk in {body}"));
    assert_eq!(usage["reasoning_tokens"], 42);
    assert_eq!(
        usage["completion_tokens_details"],
        serde_json::json!({"reasoning_tokens": 42})
    );
}

#[tokio::test]
async fn non_streamed_usage_carries_reasoning_tokens_in_completion_tokens_details() {
    let mock = MockServer::start().await;
    mount_reasoning_stream(&mock).await;
    let response = build_proxy(&mock.uri(), ProxyOptions::default())
        .oneshot(chat_request(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "2+2?"}]
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let body = json_body(response).await;
    assert_eq!(body["choices"][0]["message"]["content"], "4");
    assert_eq!(body["usage"]["reasoning_tokens"], 42);
    assert_eq!(
        body["usage"]["completion_tokens_details"],
        serde_json::json!({"reasoning_tokens": 42})
    );
}

#[tokio::test]
async fn disabled_routes_return_404_without_dispatch() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_json()))
        .expect(1)
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/audio/transcriptions"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/images/edits"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&mock)
        .await;

    let app = build_proxy(
        &mock.uri(),
        ProxyOptions {
            disabled_routes: vec![
                "/v1/audio/transcriptions".to_string(),
                "/v1/images/edits".to_string(),
            ],
            ..Default::default()
        },
    );

    for route in ["/v1/audio/transcriptions", "/v1/images/edits"] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(route)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{route}");
    }

    let ok_body = serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}]
    });
    let ok_resp = app.clone().oneshot(chat_request(ok_body)).await.unwrap();
    assert_eq!(ok_resp.status(), StatusCode::OK);
}
