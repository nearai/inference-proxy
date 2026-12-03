mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::http::{HeaderValue, Request, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::sync::Mutex;
use tower::ServiceExt;

use vllm_proxy_rs::encryption::v4::{
    decrypt_response_payload_for_client, encrypt_request_envelope_for_client, FrameKind,
};
use vllm_proxy_rs::encryption::{EncryptionAlgo, Endpoint};
use vllm_proxy_rs::signing::{EcdsaContext, Ed25519Context, SigningPair};

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

struct TestClientKeys {
    signing: SigningPair,
}

impl TestClientKeys {
    fn new(seed: u8) -> Self {
        let secret = [seed; 32];
        let signing = SigningPair {
            ecdsa: EcdsaContext::from_key_bytes(&secret).unwrap(),
            ed25519: Ed25519Context::from_key_bytes(&secret).unwrap(),
        };
        Self { signing }
    }

    fn canonical_pub(&self, algo: EncryptionAlgo) -> Vec<u8> {
        match algo {
            EncryptionAlgo::Ed25519 => {
                hex::decode(&self.signing.ed25519.signing_public_key).unwrap()
            }
            EncryptionAlgo::Ecdsa => {
                let mut key = Vec::with_capacity(65);
                key.push(0x04);
                key.extend_from_slice(
                    &hex::decode(&self.signing.ecdsa.signing_public_key).unwrap(),
                );
                key
            }
        }
    }
}

fn server_canonical_pub(server: &SigningPair, algo: EncryptionAlgo) -> Vec<u8> {
    match algo {
        EncryptionAlgo::Ed25519 => hex::decode(&server.ed25519.signing_public_key).unwrap(),
        EncryptionAlgo::Ecdsa => {
            let mut key = Vec::with_capacity(65);
            key.push(0x04);
            key.extend_from_slice(&hex::decode(&server.ecdsa.signing_public_key).unwrap());
            key
        }
    }
}

fn algo_header(algo: EncryptionAlgo) -> &'static str {
    match algo {
        EncryptionAlgo::Ed25519 => "ed25519",
        EncryptionAlgo::Ecdsa => "ecdsa",
    }
}

async fn spawn_mock_server(router: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    format!("http://{addr}")
}

fn parse_sse_events(body: &[u8]) -> (Vec<Value>, bool) {
    let text = std::str::from_utf8(body).unwrap();
    let mut events = Vec::new();
    let mut saw_done = false;
    for raw_event in text.split("\n\n") {
        let trimmed = raw_event.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut data_lines = Vec::new();
        for line in trimmed.lines() {
            if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim_start());
            }
        }
        let data = data_lines.join("\n");
        if data == "[DONE]" {
            saw_done = true;
            break;
        }
        if !data.is_empty() {
            events.push(serde_json::from_str(&data).unwrap());
        }
    }
    (events, saw_done)
}

#[tokio::test]
async fn chat_non_streaming_v4_round_trip_and_signature_for_both_suites() {
    let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
    let captured_ref = captured.clone();

    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(payload): Json<Value>| {
            let captured = captured_ref.clone();
            async move {
                captured.lock().await.push(payload);
                Json(json!({
                    "id": "chatcmpl-v4-json-1",
                    "object": "chat.completion",
                    "created": 1700000001,
                    "model": "test-model",
                    "usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 7,
                        "total_tokens": 18,
                        "leaked_internal_field": "must_be_stripped"
                    },
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "Secret answer",
                                "reasoning_content": "Secret thought",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "lookup",
                                            "arguments": "{\"q\":\"secret\"}"
                                        }
                                    }
                                ]
                            },
                            "logprobs": {
                                "content": [{"token": "Secret", "logprob": -0.1, "bytes": [83]}]
                            },
                            "hidden_states": [1.0, 2.0]
                        }
                    ]
                }))
            }
        }),
    );
    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    let app = common::build_test_app(&mock_url, common::TestAppOptions::default());

    for (idx, algo) in [EncryptionAlgo::Ed25519, EncryptionAlgo::Ecdsa]
        .into_iter()
        .enumerate()
    {
        let client = TestClientKeys::new(10 + idx as u8);
        let client_pub = client.canonical_pub(algo);
        let server_pub = server_canonical_pub(&server_signing, algo);
        let nonce = [0xA0 + idx as u8; 16];
        let inner = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "What is the secret?"}],
            "temperature": 0.1,
            "cache_salt": "client-partition-a",
            "stream": false
        });
        let (enc_req, shared_secret) = encrypt_request_envelope_for_client(
            &inner,
            Endpoint::ChatCompletions,
            "test-model",
            false,
            algo,
            &server_pub,
            &client_pub,
            now_unix_secs(),
            nonce,
        )
        .unwrap();

        let outer_body = serde_json::to_vec(&json!({
            "model": "test-model",
            "stream": false,
            "encrypted_request": enc_req,
        }))
        .unwrap();
        let req_hash = sha256_hex(&outer_body);

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .header("x-signing-algo", algo_header(algo))
                    .header("x-client-pub-key", hex::encode(&client_pub))
                    .header("x-encryption-version", "4")
                    .header("x-nearai-cache-salt", "gateway-org-salt")
                    .body(Body::from(outer_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let resp_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let resp_hash = sha256_hex(&resp_bytes);
        let resp_json: Value = serde_json::from_slice(&resp_bytes).unwrap();

        // Outer body carries only typed metadata + encrypted_response.
        assert!(resp_json.get("choices").is_none());
        assert!(resp_json["usage"].get("leaked_internal_field").is_none());
        assert_eq!(resp_json["usage"]["total_tokens"], 18);
        let enc_resp = resp_json["encrypted_response"].as_str().unwrap();

        let (decrypted, _salt) = decrypt_response_payload_for_client(
            enc_resp,
            algo,
            &shared_secret,
            &client_pub,
            &nonce,
            Endpoint::ChatCompletions,
            false,
            FrameKind::Response,
            0,
            true,
        )
        .unwrap();
        assert_eq!(
            decrypted["choices"][0]["message"]["content"],
            "Secret answer"
        );
        assert_eq!(
            decrypted["choices"][0]["message"]["reasoning_content"],
            "Secret thought"
        );
        assert_eq!(
            decrypted["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "lookup"
        );
        assert_eq!(decrypted["choices"][0]["hidden_states"], json!([1.0, 2.0]));

        // Verify cache_salt combined gateway org salt + client inner salt (not raw either one).
        let upstream_req = captured.lock().await[idx].clone();
        let effective_salt = upstream_req["cache_salt"].as_str().unwrap();
        assert_eq!(effective_salt.len(), 64);
        assert_ne!(effective_salt, "gateway-org-salt");
        assert_ne!(effective_salt, "client-partition-a");

        // Verify /v1/signature/{id} binds exact wire bytes.
        let sig_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/signature/chatcmpl-v4-json-1?signing_algo=ed25519")
                    .header("authorization", "Bearer test-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(sig_resp.status(), StatusCode::OK);
        let sig_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(sig_resp.into_body(), 1024 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            sig_json["text"],
            format!("test-model:{req_hash}:{resp_hash}")
        );
    }
}

#[tokio::test]
async fn chat_streaming_v4_events_end_abort_and_non_sse_rejection() {
    let call_count = Arc::new(AtomicUsize::new(0));
    let call_count_ref = call_count.clone();

    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(_payload): Json<Value>| {
            let calls = call_count_ref.clone();
            async move {
                let n = calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    // Normal SSE stream
                    let sse = concat!(
                        "data: {\"id\":\"chatcmpl-sse-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000010,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hel\"},\"finish_reason\":null}]}\n\n",
                        "data: {\"id\":\"chatcmpl-sse-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000010,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2,\"total_tokens\":6}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    (
                        StatusCode::OK,
                        [(axum::http::header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"))],
                        sse,
                    )
                        .into_response()
                } else if n == 1 {
                    // Mid-stream upstream error chunk -> must emit authenticated encrypted_abort!
                    let sse = concat!(
                        "data: {\"id\":\"chatcmpl-sse-err\",\"object\":\"chat.completion.chunk\",\"created\":1700000011,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Part\"},\"finish_reason\":null}]}\n\n",
                        "data: {\"error\":{\"message\":\"sensitive upstream trace\",\"type\":\"server_error\",\"code\":503}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    (
                        StatusCode::OK,
                        [(axum::http::header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"))],
                        sse,
                    )
                        .into_response()
                } else {
                    // Upstream ignores stream:true and returns plaintext application/json -> must be rejected!
                    (
                        StatusCode::OK,
                        [(axum::http::header::CONTENT_TYPE, HeaderValue::from_static("application/json"))],
                        r#"{"id":"leaked","choices":[{"message":{"content":"PLAINTEXT LEAK"}}]}"#,
                    )
                        .into_response()
                }
            }
        }),
    );
    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    let app = common::build_test_app(&mock_url, common::TestAppOptions::default());

    let algo = EncryptionAlgo::Ed25519;
    let client = TestClientKeys::new(20);
    let client_pub = client.canonical_pub(algo);
    let server_pub = server_canonical_pub(&server_signing, algo);

    // 1. Normal SSE stream: 2 encrypted_event frames + 1 encrypted_end committing chunk_count=2
    let nonce0 = [0xB0; 16];
    let (enc0, secret0) = encrypt_request_envelope_for_client(
        &json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": true}),
        Endpoint::ChatCompletions,
        "test-model",
        true,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        nonce0,
    )
    .unwrap();
    let resp0 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(
                        &json!({"model": "test-model", "stream": true, "encrypted_request": enc0}),
                    )
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp0.status(), StatusCode::OK);
    let body0 = axum::body::to_bytes(resp0.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let (events0, saw_done0) = parse_sse_events(&body0);
    assert!(saw_done0);
    assert_eq!(events0.len(), 3);
    assert!(events0[0].get("choices").is_none());
    let (ev0, salt0) = decrypt_response_payload_for_client(
        events0[0]["encrypted_event"].as_str().unwrap(),
        algo,
        &secret0,
        &client_pub,
        &nonce0,
        Endpoint::ChatCompletions,
        true,
        FrameKind::StreamEvent,
        0,
        false,
    )
    .unwrap();
    assert_eq!(ev0["choices"][0]["delta"]["content"], "Hel");
    let (ev1, salt1) = decrypt_response_payload_for_client(
        events0[1]["encrypted_event"].as_str().unwrap(),
        algo,
        &secret0,
        &client_pub,
        &nonce0,
        Endpoint::ChatCompletions,
        true,
        FrameKind::StreamEvent,
        1,
        false,
    )
    .unwrap();
    assert_eq!(salt0, salt1);
    assert_eq!(ev1["choices"][0]["delta"]["content"], "lo");
    let (end0, salt_end) = decrypt_response_payload_for_client(
        events0[2]["encrypted_end"].as_str().unwrap(),
        algo,
        &secret0,
        &client_pub,
        &nonce0,
        Endpoint::ChatCompletions,
        true,
        FrameKind::StreamEnd,
        2,
        true,
    )
    .unwrap();
    assert_eq!(salt0, salt_end);
    assert_eq!(end0, json!({"chunk_count": 2}));

    // 2. Mid-stream error -> encrypted_abort committing chunk_count=1 and NO cached signature!
    let nonce1 = [0xB1; 16];
    let (enc1, secret1) = encrypt_request_envelope_for_client(
        &json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": true}),
        Endpoint::ChatCompletions,
        "test-model",
        true,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        nonce1,
    )
    .unwrap();
    let resp1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(
                        &json!({"model": "test-model", "stream": true, "encrypted_request": enc1}),
                    )
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp1.status(), StatusCode::OK);
    let body1 = axum::body::to_bytes(resp1.into_body(), 1024 * 1024)
        .await
        .unwrap();
    assert!(!String::from_utf8_lossy(&body1).contains("sensitive upstream trace"));
    let (events1, saw_done1) = parse_sse_events(&body1);
    assert!(saw_done1);
    assert_eq!(events1.len(), 2);
    let (_ev_part, s_part) = decrypt_response_payload_for_client(
        events1[0]["encrypted_event"].as_str().unwrap(),
        algo,
        &secret1,
        &client_pub,
        &nonce1,
        Endpoint::ChatCompletions,
        true,
        FrameKind::StreamEvent,
        0,
        false,
    )
    .unwrap();
    assert!(events1[1].get("encrypted_end").is_none());
    let (abort1, s_abort) = decrypt_response_payload_for_client(
        events1[1]["encrypted_abort"].as_str().unwrap(),
        algo,
        &secret1,
        &client_pub,
        &nonce1,
        Endpoint::ChatCompletions,
        true,
        FrameKind::StreamAbort,
        1,
        true,
    )
    .unwrap();
    assert_eq!(s_part, s_abort);
    assert_eq!(abort1["chunk_count"], 1);
    assert_eq!(abort1["error"]["message"], "Upstream request failed");

    // Failed stream MUST NOT have a cached signature.
    let sig_err = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/signature/chatcmpl-sse-err?signing_algo=ed25519")
                .header("authorization", "Bearer test-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sig_err.status(), StatusCode::NOT_FOUND);

    // 3. Upstream non-SSE JSON response on stream:true -> rejected with 502, NO plaintext leak!
    let nonce2 = [0xB2; 16];
    let (enc2, _secret2) = encrypt_request_envelope_for_client(
        &json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": true}),
        Endpoint::ChatCompletions,
        "test-model",
        true,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        nonce2,
    )
    .unwrap();
    let resp2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(
                        &json!({"model": "test-model", "stream": true, "encrypted_request": enc2}),
                    )
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::BAD_GATEWAY);
    let body2 = axum::body::to_bytes(resp2.into_body(), 1024 * 1024)
        .await
        .unwrap();
    assert!(!String::from_utf8_lossy(&body2).contains("PLAINTEXT LEAK"));
}

#[tokio::test]
async fn v4_retry_after_429_succeeds_while_post_success_replay_returns_e2ee_replay() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_ref = calls.clone();
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let calls = calls_ref.clone();
            async move {
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    (
                        StatusCode::TOO_MANY_REQUESTS,
                        Json(json!({"error": {"message": "busy", "type": "overloaded"}})),
                    )
                        .into_response()
                } else {
                    Json(json!({
                        "id": "chatcmpl-retry-ok",
                        "object": "chat.completion",
                        "created": 1700000020,
                        "model": "test-model",
                        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "retried ok"}}]
                    }))
                    .into_response()
                }
            }
        }),
    );
    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    let app = common::build_test_app(&mock_url, common::TestAppOptions::default());

    let algo = EncryptionAlgo::Ed25519;
    let client = TestClientKeys::new(30);
    let client_pub = client.canonical_pub(algo);
    let server_pub = server_canonical_pub(&server_signing, algo);
    let nonce = [0xC1; 16];
    let (enc, secret) = encrypt_request_envelope_for_client(
        &json!({"model": "test-model", "messages": [{"role": "user", "content": "retry me"}], "stream": false}),
        Endpoint::ChatCompletions,
        "test-model",
        false,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        nonce,
    )
    .unwrap();
    let body_bytes = serde_json::to_vec(
        &json!({"model": "test-model", "stream": false, "encrypted_request": enc}),
    )
    .unwrap();

    // Missing key headers with X-Encryption-Version: 4 must be rejected (no plaintext fallback!).
    let missing_keys = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-encryption-version", "4")
                .body(Body::from(body_bytes.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_keys.status(), StatusCode::BAD_REQUEST);

    // First attempt gets upstream 429 -> replay nonce MUST be released!
    let first = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(body_bytes.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(first.status(), StatusCode::TOO_MANY_REQUESTS);

    // Retry with the exact same encrypted request bytes succeeds!
    let second = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(body_bytes.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(second.status(), StatusCode::OK);
    let second_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(second.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    let (dec, _) = decrypt_response_payload_for_client(
        second_json["encrypted_response"].as_str().unwrap(),
        algo,
        &secret,
        &client_pub,
        &nonce,
        Endpoint::ChatCompletions,
        false,
        FrameKind::Response,
        0,
        true,
    )
    .unwrap();
    assert_eq!(dec["choices"][0]["message"]["content"], "retried ok");

    // Third attempt (genuine replay after success) -> 400 with error.code == "e2ee_replay".
    let third = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(body_bytes))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(third.status(), StatusCode::BAD_REQUEST);
    let third_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(third.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(third_json["error"]["code"], "e2ee_replay");
}

#[tokio::test]
async fn v4_passthrough_endpoints_native_json_rerank_policy_and_image_b64_billing() {
    let seen_bodies = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
    let seen_ref = seen_bodies.clone();

    let mock_router = Router::new()
        .route(
            "/v1/embeddings",
            post({
                let seen = seen_ref.clone();
                move |Json(payload): Json<Value>| {
                    let seen = seen.clone();
                    async move {
                        seen.lock().await.push(("/v1/embeddings".into(), payload));
                        Json(json!({
                            "object": "list",
                            "model": "test-model",
                            "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                            "usage": {"prompt_tokens": 3, "total_tokens": 3}
                        }))
                    }
                }
            }),
        )
        .route(
            "/v1/rerank",
            post({
                let seen = seen_ref.clone();
                move |Json(payload): Json<Value>| {
                    let seen = seen.clone();
                    async move {
                        seen.lock().await.push(("/v1/rerank".into(), payload));
                        Json(json!({
                            "id": "rerank-1",
                            "model": "test-model",
                            "results": [
                                {"index": 0, "relevance_score": 0.2, "document": {"text": "low"}},
                                {"index": 1, "relevance_score": 0.9, "document": {"text": "high"}},
                                {"index": 2, "relevance_score": 0.5, "document": {"text": "mid"}}
                            ],
                            "usage": {"total_tokens": 9}
                        }))
                    }
                }
            }),
        )
        .route(
            "/v1/images/generations",
            post({
                let seen = seen_ref.clone();
                move |Json(payload): Json<Value>| {
                    let seen = seen.clone();
                    async move {
                        seen.lock()
                            .await
                            .push(("/v1/images/generations".into(), payload));
                        Json(json!({
                            "created": 1700000099,
                            "usage": null,
                            "data": [{"b64_json": "iVBORw0KGgo=", "revised_prompt": "secret"}]
                        }))
                    }
                }
            }),
        );

    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    let app = common::build_test_app(&mock_url, common::TestAppOptions::default());

    let algo = EncryptionAlgo::Ed25519;
    let client = TestClientKeys::new(40);
    let client_pub = client.canonical_pub(algo);
    let server_pub = server_canonical_pub(&server_signing, algo);

    // 1. Embeddings: no stream:true injected!
    let n_emb = [0xD1; 16];
    let (enc_emb, sec_emb) = encrypt_request_envelope_for_client(
        &json!({"model": "test-model", "input": "hello"}),
        Endpoint::Embeddings,
        "test-model",
        false,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        n_emb,
    )
    .unwrap();
    let emb_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(
                        &json!({"model": "test-model", "encrypted_request": enc_emb}),
                    )
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(emb_resp.status(), StatusCode::OK);
    let emb_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(emb_resp.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(emb_json.get("data").is_none());
    let (dec_emb, _) = decrypt_response_payload_for_client(
        emb_json["encrypted_response"].as_str().unwrap(),
        algo,
        &sec_emb,
        &client_pub,
        &n_emb,
        Endpoint::Embeddings,
        false,
        FrameKind::Response,
        0,
        true,
    )
    .unwrap();
    assert_eq!(dec_emb["data"][0]["embedding"], json!([0.1, 0.2]));

    // 2. Rerank: top_n=2 and return_documents=false applied inside TEE before encryption!
    let n_rr = [0xD2; 16];
    let (enc_rr, sec_rr) = encrypt_request_envelope_for_client(
        &json!({"model": "test-model", "query": "q", "documents": ["low", "high", "mid"], "top_n": 2, "return_documents": false}),
        Endpoint::Rerank,
        "test-model",
        false,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        n_rr,
    )
    .unwrap();
    let rr_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/rerank")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(
                        &json!({"model": "test-model", "encrypted_request": enc_rr}),
                    )
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rr_resp.status(), StatusCode::OK);
    let rr_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(rr_resp.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    let (dec_rr, _) = decrypt_response_payload_for_client(
        rr_json["encrypted_response"].as_str().unwrap(),
        algo,
        &sec_rr,
        &client_pub,
        &n_rr,
        Endpoint::Rerank,
        false,
        FrameKind::Response,
        0,
        true,
    )
    .unwrap();
    let results = dec_rr["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["index"], 1);
    assert_eq!(results[1]["index"], 2);
    assert!(results[0].get("document").is_none());

    // 3. Images: defaults response_format to b64_json, overwrites usage:null with usage.images=1!
    let n_img = [0xD3; 16];
    let (enc_img, sec_img) = encrypt_request_envelope_for_client(
        &json!({"model": "test-model", "prompt": "a secret cat"}),
        Endpoint::ImagesGenerations,
        "test-model",
        false,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        n_img,
    )
    .unwrap();
    let img_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/images/generations")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(
                        &json!({"model": "test-model", "encrypted_request": enc_img}),
                    )
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(img_resp.status(), StatusCode::OK);
    let img_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(img_resp.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(img_json["usage"]["images"], 1);
    assert!(img_json.get("data").is_none());
    let (dec_img, _) = decrypt_response_payload_for_client(
        img_json["encrypted_response"].as_str().unwrap(),
        algo,
        &sec_img,
        &client_pub,
        &n_img,
        Endpoint::ImagesGenerations,
        false,
        FrameKind::Response,
        0,
        true,
    )
    .unwrap();
    assert_eq!(dec_img["data"][0]["b64_json"], "iVBORw0KGgo=");

    // Verify none of the 3 passthrough endpoints received stream:true, and images got response_format=b64_json!
    let seen = seen_bodies.lock().await;
    for (ep, body) in seen.iter() {
        assert!(body.get("stream").is_none(), "{ep} must not inject stream");
        if ep == "/v1/images/generations" {
            assert_eq!(body["response_format"], "b64_json");
        }
    }

    // 4. Post-decryption error sanitization: invalid inner image field does NOT leak field name!
    let n_bad = [0xD4; 16];
    let (enc_bad, _) = encrypt_request_envelope_for_client(
        &json!({"model": "test-model", "prompt": "cat", "secret_private_param": 123}),
        Endpoint::ImagesGenerations,
        "test-model",
        false,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        n_bad,
    )
    .unwrap();
    let bad_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/images/generations")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(
                        &json!({"model": "test-model", "encrypted_request": enc_bad}),
                    )
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);
    let bad_body = axum::body::to_bytes(bad_resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    assert!(!String::from_utf8_lossy(&bad_body).contains("secret_private_param"));
}

#[tokio::test]
async fn v4_web_context_search_works_with_cumulative_usage_and_rejects_n_gt_1() {
    let turn = Arc::new(AtomicUsize::new(0));
    let turn_ref = turn.clone();
    let mock_router = Router::new()
        .route(
            "/v1/chat/completions",
            post(move |Json(_payload): Json<Value>| {
                let turn = turn_ref.clone();
                async move {
                    if turn.fetch_add(1, Ordering::SeqCst) == 0 {
                        let sse = concat!(
                            "data: {\"id\":\"chatcmpl-ws-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000050,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"tc_1\",\"type\":\"function\",\"function\":{\"name\":\"web_context_search\",\"arguments\":\"{\\\"query\\\":\\\"test\\\"}\"}}]},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\n",
                            "data: {\"id\":\"chatcmpl-ws-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000050,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\n",
                            "data: [DONE]\n\n"
                        );
                        (
                            StatusCode::OK,
                            [(axum::http::header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"))],
                            sse,
                        )
                            .into_response()
                    } else {
                        let sse = concat!(
                            "data: {\"id\":\"chatcmpl-ws-2\",\"object\":\"chat.completion.chunk\",\"created\":1700000051,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Final answer\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":8,\"total_tokens\":28}}\n\n",
                            "data: [DONE]\n\n"
                        );
                        (
                            StatusCode::OK,
                            [(axum::http::header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"))],
                            sse,
                        )
                            .into_response()
                    }
                }
            }),
        )
        .route(
            "/search",
            get(|| async { Json(json!({"grounding": {"generic": [{"url": "https://example.com", "title": "Ex", "snippets": ["info"]}]}})) }),
        );
    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    let app = common::build_test_app(
        &mock_url,
        common::TestAppOptions {
            web_context_search_url: Some(format!("{mock_url}/search")),
            web_context_search_api_key: Some("test-search-key".to_string()),
            ..Default::default()
        },
    );

    let algo = EncryptionAlgo::Ed25519;
    let client = TestClientKeys::new(50);
    let client_pub = client.canonical_pub(algo);
    let server_pub = server_canonical_pub(&server_signing, algo);

    // 1. n > 1 rejected on web_context_search.
    let (enc_n2, _) = encrypt_request_envelope_for_client(
        &json!({
            "model": "test-model",
            "stream": true,
            "n": 2,
            "tools": [{"type": "web_context_search"}],
            "messages": [{"role": "user", "content": "search"}]
        }),
        Endpoint::ChatCompletions,
        "test-model",
        true,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        [0xE0; 16],
    )
    .unwrap();
    let bad_n = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(&json!({"model": "test-model", "stream": true, "encrypted_request": enc_n2})).unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_n.status(), StatusCode::BAD_REQUEST);

    // 2. Normal 2-turn web_context_search emits cumulative usage (10+20=30, 5+8=13, total=43)!
    let nonce = [0xE1; 16];
    let (enc, secret) = encrypt_request_envelope_for_client(
        &json!({
            "model": "test-model",
            "stream": true,
            "tools": [{"type": "web_context_search"}],
            "messages": [{"role": "user", "content": "search"}]
        }),
        Endpoint::ChatCompletions,
        "test-model",
        true,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        nonce,
    )
    .unwrap();
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(
                        &json!({"model": "test-model", "stream": true, "encrypted_request": enc}),
                    )
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let (events, saw_done) = parse_sse_events(&body);
    assert!(saw_done);
    assert!(events.len() >= 4);

    let mut expected_salt = None;
    let event_count = events.len() - 1;
    let mut last_outer_usage = None;
    let mut saw_final_answer = false;
    for (seq, ev) in events[..event_count].iter().enumerate() {
        if let Some(u) = ev.get("usage") {
            last_outer_usage = Some(u.clone());
        }
        let (dec, salt) = decrypt_response_payload_for_client(
            ev["encrypted_event"].as_str().unwrap(),
            algo,
            &secret,
            &client_pub,
            &nonce,
            Endpoint::ChatCompletions,
            true,
            FrameKind::StreamEvent,
            seq as u64,
            false,
        )
        .unwrap();
        if let Some(s) = expected_salt {
            assert_eq!(s, salt);
        } else {
            expected_salt = Some(salt);
        }
        if dec["choices"][0]["delta"]["content"] == "Final answer" {
            saw_final_answer = true;
        }
    }
    assert!(saw_final_answer);
    let last_usage = last_outer_usage.unwrap();
    assert_eq!(last_usage["prompt_tokens"], 30);
    assert_eq!(last_usage["completion_tokens"], 13);
    assert_eq!(last_usage["total_tokens"], 43);

    let (end_val, end_salt) = decrypt_response_payload_for_client(
        events[event_count]["encrypted_end"].as_str().unwrap(),
        algo,
        &secret,
        &client_pub,
        &nonce,
        Endpoint::ChatCompletions,
        true,
        FrameKind::StreamEnd,
        event_count as u64,
        true,
    )
    .unwrap();
    assert_eq!(Some(end_salt), expected_salt);
    assert_eq!(end_val, json!({"chunk_count": event_count}));
}

#[tokio::test]
async fn v4_first_event_503_peeks_by_default_and_releases_replay_nonce() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_ref = attempts.clone();
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let attempts = attempts_ref.clone();
            async move {
                if attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                    let sse = "data: {\"error\":{\"message\":\"The request queue is full.\",\"type\":\"overloaded\",\"code\":503}}\n\n";
                    (
                        StatusCode::OK,
                        [(
                            axum::http::header::CONTENT_TYPE,
                            HeaderValue::from_static("text/event-stream"),
                        )],
                        sse,
                    )
                        .into_response()
                } else {
                    let sse = concat!(
                        "data: {\"id\":\"chatcmpl-retry-ok\",\"object\":\"chat.completion.chunk\",\"created\":1700000100,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"recovered\"},\"finish_reason\":\"stop\"}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    (
                        StatusCode::OK,
                        [(
                            axum::http::header::CONTENT_TYPE,
                            HeaderValue::from_static("text/event-stream"),
                        )],
                        sse,
                    )
                        .into_response()
                }
            }
        }),
    );
    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    // Default TestAppOptions has stream_error_peek_ms == 0; v4 must still peek.
    let app = common::build_test_app(&mock_url, common::TestAppOptions::default());

    let algo = EncryptionAlgo::Ed25519;
    let client = TestClientKeys::new(60);
    let client_pub = client.canonical_pub(algo);
    let server_pub = server_canonical_pub(&server_signing, algo);
    let nonce = [0xF0; 16];
    let (enc, secret) = encrypt_request_envelope_for_client(
        &json!({
            "model": "test-model",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        }),
        Endpoint::ChatCompletions,
        "test-model",
        true,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        nonce,
    )
    .unwrap();
    let req_bytes = serde_json::to_vec(
        &json!({"model": "test-model", "stream": true, "encrypted_request": enc}),
    )
    .unwrap();

    // First attempt: first-event 503 becomes HTTP 503 and releases the nonce.
    let r1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(req_bytes.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::SERVICE_UNAVAILABLE);

    // Retry with the exact same encrypted_request succeeds because the nonce was released.
    let r2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(req_bytes))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    let body = axum::body::to_bytes(r2.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let (events, saw_done) = parse_sse_events(&body);
    assert!(saw_done);
    assert_eq!(events.len(), 2);
    let (ev0, _) = decrypt_response_payload_for_client(
        events[0]["encrypted_event"].as_str().unwrap(),
        algo,
        &secret,
        &client_pub,
        &nonce,
        Endpoint::ChatCompletions,
        true,
        FrameKind::StreamEvent,
        0,
        false,
    )
    .unwrap();
    assert_eq!(ev0["choices"][0]["delta"]["content"], "recovered");
}

#[tokio::test]
async fn v4_post_generation_503_in_json_mode_commits_replay_nonce() {
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            // Emits real generated tokens first, then fails with code 503.
            let sse = concat!(
                "data: {\"id\":\"chatcmpl-gen-503\",\"object\":\"chat.completion.chunk\",\"created\":1700000101,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial token\"},\"finish_reason\":null}]}\n\n",
                "data: {\"error\":{\"message\":\"engine overloaded mid-generation\",\"type\":\"overloaded\",\"code\":503}}\n\n"
            );
            (
                StatusCode::OK,
                [(
                    axum::http::header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream"),
                )],
                sse,
            )
                .into_response()
        }),
    );
    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    let app = common::build_test_app(&mock_url, common::TestAppOptions::default());

    let algo = EncryptionAlgo::Ed25519;
    let client = TestClientKeys::new(61);
    let client_pub = client.canonical_pub(algo);
    let server_pub = server_canonical_pub(&server_signing, algo);
    let nonce = [0xF1; 16];
    let (enc, _) = encrypt_request_envelope_for_client(
        &json!({
            "model": "test-model",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}]
        }),
        Endpoint::ChatCompletions,
        "test-model",
        false,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        nonce,
    )
    .unwrap();
    let req_bytes = serde_json::to_vec(
        &json!({"model": "test-model", "stream": false, "encrypted_request": enc}),
    )
    .unwrap();

    let r1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(req_bytes.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    // Generation already produced tokens and committed the replay nonce, so a
    // subsequent upstream 503 must be downgraded to a non-retryable 502 (never
    // a retryable 503 that could trigger re-execution on another proxy).
    assert_eq!(r1.status(), StatusCode::BAD_GATEWAY);

    // Nonce must NOT have been released after generation already began.
    let r2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(req_bytes))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::BAD_REQUEST);
    let body = axum::body::to_bytes(r2.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let err_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(err_json["error"]["code"], "e2ee_replay");
}

#[tokio::test]
async fn v4_string_error_and_missing_done_emit_abort_and_never_sign() {
    let mode = Arc::new(AtomicUsize::new(0));
    let mode_ref = mode.clone();
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let mode = mode_ref.clone();
            async move {
                let sse = match mode.fetch_add(1, Ordering::SeqCst) {
                    // Case 0: string error followed by [DONE] (stream)
                    0 => concat!(
                        "data: {\"id\":\"chatcmpl-str-err\",\"object\":\"chat.completion.chunk\",\"created\":1700000102,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
                        "data: {\"error\":\"OOM\"}\n\n",
                        "data: [DONE]\n\n"
                    ),
                    // Case 1: EOF without [DONE] (stream)
                    1 => "data: {\"id\":\"chatcmpl-eof-err\",\"object\":\"chat.completion.chunk\",\"created\":1700000103,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"},\"finish_reason\":null}]}\n\n",
                    // Case 2: object:"error" followed by [DONE] (JSON reassembly)
                    _ => concat!(
                        "data: {\"id\":\"chatcmpl-obj-err\",\"object\":\"chat.completion.chunk\",\"created\":1700000104,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
                        "data: {\"object\":\"error\",\"message\":\"aborted\"}\n\n",
                        "data: [DONE]\n\n"
                    ),
                };
                (
                    StatusCode::OK,
                    [(
                        axum::http::header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    )],
                    sse,
                )
                    .into_response()
            }
        }),
    );
    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    let app = common::build_test_app(&mock_url, common::TestAppOptions::default());

    let algo = EncryptionAlgo::Ed25519;
    let client = TestClientKeys::new(62);
    let client_pub = client.canonical_pub(algo);
    let server_pub = server_canonical_pub(&server_signing, algo);

    // Case 0 & Case 1: both must emit encrypted_abort + [DONE] and NOT sign.
    for (idx, expected_id) in [(0u8, "chatcmpl-str-err"), (1u8, "chatcmpl-eof-err")] {
        let nonce = [0xF2 + idx; 16];
        let (enc, secret) = encrypt_request_envelope_for_client(
            &json!({
                "model": "test-model",
                "stream": true,
                "messages": [{"role": "user", "content": "hi"}]
            }),
            Endpoint::ChatCompletions,
            "test-model",
            true,
            algo,
            &server_pub,
            &client_pub,
            now_unix_secs(),
            nonce,
        )
        .unwrap();
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .header("x-signing-algo", "ed25519")
                    .header("x-client-pub-key", hex::encode(&client_pub))
                    .header("x-encryption-version", "4")
                    .body(Body::from(
                        serde_json::to_vec(
                            &json!({"model": "test-model", "stream": true, "encrypted_request": enc}),
                        )
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let (events, saw_done) = parse_sse_events(&body);
        assert!(saw_done);
        assert_eq!(events.len(), 2);
        assert!(events[1].get("encrypted_abort").is_some());
        assert!(events[1].get("encrypted_end").is_none());
        let (abort_val, _) = decrypt_response_payload_for_client(
            events[1]["encrypted_abort"].as_str().unwrap(),
            algo,
            &secret,
            &client_pub,
            &nonce,
            Endpoint::ChatCompletions,
            true,
            FrameKind::StreamAbort,
            1,
            true,
        )
        .unwrap();
        assert_eq!(abort_val["chunk_count"], 1);
        assert!(abort_val["error"]["message"].is_string());

        // Signature must NOT have been cached for aborted streams.
        let sig_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/v1/signature/{expected_id}"))
                    .header("authorization", "Bearer test-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(sig_resp.status(), StatusCode::NOT_FOUND);
    }

    // Case 2: JSON reassembly with object:"error" + [DONE] must fail (502) and NOT sign.
    let nonce2 = [0xF4; 16];
    let (enc2, _) = encrypt_request_envelope_for_client(
        &json!({
            "model": "test-model",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}]
        }),
        Endpoint::ChatCompletions,
        "test-model",
        false,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        nonce2,
    )
    .unwrap();
    let resp2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(
                        &json!({"model": "test-model", "stream": false, "encrypted_request": enc2}),
                    )
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::BAD_GATEWAY);
}

#[tokio::test]
async fn v4_web_search_followup_http_error_emits_encrypted_abort() {
    let turn = Arc::new(AtomicUsize::new(0));
    let turn_ref = turn.clone();
    let mock_router = Router::new()
        .route(
            "/v1/chat/completions",
            post(move || {
                let turn = turn_ref.clone();
                async move {
                    if turn.fetch_add(1, Ordering::SeqCst) == 0 {
                        let sse = concat!(
                            "data: {\"id\":\"chatcmpl-ws-abort\",\"object\":\"chat.completion.chunk\",\"created\":1700000200,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"tc_1\",\"type\":\"function\",\"function\":{\"name\":\"web_context_search\",\"arguments\":\"{\\\"query\\\":\\\"test\\\"}\"}}]},\"finish_reason\":null}]}\n\n",
                            "data: {\"id\":\"chatcmpl-ws-abort\",\"object\":\"chat.completion.chunk\",\"created\":1700000200,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
                            "data: [DONE]\n\n"
                        );
                        (
                            StatusCode::OK,
                            [(
                                axum::http::header::CONTENT_TYPE,
                                HeaderValue::from_static("text/event-stream"),
                            )],
                            sse,
                        )
                            .into_response()
                    } else {
                        (StatusCode::INTERNAL_SERVER_ERROR, "engine crash").into_response()
                    }
                }
            }),
        )
        .route(
            "/search",
            get(|| async {
                Json(json!({"grounding": {"generic": [{"url": "https://example.com", "title": "Ex", "snippets": ["info"]}]}}))
            }),
        );
    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    let app = common::build_test_app(
        &mock_url,
        common::TestAppOptions {
            web_context_search_url: Some(format!("{mock_url}/search")),
            web_context_search_api_key: Some("test-search-key".to_string()),
            ..Default::default()
        },
    );

    let algo = EncryptionAlgo::Ed25519;
    let client = TestClientKeys::new(63);
    let client_pub = client.canonical_pub(algo);
    let server_pub = server_canonical_pub(&server_signing, algo);
    let nonce = [0xF5; 16];
    let (enc, secret) = encrypt_request_envelope_for_client(
        &json!({
            "model": "test-model",
            "stream": true,
            "tools": [{"type": "web_context_search"}],
            "messages": [{"role": "user", "content": "search"}]
        }),
        Endpoint::ChatCompletions,
        "test-model",
        true,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        nonce,
    )
    .unwrap();
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(
                        &json!({"model": "test-model", "stream": true, "encrypted_request": enc}),
                    )
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let (events, saw_done) = parse_sse_events(&body);
    assert!(saw_done);
    assert!(events.len() >= 3);
    let last = events.last().unwrap();
    assert!(last.get("encrypted_abort").is_some());
    let seq = (events.len() - 1) as u64;
    let (abort_val, _) = decrypt_response_payload_for_client(
        last["encrypted_abort"].as_str().unwrap(),
        algo,
        &secret,
        &client_pub,
        &nonce,
        Endpoint::ChatCompletions,
        true,
        FrameKind::StreamAbort,
        seq,
        true,
    )
    .unwrap();
    assert_eq!(abort_val["chunk_count"], seq);
    assert_eq!(abort_val["error"]["code"], 500);
}

#[tokio::test]
async fn v4_sanitizes_inner_options_and_enforces_tee_contracts() {
    let mock_router = Router::new()
        .route("/v1/chat/completions", post(|| async { Json(json!({})) }))
        .route("/v1/rerank", post(|| async { Json(json!({})) }))
        .route("/v1/score", post(|| async { Json(json!({})) }));
    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    let app = common::build_test_app(&mock_url, common::TestAppOptions::default());

    let algo = EncryptionAlgo::Ed25519;
    let client = TestClientKeys::new(64);
    let client_pub = client.canonical_pub(algo);
    let server_pub = server_canonical_pub(&server_signing, algo);

    // 1. Inner prompt_logprobs & auto_redact:true return generic sanitized 400 (never leaking option name).
    for (idx, inner) in [
        json!({"model": "test-model", "stream": false, "prompt_logprobs": 0, "messages": [{"role": "user", "content": "hi"}]}),
        json!({"model": "test-model", "stream": false, "auto_redact": true, "messages": [{"role": "user", "content": "hi"}]}),
    ]
    .into_iter()
    .enumerate()
    {
        let (enc, _) = encrypt_request_envelope_for_client(
            &inner,
            Endpoint::ChatCompletions,
            "test-model",
            false,
            algo,
            &server_pub,
            &client_pub,
            now_unix_secs(),
            [0xF6 + idx as u8; 16],
        )
        .unwrap();
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .header("x-signing-algo", "ed25519")
                    .header("x-client-pub-key", hex::encode(&client_pub))
                    .header("x-encryption-version", "4")
                    .body(Body::from(
                        serde_json::to_vec(
                            &json!({"model": "test-model", "stream": false, "encrypted_request": enc}),
                        )
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let text = String::from_utf8_lossy(
            &axum::body::to_bytes(resp.into_body(), 1024 * 1024)
                .await
                .unwrap(),
        )
        .to_string();
        assert!(!text.contains("prompt_logprobs"));
        assert!(!text.contains("auto_redact"));
    }

    // 2. Outer stream: null rejected.
    let resp_null = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(
                        &json!({"model": "test-model", "stream": null, "encrypted_request": "aa"}),
                    )
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_null.status(), StatusCode::BAD_REQUEST);

    // 3. Rerank top_n: 0 and Score empty text_1 rejected with sanitized 400.
    let (enc_rr, _) = encrypt_request_envelope_for_client(
        &json!({"model": "test-model", "query": "q", "documents": ["d1"], "top_n": 0}),
        Endpoint::Rerank,
        "test-model",
        false,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        [0xF8; 16],
    )
    .unwrap();
    let rr_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/rerank")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(
                        &json!({"model": "test-model", "encrypted_request": enc_rr}),
                    )
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rr_resp.status(), StatusCode::BAD_REQUEST);

    let (enc_sc, _) = encrypt_request_envelope_for_client(
        &json!({"model": "test-model", "text_1": "   ", "text_2": "ok"}),
        Endpoint::Score,
        "test-model",
        false,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        [0xF9; 16],
    )
    .unwrap();
    let sc_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/score")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(
                        &json!({"model": "test-model", "encrypted_request": enc_sc}),
                    )
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sc_resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn v4_stream_batch_transform_error_preserves_preceding_sequence_before_abort() {
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async move {
            // Single HTTP chunk with one valid SSE event followed by malformed JSON.
            let body = concat!(
                "data: {\"id\":\"chatcmpl-batch\",\"object\":\"chat.completion.chunk\",\"created\":1700000100,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hello\"}}]}\n\n",
                "data: {not valid json\n\n"
            );
            (
                [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                body,
            )
        }),
    );

    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    let app = common::build_test_app(&mock_url, common::TestAppOptions::default());

    let algo = EncryptionAlgo::Ed25519;
    let client = TestClientKeys::new(91);
    let client_pub = client.canonical_pub(algo);
    let server_pub = server_canonical_pub(&server_signing, algo);
    let req_nonce = [0x91; 16];

    let (enc_req, req_secret) = encrypt_request_envelope_for_client(
        &json!({"model": "test-model", "stream": true, "messages": [{"role": "user", "content": "hi"}]}),
        Endpoint::ChatCompletions,
        "test-model",
        true,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        req_nonce,
    )
    .unwrap();

    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "test-model",
                        "stream": true,
                        "encrypted_request": enc_req
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let body_text = std::str::from_utf8(&body_bytes).unwrap();
    let data_lines: Vec<&str> = body_text
        .lines()
        .filter_map(|l| l.strip_prefix("data: ").map(str::trim))
        .collect();
    assert_eq!(
        data_lines.len(),
        3,
        "expected event 0, abort 1, [DONE]: {body_text}"
    );
    assert_eq!(data_lines[2], "[DONE]");

    let ev0: Value = serde_json::from_str(data_lines[0]).unwrap();
    let (dec0, salt0) = decrypt_response_payload_for_client(
        ev0["encrypted_event"].as_str().unwrap(),
        algo,
        &req_secret,
        &client_pub,
        &req_nonce,
        Endpoint::ChatCompletions,
        true,
        FrameKind::StreamEvent,
        0,
        false,
    )
    .unwrap();
    assert_eq!(dec0["choices"][0]["delta"]["content"], "hello");

    let abort_ev: Value = serde_json::from_str(data_lines[1]).unwrap();
    let (dec_abort, salt1) = decrypt_response_payload_for_client(
        abort_ev["encrypted_abort"].as_str().unwrap(),
        algo,
        &req_secret,
        &client_pub,
        &req_nonce,
        Endpoint::ChatCompletions,
        true,
        FrameKind::StreamAbort,
        1,
        true,
    )
    .unwrap();
    assert_eq!(salt0, salt1);
    assert_eq!(dec_abort["chunk_count"], 1);
    assert_eq!(dec_abort["error"]["code"], 502);
}

#[tokio::test]
async fn v4_stream_split_first_event_error_after_keepalive_releases_replay_nonce() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_ref = attempts.clone();

    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let attempts = attempts_ref.clone();
            async move {
                let n = attempts.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    // Deliver a keepalive followed by an admission 503 split across chunks.
                    let chunks: Vec<Result<axum::body::Bytes, std::io::Error>> = vec![
                        Ok(axum::body::Bytes::from_static(b": keepalive\n\n")),
                        Ok(axum::body::Bytes::from_static(b"data: {\"error\":")),
                        Ok(axum::body::Bytes::from_static(
                            b"{\"message\":\"Queue full\",\"type\":\"server_error\",\"code\":503}}\n\n",
                        )),
                    ];
                    let stream = futures_util::stream::unfold(chunks.into_iter(), |mut iter| async move {
                        let item = iter.next()?;
                        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
                        Some((item, iter))
                    });
                    return (
                        [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                        Body::from_stream(stream),
                    )
                        .into_response();
                }

                let ok_sse = concat!(
                    "data: {\"id\":\"chatcmpl-retry-ok\",\"object\":\"chat.completion.chunk\",\"created\":1700000101,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"}}]}\n\n",
                    "data: [DONE]\n\n"
                );
                (
                    [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                    ok_sse,
                )
                    .into_response()
            }
        }),
    );

    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    let app = common::build_test_app(&mock_url, common::TestAppOptions::default());

    let algo = EncryptionAlgo::Ed25519;
    let client = TestClientKeys::new(92);
    let client_pub = client.canonical_pub(algo);
    let server_pub = server_canonical_pub(&server_signing, algo);
    let req_nonce = [0x92; 16];

    let (enc_req, req_secret) = encrypt_request_envelope_for_client(
        &json!({"model": "test-model", "stream": true, "messages": [{"role": "user", "content": "hi"}]}),
        Endpoint::ChatCompletions,
        "test-model",
        true,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        req_nonce,
    )
    .unwrap();
    let body_bytes = serde_json::to_vec(&json!({
        "model": "test-model",
        "stream": true,
        "encrypted_request": enc_req
    }))
    .unwrap();

    // Attempt 1: split 503 after keepalive -> HTTP 503 and nonce released.
    let r1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(body_bytes.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::SERVICE_UNAVAILABLE);

    // Attempt 2: retrying the exact same encrypted request must succeed.
    let r2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(body_bytes.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    let r2_body = axum::body::to_bytes(r2.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let r2_lines: Vec<&str> = std::str::from_utf8(&r2_body)
        .unwrap()
        .lines()
        .filter_map(|l| l.strip_prefix("data: ").map(str::trim))
        .collect();
    assert_eq!(r2_lines.len(), 3);
    let ev0: Value = serde_json::from_str(r2_lines[0]).unwrap();
    let (dec0, _) = decrypt_response_payload_for_client(
        ev0["encrypted_event"].as_str().unwrap(),
        algo,
        &req_secret,
        &client_pub,
        &req_nonce,
        Endpoint::ChatCompletions,
        true,
        FrameKind::StreamEvent,
        0,
        false,
    )
    .unwrap();
    assert_eq!(dec0["choices"][0]["delta"]["content"], "ok");

    // Attempt 3: nonce is now permanently committed -> e2ee_replay.
    let r3 = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(body_bytes))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::BAD_REQUEST);
    let r3_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(r3.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(r3_json["error"]["code"], "e2ee_replay");
}

#[tokio::test]
async fn v4_first_token_deadline_after_dispatch_returns_non_retryable_504_and_commits_nonce() {
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            // Delay past the first-token deadline so the streaming task has
            // already been spawned and may have dispatched to the engine.
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            (
                StatusCode::OK,
                [(
                    axum::http::header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream"),
                )],
                "data: [DONE]\n\n",
            )
                .into_response()
        }),
    );
    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    let app = common::build_test_app(
        &mock_url,
        common::TestAppOptions {
            first_token_deadline_ms: Some(40),
            ..Default::default()
        },
    );

    let algo = EncryptionAlgo::Ed25519;
    let client = TestClientKeys::new(91);
    let client_pub = client.canonical_pub(algo);
    let server_pub = server_canonical_pub(&server_signing, algo);
    let nonce = [0x91; 16];
    let (enc, _) = encrypt_request_envelope_for_client(
        &json!({
            "model": "test-model",
            "stream": true,
            "messages": [{"role": "user", "content": "slow prefill"}]
        }),
        Endpoint::ChatCompletions,
        "test-model",
        true,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        nonce,
    )
    .unwrap();
    let req_bytes = serde_json::to_vec(
        &json!({"model": "test-model", "stream": true, "encrypted_request": enc}),
    )
    .unwrap();

    let r1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(req_bytes.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::GATEWAY_TIMEOUT);

    // Replay nonce must remain committed so retries cannot double-execute.
    let r2 = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(req_bytes))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::BAD_REQUEST);
    let r2_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(r2.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(r2_json["error"]["code"], "e2ee_replay");
}

#[tokio::test]
async fn v4_web_context_search_first_event_503_releases_replay_nonce_for_retry() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_bg = attempts.clone();
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let attempts = attempts_bg.clone();
            async move {
                let n = attempts.fetch_add(1, Ordering::SeqCst);
                let sse = if n == 0 {
                    "data: {\"error\":{\"message\":\"queue full\",\"type\":\"overloaded\",\"code\":503}}\n\n"
                } else {
                    concat!(
                        "data: {\"id\":\"chatcmpl-ws-retry\",\"object\":\"chat.completion.chunk\",\"created\":1700000105,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"search ok\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\n",
                        "data: [DONE]\n\n"
                    )
                };
                (
                    StatusCode::OK,
                    [(
                        axum::http::header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    )],
                    sse,
                )
                    .into_response()
            }
        }),
    );
    let mock_url = spawn_mock_server(mock_router).await;
    let server_signing = common::test_signing_pair();
    let app = common::build_test_app(
        &mock_url,
        common::TestAppOptions {
            web_context_search_url: Some(format!("{mock_url}/brave")),
            web_context_search_api_key: Some("test-brave-key".to_string()),
            ..Default::default()
        },
    );

    let algo = EncryptionAlgo::Ed25519;
    let client = TestClientKeys::new(92);
    let client_pub = client.canonical_pub(algo);
    let server_pub = server_canonical_pub(&server_signing, algo);
    let req_nonce = [0x92; 16];
    let (enc, req_secret) = encrypt_request_envelope_for_client(
        &json!({
            "model": "test-model",
            "stream": true,
            "tools": [{"type": "web_context_search"}],
            "messages": [{"role": "user", "content": "latest news"}]
        }),
        Endpoint::ChatCompletions,
        "test-model",
        true,
        algo,
        &server_pub,
        &client_pub,
        now_unix_secs(),
        req_nonce,
    )
    .unwrap();
    let body_bytes = serde_json::to_vec(
        &json!({"model": "test-model", "stream": true, "encrypted_request": enc}),
    )
    .unwrap();

    // Attempt 1: immediate HTTP-200 SSE queue-full 503 must surface as HTTP 503
    // and release the replay nonce rather than becoming a committed abort.
    let r1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(body_bytes.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::SERVICE_UNAVAILABLE);

    // Attempt 2 with identical encrypted envelope must succeed.
    let r2 = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .header("x-signing-algo", "ed25519")
                .header("x-client-pub-key", hex::encode(&client_pub))
                .header("x-encryption-version", "4")
                .body(Body::from(body_bytes))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    let r2_body = axum::body::to_bytes(r2.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let r2_lines: Vec<&str> = std::str::from_utf8(&r2_body)
        .unwrap()
        .lines()
        .filter_map(|l| l.strip_prefix("data: ").map(str::trim))
        .collect();
    assert!(r2_lines.len() >= 3);
    let ev0: Value = serde_json::from_str(r2_lines[0]).unwrap();
    let (dec0, _) = decrypt_response_payload_for_client(
        ev0["encrypted_event"].as_str().unwrap(),
        algo,
        &req_secret,
        &client_pub,
        &req_nonce,
        Endpoint::ChatCompletions,
        true,
        FrameKind::StreamEvent,
        0,
        false,
    )
    .unwrap();
    assert_eq!(dec0["choices"][0]["delta"]["content"], "search ok");
}
