mod common;

use aes_gcm::{
    aead::{Aead, Payload},
    Aes256Gcm, KeyInit,
};
use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
    response::IntoResponse,
    routing::post,
    Json, Router,
};
use futures_util::{stream, StreamExt};
use hpke::{
    aead::AesGcm256, kdf::HkdfSha256, kem::XWing, Deserializable, Kem, OpModeS, Serializable,
};
use ml_dsa::{MlDsa65, MlDsa87, MlDsaParams, Signature, Verifier, VerifyingKey};
use serde_json::{json, Value};
use sha2::{Digest, Sha512};
use std::time::{SystemTime, UNIX_EPOCH};
use tower::ServiceExt;
use vllm_proxy_rs::{
    encryption::v4::{build_response_aad, padded_frame_len, FrameKind},
    pq_v4::Profile,
    signing::EphemeralSigners,
};

const CHAT: &str = "/v1/chat/completions";
const TEXT: &str = "/v1/completions";
const MODEL: &str = "test-model";

#[derive(Clone, Copy, PartialEq)]
enum Scenario {
    Json,
    Stream,
    ConflictingId,
}

async fn model(Json(input): Json<Value>, scenario: Scenario) -> axum::response::Response {
    let text = input.get("prompt").is_some();
    let prompt = if text {
        &input["prompt"]
    } else {
        &input["messages"][0]["content"]
    };
    assert_eq!(prompt, "ping");
    let id = "chatcmpl-pq";
    if input["stream"] == true {
        let mut event = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "model": MODEL,
            "created": 1,
            "choices": [{
                "index": 0,
                "delta": {"content": "pong"},
                "finish_reason": "stop"
            }]
        });
        if text {
            event["object"] = json!("text_completion");
            let choice = &mut event["choices"][0];
            choice["text"] = choice["delta"]["content"].take();
            choice.as_object_mut().unwrap().remove("delta");
        }

        let mut last = event.clone();
        last["id"] = match scenario {
            Scenario::ConflictingId => json!("other"),
            _ => json!("  "),
        };
        let mut data = format!(
            "data: {{\"id\":\"\",\"choices\":[]}}\n\ndata: {event}\n\ndata: {last}\n\ndata: [DONE]\n\n"
        );
        if scenario != Scenario::ConflictingId {
            let mut tail = event.clone();
            tail["error"] = json!("late");
            data.push_str(&format!("data: {tail}\n\n"));
        }

        // Leave the upstream connection open after the terminal record.
        let chunks = stream::iter([Ok::<_, std::io::Error>(data)]).chain(stream::pending());
        return (
            [("content-type", "text/event-stream")],
            Body::from_stream(chunks),
        )
            .into_response();
    }
    Json(json!({
        "id": id,
        "model": MODEL,
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "pong"},
            "finish_reason": "stop"
        }]
    }))
    .into_response()
}

fn check_signature<P: MlDsaParams>(key: &str, signature: &[u8], text: &str) {
    let key = hex::decode(key).unwrap();
    let key = VerifyingKey::<P>::decode(key.as_slice().try_into().unwrap());
    let sig = Signature::<P>::try_from(signature).unwrap();
    key.verify(text.as_bytes(), &sig).unwrap();
    assert!(key.verify(b"wrong receipt", &sig).is_err());
}

#[tokio::test]
async fn pq_v4_roundtrip() {
    for path in [CHAT, TEXT] {
        for scenario in [Scenario::Json, Scenario::Stream, Scenario::ConflictingId] {
            let (app, signers) = fixture(path, scenario).await;
            for profile in [Profile::MlDsa65, Profile::MlDsa87] {
                let test = roundtrip(&app, &signers, profile, path, scenario);
                tokio::time::timeout(std::time::Duration::from_secs(10), test)
                    .await
                    .expect("a complete response must not wait for upstream EOF");
            }
        }
    }
}

async fn fixture(path: &str, scenario: Scenario) -> (Router, EphemeralSigners) {
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let upstream = Router::new().route(path, post(move |input| model(input, scenario)));
    tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });
    let signers = EphemeralSigners::generate();
    let app = common::build_test_app(
        &url,
        common::TestAppOptions {
            ephemeral_signers: Some(signers.clone()),
            ..Default::default()
        },
    );
    (app, signers)
}

async fn roundtrip(
    app: &Router,
    signers: &EphemeralSigners,
    profile: Profile,
    path: &str,
    scenario: Scenario,
) {
    let stream = scenario != Scenario::Json;
    let conflict = scenario == Scenario::ConflictingId;
    let keys = &signers.pq;
    let pin = keys.bundle(profile, MODEL).unwrap();
    let public =
        <XWing as Kem>::PublicKey::from_bytes(&hex::decode(&keys.encryption_public_key).unwrap())
            .unwrap();

    let aad = [
        b"nearai-e2ee-request-v4".as_slice(),
        &[profile.suite()],
        &pin,
        &[0],
        path.as_bytes(),
        &[0],
        MODEL.as_bytes(),
        &[0, u8::from(stream)],
    ]
    .concat();
    let (enc, mut sender) =
        hpke::setup_sender::<AesGcm256, HkdfSha256, XWing>(&OpModeS::Base, &public, &aad).unwrap();
    let id = [u8::from(stream); 16];
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let mut input = json!({"model": MODEL, "stream": stream});
    if path == TEXT {
        input["prompt"] = json!("ping");
    } else {
        input["messages"] = json!([{"role": "user", "content": "ping"}]);
    }
    let inner = serde_json::to_vec(&input).unwrap();
    let mut frame = [
        &[4u8][..],
        &time.to_be_bytes(),
        &id,
        &(inner.len() as u32).to_be_bytes(),
        &inner,
    ]
    .concat();
    frame.resize(padded_frame_len(frame.len(), 256), 0);
    let ciphertext = sender.seal(&frame, &aad).unwrap();
    let blob = hex::encode([enc.to_bytes().as_slice(), &ciphertext].concat());
    let body = serde_json::to_vec(&json!({
        "model": MODEL,
        "stream": stream,
        "encrypted_request": blob,
    }))
    .unwrap();

    let auth = reqwest::Client::new()
        .post("https://example.test")
        .bearer_auth(common::TEST_TOKEN)
        .build()
        .unwrap()
        .headers()["authorization"]
        .clone();
    let send = |pin: &[u8], algo: &str| {
        Request::post(path)
            .header("authorization", auth.clone())
            .header("content-type", "application/json")
            .header("x-encryption-version", "4")
            .header("x-signing-algo", algo)
            .header("x-key-mode", "ephemeral")
            .header(
                "x-model-pub-key",
                format!("{:02x}{}", profile.suite(), hex::encode(pin)),
            )
            .body(Body::from(body.clone()))
            .unwrap()
    };

    let other = match profile {
        Profile::MlDsa65 => Profile::MlDsa87,
        Profile::MlDsa87 => Profile::MlDsa65,
    };
    let mismatch = send(&pin, other.name());
    assert_eq!(
        app.clone().oneshot(mismatch).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );
    for name in [
        "x-key-mode",
        "x-encryption-version",
        "x-signing-algo",
        "x-model-pub-key",
    ] {
        let mut stripped = send(&pin, profile.name());
        stripped.headers_mut().remove(name);
        assert_eq!(
            app.clone().oneshot(stripped).await.unwrap().status(),
            StatusCode::BAD_REQUEST
        );
    }

    for (name, value) in [
        ("x-client-pub-key", "00"),
        ("x-key-mode", "ephemeral"),
        ("x-model-pub-key", "00"),
    ] {
        let mut mixed = send(&pin, profile.name());
        mixed.headers_mut().append(name, value.parse().unwrap());

        let response = app.clone().oneshot(mixed).await.unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{name}");
    }

    let stale = send(&[0; 64], profile.name());
    assert_eq!(
        app.clone().oneshot(stale).await.unwrap().status(),
        StatusCode::CONFLICT
    );

    let response = app
        .clone()
        .oneshot(send(&pin, profile.name()))
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let events = if stream {
        let wire = std::str::from_utf8(&bytes).unwrap();
        assert!(wire.ends_with("data: [DONE]\n\n"));
        assert_eq!(wire.matches("[DONE]").count(), 1);
        wire.lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|line| *line != "[DONE]")
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>()
    } else {
        vec![serde_json::from_slice(&bytes).unwrap()]
    };
    let expected = match scenario {
        Scenario::Json => 1,
        Scenario::Stream => 4,
        Scenario::ConflictingId => 3,
    };
    assert_eq!(events.len(), expected);
    for (seq, event) in events.iter().enumerate() {
        let (name, kind, terminal) = match (stream, seq) {
            (false, _) => ("encrypted_response", FrameKind::Response, true),
            (true, 2) if conflict => ("encrypted_abort", FrameKind::StreamAbort, true),
            (true, 0..=2) => ("encrypted_event", FrameKind::StreamEvent, false),
            (true, _) => ("encrypted_end", FrameKind::StreamEnd, true),
        };
        let raw = hex::decode(event[name].as_str().unwrap()).unwrap();
        let salt: &[u8; 16] = raw[..16].try_into().unwrap();
        let info = |label: &[u8]| [label, &[profile.suite()], &id, salt].concat();
        let mut key = [0; 32];
        let mut nonce = [0; 12];
        sender
            .export(&info(b"nearai-e2ee-response-key-v4\0"), &mut key)
            .unwrap();
        sender
            .export(&info(b"nearai-e2ee-response-nonce-v4\0"), &mut nonce)
            .unwrap();
        for (dst, byte) in nonce[4..].iter_mut().zip((seq as u64).to_be_bytes()) {
            *dst ^= byte;
        }

        let aad = build_response_aad(
            profile.suite(),
            &pin,
            &id,
            salt,
            path,
            stream,
            kind,
            seq as u64,
            terminal,
        );
        let frame = Aes256Gcm::new((&key).into())
            .decrypt(
                &nonce.into(),
                Payload {
                    msg: &raw[16..],
                    aad: &aad,
                },
            )
            .unwrap();
        let len = u32::from_be_bytes(frame[..4].try_into().unwrap()) as usize;
        let inner = &frame[4..4 + len];
        assert!(frame[4 + len..].iter().all(|byte| *byte == 0));
        if conflict && seq == 2 {
            let aborted: Value = serde_json::from_slice(inner).unwrap();

            assert_eq!(aborted["chunk_count"], 2);
            assert!(aborted["error"].is_object());
        } else if stream && matches!(seq, 0 | 2) {
            let decrypted: Value = serde_json::from_slice(inner).unwrap();

            assert!(decrypted.get("id").is_none());
            assert!(event.get("id").is_none());
        } else {
            assert_eq!(event["id"], "chatcmpl-pq");
        }

        if seq == usize::from(stream) {
            assert!(std::str::from_utf8(inner).unwrap().contains("pong"));
        }
    }

    let wrong_lookup = Request::get(format!(
        "/v1/signature/chatcmpl-pq?signing_algo={}",
        other.name()
    ))
    .header("authorization", auth.clone())
    .body(Body::empty())
    .unwrap();
    assert_eq!(
        app.clone().oneshot(wrong_lookup).await.unwrap().status(),
        StatusCode::NOT_FOUND
    );

    let lookup = Request::get(format!(
        "/v1/signature/chatcmpl-pq?signing_algo={}",
        profile.name()
    ))
    .header("authorization", auth.clone())
    .body(Body::empty())
    .unwrap();
    let receipt = app.clone().oneshot(lookup).await.unwrap();
    if conflict {
        assert_eq!(receipt.status(), StatusCode::NOT_FOUND);
        return;
    }
    assert_eq!(receipt.status(), StatusCode::OK);

    let receipt: Value =
        serde_json::from_slice(&to_bytes(receipt.into_body(), 1 << 20).await.unwrap()).unwrap();
    let (address, _, key) = keys.identity(profile);
    let expected = json!([
        "nearai-e2ee-receipt-v1",
        profile.name(),
        address,
        hex::encode(pin),
        hex::encode(id),
        path,
        MODEL,
        stream,
        "success",
        hex::encode(Sha512::digest(&body)),
        hex::encode(Sha512::digest(&bytes))
    ])
    .to_string();
    assert_eq!(receipt["text"], expected);

    let original = receipt["signature"].as_str().unwrap();
    let resigned = keys.sign(profile, expected.as_bytes()).unwrap();
    assert_ne!(original, resigned);

    for encoded in [original, &resigned] {
        let signature = hex::decode(encoded).unwrap();
        match profile {
            Profile::MlDsa65 => check_signature::<MlDsa65>(key, &signature, &expected),
            Profile::MlDsa87 => check_signature::<MlDsa87>(key, &signature, &expected),
        }
    }

    assert!(!app
        .clone()
        .oneshot(send(&pin, profile.name()))
        .await
        .unwrap()
        .status()
        .is_success());
}
