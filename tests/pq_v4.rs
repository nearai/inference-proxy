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

const PATH: &str = "/v1/chat/completions";
const MODEL: &str = "test-model";

async fn model(Json(input): Json<Value>) -> axum::response::Response {
    assert_eq!(input["messages"][0]["content"], "ping");
    let id = "chatcmpl-pq";
    if input["stream"] == true {
        let event = json!({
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
        return (
            [("content-type", "text/event-stream")],
            format!("data: {{\"id\":\"\",\"choices\":[]}}\n\ndata: {event}\n\ndata: {{\"id\":\"  \",\"choices\":[]}}\n\ndata: [DONE]\n\n"),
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
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let upstream = Router::new().route(PATH, post(model));
    tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });
    let signers = EphemeralSigners::generate();
    let app = common::build_test_app(
        &url,
        common::TestAppOptions {
            ephemeral_signers: Some(signers.clone()),
            ..Default::default()
        },
    );
    for profile in [Profile::MlDsa65, Profile::MlDsa87] {
        for stream in [false, true] {
            roundtrip(&app, &signers, profile, stream).await;
        }
    }
}

async fn roundtrip(app: &Router, signers: &EphemeralSigners, profile: Profile, stream: bool) {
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
        PATH.as_bytes(),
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
    let inner = serde_json::to_vec(&json!({
        "model": MODEL,
        "stream": stream,
        "messages": [{"role": "user", "content": "ping"}],
    }))
    .unwrap();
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
        Request::post(PATH)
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
        ("x-gateway-signing-algo", profile.name()),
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
        std::str::from_utf8(&bytes)
            .unwrap()
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|line| *line != "[DONE]")
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>()
    } else {
        vec![serde_json::from_slice(&bytes).unwrap()]
    };
    assert_eq!(events.len(), if stream { 4 } else { 1 });
    for (seq, event) in events.iter().enumerate() {
        let (name, kind, terminal) = match (stream, seq) {
            (false, _) => ("encrypted_response", FrameKind::Response, true),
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
            PATH,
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
        if stream && matches!(seq, 0 | 2) {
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
        PATH,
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
