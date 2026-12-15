use axum::body::Body;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::Response;
use axum::Extension;

use crate::auth::RequireAuth;
use crate::backend_affinity::{parse_replica_hint, ReplicaHint};
use crate::encryption::{self, Endpoint};
use crate::error::AppError;
use crate::proxy::{self, make_usage_reporter, ProxyOpts, ResponseShape, UsageType};
use crate::routes::chat::{
    read_body_with_limit, resolve_request_hash_for_signing, trusted_include_usage,
};
use crate::routes::completion_placement::place_completion;
use crate::routes::ROUTE_COMPLETIONS;
use crate::{AppState, TracingIds};

/// POST /v1/completions
pub async fn completions(
    State(state): State<AppState>,
    auth: RequireAuth,
    Extension(tracing_ids): Extension<TracingIds>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, AppError> {
    let request_body = read_body_with_limit(body, state.config.max_request_size).await?;

    let mut request_json = proxy::parse_json_object(&request_body)?;

    // Extract encryption context from headers and enforce configured floor.
    let enc_ctx = encryption::extract_encryption_context_with_min_version(
        &headers,
        state.config.min_e2ee_version,
    )?;
    let ephemeral_signer = crate::ephemeral_keys::select_signer(
        &headers,
        enc_ctx.as_ref(),
        state.ephemeral_signers.as_ref(),
    )?;
    let tracing_ids = tracing_ids.with_authenticated_context(&headers, &auth);

    let original_request_hash = Some(resolve_request_hash_for_signing(
        &request_body,
        enc_ctx.as_ref(),
    ));

    // Decrypt request payload before mutating proxy-controlled fields (see chat route).
    let active_enc = match enc_ctx {
        Some(ctx) => Some(encryption::decrypt_request_with_signer(
            &mut request_json,
            Endpoint::Completions,
            ctx,
            &state.signing,
            ephemeral_signer.map(|signer| (signer, state.config.model_name.as_str())),
            &state.e2ee_replay_cache,
        )?),
        None => None,
    };

    let replay_enc = active_enc.clone();
    let is_v4 = active_enc
        .as_ref()
        .is_some_and(encryption::ActiveEncryption::is_v4);
    let result = completions_post_decrypt(
        state.clone(),
        auth,
        tracing_ids,
        headers,
        request_json,
        original_request_hash,
        active_enc,
    )
    .await;
    match result {
        Ok(resp) => Ok(resp),
        Err(err) => {
            if let Some(ref enc) = replay_enc {
                if err.is_guaranteed_pre_execution_failure() {
                    enc.release_replay();
                } else {
                    enc.commit_replay();
                }
            }
            Err(err.for_encrypted_v4_post_decrypt(is_v4))
        }
    }
}

async fn completions_post_decrypt(
    state: AppState,
    auth: RequireAuth,
    tracing_ids: TracingIds,
    headers: HeaderMap,
    mut request_json: serde_json::Value,
    original_request_hash: Option<String>,
    active_enc: Option<encryption::ActiveEncryption>,
) -> Result<Response, AppError> {
    let is_v4 = active_enc
        .as_ref()
        .is_some_and(encryption::ActiveEncryption::is_v4);

    // Strip client-supplied engine request id fields after hashing and decrypting.
    proxy::strip_client_request_ids(&mut request_json);

    // Engine `priority`: the proxy decides it (trusted callers may set it via
    // header; any client value is discarded).
    crate::priority::apply_priority(
        &mut request_json,
        &headers,
        auth.cloud_api_key.is_none(),
        state.config.priority_lower_first,
    );
    // Engine prompt-cache namespace; see the chat route.
    if is_v4 {
        let seed = active_enc
            .as_ref()
            .and_then(encryption::ActiveEncryption::v4_cache_isolation_seed);
        crate::cache_salt::apply_for_e2ee_v4(
            &mut request_json,
            &headers,
            &auth,
            seed.as_ref().map(|s| s.as_slice()),
        )?;
    } else {
        crate::cache_salt::apply(&mut request_json, &headers, &auth)?;
    }
    // See the chat route: the check runs on the body that is forwarded.
    crate::model_guard::guard_request_body(
        &request_json,
        if auth.cloud_api_key.is_some() {
            Some(&state.config.model_name)
        } else {
            crate::model_guard::checked_model(&state)
        },
    )?;
    crate::model_guard::apply_backend_lora(&state, &mut request_json);
    // The field rules and media inlining (`forward_body.rs`); the body is
    // re-serialized below in any case.
    crate::forward_body::prepare(
        &state.config,
        crate::forward_body::Rules::Completion,
        &mut request_json,
    )
    .await?;
    // Size bonus on the engine `priority`, from the decrypted prompt; see the
    // chat route.
    if let Some(tiers) = &state.config.priority_size_tiers {
        crate::priority::apply_size_bonus(
            &mut request_json,
            tiers,
            crate::priority::BodyKind::Completion,
            state.config.priority_lower_first,
        );
    }

    let is_stream = request_json
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // For cloud API key requests with streaming, force include_usage AND
    // continuous_usage_stats so the backend sends running cumulative token counts
    // on every chunk, making an interrupted stream billable (nearai/infra#98).
    // include_usage alone only emits usage in the final chunk, which a stream
    // interrupted before [DONE] never reaches.
    let force_stream_usage = auth.cloud_api_key.is_some()
        || trusted_include_usage(&headers, auth.cloud_api_key.is_none());
    if force_stream_usage && is_stream {
        let stream_opts = request_json
            .get("stream_options")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        let mut stream_opts = stream_opts;
        stream_opts.insert("include_usage".into(), true.into());
        stream_opts.insert("continuous_usage_stats".into(), true.into());
        request_json["stream_options"] = serde_json::Value::Object(stream_opts);
    }

    let modified_body =
        serde_json::to_vec(&request_json).map_err(|e| AppError::Internal(e.into()))?;

    // Build encryption transforms if active
    let proxy_replay_enc = active_enc.clone();
    let (response_transform, chunk_transform, stream_end_transform) = if let Some(enc) = active_enc
    {
        let signing = state.signing.clone();
        let response_tx = encryption::make_active_response_transform(
            Endpoint::Completions,
            enc.clone(),
            signing.clone(),
        );
        let (chunk_tx, end_tx) =
            encryption::make_active_stream_transforms(Endpoint::Completions, enc, signing);
        (Some(response_tx), Some(chunk_tx), end_tx)
    } else {
        (None, None, None)
    };

    // Placement hint from cloud-api, same trust predicate as chat completions
    // and `X-NearAI-Priority`: honoured only for a caller authenticated with
    // the proxy's own config token, not an `sk-` API key.
    let hint = if auth.cloud_api_key.is_none() {
        parse_replica_hint(&headers)
    } else {
        ReplicaHint::Absent
    };
    let placed = place_completion(&state, ROUTE_COMPLETIONS, None, hint)?;

    let opts = ProxyOpts {
        signing: state.signing.clone(),
        cache: state.cache.clone(),
        id_prefix: "cmpl".to_string(),
        model_name: state.config.model_name.clone(),
        usage_reporter: make_usage_reporter(&auth, &state),
        usage_type: UsageType::ChatCompletion,
        request_hash: original_request_hash,
        response_transform,
        chunk_transform,
        stream_end_transform,
        replay_enc: proxy_replay_enc,
        backend_guard: Some(placed.backend_guard),
        stream_idle_timeout_secs: state.config.stream_idle_timeout_secs,
        map_queue_full_to_429: state.config.map_queue_full_to_429,
        response_shape: ResponseShape::TextCompletion,
        tracing_ids: Some(tracing_ids),
        upstream_data_parallel_rank: None,
        connect_failover: placed.connect_failover,
    };

    if is_stream {
        proxy::proxy_streaming_request(&state.http_client, &placed.url, modified_body, opts).await
    } else {
        proxy::proxy_json_request(&state.http_client, &placed.url, modified_body, opts).await
    }
}
