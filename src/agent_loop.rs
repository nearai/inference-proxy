//! Server-side agent loop for `/v1/chat/completions`.
//!
//! Opt-in via a single namespaced tool: `{"type":"web_context_search"}`. When
//! that exact tool is present (no other tools, streaming on, Brave creds
//! configured), this module drives a tool-call loop entirely inside the CVM:
//! the model emits a tool call, we call the Brave LLM Context API, splice the
//! result back into the conversation as a synthetic SSE chunk, and re-issue
//! the upstream request until the model stops asking for tools. An optional
//! `count` on the tool entry (0 to 20) caps the sources each search returns;
//! 0 runs no search.
//!
//! Anything that doesn't match the trigger falls through to the existing
//! pass-through path in `routes::chat`. Nothing about non-agent-loop requests
//! changes.
//!
//! Privacy: the only thing that egresses the CVM is the search query, going
//! directly to Brave under TLS. Tool args and results live in process memory
//! for the lifetime of the request and are dropped on completion. No state is
//! kept in `AppState`.

use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::StatusCode;
use axum::response::Response;
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::{json, Value};
use tracing::{debug, error, info, warn};

use crate::auth::RequireAuth;
use crate::encryption::ChunkTransform;
use crate::error::AppError;
use crate::proxy::{
    add_direct_inference_id, content_type_is_event_stream, direct_stream_billing_id,
    extract_json_error, make_usage_reporter, normalize_chat_chunk, observe_stream_id,
    record_completed_request, report_stream_usage_on_finalize, tenant_context_label,
    StreamingGuard,
};
use crate::signing::BodyHasher;
use crate::{AppState, TracingIds};

pub const WEB_CONTEXT_SEARCH_TOOL_NAME: &str = "web_context_search";

const NEARAI_TOOL_RESULT_KEY: &str = "nearai_tool_result";
const NEARAI_LOOP_TERMINATED_KEY: &str = "nearai_loop_terminated";

/// Hard cap on bytes read from Brave's response body. The defaults we send
/// (`maximum_number_of_tokens=8192`, `maximum_number_of_urls=20`) should
/// produce well under this; the cap is a backstop against a misconfigured
/// or malicious search endpoint that returns an unbounded body.
const BRAVE_MAX_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

/// Hard cap on the formatted tool output that we emit downstream and feed
/// back to the model on the next iteration. Independent of Brave's input
/// caps so we don't depend on the upstream respecting them. Beyond this,
/// the output is truncated with a marker.
const MAX_FORMATTED_OUTPUT_BYTES: usize = 32 * 1024;

/// Tool output when a search has nothing to return (no usable results, or
/// `count` 0).
const NO_RESULTS: &str = "No results.";

/// Upper bound on how many `web_context_search` calls we execute in a single
/// iteration. We force `parallel_tool_calls: false`, but some engines (e.g.
/// SGLang serving GLM-5.1) ignore the flag and emit several calls anyway. We
/// run them all rather than dropping them back to the client (which can't
/// fulfil a server-side namespaced tool), but cap the count so a misbehaving
/// model can't fan out an unbounded number of Brave requests per iteration.
const MAX_TOOL_CALLS_PER_ITERATION: usize = 8;

/// Highest `count` a caller may set on the tool, and the count sent to the
/// search API when it sets none. Same range as cloud-api's `web_search`
/// `count` on `/v1/responses`.
pub const WEB_CONTEXT_SEARCH_MAX_COUNT: u32 = 20;

/// True iff the request's `tools` field is exactly one entry of type
/// `web_context_search`. Mixed tool types or multiple entries return false
/// and let the request flow through the existing pass-through path.
pub fn is_web_context_search_request(request_json: &Value) -> bool {
    let Some(tools) = request_json.get("tools").and_then(|v| v.as_array()) else {
        return false;
    };
    tools.len() == 1
        && tools[0].get("type").and_then(|v| v.as_str()) == Some(WEB_CONTEXT_SEARCH_TOOL_NAME)
}

/// The tool entry's optional `count` (`{"type":"web_context_search","count":5}`),
/// 0 to 20; `None` when absent or null. Read it before
/// `rewrite_tool_for_upstream`, which replaces the entry.
pub fn web_context_search_count(request_json: &Value) -> Result<Option<u32>, String> {
    let count = request_json
        .get("tools")
        .and_then(|v| v.as_array())
        .and_then(|tools| tools.first())
        .and_then(|tool| tool.get("count"));
    match count {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n <= WEB_CONTEXT_SEARCH_MAX_COUNT)
            .map(Some)
            .ok_or_else(|| "web_context_search count must be between 0 and 20".to_string()),
    }
}

/// Drive an agent loop for a `/v1/chat/completions` request.
///
/// Preconditions (checked by the caller in `routes::chat`):
/// - `request_json` has been decrypted in place (if E2EE is active)
/// - `request_json.tools == [{"type":"web_context_search"}]`
/// - `request_json.stream == true`
/// - `state.config.web_context_search_url` and `..._api_key` are set
/// - `count` comes from `web_context_search_count`
///
/// `request_hash` is the profile-specific digest of the original wire body, used unchanged in
/// the signed text — signature semantics match the non-loop path.
#[allow(clippy::too_many_arguments)]
pub async fn run_chat_completion(
    state: AppState,
    auth: RequireAuth,
    tracing_ids: TracingIds,
    request_hash: String,
    mut request_json: Value,
    stream_transforms: Option<(
        ChunkTransform,
        Option<crate::encryption::StreamEndTransform>,
    )>,
    replay_enc: Option<crate::encryption::ActiveEncryption>,
    count: Option<u32>,
) -> Result<Response, AppError> {
    let (chunk_transform, stream_end_transform) = match stream_transforms {
        Some((ct, et)) => (Some(ct), et),
        None => (None, None),
    };
    let request_started_at = Instant::now();
    // Rewrite our namespaced tool into a standard OpenAI `function` so the
    // upstream engine (vLLM/SGLang) emits tool_calls in its usual shape.
    rewrite_tool_for_upstream(&mut request_json);

    // Force stream + usage so we can splice tool results between iterations
    // and report aggregated token usage at the end. continuous_usage_stats is
    // required (not just include_usage) so every chunk carries running cumulative
    // usage: on an interrupted loop (client disconnect before the final chunk) we
    // still have token counts to bill. Because the counts are
    // cumulative per chunk, `ingest_chunk_metadata` keeps the latest value rather
    // than summing — otherwise this would overbill.
    request_json["stream"] = true.into();
    let mut stream_opts = request_json
        .get("stream_options")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    stream_opts.insert("include_usage".into(), true.into());
    stream_opts.insert("continuous_usage_stats".into(), true.into());
    request_json["stream_options"] = Value::Object(stream_opts);

    // Pick one backend; reuse it across every iteration so the engine can
    // prefix-cache across rounds (each iteration's prompt = prior iteration +
    // a few new messages, so the cache hit rate should be very high).
    let (upstream_url, backend_guard) = state.backend_pool.select_url("/v1/chat/completions");

    // Direct-key billing: refuse before dispatch when usage could not be
    // reported, and fix the billing ID now so the `inference-id` header on the
    // 200 and the usage report name the same inference. The provider chat ID
    // is still what the response carries and what the signature is cached
    // under. Trusted callers have no reporter, no billing ID and no header.
    let usage_reporter = make_usage_reporter(&auth, &state);
    let (billing_id, inference_id) = match direct_stream_billing_id(usage_reporter.as_ref())
        .map_err(|err| err.for_encrypted_request(chunk_transform.is_some()))?
    {
        Some((billing_id, inference_id)) => (Some(billing_id), Some(inference_id)),
        None => (None, None),
    };

    // Send the first upstream request synchronously so its HTTP status
    // propagates to the caller. Without this, a 400/429/503 from upstream
    // on iteration 0 would arrive as a 200 text/event-stream followed by a
    // broken / empty body, hiding the real failure from the client. Only
    // when this first call succeeds do we return 200 + spawn the loop.
    let first_request_body =
        serde_json::to_vec(&request_json).map_err(|e| AppError::Internal(e.into()))?;
    let first_stream = match send_upstream(
        &state.http_client,
        &upstream_url,
        first_request_body,
        &tracing_ids,
    )
    .await
    {
        Ok(resp) => {
            if stream_end_transform.is_some() && !content_type_is_event_stream(resp.headers()) {
                if let Some(ref enc) = replay_enc {
                    enc.commit_replay();
                }
                return Err(AppError::UpstreamParsed {
                    status: StatusCode::BAD_GATEWAY,
                    message: "Upstream did not return text/event-stream for encrypted stream"
                        .to_string(),
                    error_type: "upstream_error".to_string(),
                }
                .for_encrypted_request(true));
            }
            // Peek the first SSE event before committing the replay nonce or
            // returning HTTP 200 so immediate HTTP-200 queue-full rejections
            // stay retryable with the same encrypted v4 envelope.
            let wait = crate::proxy::first_event_peek(stream_end_transform.is_some());
            crate::proxy::peek_first_sse_stream(
                resp,
                &upstream_url,
                wait,
                state.config.map_queue_full_to_429,
                Some(&tracing_ids),
                replay_enc.as_ref(),
            )
            .await
            .map_err(|err| err.for_encrypted_request(chunk_transform.is_some()))?
        }
        Err(err) => {
            if !err.is_guaranteed_pre_execution_failure() {
                if let Some(ref enc) = replay_enc {
                    enc.commit_replay();
                }
            }
            return Err(err.for_encrypted_request(chunk_transform.is_some()));
        }
    };

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);

    let http_client = state.http_client.clone();
    let signing = crate::encryption::receipt_signer(&state.signing, replay_enc.as_ref());
    let cache = state.cache.clone();
    let model_name = state.config.model_name.clone();
    let max_iterations = state.config.agent_loop_max_iterations;
    let brave_url = state
        .config
        .web_context_search_url
        .clone()
        .expect("caller verified web_context_search_url is set");
    let brave_key = state
        .config
        .web_context_search_api_key
        .clone()
        .expect("caller verified web_context_search_api_key is set");
    let tool_timeout = Duration::from_secs(state.config.web_context_search_timeout_secs);
    let stream_idle_timeout_secs = state.config.stream_idle_timeout_secs;

    tokio::spawn(async move {
        // Keep the streaming_connections gauge accurate for the full loop
        // duration, the same way `proxy_streaming_request` does.
        let _streaming_guard = StreamingGuard::new();
        let _backend_guard = backend_guard;
        // Owned here, not by `drive_loop`, so the usage and metadata observed
        // before a mid-loop failure survive an `Err` for billing and v4 aborts.
        let mut usage = UsageTally::default();
        let mut last_meta = crate::encryption::StreamEndMetadata {
            id: None,
            object: Some("chat.completion.chunk".to_string()),
            created: None,
            model: Some(model_name.clone()),
        };
        let mut terminal_emitted = false;
        let outcome = drive_loop(
            signing.body_hasher(),
            LoopCtx {
                client: &http_client,
                upstream_url: &upstream_url,
                request_json: &mut request_json,
                tx: &tx,
                chunk_transform: chunk_transform.as_ref(),
                stream_end_transform: stream_end_transform.as_ref(),
                max_iterations,
                brave_url: &brave_url,
                brave_key: &brave_key,
                count,
                tool_timeout,
                stream_idle_timeout_secs,
                tracing_ids: &tracing_ids,
            },
            first_stream,
            &mut usage,
            &mut last_meta,
            &mut terminal_emitted,
        )
        .await;

        let totals = usage.totals();
        let input_tokens = i64::try_from(totals.prompt_tokens).unwrap_or(i64::MAX);
        let output_tokens = i64::try_from(totals.completion_tokens).unwrap_or(i64::MAX);
        let cached_tokens = totals
            .saw_cached
            .then(|| i64::try_from(totals.cached_tokens).unwrap_or(i64::MAX));
        let completed_cleanly = outcome
            .as_ref()
            .is_ok_and(|result| result.completed_cleanly);
        // Bill for the tokens already produced, even when the loop did NOT
        // finish cleanly (client disconnect, mid-loop error, or a failure that
        // ended `drive_loop` with `Err`): this must not be gated on a clean
        // [DONE], mirroring `proxy_streaming_request`. This
        // is the only report for the loop, under the billing ID the
        // `inference-id` header was derived from. The reporter only exists
        // for direct sk- requests; cloud-api's own InterceptStream is not in
        // that path, so this is the sole biller.
        report_stream_usage_on_finalize(
            &usage_reporter,
            Some(((input_tokens, output_tokens), cached_tokens)),
            billing_id.as_deref(),
            completed_cleanly,
            (
                &tracing_ids.request_id,
                tracing_ids.org_id_or_empty(),
                tracing_ids.workspace_id_or_empty(),
            ),
        );

        match outcome {
            Ok(result) => {
                info!(
                    request_id = %tracing_ids.request_id,
                    org_id = %tracing_ids.org_id_or_empty(),
                    workspace_id = %tracing_ids.workspace_id_or_empty(),
                    model = %model_name,
                    iterations = result.iterations,
                    terminated_by = %result.terminated_by,
                    input_tokens,
                    output_tokens,
                    completed_cleanly = result.completed_cleanly,
                    "agent loop completed"
                );

                // Only sign / cache when the stream closed cleanly (final `[DONE]`
                // was sent downstream): a partial response cannot be verified.
                if !result.completed_cleanly {
                    return;
                }
                let Some(chat_id) = result.chat_id.as_deref() else {
                    warn!("Agent loop completed without observing a chat id; skipping signature");
                    return;
                };
                let response_digest = result.hasher.finish();
                match signing.sign_digests(&model_name, &request_hash, &response_digest) {
                    Ok(signed) => match serde_json::to_string(&signed) {
                        Ok(signed_json) => {
                            cache.set_chat(
                                chat_id,
                                &signed_json,
                                crate::proxy::signature_owner(usage_reporter.as_ref()),
                            );
                            record_completed_request(
                                Some(&tracing_ids),
                                &model_name,
                                chat_id,
                                input_tokens,
                                output_tokens,
                                request_started_at.elapsed(),
                                "agent_loop",
                            );
                        }
                        Err(_) => error!(
                            error_kind = "serialization",
                            "Failed to serialize agent-loop signature"
                        ),
                    },
                    Err(_) => error!(
                        error_kind = "signing",
                        "Signing failed for agent loop response"
                    ),
                }
            }
            Err(err) => {
                error!(error_kind = "agent_loop", "Agent loop failed");
                if let Some(ref end_tx) = stream_end_transform {
                    let (code, err_type) = match &err {
                        AppError::Upstream { status, .. } => {
                            (Some(status.as_u16()), "upstream_error")
                        }
                        AppError::UpstreamParsed {
                            status, error_type, ..
                        } => (Some(status.as_u16()), error_type.as_str()),
                        _ => (Some(502), "upstream_error"),
                    };
                    let mut dummy_hasher = signing.body_hasher();
                    let _ = emit_v4_abort(
                        &tx,
                        &mut dummy_hasher,
                        Some(end_tx),
                        &last_meta,
                        &mut terminal_emitted,
                        code,
                        err_type,
                    )
                    .await;
                } else {
                    let _ = tx
                        .send(Err(std::io::Error::other("agent loop failed")))
                        .await;
                }
            }
        }
    });

    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let body = Body::from_stream(stream);
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(body)
        .expect("response builder");
    add_direct_inference_id(&mut response, inference_id);
    Ok(response)
}

/// Replace `{"type":"web_context_search"}` with a standard function tool so
/// the upstream engine knows how to advertise it to the model. The function
/// surface is intentionally narrow: only `query`. Brave-specific tuning
/// (max_urls, threshold, …) is fixed on our side and the model can't change
/// it via the tool schema, which keeps the prompt surface small and the
/// result shape predictable. The caller's `count` is read beforehand
/// (`web_context_search_count`).
///
/// Also forces `parallel_tool_calls: false`. Phase 1 caps execution at one
/// tool call per iteration; instructing the model not to emit more than one
/// keeps the upstream from producing tool calls we'd then drop.
pub(crate) fn rewrite_tool_for_upstream(request_json: &mut Value) {
    request_json["tools"] = json!([{
        "type": "function",
        "function": {
            "name": WEB_CONTEXT_SEARCH_TOOL_NAME,
            "description": "Search the web for source-grounded context to answer the user's question. Use this when up-to-date or citable information is needed. The query may include Brave search operators (quoted phrases, `site:`, `filetype:`, `-` to exclude).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query string."
                    }
                },
                "required": ["query"],
                "additionalProperties": false
            }
        }
    }]);
    // Phase 1: serialize tool calls — at most one per iteration.
    request_json["parallel_tool_calls"] = false.into();
}

struct LoopCtx<'a> {
    client: &'a reqwest::Client,
    upstream_url: &'a str,
    request_json: &'a mut Value,
    tx: &'a tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    chunk_transform: Option<&'a ChunkTransform>,
    stream_end_transform: Option<&'a crate::encryption::StreamEndTransform>,
    max_iterations: u32,
    brave_url: &'a str,
    brave_key: &'a str,
    /// Caller's `count`, if set; `Some(0)` skips the search call.
    count: Option<u32>,
    tool_timeout: Duration,
    stream_idle_timeout_secs: u64,
    tracing_ids: &'a TracingIds,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct IterUsage {
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    reasoning_tokens: u64,
    saw_cached: bool,
    saw_reasoning: bool,
}

impl IterUsage {
    fn has_any(&self) -> bool {
        self.prompt_tokens > 0
            || self.completion_tokens > 0
            || self.saw_cached
            || self.saw_reasoning
    }
}

/// Token usage observed so far in one loop. Each upstream call reports
/// cumulative counts on every chunk (continuous_usage_stats), so the latest
/// value of the call in progress replaces the previous one, and finished calls
/// add up: each iteration is a separate upstream call with its own counts.
/// Updated as chunks arrive, so the totals stay right when an iteration fails
/// part-way.
#[derive(Debug, Default)]
struct UsageTally {
    finished: IterUsage,
    current: IterUsage,
}

impl UsageTally {
    /// Latest cumulative counts of the call in progress.
    fn observe(&mut self, sample: IterUsage) {
        self.current = sample;
    }

    /// The call in progress ended: its latest counts are final.
    fn finish_iteration(&mut self) {
        self.finished.prompt_tokens = self
            .finished
            .prompt_tokens
            .saturating_add(self.current.prompt_tokens);
        self.finished.completion_tokens = self
            .finished
            .completion_tokens
            .saturating_add(self.current.completion_tokens);
        self.finished.cached_tokens = self
            .finished
            .cached_tokens
            .saturating_add(self.current.cached_tokens);
        self.finished.reasoning_tokens = self
            .finished
            .reasoning_tokens
            .saturating_add(self.current.reasoning_tokens);
        self.finished.saw_cached |= self.current.saw_cached;
        self.finished.saw_reasoning |= self.current.saw_reasoning;
        self.current = IterUsage::default();
    }

    /// Cumulative counts over every call so far, the one in progress included.
    fn totals(&self) -> IterUsage {
        IterUsage {
            prompt_tokens: self
                .finished
                .prompt_tokens
                .saturating_add(self.current.prompt_tokens),
            completion_tokens: self
                .finished
                .completion_tokens
                .saturating_add(self.current.completion_tokens),
            cached_tokens: self
                .finished
                .cached_tokens
                .saturating_add(self.current.cached_tokens),
            reasoning_tokens: self
                .finished
                .reasoning_tokens
                .saturating_add(self.current.reasoning_tokens),
            saw_cached: self.finished.saw_cached || self.current.saw_cached,
            saw_reasoning: self.finished.saw_reasoning || self.current.saw_reasoning,
        }
    }
}

struct LoopResult {
    chat_id: Option<String>,
    hasher: BodyHasher,
    iterations: u32,
    terminated_by: &'static str,
    /// True only if the loop closed cleanly (model stop / max_iterations
    /// terminator) and the final `[DONE]` was sent downstream. False on
    /// client disconnect or upstream stream ending without a `[DONE]`.
    completed_cleanly: bool,
}

async fn drive_loop(
    mut hasher: BodyHasher,
    ctx: LoopCtx<'_>,
    first_stream: crate::proxy::UpstreamByteStream,
    usage: &mut UsageTally,
    last_meta: &mut crate::encryption::StreamEndMetadata,
    terminal_emitted: &mut bool,
) -> Result<LoopResult, AppError> {
    let mut chat_id: Option<String> = None;
    let mut model_echo: Option<String> = None;
    let mut created: Option<i64> = None;
    let mut iterations: u32 = 0;
    let terminated_by;
    let mut completed_cleanly = false;
    // The iter-0 upstream stream is already opened and peeked (see
    // `run_chat_completion`); subsequent iterations build their own via
    // `send_upstream`.
    let mut next_stream: Option<crate::proxy::UpstreamByteStream> = Some(first_stream);

    loop {
        // Bail out early if the client has gone away — avoids issuing another
        // upstream LLM request or a Brave call we'd only throw away on send.
        if ctx.tx.is_closed() {
            terminated_by = "client_disconnect";
            break;
        }

        if iterations >= ctx.max_iterations {
            emit_max_iterations_terminator(
                ctx.tx,
                ctx.chunk_transform,
                &mut hasher,
                chat_id.as_deref(),
                model_echo.as_deref(),
                created,
            )
            .await?;
            forward_done(
                ctx.tx,
                &mut hasher,
                ctx.stream_end_transform,
                terminal_emitted,
                chat_id.as_deref(),
                model_echo.as_deref(),
                created,
            )
            .await?;
            terminated_by = "max_iterations";
            completed_cleanly = true;
            break;
        }

        // Acquire the upstream stream for this iteration. Iter 0 reuses
        // the synchronous first call from `run_chat_completion`; iter 1+
        // sends now, racing the send against client disconnect.
        let byte_stream = match next_stream.take() {
            Some(s) => s,
            None => {
                let body = serde_json::to_vec(ctx.request_json)
                    .map_err(|e| AppError::Internal(e.into()))?;
                let send_outcome = tokio::select! {
                    r = send_upstream(ctx.client, ctx.upstream_url, body, ctx.tracing_ids) => Some(r),
                    _ = ctx.tx.closed() => None,
                };
                let Some(send_outcome) = send_outcome else {
                    terminated_by = "client_disconnect";
                    break;
                };
                match send_outcome {
                    Ok(r) => {
                        if ctx.stream_end_transform.is_some()
                            && !content_type_is_event_stream(r.headers())
                        {
                            let _ = emit_v4_abort(
                                ctx.tx,
                                &mut hasher,
                                ctx.stream_end_transform,
                                last_meta,
                                terminal_emitted,
                                Some(502),
                                "upstream_error",
                            )
                            .await;
                            terminated_by = "upstream_error";
                            break;
                        }
                        Box::pin(r.bytes_stream()) as crate::proxy::UpstreamByteStream
                    }
                    Err(AppError::Upstream { status, body }) => {
                        warn!(
                            status = %status,
                            "upstream returned non-2xx mid-loop"
                        );
                        // Surface the failure to the client cleanly. Under E2EE
                        // v4, emit an authenticated `encrypted_abort` terminal
                        // frame (never sealing an error as an ordinary event).
                        let _ = body;
                        let status_code = status.as_u16();
                        if ctx.stream_end_transform.is_some() {
                            let _ = emit_v4_abort(
                                ctx.tx,
                                &mut hasher,
                                ctx.stream_end_transform,
                                last_meta,
                                terminal_emitted,
                                Some(status_code),
                                "upstream_error",
                            )
                            .await;
                        } else {
                            let code_str = status_code.to_string();
                            emit_synthetic_error_chunk(
                                ctx.tx,
                                ctx.chunk_transform,
                                &mut hasher,
                                chat_id.as_deref(),
                                model_echo.as_deref(),
                                created,
                                &format!("upstream returned HTTP {status_code} on a follow-up tool-loop iteration"),
                                "upstream_error",
                                Some(&code_str),
                            )
                            .await?;
                        }
                        terminated_by = "upstream_error";
                        break;
                    }
                    Err(other) => {
                        if ctx.stream_end_transform.is_some() {
                            let (code, err_type) = match &other {
                                AppError::UpstreamParsed {
                                    status, error_type, ..
                                } => (Some(status.as_u16()), error_type.as_str()),
                                _ => (Some(502), "upstream_error"),
                            };
                            let _ = emit_v4_abort(
                                ctx.tx,
                                &mut hasher,
                                ctx.stream_end_transform,
                                last_meta,
                                terminal_emitted,
                                code,
                                err_type,
                            )
                            .await;
                            terminated_by = "upstream_error";
                            break;
                        }
                        return Err(other);
                    }
                }
            }
        };

        iterations += 1;
        let iter_started = Instant::now();

        let iter_outcome = run_iteration(
            IterCtx {
                tx: ctx.tx,
                hasher: &mut hasher,
                chunk_transform: ctx.chunk_transform,
                stream_end_transform: ctx.stream_end_transform,
                last_meta,
                terminal_emitted,
                rewrite_id_to: if iterations > 1 {
                    chat_id.as_deref()
                } else {
                    None
                },
                stream_idle_timeout_secs: ctx.stream_idle_timeout_secs,
                tracing_ids: ctx.tracing_ids,
                usage: &mut *usage,
            },
            byte_stream,
        )
        .await?;
        usage.finish_iteration();

        if chat_id.is_none() {
            chat_id = iter_outcome.chat_id.clone();
            if chat_id.is_some() {
                last_meta.id = chat_id.clone();
            }
        }
        if model_echo.is_none() {
            model_echo = iter_outcome.model.clone();
            if model_echo.is_some() {
                last_meta.model = model_echo.clone();
            }
        }
        if created.is_none() {
            created = iter_outcome.created;
            if created.is_some() {
                last_meta.created = created;
            }
        }

        debug!(
            iteration = iterations,
            finish_reason_kind = iter_outcome
                .finish_reason
                .as_deref()
                .map(str_to_static)
                .unwrap_or("missing"),
            tool_calls = iter_outcome.tool_calls.len(),
            saw_done = iter_outcome.saw_done,
            upstream_ms = iter_started.elapsed().as_millis() as u64,
            "agent loop iteration"
        );

        // Client disconnected mid-iteration.
        if iter_outcome.client_disconnected {
            terminated_by = "client_disconnect";
            break;
        }

        // Upstream surfaced an inline error chunk (e.g. SGLang abort).
        // The error / abort frame is already on the wire to the client;
        // we refuse to forward a clean `[DONE]` or sign over an aborted
        // generation.
        if iter_outcome.upstream_error.is_some() {
            terminated_by = "upstream_error";
            break;
        }

        // Execute every `web_context_search` call the iteration produced. We
        // force `parallel_tool_calls: false` upstream, but some engines (e.g.
        // SGLang serving GLM-5.1) ignore the flag and emit multiple parallel
        // calls. Dropping them to the client breaks the loop — the client
        // can't fulfil a server-side namespaced tool and reports the search as
        // failed — so we run all of them (bounded by MAX_TOOL_CALLS_PER_ITERATION),
        // as long as every call is the namespaced search tool. A mixed/foreign
        // tool, or more calls than the cap, falls through to the non-loop path
        // so we never silently drop or unexpectedly fan out a tool call.
        // (`all_calls_are_web_context_search` already returns false on an empty
        // slice, so no separate non-empty check is needed.)
        let is_tool_call_iteration = iter_outcome.saw_done
            && iter_outcome.finish_reason.as_deref() == Some("tool_calls")
            && iter_outcome.tool_calls.len() <= MAX_TOOL_CALLS_PER_ITERATION
            && all_calls_are_web_context_search(&iter_outcome.tool_calls);

        if !is_tool_call_iteration {
            // If the upstream stream didn't carry a `[DONE]` (transport
            // failure, abrupt EOF, mid-stream error chunk), do NOT synthesize
            // a clean completion: emit `encrypted_abort` under v4 and skip signing.
            if !iter_outcome.saw_done {
                if ctx.stream_end_transform.is_some() {
                    let _ = emit_v4_abort(
                        ctx.tx,
                        &mut hasher,
                        ctx.stream_end_transform,
                        last_meta,
                        terminal_emitted,
                        Some(502),
                        "upstream_stream_incomplete",
                    )
                    .await;
                }
                terminated_by = "upstream_eof";
                break;
            }
            forward_done(
                ctx.tx,
                &mut hasher,
                ctx.stream_end_transform,
                terminal_emitted,
                chat_id.as_deref(),
                model_echo.as_deref(),
                created,
            )
            .await?;
            terminated_by = match iter_outcome.finish_reason.as_deref() {
                Some(r) => match r {
                    "stop" => "model_stop",
                    "length" => "model_length",
                    "tool_calls" => "client_side_tool",
                    other => str_to_static(other),
                },
                None => "upstream_eof",
            };
            completed_cleanly = true;
            break;
        }

        // Execute the tool call (Phase 1: exactly one). Emit one synthetic
        // chunk with the result, then append the assistant + tool messages
        // to the conversation for the next iteration.
        let mut tool_messages: Vec<Value> = Vec::with_capacity(iter_outcome.tool_calls.len());
        let mut disconnected_in_tool = false;
        for tc in &iter_outcome.tool_calls {
            let tool_call_id = tc
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let args_str = tc
                .get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(|v| v.as_str())
                .unwrap_or("{}");
            let query = parse_query(args_str);

            let (status, output) = match query {
                Some(q) if !q.is_empty() && ctx.count == Some(0) => {
                    debug!(
                        tool = WEB_CONTEXT_SEARCH_TOOL_NAME,
                        "count is 0; skipping search"
                    );
                    ("ok", NO_RESULTS.to_string())
                }
                Some(q) if !q.is_empty() => {
                    let started = Instant::now();
                    // Race the Brave call against client disconnect: if the
                    // client goes away while we're waiting on Brave, abort
                    // promptly rather than holding the request open until
                    // the search finishes.
                    let brave_result = tokio::select! {
                        r = brave_llm_context_search(
                            ctx.client,
                            ctx.brave_url,
                            ctx.brave_key,
                            &q,
                            ctx.count,
                            ctx.tool_timeout,
                            ctx.tracing_ids,
                        ) => Some(r),
                        _ = ctx.tx.closed() => None,
                    };
                    let Some(brave_result) = brave_result else {
                        info!(
                            tool = WEB_CONTEXT_SEARCH_TOOL_NAME,
                            "client disconnected during tool execution"
                        );
                        disconnected_in_tool = true;
                        break;
                    };
                    match brave_result {
                        Ok(text) => {
                            info!(
                                tool = WEB_CONTEXT_SEARCH_TOOL_NAME,
                                elapsed_ms = started.elapsed().as_millis() as u64,
                                output_chars = text.len(),
                                "tool ok"
                            );
                            ("ok", text)
                        }
                        Err(BraveError::Timeout) => {
                            warn!(tool = WEB_CONTEXT_SEARCH_TOOL_NAME, "tool timeout");
                            (
                                "timeout",
                                "Web search timed out. Please answer using your existing knowledge or ask the user for more detail.".to_string(),
                            )
                        }
                        Err(BraveError::Other) => {
                            warn!(
                                tool = WEB_CONTEXT_SEARCH_TOOL_NAME,
                                error_kind = "upstream_failure",
                                "tool error"
                            );
                            (
                                "error",
                                "Web search failed. Please answer using your existing knowledge or ask the user for more detail.".to_string(),
                            )
                        }
                    }
                }
                _ => {
                    warn!(
                        tool = WEB_CONTEXT_SEARCH_TOOL_NAME,
                        "tool arguments missing or invalid; skipping search"
                    );
                    (
                        "error",
                        "Tool arguments were missing or invalid; no search performed.".to_string(),
                    )
                }
            };

            emit_tool_result_chunk(
                ctx.tx,
                ctx.chunk_transform,
                &mut hasher,
                chat_id.as_deref(),
                model_echo.as_deref(),
                created,
                &tool_call_id,
                status,
                &output,
            )
            .await?;

            tool_messages.push(json!({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": output,
            }));
        }

        if disconnected_in_tool {
            terminated_by = "client_disconnect";
            break;
        }

        // Append the assistant tool_calls message + tool result messages
        // to the conversation for the next iteration.
        let messages = ctx
            .request_json
            .get_mut("messages")
            .and_then(|m| m.as_array_mut())
            .ok_or_else(|| AppError::Internal(anyhow::anyhow!("messages array missing")))?;
        messages.push(json!({
            "role": "assistant",
            "tool_calls": iter_outcome.tool_calls,
        }));
        for m in tool_messages {
            messages.push(m);
        }
    }

    Ok(LoopResult {
        chat_id,
        hasher,
        iterations,
        terminated_by,
        completed_cleanly,
    })
}

/// Bridge to give us `&'static str` for less-common finish_reason values
/// without leaking the original. We only care about a few well-known
/// reasons; anything else collapses to a single bucket for metrics.
fn str_to_static(reason: &str) -> &'static str {
    match reason {
        "stop" => "stop",
        "tool_calls" => "tool_calls",
        "length" => "length",
        "content_filter" => "content_filter",
        _ => "other",
    }
}

fn all_calls_are_web_context_search(tool_calls: &[Value]) -> bool {
    !tool_calls.is_empty()
        && tool_calls.iter().all(|tc| {
            tc.get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                == Some(WEB_CONTEXT_SEARCH_TOOL_NAME)
        })
}

fn parse_query(arguments: &str) -> Option<String> {
    let parsed: Value = serde_json::from_str(arguments).ok()?;
    parsed
        .get("query")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
}

// ── single iteration ────────────────────────────────────────────────

struct IterCtx<'a> {
    tx: &'a tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    hasher: &'a mut BodyHasher,
    chunk_transform: Option<&'a ChunkTransform>,
    stream_end_transform: Option<&'a crate::encryption::StreamEndTransform>,
    last_meta: &'a mut crate::encryption::StreamEndMetadata,
    terminal_emitted: &'a mut bool,
    /// When set, rewrite each forwarded chunk's `id` to this value so the
    /// client sees one logical completion across loop iterations.
    rewrite_id_to: Option<&'a str>,
    stream_idle_timeout_secs: u64,
    tracing_ids: &'a TracingIds,
    /// The loop's usage, updated on every usage-bearing chunk so a failure
    /// later in this iteration does not lose what was already observed.
    usage: &'a mut UsageTally,
}

#[derive(Default)]
struct IterOutcome {
    chat_id: Option<String>,
    model: Option<String>,
    created: Option<i64>,
    finish_reason: Option<String>,
    tool_calls: Vec<Value>,
    usage: IterUsage,
    /// True iff the upstream stream terminated with a `data: [DONE]` line.
    /// Drive_loop only forwards a downstream `[DONE]` and signs the response
    /// when this is true; an abrupt EOF or a transport error must NOT be
    /// presented to the client as a clean completion.
    saw_done: bool,
    /// True iff the downstream channel closed mid-iteration (client went
    /// away). Drive_loop short-circuits and skips signing in that case.
    client_disconnected: bool,
    /// First top-level `{"error": {...}}` SSE chunk seen mid-stream. SGLang
    /// surfaces aborts (queue overflow, priority disabled, waiting timeout)
    /// this way while keeping the response otherwise well-formed; treating
    /// these as upstream failure prevents signing a "successful" response
    /// over an aborted generation.
    upstream_error: Option<Value>,
}

async fn run_iteration(
    ctx: IterCtx<'_>,
    mut byte_stream: crate::proxy::UpstreamByteStream,
) -> Result<IterOutcome, AppError> {
    // The HTTP status (and iter-0 first SSE event) was already checked before
    // we reached this iteration. Here we only consume the response body.
    // Raw byte buffer — `from_utf8_lossy` on per-chunk slices would corrupt
    // multi-byte UTF-8 characters split across chunk boundaries (replacing
    // partial bytes with U+FFFD permanently). We hold raw bytes until a full
    // `\n`-terminated line is in hand and only then decode.
    let mut byte_buf: Vec<u8> = Vec::with_capacity(8 * 1024);
    let mut outcome = IterOutcome::default();
    let mut received_upstream_chunk = false;

    // SSE line loop. We hold off forwarding `[DONE]` until the caller decides
    // whether to continue looping; everything else is forwarded as it arrives.
    // `select!` on `tx.closed()` lets us abort promptly when the client drops
    // mid-stream, matching `proxy_streaming_request`.
    'outer: loop {
        tokio::select! {
            chunk = byte_stream.next() => {
                match chunk {
                    Some(Ok(chunk)) => {
                        received_upstream_chunk = true;
                        byte_buf.extend_from_slice(&chunk);

                        while let Some(nl) = byte_buf.iter().position(|b| *b == b'\n') {
                            let line_bytes: Vec<u8> = byte_buf.drain(..=nl).collect();
                            // Abort on malformed UTF-8 instead of silently dropping
                            // upstream events and signing an incomplete stream.
                            let Ok(line) = std::str::from_utf8(&line_bytes) else {
                                warn!("agent loop: non-UTF-8 SSE line from upstream, aborting");
                                return Err(AppError::UpstreamParsed {
                                    status: StatusCode::BAD_GATEWAY,
                                    message: "Malformed upstream SSE event".to_string(),
                                    error_type: "upstream_stream_error".to_string(),
                                });
                            };
                            let trimmed = line.trim_end_matches(['\n', '\r']);
                            let data = trimmed
                                .strip_prefix("data: ")
                                .or_else(|| trimmed.strip_prefix("data:"));

                            if let Some(data) = data {
                                let data = data.trim();
                                if data == "[DONE]" {
                                    outcome.saw_done = true;
                                    break 'outer;
                                }
                                if data.is_empty() {
                                    continue;
                                }
                                let mut parsed: Value = match serde_json::from_str(data) {
                                    Ok(v) => v,
                                    Err(_) => {
                                        warn!(error_kind = "invalid_upstream_sse_json", "agent loop: failed to parse upstream SSE line, aborting");
                                        return Err(AppError::UpstreamParsed {
                                            status: StatusCode::BAD_GATEWAY,
                                            message: "Malformed upstream SSE event".to_string(),
                                            error_type: "upstream_stream_error".to_string(),
                                        });
                                    }
                                };
                                ingest_chunk_metadata(
                                    &parsed,
                                    &mut outcome,
                                    ctx.stream_end_transform.is_some(),
                                )?;
                                if ctx.last_meta.id.is_none() && outcome.chat_id.is_some() {
                                    ctx.last_meta.id = outcome.chat_id.clone();
                                }
                                if outcome.model.is_some() {
                                    ctx.last_meta.model = outcome.model.clone();
                                }
                                if ctx.last_meta.created.is_none() && outcome.created.is_some() {
                                    ctx.last_meta.created = outcome.created;
                                }
                                ctx.usage.observe(outcome.usage);

                                // SGLang and friends emit top-level
                                // `{"error": {...}}` chunks on aborts.
                                // Do NOT forward the upstream chunk
                                // verbatim — `error.message` is outside
                                // what the chunk transform encrypts, and
                                // backends may put validation
                                // input/request details (which under E2EE
                                // is data we decrypted inside the CVM)
                                // into it. Replace with a sanitized
                                // synthetic error chunk (or v4 abort) and
                                // abort the iteration.
                                if let Some(ref err_val) = outcome.upstream_error {
                                    if ctx.stream_end_transform.is_some() {
                                        let code = err_val
                                            .get("code")
                                            .and_then(|v| v.as_u64())
                                            .and_then(|c| u16::try_from(c).ok())
                                            .or(Some(502));
                                        let err_type = err_val
                                            .get("type")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("upstream_error");
                                        let _ = emit_v4_abort(
                                            ctx.tx,
                                            ctx.hasher,
                                            ctx.stream_end_transform,
                                            ctx.last_meta,
                                            ctx.terminal_emitted,
                                            code,
                                            err_type,
                                        )
                                        .await;
                                    } else {
                                        emit_synthetic_error_chunk(
                                            ctx.tx,
                                            ctx.chunk_transform,
                                            ctx.hasher,
                                            outcome.chat_id.as_deref(),
                                            outcome.model.as_deref(),
                                            outcome.created,
                                            "upstream emitted an error chunk; response was aborted",
                                            "upstream_error",
                                            None,
                                        )
                                        .await?;
                                    }
                                    break 'outer;
                                }

                                // Emit cumulative token usage (including cached
                                // and reasoning details) across search iterations
                                // so gateway billing retains prior iterations'
                                // totals instead of overwriting them.
                                if ctx.usage.finished.has_any() {
                                    if let Some(usage_obj) =
                                        parsed.get_mut("usage").and_then(Value::as_object_mut)
                                    {
                                        let totals = ctx.usage.totals();
                                        usage_obj.insert(
                                            "prompt_tokens".to_string(),
                                            totals.prompt_tokens.into(),
                                        );
                                        usage_obj.insert(
                                            "completion_tokens".to_string(),
                                            totals.completion_tokens.into(),
                                        );
                                        usage_obj.insert(
                                            "total_tokens".to_string(),
                                            totals
                                                .prompt_tokens
                                                .saturating_add(totals.completion_tokens)
                                                .into(),
                                        );
                                        if totals.saw_cached {
                                            let cached =
                                                totals.cached_tokens.min(totals.prompt_tokens);
                                            let details = usage_obj
                                                .entry("prompt_tokens_details".to_string())
                                                .or_insert_with(|| json!({}));
                                            if !details.is_object() {
                                                *details = json!({});
                                            }
                                            if let Some(map) = details.as_object_mut() {
                                                map.insert(
                                                    "cached_tokens".to_string(),
                                                    cached.into(),
                                                );
                                            }
                                        }
                                        if totals.saw_reasoning {
                                            let details = usage_obj
                                                .entry("completion_tokens_details".to_string())
                                                .or_insert_with(|| json!({}));
                                            if !details.is_object() {
                                                *details = json!({});
                                            }
                                            if let Some(map) = details.as_object_mut() {
                                                map.insert(
                                                    "reasoning_tokens".to_string(),
                                                    totals.reasoning_tokens.into(),
                                                );
                                            }
                                            if usage_obj.contains_key("reasoning_tokens") {
                                                usage_obj.insert(
                                                    "reasoning_tokens".to_string(),
                                                    totals.reasoning_tokens.into(),
                                                );
                                            }
                                        }
                                    }
                                }

                                if let Some(new_id) = ctx.rewrite_id_to {
                                    if parsed.get("id").is_some() {
                                        parsed["id"] = Value::String(new_id.to_string());
                                    }
                                }

                                // Match the non-loop path's behavior:
                                // upstream reasoning parsers that emit
                                // `delta.reasoning` get normalized to
                                // `delta.reasoning_content` so clients see
                                // a consistent field name across both paths.
                                normalize_chat_chunk(&mut parsed);

                                if let Some(transform) = ctx.chunk_transform {
                                    transform(&mut parsed)?;
                                }

                                let serialized = serde_json::to_string(&parsed)
                                    .map_err(|e| AppError::Internal(e.into()))?;
                                let mut emit = String::with_capacity(serialized.len() + 8);
                                emit.push_str("data: ");
                                emit.push_str(&serialized);
                                emit.push_str("\n\n");
                                let bytes = emit.into_bytes();
                                ctx.hasher.update(&bytes);
                                if ctx.tx.send(Ok(Bytes::from(bytes))).await.is_err() {
                                    outcome.client_disconnected = true;
                                    break 'outer;
                                }
                            } else if !trimmed.is_empty() {
                                // Under E2EE v4, never pass arbitrary non-data lines verbatim.
                                if ctx.stream_end_transform.is_some() {
                                    continue;
                                }
                                // Non-data line (comment, event:, id:, retry:). Forward verbatim.
                                let bytes = line_bytes.clone();
                                ctx.hasher.update(&bytes);
                                if ctx.tx.send(Ok(Bytes::from(bytes))).await.is_err() {
                                    outcome.client_disconnected = true;
                                    break 'outer;
                                }
                            }
                            // blank line: drop (we re-emit `\n\n` after each data line)
                        }
                    }
                    Some(Err(e)) => return Err(AppError::Internal(e.into())),
                    None => {
                        // SSE dispatches a final data line at EOF even when it
                        // has no trailing newline. Recognize the protocol
                        // terminator before classifying this as incomplete.
                        let final_line = String::from_utf8_lossy(&byte_buf);
                        let trimmed = final_line.trim_end_matches(['\n', '\r']);
                        let data = trimmed
                            .strip_prefix("data: ")
                            .or_else(|| trimmed.strip_prefix("data:"));
                        if data.is_some_and(|value| value.trim() == "[DONE]") {
                            outcome.saw_done = true;
                        }
                        break;
                    }
                }
            }
            _ = ctx.tx.closed() => {
                // Client disconnected while we were waiting for upstream
                // bytes — abort promptly so we don't keep GPU work going
                // and don't fire another Brave call.
                outcome.client_disconnected = true;
                break 'outer;
            }
            _ = tokio::time::sleep(Duration::from_secs(ctx.stream_idle_timeout_secs)),
                if ctx.stream_idle_timeout_secs > 0 && received_upstream_chunk => {
                metrics::counter!(
                    "upstream_stream_incomplete_total",
                    "reason" => "idle_timeout",
                    "mode" => "agent_loop",
                    "tenant_context" => tenant_context_label(Some(ctx.tracing_ids))
                )
                .increment(1);
                warn!(
                    request_id = %ctx.tracing_ids.request_id,
                    org_id = %ctx.tracing_ids.org_id_or_empty(),
                    workspace_id = %ctx.tracing_ids.workspace_id_or_empty(),
                    timeout_secs = ctx.stream_idle_timeout_secs,
                    "Agent-loop upstream SSE stream exceeded the idle timeout"
                );
                return Err(AppError::UpstreamParsed {
                    status: StatusCode::GATEWAY_TIMEOUT,
                    message: "Upstream response stream timed out".to_string(),
                    error_type: "upstream_stream_idle_timeout".to_string(),
                });
            }
        }
    }

    Ok(outcome)
}

fn ingest_chunk_metadata(
    event: &Value,
    outcome: &mut IterOutcome,
    strict: bool,
) -> Result<(), AppError> {
    // SGLang and friends surface mid-stream aborts as a top-level
    // `{"error": ...}` or `{"object": "error", ...}` chunk while otherwise
    // emitting a well-formed SSE (including `[DONE]`). Capturing this via the
    // shared error predicate ensures the loop refuses to sign or forward a
    // clean `[DONE]` over an aborted generation.
    if outcome.upstream_error.is_none() {
        if let Some(err) = extract_json_error(event) {
            outcome.upstream_error = Some(err);
        }
    }

    // Each iteration has its own upstream ID. The loop rewrites it only
    // after checking that all chunks in this iteration agree.
    observe_stream_id(&mut outcome.chat_id, event, strict)?;
    if outcome.model.is_none() {
        outcome.model = event
            .get("model")
            .and_then(|v| v.as_str())
            .map(String::from);
    }
    if outcome.created.is_none() {
        outcome.created = event.get("created").and_then(|v| v.as_i64());
    }

    // With continuous_usage_stats, every chunk carries the *cumulative* usage
    // for this iteration, so keep the latest value rather than summing — summing
    // would multiply-count the cumulative total and overbill. The last
    // usage-bearing chunk holds the iteration's final totals. (With plain
    // include_usage there is only one usage chunk, so this is equivalent.)
    // `UsageTally` sums these per-iteration totals across iterations, which is
    // correct: each iteration is a separate upstream call with its own counts.
    if let Some(usage) = event.get("usage").filter(|v| v.is_object()) {
        if let Some(p) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
            outcome.usage.prompt_tokens = p;
        }
        if let Some(c) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
            outcome.usage.completion_tokens = c;
        }
        if let Some(cached) = usage
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(|v| v.as_u64())
        {
            outcome.usage.cached_tokens = cached;
            outcome.usage.saw_cached = true;
        }
        if let Some(reasoning) = usage
            .get("completion_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(|v| v.as_u64())
            .or_else(|| usage.get("reasoning_tokens").and_then(|v| v.as_u64()))
        {
            outcome.usage.reasoning_tokens = reasoning;
            outcome.usage.saw_reasoning = true;
        }
    }

    if let Some(choices) = event.get("choices").and_then(|v| v.as_array()) {
        for choice in choices {
            if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                outcome.finish_reason = Some(fr.to_string());
            }
            if let Some(delta) = choice.get("delta").filter(|v| v.is_object()) {
                if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    merge_tool_call_deltas(&mut outcome.tool_calls, tcs);
                }
            }
        }
    }
    Ok(())
}

/// Merge incremental tool_call deltas into the cumulative list, indexed by
/// the upstream `index` field. Mirrors `ChoiceAssembler::merge_tool_calls`
/// in `proxy.rs`; duplicated here so this module stays self-contained.
fn merge_tool_call_deltas(acc: &mut Vec<Value>, deltas: &[Value]) {
    for delta in deltas {
        let idx = delta.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        while acc.len() <= idx {
            acc.push(json!({
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""}
            }));
        }
        let existing = &mut acc[idx];
        if let Some(id) = delta.get("id").and_then(|v| v.as_str()) {
            existing["id"] = id.into();
        }
        if let Some(t) = delta.get("type").and_then(|v| v.as_str()) {
            existing["type"] = t.into();
        }
        if let Some(func) = delta.get("function").filter(|v| v.is_object()) {
            if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                if !name.is_empty() {
                    existing["function"]["name"] = name.into();
                }
            }
            if let Some(args) = func.get("arguments").and_then(|v| v.as_str()) {
                let prev = existing["function"]["arguments"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                existing["function"]["arguments"] = Value::String(prev + args);
            }
        }
    }
}

// ── upstream send ───────────────────────────────────────────────────

/// Issue one upstream chat-completions request and return the streaming
/// response. Maps non-2xx into `AppError::Upstream` so the caller can decide
/// whether to surface the failure as an HTTP error (iter 0, before
/// returning to the client) or as an inline SSE error chunk (iter 1+).
async fn send_upstream(
    client: &reqwest::Client,
    upstream_url: &str,
    body: Vec<u8>,
    tracing_ids: &TracingIds,
) -> Result<reqwest::Response, AppError> {
    let mut req = client
        .post(upstream_url)
        .header("content-type", "application/json")
        .header("accept", "text/event-stream");
    for (k, v) in tracing_ids.upstream_headers() {
        req = req.header(k, v);
    }
    let response = req.body(body).send().await.map_err(|e| {
        if e.is_connect() {
            AppError::UpstreamParsed {
                status: StatusCode::BAD_GATEWAY,
                message: "No inference backend is reachable".to_string(),
                error_type: "upstream_unreachable".to_string(),
            }
        } else if e.is_timeout() {
            AppError::UpstreamParsed {
                status: StatusCode::GATEWAY_TIMEOUT,
                message: "Upstream request timed out".to_string(),
                error_type: "upstream_request_timeout".to_string(),
            }
        } else {
            AppError::Internal(e.into())
        }
    })?;

    let status = response.status();
    if !status.is_success() {
        let body = response.bytes().await.unwrap_or_default();
        return Err(AppError::Upstream {
            status: StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            body,
        });
    }
    Ok(response)
}

// ── synthetic chunks ────────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
async fn emit_tool_result_chunk(
    tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    chunk_transform: Option<&ChunkTransform>,
    hasher: &mut BodyHasher,
    chat_id: Option<&str>,
    model: Option<&str>,
    created: Option<i64>,
    tool_call_id: &str,
    status: &str,
    output: &str,
) -> Result<(), AppError> {
    let mut chunk = json!({
        "id": chat_id.unwrap_or(""),
        "object": "chat.completion.chunk",
        "choices": [{
            "index": 0,
            "delta": {
                NEARAI_TOOL_RESULT_KEY: {
                    "tool_call_id": tool_call_id,
                    "name": WEB_CONTEXT_SEARCH_TOOL_NAME,
                    "status": status,
                    "output": output,
                }
            }
        }]
    });
    if let Some(m) = model {
        chunk["model"] = m.into();
    }
    if let Some(c) = created {
        chunk["created"] = c.into();
    }
    if let Some(transform) = chunk_transform {
        transform(&mut chunk)?;
    }
    let serialized = serde_json::to_string(&chunk).map_err(|e| AppError::Internal(e.into()))?;
    let bytes = format!("data: {serialized}\n\n").into_bytes();
    hasher.update(&bytes);
    tx.send(Ok(Bytes::from(bytes)))
        .await
        .map_err(|_| AppError::Internal(anyhow::anyhow!("client disconnected")))?;
    Ok(())
}

/// Emit a sanitized OpenAI-shaped error chunk to the client when an
/// upstream failure happens after `200 text/event-stream` headers have
/// already been sent. The message text is controlled by us — we don't
/// pass through upstream-provided strings, which under E2EE could
/// contain prompt fragments or other user data the upstream backend
/// echoed back. Closing without `[DONE]` keeps the response unsigned.
#[allow(clippy::too_many_arguments)]
async fn emit_synthetic_error_chunk(
    tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    chunk_transform: Option<&ChunkTransform>,
    hasher: &mut BodyHasher,
    chat_id: Option<&str>,
    model: Option<&str>,
    created: Option<i64>,
    message: &str,
    error_type: &str,
    code: Option<&str>,
) -> Result<(), AppError> {
    let mut error = json!({
        "message": message,
        "type": error_type,
    });
    if let Some(c) = code {
        error["code"] = c.into();
    }
    let mut chunk = json!({
        "id": chat_id.unwrap_or(""),
        "object": "chat.completion.chunk",
        "choices": [],
        "error": error,
    });
    if let Some(m) = model {
        chunk["model"] = m.into();
    }
    if let Some(c) = created {
        chunk["created"] = c.into();
    }
    // Apply the same error policy as other encrypted SSE events.
    if let Some(transform) = chunk_transform {
        transform(&mut chunk)?;
    }
    let serialized = serde_json::to_string(&chunk).map_err(|e| AppError::Internal(e.into()))?;
    let bytes = format!("data: {serialized}\n\n").into_bytes();
    hasher.update(&bytes);
    tx.send(Ok(Bytes::from(bytes)))
        .await
        .map_err(|_| AppError::Internal(anyhow::anyhow!("client disconnected")))?;
    Ok(())
}

async fn emit_max_iterations_terminator(
    tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    chunk_transform: Option<&ChunkTransform>,
    hasher: &mut BodyHasher,
    chat_id: Option<&str>,
    model: Option<&str>,
    created: Option<i64>,
) -> Result<(), AppError> {
    let mut chunk = json!({
        "id": chat_id.unwrap_or(""),
        "object": "chat.completion.chunk",
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop",
            NEARAI_LOOP_TERMINATED_KEY: "max_iterations"
        }]
    });
    if let Some(m) = model {
        chunk["model"] = m.into();
    }
    if let Some(c) = created {
        chunk["created"] = c.into();
    }
    if let Some(transform) = chunk_transform {
        transform(&mut chunk)?;
    }
    let serialized = serde_json::to_string(&chunk).map_err(|e| AppError::Internal(e.into()))?;
    let bytes = format!("data: {serialized}\n\n").into_bytes();
    hasher.update(&bytes);
    tx.send(Ok(Bytes::from(bytes)))
        .await
        .map_err(|_| AppError::Internal(anyhow::anyhow!("client disconnected")))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn emit_v4_abort(
    tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    hasher: &mut BodyHasher,
    stream_end_transform: Option<&crate::encryption::StreamEndTransform>,
    meta: &crate::encryption::StreamEndMetadata,
    terminal_emitted: &mut bool,
    status_code: Option<u16>,
    error_type: &str,
) -> Result<(), AppError> {
    if *terminal_emitted {
        return Ok(());
    }
    let Some(end_tx) = stream_end_transform else {
        return Ok(());
    };
    let abort_val = end_tx.build_abort(meta, status_code, error_type)?;
    let serialized = serde_json::to_string(&abort_val).map_err(|e| AppError::Internal(e.into()))?;
    let bytes = format!("data: {serialized}\n\ndata: [DONE]\n\n").into_bytes();
    hasher.update(&bytes);
    *terminal_emitted = true;
    let _ = tx.send(Ok(Bytes::from(bytes))).await;
    Ok(())
}

async fn forward_done(
    tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    hasher: &mut BodyHasher,
    stream_end_transform: Option<&crate::encryption::StreamEndTransform>,
    terminal_emitted: &mut bool,
    chat_id: Option<&str>,
    model: Option<&str>,
    created: Option<i64>,
) -> Result<(), AppError> {
    if *terminal_emitted {
        return Ok(());
    }
    if let Some(end_fn) = stream_end_transform {
        let meta = crate::encryption::StreamEndMetadata {
            id: chat_id.map(str::to_string),
            object: Some("chat.completion.chunk".to_string()),
            created,
            model: model.map(str::to_string),
        };
        let end_value = end_fn.build_end(&meta)?;
        let serialized =
            serde_json::to_string(&end_value).map_err(|e| AppError::Internal(e.into()))?;
        let end_bytes = format!("data: {serialized}\n\n").into_bytes();
        hasher.update(&end_bytes);
        tx.send(Ok(Bytes::from(end_bytes)))
            .await
            .map_err(|_| AppError::Internal(anyhow::anyhow!("client disconnected")))?;
    }
    *terminal_emitted = true;
    let bytes: Bytes = Bytes::from_static(b"data: [DONE]\n\n");
    hasher.update(&bytes);
    tx.send(Ok(bytes))
        .await
        .map_err(|_| AppError::Internal(anyhow::anyhow!("client disconnected")))
}

// ── Brave LLM Context API ───────────────────────────────────────────

enum BraveError {
    Timeout,
    Other,
}

/// Hit Brave's LLM Context endpoint and return a model-ready text block.
///
/// Defaults match cloud-api's `WebContextSearchToolExecutor` so behavior is
/// consistent between `/v1/responses` (in cloud-api) and the in-CVM loop.
/// A caller's `count` goes to the search API as both the results to consider
/// and the URLs to return, and also caps the formatted sources, because the
/// API can return more URLs than asked for. Without one, the defaults below
/// apply and the output is not capped, as before.
async fn brave_llm_context_search(
    client: &reqwest::Client,
    url: &str,
    api_key: &str,
    query: &str,
    count: Option<u32>,
    timeout: Duration,
    tracing_ids: &TracingIds,
) -> Result<String, BraveError> {
    let api_count = count.unwrap_or(WEB_CONTEXT_SEARCH_MAX_COUNT).to_string();
    // Cloud-api defaults (see crates/services/src/responses/tools/web_context_search.rs).
    let query_params: [(&str, &str); 9] = [
        ("q", query),
        ("count", &api_count),
        ("maximum_number_of_urls", &api_count),
        ("maximum_number_of_tokens", "8192"),
        ("maximum_number_of_snippets", "50"),
        ("maximum_number_of_tokens_per_url", "4096"),
        ("maximum_number_of_snippets_per_url", "50"),
        ("context_threshold_mode", "balanced"),
        ("spellcheck", "true"),
    ];

    let mut req = client
        .get(url)
        .header("X-Subscription-Token", api_key)
        .header("Accept", "application/json")
        .timeout(timeout)
        .query(&query_params);
    // Propagate request_id only if it was inbound; org/workspace IDs are not
    // forwarded to third-party APIs.
    if tracing_ids.request_id_inbound {
        req = req.header("x-request-id", tracing_ids.request_id.as_str());
    }

    let response = req.send().await.map_err(|e| {
        if e.is_timeout() {
            BraveError::Timeout
        } else {
            BraveError::Other
        }
    })?;

    let status = response.status();
    if !status.is_success() {
        return Err(BraveError::Other);
    }

    // Read the body in chunks so we can enforce a hard size cap regardless
    // of `Content-Length`. The defaults we send keep responses well under
    // `BRAVE_MAX_RESPONSE_BYTES`; this cap is a backstop in case the search
    // endpoint is misconfigured or compromised.
    let mut body_bytes: Vec<u8> = Vec::with_capacity(16 * 1024);
    let mut body_stream = response.bytes_stream();
    while let Some(chunk) = body_stream.next().await {
        let chunk = chunk.map_err(|_| BraveError::Other)?;
        if body_bytes.len().saturating_add(chunk.len()) > BRAVE_MAX_RESPONSE_BYTES {
            return Err(BraveError::Other);
        }
        body_bytes.extend_from_slice(&chunk);
    }

    let parsed: BraveContextResponse =
        serde_json::from_slice(&body_bytes).map_err(|_| BraveError::Other)?;

    Ok(format_context_response(&parsed, count))
}

/// Brave LLM Context response shape (subset). Mirror of cloud-api's
/// `BraveContextResponse` — only the fields we use.
#[derive(serde::Deserialize)]
struct BraveContextResponse {
    #[serde(default)]
    grounding: BraveContextGrounding,
    #[serde(default)]
    sources: std::collections::HashMap<String, BraveContextSource>,
}

#[derive(serde::Deserialize, Default)]
struct BraveContextGrounding {
    #[serde(default)]
    generic: Vec<BraveContextResult>,
}

#[derive(serde::Deserialize)]
struct BraveContextResult {
    url: String,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    snippets: Vec<String>,
}

#[derive(serde::Deserialize)]
struct BraveContextSource {
    #[serde(default)]
    title: Option<String>,
}

/// Render the Brave context payload as a plaintext block the model can
/// consume directly. Skips entries with no URL or no usable snippets; falls
/// back to sources[url].title when the grounding entry has no title of its
/// own. Mirrors `context_response_to_web_results` in cloud-api/brave.rs.
///
/// Truncates at `MAX_FORMATTED_OUTPUT_BYTES` with a marker, since we don't
/// want to depend on Brave honoring its input caps. The truncated output
/// is what we both emit to the client AND feed back to the model on the
/// next iteration, so this also bounds prompt growth across iterations.
fn format_context_response(resp: &BraveContextResponse, max_sources: Option<u32>) -> String {
    let mut out = String::new();
    let mut n: u32 = 0;
    let mut truncated = false;
    'outer: for entry in &resp.grounding.generic {
        let url = entry.url.trim();
        if url.is_empty() {
            continue;
        }
        let snippets: Vec<&str> = entry
            .snippets
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if snippets.is_empty() {
            continue;
        }
        if max_sources.is_some_and(|max| n >= max) {
            break;
        }
        let title = entry
            .title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                resp.sources
                    .get(url)
                    .and_then(|s| s.title.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| url.to_string());
        n += 1;
        let separator = if n > 1 { "\n\n" } else { "" };
        let header = format!("{separator}[{n}] {title}\n{url}\n");
        let joined = snippets.join("\n\n");
        for piece in [header.as_str(), joined.as_str()] {
            if out.len() + piece.len() > MAX_FORMATTED_OUTPUT_BYTES {
                let remaining = MAX_FORMATTED_OUTPUT_BYTES.saturating_sub(out.len());
                // Find a UTF-8 char boundary at or before `remaining`.
                let mut cut = remaining;
                while cut > 0 && !piece.is_char_boundary(cut) {
                    cut -= 1;
                }
                out.push_str(&piece[..cut]);
                truncated = true;
                break 'outer;
            }
            out.push_str(piece);
        }
    }
    if truncated {
        out.push_str("\n[truncated]");
    }
    if out.is_empty() {
        NO_RESULTS.to_string()
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_nonblank_chunk_id_owns_the_receipt() {
        let mut outcome = IterOutcome::default();

        for id in ["", "  ", "first", "", "first"] {
            ingest_chunk_metadata(&json!({ "id": id }), &mut outcome, true).unwrap();
        }

        let other = json!({ "id": "second" });
        assert!(ingest_chunk_metadata(&other, &mut outcome, true).is_err());
        assert!(ingest_chunk_metadata(&other, &mut IterOutcome::default(), true).is_ok());
        assert!(ingest_chunk_metadata(&other, &mut outcome, false).is_ok());

        assert_eq!(outcome.chat_id.as_deref(), Some("first"));
    }

    #[test]
    fn usage_tally_keeps_latest_cumulative_and_sums_calls() {
        let mut usage = UsageTally::default();
        // First call: cumulative counts on every chunk, latest wins.
        usage.observe(IterUsage {
            prompt_tokens: 10,
            completion_tokens: 1,
            cached_tokens: 4,
            reasoning_tokens: 0,
            saw_cached: true,
            saw_reasoning: false,
        });
        usage.observe(IterUsage {
            prompt_tokens: 10,
            completion_tokens: 5,
            cached_tokens: 4,
            reasoning_tokens: 2,
            saw_cached: true,
            saw_reasoning: true,
        });
        let t1 = usage.totals();
        assert_eq!(
            (
                t1.prompt_tokens,
                t1.completion_tokens,
                t1.cached_tokens,
                t1.reasoning_tokens
            ),
            (10, 5, 4, 2)
        );
        usage.finish_iteration();
        // Second call interrupted part-way: its latest counts still count.
        usage.observe(IterUsage {
            prompt_tokens: 15,
            completion_tokens: 2,
            cached_tokens: 8,
            reasoning_tokens: 1,
            saw_cached: true,
            saw_reasoning: true,
        });
        let t2 = usage.totals();
        assert_eq!(
            (
                t2.prompt_tokens,
                t2.completion_tokens,
                t2.cached_tokens,
                t2.reasoning_tokens
            ),
            (25, 7, 12, 3)
        );
        usage.finish_iteration();
        let t3 = usage.totals();
        assert_eq!(
            (
                t3.prompt_tokens,
                t3.completion_tokens,
                t3.cached_tokens,
                t3.reasoning_tokens
            ),
            (25, 7, 12, 3)
        );
        // A call that observed nothing adds nothing.
        usage.finish_iteration();
        let t4 = usage.totals();
        assert_eq!(
            (
                t4.prompt_tokens,
                t4.completion_tokens,
                t4.cached_tokens,
                t4.reasoning_tokens
            ),
            (25, 7, 12, 3)
        );
    }

    #[test]
    fn opt_in_detects_exact_single_tool() {
        let req = json!({"tools": [{"type": "web_context_search"}]});
        assert!(is_web_context_search_request(&req));
    }

    #[test]
    fn opt_in_rejects_mixed_tools() {
        let req = json!({"tools": [
            {"type": "web_context_search"},
            {"type": "function", "function": {"name": "x"}}
        ]});
        assert!(!is_web_context_search_request(&req));
    }

    #[test]
    fn opt_in_rejects_function_only() {
        let req = json!({"tools": [{"type": "function", "function": {"name": "x"}}]});
        assert!(!is_web_context_search_request(&req));
    }

    #[test]
    fn opt_in_rejects_no_tools() {
        let req = json!({"messages": []});
        assert!(!is_web_context_search_request(&req));
    }

    #[test]
    fn opt_in_rejects_two_web_context_search_entries() {
        let req = json!({"tools": [
            {"type": "web_context_search"},
            {"type": "web_context_search"}
        ]});
        assert!(!is_web_context_search_request(&req));
    }

    #[test]
    fn rewrite_tool_replaces_with_function_def() {
        let mut req = json!({"tools": [{"type": "web_context_search"}]});
        rewrite_tool_for_upstream(&mut req);
        let tools = req["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], WEB_CONTEXT_SEARCH_TOOL_NAME);
        assert!(tools[0]["function"]["parameters"]["required"]
            .as_array()
            .unwrap()
            .contains(&Value::String("query".to_string())));
    }

    #[test]
    fn count_is_optional_and_accepts_0_through_20() {
        let request =
            |count: Value| json!({"tools": [{"type": "web_context_search", "count": count}]});
        assert_eq!(
            web_context_search_count(&json!({"tools": [{"type": "web_context_search"}]})),
            Ok(None)
        );
        assert_eq!(web_context_search_count(&request(Value::Null)), Ok(None));
        for n in [0, 1, 5, 20] {
            assert_eq!(web_context_search_count(&request(json!(n))), Ok(Some(n)));
        }
        for bad in [
            json!(21),
            json!(-1),
            json!(5.5),
            json!(5.0),
            json!("5"),
            json!(4_294_967_296u64),
        ] {
            assert!(
                web_context_search_count(&request(bad.clone())).is_err(),
                "count {bad} should be refused"
            );
        }
    }

    #[test]
    fn parse_query_handles_well_formed() {
        assert_eq!(
            parse_query(r#"{"query":"  hello world  "}"#),
            Some("hello world".to_string())
        );
    }

    #[test]
    fn parse_query_handles_malformed() {
        assert_eq!(parse_query("not json"), None);
        assert_eq!(parse_query("{}"), None);
        assert_eq!(parse_query(r#"{"other":"x"}"#), None);
    }

    #[test]
    fn merge_tool_call_deltas_assembles_split_arguments() {
        let mut acc: Vec<Value> = Vec::new();
        merge_tool_call_deltas(
            &mut acc,
            &[json!({
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {"name": "web_context_search", "arguments": ""}
            })],
        );
        merge_tool_call_deltas(
            &mut acc,
            &[json!({
                "index": 0,
                "function": {"arguments": r#"{"query":"#}
            })],
        );
        merge_tool_call_deltas(
            &mut acc,
            &[json!({
                "index": 0,
                "function": {"arguments": r#""rust"}"#}
            })],
        );
        assert_eq!(acc.len(), 1);
        assert_eq!(acc[0]["id"], "call_1");
        assert_eq!(acc[0]["function"]["name"], "web_context_search");
        assert_eq!(acc[0]["function"]["arguments"], r#"{"query":"rust"}"#);
    }

    #[test]
    fn all_calls_predicate_requires_correct_name() {
        let calls = vec![json!({"function": {"name": "web_context_search"}})];
        assert!(all_calls_are_web_context_search(&calls));
        let bad = vec![json!({"function": {"name": "something_else"}})];
        assert!(!all_calls_are_web_context_search(&bad));
        let mixed = vec![
            json!({"function": {"name": "web_context_search"}}),
            json!({"function": {"name": "other"}}),
        ];
        assert!(!all_calls_are_web_context_search(&mixed));
    }

    #[test]
    fn format_context_response_renders_block() {
        let resp = BraveContextResponse {
            grounding: BraveContextGrounding {
                generic: vec![
                    BraveContextResult {
                        url: "https://example.com/a".to_string(),
                        title: Some("Title A".to_string()),
                        snippets: vec!["snippet 1".to_string(), "snippet 2".to_string()],
                    },
                    BraveContextResult {
                        url: "".to_string(), // empty url — skip
                        title: Some("skipped".to_string()),
                        snippets: vec!["x".to_string()],
                    },
                    BraveContextResult {
                        url: "https://example.com/b".to_string(),
                        title: None,
                        snippets: vec!["only".to_string()],
                    },
                ],
            },
            sources: std::collections::HashMap::from([(
                "https://example.com/b".to_string(),
                BraveContextSource {
                    title: Some("Source B Title".to_string()),
                },
            )]),
        };
        let out = format_context_response(&resp, None);
        assert!(out.contains("[1] Title A"));
        assert!(out.contains("https://example.com/a"));
        assert!(out.contains("snippet 1\n\nsnippet 2"));
        assert!(out.contains("[2] Source B Title"));
        assert!(out.contains("https://example.com/b"));
        assert!(!out.contains("skipped"));

        // A caller's count caps the sources; skipped entries don't count.
        let capped = format_context_response(&resp, Some(1));
        assert!(capped.contains("[1] Title A"));
        assert!(!capped.contains("[2]"));
        assert!(!capped.contains("https://example.com/b"));
        assert_eq!(format_context_response(&resp, Some(2)), out);
    }

    #[test]
    fn format_context_response_empty_falls_back_to_no_results() {
        let resp = BraveContextResponse {
            grounding: BraveContextGrounding::default(),
            sources: std::collections::HashMap::new(),
        };
        assert_eq!(format_context_response(&resp, None), "No results.");
    }
}
