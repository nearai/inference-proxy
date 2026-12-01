//! `POST /decide/batch`: batches of typed questions for the one decision
//! model a gateway serves (`decide_batch` on a listed model,
//! `model_list.rs`). The route exists only with such a model.
//!
//! The request body names no model, so the route stands for it: requests are
//! billed under that model's id at its discount. Both bodies pass through as
//! the bytes they are, and the answer is parsed only to bill it. Only Cloud
//! API keys are served. No caller header goes upstream. The request id that
//! does is the server's own, and it is the usage report's id.
//!
//! The exchange with the backend is a task of its own, so it does not end
//! with its caller: a batch counts as in flight until the backend is done
//! with it, and its usage is reported.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Extension;
use serde::Deserialize;
use tracing::{warn, Instrument};

use crate::auth::RequireAuth;
use crate::encryption;
use crate::error::AppError;
use crate::model_list::{BatchPlace, DecideBatch};
use crate::model_metrics::{count_response, ModelRequest};
use crate::proxy::{self, UsageReporter};
use crate::routes::chat::read_body_with_limit;
use crate::routes::ROUTE_DECIDE_BATCH;
use crate::{AppState, TracingIds};

/// The most a request body may weigh, unless the process allows less
/// (`VLLM_PROXY_MAX_REQUEST_SIZE`).
pub const MAX_REQUEST_BYTES: usize = 8 * 1024 * 1024;

/// The most of an answer that is read.
pub const MAX_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

/// How long the backend has for one batch, unless the process's own request
/// timeout is shorter.
pub(crate) const UPSTREAM_TIMEOUT: Duration = Duration::from_secs(120);

pub async fn decide_batch(
    State(state): State<AppState>,
    auth: RequireAuth,
    Extension(tracing_ids): Extension<TracingIds>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, AppError> {
    let Some(model) = state.models.as_ref().and_then(|m| m.decide_batch()) else {
        // Not reached: the route is registered with such a model only.
        return Err(AppError::NotFound("Endpoint not found".to_string()));
    };
    let counted_as = ModelRequest::of(Some(model.label), ROUTE_DECIDE_BATCH);
    let result = serve(&state, model, auth, tracing_ids, headers, body).await;
    count_response(counted_as, result)
}

async fn serve(
    state: &AppState,
    model: &Arc<DecideBatch>,
    auth: RequireAuth,
    tracing_ids: TracingIds,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, AppError> {
    if auth.cloud_api_key.is_none() {
        return Err(AppError::Unauthorized);
    }
    if encryption::extract_encryption_context(&headers)?.is_some() {
        return Err(AppError::BadRequest(format!(
            "Encryption is not supported on {ROUTE_DECIDE_BATCH}"
        )));
    }
    // A request whose usage could not be reported is refused before any work.
    let reporter = proxy::usage_reporter(
        &auth,
        state,
        &model.id,
        model.discount_to_user,
        Some(model.label),
    )
    .ok_or(AppError::BillingUnavailable)?;
    proxy::ensure_direct_billing_available(Some(&reporter))?;

    // Before a place is taken, so that a slow upload holds none.
    let body = read_body_with_limit(body, MAX_REQUEST_BYTES.min(state.config.max_request_size))
        .await
        .map_err(|error| match error {
            // The caller left, or sent less than it said: no error of this
            // server, and it is counted under the model.
            AppError::Internal(_) => {
                AppError::BadRequest("Could not read the request body".to_string())
            }
            error => error,
        })?;
    let retry_after_secs = state.config.admission_retry_after_secs.max(1);
    let place = model.try_place().ok_or(AppError::Overloaded {
        reason: "decide_batch_in_flight",
        retry_after_secs,
    })?;

    // For a Cloud API key this mints the upstream id and forwards no tenant
    // header.
    let tracing_ids = tracing_ids.with_authenticated_context(&headers, &auth);
    let exchange = exchange(
        model.clone(),
        reporter,
        tracing_ids,
        body,
        retry_after_secs,
        place,
    );
    tokio::spawn(exchange.in_current_span())
        .await
        .unwrap_or_else(|error| Err(AppError::Internal(error.into())))
}

/// One batch, from its dispatch to its usage report. `_place` is held to the
/// end of both.
async fn exchange(
    model: Arc<DecideBatch>,
    reporter: UsageReporter,
    tracing_ids: TracingIds,
    body: Vec<u8>,
    retry_after_secs: u64,
    _place: BatchPlace,
) -> Result<Response, AppError> {
    let started_at = Instant::now();
    let request = model
        .client
        .post(&model.url)
        .header(header::CONTENT_TYPE, "application/json")
        .timeout(model.timeout)
        .body(body);
    let response = proxy::apply_tracing_headers(request, Some(&tracing_ids))
        .send()
        .await
        .map_err(|error| no_answer(&error))?;

    let status = response.status();
    let is_json = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with("application/json"));
    let retry_after = response.headers().get(header::RETRY_AFTER).cloned();
    let answer = read_answer(response).await;
    if status != StatusCode::OK {
        // What the status says holds whether or not the body could be read.
        let answer = answer.ok();
        let logged = answer.as_deref().unwrap_or_default();
        proxy::log_upstream_error(status, &model.url, logged, Some(&tracing_ids));
        return Ok(refusal(
            status,
            answer.filter(|_| is_json),
            retry_after,
            retry_after_secs,
        ));
    }

    let answer = answer?;
    let tokens = billable_tokens(&answer)?;
    let id = tracing_ids.upstream_request_id.as_str();
    let (input_tokens, output_tokens) = tokens.unwrap_or_default();
    proxy::record_completed_request_for(
        Some(model.label),
        Some(&tracing_ids),
        &model.id,
        id,
        input_tokens.into(),
        output_tokens.into(),
        started_at.elapsed(),
        "decide_batch",
    );
    let mut response = json_response(StatusCode::OK, answer);
    if tokens.is_some() {
        proxy::add_direct_inference_id(&mut response, Some(proxy::inference_id_for(id)));
        proxy::spawn_usage_report(
            &reporter,
            serde_json::json!({
                // Priced per token, like every token type.
                "type": "chat_completion",
                "model": model.id,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "id": id,
            }),
        );
    }
    Ok(response)
}

/// The whole body of an answer, up to `MAX_RESPONSE_BYTES`.
async fn read_answer(mut response: reqwest::Response) -> Result<Vec<u8>, AppError> {
    let mut answer = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| no_answer(&error))? {
        if answer.len() + chunk.len() > MAX_RESPONSE_BYTES {
            return Err(invalid_answer("too large"));
        }
        answer.extend_from_slice(&chunk);
    }
    Ok(answer)
}

/// The parts of an answer that decide what is billed. The rest of it is not
/// looked at.
#[derive(Deserialize)]
struct Answer {
    results: Vec<Group>,
    meta: Meta,
}

#[derive(Deserialize)]
struct Group {
    answers: Vec<Question>,
}

#[derive(Deserialize)]
struct Question {
    ok: bool,
}

#[derive(Deserialize)]
struct Meta {
    /// Read as `Usage` only when a question was answered.
    usage: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct Usage {
    billed_input_tokens: i32,
    output_tokens: Option<i32>,
}

/// The input and output tokens to bill for a `200`, or `None` when no
/// question was answered. Such a batch is not billed, and its caller still
/// gets each question's error. An answer of another shape, or one that
/// answered a question and does not say what it used, is an error.
fn billable_tokens(answer: &[u8]) -> Result<Option<(i32, i32)>, AppError> {
    let answer: Answer =
        serde_json::from_slice(answer).map_err(|_| invalid_answer("not the expected shape"))?;
    let answered = answer
        .results
        .iter()
        .flat_map(|group| &group.answers)
        .any(|question| question.ok);
    if !answered {
        return Ok(None);
    }
    answer
        .meta
        .usage
        .and_then(|usage| serde_json::from_value::<Usage>(usage).ok())
        .map(|usage| (usage.billed_input_tokens, usage.output_tokens.unwrap_or(0)))
        .filter(|(input, output)| *input >= 0 && *output >= 0 && (*input > 0 || *output > 0))
        .map(Some)
        .ok_or_else(|| {
            warn!("Decision answer without billable usage refused");
            AppError::UpstreamParsed {
                status: StatusCode::BAD_GATEWAY,
                message: "Upstream response did not include billable usage".to_string(),
                error_type: "upstream_usage_missing".to_string(),
            }
        })
}

fn invalid_answer(reason: &'static str) -> AppError {
    warn!(reason, "Decision answer refused");
    upstream_error(
        StatusCode::BAD_GATEWAY,
        "Invalid response from the decision model",
    )
}

/// The backend did not answer, or not to the end: a 504 when it ran out of
/// time, else a 502.
fn no_answer(error: &reqwest::Error) -> AppError {
    warn!(
        is_timeout = error.is_timeout(),
        is_connect = error.is_connect(),
        "Decision backend did not answer"
    );
    if error.is_timeout() {
        AppError::UpstreamParsed {
            status: StatusCode::GATEWAY_TIMEOUT,
            message: "Upstream request timed out".to_string(),
            error_type: "upstream_request_timeout".to_string(),
        }
    } else {
        upstream_error(StatusCode::BAD_GATEWAY, "Upstream request failed")
    }
}

/// The response for an answer that is not a `200`.
///
/// A refused request (400, 422) is returned with the body that says why. A
/// 413, a 429 and a 5xx keep their status and not their body, and the last two
/// their `Retry-After`; a 429 always has one. Anything else is not the
/// caller's to act on and is a 502: a refusal of this gateway's own bearer, a
/// missing route, a redirect, any other success.
fn refusal(
    status: StatusCode,
    json: Option<Vec<u8>>,
    retry_after: Option<HeaderValue>,
    default_retry_after_secs: u64,
) -> Response {
    let error = match (status.as_u16(), json) {
        (400 | 422, Some(body)) => return json_response(status, body),
        (429, _) => AppError::Overloaded {
            reason: "decide_batch_backend",
            retry_after_secs: default_retry_after_secs,
        },
        (413, _) => AppError::UpstreamParsed {
            status,
            message: "The request is too large for the model".to_string(),
            error_type: "payload_too_large".to_string(),
        },
        (400 | 422 | 500..=599, _) => upstream_error(status, "Upstream request failed"),
        _ => upstream_error(StatusCode::BAD_GATEWAY, "Upstream request failed"),
    };
    let mut response = error.into_response();
    if status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
        if let Some(value) = retry_after {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
    }
    response
}

fn upstream_error(status: StatusCode, message: &str) -> AppError {
    AppError::UpstreamParsed {
        status,
        message: message.to_string(),
        error_type: "upstream_error".to_string(),
    }
}

fn json_response(status: StatusCode, body: Vec<u8>) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        Body::from(body),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tokens(answer: serde_json::Value) -> Result<Option<(i32, i32)>, AppError> {
        billable_tokens(answer.to_string().as_bytes())
    }

    fn answered(usage: serde_json::Value) -> serde_json::Value {
        json!({
            "results": [{"answers": [{"ok": false, "error": "e"}]},
                        {"answers": [{"ok": true, "result": {}}]}],
            "meta": {"usage": usage}
        })
    }

    #[test]
    fn an_answered_batch_bills_its_billed_input_and_its_output() {
        let usage = json!({"billed_input_tokens": 130, "input_tokens": 120, "output_tokens": 15});
        assert_eq!(tokens(answered(usage)).unwrap(), Some((130, 15)));
        for usage in [
            json!({"billed_input_tokens": 7, "output_tokens": 0}),
            json!({"billed_input_tokens": 7, "output_tokens": null, "input_tokens": null}),
            json!({"billed_input_tokens": 7}),
        ] {
            assert_eq!(tokens(answered(usage)).unwrap(), Some((7, 0)));
        }
        // Either count alone can be billed.
        let usage = json!({"billed_input_tokens": 0, "output_tokens": 5});
        assert_eq!(tokens(answered(usage)).unwrap(), Some((0, 5)));
    }

    #[test]
    fn a_batch_that_answered_nothing_bills_nothing_whatever_its_usage_says() {
        for meta in [
            json!({}),
            json!({"usage": null}),
            json!({"usage": {"billed_input_tokens": 40, "output_tokens": 2}}),
            json!({"usage": {"billed_input_tokens": null}}),
            json!({"usage": "none"}),
        ] {
            let answer = json!({"results": [{"answers": [{"ok": false, "error": "e"}]}],
                                "meta": meta});
            assert_eq!(tokens(answer.clone()).unwrap(), None, "{answer}");
        }
        assert_eq!(tokens(json!({"results": [], "meta": {}})).unwrap(), None);
    }

    #[test]
    fn an_answer_that_cannot_be_billed_is_refused() {
        // It answered a question and does not say what that used.
        for usage in [
            json!(null),
            json!({}),
            json!({"input_tokens": 5}),
            json!({"billed_input_tokens": null, "output_tokens": 5}),
            json!({"billed_input_tokens": 0, "output_tokens": 0}),
            json!({"billed_input_tokens": -1, "output_tokens": 5}),
            json!({"billed_input_tokens": 5, "output_tokens": -1}),
            json!({"billed_input_tokens": "5"}),
            json!({"billed_input_tokens": 5_000_000_000_i64}),
        ] {
            let error = tokens(answered(usage.clone())).expect_err("not billable");
            assert!(
                matches!(&error, AppError::UpstreamParsed { status, error_type, .. }
                    if *status == StatusCode::BAD_GATEWAY && error_type == "upstream_usage_missing"),
                "{usage}: {error}"
            );
        }
        // Not the shape billing is read from.
        for answer in [
            json!([]),
            json!({}),
            json!({"results": []}),
            json!({"results": [{"answers": [{}]}], "meta": {}}),
            json!({"results": [{}], "meta": {}}),
        ] {
            assert!(tokens(answer.clone()).is_err(), "{answer}");
        }
        assert!(billable_tokens(b"not json").is_err());
    }
}
