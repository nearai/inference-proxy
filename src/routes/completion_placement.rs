use tracing::debug;

use crate::backend_affinity::{ConversationKey, ReplicaHint};
use crate::backend_pool::{BackendGuard, Policy};
use crate::error::AppError;
use crate::proxy::ConnectFailover;
use crate::AppState;

/// `Retry-After` when no backend can take the request.
const REFUSAL_RETRY_AFTER_SECS: u64 = 1;

/// The log target of the refusal line.
const REFUSAL_TARGET: &str = "vllm_proxy_rs::admission";

/// Placement resources shared by chat and text completions for the lifetime
/// of their upstream request.
pub(super) struct PlacedCompletion {
    pub url: String,
    pub backend_guard: BackendGuard,
    pub connect_failover: Option<ConnectFailover>,
}

/// Place one chat or text-completion request on a backend.
///
/// The routes retain request adaptation and transport choices. This function
/// owns the placement policy that must stay aligned across both routes.
pub(super) fn place_completion(
    state: &AppState,
    path: &'static str,
    affinity_key: Option<ConversationKey>,
    hint: ReplicaHint,
) -> Result<PlacedCompletion, AppError> {
    let policy = Policy {
        max_conns: state.config.backend_max_inflight,
    };
    let Some(placement) =
        state
            .backend_affinity
            .place(&state.backend_pool, affinity_key, hint, path, &policy)
    else {
        return Err(refused());
    };
    let connect_failover = state
        .config
        .backend_connect_failover
        .then(|| ConnectFailover {
            pool: state.backend_pool.clone(),
            path,
            index: placement.index,
            max_conns: state.config.backend_max_inflight,
            affinity: affinity_key.map(|key| (state.backend_affinity.clone(), key)),
        });

    Ok(PlacedCompletion {
        url: placement.url,
        backend_guard: placement.guard,
        connect_failover,
    })
}

/// Every backend is at its bound (`VLLM_BACKEND_MAX_INFLIGHT`) or unhealthy:
/// the request is refused before anything is sent.
fn refused() -> AppError {
    const REASON: &str = "host_share";
    metrics::counter!("admission_rejections_total", "reason" => REASON).increment(1);
    debug!(
        target: REFUSAL_TARGET,
        reason = REASON,
        "Lane request refused at admission"
    );
    AppError::Overloaded {
        reason: REASON,
        retry_after_secs: REFUSAL_RETRY_AFTER_SECS,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use axum::response::IntoResponse;

    use super::*;

    #[derive(Clone, Default)]
    struct Logs(Arc<Mutex<Vec<u8>>>);

    impl Logs {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    impl std::io::Write for Logs {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_refusal_is_a_counted_429_with_retry_after_one() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let refusal = metrics::with_local_recorder(&recorder, refused);
        assert!(
            handle
                .render()
                .contains("admission_rejections_total{reason=\"host_share\"} 1\n"),
            "{}",
            handle.render()
        );

        let response = refusal.into_response();
        assert_eq!(response.status(), axum::http::StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()[axum::http::header::RETRY_AFTER], "1");
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["type"], "overloaded");
    }

    #[test]
    fn a_refusal_writes_one_debug_line() {
        // tracing caches a callsite's interest for the whole process, and while
        // exactly one subscriber is registered it derives that from the calling
        // thread's default: another test's thread, which has none, would switch
        // this callsite off for this capture too. A second registered dispatcher
        // makes it ask every registered subscriber instead.
        let _registered = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());

        let logs = Logs::default();
        let writer = logs.clone();
        let guard = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::DEBUG)
                .with_ansi(false)
                .without_time()
                .with_writer(move || writer.clone())
                .finish(),
        );
        let _ = refused();
        drop(guard);
        assert_eq!(
            logs.text(),
            "DEBUG vllm_proxy_rs::admission: Lane request refused at admission reason=\"host_share\"\n"
        );

        // And as JSON (`LOG_FORMAT=json`).
        let logs = Logs::default();
        let writer = logs.clone();
        let guard = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .json()
                .with_max_level(tracing::Level::DEBUG)
                .without_time()
                .with_writer(move || writer.clone())
                .finish(),
        );
        let _ = refused();
        drop(guard);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&logs.text()).unwrap(),
            serde_json::json!({
                "level": "DEBUG",
                "target": "vllm_proxy_rs::admission",
                "fields": {
                    "message": "Lane request refused at admission",
                    "reason": "host_share",
                },
            })
        );
    }
}
