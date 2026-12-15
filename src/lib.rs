use std::sync::Arc;

pub mod agent_loop;
pub mod api_key_cache;
pub mod attestation;
pub mod attestation_sdk;
pub mod auth;
pub mod backend_affinity;
pub mod backend_pool;
pub mod cache;
pub mod cache_salt;
pub mod config;
pub mod content_policy;
pub mod direct_deprecation;
pub mod encryption;
mod ephemeral_keys;
pub mod error;
pub mod forward_body;
pub mod gpu_evidence_delegate;
pub mod image_validation;
pub mod media_inline;
pub mod media_refs;
pub mod metrics_middleware;
pub mod model_guard;
pub mod ohttp_gateway;
pub mod pq_v4;
pub mod priority;
pub mod prompt_estimate;
pub mod proxy;
pub mod rate_limit;
pub mod replica_state;
pub mod request_guard;
pub mod request_log;
pub mod request_tracing;
pub mod rerank_limit;
pub mod response_format;
pub mod routes;
pub mod signing;
pub mod startup_checks;
pub mod structured_regex;
pub mod tool_calls;
pub mod types;
pub mod usage_report;
pub mod vllm_dp_affinity;

pub use request_tracing::{request_id_middleware, TracingIds};

/// Shared application state available to all handlers.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<config::Config>,
    pub signing: Arc<signing::SigningPair>,
    pub ephemeral_signers: Option<signing::EphemeralSigners>,
    pub cache: Arc<cache::ChatCache>,
    pub attestation_cache: Arc<attestation::AttestationCache>,
    pub http_client: reqwest::Client,
    pub metrics_handle: metrics_exporter_prometheus::PrometheusHandle,
    /// Live SHA-256 hash of the TLS certificate's SPKI (Subject Public Key
    /// Info). The tracker re-stats the cert on every attestation-cache
    /// refresh tick and re-hashes when `mtime` advances, so a certbot-driven
    /// rotation in the co-located ingress sidecar is picked up automatically
    /// without restarting the proxy. Routes call `.current()` on the hot path.
    pub tls_cert_fingerprint: Arc<attestation::TlsCertTracker>,
    pub backend_pool: Arc<backend_pool::BackendPool>,
    pub ohttp_gateway: Option<Arc<ohttp_gateway::OhttpGateway>>,
    pub ohttp_attestation_ed25519: Option<types::OhttpAttestation>,
    pub vllm_dp_affinity: Arc<vllm_dp_affinity::VllmDpAffinity>,
    /// Conversation → backend pinning across `backend_pool` (see
    /// `VLLM_BACKEND_CONVERSATION_AFFINITY`). Inactive with one backend.
    pub backend_affinity: Arc<backend_affinity::BackendConversationAffinity>,
    /// Coalesces concurrent cloud-api checks for the same `sk-` key.
    pub api_key_cache: Arc<api_key_cache::ApiKeyCache>,
    /// In-flight limit for `/v1/rerank` (`rerank_limit.rs`): per workspace
    /// for Cloud API keys, one shared pool for config tokens.
    pub rerank_limiter: Arc<rerank_limit::RerankLimiter>,
    /// Bounded TTL replay cache for E2EE v4 `(canonical_reply_key, request_nonce)`.
    pub e2ee_replay_cache: Arc<encryption::E2eeReplayCache>,
}
