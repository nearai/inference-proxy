//! E2EE protocol Version 4: whole-body Padme-padded authenticated request
//! envelopes and whole-response / whole-event authenticated frames keyed from
//! the request's ECDH shared secret and a per-run response salt.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hkdf::Hkdf;
use rand::Rng;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::{
    ecies, nacl, nacl_v2, validate_completion_metadata_options, ChunkTransform, EncryptionAlgo,
    EncryptionContext, Endpoint, ResponseTransform,
};
use crate::error::AppError;
use crate::signing::{EphemeralSigner, SigningPair};

/// Domain prefix for E2EE v4 request AAD.
pub const E2EE_V4_REQUEST_DOMAIN: &[u8] = b"nearai-e2ee-request-v4";
/// Domain prefix for E2EE v4 response AAD.
pub const E2EE_V4_RESPONSE_DOMAIN: &[u8] = b"nearai-e2ee-response-v4";
/// Domain prefix for E2EE v4 derived response key HKDF info.
pub const E2EE_V4_RESPONSE_KEY_INFO_DOMAIN: &[u8] = b"nearai-e2ee-response-key-v4";

/// Allowed clock skew between `client_unix_secs` and proxy wall clock (+/- 5 min).
pub const E2EE_V4_MAX_CLOCK_SKEW_SECS: u64 = 300;
/// Replay cache TTL (660 s covers +/- 300 s whole-second skew with a 60 s margin).
pub const E2EE_V4_REPLAY_TTL_SECS: u64 = 660;
/// Maximum number of live `(reply_key_hash, request_nonce)` entries in memory.
pub const E2EE_V4_REPLAY_CAPACITY: u64 = 250_000;

/// Minimum Padme alignment block for request frames (bytes).
pub const E2EE_V4_REQUEST_MIN_PAD_BLOCK: usize = 256;
/// Minimum Padme alignment block for response frames (bytes).
pub const E2EE_V4_RESPONSE_MIN_PAD_BLOCK: usize = 64;

const REQUEST_FRAME_VERSION: u8 = 4;
const REQUEST_FRAME_HEADER_LEN: usize = 1 + 8 + 16 + 4;
const RESPONSE_FRAME_HEADER_LEN: usize = 4;

/// Maximum accepted decrypted inner JSON request size (32 MiB).
const MAX_V4_INNER_REQUEST_BYTES: usize = 32 * 1024 * 1024;

/// Authenticated frame kinds bound into every E2EE v4 response AAD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameKind {
    /// Whole non-streaming JSON response (all supported endpoints).
    Response = 0x01,
    /// One intermediate SSE event (streaming chat or text completions).
    StreamEvent = 0x02,
    /// Authenticated terminal SSE frame committing to `chunk_count`.
    StreamEnd = 0x03,
    /// Authenticated terminal SSE abort frame emitted on mid-stream failure.
    StreamAbort = 0x04,
}

/// Optional inner rerank policy captured after decryption so the proxy applies
/// `top_n` and `return_documents` inside the TEE before sealing `encrypted_response`.
#[derive(Debug, Clone, Default)]
pub struct V4RerankOptions {
    pub top_n: Option<usize>,
    pub return_documents: Option<bool>,
}

/// Metadata captured from upstream SSE chunks for building v4 terminal SSE frames.
#[derive(Debug, Clone, Default)]
pub struct StreamEndMetadata {
    pub id: Option<String>,
    pub object: Option<String>,
    pub created: Option<i64>,
    pub model: Option<String>,
}

/// Closure producing the terminal `encrypted_end` SSE JSON event before `data: [DONE]`.
pub type StreamEndFn = Arc<dyn Fn(&StreamEndMetadata) -> Result<Value, AppError> + Send + Sync>;

/// Closure producing an authenticated `encrypted_abort` SSE JSON event on mid-stream error.
pub type StreamAbortFn =
    Arc<dyn Fn(&StreamEndMetadata, Option<u16>, &str) -> Result<Value, AppError> + Send + Sync>;

/// Paired authenticated terminal SSE transforms for E2EE v4 streams.
#[derive(Clone)]
pub struct StreamEndTransform {
    pub end: StreamEndFn,
    pub abort: StreamAbortFn,
}

impl StreamEndTransform {
    pub fn build_end(&self, meta: &StreamEndMetadata) -> Result<Value, AppError> {
        (self.end)(meta)
    }

    pub fn build_abort(
        &self,
        meta: &StreamEndMetadata,
        status_code: Option<u16>,
        error_type: &str,
    ) -> Result<Value, AppError> {
        (self.abort)(meta, status_code, error_type)
    }
}

struct ReplayTable {
    entries: HashMap<[u8; 48], Instant>,
    queue: VecDeque<(Instant, [u8; 48])>,
    capacity: usize,
    ttl: Duration,
}

impl ReplayTable {
    fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            entries: HashMap::new(),
            queue: VecDeque::new(),
            capacity,
            ttl,
        }
    }

    fn prune_expired(&mut self, now: Instant) {
        while let Some(&(expiry, key)) = self.queue.front() {
            if expiry > now {
                break;
            }
            self.queue.pop_front();
            if self.entries.get(&key) == Some(&expiry) {
                self.entries.remove(&key);
            }
        }
        // Compact stale released entries if the expiry queue grew far beyond
        // live capacity (e.g. a flood of released pre-execution rejections).
        let compact_threshold = self.capacity.saturating_mul(2).max(64);
        if self.queue.len() > compact_threshold {
            let entries = &self.entries;
            self.queue
                .retain(|(expiry, key)| *expiry > now && entries.get(key) == Some(expiry));
        }
    }
}

/// Bounded in-memory replay cache keyed by `(SHA-256(canonical_reply_pub_key), request_nonce_16)`.
///
/// Tracks reservations with an exact atomic lock-protected table and fails closed
/// when at capacity instead of ever evicting live nonces within the freshness window.
#[derive(Clone)]
pub struct E2eeReplayCache {
    table: Arc<Mutex<ReplayTable>>,
    capacity: usize,
}

impl fmt::Debug for E2eeReplayCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let entry_count = self
            .table
            .lock()
            .map(|t| t.entries.len())
            .unwrap_or(self.capacity);
        f.debug_struct("E2eeReplayCache")
            .field("entry_count", &entry_count)
            .field("capacity", &self.capacity)
            .finish()
    }
}

impl Default for E2eeReplayCache {
    fn default() -> Self {
        Self::new()
    }
}

impl E2eeReplayCache {
    pub fn new() -> Self {
        Self::with_limits(E2EE_V4_REPLAY_CAPACITY, E2EE_V4_REPLAY_TTL_SECS)
    }

    pub fn with_limits(capacity: u64, ttl_secs: u64) -> Self {
        let cap = usize::try_from(capacity).unwrap_or(usize::MAX);
        let ttl = Duration::from_secs(ttl_secs);
        Self {
            table: Arc::new(Mutex::new(ReplayTable::new(cap, ttl))),
            capacity: cap,
        }
    }

    fn key(canonical_reply_key: &[u8], request_nonce: &[u8; 16]) -> [u8; 48] {
        let key_hash = Sha256::digest(canonical_reply_key);
        let mut combined = [0u8; 48];
        combined[..32].copy_from_slice(&key_hash);
        combined[32..].copy_from_slice(request_nonce);
        combined
    }

    /// Atomically reserve `(canonical_reply_key, request_nonce)`.
    ///
    /// Returns:
    /// - `Ok(ReplayNonceGuard)` on first observation.
    /// - `Err(AppError::E2eeReplay)` if the nonce was already seen.
    /// - `Err(AppError::Overloaded { .. })` if the replay cache is at capacity
    ///   (fail closed rather than evicting active nonces).
    pub fn reserve(
        &self,
        canonical_reply_key: &[u8],
        request_nonce: &[u8; 16],
    ) -> Result<ReplayNonceGuard, AppError> {
        let key = Self::key(canonical_reply_key, request_nonce);
        let now = Instant::now();
        let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        table.prune_expired(now);

        if table.entries.contains_key(&key) {
            return Err(AppError::E2eeReplay);
        }

        // Exact atomic capacity check: live entries within the freshness window
        // are never evicted to admit new nonces.
        if table.entries.len() >= table.capacity {
            metrics::counter!("e2ee_v4_replay_cache_full_total").increment(1);
            return Err(AppError::Overloaded {
                reason: "e2ee_replay_cache_full",
                retry_after_secs: 5,
            });
        }

        let expiry = now + table.ttl;
        table.entries.insert(key, expiry);
        table.queue.push_back((expiry, key));
        Ok(ReplayNonceGuard {
            table: Arc::clone(&self.table),
            key,
            expiry,
            committed: AtomicBool::new(false),
        })
    }
}

/// RAII reservation in [`E2eeReplayCache`].
///
/// Committed once execution starts (or on ambiguous transport outcomes); released
/// when explicitly released on guaranteed pre-execution failures (admission,
/// placement, or upstream 429/503 before output) so gateway retries succeed.
pub struct ReplayNonceGuard {
    table: Arc<Mutex<ReplayTable>>,
    key: [u8; 48],
    expiry: Instant,
    committed: AtomicBool,
}

impl ReplayNonceGuard {
    pub fn commit(&self) {
        self.committed.store(true, Ordering::Release);
    }

    pub fn release(&self) {
        if !self.committed.swap(true, Ordering::AcqRel) {
            let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
            if table.entries.get(&self.key) == Some(&self.expiry) {
                table.entries.remove(&self.key);
            }
        }
    }
}

impl Drop for ReplayNonceGuard {
    fn drop(&mut self) {
        // Default-safe: if dropped without an explicit `release()`, keep the
        // nonce committed so an unexpected panic or mid-flight cancel never
        // re-opens a replay window.
        let _ = self.committed.load(Ordering::Acquire);
    }
}

/// Decrypted E2EE v4 request state carried from request decryption into response
/// encryption and replay-guard lifecycle management.
#[derive(Clone)]
pub struct V4Session {
    pub request_nonce: [u8; 16],
    pub request_shared_secret: [u8; 32],
    pub outer_stream: bool,
    pub rerank_options: V4RerankOptions,
    pub(crate) ephemeral_signer: Option<EphemeralSigner>,
    pub(crate) pq_receiver: Option<Arc<crate::pq_v4::Receiver>>,
    pub(crate) endpoint_path: &'static str,
    replay_guard: Arc<Mutex<Option<ReplayNonceGuard>>>,
}

impl fmt::Debug for V4Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("V4Session")
            .field("outer_stream", &self.outer_stream)
            .field("rerank_options", &self.rerank_options)
            .finish_non_exhaustive()
    }
}

impl V4Session {
    pub fn commit_replay(&self) {
        if let Ok(guard) = self.replay_guard.lock() {
            if let Some(ref g) = *guard {
                g.commit();
            }
        }
    }

    pub fn release_replay(&self) {
        if let Ok(mut guard) = self.replay_guard.lock() {
            if let Some(g) = guard.take() {
                g.release();
            }
        }
    }

    /// Derive a per-request TEE-secret seed for fallback cache isolation when
    /// no trusted gateway namespace header or client inner `cache_salt` is present.
    pub fn cache_isolation_seed(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"nearai.inference-proxy.v4-cache-seed.v1");
        hasher.update(self.request_shared_secret);
        hasher.update(self.request_nonce);
        hasher.finalize().into()
    }
}

/// Compute the monotonic Padme bucket size for `len` bytes.
pub fn padme_len(len: usize) -> usize {
    if len <= 1 {
        return len;
    }
    let e = (usize::BITS - 1 - len.leading_zeros()) as usize;
    let s = (usize::BITS - e.leading_zeros()) as usize;
    let z = e.saturating_sub(s);
    if z == 0 {
        return len;
    }
    let mask = (1usize << z) - 1;
    len.checked_add(mask)
        .map(|v| v & !mask)
        .unwrap_or(usize::MAX)
}

/// Round `unpadded_len` up to the Padme bucket aligned to `min_block`.
pub fn padded_frame_len(unpadded_len: usize, min_block: usize) -> usize {
    let padded = padme_len(unpadded_len).max(min_block);
    let rem = padded % min_block;
    if rem == 0 {
        padded
    } else {
        padded.saturating_add(min_block - rem)
    }
}

/// Canonical HTTP path bound into E2EE v4 AADs.
pub fn endpoint_path(endpoint: Endpoint) -> Result<&'static str, AppError> {
    match endpoint {
        Endpoint::ChatCompletions => Ok("/v1/chat/completions"),
        Endpoint::Completions => Ok("/v1/completions"),
        Endpoint::Embeddings => Ok("/v1/embeddings"),
        Endpoint::Rerank => Ok("/v1/rerank"),
        Endpoint::Score => Ok("/v1/score"),
        Endpoint::ImagesGenerations => Ok("/v1/images/generations"),
        Endpoint::ImagesEdits | Endpoint::AudioTranscriptions => Err(AppError::BadRequest(
            "E2EE v4 is not supported on multipart endpoints".to_string(),
        )),
    }
}

fn endpoint_allows_stream(endpoint: Endpoint) -> bool {
    matches!(endpoint, Endpoint::ChatCompletions | Endpoint::Completions)
}

fn default_stream_object(endpoint: Endpoint) -> &'static str {
    match endpoint {
        Endpoint::Completions => "text_completion",
        _ => "chat.completion.chunk",
    }
}

fn is_enabled_auto_redact(value: Option<&Value>) -> bool {
    match value {
        Some(Value::Bool(true)) => true,
        Some(Value::String(s)) => {
            matches!(s.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes")
        }
        _ => false,
    }
}

fn algo_suite_id(algo: EncryptionAlgo) -> u8 {
    match algo {
        EncryptionAlgo::Pq(profile) => profile.suite(),
        EncryptionAlgo::Ecdsa => 0x01,
        EncryptionAlgo::Ed25519 => 0x02,
    }
}

/// Build the canonical E2EE v4 request AAD:
/// `UTF8("nearai-e2ee-request-v4") || suite_id || canonical_reply_pub || 0x00 || endpoint_path || 0x00 || outer_model || 0x00 || outer_stream_u8`
pub fn build_request_aad(
    ctx: &EncryptionContext,
    endpoint_path: &str,
    outer_model: &str,
    outer_stream: bool,
) -> Result<Vec<u8>, AppError> {
    let canonical_key = ctx.canonical_reply_key()?;
    let suite_id = algo_suite_id(ctx.algo);
    let mut aad = Vec::with_capacity(
        E2EE_V4_REQUEST_DOMAIN.len()
            + 1
            + canonical_key.len()
            + 1
            + endpoint_path.len()
            + 1
            + outer_model.len()
            + 2,
    );
    aad.extend_from_slice(E2EE_V4_REQUEST_DOMAIN);
    aad.push(suite_id);
    aad.extend_from_slice(&canonical_key);
    aad.push(0x00);
    aad.extend_from_slice(endpoint_path.as_bytes());
    aad.push(0x00);
    aad.extend_from_slice(outer_model.as_bytes());
    aad.push(0x00);
    aad.push(u8::from(outer_stream));
    Ok(aad)
}

/// Derive the 32-byte per-run symmetric response key via HKDF-SHA256 from the
/// request's ECDH shared secret and a fresh 16-byte `response_salt`.
pub fn derive_response_key(
    request_shared_secret: &[u8; 32],
    response_salt: &[u8; 16],
    suite_id: u8,
    canonical_reply_key: &[u8],
    request_nonce: &[u8; 16],
) -> Result<[u8; 32], AppError> {
    let mut info = Vec::with_capacity(
        E2EE_V4_RESPONSE_KEY_INFO_DOMAIN.len() + 1 + canonical_reply_key.len() + 1 + 16,
    );
    info.extend_from_slice(E2EE_V4_RESPONSE_KEY_INFO_DOMAIN);
    info.push(suite_id);
    info.extend_from_slice(canonical_reply_key);
    info.push(0x00);
    info.extend_from_slice(request_nonce);

    let hkdf = Hkdf::<Sha256>::new(Some(response_salt), request_shared_secret);
    let mut key = [0u8; 32];
    hkdf.expand(&info, &mut key)
        .map_err(|e| AppError::Internal(anyhow::anyhow!("v4 response key HKDF failed: {e}")))?;
    Ok(key)
}

/// Build the canonical E2EE v4 response AAD:
/// `UTF8("nearai-e2ee-response-v4") || suite_id || canonical_reply_pub || 0x00 || request_nonce_16 || 0x00 || response_salt_16 || 0x00 || endpoint_path || 0x00 || outer_stream_u8 || 0x00 || frame_kind_u8 || 0x00 || chunk_seq_u64_be || is_final_u8`
#[allow(clippy::too_many_arguments)]
pub fn build_response_aad(
    suite_id: u8,
    canonical_reply_key: &[u8],
    request_nonce: &[u8; 16],
    response_salt: &[u8; 16],
    endpoint_path: &str,
    outer_stream: bool,
    frame_kind: FrameKind,
    chunk_seq: u64,
    is_final: bool,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(
        E2EE_V4_RESPONSE_DOMAIN.len()
            + 1
            + canonical_reply_key.len()
            + 1
            + 16
            + 1
            + 16
            + 1
            + endpoint_path.len()
            + 2
            + 2
            + 1
            + 8
            + 1,
    );
    aad.extend_from_slice(E2EE_V4_RESPONSE_DOMAIN);
    aad.push(suite_id);
    aad.extend_from_slice(canonical_reply_key);
    aad.push(0x00);
    aad.extend_from_slice(request_nonce);
    aad.push(0x00);
    aad.extend_from_slice(response_salt);
    aad.push(0x00);
    aad.extend_from_slice(endpoint_path.as_bytes());
    aad.push(0x00);
    aad.push(u8::from(outer_stream));
    aad.push(0x00);
    aad.push(frame_kind as u8);
    aad.push(0x00);
    aad.extend_from_slice(&chunk_seq.to_be_bytes());
    aad.push(u8::from(is_final));
    aad
}

/// Pack a JSON payload into a Padme-padded v4 response frame:
/// `inner_len_u32_be || json_utf8 || 0x00 * pad_len`
pub fn pad_response_frame(json_bytes: &[u8]) -> Result<Vec<u8>, AppError> {
    let inner_len = u32::try_from(json_bytes.len())
        .map_err(|_| AppError::Internal(anyhow::anyhow!("v4 response payload too large")))?;
    let unpadded_len = RESPONSE_FRAME_HEADER_LEN
        .checked_add(json_bytes.len())
        .ok_or_else(|| AppError::Internal(anyhow::anyhow!("v4 response length overflow")))?;
    let total_len = padded_frame_len(unpadded_len, E2EE_V4_RESPONSE_MIN_PAD_BLOCK);
    let mut buf = vec![0u8; total_len];
    buf[..4].copy_from_slice(&inner_len.to_be_bytes());
    buf[4..4 + json_bytes.len()].copy_from_slice(json_bytes);
    Ok(buf)
}

/// Unpack and strictly validate a Padme-padded v4 request frame, checking version
/// byte, declared length, canonical Padme frame length, and zero padding bytes.
pub fn unpad_request_frame(frame: &[u8]) -> Result<(u64, [u8; 16], &[u8]), AppError> {
    if frame.len() < REQUEST_FRAME_HEADER_LEN {
        return Err(AppError::BadRequest("Decryption failed".to_string()));
    }
    if frame[0] != REQUEST_FRAME_VERSION {
        return Err(AppError::BadRequest("Decryption failed".to_string()));
    }
    let client_unix_secs = u64::from_be_bytes(frame[1..9].try_into().unwrap());
    let request_nonce: [u8; 16] = frame[9..25].try_into().unwrap();
    let inner_len = u32::from_be_bytes(frame[25..29].try_into().unwrap()) as usize;
    if inner_len == 0 || inner_len > MAX_V4_INNER_REQUEST_BYTES {
        return Err(AppError::BadRequest("Decryption failed".to_string()));
    }
    let payload_end = REQUEST_FRAME_HEADER_LEN
        .checked_add(inner_len)
        .ok_or_else(|| AppError::BadRequest("Decryption failed".to_string()))?;
    let expected_total = padded_frame_len(payload_end, E2EE_V4_REQUEST_MIN_PAD_BLOCK);
    if frame.len() != expected_total {
        return Err(AppError::BadRequest("Decryption failed".to_string()));
    }
    if frame[payload_end..].iter().any(|&b| b != 0) {
        return Err(AppError::BadRequest("Decryption failed".to_string()));
    }
    Ok((
        client_unix_secs,
        request_nonce,
        &frame[REQUEST_FRAME_HEADER_LEN..payload_end],
    ))
}

#[cfg(test)]
pub fn unpad_response_frame(frame: &[u8]) -> Result<&[u8], AppError> {
    if frame.len() < RESPONSE_FRAME_HEADER_LEN {
        return Err(AppError::BadRequest("Decryption failed".to_string()));
    }
    let inner_len = u32::from_be_bytes(frame[..4].try_into().unwrap()) as usize;
    let payload_end = RESPONSE_FRAME_HEADER_LEN
        .checked_add(inner_len)
        .ok_or_else(|| AppError::BadRequest("Decryption failed".to_string()))?;
    let expected_total = padded_frame_len(payload_end, E2EE_V4_RESPONSE_MIN_PAD_BLOCK);
    if frame.len() != expected_total {
        return Err(AppError::BadRequest("Decryption failed".to_string()));
    }
    if frame[payload_end..].iter().any(|&b| b != 0) {
        return Err(AppError::BadRequest("Decryption failed".to_string()));
    }
    Ok(&frame[RESPONSE_FRAME_HEADER_LEN..payload_end])
}

/// Validate the strict outer JSON allowlist for an E2EE v4 request envelope.
fn parse_outer_envelope(
    value: &Value,
    endpoint: Endpoint,
) -> Result<(String, bool, String), AppError> {
    let obj = value
        .as_object()
        .ok_or_else(|| AppError::BadRequest("Request body must be a JSON object".to_string()))?;
    let allows_stream = endpoint_allows_stream(endpoint);

    for key in obj.keys() {
        let allowed = match key.as_str() {
            "model" | "encrypted_request" => true,
            "stream" if allows_stream => true,
            _ => false,
        };
        if !allowed {
            return Err(AppError::BadRequest(format!(
                "Unexpected outer field '{key}' in E2EE v4 request envelope"
            )));
        }
    }

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            AppError::BadRequest("E2EE v4 request envelope requires a string 'model'".to_string())
        })?
        .to_string();

    let stream = match obj.get("stream") {
        None => false,
        Some(Value::Bool(b)) if allows_stream => *b,
        _ => {
            return Err(AppError::BadRequest(
                "E2EE v4 outer 'stream' field must be a boolean".to_string(),
            ));
        }
    };

    let encrypted_request = obj
        .get("encrypted_request")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            AppError::BadRequest(
                "E2EE v4 request envelope requires a hex 'encrypted_request' string".to_string(),
            )
        })?
        .to_string();

    Ok((model, stream, encrypted_request))
}

/// Decrypt an E2EE v4 request blob using the model's signing key, returning both
/// the padded request frame and the 32-byte ECDH shared secret.
fn decrypt_request_raw(
    data: &[u8],
    ctx: &EncryptionContext,
    signing: &SigningPair,
    ephemeral_signer: Option<&EphemeralSigner>,
    aad: &[u8],
) -> Result<(Vec<u8>, [u8; 32]), AppError> {
    match (ctx.algo, ephemeral_signer) {
        (EncryptionAlgo::Ed25519, None | Some(EphemeralSigner::Ed25519(_))) => {
            let ed25519 = match ephemeral_signer {
                Some(EphemeralSigner::Ed25519(key)) => key,
                _ => &signing.ed25519,
            };
            let x25519_secret = nacl::ed25519_secret_to_x25519(ed25519.secret_bytes());
            nacl_v2::decrypt_with_aad_and_shared_secret(data, &x25519_secret, aad)
                .map_err(|_| AppError::BadRequest("Decryption failed".to_string()))
        }
        (EncryptionAlgo::Ecdsa, None | Some(EphemeralSigner::Ecdsa(_))) => {
            let ecdsa = match ephemeral_signer {
                Some(EphemeralSigner::Ecdsa(key)) => key,
                _ => &signing.ecdsa,
            };
            ecies::decrypt_with_aad_and_shared_secret(data, ecdsa.secret_key(), aad)
                .map_err(|_| AppError::BadRequest("Decryption failed".to_string()))
        }
        _ => Err(AppError::BadRequest(
            "Ephemeral signing algorithm mismatch".into(),
        )),
    }
}

/// Decrypt and validate an E2EE v4 outer request envelope in place, replacing
/// `value` with the authenticated inner JSON object and returning the [`V4Session`].
pub fn decrypt_request_envelope(
    value: &mut Value,
    endpoint: Endpoint,
    ctx: &EncryptionContext,
    signing: &SigningPair,
    replay_cache: &E2eeReplayCache,
) -> Result<V4Session, AppError> {
    decrypt_request_envelope_with_signer(value, endpoint, ctx, signing, None, replay_cache)
}

pub(crate) fn decrypt_request_envelope_with_signer(
    value: &mut Value,
    endpoint: Endpoint,
    ctx: &EncryptionContext,
    signing: &SigningPair,
    ephemeral_signer: Option<EphemeralSigner>,
    replay_cache: &E2eeReplayCache,
) -> Result<V4Session, AppError> {
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| AppError::Internal(anyhow::anyhow!("system clock error: {e}")))?
        .as_secs();

    decrypt_request_envelope_at(
        value,
        endpoint,
        ctx,
        signing,
        ephemeral_signer,
        replay_cache,
        now_secs,
    )
}

fn decrypt_request_envelope_at(
    value: &mut Value,
    endpoint: Endpoint,
    ctx: &EncryptionContext,
    signing: &SigningPair,
    ephemeral_signer: Option<EphemeralSigner>,
    replay_cache: &E2eeReplayCache,
    now_secs: u64,
) -> Result<V4Session, AppError> {
    let path = endpoint_path(endpoint)?;
    let (outer_model, outer_stream, encrypted_hex) = parse_outer_envelope(value, endpoint)?;

    let raw_bytes = hex::decode(&encrypted_hex)
        .map_err(|_| AppError::BadRequest("Encrypted field is not valid hex".to_string()))?;
    let aad = build_request_aad(ctx, path, &outer_model, outer_stream)?;
    let (frame, req_shared_secret, pq_receiver) = if let EncryptionAlgo::Pq(profile) = ctx.algo {
        let Some(EphemeralSigner::Pq(keys, selected)) = ephemeral_signer.as_ref() else {
            return Err(AppError::EphemeralModelKeyUnavailable);
        };
        let bundle = keys
            .bundle(profile, &outer_model)
            .map_err(AppError::Internal)?;
        let canonical_key = ctx
            .pq_bundle
            .ok_or_else(|| AppError::BadRequest("Missing PQ bundle".into()))?;
        if profile != *selected || canonical_key != bundle {
            return Err(AppError::StaleModelKey {
                fingerprint: hex::encode(
                    Sha256::new_with_prefix([profile.suite()])
                        .chain_update(canonical_key)
                        .finalize(),
                ),
            });
        }
        let (frame, receiver) = keys.open(&raw_bytes, &aad)?;
        let mut cache_secret = [0; 32];
        receiver
            .export(b"nearai-e2ee-cache-v4", &mut cache_secret)
            .map_err(|_| AppError::Internal(anyhow::anyhow!("HPKE export failed")))?;
        (frame, cache_secret, Some(receiver))
    } else {
        let (frame, secret) =
            decrypt_request_raw(&raw_bytes, ctx, signing, ephemeral_signer.as_ref(), &aad)?;
        (frame, secret, None)
    };

    let (client_unix_secs, request_nonce, inner_bytes) = unpad_request_frame(&frame)?;

    let skew = now_secs.abs_diff(client_unix_secs);
    if skew > E2EE_V4_MAX_CLOCK_SKEW_SECS {
        return Err(AppError::BadRequest(
            "Encrypted request timestamp outside allowed freshness window".to_string(),
        ));
    }

    let canonical_reply_key = ctx.canonical_reply_key()?;
    let replay_guard = replay_cache.reserve(&canonical_reply_key, &request_nonce)?;

    let inner_json: Value = match serde_json::from_slice::<Value>(inner_bytes) {
        Ok(v) if v.is_object() => v,
        _ => {
            replay_guard.release();
            return Err(AppError::BadRequest(
                "Decrypted E2EE v4 payload must be a JSON object".to_string(),
            ));
        }
    };

    let inner_model = inner_json.get("model").and_then(Value::as_str);
    if inner_model != Some(outer_model.as_str()) {
        replay_guard.release();
        return Err(AppError::BadRequest(
            "Decrypted E2EE v4 'model' does not match outer envelope".to_string(),
        ));
    }

    // Reject inner `auto_redact` before upstream engines can silently ignore it.
    if is_enabled_auto_redact(inner_json.get("auto_redact")) {
        replay_guard.release();
        return Err(AppError::BadRequest(
            "Invalid encrypted request".to_string(),
        ));
    }

    if endpoint_allows_stream(endpoint) {
        let inner_stream = match inner_json.get("stream") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            _ => {
                replay_guard.release();
                return Err(AppError::BadRequest(
                    "Invalid encrypted request".to_string(),
                ));
            }
        };
        if inner_stream != outer_stream {
            replay_guard.release();
            return Err(AppError::BadRequest(
                "Decrypted E2EE v4 'stream' does not match outer envelope".to_string(),
            ));
        }
        if validate_completion_metadata_options(&inner_json, 4).is_err() {
            replay_guard.release();
            return Err(AppError::BadRequest(
                "Invalid encrypted request".to_string(),
            ));
        }
    }

    // Capture and strictly validate inner rerank options before forwarding so
    // the proxy enforces positive `top_n` and boolean `return_documents` inside
    // the TEE before sealing `encrypted_response`.
    let rerank_options = if matches!(endpoint, Endpoint::Rerank) {
        let top_n = match inner_json.get("top_n") {
            None | Some(Value::Null) => None,
            Some(v) => match v
                .as_u64()
                .filter(|&n| n >= 1)
                .and_then(|n| usize::try_from(n).ok())
            {
                Some(n) => Some(n),
                None => {
                    replay_guard.release();
                    return Err(AppError::BadRequest(
                        "Invalid encrypted request".to_string(),
                    ));
                }
            },
        };
        let return_documents = match inner_json.get("return_documents") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => {
                replay_guard.release();
                return Err(AppError::BadRequest(
                    "Invalid encrypted request".to_string(),
                ));
            }
        };
        V4RerankOptions {
            top_n,
            return_documents,
        }
    } else {
        V4RerankOptions::default()
    };

    *value = inner_json;
    Ok(V4Session {
        request_nonce,
        request_shared_secret: req_shared_secret,
        pq_receiver,
        endpoint_path: path,
        outer_stream,
        rerank_options,
        ephemeral_signer,
        replay_guard: Arc::new(Mutex::new(Some(replay_guard))),
    })
}

/// Shared per-response encryption state derived once from the decrypted v4 request.
struct V4ResponseState {
    algo: EncryptionAlgo,
    suite_id: u8,
    canonical_reply_key: Vec<u8>,
    request_nonce: [u8; 16],
    response_salt: [u8; 16],
    response_key: [u8; 32],
    base_nonce: Option<[u8; 12]>,
    endpoint: Endpoint,
    endpoint_path: &'static str,
    outer_stream: bool,
    rerank_options: V4RerankOptions,
    next_chunk_seq: AtomicU64,
    session: V4Session,
}

impl V4ResponseState {
    fn new(
        endpoint: Endpoint,
        ctx: EncryptionContext,
        session: V4Session,
    ) -> Result<Self, AppError> {
        let canonical_reply_key = ctx.canonical_reply_key()?;
        let suite_id = algo_suite_id(ctx.algo);
        let path = endpoint_path(endpoint)?;
        let mut response_salt = [0u8; 16];
        rand::rng().fill_bytes(&mut response_salt);
        let (response_key, base_nonce) = match &session.pq_receiver {
            Some(receiver) => {
                let key = crate::pq_v4::export(
                    receiver,
                    b"nearai-e2ee-response-key-v4\0",
                    suite_id,
                    &session.request_nonce,
                    &response_salt,
                )?;
                let nonce = crate::pq_v4::export(
                    receiver,
                    b"nearai-e2ee-response-nonce-v4\0",
                    suite_id,
                    &session.request_nonce,
                    &response_salt,
                )?;
                (key, Some(nonce))
            }
            None => (
                derive_response_key(
                    &session.request_shared_secret,
                    &response_salt,
                    suite_id,
                    &canonical_reply_key,
                    &session.request_nonce,
                )?,
                None,
            ),
        };
        Ok(Self {
            algo: ctx.algo,
            suite_id,
            canonical_reply_key,
            request_nonce: session.request_nonce,
            response_salt,
            response_key,
            base_nonce,
            endpoint,
            endpoint_path: path,
            outer_stream: session.outer_stream,
            rerank_options: session.rerank_options.clone(),
            next_chunk_seq: AtomicU64::new(0),
            session,
        })
    }

    fn encrypt_frame(
        &self,
        payload: &Value,
        frame_kind: FrameKind,
        chunk_seq: u64,
        is_final: bool,
    ) -> Result<String, AppError> {
        // Once any response ciphertext is emitted, permanently commit the replay guard.
        self.session.commit_replay();
        let json_bytes = serde_json::to_vec(payload).map_err(|e| AppError::Internal(e.into()))?;
        let frame = pad_response_frame(&json_bytes)?;
        let aad = build_response_aad(
            self.suite_id,
            &self.canonical_reply_key,
            &self.request_nonce,
            &self.response_salt,
            self.endpoint_path,
            self.outer_stream,
            frame_kind,
            chunk_seq,
            is_final,
        );
        let ciphertext = match self.algo {
            EncryptionAlgo::Pq(_) => {
                let nonce = self.base_nonce.ok_or_else(|| {
                    AppError::Internal(anyhow::anyhow!("Missing response binding"))
                })?;
                return crate::pq_v4::seal_response(
                    &self.response_key,
                    nonce,
                    &self.response_salt,
                    chunk_seq,
                    &frame,
                    &aad,
                )
                .map(hex::encode);
            }
            EncryptionAlgo::Ed25519 => {
                nacl_v2::encrypt_symmetric(&frame, &self.response_key, &self.response_salt, &aad)
            }
            EncryptionAlgo::Ecdsa => {
                ecies::encrypt_symmetric(&frame, &self.response_key, &self.response_salt, &aad)
            }
        }
        .map_err(|e| AppError::Internal(anyhow::anyhow!(e)))?;
        Ok(hex::encode(ciphertext))
    }
}

/// Strictly sanitize numeric billing counters in `usage` so arbitrary upstream
/// subtrees or string values can never leak in plaintext outer envelopes.
fn sanitize_usage_value(usage: &Value) -> Option<Value> {
    let obj = usage.as_object()?;
    let mut out = Map::new();
    for key in [
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "images",
    ] {
        if let Some(n) = obj.get(key).and_then(Value::as_u64) {
            out.insert(key.to_string(), Value::from(n));
        }
    }
    for (details_key, allowed_subkeys) in [
        (
            "prompt_tokens_details",
            &["cached_tokens", "audio_tokens"][..],
        ),
        (
            "completion_tokens_details",
            &[
                "reasoning_tokens",
                "audio_tokens",
                "accepted_prediction_tokens",
                "rejected_prediction_tokens",
            ][..],
        ),
    ] {
        if let Some(details) = obj.get(details_key).and_then(Value::as_object) {
            let mut sub = Map::new();
            for &k in allowed_subkeys {
                if let Some(n) = details.get(k).and_then(Value::as_u64) {
                    sub.insert(k.to_string(), Value::from(n));
                }
            }
            if !sub.is_empty() {
                out.insert(details_key.to_string(), Value::Object(sub));
            }
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(Value::Object(out))
    }
}

/// Extract strictly typed outer plaintext metadata (id, object, created, model,
/// service_tier, numeric usage) from an upstream JSON object.
fn build_outer_metadata(source: &Map<String, Value>, endpoint: Endpoint) -> Map<String, Value> {
    let mut outer = Map::new();
    for key in ["id", "object", "model", "service_tier"] {
        if let Some(s) = source.get(key).and_then(Value::as_str) {
            outer.insert(key.to_string(), Value::String(s.to_string()));
        }
    }
    if let Some(created) = source.get("created").and_then(Value::as_i64) {
        outer.insert("created".to_string(), Value::from(created));
    }
    // Images usage is always computed directly from actual `data.len()` in
    // `encrypt_json_response` so upstream `usage: null` or mismatched counts
    // cannot break billing.
    if !matches!(endpoint, Endpoint::ImagesGenerations) {
        if let Some(usage) = source.get("usage").and_then(sanitize_usage_value) {
            outer.insert("usage".to_string(), usage);
        }
    }
    outer
}

/// Encrypt a non-streaming JSON response into `{ ...typed_outer_meta, "encrypted_response": hex }`.
fn encrypt_json_response(state: &V4ResponseState, value: &mut Value) -> Result<(), AppError> {
    let obj = value
        .as_object_mut()
        .ok_or_else(|| AppError::UpstreamParsed {
            status: axum::http::StatusCode::BAD_GATEWAY,
            message: "Upstream response must be a JSON object".to_string(),
            error_type: "upstream_error".to_string(),
        })?;

    // Endpoint-specific TEE post-processing before sealing.
    match state.endpoint {
        Endpoint::Rerank => {
            if let Some(results) = obj.get_mut("results").and_then(Value::as_array_mut) {
                results.sort_by(|a, b| {
                    let sa = a
                        .get("relevance_score")
                        .and_then(Value::as_f64)
                        .unwrap_or(f64::NEG_INFINITY);
                    let sb = b
                        .get("relevance_score")
                        .and_then(Value::as_f64)
                        .unwrap_or(f64::NEG_INFINITY);
                    sb.total_cmp(&sa)
                });
                if let Some(top_n) = state.rerank_options.top_n {
                    results.truncate(top_n);
                }
                if state.rerank_options.return_documents == Some(false) {
                    for item in results.iter_mut() {
                        if let Some(map) = item.as_object_mut() {
                            map.remove("document");
                        }
                    }
                }
            }
        }
        Endpoint::ImagesGenerations => {
            // Enforce inline `b64_json` output inside the TEE so a renderer
            // cannot silently emit external URLs under E2EE v4.
            let Some(items) = obj.get("data").and_then(Value::as_array) else {
                return Err(AppError::UpstreamParsed {
                    status: axum::http::StatusCode::BAD_GATEWAY,
                    message: "Upstream image response missing data array".to_string(),
                    error_type: "upstream_error".to_string(),
                });
            };
            for item in items {
                let Some(item_obj) = item.as_object() else {
                    return Err(AppError::UpstreamParsed {
                        status: axum::http::StatusCode::BAD_GATEWAY,
                        message: "Upstream image item must be an object".to_string(),
                        error_type: "upstream_error".to_string(),
                    });
                };
                if item_obj.get("url").is_some_and(|v| !v.is_null())
                    || item_obj.get("b64_json").and_then(Value::as_str).is_none()
                {
                    return Err(AppError::UpstreamParsed {
                        status: axum::http::StatusCode::BAD_GATEWAY,
                        message: "Upstream image response did not return b64_json".to_string(),
                        error_type: "upstream_error".to_string(),
                    });
                }
            }
        }
        _ => {}
    }

    let mut outer = build_outer_metadata(obj, state.endpoint);
    if matches!(state.endpoint, Endpoint::ImagesGenerations) {
        let image_count = obj
            .get("data")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0) as u64;
        // Always derive billing count from actual returned items and overwrite
        // any missing/null/mismatched upstream `usage`.
        outer.insert(
            "usage".to_string(),
            serde_json::json!({ "images": image_count }),
        );
    }

    let encrypted_response = state.encrypt_frame(value, FrameKind::Response, 0, true)?;
    outer.insert(
        "encrypted_response".to_string(),
        Value::String(encrypted_response),
    );
    *value = Value::Object(outer);
    Ok(())
}

/// Encrypt one SSE chunk JSON object into `{ ...typed_outer_meta, "encrypted_event": hex }`.
fn encrypt_sse_event(state: &V4ResponseState, value: &mut Value) -> Result<(), AppError> {
    let obj = value
        .as_object_mut()
        .ok_or_else(|| AppError::UpstreamParsed {
            status: axum::http::StatusCode::BAD_GATEWAY,
            message: "Upstream SSE event must be a JSON object".to_string(),
            error_type: "upstream_error".to_string(),
        })?;

    // Some streams only assign an ID after the first event. Omit placeholders
    // from both the authenticated payload and the outer routing metadata.
    if obj
        .get("id")
        .and_then(Value::as_str)
        .is_some_and(|id| id.trim().is_empty())
    {
        obj.remove("id");
    }

    let mut outer = build_outer_metadata(obj, state.endpoint);
    let seq = state.next_chunk_seq.load(Ordering::Relaxed);
    let encrypted_event = state.encrypt_frame(value, FrameKind::StreamEvent, seq, false)?;
    state.next_chunk_seq.store(seq + 1, Ordering::Relaxed);
    outer.insert(
        "encrypted_event".to_string(),
        Value::String(encrypted_event),
    );
    *value = Value::Object(outer);
    Ok(())
}

fn build_terminal_outer_object(
    state: &V4ResponseState,
    meta: &StreamEndMetadata,
    field_name: &str,
    ciphertext: String,
) -> Value {
    let mut obj = Map::new();
    if let Some(id) = meta.id.as_ref().filter(|id| !id.trim().is_empty()) {
        obj.insert("id".to_string(), Value::String(id.clone()));
    }
    obj.insert(
        "object".to_string(),
        Value::String(
            meta.object
                .clone()
                .unwrap_or_else(|| default_stream_object(state.endpoint).to_string()),
        ),
    );
    if let Some(created) = meta.created {
        obj.insert("created".to_string(), Value::from(created));
    }
    if let Some(ref model) = meta.model {
        obj.insert("model".to_string(), Value::String(model.clone()));
    }
    obj.insert(field_name.to_string(), Value::String(ciphertext));
    Value::Object(obj)
}

/// Build the authenticated terminal `encrypted_end` SSE JSON event emitted
/// immediately before `data: [DONE]`, committing to `{"chunk_count": N}`.
fn build_stream_end_frame(
    state: &V4ResponseState,
    meta: &StreamEndMetadata,
) -> Result<Value, AppError> {
    let seq = state.next_chunk_seq.load(Ordering::Relaxed);
    let payload = serde_json::json!({ "chunk_count": seq });
    let encrypted_end = state.encrypt_frame(&payload, FrameKind::StreamEnd, seq, true)?;
    state.next_chunk_seq.store(seq + 1, Ordering::Relaxed);
    Ok(build_terminal_outer_object(
        state,
        meta,
        "encrypted_end",
        encrypted_end,
    ))
}

/// Build an authenticated terminal `encrypted_abort` SSE JSON event emitted on
/// a mid-stream upstream or proxy failure, committing to `chunk_count` and a
/// sanitized error descriptor.
fn build_stream_abort_frame(
    state: &V4ResponseState,
    meta: &StreamEndMetadata,
    status_code: Option<u16>,
    error_type: &str,
) -> Result<Value, AppError> {
    let seq = state.next_chunk_seq.load(Ordering::Relaxed);
    let safe_type = crate::error::safe_upstream_error_type(error_type);
    let payload = serde_json::json!({
        "chunk_count": seq,
        "error": {
            "message": crate::error::E2EE_UPSTREAM_MESSAGE,
            "type": safe_type,
            "code": status_code,
        }
    });
    let encrypted_abort = state.encrypt_frame(&payload, FrameKind::StreamAbort, seq, true)?;
    state.next_chunk_seq.store(seq + 1, Ordering::Relaxed);
    Ok(build_terminal_outer_object(
        state,
        meta,
        "encrypted_abort",
        encrypted_abort,
    ))
}

/// Build the one-shot non-streaming E2EE v4 response transform.
pub fn make_response_transform(
    endpoint: Endpoint,
    ctx: EncryptionContext,
    session: V4Session,
) -> ResponseTransform {
    let state_result = V4ResponseState::new(endpoint, ctx, session);
    Box::new(move |value: &mut Value| {
        let state = state_result?;
        encrypt_json_response(&state, value)
    })
}

/// Build the streaming E2EE v4 chunk transform and paired terminal (`end`/`abort`) transforms.
pub fn make_stream_transforms(
    endpoint: Endpoint,
    ctx: EncryptionContext,
    session: V4Session,
) -> (ChunkTransform, StreamEndTransform) {
    let state = Arc::new(V4ResponseState::new(endpoint, ctx, session));
    let state_chunk = Arc::clone(&state);
    let state_end = Arc::clone(&state);
    let state_abort = Arc::clone(&state);

    let chunk_tx: ChunkTransform = Arc::new(move |value: &mut Value| {
        let st = state_chunk
            .as_ref()
            .as_ref()
            .map_err(|e| AppError::Internal(anyhow::anyhow!("{e}")))?;
        encrypt_sse_event(st, value)
    });

    let end_fn: StreamEndFn = Arc::new(move |meta: &StreamEndMetadata| {
        let st = state_end
            .as_ref()
            .as_ref()
            .map_err(|e| AppError::Internal(anyhow::anyhow!("{e}")))?;
        build_stream_end_frame(st, meta)
    });

    let abort_fn: StreamAbortFn = Arc::new(
        move |meta: &StreamEndMetadata, code: Option<u16>, err_type: &str| {
            let st = state_abort
                .as_ref()
                .as_ref()
                .map_err(|e| AppError::Internal(anyhow::anyhow!("{e}")))?;
            build_stream_abort_frame(st, meta, code, err_type)
        },
    );

    (
        chunk_tx,
        StreamEndTransform {
            end: end_fn,
            abort: abort_fn,
        },
    )
}

/// Client-side helper for encrypting an E2EE v4 request envelope, returning
/// `(encrypted_request_hex, request_shared_secret)`.
#[allow(clippy::too_many_arguments)]
pub fn encrypt_request_envelope_for_client(
    inner_json: &Value,
    endpoint: Endpoint,
    outer_model: &str,
    outer_stream: bool,
    algo: EncryptionAlgo,
    model_pub_key: &[u8],
    client_reply_pub_key: &[u8],
    client_unix_secs: u64,
    request_nonce: [u8; 16],
) -> Result<(String, [u8; 32]), AppError> {
    let inner_bytes = serde_json::to_vec(inner_json).map_err(|e| AppError::Internal(e.into()))?;
    let inner_len = u32::try_from(inner_bytes.len())
        .map_err(|_| AppError::BadRequest("Inner payload too large".to_string()))?;
    let unpadded_len = REQUEST_FRAME_HEADER_LEN + inner_bytes.len();
    let total_len = padded_frame_len(unpadded_len, E2EE_V4_REQUEST_MIN_PAD_BLOCK);
    let mut frame = vec![0u8; total_len];
    frame[0] = REQUEST_FRAME_VERSION;
    frame[1..9].copy_from_slice(&client_unix_secs.to_be_bytes());
    frame[9..25].copy_from_slice(&request_nonce);
    frame[25..29].copy_from_slice(&inner_len.to_be_bytes());
    frame[29..29 + inner_bytes.len()].copy_from_slice(&inner_bytes);

    let ctx = EncryptionContext {
        algo,
        client_pub_key: client_reply_pub_key.to_vec(),
        pq_bundle: None,
        version: 4,
        encrypt_all_fields: true,
    };
    let path = endpoint_path(endpoint)?;
    let aad = build_request_aad(&ctx, path, outer_model, outer_stream)?;

    let (blob, shared_secret) = match algo {
        EncryptionAlgo::Pq(_) => {
            return Err(AppError::BadRequest("PQ requires an HPKE context".into()))
        }
        EncryptionAlgo::Ed25519 => {
            let model_ed: [u8; 32] = model_pub_key
                .try_into()
                .map_err(|_| AppError::BadRequest("Invalid model Ed25519 key".to_string()))?;
            let model_x =
                nacl::ed25519_public_to_x25519(&model_ed).map_err(AppError::BadRequest)?;
            let mut rng = rand::rand_core::UnwrapErr(rand::rngs::SysRng);
            let eph = x25519_dalek::EphemeralSecret::random_from_rng(&mut rng);
            let eph_pub = x25519_dalek::PublicKey::from(&eph);
            let shared = eph.diffie_hellman(&x25519_dalek::PublicKey::from(model_x));
            if !shared.was_contributory() {
                return Err(AppError::BadRequest(
                    "Non-contributory X25519 peer public key".to_string(),
                ));
            }
            let shared_bytes = *shared.as_bytes();
            let hkdf = Hkdf::<Sha256>::new(None, &shared_bytes);
            let mut key = [0u8; 32];
            hkdf.expand(b"ed25519_encryption", &mut key)
                .map_err(|e| AppError::Internal(anyhow::anyhow!("{e}")))?;
            use chacha20poly1305::{
                aead::{Aead, Generate, KeyInit, Payload},
                XChaCha20Poly1305,
            };
            let cipher = XChaCha20Poly1305::new_from_slice(&key)
                .map_err(|e| AppError::Internal(anyhow::anyhow!("{e}")))?;
            let nonce = chacha20poly1305::XNonce::generate();
            let ct = cipher
                .encrypt(
                    &nonce,
                    Payload {
                        msg: &frame,
                        aad: &aad,
                    },
                )
                .map_err(|e| AppError::Internal(anyhow::anyhow!("{e}")))?;
            let mut out = Vec::with_capacity(32 + 24 + ct.len());
            out.extend_from_slice(eph_pub.as_bytes());
            out.extend_from_slice(&nonce);
            out.extend_from_slice(&ct);
            (out, shared_bytes)
        }
        EncryptionAlgo::Ecdsa => {
            use aes_gcm::{
                aead::{Aead, KeyInit, Nonce, Payload},
                Aes256Gcm,
            };
            use k256::elliptic_curve::{sec1::ToSec1Point, Generate};
            let model_pk =
                ecies::parse_client_pubkey(model_pub_key).map_err(AppError::BadRequest)?;
            let eph = k256::ecdh::EphemeralSecret::try_generate_from_rng(&mut rand::rngs::SysRng)
                .map_err(|e| AppError::Internal(anyhow::anyhow!("{e}")))?;
            let eph_pub = eph.public_key().to_sec1_point(false);
            let shared = eph.diffie_hellman(&model_pk);
            let mut shared_bytes = [0u8; 32];
            shared_bytes.copy_from_slice(shared.raw_secret_bytes());
            let hkdf = Hkdf::<Sha256>::new(None, &shared_bytes);
            let mut key = [0u8; 32];
            hkdf.expand(b"ecdsa_encryption", &mut key)
                .map_err(|e| AppError::Internal(anyhow::anyhow!("{e}")))?;
            let cipher = Aes256Gcm::new_from_slice(&key)
                .map_err(|e| AppError::Internal(anyhow::anyhow!("{e}")))?;
            let nonce = Nonce::<Aes256Gcm>::generate();
            let ct = cipher
                .encrypt(
                    &nonce,
                    Payload {
                        msg: &frame,
                        aad: &aad,
                    },
                )
                .map_err(|e| AppError::Internal(anyhow::anyhow!("{e}")))?;
            let pub_bytes = eph_pub.as_bytes();
            let mut out = Vec::with_capacity(pub_bytes.len() + 12 + ct.len());
            out.extend_from_slice(pub_bytes);
            out.extend_from_slice(&nonce);
            out.extend_from_slice(&ct);
            (out, shared_bytes)
        }
    };
    Ok((hex::encode(blob), shared_secret))
}

/// Client-side helper for decrypting an E2EE v4 response frame, returning
/// `(decrypted_json, response_salt)`.
#[allow(clippy::too_many_arguments)]
pub fn decrypt_response_payload_for_client(
    encrypted_hex: &str,
    algo: EncryptionAlgo,
    request_shared_secret: &[u8; 32],
    client_reply_pub_key: &[u8],
    request_nonce: &[u8; 16],
    endpoint: Endpoint,
    outer_stream: bool,
    frame_kind: FrameKind,
    chunk_seq: u64,
    is_final: bool,
) -> Result<(Value, [u8; 16]), AppError> {
    let raw = hex::decode(encrypted_hex)
        .map_err(|_| AppError::BadRequest("Encrypted field is not valid hex".to_string()))?;
    let nonce_len = match algo {
        EncryptionAlgo::Pq(_) => {
            return Err(AppError::BadRequest("PQ requires an HPKE context".into()))
        }
        EncryptionAlgo::Ecdsa => 12,
        EncryptionAlgo::Ed25519 => 24,
    };
    if raw.len() < 16 + nonce_len + 16 {
        return Err(AppError::BadRequest("Decryption failed".to_string()));
    }
    let response_salt: [u8; 16] = raw[..16].try_into().unwrap();
    let ctx = EncryptionContext {
        algo,
        client_pub_key: client_reply_pub_key.to_vec(),
        pq_bundle: None,
        version: 4,
        encrypt_all_fields: true,
    };
    let canonical_key = ctx.canonical_reply_key()?;
    let suite_id = algo_suite_id(ctx.algo);
    let path = endpoint_path(endpoint)?;
    let resp_key = derive_response_key(
        request_shared_secret,
        &response_salt,
        suite_id,
        &canonical_key,
        request_nonce,
    )?;
    let aad = build_response_aad(
        suite_id,
        &canonical_key,
        request_nonce,
        &response_salt,
        path,
        outer_stream,
        frame_kind,
        chunk_seq,
        is_final,
    );
    let frame = match algo {
        EncryptionAlgo::Pq(_) => {
            return Err(AppError::BadRequest("PQ requires an HPKE context".into()))
        }
        EncryptionAlgo::Ed25519 => {
            use chacha20poly1305::{
                aead::{Aead, KeyInit, Payload},
                XChaCha20Poly1305,
            };
            let cipher = XChaCha20Poly1305::new_from_slice(&resp_key)
                .map_err(|e| AppError::Internal(anyhow::anyhow!("{e}")))?;
            let nonce: &chacha20poly1305::XNonce = raw[16..40].try_into().unwrap();
            cipher
                .decrypt(
                    nonce,
                    Payload {
                        msg: &raw[40..],
                        aad: &aad,
                    },
                )
                .map_err(|_| AppError::BadRequest("Decryption failed".to_string()))?
        }
        EncryptionAlgo::Ecdsa => {
            use aes_gcm::{
                aead::{Aead, KeyInit, Nonce, Payload},
                Aes256Gcm,
            };
            let cipher = Aes256Gcm::new_from_slice(&resp_key)
                .map_err(|e| AppError::Internal(anyhow::anyhow!("{e}")))?;
            let nonce: &Nonce<Aes256Gcm> = raw[16..28].try_into().unwrap();
            cipher
                .decrypt(
                    nonce,
                    Payload {
                        msg: &raw[28..],
                        aad: &aad,
                    },
                )
                .map_err(|_| AppError::BadRequest("Decryption failed".to_string()))?
        }
    };
    let inner_bytes = unpad_response_frame_pub(&frame)?;
    let parsed: Value = serde_json::from_slice(inner_bytes)
        .map_err(|_| AppError::BadRequest("Decryption failed".to_string()))?;
    Ok((parsed, response_salt))
}

fn unpad_response_frame_pub(frame: &[u8]) -> Result<&[u8], AppError> {
    if frame.len() < RESPONSE_FRAME_HEADER_LEN {
        return Err(AppError::BadRequest("Decryption failed".to_string()));
    }
    let inner_len = u32::from_be_bytes(frame[..4].try_into().unwrap()) as usize;
    let payload_end = RESPONSE_FRAME_HEADER_LEN
        .checked_add(inner_len)
        .ok_or_else(|| AppError::BadRequest("Decryption failed".to_string()))?;
    let expected_total = padded_frame_len(payload_end, E2EE_V4_RESPONSE_MIN_PAD_BLOCK);
    if frame.len() != expected_total {
        return Err(AppError::BadRequest("Decryption failed".to_string()));
    }
    if frame[payload_end..].iter().any(|&b| b != 0) {
        return Err(AppError::BadRequest("Decryption failed".to_string()));
    }
    Ok(&frame[RESPONSE_FRAME_HEADER_LEN..payload_end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signing::{EcdsaContext, Ed25519Context};
    use serde_json::json;

    #[test]
    fn padme_matches_cross_language_fixture() {
        let raw = include_str!("../tests/fixtures/e2ee-v4.json");
        let fixture: Value = serde_json::from_str(raw).unwrap();
        for case in fixture["padme_cases"].as_array().unwrap() {
            let n = case["input"].as_u64().unwrap() as usize;
            let expected_padme = case["padme"].as_u64().unwrap() as usize;
            let expected_req = case["req_padded"].as_u64().unwrap() as usize;
            let expected_resp = case["resp_padded"].as_u64().unwrap() as usize;
            assert_eq!(padme_len(n), expected_padme, "padme({n})");
            assert_eq!(
                padded_frame_len(n, E2EE_V4_REQUEST_MIN_PAD_BLOCK),
                expected_req,
                "req_padded({n})"
            );
            assert_eq!(
                padded_frame_len(n, E2EE_V4_RESPONSE_MIN_PAD_BLOCK),
                expected_resp,
                "resp_padded({n})"
            );
        }
    }

    #[test]
    fn unpad_rejects_non_zero_and_non_canonical_padding() {
        let inner = br#"{"hello":"world"}"#;
        let mut frame = pad_response_frame(inner).unwrap();
        assert_eq!(unpad_response_frame(&frame).unwrap(), inner);

        // Non-zero pad byte must fail.
        let last = frame.len() - 1;
        frame[last] = 0x01;
        assert!(unpad_response_frame(&frame).is_err());

        // Non-canonical extra zero padding must also fail.
        frame[last] = 0x00;
        frame.extend_from_slice(&[0u8; 64]);
        assert!(unpad_response_frame(&frame).is_err());
    }

    #[test]
    fn replay_cache_reserve_release_and_capacity() {
        let cache = E2eeReplayCache::with_limits(2, 660);
        let key = [0x11u8; 32];
        let n1 = [0x01u8; 16];
        let n2 = [0x02u8; 16];
        let n3 = [0x03u8; 16];

        let g1 = cache.reserve(&key, &n1).unwrap();
        assert!(matches!(
            cache.reserve(&key, &n1),
            Err(AppError::E2eeReplay)
        ));

        // Releasing before commit lets retries succeed.
        g1.release();
        let g1_retry = cache.reserve(&key, &n1).unwrap();
        g1_retry.commit();
        assert!(matches!(
            cache.reserve(&key, &n1),
            Err(AppError::E2eeReplay)
        ));

        // Fill capacity and verify immediate atomic fail-closed Overloaded.
        let g2 = cache.reserve(&key, &n2).unwrap();
        g2.commit();
        assert!(matches!(
            cache.reserve(&key, &n3),
            Err(AppError::Overloaded {
                reason: "e2ee_replay_cache_full",
                ..
            })
        ));
    }

    #[test]
    fn replay_cache_concurrent_capacity_never_evicts_live_entries() {
        let capacity = 32usize;
        let cache = E2eeReplayCache::with_limits(capacity as u64, 660);
        let key = [0x22u8; 32];
        let total = 256usize;
        let accepted = std::sync::Mutex::new(Vec::<[u8; 16]>::new());
        let overloaded = std::sync::atomic::AtomicUsize::new(0);

        std::thread::scope(|s| {
            for t in 0..8 {
                let cache = cache.clone();
                let accepted = &accepted;
                let overloaded = &overloaded;
                s.spawn(move || {
                    for i in 0..(total / 8) {
                        let id = (t * (total / 8) + i) as u128;
                        let nonce = id.to_be_bytes();
                        match cache.reserve(&key, &nonce) {
                            Ok(guard) => {
                                guard.commit();
                                accepted.lock().unwrap().push(nonce);
                            }
                            Err(AppError::Overloaded {
                                reason: "e2ee_replay_cache_full",
                                ..
                            }) => {
                                overloaded.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(other) => panic!("unexpected error: {other:?}"),
                        }
                    }
                });
            }
        });

        let accepted = accepted.into_inner().unwrap();
        assert_eq!(accepted.len(), capacity);
        assert_eq!(overloaded.load(Ordering::Relaxed), total - capacity);
        // Every admitted live nonce must still be rejected as a replay (zero eviction).
        for nonce in accepted {
            assert!(matches!(
                cache.reserve(&key, &nonce),
                Err(AppError::E2eeReplay)
            ));
        }
    }

    #[test]
    fn cross_language_v4_vectors_verify() {
        let raw = include_str!("../tests/fixtures/e2ee-v4.json");
        let fixture: Value = serde_json::from_str(raw).unwrap();

        for suite_name in ["ecdsa", "ed25519"] {
            let suite = &fixture["suites"][suite_name];
            let algo = if suite_name == "ecdsa" {
                EncryptionAlgo::Ecdsa
            } else {
                EncryptionAlgo::Ed25519
            };
            let signing = if suite_name == "ecdsa" {
                let priv_bytes: [u8; 32] =
                    hex::decode(suite["model_private_key_hex"].as_str().unwrap())
                        .unwrap()
                        .try_into()
                        .unwrap();
                SigningPair {
                    ecdsa: EcdsaContext::from_key_bytes(&priv_bytes).unwrap(),
                    ed25519: Ed25519Context::from_key_bytes(&[0x77; 32]).unwrap(),
                }
            } else {
                let seed: [u8; 32] = hex::decode(suite["model_private_key_hex"].as_str().unwrap())
                    .unwrap()
                    .try_into()
                    .unwrap();
                SigningPair {
                    ecdsa: EcdsaContext::from_key_bytes(&[0x77; 32]).unwrap(),
                    ed25519: Ed25519Context::from_key_bytes(&seed).unwrap(),
                }
            };

            let reply_pub_header =
                hex::decode(suite["client_public_key_header_hex"].as_str().unwrap()).unwrap();
            let ctx = EncryptionContext {
                algo,
                client_pub_key: reply_pub_header,
                pq_bundle: None,
                version: 4,
                encrypt_all_fields: true,
            };
            let canonical_key = ctx.canonical_reply_key().unwrap();
            assert_eq!(
                hex::encode(&canonical_key),
                suite["canonical_reply_public_key_hex"].as_str().unwrap()
            );

            let model = suite["model"].as_str().unwrap();
            let endpoint = suite["endpoint_path"].as_str().unwrap();
            let unix_secs = suite["unix_secs"].as_u64().unwrap();
            let expected_nonce: [u8; 16] =
                hex::decode(suite["request_nonce_hex"].as_str().unwrap())
                    .unwrap()
                    .try_into()
                    .unwrap();
            let expected_salt: [u8; 16] = hex::decode(suite["response_salt_hex"].as_str().unwrap())
                .unwrap()
                .try_into()
                .unwrap();

            // 1. Verify non-streaming request decrypt + shared secret + JSON response decrypt.
            let req = &suite["request"];
            assert_eq!(
                hex::encode(build_request_aad(&ctx, endpoint, model, false).unwrap()),
                req["aad_hex"].as_str().unwrap()
            );
            let mut outer = json!({
                "model": model,
                "stream": false,
                "encrypted_request": req["ciphertext_hex"].as_str().unwrap(),
            });
            let cache = E2eeReplayCache::default();
            let session = decrypt_request_envelope_at(
                &mut outer,
                Endpoint::ChatCompletions,
                &ctx,
                &signing,
                None,
                &cache,
                unix_secs,
            )
            .unwrap();
            assert_eq!(outer, req["inner_json"]);
            assert_eq!(session.request_nonce, expected_nonce);
            assert_eq!(
                hex::encode(session.request_shared_secret),
                req["shared_secret_hex"].as_str().unwrap()
            );

            let resp_key = derive_response_key(
                &session.request_shared_secret,
                &expected_salt,
                algo_suite_id(ctx.algo),
                &canonical_key,
                &expected_nonce,
            )
            .unwrap();
            let json_resp = &suite["json_response"];
            assert_eq!(
                hex::encode(resp_key),
                json_resp["response_key_hex"].as_str().unwrap()
            );
            let resp_aad = build_response_aad(
                algo_suite_id(ctx.algo),
                &canonical_key,
                &expected_nonce,
                &expected_salt,
                endpoint,
                false,
                FrameKind::Response,
                0,
                true,
            );
            assert_eq!(
                hex::encode(&resp_aad),
                json_resp["aad_hex"].as_str().unwrap()
            );
            let ct = hex::decode(json_resp["ciphertext_hex"].as_str().unwrap()).unwrap();
            let frame = match algo {
                EncryptionAlgo::Pq(_) => panic!("expected classical test vector"),
                EncryptionAlgo::Ecdsa => {
                    ecies::decrypt_symmetric(&ct, &resp_key, &resp_aad).unwrap()
                }
                EncryptionAlgo::Ed25519 => {
                    nacl_v2::decrypt_symmetric(&ct, &resp_key, &resp_aad).unwrap()
                }
            };
            let decoded: Value =
                serde_json::from_slice(unpad_response_frame(&frame).unwrap()).unwrap();
            assert_eq!(decoded, json_resp["plaintext"]);

            // 2. Verify streaming request + SSE events + end + abort vectors.
            let stream_req = &suite["stream_request"];
            let mut stream_outer = json!({
                "model": model,
                "stream": true,
                "encrypted_request": stream_req["ciphertext_hex"].as_str().unwrap(),
            });
            let cache2 = E2eeReplayCache::default();
            let stream_session = decrypt_request_envelope_at(
                &mut stream_outer,
                Endpoint::ChatCompletions,
                &ctx,
                &signing,
                None,
                &cache2,
                unix_secs,
            )
            .unwrap();
            assert_eq!(stream_outer, stream_req["inner_json"]);
            let sse_resp_key = derive_response_key(
                &stream_session.request_shared_secret,
                &expected_salt,
                algo_suite_id(ctx.algo),
                &canonical_key,
                &expected_nonce,
            )
            .unwrap();
            let sse = &suite["sse"];
            assert_eq!(
                hex::encode(sse_resp_key),
                sse["response_key_hex"].as_str().unwrap()
            );
            for (idx, ev) in sse["events"].as_array().unwrap().iter().enumerate() {
                let aad = build_response_aad(
                    algo_suite_id(ctx.algo),
                    &canonical_key,
                    &expected_nonce,
                    &expected_salt,
                    endpoint,
                    true,
                    FrameKind::StreamEvent,
                    idx as u64,
                    false,
                );
                assert_eq!(hex::encode(&aad), ev["aad_hex"].as_str().unwrap());
                let ev_ct = hex::decode(ev["ciphertext_hex"].as_str().unwrap()).unwrap();
                let ev_frame = match algo {
                    EncryptionAlgo::Pq(_) => panic!("expected classical test vector"),
                    EncryptionAlgo::Ecdsa => {
                        ecies::decrypt_symmetric(&ev_ct, &sse_resp_key, &aad).unwrap()
                    }
                    EncryptionAlgo::Ed25519 => {
                        nacl_v2::decrypt_symmetric(&ev_ct, &sse_resp_key, &aad).unwrap()
                    }
                };
                let ev_json: Value =
                    serde_json::from_slice(unpad_response_frame(&ev_frame).unwrap()).unwrap();
                assert_eq!(ev_json, ev["plaintext"]);
            }
            for (kind, entry) in [
                (FrameKind::StreamEnd, &sse["end"]),
                (FrameKind::StreamAbort, &sse["abort"]),
            ] {
                let seq = entry["chunk_seq"].as_u64().unwrap();
                let aad = build_response_aad(
                    algo_suite_id(ctx.algo),
                    &canonical_key,
                    &expected_nonce,
                    &expected_salt,
                    endpoint,
                    true,
                    kind,
                    seq,
                    true,
                );
                assert_eq!(hex::encode(&aad), entry["aad_hex"].as_str().unwrap());
                let entry_ct = hex::decode(entry["ciphertext_hex"].as_str().unwrap()).unwrap();
                let entry_frame = match algo {
                    EncryptionAlgo::Pq(_) => panic!("expected classical test vector"),
                    EncryptionAlgo::Ecdsa => {
                        ecies::decrypt_symmetric(&entry_ct, &sse_resp_key, &aad).unwrap()
                    }
                    EncryptionAlgo::Ed25519 => {
                        nacl_v2::decrypt_symmetric(&entry_ct, &sse_resp_key, &aad).unwrap()
                    }
                };
                let entry_json: Value =
                    serde_json::from_slice(unpad_response_frame(&entry_frame).unwrap()).unwrap();
                assert_eq!(entry_json, entry["plaintext"]);
            }
        }
    }

    #[test]
    fn non_contributory_x25519_ephemeral_pub_is_rejected() {
        let signing = SigningPair {
            ecdsa: EcdsaContext::from_key_bytes(&[0x78; 32]).unwrap(),
            ed25519: Ed25519Context::from_key_bytes(&[0x78; 32]).unwrap(),
        };
        let x25519_secret = nacl::ed25519_secret_to_x25519(signing.ed25519.secret_bytes());
        let mut bad_blob = vec![0u8; 32 + 24 + 32];
        // First 32 bytes are all-zero (non-contributory X25519 point).
        bad_blob[32] = 1;
        let err = nacl_v2::decrypt_with_aad(&bad_blob, &x25519_secret, b"aad").unwrap_err();
        assert!(err.contains("Non-contributory"));
    }

    #[test]
    fn image_usage_overwrites_null_and_rejects_url_output() {
        let signing = SigningPair {
            ecdsa: EcdsaContext::from_key_bytes(&[0x79; 32]).unwrap(),
            ed25519: Ed25519Context::from_key_bytes(&[0x79; 32]).unwrap(),
        };
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: hex::decode(&signing.ed25519.signing_public_key).unwrap(),
            pq_bundle: None,
            version: 4,
            encrypt_all_fields: true,
        };
        let cache = E2eeReplayCache::default();
        let guard = cache.reserve(&ctx.client_pub_key, &[9u8; 16]).unwrap();
        let session = V4Session {
            request_nonce: [9u8; 16],
            pq_receiver: None,
            endpoint_path: "/v1/images/generations",
            request_shared_secret: [7u8; 32],
            outer_stream: false,
            rerank_options: V4RerankOptions::default(),
            ephemeral_signer: None,
            replay_guard: Arc::new(Mutex::new(Some(guard))),
        };
        let state = V4ResponseState::new(Endpoint::ImagesGenerations, ctx, session).unwrap();

        let mut null_usage = json!({
            "created": 123,
            "usage": null,
            "data": [{"b64_json": "AAAA"}, {"b64_json": "BBBB"}]
        });
        encrypt_json_response(&state, &mut null_usage).unwrap();
        assert_eq!(null_usage["usage"]["images"], 2);
        assert!(null_usage.get("data").is_none());
        assert!(null_usage["encrypted_response"].is_string());

        let mut url_resp = json!({
            "created": 123,
            "data": [{"url": "https://example.com/leaked.png"}]
        });
        assert!(encrypt_json_response(&state, &mut url_resp).is_err());
    }
}
