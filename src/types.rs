use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

/// Cached signature data for a chat completion, stored in the cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedChat {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pq: Option<PqSignature>,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature_ecdsa: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signing_address_ecdsa: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature_ed25519: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signing_address_ed25519: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PqSignature {
    pub signing_algo: String,
    pub signing_address: String,
    pub signature: String,
}

/// Explicit model key mode. The absence of a mode selects the existing KMS contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKeyMode {
    Ephemeral,
}

/// Attestation report returned by GET /v1/attestation/report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttestationReport {
    pub model_name: String,
    pub signing_address: String,
    pub signing_algo: String,
    pub signing_public_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encryption_public_key: Option<String>,
    /// Ephemeral reports use a dedicated quote commitment to the mode, algorithm, key and model.
    /// Default-mode reports omit this field; they never emit `kms`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_mode: Option<ModelKeyMode>,
    pub request_nonce: String,
    pub intel_quote: String,
    pub nvidia_payload: String,
    pub event_log: serde_json::Value,
    pub info: serde_json::Value,
    /// dstack `Attest` output (hex) on CPU TEEs other than Intel TDX, e.g.
    /// AMD SEV-SNP. `intel_quote` is empty and `event_log` is `[]` then; the
    /// attestation carries the platform report and its event log.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dstack_attestation: Option<String>,
    /// SHA-256 hash of the TLS certificate's SPKI, if configured.
    /// For the default key mode, report_data[..32] hashes the address and fingerprint.
    /// Ephemeral reports also bind the mode in that digest.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tls_cert_fingerprint: Option<String>,
}

/// Response for GET /v1/attestation/report (wraps with all_attestations).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttestationResponse {
    #[serde(flatten)]
    pub report: AttestationReport,
    pub all_attestations: Vec<AttestationReport>,
    /// Compose-manager deployment attestation, if available.
    /// Contains the compose-manager's TDX-attested action log (deployment events).
    ///
    /// Stored as `RawValue` so the byte-exact JSON received from compose-manager
    /// is forwarded verbatim, preserving the exact `actions` field serialization
    /// for verifiers that recompute `sha256(actions) == actions_hash`.
    ///
    /// `serde_json::Value` keeps key order (`preserve_order`), but
    /// re-serialization still rewrites whitespace and escapes, so `RawValue`
    /// remains necessary to guard against those divergences and staggered
    /// rollouts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compose_manager_attestation: Option<Box<RawValue>>,
    /// Legacy flat OHTTP key config field kept for backward compatibility.
    /// Mirrors `ohttp_attestation.key_config` when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ohttp_key_config: Option<String>,
    /// OHTTP key attestation payload, if OHTTP is enabled.
    /// Includes key config bytes and an Ed25519 signature over decoded `key_config` bytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ohttp_attestation: Option<OhttpAttestation>,
}

impl AttestationResponse {
    pub fn new(
        report: AttestationReport,
        all_attestations: Vec<AttestationReport>,
        compose_manager_attestation: Option<Box<RawValue>>,
        ohttp_attestation: Option<OhttpAttestation>,
    ) -> Self {
        let ohttp_key_config = ohttp_attestation.as_ref().map(|att| att.key_config.clone());
        Self {
            report,
            all_attestations,
            compose_manager_attestation,
            ohttp_key_config,
            ohttp_attestation,
        }
    }
}

/// Attestation payload for OHTTP key configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OhttpAttestation {
    /// Signing algorithm used for `signature`.
    pub signing_algo: String,
    /// Hex-encoded public key corresponding to the signing key.
    pub signing_key: String,
    /// Hex-encoded OHTTP key configuration bytes (RFC 9458).
    pub key_config: String,
    /// Signature over the decoded `key_config` bytes.
    /// Clients verify this signature against the attested Ed25519 public key.
    pub signature: String,
}

/// Response for GET /v1/signature/{chat_id}.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignatureResponse {
    pub text: String,
    pub signature: String,
    pub signing_address: String,
    pub signing_algo: String,
}
