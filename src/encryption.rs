use std::sync::Arc;

use crate::error::AppError;
use crate::signing::{EphemeralSigner, ReceiptSigner, SigningPair};

#[path = "encryption_v4.rs"]
pub mod v4;

pub use v4::{
    E2eeReplayCache, StreamAbortFn, StreamEndFn, StreamEndMetadata, StreamEndTransform,
    V4RerankOptions, V4Session,
};

/// One-shot transform applied to a full JSON response body.
pub type ResponseTransform = Box<dyn FnOnce(&mut serde_json::Value) -> Result<(), AppError> + Send>;

/// Reusable transform applied to each SSE chunk.
pub type ChunkTransform = Arc<dyn Fn(&mut serde_json::Value) -> Result<(), AppError> + Send + Sync>;

/// Validated encryption state produced after request decryption.
/// Holds the v4 session (`Some` iff `ctx.version == 4`).
#[derive(Debug, Clone)]
pub struct ActiveEncryption {
    pub ctx: EncryptionContext,
    pub v4: Option<V4Session>,
}

impl ActiveEncryption {
    /// True when E2EE v4 is active for this request.
    pub fn is_v4(&self) -> bool {
        self.v4.is_some()
    }

    /// Commit the v4 replay-cache reservation so retries cannot re-execute this nonce.
    pub fn commit_replay(&self) {
        if let Some(ref v4) = self.v4 {
            v4.commit_replay();
        }
    }

    /// Release the v4 replay-cache reservation on a guaranteed pre-execution failure.
    pub fn release_replay(&self) {
        if let Some(ref v4) = self.v4 {
            v4.release_replay();
        }
    }

    /// Derive a per-request TEE-secret cache-isolation seed when v4 is active.
    pub fn v4_cache_isolation_seed(&self) -> Option<[u8; 32]> {
        self.v4.as_ref().map(V4Session::cache_isolation_seed)
    }
}

pub(crate) fn receipt_signer(
    default: &Arc<SigningPair>,
    active: Option<&ActiveEncryption>,
) -> ReceiptSigner {
    let Some(active) = active else {
        return ReceiptSigner::Model(default.clone());
    };
    let Some(session) = active.v4.as_ref() else {
        return ReceiptSigner::Model(default.clone());
    };
    match &session.ephemeral_signer {
        Some(EphemeralSigner::Pq(keys, profile)) => ReceiptSigner::Pq {
            keys: keys.clone(),
            profile: *profile,
            path: session.endpoint_path,
            stream: session.outer_stream,
            request_id: session.request_nonce,
            bundle: hex::encode(active.ctx.pq_bundle.expect("validated PQ session")),
        },
        Some(signer) => ReceiptSigner::Ephemeral(signer.clone()),
        None => ReceiptSigner::Model(default.clone()),
    }
}

// ── Algorithm enum ──────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncryptionAlgo {
    Pq(crate::pq_v4::Profile),
    Ed25519,
    Ecdsa,
}

// ── Encryption context (parsed from request headers) ────────────────

#[derive(Debug, Clone)]
pub struct EncryptionContext {
    pub algo: EncryptionAlgo,
    /// Classical client public key. Empty for PQ requests.
    pub client_pub_key: Vec<u8>,
    pub pq_bundle: Option<[u8; 64]>,
    /// 1 = legacy NaCl box, 2 = HKDF AEAD, 3 = reply-key-bound fields, 4 = whole-body envelope.
    pub version: u8,
    /// Selects extended field encryption in v1/v2 via `X-Encrypt-All-Fields`.
    /// V3/V4 always use the full protected set through `all_fields()`.
    pub encrypt_all_fields: bool,
}

impl EncryptionContext {
    /// True when the extended field set applies: always in v3/v4, opt-in in v1/v2.
    pub(crate) fn all_fields(&self) -> bool {
        self.version >= 3 || self.encrypt_all_fields
    }

    /// Validate the reply key and normalize its protocol encoding.
    fn canonical_reply_key(&self) -> Result<Vec<u8>, AppError> {
        match self.algo {
            EncryptionAlgo::Pq(_) if self.version == 4 => self
                .pq_bundle
                .map(|value| value.to_vec())
                .ok_or_else(|| AppError::BadRequest("Missing PQ bundle identifier".into())),
            EncryptionAlgo::Pq(_) => {
                Err(AppError::BadRequest("Invalid PQ bundle identifier".into()))
            }
            EncryptionAlgo::Ecdsa => {
                use k256::elliptic_curve::sec1::ToSec1Point;
                let key = ecies::parse_client_pubkey(&self.client_pub_key)
                    .map_err(AppError::BadRequest)?;
                Ok(key.to_sec1_point(false).as_bytes().to_vec())
            }
            EncryptionAlgo::Ed25519 => {
                let key: [u8; 32] = self
                    .client_pub_key
                    .as_slice()
                    .try_into()
                    .map_err(|_| AppError::BadRequest("Invalid Ed25519 reply key".into()))?;
                // Validate conversion, but bind the original Ed25519 bytes in AAD.
                nacl::ed25519_public_to_x25519(&key).map_err(AppError::BadRequest)?;
                Ok(key.to_vec())
            }
        }
    }

    /// Request-only AAD. The suite byte also fixes the key's encoding/length.
    fn request_aad(&self, field: &str) -> Result<Vec<u8>, AppError> {
        if self.version != 3 {
            return Ok(Vec::new());
        }
        let mut aad = b"nearai-e2ee-request-v3".to_vec();
        aad.push(match self.algo {
            EncryptionAlgo::Pq(_) => return Err(AppError::BadRequest("PQ requires v4".into())),
            EncryptionAlgo::Ecdsa => 1,
            EncryptionAlgo::Ed25519 => 2,
        });
        aad.extend_from_slice(&self.canonical_reply_key()?);
        aad.push(0);
        aad.extend_from_slice(field.as_bytes());
        Ok(aad)
    }
}

/// Extract encryption context from request headers using the default minimum version (1).
/// Classical profiles use a client key. PQ v4 uses an encapsulated key in the body.
pub fn extract_encryption_context(
    headers: &axum::http::HeaderMap,
) -> Result<Option<EncryptionContext>, AppError> {
    extract_encryption_context_with_min_version(headers, crate::config::DEFAULT_MIN_E2EE_VERSION)
}

fn e2ee_version_label(version: u8) -> &'static str {
    match version {
        1 => "1",
        2 => "2",
        3 => "3",
        4 => "4",
        _ => "other",
    }
}

fn e2ee_algo_label(algo: EncryptionAlgo) -> &'static str {
    match algo {
        EncryptionAlgo::Pq(profile) => profile.name(),
        EncryptionAlgo::Ecdsa => "ecdsa",
        EncryptionAlgo::Ed25519 => "ed25519",
    }
}

/// Parse `X-Encryption-Version` using a single consistent rule across all header combinations.
fn parse_encryption_version_header(
    headers: &axum::http::HeaderMap,
) -> Result<Option<u8>, AppError> {
    let Some(value) = headers.get("x-encryption-version") else {
        return Ok(None);
    };
    let version = value
        .to_str()
        .ok()
        .map(str::trim)
        .and_then(|s| s.parse::<u8>().ok())
        .ok_or_else(|| AppError::BadRequest("Invalid X-Encryption-Version".into()))?;
    if !matches!(version, 1..=4) {
        return Err(AppError::BadRequest(format!(
            "Invalid X-Encryption-Version: {version}. Must be 1, 2, 3 or 4"
        )));
    }
    Ok(Some(version))
}

/// Extract encryption context from request headers and enforce `min_version`.
/// A request must select a single signer and an unambiguous key bundle.
pub fn extract_encryption_context_with_min_version(
    headers: &axum::http::HeaderMap,
    min_version: u8,
) -> Result<Option<EncryptionContext>, AppError> {
    let algo_hdr = headers
        .get("x-signing-algo")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let key_hdr = headers
        .get("x-client-pub-key")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let parsed_version = parse_encryption_version_header(headers)?;

    if headers.get_all("x-signing-algo").iter().count() > 1
        || headers.get_all("x-encryption-version").iter().count() > 1
        || (headers.contains_key("x-gateway-signing-algo")
            && (headers.contains_key("x-signing-algo") || parsed_version.is_some()))
    {
        return Err(AppError::BadRequest("Ambiguous encryption headers".into()));
    }
    if let Some(profile) = algo_hdr.as_deref().and_then(crate::pq_v4::Profile::parse) {
        if parsed_version != Some(4)
            || min_version > 4
            || headers.contains_key("x-client-pub-key")
            || headers.get_all("x-model-pub-key").iter().count() != 1
            || headers.get_all("x-key-mode").iter().count() != 1
            || headers
                .get("x-key-mode")
                .is_none_or(|mode| mode != "ephemeral")
        {
            return Err(AppError::BadRequest("Invalid PQ v4 headers".into()));
        }
        let bundle = headers
            .get("x-model-pub-key")
            .filter(|pin| pin.len() == 130)
            .and_then(|pin| hex::decode(pin.as_bytes()).ok())
            .filter(|pin| pin[0] == profile.suite())
            .and_then(|pin| pin[1..].try_into().ok())
            .ok_or_else(|| AppError::BadRequest("Invalid PQ bundle identifier".into()))?;
        return Ok(Some(EncryptionContext {
            algo: EncryptionAlgo::Pq(profile),
            client_pub_key: Vec::new(),
            pq_bundle: Some(bundle),
            version: 4,
            encrypt_all_fields: true,
        }));
    }

    match (algo_hdr, key_hdr) {
        (None, None) => {
            // Never fall back to plaintext when the caller explicitly asked for E2EE v4.
            if parsed_version == Some(4) {
                return Err(AppError::BadRequest(
                    "X-Signing-Algo and X-Client-Pub-Key headers are required with X-Encryption-Version: 4"
                        .to_string(),
                ));
            }
            Ok(None)
        }
        (Some(_), None) | (None, Some(_)) => Err(AppError::BadRequest(
            "Both X-Signing-Algo and X-Client-Pub-Key headers must be present together".to_string(),
        )),
        (Some(algo_str), Some(key_hex)) => {
            let algo = match algo_str.to_lowercase().as_str() {
                "ed25519" => EncryptionAlgo::Ed25519,
                "ecdsa" => EncryptionAlgo::Ecdsa,
                _ => {
                    return Err(AppError::BadRequest(format!(
                        "Invalid X-Signing-Algo: {algo_str}. Must be 'ecdsa' or 'ed25519'"
                    )));
                }
            };

            let key_bytes = hex::decode(&key_hex).map_err(|_| {
                AppError::BadRequest("X-Client-Pub-Key must be valid hex".to_string())
            })?;

            // Validate key length
            match algo {
                EncryptionAlgo::Pq(_) => {
                    return Err(AppError::BadRequest("Unexpected client key".into()))
                }
                EncryptionAlgo::Ed25519 => {
                    if key_bytes.len() != 32 {
                        return Err(AppError::BadRequest(format!(
                            "Ed25519 client public key must be 32 bytes, got {}",
                            key_bytes.len()
                        )));
                    }
                }
                EncryptionAlgo::Ecdsa => {
                    // Accept 64 bytes (raw) or 65 bytes (with 0x04 prefix)
                    if key_bytes.len() != 64 && key_bytes.len() != 65 {
                        return Err(AppError::BadRequest(format!(
                            "ECDSA client public key must be 64 or 65 bytes, got {}",
                            key_bytes.len()
                        )));
                    }
                }
            }

            let version = parsed_version.unwrap_or(1);

            if version < min_version {
                metrics::counter!(
                    "e2ee_requests_total",
                    "version" => e2ee_version_label(version),
                    "algo" => e2ee_algo_label(algo),
                    "outcome" => "rejected_min_version"
                )
                .increment(1);
                return Err(AppError::BadRequest(format!(
                    "E2EE version {version} is below minimum supported version {min_version}; upgrade to E2EE v{min_version} or higher"
                )));
            }

            let encrypt_all_fields = version >= 3
                || headers
                    .get("x-encrypt-all-fields")
                    .and_then(|v| v.to_str().ok())
                    .is_some_and(|s| s.eq_ignore_ascii_case("true"));

            let mut context = EncryptionContext {
                algo,
                client_pub_key: key_bytes,
                pq_bundle: None,
                version,
                encrypt_all_fields,
            };
            if version >= 3 {
                // Validate/canonicalize before inference, including empty requests.
                context.client_pub_key = context.canonical_reply_key()?;
            } else if algo == EncryptionAlgo::Ed25519 {
                // v1/v2: same Ed25519 point checks before inference; key bytes unchanged.
                context.canonical_reply_key()?;
            }
            metrics::counter!(
                "e2ee_requests_total",
                "version" => e2ee_version_label(version),
                "algo" => e2ee_algo_label(algo),
                "outcome" => "accepted"
            )
            .increment(1);
            Ok(Some(context))
        }
    }
}

// ── Ed25519 / NaCl Box encryption ───────────────────────────────────

mod nacl {
    use crypto_box::{
        aead::{Aead, AeadCore, OsRng},
        ChaChaBox, PublicKey, SalsaBox, SecretKey,
    };

    /// Encrypt bytes using NaCl box (X25519 + XChaCha20-Poly1305).
    /// Wire format: [ephemeral_pubkey(32)][nonce(24)][ciphertext+tag]
    pub fn encrypt(plaintext: &[u8], recipient_pub: &[u8; 32]) -> Result<Vec<u8>, String> {
        let recipient = PublicKey::from(*recipient_pub);
        let ephemeral_secret = SecretKey::generate(&mut OsRng);
        let ephemeral_public = ephemeral_secret.public_key();

        let chacha_box = ChaChaBox::new(&recipient, &ephemeral_secret);
        let nonce = ChaChaBox::generate_nonce(&mut OsRng);
        let ciphertext = chacha_box
            .encrypt(&nonce, plaintext)
            .map_err(|e| format!("NaCl encrypt failed: {e}"))?;

        let mut out = Vec::with_capacity(32 + 24 + ciphertext.len());
        out.extend_from_slice(ephemeral_public.as_bytes());
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&ciphertext);
        Ok(out)
    }

    /// Decrypt bytes using NaCl box.
    /// Tries XChaCha20-Poly1305 first, falls back to XSalsa20-Poly1305 for
    /// backward compatibility with older clients.
    /// Expects wire format: [ephemeral_pubkey(32)][nonce(24)][ciphertext+tag]
    pub fn decrypt(data: &[u8], secret_key_bytes: &[u8; 32]) -> Result<Vec<u8>, String> {
        if data.len() < 32 + 24 + 16 {
            return Err("NaCl ciphertext too short".to_string());
        }

        let ephemeral_pub = PublicKey::from(<[u8; 32]>::try_from(&data[..32]).unwrap());
        #[allow(deprecated)] // generic-array 0.x from_slice deprecation; fixed when deps upgrade
        let nonce = crypto_box::Nonce::from_slice(&data[32..56]);
        let ciphertext = &data[56..];

        let secret = SecretKey::from(*secret_key_bytes);

        // Try ChaCha20 first (documented algorithm)
        let chacha_box = ChaChaBox::new(&ephemeral_pub, &secret);
        if let Ok(plaintext) = chacha_box.decrypt(nonce, ciphertext) {
            return Ok(plaintext);
        }

        // Fall back to Salsa20 for backward compatibility
        let salsa_box = SalsaBox::new(&ephemeral_pub, &secret);
        salsa_box
            .decrypt(nonce, ciphertext)
            .map_err(|e| format!("NaCl decrypt failed: {e}"))
    }

    /// Convert an Ed25519 secret key (32 bytes) to an X25519 secret key.
    /// Ed25519 signing keys are clamped SHA-512 hashes; for NaCl box we need
    /// the X25519 private scalar, which is the first 32 bytes of SHA-512(seed)
    /// with clamping applied.
    pub fn ed25519_secret_to_x25519(ed25519_secret: &[u8; 32]) -> [u8; 32] {
        use sha2::Digest;
        let hash = sha2::Sha512::digest(ed25519_secret);
        let mut scalar = [0u8; 32];
        scalar.copy_from_slice(&hash[..32]);
        // Clamp
        scalar[0] &= 248;
        scalar[31] &= 127;
        scalar[31] |= 64;
        scalar
    }

    /// Convert an Ed25519 public key (32 bytes) to an X25519 public key.
    /// Uses the birational map from Edwards to Montgomery form.
    ///
    /// Rejects bytes that are not a curve point and small-order (weak) points.
    pub fn ed25519_public_to_x25519(ed25519_pub: &[u8; 32]) -> Result<[u8; 32], String> {
        use ed25519_dalek::VerifyingKey;
        let vk = VerifyingKey::from_bytes(ed25519_pub)
            .map_err(|_| "Invalid Ed25519 public key".to_string())?;
        if vk.is_weak() {
            return Err("Invalid Ed25519 public key: small-order point".to_string());
        }
        Ok(vk.to_montgomery().to_bytes())
    }
}

// ── Ed25519 / v2 encryption (X25519 + HKDF-SHA256 + XChaCha20-Poly1305) ──

mod nacl_v2 {
    use chacha20poly1305::{
        aead::{Aead, Generate, KeyInit, Payload},
        XChaCha20Poly1305,
    };
    use hkdf::Hkdf;
    use sha2::Sha256;
    use x25519_dalek::{EphemeralSecret, PublicKey, StaticSecret};

    /// Encrypt bytes using X25519 ECDH + HKDF-SHA256 + XChaCha20-Poly1305.
    /// Wire format: [ephemeral_pubkey(32)][nonce(24)][ciphertext+tag]
    pub fn encrypt(plaintext: &[u8], recipient_pub: &[u8; 32]) -> Result<Vec<u8>, String> {
        encrypt_with_aad(plaintext, recipient_pub, &[])
    }

    pub fn encrypt_with_aad(
        plaintext: &[u8],
        recipient_pub: &[u8; 32],
        aad: &[u8],
    ) -> Result<Vec<u8>, String> {
        let recipient = PublicKey::from(*recipient_pub);
        let mut rng = rand::rand_core::UnwrapErr(rand::rngs::SysRng);
        let ephemeral_secret = EphemeralSecret::random_from_rng(&mut rng);
        let ephemeral_public = PublicKey::from(&ephemeral_secret);

        let shared_secret = ephemeral_secret.diffie_hellman(&recipient);
        if !shared_secret.was_contributory() {
            return Err("Non-contributory X25519 peer public key".to_string());
        }

        let hkdf = Hkdf::<Sha256>::new(None, shared_secret.as_bytes());
        let mut symmetric_key = [0u8; 32];
        hkdf.expand(b"ed25519_encryption", &mut symmetric_key)
            .map_err(|e| format!("HKDF expand failed: {e}"))?;

        let cipher = XChaCha20Poly1305::new_from_slice(&symmetric_key)
            .map_err(|e| format!("XChaCha20Poly1305 key init failed: {e}"))?;
        let nonce = chacha20poly1305::XNonce::generate();
        let ciphertext = cipher
            .encrypt(
                &nonce,
                Payload {
                    msg: plaintext,
                    aad,
                },
            )
            .map_err(|e| format!("XChaCha20Poly1305 encrypt failed: {e}"))?;

        let mut out = Vec::with_capacity(32 + 24 + ciphertext.len());
        out.extend_from_slice(ephemeral_public.as_bytes());
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&ciphertext);
        Ok(out)
    }

    /// Decrypt bytes using X25519 ECDH + HKDF-SHA256 + XChaCha20-Poly1305.
    /// Expects wire format: [ephemeral_pubkey(32)][nonce(24)][ciphertext+tag]
    #[cfg(test)]
    pub fn decrypt(data: &[u8], secret_key_bytes: &[u8; 32]) -> Result<Vec<u8>, String> {
        decrypt_with_aad(data, secret_key_bytes, &[])
    }

    pub fn decrypt_with_aad(
        data: &[u8],
        secret_key_bytes: &[u8; 32],
        aad: &[u8],
    ) -> Result<Vec<u8>, String> {
        decrypt_with_aad_and_shared_secret(data, secret_key_bytes, aad).map(|(pt, _)| pt)
    }

    pub fn decrypt_with_aad_and_shared_secret(
        data: &[u8],
        secret_key_bytes: &[u8; 32],
        aad: &[u8],
    ) -> Result<(Vec<u8>, [u8; 32]), String> {
        if data.len() < 32 + 24 + 16 {
            return Err("Ciphertext too short".to_string());
        }

        let ephemeral_pub = PublicKey::from(<[u8; 32]>::try_from(&data[..32]).unwrap());
        let nonce: &chacha20poly1305::XNonce = data[32..56]
            .try_into()
            .expect("nonce slice is exactly 24 bytes");
        let ciphertext = &data[56..];

        let secret = StaticSecret::from(*secret_key_bytes);
        let shared_secret = secret.diffie_hellman(&ephemeral_pub);
        if !shared_secret.was_contributory() {
            return Err("Non-contributory X25519 peer public key".to_string());
        }
        let shared_bytes = *shared_secret.as_bytes();

        let hkdf = Hkdf::<Sha256>::new(None, &shared_bytes);
        let mut symmetric_key = [0u8; 32];
        hkdf.expand(b"ed25519_encryption", &mut symmetric_key)
            .map_err(|e| format!("HKDF expand failed: {e}"))?;

        let cipher = XChaCha20Poly1305::new_from_slice(&symmetric_key)
            .map_err(|e| format!("XChaCha20Poly1305 key init failed: {e}"))?;
        let plaintext = cipher
            .decrypt(
                nonce,
                Payload {
                    msg: ciphertext,
                    aad,
                },
            )
            .map_err(|e| format!("Decrypt failed: {e}"))?;
        Ok((plaintext, shared_bytes))
    }

    pub fn encrypt_symmetric(
        plaintext: &[u8],
        key: &[u8; 32],
        response_salt: &[u8; 16],
        aad: &[u8],
    ) -> Result<Vec<u8>, String> {
        let cipher = XChaCha20Poly1305::new_from_slice(key)
            .map_err(|e| format!("XChaCha20Poly1305 key init failed: {e}"))?;
        let nonce = chacha20poly1305::XNonce::generate();
        let ciphertext = cipher
            .encrypt(
                &nonce,
                Payload {
                    msg: plaintext,
                    aad,
                },
            )
            .map_err(|e| format!("XChaCha20Poly1305 encrypt failed: {e}"))?;
        let mut out = Vec::with_capacity(16 + 24 + ciphertext.len());
        out.extend_from_slice(response_salt);
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&ciphertext);
        Ok(out)
    }

    #[cfg(test)]
    pub fn decrypt_symmetric(data: &[u8], key: &[u8; 32], aad: &[u8]) -> Result<Vec<u8>, String> {
        if data.len() < 16 + 24 + 16 {
            return Err("Ciphertext too short".to_string());
        }
        let nonce: &chacha20poly1305::XNonce = data[16..40]
            .try_into()
            .expect("nonce slice is exactly 24 bytes");
        let ciphertext = &data[40..];
        let cipher = XChaCha20Poly1305::new_from_slice(key)
            .map_err(|e| format!("XChaCha20Poly1305 key init failed: {e}"))?;
        cipher
            .decrypt(
                nonce,
                Payload {
                    msg: ciphertext,
                    aad,
                },
            )
            .map_err(|e| format!("Decrypt failed: {e}"))
    }
}

// ── ECDSA / ECIES encryption ────────────────────────────────────────

mod ecies {
    use aes_gcm::{
        aead::{Aead, KeyInit, Nonce, Payload},
        Aes256Gcm,
    };
    use hkdf::Hkdf;
    use k256::{
        ecdh::EphemeralSecret,
        elliptic_curve::{sec1::ToSec1Point, Generate},
        PublicKey,
    };
    use sha2::Sha256;

    /// Encrypt bytes using ECIES (secp256k1 ECDH + HKDF-SHA256 + AES-256-GCM).
    /// Wire format: [ephemeral_pubkey_uncompressed(65)][nonce(12)][ciphertext+tag]
    pub fn encrypt(plaintext: &[u8], recipient_pub: &PublicKey) -> Result<Vec<u8>, String> {
        encrypt_with_aad(plaintext, recipient_pub, &[])
    }

    pub fn encrypt_with_aad(
        plaintext: &[u8],
        recipient_pub: &PublicKey,
        aad: &[u8],
    ) -> Result<Vec<u8>, String> {
        let ephemeral_secret = EphemeralSecret::try_generate_from_rng(&mut rand::rngs::SysRng)
            .map_err(|e| format!("Ephemeral key generation failed: {e}"))?;
        let ephemeral_public = ephemeral_secret.public_key().to_sec1_point(false);

        let shared_secret = ephemeral_secret.diffie_hellman(recipient_pub);

        let hkdf = Hkdf::<Sha256>::new(None, shared_secret.raw_secret_bytes());
        let mut aes_key = [0u8; 32];
        hkdf.expand(b"ecdsa_encryption", &mut aes_key)
            .map_err(|e| format!("HKDF expand failed: {e}"))?;

        let cipher =
            Aes256Gcm::new_from_slice(&aes_key).map_err(|e| format!("AES key init failed: {e}"))?;
        let nonce = Nonce::<Aes256Gcm>::generate();
        let ciphertext = cipher
            .encrypt(
                &nonce,
                Payload {
                    msg: plaintext,
                    aad,
                },
            )
            .map_err(|e| format!("AES-GCM encrypt failed: {e}"))?;

        let pub_bytes = ephemeral_public.as_bytes();
        let mut out = Vec::with_capacity(pub_bytes.len() + 12 + ciphertext.len());
        out.extend_from_slice(pub_bytes);
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&ciphertext);
        Ok(out)
    }

    /// Decrypt bytes using ECIES.
    /// Expects wire format: [ephemeral_pubkey_uncompressed(65)][nonce(12)][ciphertext+tag]
    #[cfg(test)]
    pub fn decrypt(data: &[u8], secret_key: &k256::ecdsa::SigningKey) -> Result<Vec<u8>, String> {
        decrypt_with_aad(data, secret_key, &[])
    }

    pub fn decrypt_with_aad(
        data: &[u8],
        secret_key: &k256::ecdsa::SigningKey,
        aad: &[u8],
    ) -> Result<Vec<u8>, String> {
        decrypt_with_aad_and_shared_secret(data, secret_key, aad).map(|(pt, _)| pt)
    }

    pub fn decrypt_with_aad_and_shared_secret(
        data: &[u8],
        secret_key: &k256::ecdsa::SigningKey,
        aad: &[u8],
    ) -> Result<(Vec<u8>, [u8; 32]), String> {
        if data.len() < 65 + 12 + 16 {
            return Err("ECIES ciphertext too short".to_string());
        }

        let ephemeral_pub = PublicKey::from_sec1_bytes(&data[..65])
            .map_err(|e| format!("Invalid ephemeral public key: {e}"))?;
        let nonce: &Nonce<Aes256Gcm> = data[65..77]
            .try_into()
            .expect("nonce slice is exactly 12 bytes");
        let ciphertext = &data[77..];

        // Perform ECDH using the server's secret key
        let shared_secret =
            k256::ecdh::diffie_hellman(secret_key.as_nonzero_scalar(), ephemeral_pub.as_affine());
        let mut shared_bytes = [0u8; 32];
        shared_bytes.copy_from_slice(shared_secret.raw_secret_bytes());

        let hkdf = Hkdf::<Sha256>::new(None, &shared_bytes);
        let mut aes_key = [0u8; 32];
        hkdf.expand(b"ecdsa_encryption", &mut aes_key)
            .map_err(|e| format!("HKDF expand failed: {e}"))?;

        let cipher =
            Aes256Gcm::new_from_slice(&aes_key).map_err(|e| format!("AES key init failed: {e}"))?;
        let plaintext = cipher
            .decrypt(
                nonce,
                Payload {
                    msg: ciphertext,
                    aad,
                },
            )
            .map_err(|e| format!("AES-GCM decrypt failed: {e}"))?;
        Ok((plaintext, shared_bytes))
    }

    pub fn encrypt_symmetric(
        plaintext: &[u8],
        key: &[u8; 32],
        response_salt: &[u8; 16],
        aad: &[u8],
    ) -> Result<Vec<u8>, String> {
        let cipher =
            Aes256Gcm::new_from_slice(key).map_err(|e| format!("AES key init failed: {e}"))?;
        let nonce = Nonce::<Aes256Gcm>::generate();
        let ciphertext = cipher
            .encrypt(
                &nonce,
                Payload {
                    msg: plaintext,
                    aad,
                },
            )
            .map_err(|e| format!("AES-GCM encrypt failed: {e}"))?;
        let mut out = Vec::with_capacity(16 + 12 + ciphertext.len());
        out.extend_from_slice(response_salt);
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&ciphertext);
        Ok(out)
    }

    #[cfg(test)]
    pub fn decrypt_symmetric(data: &[u8], key: &[u8; 32], aad: &[u8]) -> Result<Vec<u8>, String> {
        if data.len() < 16 + 12 + 16 {
            return Err("ECIES ciphertext too short".to_string());
        }
        let nonce: &Nonce<Aes256Gcm> = data[16..28]
            .try_into()
            .expect("nonce slice is exactly 12 bytes");
        let ciphertext = &data[28..];
        let cipher =
            Aes256Gcm::new_from_slice(key).map_err(|e| format!("AES key init failed: {e}"))?;
        cipher
            .decrypt(
                nonce,
                Payload {
                    msg: ciphertext,
                    aad,
                },
            )
            .map_err(|e| format!("AES-GCM decrypt failed: {e}"))
    }

    /// Parse a client public key (64 bytes raw or 65 bytes with 0x04 prefix) into a k256 PublicKey.
    pub fn parse_client_pubkey(bytes: &[u8]) -> Result<PublicKey, String> {
        match bytes.len() {
            65 => PublicKey::from_sec1_bytes(bytes)
                .map_err(|e| format!("Invalid ECDSA public key: {e}")),
            64 => {
                let mut prefixed = vec![0x04];
                prefixed.extend_from_slice(bytes);
                PublicKey::from_sec1_bytes(&prefixed)
                    .map_err(|e| format!("Invalid ECDSA public key: {e}"))
            }
            n => Err(format!("ECDSA public key must be 64 or 65 bytes, got {n}")),
        }
    }
}

// ── High-level encrypt/decrypt string wrappers ──────────────────────

/// Encrypt a plaintext string, returning a hex-encoded ciphertext string.
///
/// Only uses `ctx.client_pub_key` and `ctx.algo`. The `signing` parameter is
/// accepted for API symmetry with `decrypt_string` but is not used for
/// encryption — the recipient's public key (from the client) is sufficient.
pub fn encrypt_string(
    plaintext: &str,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<String, AppError> {
    if plaintext.is_empty() {
        return Ok(String::new());
    }
    let _ = signing;
    let ciphertext = match ctx.algo {
        EncryptionAlgo::Pq(_) => {
            return Err(AppError::BadRequest("PQ requires a v4 envelope".into()))
        }
        EncryptionAlgo::Ed25519 => {
            let client_ed25519: [u8; 32] =
                ctx.client_pub_key.as_slice().try_into().map_err(|_| {
                    AppError::BadRequest(format!(
                        "invalid Ed25519 public key length: expected 32 bytes, got {}",
                        ctx.client_pub_key.len()
                    ))
                })?;
            let client_x25519 =
                nacl::ed25519_public_to_x25519(&client_ed25519).map_err(AppError::BadRequest)?;
            let encrypt_fn = if ctx.version >= 2 {
                nacl_v2::encrypt
            } else {
                nacl::encrypt
            };
            encrypt_fn(plaintext.as_bytes(), &client_x25519)
                .map_err(|e| AppError::Internal(anyhow::anyhow!(e)))?
        }
        EncryptionAlgo::Ecdsa => {
            let client_pk =
                ecies::parse_client_pubkey(&ctx.client_pub_key).map_err(AppError::BadRequest)?;
            ecies::encrypt(plaintext.as_bytes(), &client_pk)
                .map_err(|e| AppError::Internal(anyhow::anyhow!(e)))?
        }
    };
    Ok(hex::encode(ciphertext))
}

/// Decrypt a hex-encoded ciphertext string, returning plaintext.
pub fn decrypt_string(
    hex_ciphertext: &str,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<String, AppError> {
    decrypt_string_for_field(hex_ciphertext, ctx, signing, "")
}

/// Decrypt a request value using its protocol field label.
pub fn decrypt_string_for_field(
    hex_ciphertext: &str,
    ctx: &EncryptionContext,
    signing: &SigningPair,
    field: &str,
) -> Result<String, AppError> {
    if hex_ciphertext.is_empty() {
        return Ok(String::new());
    }
    let data = hex::decode(hex_ciphertext)
        .map_err(|_| AppError::BadRequest("Encrypted field is not valid hex".to_string()))?;

    // Use a generic error message for all decryption failures to avoid
    // leaking oracle information (e.g. distinguishing "too short" from
    // "authentication tag mismatch").
    let aad = ctx.request_aad(field)?;
    let plaintext_bytes = match ctx.algo {
        EncryptionAlgo::Pq(_) => {
            return Err(AppError::BadRequest("PQ requires a v4 envelope".into()))
        }
        EncryptionAlgo::Ed25519 => {
            let x25519_secret = nacl::ed25519_secret_to_x25519(signing.ed25519.secret_bytes());
            let result = if ctx.version >= 2 {
                nacl_v2::decrypt_with_aad(&data, &x25519_secret, &aad)
            } else {
                nacl::decrypt(&data, &x25519_secret)
            };
            result.map_err(|_| AppError::BadRequest("Decryption failed".to_string()))?
        }
        EncryptionAlgo::Ecdsa => {
            ecies::decrypt_with_aad(&data, signing.ecdsa.secret_key(), &aad)
                .map_err(|_| AppError::BadRequest("Decryption failed".to_string()))?
        }
    };

    String::from_utf8(plaintext_bytes)
        .map_err(|_| AppError::BadRequest("Decrypted content is not valid UTF-8".to_string()))
}

// ── Field-level JSON transformers ───────────────────────────────────

/// Endpoint type for determining which fields to encrypt/decrypt.
#[derive(Debug, Clone, Copy)]
pub enum Endpoint {
    ChatCompletions,
    Completions,
    ImagesGenerations,
    ImagesEdits,
    Embeddings,
    AudioTranscriptions,
    Rerank,
    Score,
}

/// Decrypt request fields in-place based on the endpoint type.
pub fn decrypt_request_fields(
    value: &mut serde_json::Value,
    endpoint: Endpoint,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    if ctx.version == 3 && matches!(endpoint, Endpoint::ChatCompletions | Endpoint::Completions) {
        validate_completion_metadata_options(value, ctx.version)?;
    }
    match endpoint {
        Endpoint::ChatCompletions => {
            if let Some(messages) = value.get_mut("messages").and_then(|m| m.as_array_mut()) {
                for msg in messages.iter_mut() {
                    decrypt_chat_message_fields(msg, ctx, signing)?;
                }
            }
            if ctx.all_fields() {
                // tools[].function.name, .description, .parameters (JSON schema)
                decrypt_tools_definitions(value, ctx, signing)?;
                // tool_choice can be a string ("auto"/"none"/"required") or
                // {"type":"function","function":{"name":"..."}}.
                // Only the object form contains a sensitive function name.
                if let Some(tc) = value.get_mut("tool_choice") {
                    if let Some(func) = tc.get_mut("function") {
                        try_decrypt_field(func, "name", "tool_choice.function.name", ctx, signing)?;
                    }
                }
                // Deprecated function_call request param: string ("auto"/"none")
                // or {"name":"..."}.
                if let Some(fc) = value.get_mut("function_call") {
                    if fc.is_object() {
                        try_decrypt_field(fc, "name", "function_call.name", ctx, signing)?;
                    }
                }
            }
        }
        Endpoint::Completions => {
            // prompt can be a string or an array of strings
            decrypt_field_or_array(value, "prompt", ctx, signing)?;
        }
        Endpoint::ImagesGenerations | Endpoint::ImagesEdits => {
            decrypt_field(value, "prompt", "prompt", ctx, signing)?;
        }
        Endpoint::Embeddings => {
            // Input can be an encrypted string or an array of encrypted strings.
            // Legacy versions also pass through token ID arrays.
            decrypt_field_or_array(value, "input", ctx, signing)?;
        }
        Endpoint::AudioTranscriptions => {
            decrypt_field(value, "prompt", "prompt", ctx, signing)?;
        }
        Endpoint::Rerank => {
            decrypt_field(value, "query", "query", ctx, signing)?;
            decrypt_rerank_documents(value, ctx, signing)?;
        }
        Endpoint::Score => {
            decrypt_field(value, "text_1", "text_1", ctx, signing)?;
            decrypt_field(value, "text_2", "text_2", ctx, signing)?;
        }
    }
    Ok(())
}

/// Encrypt response fields in-place based on the endpoint type.
pub fn encrypt_response_fields(
    value: &mut serde_json::Value,
    endpoint: Endpoint,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    if sanitize_encrypted_error(value) {
        return Ok(());
    }
    if ctx.version == 3 && matches!(endpoint, Endpoint::ChatCompletions | Endpoint::Completions) {
        retain_completion_fields(value, endpoint, false);
    }
    match endpoint {
        Endpoint::ChatCompletions => {
            encrypt_chat_response_choices(value, ctx, signing, false)?;
        }
        Endpoint::Completions => {
            if let Some(choices) = value.get_mut("choices").and_then(|c| c.as_array_mut()) {
                for choice in choices.iter_mut() {
                    encrypt_field(choice, "text", ctx, signing)?;
                    encrypt_completion_logprobs(choice, ctx, signing)?;
                }
            }
        }
        Endpoint::ImagesGenerations | Endpoint::ImagesEdits => {
            if let Some(data) = value.get_mut("data").and_then(|d| d.as_array_mut()) {
                for item in data.iter_mut() {
                    encrypt_field(item, "b64_json", ctx, signing)?;
                    encrypt_field(item, "revised_prompt", ctx, signing)?;
                }
            }
        }
        Endpoint::Embeddings => {
            // Encrypt each embedding: serialize float array to JSON, then encrypt
            if let Some(data) = value.get_mut("data").and_then(|d| d.as_array_mut()) {
                for item in data.iter_mut() {
                    if let Some(embedding) = item.get_mut("embedding") {
                        if embedding.is_array() {
                            let json_str = serde_json::to_string(embedding)
                                .map_err(|e| AppError::Internal(e.into()))?;
                            let encrypted = encrypt_string(&json_str, ctx, signing)?;
                            *embedding = serde_json::Value::String(encrypted);
                        }
                    }
                }
            }
        }
        Endpoint::AudioTranscriptions => {
            encrypt_field(value, "text", ctx, signing)?;
        }
        Endpoint::Rerank => {
            if let Some(results) = value.get_mut("results").and_then(|r| r.as_array_mut()) {
                if ctx.version == 3 {
                    results.sort_by(|a, b| {
                        match (a["relevance_score"].as_f64(), b["relevance_score"].as_f64()) {
                            (Some(a), Some(b)) => b.total_cmp(&a),
                            _ => std::cmp::Ordering::Equal,
                        }
                    });
                }
                for result in results.iter_mut() {
                    if ctx.version == 3 {
                        if let Some(score) = result.get_mut("relevance_score") {
                            *score = serde_json::Value::String(encrypt_string(
                                &score.to_string(),
                                ctx,
                                signing,
                            )?);
                        }
                    }
                    if let Some(doc) = result.get_mut("document") {
                        encrypt_field(doc, "text", ctx, signing)?;
                    }
                }
            }
        }
        Endpoint::Score => {
            // Serialize score value to JSON string, then encrypt
            if let Some(score) = value.get_mut("score") {
                let json_str =
                    serde_json::to_string(score).map_err(|e| AppError::Internal(e.into()))?;
                let encrypted = encrypt_string(&json_str, ctx, signing)?;
                *score = serde_json::Value::String(encrypted);
            }
        }
    }
    Ok(())
}

/// Encrypt fields in a streaming SSE chunk, dispatching by endpoint type.
pub fn encrypt_streaming_chunk(
    value: &mut serde_json::Value,
    endpoint: Endpoint,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    if sanitize_encrypted_error(value) {
        return Ok(());
    }
    if ctx.version == 3 && matches!(endpoint, Endpoint::ChatCompletions | Endpoint::Completions) {
        retain_completion_fields(value, endpoint, true);
    }
    match endpoint {
        Endpoint::ChatCompletions => encrypt_chat_response_choices(value, ctx, signing, true),
        Endpoint::Completions => {
            // Completions streams emit choices[*].text (not delta)
            if let Some(choices) = value.get_mut("choices").and_then(|c| c.as_array_mut()) {
                for choice in choices.iter_mut() {
                    encrypt_field(choice, "text", ctx, signing)?;
                    encrypt_completion_logprobs(choice, ctx, signing)?;
                }
            }
            Ok(())
        }
        // These endpoints don't use streaming — no fields to encrypt
        Endpoint::ImagesGenerations
        | Endpoint::ImagesEdits
        | Endpoint::Embeddings
        | Endpoint::AudioTranscriptions
        | Endpoint::Rerank
        | Endpoint::Score => Ok(()),
    }
}

// ── Internal helpers ────────────────────────────────────────────────

/// V3 encrypts text-completion logprobs as a whole, including token strings used as JSON keys.
fn encrypt_completion_logprobs(
    choice: &mut serde_json::Value,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    if ctx.version == 3 {
        if let Some(logprobs) = choice.get_mut("logprobs").filter(|v| !v.is_null()) {
            *logprobs =
                serde_json::Value::String(encrypt_string(&logprobs.to_string(), ctx, signing)?);
        }
    }
    Ok(())
}

/// These engine options return text or token IDs outside the encrypted fields.
fn validate_completion_metadata_options(
    value: &serde_json::Value,
    version: u8,
) -> Result<(), AppError> {
    for field in ["return_token_ids", "return_prompt_text", "prompt_logprobs"] {
        if let Some(option) = value.get(field).filter(|v| !v.is_null()) {
            // Zero prompt logprobs still includes the prompt's sampled tokens.
            if field == "prompt_logprobs" || option.as_bool() != Some(false) {
                return Err(AppError::BadRequest(format!(
                    "{field} is not supported with X-Encryption-Version: {version}"
                )));
            }
        }
    }
    Ok(())
}

/// Errors are outside the encrypted response field set, including SSE errors.
fn sanitize_encrypted_error(value: &mut serde_json::Value) -> bool {
    let error = if let Some(error) = value.get("error").filter(|e| !e.is_null()) {
        error
    } else if value.get("object").and_then(|v| v.as_str()) == Some("error") {
        &*value
    } else {
        return false;
    };
    let error_type = crate::error::safe_upstream_error_type(
        error
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("upstream_error"),
    );
    let code = error
        .get("code")
        .and_then(|v| v.as_u64())
        .filter(|c| (400..600).contains(c));
    *value = serde_json::json!({"error": {
        "message": crate::error::E2EE_UPSTREAM_MESSAGE,
        "type": error_type,
        "param": null,
        "code": code,
    }});
    true
}

/// Retain only response fields with an explicit v3 encryption or metadata policy.
fn retain_completion_fields(value: &mut serde_json::Value, endpoint: Endpoint, streaming: bool) {
    fn object(value: &mut serde_json::Value, allowed: &[&str]) {
        if let Some(map) = value.as_object_mut() {
            map.retain(|key, _| allowed.contains(&key.as_str()));
        } else {
            *value = serde_json::Value::Null;
        }
    }
    fn array(value: &mut serde_json::Value, mut retain: impl FnMut(&mut serde_json::Value)) {
        if let Some(items) = value.as_array_mut() {
            for item in items {
                retain(item);
            }
        } else {
            *value = serde_json::Value::Null;
        }
    }
    fn logprob(entry: &mut serde_json::Value) {
        object(entry, &["token", "bytes", "logprob", "top_logprobs"]);
        if let Some(top) = entry.get_mut("top_logprobs") {
            array(top, |entry| object(entry, &["token", "bytes", "logprob"]));
        }
    }
    object(
        value,
        &[
            "id",
            "object",
            "created",
            "model",
            "choices",
            "usage",
            "system_fingerprint",
            "service_tier",
        ],
    );
    if let Some(usage) = value.get_mut("usage") {
        object(
            usage,
            &[
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "reasoning_tokens",
                "prompt_tokens_details",
                "completion_tokens_details",
            ],
        );
        if let Some(details) = usage.get_mut("prompt_tokens_details") {
            object(details, &["cached_tokens", "audio_tokens"]);
        }
        if let Some(details) = usage.get_mut("completion_tokens_details") {
            object(
                details,
                &[
                    "reasoning_tokens",
                    "audio_tokens",
                    "accepted_prediction_tokens",
                    "rejected_prediction_tokens",
                ],
            );
        }
    }
    if let Some(choices) = value.get_mut("choices") {
        array(choices, |choice| {
            let content_key = match endpoint {
                Endpoint::ChatCompletions if streaming => "delta",
                Endpoint::ChatCompletions => "message",
                _ => "text",
            };
            object(
                choice,
                &[
                    "index",
                    content_key,
                    "finish_reason",
                    "logprobs",
                    "nearai_loop_terminated",
                ],
            );
            if matches!(endpoint, Endpoint::ChatCompletions) {
                if let Some(logprobs) = choice.get_mut("logprobs") {
                    object(logprobs, &["content", "refusal"]);
                    for field in ["content", "refusal"] {
                        if let Some(entries) = logprobs.get_mut(field) {
                            array(entries, logprob);
                        }
                    }
                }
            }
            for field in ["message", "delta"] {
                if let Some(message) = choice.get_mut(field) {
                    object(
                        message,
                        &[
                            "role",
                            "content",
                            "reasoning_content",
                            "reasoning",
                            "refusal",
                            "audio",
                            "tool_calls",
                            "function_call",
                            "nearai_tool_result",
                        ],
                    );
                    if let Some(content) = message.get_mut("content").filter(|v| v.is_array()) {
                        array(content, |part| object(part, &["type", "text"]));
                    }
                    if let Some(audio) = message.get_mut("audio") {
                        object(audio, &["id", "expires_at", "data"]);
                    }
                    if let Some(calls) = message.get_mut("tool_calls") {
                        array(calls, |call| {
                            object(call, &["index", "id", "type", "function"]);
                            if let Some(function) = call.get_mut("function") {
                                object(function, &["name", "arguments"]);
                            }
                        });
                    }
                    if let Some(function) = message.get_mut("function_call") {
                        object(function, &["name", "arguments"]);
                    }
                    if let Some(result) = message.get_mut("nearai_tool_result") {
                        object(result, &["tool_call_id", "name", "status", "output"]);
                        if let Some(result) = result.as_object_mut() {
                            if result.get("name").and_then(|v| v.as_str())
                                != Some(crate::agent_loop::WEB_CONTEXT_SEARCH_TOOL_NAME)
                            {
                                result.remove("name");
                            }
                            if !matches!(
                                result.get("status").and_then(|v| v.as_str()),
                                Some("ok" | "timeout" | "error")
                            ) {
                                result.remove("status");
                            }
                        }
                    }
                }
            }
        });
    }
}

/// Decrypt tool/function definitions in the request.
/// `tools[].function.name`, `.description`, and `.parameters` (serialized JSON schema)
/// are user-defined and reveal what capabilities are exposed to the model.
/// Only called with the extended field set active. A non-empty string must
/// decrypt in every version; v3 also requires a string that decrypts to JSON.
fn decrypt_tools_definitions(
    value: &mut serde_json::Value,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    if let Some(tools) = value.get_mut("tools").and_then(|t| t.as_array_mut()) {
        for tool in tools.iter_mut() {
            if let Some(func) = tool.get_mut("function") {
                try_decrypt_field(func, "name", "tools[].function.name", ctx, signing)?;
                try_decrypt_field(
                    func,
                    "description",
                    "tools[].function.description",
                    ctx,
                    signing,
                )?;
                // parameters is a JSON schema object — client encrypts as serialized JSON string
                if let Some(params) = func.get_mut("parameters") {
                    if ctx.version == 3 {
                        if !params.is_null() {
                            let ciphertext = params.as_str().ok_or_else(|| {
                                AppError::BadRequest(
                                    "Encrypted tool parameters must be a string".into(),
                                )
                            })?;
                            let plaintext = decrypt_string_for_field(
                                ciphertext,
                                ctx,
                                signing,
                                "tools[].function.parameters",
                            )?;
                            *params = serde_json::from_str(&plaintext).map_err(|_| {
                                AppError::BadRequest(
                                    "Decrypted tool parameters must be valid JSON".into(),
                                )
                            })?;
                        }
                        continue;
                    }
                    if !params.is_null() {
                        let ciphertext = params.as_str().ok_or_else(|| {
                            AppError::BadRequest(
                                "Encrypted tool parameters must be a string".into(),
                            )
                        })?;
                        if !ciphertext.is_empty() {
                            let decrypted = decrypt_string_for_field(
                                ciphertext,
                                ctx,
                                signing,
                                "tools[].function.parameters",
                            )?;
                            *params = serde_json::from_str(&decrypted).map_err(|_| {
                                AppError::BadRequest(
                                    "Decrypted tool parameters must be valid JSON".into(),
                                )
                            })?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn decrypt_chat_message_fields(
    msg: &mut serde_json::Value,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    // content can be a string (encrypted) or array of content parts.
    // When encrypted, the client sends a single encrypted string; after decryption
    // we try json.loads to restore multimodal content arrays (matching Python proxy).
    if let Some(content) = msg.get_mut("content") {
        if ctx.version == 3 && !content.is_string() && !content.is_null() {
            // The SDK serializes the entire parts array before encryption.
            return Err(AppError::BadRequest(
                "Encrypted content must be a string".into(),
            ));
        }

        if let Some(s) = content.as_str() {
            if !s.is_empty() {
                let decrypted = decrypt_string_for_field(s, ctx, signing, "messages[].content")?;
                // Try to parse as JSON array (multimodal content parts)
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&decrypted) {
                    if parsed.is_array() {
                        *content = parsed;
                    } else {
                        *content = serde_json::Value::String(decrypted);
                    }
                } else {
                    *content = serde_json::Value::String(decrypted);
                }
            }
        }
    }

    decrypt_field(
        msg,
        "reasoning_content",
        "messages[].reasoning_content",
        ctx,
        signing,
    )?;
    decrypt_field(msg, "reasoning", "messages[].reasoning", ctx, signing)?;

    // audio.data
    if let Some(audio) = msg.get_mut("audio") {
        decrypt_field(audio, "data", "messages[].audio.data", ctx, signing)?;
    }

    // Extended fields: always in v3, opt-in in v1/v2. Once selected, a
    // non-empty string must decrypt in every version.
    if ctx.all_fields() {
        try_decrypt_field(msg, "refusal", "messages[].refusal", ctx, signing)?;
        // Top-level name field used in tool/function role messages
        try_decrypt_field(msg, "name", "messages[].name", ctx, signing)?;

        // tool_calls[].function.arguments and .name
        if let Some(tool_calls) = msg.get_mut("tool_calls").and_then(|tc| tc.as_array_mut()) {
            for tc in tool_calls.iter_mut() {
                if let Some(func) = tc.get_mut("function") {
                    try_decrypt_field(
                        func,
                        "arguments",
                        "messages[].tool_calls[].function.arguments",
                        ctx,
                        signing,
                    )?;
                    try_decrypt_field(
                        func,
                        "name",
                        "messages[].tool_calls[].function.name",
                        ctx,
                        signing,
                    )?;
                }
            }
        }

        // deprecated function_call.arguments and .name
        if let Some(fc) = msg.get_mut("function_call") {
            try_decrypt_field(
                fc,
                "arguments",
                "messages[].function_call.arguments",
                ctx,
                signing,
            )?;
            try_decrypt_field(fc, "name", "messages[].function_call.name", ctx, signing)?;
        }
    }

    Ok(())
}

fn encrypt_chat_response_choices(
    value: &mut serde_json::Value,
    ctx: &EncryptionContext,
    signing: &SigningPair,
    is_streaming: bool,
) -> Result<(), AppError> {
    if let Some(choices) = value.get_mut("choices").and_then(|c| c.as_array_mut()) {
        for choice in choices.iter_mut() {
            let msg_key = if is_streaming { "delta" } else { "message" };
            if let Some(msg) = choice.get_mut(msg_key) {
                encrypt_content_field(msg, ctx, signing)?;
                encrypt_field(msg, "reasoning_content", ctx, signing)?;
                encrypt_field(msg, "reasoning", ctx, signing)?;
                if let Some(audio) = msg.get_mut("audio") {
                    encrypt_field(audio, "data", ctx, signing)?;
                }

                // Synthetic agent-loop tool result chunk (streaming only).
                // Emitted by `agent_loop::run_chat_completion` between
                // iterations as `delta.nearai_tool_result.output`. Encrypted
                // unconditionally whenever an encryption context is active —
                // the agent loop is the privacy-critical path, so the search
                // output must travel encrypted whether or not the client set
                // `X-Encrypt-All-Fields`. The field only appears when the
                // client also opted into server-side tool execution by
                // sending `tools: [{"type":"web_context_search"}]`.
                if let Some(tool_result) = msg.get_mut("nearai_tool_result") {
                    encrypt_field(tool_result, "output", ctx, signing)?;
                }

                // Extended fields: always in v3, opt-in in v1/v2.
                if ctx.all_fields() {
                    encrypt_field(msg, "refusal", ctx, signing)?;

                    // tool_calls[].function.arguments and .name
                    if let Some(tool_calls) =
                        msg.get_mut("tool_calls").and_then(|tc| tc.as_array_mut())
                    {
                        for tc in tool_calls.iter_mut() {
                            if let Some(func) = tc.get_mut("function") {
                                encrypt_field(func, "arguments", ctx, signing)?;
                                encrypt_field(func, "name", ctx, signing)?;
                            }
                        }
                    }

                    // deprecated function_call.arguments and .name
                    if let Some(fc) = msg.get_mut("function_call") {
                        encrypt_field(fc, "arguments", ctx, signing)?;
                        encrypt_field(fc, "name", ctx, signing)?;
                    }
                }
            }
            if ctx.all_fields() {
                if let Some(logprobs) = choice.get_mut("logprobs") {
                    encrypt_logprobs_tokens(logprobs, ctx, signing)?;
                }
            }
        }
    }
    Ok(())
}

/// Encrypt token strings and byte arrays inside logprobs (both `content` and `refusal` arrays).
/// Each token entry has a `token` string, an optional `bytes` array (UTF-8 byte values), and
/// optional `top_logprobs[]` entries with the same fields.
fn encrypt_logprobs_tokens(
    logprobs: &mut serde_json::Value,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    for key in &["content", "refusal"] {
        if let Some(entries) = logprobs.get_mut(*key).and_then(|v| v.as_array_mut()) {
            for entry in entries.iter_mut() {
                encrypt_field(entry, "token", ctx, signing)?;
                encrypt_bytes_field(entry, ctx, signing)?;
                if let Some(top) = entry.get_mut("top_logprobs").and_then(|t| t.as_array_mut()) {
                    for top_entry in top.iter_mut() {
                        encrypt_field(top_entry, "token", ctx, signing)?;
                        encrypt_bytes_field(top_entry, ctx, signing)?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Encrypt the `bytes` field (array of integers representing UTF-8 bytes of a token)
/// by serializing to JSON string and encrypting. This prevents reconstructing the token
/// from the plaintext byte array.
fn encrypt_bytes_field(
    obj: &mut serde_json::Value,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    if let Some(bytes_val) = obj.get_mut("bytes") {
        if ctx.version == 3 && !bytes_val.is_array() && !bytes_val.is_null() {
            return Err(AppError::Internal(anyhow::anyhow!(
                "Invalid response logprob bytes"
            )));
        }
        if bytes_val.is_array() {
            let json_str =
                serde_json::to_string(bytes_val).map_err(|e| AppError::Internal(e.into()))?;
            let encrypted = encrypt_string(&json_str, ctx, signing)?;
            *bytes_val = serde_json::Value::String(encrypted);
        }
    }
    Ok(())
}

fn encrypt_content_field(
    msg: &mut serde_json::Value,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    match msg.get_mut("content") {
        Some(serde_json::Value::String(s)) if !s.is_empty() => {
            let encrypted = encrypt_string(s, ctx, signing)?;
            *s = encrypted;
        }
        Some(serde_json::Value::Array(parts)) => {
            for part in parts.iter_mut() {
                encrypt_field(part, "text", ctx, signing)?;
            }
        }
        Some(value) if ctx.version == 3 && !value.is_null() && !value.is_string() => {
            return Err(AppError::Internal(anyhow::anyhow!(
                "Invalid response content"
            )));
        }
        _ => {}
    }
    Ok(())
}

/// Decrypt a single string field on an object, in-place.
fn decrypt_field(
    obj: &mut serde_json::Value,
    field: &str,
    label: &str,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    if let Some(val) = obj.get_mut(field) {
        if ctx.version == 3 && !val.is_string() && !val.is_null() {
            return Err(AppError::BadRequest(format!(
                "Encrypted {field} must be a string"
            )));
        }
        if let Some(s) = val.as_str() {
            if !s.is_empty() {
                let s_owned = s.to_string();
                let decrypted = decrypt_string_for_field(&s_owned, ctx, signing, label)?;
                *val = serde_json::Value::String(decrypted);
            }
        }
    }
    Ok(())
}

/// Decrypt an extended request field in-place. Only called with the extended
/// field set active, so a decryption failure rejects the request in every
/// version instead of forwarding the original value.
fn try_decrypt_field(
    obj: &mut serde_json::Value,
    field: &str,
    label: &str,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    if obj
        .get(field)
        .is_some_and(|value| !value.is_string() && !value.is_null())
    {
        return Err(AppError::BadRequest(format!(
            "Encrypted {field} must be a string"
        )));
    }
    decrypt_field(obj, field, label, ctx, signing)
}

/// Decrypt a field that may be a string or an array of encrypted strings.
/// Handles the completions `prompt` field which can be either form.
fn decrypt_field_or_array(
    obj: &mut serde_json::Value,
    field: &str,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    match obj.get_mut(field) {
        Some(serde_json::Value::String(s)) if !s.is_empty() => {
            let decrypted = decrypt_string_for_field(s, ctx, signing, field)?;
            *s = decrypted;
        }
        Some(serde_json::Value::Array(arr)) => {
            for item in arr.iter_mut() {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        let s_owned = s.to_string();
                        let decrypted = decrypt_string_for_field(&s_owned, ctx, signing, field)?;
                        *item = serde_json::Value::String(decrypted);
                    }
                }
                if ctx.version == 3 && !item.is_string() {
                    return Err(AppError::BadRequest(format!(
                        "Encrypted {field} entries must be strings"
                    )));
                }
                // Legacy token ID arrays pass through.
            }
        }
        _ => {}
    }
    Ok(())
}

/// Decrypt rerank `documents[]` in-place.
/// Each element can be a string (decrypt directly) or an object with a `text` field.
fn decrypt_rerank_documents(
    value: &mut serde_json::Value,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    if let Some(docs) = value.get_mut("documents").and_then(|d| d.as_array_mut()) {
        for doc in docs.iter_mut() {
            match doc {
                serde_json::Value::String(s) if !s.is_empty() => {
                    let decrypted = decrypt_string_for_field(s, ctx, signing, "documents[]")?;
                    *s = decrypted;
                }
                serde_json::Value::Object(_) => {
                    decrypt_field(doc, "text", "documents[].text", ctx, signing)?;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Encrypt a single string field on an object, in-place.
fn encrypt_field(
    obj: &mut serde_json::Value,
    field: &str,
    ctx: &EncryptionContext,
    signing: &SigningPair,
) -> Result<(), AppError> {
    if let Some(val) = obj.get_mut(field) {
        if ctx.version == 3 && !val.is_null() && !val.is_string() {
            return Err(AppError::Internal(anyhow::anyhow!(
                "Invalid protected response field"
            )));
        }
        if let Some(s) = val.as_str() {
            if !s.is_empty() {
                let s_owned = s.to_string();
                let encrypted = encrypt_string(&s_owned, ctx, signing)?;
                *val = serde_json::Value::String(encrypted);
            }
        }
    }
    Ok(())
}

/// Decrypt a request body in-place (dispatching v4 whole-body envelope or v1-v3 field decryption)
/// and return the [`ActiveEncryption`] state needed for response encryption.
pub fn decrypt_request(
    value: &mut serde_json::Value,
    endpoint: Endpoint,
    ctx: EncryptionContext,
    signing: &SigningPair,
    replay_cache: &E2eeReplayCache,
) -> Result<ActiveEncryption, AppError> {
    decrypt_request_with_signer(value, endpoint, ctx, signing, None, replay_cache)
}

pub(crate) fn decrypt_request_with_signer(
    value: &mut serde_json::Value,
    endpoint: Endpoint,
    ctx: EncryptionContext,
    signing: &SigningPair,
    ephemeral: Option<(EphemeralSigner, &str)>,
    replay_cache: &E2eeReplayCache,
) -> Result<ActiveEncryption, AppError> {
    let ephemeral_signer = if let Some((signer, attested_model)) = ephemeral {
        if ctx.version != 4 || ctx.algo != signer.algorithm() {
            return Err(AppError::BadRequest(
                "Ephemeral model keys require a matching E2EE v4 signing algorithm".into(),
            ));
        }
        if value.get("model").and_then(serde_json::Value::as_str) != Some(attested_model) {
            return Err(AppError::BadRequest(
                "Encrypted request model does not match the attested model".into(),
            ));
        }

        Some(signer)
    } else {
        None
    };

    if ctx.version == 4 {
        let session = v4::decrypt_request_envelope_with_signer(
            value,
            endpoint,
            &ctx,
            signing,
            ephemeral_signer,
            replay_cache,
        )?;
        Ok(ActiveEncryption {
            ctx,
            v4: Some(session),
        })
    } else {
        decrypt_request_fields(value, endpoint, &ctx, signing)?;
        Ok(ActiveEncryption { ctx, v4: None })
    }
}

/// Build a response transform closure from a decrypted [`ActiveEncryption`].
pub fn make_active_response_transform(
    endpoint: Endpoint,
    active: ActiveEncryption,
    signing: Arc<SigningPair>,
) -> ResponseTransform {
    if let Some(session) = active.v4 {
        v4::make_response_transform(endpoint, active.ctx, session)
    } else {
        make_response_transform(endpoint, active.ctx, signing)
    }
}

/// Build streaming transforms from a decrypted [`ActiveEncryption`].
/// Returns `(chunk_transform, Some(stream_end_transform))` for v4 and
/// `(chunk_transform, None)` for v1-v3.
pub fn make_active_stream_transforms(
    endpoint: Endpoint,
    active: ActiveEncryption,
    signing: Arc<SigningPair>,
) -> (ChunkTransform, Option<StreamEndTransform>) {
    if let Some(session) = active.v4 {
        let (chunk_tx, end_tx) = v4::make_stream_transforms(endpoint, active.ctx, session);
        (chunk_tx, Some(end_tx))
    } else {
        (make_chunk_transform(endpoint, active.ctx, signing), None)
    }
}

/// Build a response transform closure for `ProxyOpts`.
pub fn make_response_transform(
    endpoint: Endpoint,
    ctx: EncryptionContext,
    signing: Arc<SigningPair>,
) -> ResponseTransform {
    Box::new(move |value: &mut serde_json::Value| {
        encrypt_response_fields(value, endpoint, &ctx, &signing)
    })
}

/// Build a streaming chunk transform closure for `ProxyOpts`.
pub fn make_chunk_transform(
    endpoint: Endpoint,
    ctx: EncryptionContext,
    signing: Arc<SigningPair>,
) -> ChunkTransform {
    Arc::new(move |value: &mut serde_json::Value| {
        encrypt_streaming_chunk(value, endpoint, &ctx, &signing)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signing::{EcdsaContext, Ed25519Context, SigningPair};

    const TEST_ECDSA_KEY: [u8; 32] = [
        0xac, 0x09, 0x74, 0xbe, 0xc3, 0x9a, 0x17, 0xe3, 0x6b, 0xa4, 0xa6, 0xb4, 0xd2, 0x38, 0xff,
        0x94, 0x4b, 0xac, 0xb3, 0x5e, 0x5d, 0xc4, 0xaf, 0x0f, 0x33, 0x47, 0xe5, 0x87, 0x31, 0x79,
        0x67, 0x0f,
    ];

    const TEST_ED25519_KEY: [u8; 32] = [
        0x9d, 0x61, 0xb1, 0x9d, 0xef, 0xfd, 0x5a, 0x60, 0xba, 0x84, 0x4a, 0xf4, 0x92, 0xec, 0x2c,
        0xc4, 0x44, 0x49, 0xc5, 0x69, 0x7b, 0x32, 0x69, 0x19, 0x70, 0x3b, 0xac, 0x03, 0x1c, 0xae,
        0x7f, 0x60,
    ];

    fn test_signing_pair() -> SigningPair {
        let ecdsa = EcdsaContext::from_key_bytes(&TEST_ECDSA_KEY).unwrap();
        let ed25519 = Ed25519Context::from_key_bytes(&TEST_ED25519_KEY).unwrap();
        SigningPair { ecdsa, ed25519 }
    }

    // ── NaCl round-trip tests ───────────────────────────────────────

    #[test]
    fn test_nacl_round_trip() {
        let server_pair = test_signing_pair();
        let server_x25519_secret =
            nacl::ed25519_secret_to_x25519(server_pair.ed25519.secret_bytes());

        // Derive the server's X25519 public key from the secret
        let server_x25519_pub = {
            let sk = crypto_box::SecretKey::from(server_x25519_secret);
            *sk.public_key().as_bytes()
        };

        let plaintext = b"Hello, encrypted world!";
        let encrypted = nacl::encrypt(plaintext, &server_x25519_pub).unwrap();
        let decrypted = nacl::decrypt(&encrypted, &server_x25519_secret).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    #[test]
    fn test_nacl_empty_plaintext() {
        let server_pair = test_signing_pair();
        let server_x25519_secret =
            nacl::ed25519_secret_to_x25519(server_pair.ed25519.secret_bytes());
        let server_x25519_pub = {
            let sk = crypto_box::SecretKey::from(server_x25519_secret);
            *sk.public_key().as_bytes()
        };

        let encrypted = nacl::encrypt(b"", &server_x25519_pub).unwrap();
        let decrypted = nacl::decrypt(&encrypted, &server_x25519_secret).unwrap();
        assert_eq!(decrypted, b"");
    }

    #[test]
    fn test_nacl_large_payload() {
        let server_pair = test_signing_pair();
        let server_x25519_secret =
            nacl::ed25519_secret_to_x25519(server_pair.ed25519.secret_bytes());
        let server_x25519_pub = {
            let sk = crypto_box::SecretKey::from(server_x25519_secret);
            *sk.public_key().as_bytes()
        };

        let plaintext = vec![0x42u8; 100_000];
        let encrypted = nacl::encrypt(&plaintext, &server_x25519_pub).unwrap();
        let decrypted = nacl::decrypt(&encrypted, &server_x25519_secret).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    #[test]
    fn test_nacl_tampered_ciphertext() {
        let server_pair = test_signing_pair();
        let server_x25519_secret =
            nacl::ed25519_secret_to_x25519(server_pair.ed25519.secret_bytes());
        let server_x25519_pub = {
            let sk = crypto_box::SecretKey::from(server_x25519_secret);
            *sk.public_key().as_bytes()
        };

        let mut encrypted = nacl::encrypt(b"secret", &server_x25519_pub).unwrap();
        // Tamper with ciphertext byte
        let last = encrypted.len() - 1;
        encrypted[last] ^= 0xff;
        assert!(nacl::decrypt(&encrypted, &server_x25519_secret).is_err());
    }

    #[test]
    fn test_nacl_too_short() {
        let server_pair = test_signing_pair();
        let server_x25519_secret =
            nacl::ed25519_secret_to_x25519(server_pair.ed25519.secret_bytes());
        assert!(nacl::decrypt(&[0u8; 10], &server_x25519_secret).is_err());
    }

    /// Verify key conversion and decryption are compatible with libsodium/PyNaCl.
    /// Test vector generated by PyNaCl 1.6.2 (libsodium binding).
    #[test]
    fn test_nacl_libsodium_cross_compat() {
        let server_pair = test_signing_pair();
        let server_x25519_secret =
            nacl::ed25519_secret_to_x25519(server_pair.ed25519.secret_bytes());

        // Expected X25519 keys from libsodium's crypto_sign_ed25519_{sk,pk}_to_curve25519
        assert_eq!(
            hex::encode(server_x25519_secret),
            "307c83864f2833cb427a2ef1c00a013cfdff2768d980c0a3a520f006904de94f",
            "X25519 secret key must match libsodium"
        );

        let ed25519_pub_bytes: [u8; 32] = hex::decode(&server_pair.ed25519.signing_public_key)
            .unwrap()
            .try_into()
            .unwrap();
        let server_x25519_pub = nacl::ed25519_public_to_x25519(&ed25519_pub_bytes).unwrap();
        assert_eq!(
            hex::encode(server_x25519_pub),
            "d85e07ec22b0ad881537c2f44d662d1a143cf830c57aca4305d85c7a90f6b62e",
            "X25519 public key must match libsodium"
        );

        // Ciphertext produced by PyNaCl: Box(ephemeral_sk, server_x25519_pk).encrypt(b"cross-compat test")
        // Wire format: [ephemeral_pubkey(32)][nonce(24)][ciphertext+mac]
        let wire = hex::decode(
            "4f3d96155afaa5a7aa4a988fcbd318f973dd3ae41f2a31e91ab768e0774baa75\
             05b5b46e1a991ea89e91c900ae6ea5e7b5a915e30fd4307aa710fd21515eaf95\
             555ccfa2a1a3efcad963fd7bc5bf2ece02e0b17a9fe0f55fba",
        )
        .unwrap();

        let decrypted = nacl::decrypt(&wire, &server_x25519_secret).unwrap();
        assert_eq!(decrypted, b"cross-compat test");
    }

    /// Verify that the primary ChaCha20 path works with known Ed25519 keys.
    #[test]
    fn test_nacl_chacha_round_trip_known_keys() {
        let server_pair = test_signing_pair();
        let server_x25519_secret =
            nacl::ed25519_secret_to_x25519(server_pair.ed25519.secret_bytes());

        let ed25519_pub_bytes: [u8; 32] = hex::decode(&server_pair.ed25519.signing_public_key)
            .unwrap()
            .try_into()
            .unwrap();
        let server_x25519_pub = nacl::ed25519_public_to_x25519(&ed25519_pub_bytes).unwrap();

        let plaintext = b"chacha20 round-trip test";
        let encrypted = nacl::encrypt(plaintext, &server_x25519_pub).unwrap();
        let decrypted = nacl::decrypt(&encrypted, &server_x25519_secret).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    // ── NaCl v2 (HKDF + XChaCha20-Poly1305) tests ────────────────────

    #[test]
    fn test_nacl_v2_decrypts_libsodium_vectors() {
        // Independent libsodium 1.0.18 X25519 + XChaCha20-Poly1305 vectors.
        // Recipient secret = [7; 32], ephemeral secret = [9; 32], nonce = [11; 24].
        // HKDF-SHA256 uses no salt and info "ed25519_encryption" (as on the wire).
        let vectors = [
            (
                b"".as_slice(),
                concat!(
                    "57db4b359f23ae5e146e4e2512056704722506348c150c14753d0c933d04d421",
                    "0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b7f240af16084a632",
                    "afdad6c8f69e56a47fc9be42688dcd5b9b18b5552baae308cb373b3ca7b6e8f6",
                    "c17dad2dac",
                ),
            ),
            (
                b"compatibility-aad".as_slice(),
                concat!(
                    "57db4b359f23ae5e146e4e2512056704722506348c150c14753d0c933d04d421",
                    "0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b7f240af16084a632",
                    "afdad6c8f69e56a47fc9be42688dcd5b9b18b5552b6d90280676c23f131316a2",
                    "751a3ba693",
                ),
            ),
        ];
        for (aad, wire) in vectors {
            let wire = hex::decode(wire).unwrap();
            assert_eq!(
                nacl_v2::decrypt_with_aad(&wire, &[7; 32], aad).unwrap(),
                b"dependency wire compatibility",
            );
            assert!(nacl_v2::decrypt_with_aad(&wire, &[7; 32], b"wrong-aad").is_err());
        }
    }

    #[test]
    fn test_nacl_v2_round_trip() {
        let server_pair = test_signing_pair();
        let server_x25519_secret =
            nacl::ed25519_secret_to_x25519(server_pair.ed25519.secret_bytes());
        let server_x25519_pub = {
            let sk = x25519_dalek::StaticSecret::from(server_x25519_secret);
            *x25519_dalek::PublicKey::from(&sk).as_bytes()
        };

        let plaintext = b"Hello from v2!";
        let encrypted = nacl_v2::encrypt(plaintext, &server_x25519_pub).unwrap();
        let decrypted = nacl_v2::decrypt(&encrypted, &server_x25519_secret).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    #[test]
    fn test_nacl_v2_empty_plaintext() {
        let server_pair = test_signing_pair();
        let server_x25519_secret =
            nacl::ed25519_secret_to_x25519(server_pair.ed25519.secret_bytes());
        let server_x25519_pub = {
            let sk = x25519_dalek::StaticSecret::from(server_x25519_secret);
            *x25519_dalek::PublicKey::from(&sk).as_bytes()
        };

        let encrypted = nacl_v2::encrypt(b"", &server_x25519_pub).unwrap();
        let decrypted = nacl_v2::decrypt(&encrypted, &server_x25519_secret).unwrap();
        assert!(decrypted.is_empty());
    }

    #[test]
    fn test_nacl_v2_tampered_ciphertext() {
        let server_pair = test_signing_pair();
        let server_x25519_secret =
            nacl::ed25519_secret_to_x25519(server_pair.ed25519.secret_bytes());
        let server_x25519_pub = {
            let sk = x25519_dalek::StaticSecret::from(server_x25519_secret);
            *x25519_dalek::PublicKey::from(&sk).as_bytes()
        };

        let mut encrypted = nacl_v2::encrypt(b"secret", &server_x25519_pub).unwrap();
        let last = encrypted.len() - 1;
        encrypted[last] ^= 0xff;
        assert!(nacl_v2::decrypt(&encrypted, &server_x25519_secret).is_err());
    }

    #[test]
    fn test_nacl_v2_too_short() {
        let server_pair = test_signing_pair();
        let server_x25519_secret =
            nacl::ed25519_secret_to_x25519(server_pair.ed25519.secret_bytes());
        assert!(nacl_v2::decrypt(&[0u8; 10], &server_x25519_secret).is_err());
    }

    /// Verify that v1 (NaCl box) and v2 (HKDF) ciphertexts are NOT cross-compatible.
    #[test]
    fn test_nacl_v1_v2_not_cross_compatible() {
        let server_pair = test_signing_pair();
        let server_x25519_secret =
            nacl::ed25519_secret_to_x25519(server_pair.ed25519.secret_bytes());
        let server_x25519_pub = {
            let sk = x25519_dalek::StaticSecret::from(server_x25519_secret);
            *x25519_dalek::PublicKey::from(&sk).as_bytes()
        };

        // v1 ciphertext cannot be decrypted by v2
        let v1_encrypted = nacl::encrypt(b"v1 message", &server_x25519_pub).unwrap();
        assert!(nacl_v2::decrypt(&v1_encrypted, &server_x25519_secret).is_err());

        // v2 ciphertext cannot be decrypted by v1
        let v2_encrypted = nacl_v2::encrypt(b"v2 message", &server_x25519_pub).unwrap();
        assert!(nacl::decrypt(&v2_encrypted, &server_x25519_secret).is_err());
    }

    // ── ECIES round-trip tests ──────────────────────────────────────

    #[test]
    fn test_ecies_decrypts_legacy_ciphertext() {
        let ctx = EcdsaContext::from_key_bytes(&[1; 32]).unwrap();
        // Captured with k256 0.13.4 before the upgrade: uncompressed SEC1 key,
        // HKDF-SHA256 with "ecdsa_encryption", and the AES-256-GCM envelope.
        let encrypted = hex::decode(concat!(
            "04e244e5230103ed32d3385f391c51710dbe34d1e06adc13ab3d881267622c345b0",
            "3619f109da5723ed716367294c8a4e261f9f4332bc421533d1aaf178237a39d60",
            "0f2e1db2524f74e6a0ea4ce3faf46c4c2c957b78722f5897865552863f21d028",
            "b30d7df2f9526329f5db0e99943addad5d18fd60",
        ))
        .unwrap();
        assert_eq!(
            ecies::decrypt(&encrypted, ctx.secret_key()).unwrap(),
            b"legacy encrypted response",
        );
    }

    #[test]
    fn test_ecies_round_trip() {
        let server_pair = test_signing_pair();
        let server_pk = server_pair.ecdsa.secret_key().verifying_key();
        let k256_pub = k256::PublicKey::from(server_pk);

        let plaintext = b"Hello, ECIES!";
        let encrypted = ecies::encrypt(plaintext, &k256_pub).unwrap();
        let decrypted = ecies::decrypt(&encrypted, server_pair.ecdsa.secret_key()).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    #[test]
    fn test_ecies_empty_plaintext() {
        let server_pair = test_signing_pair();
        let server_pk = server_pair.ecdsa.secret_key().verifying_key();
        let k256_pub = k256::PublicKey::from(server_pk);

        let encrypted = ecies::encrypt(b"", &k256_pub).unwrap();
        let decrypted = ecies::decrypt(&encrypted, server_pair.ecdsa.secret_key()).unwrap();
        assert_eq!(decrypted, b"");
    }

    #[test]
    fn test_ecies_large_payload() {
        let server_pair = test_signing_pair();
        let server_pk = server_pair.ecdsa.secret_key().verifying_key();
        let k256_pub = k256::PublicKey::from(server_pk);

        let plaintext = vec![0x42u8; 100_000];
        let encrypted = ecies::encrypt(&plaintext, &k256_pub).unwrap();
        let decrypted = ecies::decrypt(&encrypted, server_pair.ecdsa.secret_key()).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    #[test]
    fn test_ecies_tampered_ciphertext() {
        let server_pair = test_signing_pair();
        let server_pk = server_pair.ecdsa.secret_key().verifying_key();
        let k256_pub = k256::PublicKey::from(server_pk);

        let mut encrypted = ecies::encrypt(b"secret", &k256_pub).unwrap();
        let last = encrypted.len() - 1;
        encrypted[last] ^= 0xff;
        assert!(ecies::decrypt(&encrypted, server_pair.ecdsa.secret_key()).is_err());
    }

    #[test]
    fn test_ecies_too_short() {
        let server_pair = test_signing_pair();
        assert!(ecies::decrypt(&[0u8; 10], server_pair.ecdsa.secret_key()).is_err());
    }

    #[test]
    fn test_ecies_parse_client_pubkey_65_bytes() {
        let server_pair = test_signing_pair();
        let vk = server_pair.ecdsa.secret_key().verifying_key();
        let encoded = vk.to_sec1_point(false);
        let bytes = encoded.as_bytes();
        assert_eq!(bytes.len(), 65);
        assert!(ecies::parse_client_pubkey(bytes).is_ok());
    }

    #[test]
    fn test_ecies_parse_client_pubkey_64_bytes() {
        let server_pair = test_signing_pair();
        let vk = server_pair.ecdsa.secret_key().verifying_key();
        let encoded = vk.to_sec1_point(false);
        let bytes = &encoded.as_bytes()[1..]; // strip 0x04 prefix
        assert_eq!(bytes.len(), 64);
        assert!(ecies::parse_client_pubkey(bytes).is_ok());
    }

    // ── High-level encrypt/decrypt string tests ─────────────────────

    #[test]
    fn test_encrypt_decrypt_string_ed25519() {
        let server_pair = test_signing_pair();

        // Generate a "client" keypair (reuse server key for test simplicity)
        let client_ed25519_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();

        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_ed25519_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let plaintext = "Hello from client!";
        let encrypted = encrypt_string(plaintext, &ctx, &server_pair).unwrap();
        assert!(!encrypted.is_empty());
        assert_ne!(encrypted, plaintext);

        // Decrypt with server key (which is same as client key in this test)
        let decrypted = decrypt_string(&encrypted, &ctx, &server_pair).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    #[test]
    fn test_encrypt_decrypt_string_ecdsa() {
        let server_pair = test_signing_pair();

        // Use server's ECDSA public key as "client" public key
        let vk = server_pair.ecdsa.secret_key().verifying_key();
        let encoded = vk.to_sec1_point(false);
        let client_pub = encoded.as_bytes()[1..].to_vec(); // 64 bytes raw

        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ecdsa,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let plaintext = "Hello from client!";
        let encrypted = encrypt_string(plaintext, &ctx, &server_pair).unwrap();
        assert!(!encrypted.is_empty());

        let decrypted = decrypt_string(&encrypted, &ctx, &server_pair).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    #[test]
    fn test_encrypt_decrypt_empty_string() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let encrypted = encrypt_string("", &ctx, &server_pair).unwrap();
        assert_eq!(encrypted, "");

        let decrypted = decrypt_string("", &ctx, &server_pair).unwrap();
        assert_eq!(decrypted, "");
    }

    #[test]
    fn test_encrypt_decrypt_unicode() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let plaintext = "こんにちは世界 🌍 Привет мир";
        let encrypted = encrypt_string(plaintext, &ctx, &server_pair).unwrap();
        let decrypted = decrypt_string(&encrypted, &ctx, &server_pair).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    // ── Field-level transformer tests ───────────────────────────────

    #[test]
    fn test_decrypt_chat_message_string_content() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        // Encrypt "Hello" to simulate client-encrypted message
        let encrypted_hello = encrypt_string("Hello", &ctx, &server_pair).unwrap();

        let mut request = serde_json::json!({
            "messages": [
                {"role": "user", "content": encrypted_hello}
            ]
        });

        decrypt_request_fields(&mut request, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        assert_eq!(request["messages"][0]["content"], "Hello");
    }

    #[test]
    fn test_decrypt_chat_message_array_content() {
        // When content is an encrypted string that decrypts to a JSON array,
        // it should be restored to the array form (matching Python proxy's json.loads behavior).
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        // Client encrypts a JSON-serialized content array
        let content_array = serde_json::json!([
            {"type": "text", "text": "Hello world"},
            {"type": "image_url", "image_url": {"url": "data:..."}}
        ]);
        let encrypted_content = encrypt_string(
            &serde_json::to_string(&content_array).unwrap(),
            &ctx,
            &server_pair,
        )
        .unwrap();

        let mut request = serde_json::json!({
            "messages": [
                {
                    "role": "user",
                    "content": encrypted_content
                }
            ]
        });

        decrypt_request_fields(&mut request, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        // Content should be restored to the original array
        assert_eq!(request["messages"][0]["content"][0]["text"], "Hello world");
        assert_eq!(request["messages"][0]["content"][1]["type"], "image_url");
    }

    #[test]
    fn test_encrypt_chat_response() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let mut response = serde_json::json!({
            "id": "chatcmpl-123",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Hello!"
                    }
                }
            ]
        });

        encrypt_response_fields(&mut response, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        let encrypted_content = response["choices"][0]["message"]["content"]
            .as_str()
            .unwrap();
        assert_ne!(encrypted_content, "Hello!");
        assert!(!encrypted_content.is_empty());

        // Verify we can decrypt it
        let decrypted = decrypt_string(encrypted_content, &ctx, &server_pair).unwrap();
        assert_eq!(decrypted, "Hello!");
    }

    #[test]
    fn test_encrypt_streaming_chunk() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let mut chunk = serde_json::json!({
            "id": "chatcmpl-123",
            "choices": [
                {
                    "delta": {
                        "content": "Hi"
                    }
                }
            ]
        });

        super::encrypt_streaming_chunk(&mut chunk, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        let encrypted = chunk["choices"][0]["delta"]["content"].as_str().unwrap();
        assert_ne!(encrypted, "Hi");

        let decrypted = decrypt_string(encrypted, &ctx, &server_pair).unwrap();
        assert_eq!(decrypted, "Hi");
    }

    #[test]
    fn test_encrypt_completions_response() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let mut response = serde_json::json!({
            "choices": [
                {"text": "completed text"}
            ]
        });

        encrypt_response_fields(&mut response, Endpoint::Completions, &ctx, &server_pair).unwrap();

        let encrypted = response["choices"][0]["text"].as_str().unwrap();
        let decrypted = decrypt_string(encrypted, &ctx, &server_pair).unwrap();
        assert_eq!(decrypted, "completed text");
    }

    #[test]
    fn test_encrypt_images_response() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let mut response = serde_json::json!({
            "data": [
                {"b64_json": "base64imagedata"}
            ]
        });

        encrypt_response_fields(
            &mut response,
            Endpoint::ImagesGenerations,
            &ctx,
            &server_pair,
        )
        .unwrap();

        let encrypted = response["data"][0]["b64_json"].as_str().unwrap();
        let decrypted = decrypt_string(encrypted, &ctx, &server_pair).unwrap();
        assert_eq!(decrypted, "base64imagedata");
    }

    #[test]
    fn test_encrypt_audio_transcription_response() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let mut response = serde_json::json!({
            "text": "transcribed text"
        });

        encrypt_response_fields(
            &mut response,
            Endpoint::AudioTranscriptions,
            &ctx,
            &server_pair,
        )
        .unwrap();

        let encrypted = response["text"].as_str().unwrap();
        let decrypted = decrypt_string(encrypted, &ctx, &server_pair).unwrap();
        assert_eq!(decrypted, "transcribed text");
    }

    #[test]
    fn test_embeddings_response_encrypted() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let mut response = serde_json::json!({
            "data": [
                {"embedding": [0.1, 0.2, 0.3]}
            ]
        });

        encrypt_response_fields(&mut response, Endpoint::Embeddings, &ctx, &server_pair).unwrap();
        // Embedding should now be an encrypted hex string, not an array
        let encrypted = response["data"][0]["embedding"].as_str().unwrap();
        let decrypted = decrypt_string(encrypted, &ctx, &server_pair).unwrap();
        assert_eq!(decrypted, "[0.1,0.2,0.3]");
    }

    #[test]
    fn test_null_content_not_encrypted() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let mut response = serde_json::json!({
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": null
                    }
                }
            ]
        });

        encrypt_response_fields(&mut response, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();
        assert!(response["choices"][0]["message"]["content"].is_null());
    }

    // ── Header extraction tests ─────────────────────────────────────

    #[test]
    fn test_extract_encryption_context_none() {
        let headers = axum::http::HeaderMap::new();
        assert!(extract_encryption_context(&headers).unwrap().is_none());
    }

    #[test]
    fn test_extract_encryption_context_missing_one_header() {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert("x-signing-algo", "ed25519".parse().unwrap());
        assert!(extract_encryption_context(&headers).is_err());

        let mut headers = axum::http::HeaderMap::new();
        headers.insert("x-client-pub-key", "abcd".parse().unwrap());
        assert!(extract_encryption_context(&headers).is_err());
    }

    #[test]
    fn test_extract_encryption_context_invalid_algo() {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert("x-signing-algo", "rsa".parse().unwrap());
        headers.insert("x-client-pub-key", "aa".repeat(32).parse().unwrap());
        assert!(extract_encryption_context(&headers).is_err());
    }

    #[test]
    fn test_extract_encryption_context_invalid_hex() {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert("x-signing-algo", "ed25519".parse().unwrap());
        headers.insert("x-client-pub-key", "not-hex".parse().unwrap());
        assert!(extract_encryption_context(&headers).is_err());
    }

    #[test]
    fn test_extract_encryption_context_wrong_key_length() {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert("x-signing-algo", "ed25519".parse().unwrap());
        headers.insert("x-client-pub-key", "aabb".parse().unwrap()); // 2 bytes, need 32
        assert!(extract_encryption_context(&headers).is_err());
    }

    #[test]
    fn test_extract_encryption_context_valid_ed25519() {
        let server_pair = test_signing_pair();
        let mut headers = axum::http::HeaderMap::new();
        headers.insert("x-signing-algo", "ed25519".parse().unwrap());
        headers.insert(
            "x-client-pub-key",
            server_pair.ed25519.signing_public_key.parse().unwrap(),
        );
        let ctx = extract_encryption_context(&headers).unwrap().unwrap();
        assert_eq!(ctx.algo, EncryptionAlgo::Ed25519);
        assert_eq!(ctx.client_pub_key.len(), 32);
    }

    // ── Ed25519 client key validation ─────────────────────────────

    /// No header (v1 default) and each explicit version.
    const ED25519_KEY_VERSIONS: [Option<&str>; 4] = [None, Some("1"), Some("2"), Some("3")];

    fn ed25519_key_headers(key: &[u8], version: Option<&str>) -> axum::http::HeaderMap {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert("x-signing-algo", "ed25519".parse().unwrap());
        headers.insert("x-client-pub-key", hex::encode(key).parse().unwrap());
        if let Some(version) = version {
            headers.insert("x-encryption-version", version.parse().unwrap());
        }
        headers
    }

    /// Encodings of small-order points, derived from the curve equation
    /// -x^2 + y^2 = 1 + d*x^2*y^2 (bit 255 is the sign of x).
    fn weak_ed25519_keys() -> Vec<[u8; 32]> {
        // y = 1, x = 0: the identity (order 1), canonical and with the sign bit set.
        let mut identity = [0u8; 32];
        identity[0] = 1;
        let mut identity_signed = identity;
        identity_signed[31] |= 0x80;
        // y = 0, x = ±sqrt(-1): order 4.
        let order4 = [0u8; 32];
        let mut order4_signed = order4;
        order4_signed[31] = 0x80;
        // y = p - 1 = -1, x = 0: order 2.
        let mut order2 = [0xffu8; 32];
        order2[0] = 0xec;
        order2[31] = 0x7f;
        vec![identity, identity_signed, order4, order4_signed, order2]
    }

    /// A 32-byte value that is not the encoding of any curve point.
    fn off_curve_ed25519_key() -> [u8; 32] {
        (2u8..=255)
            .map(|b| {
                let mut key = [0u8; 32];
                key[0] = b;
                key
            })
            .find(|key| ed25519_dalek::VerifyingKey::from_bytes(key).is_err())
            .expect("some small y is not on the curve")
    }

    #[test]
    fn test_weak_ed25519_vectors_are_small_order_points() {
        // Guards the vectors themselves: each must decode, and be weak, so the
        // rejection tests below exercise the small-order check.
        for key in weak_ed25519_keys() {
            let vk = ed25519_dalek::VerifyingKey::from_bytes(&key).unwrap();
            assert!(vk.is_weak(), "{}", hex::encode(key));
        }
    }

    #[test]
    fn test_extract_encryption_context_rejects_weak_ed25519_key_all_versions() {
        for key in weak_ed25519_keys() {
            for version in ED25519_KEY_VERSIONS {
                let result = extract_encryption_context(&ed25519_key_headers(&key, version));
                assert!(
                    matches!(result, Err(AppError::BadRequest(_))),
                    "key={} version={version:?}",
                    hex::encode(key)
                );
            }
        }
    }

    #[test]
    fn test_extract_encryption_context_rejects_off_curve_ed25519_key_all_versions() {
        let key = off_curve_ed25519_key();
        for version in ED25519_KEY_VERSIONS {
            let result = extract_encryption_context(&ed25519_key_headers(&key, version));
            assert!(
                matches!(result, Err(AppError::BadRequest(_))),
                "version={version:?}"
            );
        }
    }

    #[test]
    fn test_ed25519_key_error_does_not_echo_key() {
        let mut keys = weak_ed25519_keys();
        keys.push(off_curve_ed25519_key());
        for key in keys {
            for version in ED25519_KEY_VERSIONS {
                let Err(AppError::BadRequest(message)) =
                    extract_encryption_context(&ed25519_key_headers(&key, version))
                else {
                    panic!("expected BadRequest for version={version:?}");
                };
                assert!(!message.contains(&hex::encode(key)), "{message}");
            }
        }
    }

    #[test]
    fn test_extract_encryption_context_accepts_valid_ed25519_key_all_versions() {
        let server_pair = test_signing_pair();
        let key = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        for (version, expected) in ED25519_KEY_VERSIONS.into_iter().zip([1u8, 1, 2, 3]) {
            let ctx = extract_encryption_context(&ed25519_key_headers(&key, version))
                .unwrap()
                .unwrap();
            assert_eq!(ctx.algo, EncryptionAlgo::Ed25519);
            assert_eq!(ctx.version, expected);
            // Key bytes are kept as sent for every version.
            assert_eq!(ctx.client_pub_key, key, "version={version:?}");
        }
    }

    #[test]
    fn test_valid_ed25519_key_round_trips_v1_v2_after_validation() {
        let server_pair = test_signing_pair();
        let key = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        for version in ["1", "2"] {
            let ctx = extract_encryption_context(&ed25519_key_headers(&key, Some(version)))
                .unwrap()
                .unwrap();
            let encrypted = encrypt_string("still works", &ctx, &server_pair).unwrap();
            let decrypted = decrypt_string(&encrypted, &ctx, &server_pair).unwrap();
            assert_eq!(decrypted, "still works", "version={version}");
        }
    }

    #[test]
    fn test_encrypt_string_rejects_weak_ed25519_key_in_direct_context() {
        // A context built without header extraction still refuses to encrypt
        // to a small-order key.
        let server_pair = test_signing_pair();
        for key in weak_ed25519_keys() {
            for version in 1..=3u8 {
                let ctx = EncryptionContext {
                    algo: EncryptionAlgo::Ed25519,
                    client_pub_key: key.to_vec(),
                    pq_bundle: None,
                    version,
                    encrypt_all_fields: false,
                };
                assert!(
                    matches!(
                        encrypt_string("secret", &ctx, &server_pair),
                        Err(AppError::BadRequest(_))
                    ),
                    "key={} version={version}",
                    hex::encode(key)
                );
            }
        }
    }

    // ── Fix 2: Completions streaming encryption ───────────────────

    #[test]
    fn test_encrypt_streaming_chunk_completions() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let mut chunk = serde_json::json!({
            "id": "cmpl-123",
            "choices": [
                {
                    "text": "hello world"
                }
            ]
        });

        super::encrypt_streaming_chunk(&mut chunk, Endpoint::Completions, &ctx, &server_pair)
            .unwrap();

        let encrypted = chunk["choices"][0]["text"].as_str().unwrap();
        assert_ne!(encrypted, "hello world");

        let decrypted = decrypt_string(encrypted, &ctx, &server_pair).unwrap();
        assert_eq!(decrypted, "hello world");
    }

    // ── Embeddings input decryption ──────────────────────────────────

    #[test]
    fn test_decrypt_embeddings_input_string() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        // Client encrypts the input string directly (matching Python proxy's decrypt_prompt)
        let encrypted = encrypt_string("hello world", &ctx, &server_pair).unwrap();

        let mut request = serde_json::json!({
            "input": encrypted,
            "model": "text-embedding"
        });

        decrypt_request_fields(&mut request, Endpoint::Embeddings, &ctx, &server_pair).unwrap();

        assert_eq!(request["input"], serde_json::json!("hello world"));
    }

    #[test]
    fn test_decrypt_embeddings_input_array() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        // Client encrypts each string element individually (matching Python proxy)
        let enc_hello = encrypt_string("hello", &ctx, &server_pair).unwrap();
        let enc_world = encrypt_string("world", &ctx, &server_pair).unwrap();

        let mut request = serde_json::json!({
            "input": [enc_hello, enc_world],
            "model": "text-embedding"
        });

        decrypt_request_fields(&mut request, Endpoint::Embeddings, &ctx, &server_pair).unwrap();

        assert_eq!(request["input"], serde_json::json!(["hello", "world"]));
    }

    #[test]
    fn test_decrypt_embeddings_input_token_array() {
        // Token ID arrays are not encrypted — they pass through unchanged
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let mut request = serde_json::json!({
            "input": [[1, 2, 3], [4, 5, 6]],
            "model": "text-embedding"
        });

        decrypt_request_fields(&mut request, Endpoint::Embeddings, &ctx, &server_pair).unwrap();

        // Token arrays pass through unchanged
        assert_eq!(request["input"], serde_json::json!([[1, 2, 3], [4, 5, 6]]));
    }

    // ── Decryption error message is generic (#3) ─────────────────────

    #[test]
    fn test_decrypt_error_is_generic() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        // Tampered ciphertext — should fail with generic message
        let bad_hex = hex::encode(vec![0u8; 100]);
        let err = decrypt_string(&bad_hex, &ctx, &server_pair).unwrap_err();
        let err_msg = format!("{err}");
        // Must not contain crypto implementation details like "tag mismatch" or "too short"
        assert!(
            err_msg.contains("Decryption failed"),
            "Error should be generic, got: {err_msg}"
        );
        assert!(
            !err_msg.contains("NaCl") && !err_msg.contains("AES") && !err_msg.contains("tag"),
            "Error should not leak crypto details, got: {err_msg}"
        );
    }

    // Embeddings input type validation removed — now using decrypt_field_or_array
    // which matches Python proxy behavior (decrypt strings, skip non-strings).

    // ── Completions prompt array decryption (#9) ───────────────────

    #[test]
    fn test_decrypt_completions_prompt_string() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let encrypted = encrypt_string("hello", &ctx, &server_pair).unwrap();

        let mut request = serde_json::json!({
            "prompt": encrypted,
            "model": "test"
        });

        decrypt_request_fields(&mut request, Endpoint::Completions, &ctx, &server_pair).unwrap();
        assert_eq!(request["prompt"], "hello");
    }

    #[test]
    fn test_decrypt_completions_prompt_array() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let enc1 = encrypt_string("hello", &ctx, &server_pair).unwrap();
        let enc2 = encrypt_string("world", &ctx, &server_pair).unwrap();

        let mut request = serde_json::json!({
            "prompt": [enc1, enc2],
            "model": "test"
        });

        decrypt_request_fields(&mut request, Endpoint::Completions, &ctx, &server_pair).unwrap();
        assert_eq!(request["prompt"][0], "hello");
        assert_eq!(request["prompt"][1], "world");
    }

    #[test]
    fn test_decrypt_completions_prompt_array_with_tokens() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        // Array with mixed types: encrypted strings and token ID arrays (not encrypted)
        let enc1 = encrypt_string("hello", &ctx, &server_pair).unwrap();

        let mut request = serde_json::json!({
            "prompt": [enc1, [1, 2, 3]],
            "model": "test"
        });

        decrypt_request_fields(&mut request, Endpoint::Completions, &ctx, &server_pair).unwrap();
        assert_eq!(request["prompt"][0], "hello");
        // Token arrays are left unchanged
        assert_eq!(request["prompt"][1], serde_json::json!([1, 2, 3]));
    }

    #[test]
    fn test_extract_encryption_context_valid_ecdsa() {
        let server_pair = test_signing_pair();
        let mut headers = axum::http::HeaderMap::new();
        headers.insert("x-signing-algo", "ecdsa".parse().unwrap());
        headers.insert(
            "x-client-pub-key",
            server_pair.ecdsa.signing_public_key.parse().unwrap(), // 128 hex = 64 bytes
        );
        let ctx = extract_encryption_context(&headers).unwrap().unwrap();
        assert_eq!(ctx.algo, EncryptionAlgo::Ecdsa);
        assert_eq!(ctx.client_pub_key.len(), 64);
    }

    #[test]
    fn test_encrypt_tool_calls_in_response() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: true,
        };

        let mut response = serde_json::json!({
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"location\":\"123 Main St\"}"
                        }
                    }]
                }
            }]
        });

        encrypt_response_fields(&mut response, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        let func = &response["choices"][0]["message"]["tool_calls"][0]["function"];
        let enc_args = func["arguments"].as_str().unwrap();
        let enc_name = func["name"].as_str().unwrap();
        assert_ne!(enc_args, "{\"location\":\"123 Main St\"}");
        assert_ne!(enc_name, "get_weather");
        assert_eq!(
            decrypt_string(enc_args, &ctx, &server_pair).unwrap(),
            "{\"location\":\"123 Main St\"}"
        );
        assert_eq!(
            decrypt_string(enc_name, &ctx, &server_pair).unwrap(),
            "get_weather"
        );
    }

    #[test]
    fn test_encrypt_tool_calls_streaming() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: true,
        };

        let mut chunk = serde_json::json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "function": {
                            "name": "search",
                            "arguments": "{\"q\":"
                        }
                    }]
                }
            }]
        });

        encrypt_streaming_chunk(&mut chunk, Endpoint::ChatCompletions, &ctx, &server_pair).unwrap();

        let func = &chunk["choices"][0]["delta"]["tool_calls"][0]["function"];
        let enc_name = func["name"].as_str().unwrap();
        assert_ne!(enc_name, "search");
        assert_eq!(
            decrypt_string(enc_name, &ctx, &server_pair).unwrap(),
            "search"
        );
    }

    #[test]
    fn test_encrypt_refusal_in_response() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: true,
        };

        let mut response = serde_json::json!({
            "choices": [{
                "message": {
                    "content": null,
                    "refusal": "I cannot help with that request."
                }
            }]
        });

        encrypt_response_fields(&mut response, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        let enc_refusal = response["choices"][0]["message"]["refusal"]
            .as_str()
            .unwrap();
        assert_ne!(enc_refusal, "I cannot help with that request.");
        assert_eq!(
            decrypt_string(enc_refusal, &ctx, &server_pair).unwrap(),
            "I cannot help with that request."
        );
    }

    #[test]
    fn test_encrypt_function_call_deprecated() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: true,
        };

        let mut response = serde_json::json!({
            "choices": [{
                "message": {
                    "content": null,
                    "function_call": {
                        "name": "get_weather",
                        "arguments": "{\"city\":\"NYC\"}"
                    }
                }
            }]
        });

        encrypt_response_fields(&mut response, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        let fc = &response["choices"][0]["message"]["function_call"];
        let enc_args = fc["arguments"].as_str().unwrap();
        assert_ne!(enc_args, "{\"city\":\"NYC\"}");
        assert_eq!(
            decrypt_string(enc_args, &ctx, &server_pair).unwrap(),
            "{\"city\":\"NYC\"}"
        );
    }

    #[test]
    fn test_encrypt_logprobs_tokens() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: true,
        };

        let mut response = serde_json::json!({
            "choices": [{
                "message": {
                    "content": "Hello"
                },
                "logprobs": {
                    "content": [
                        {
                            "token": "Hello",
                            "bytes": [72, 101, 108, 108, 111],
                            "logprob": -0.5,
                            "top_logprobs": [
                                {"token": "Hello", "bytes": [72, 101, 108, 108, 111], "logprob": -0.5},
                                {"token": "Hi", "bytes": [72, 105], "logprob": -1.2}
                            ]
                        }
                    ]
                }
            }]
        });

        encrypt_response_fields(&mut response, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        let logprobs = &response["choices"][0]["logprobs"];
        let enc_token = logprobs["content"][0]["token"].as_str().unwrap();
        assert_ne!(enc_token, "Hello");
        assert_eq!(
            decrypt_string(enc_token, &ctx, &server_pair).unwrap(),
            "Hello"
        );

        // bytes field encrypted (serialized to JSON string)
        let enc_bytes = logprobs["content"][0]["bytes"].as_str().unwrap();
        assert_eq!(
            decrypt_string(enc_bytes, &ctx, &server_pair).unwrap(),
            "[72,101,108,108,111]"
        );

        // top_logprobs tokens and bytes also encrypted
        let enc_top = logprobs["content"][0]["top_logprobs"][1]["token"]
            .as_str()
            .unwrap();
        assert_ne!(enc_top, "Hi");
        assert_eq!(decrypt_string(enc_top, &ctx, &server_pair).unwrap(), "Hi");

        let enc_top_bytes = logprobs["content"][0]["top_logprobs"][1]["bytes"]
            .as_str()
            .unwrap();
        assert_eq!(
            decrypt_string(enc_top_bytes, &ctx, &server_pair).unwrap(),
            "[72,105]"
        );

        // logprob values remain as numbers (not sensitive)
        assert!(logprobs["content"][0]["logprob"].is_f64());
    }

    #[test]
    fn test_decrypt_tool_calls_in_request() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: true,
        };

        let enc_args = encrypt_string("{\"location\":\"home\"}", &ctx, &server_pair).unwrap();
        let enc_name = encrypt_string("get_weather", &ctx, &server_pair).unwrap();

        let mut request = serde_json::json!({
            "messages": [
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": enc_name,
                            "arguments": enc_args
                        }
                    }]
                }
            ]
        });

        decrypt_request_fields(&mut request, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        let func = &request["messages"][0]["tool_calls"][0]["function"];
        assert_eq!(
            func["arguments"].as_str().unwrap(),
            "{\"location\":\"home\"}"
        );
        assert_eq!(func["name"].as_str().unwrap(), "get_weather");
    }

    #[test]
    fn test_decrypt_name_field_in_tool_message() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: true,
        };

        let enc_name = encrypt_string("get_weather", &ctx, &server_pair).unwrap();
        let enc_content = encrypt_string("72°F and sunny", &ctx, &server_pair).unwrap();

        let mut request = serde_json::json!({
            "messages": [
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": enc_name,
                    "content": enc_content
                }
            ]
        });

        decrypt_request_fields(&mut request, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        assert_eq!(
            request["messages"][0]["name"].as_str().unwrap(),
            "get_weather"
        );
        assert_eq!(
            request["messages"][0]["content"].as_str().unwrap(),
            "72°F and sunny"
        );
    }

    #[test]
    fn test_decrypt_tools_definitions() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: true,
        };

        let schema = serde_json::json!({
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"]
        });
        let enc_name = encrypt_string("get_weather", &ctx, &server_pair).unwrap();
        let enc_desc =
            encrypt_string("Get current weather for a location", &ctx, &server_pair).unwrap();
        let enc_params =
            encrypt_string(&serde_json::to_string(&schema).unwrap(), &ctx, &server_pair).unwrap();

        let enc_msg = encrypt_string("What's the weather?", &ctx, &server_pair).unwrap();
        let mut request = serde_json::json!({
            "messages": [{"role": "user", "content": enc_msg}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": enc_name,
                    "description": enc_desc,
                    "parameters": enc_params
                }
            }]
        });

        decrypt_request_fields(&mut request, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        let func = &request["tools"][0]["function"];
        assert_eq!(func["name"].as_str().unwrap(), "get_weather");
        assert_eq!(
            func["description"].as_str().unwrap(),
            "Get current weather for a location"
        );
        // parameters restored to JSON object
        assert_eq!(func["parameters"]["type"].as_str().unwrap(), "object");
        assert_eq!(
            func["parameters"]["required"][0].as_str().unwrap(),
            "location"
        );
    }

    #[test]
    fn test_backward_compat_plaintext_tools_and_tool_calls() {
        // Existing E2EE clients encrypt content but send tools/tool_calls as plaintext.
        // This must NOT fail — plaintext fields should pass through unchanged.
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };

        let enc_content = encrypt_string("What's the weather?", &ctx, &server_pair).unwrap();
        let mut request = serde_json::json!({
            "messages": [
                {"role": "user", "content": enc_content},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"location\":\"NYC\"}"
                        }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "get_weather",
                    "content": enc_content
                }
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}}
                    }
                }
            }]
        });

        // Must not error — plaintext tool_calls and tools pass through
        decrypt_request_fields(&mut request, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        // Encrypted content decrypted
        assert_eq!(
            request["messages"][0]["content"].as_str().unwrap(),
            "What's the weather?"
        );
        // Plaintext tool_calls preserved
        assert_eq!(
            request["messages"][1]["tool_calls"][0]["function"]["name"]
                .as_str()
                .unwrap(),
            "get_weather"
        );
        assert_eq!(
            request["messages"][1]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
            "{\"location\":\"NYC\"}"
        );
        // Plaintext tool name preserved
        assert_eq!(
            request["messages"][2]["name"].as_str().unwrap(),
            "get_weather"
        );
        // Plaintext tools definitions preserved (parameters stays as object)
        assert_eq!(
            request["tools"][0]["function"]["name"].as_str().unwrap(),
            "get_weather"
        );
        assert!(request["tools"][0]["function"]["parameters"].is_object());
    }

    #[test]
    fn test_decrypt_tool_choice_function_name() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: true,
        };

        let enc_name = encrypt_string("get_weather", &ctx, &server_pair).unwrap();
        let enc_content = encrypt_string("What's the weather?", &ctx, &server_pair).unwrap();

        let mut request = serde_json::json!({
            "messages": [{"role": "user", "content": enc_content}],
            "tool_choice": {
                "type": "function",
                "function": {"name": enc_name}
            }
        });

        decrypt_request_fields(&mut request, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        assert_eq!(
            request["tool_choice"]["function"]["name"].as_str().unwrap(),
            "get_weather"
        );
        // type field preserved
        assert_eq!(request["tool_choice"]["type"].as_str().unwrap(), "function");
    }

    #[test]
    fn test_tool_choice_string_passthrough() {
        // tool_choice: "auto" / "none" / "required" should pass through unchanged
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: true,
        };

        let enc_content = encrypt_string("hello", &ctx, &server_pair).unwrap();

        let mut request = serde_json::json!({
            "messages": [{"role": "user", "content": enc_content}],
            "tool_choice": "required"
        });

        decrypt_request_fields(&mut request, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        assert_eq!(request["tool_choice"].as_str().unwrap(), "required");
    }

    #[test]
    fn test_decrypt_function_call_request_param() {
        // Deprecated function_call request parameter: {"name": "..."}
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: true,
        };

        let enc_name = encrypt_string("get_weather", &ctx, &server_pair).unwrap();
        let enc_content = encrypt_string("What's the weather?", &ctx, &server_pair).unwrap();

        let mut request = serde_json::json!({
            "messages": [{"role": "user", "content": enc_content}],
            "function_call": {"name": enc_name}
        });

        decrypt_request_fields(&mut request, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        assert_eq!(
            request["function_call"]["name"].as_str().unwrap(),
            "get_weather"
        );
    }

    #[test]
    fn test_function_call_string_passthrough() {
        // function_call: "auto" / "none" should pass through unchanged
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        let ctx = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: client_pub,
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: true,
        };

        let enc_content = encrypt_string("hello", &ctx, &server_pair).unwrap();

        let mut request = serde_json::json!({
            "messages": [{"role": "user", "content": enc_content}],
            "function_call": "auto"
        });

        decrypt_request_fields(&mut request, Endpoint::ChatCompletions, &ctx, &server_pair)
            .unwrap();

        assert_eq!(request["function_call"].as_str().unwrap(), "auto");
    }

    /// Every extended request field in v1/v2 all-field mode, with a valid
    /// ciphertext for each. Synthetic values only.
    fn legacy_all_fields_request(ctx: &EncryptionContext, pair: &SigningPair) -> serde_json::Value {
        let seal = |plain: &str| encrypt_string(plain, ctx, pair).unwrap();
        serde_json::json!({
            "messages": [{
                "role": "assistant",
                "content": seal("synthetic content"),
                "name": seal("synthetic-name"),
                "refusal": seal("synthetic refusal"),
                "tool_calls": [{"id": "c1", "type": "function", "function": {
                    "name": seal("synthetic_tool"), "arguments": seal("{\"k\":1}")
                }}],
                "function_call": {"name": seal("synthetic_legacy"), "arguments": seal("{}")}
            }],
            "tools": [{"type": "function", "function": {
                "name": seal("synthetic_tool"),
                "description": seal("synthetic description"),
                "parameters": seal("{\"type\":\"object\"}")
            }}],
            "tool_choice": {"type": "function", "function": {"name": seal("synthetic_tool")}},
            "function_call": {"name": seal("synthetic_legacy")}
        })
    }

    const LEGACY_EXTENDED_FIELDS: [&str; 11] = [
        "/messages/0/name",
        "/messages/0/refusal",
        "/messages/0/tool_calls/0/function/name",
        "/messages/0/tool_calls/0/function/arguments",
        "/messages/0/function_call/name",
        "/messages/0/function_call/arguments",
        "/tools/0/function/name",
        "/tools/0/function/description",
        "/tools/0/function/parameters",
        "/tool_choice/function/name",
        "/function_call/name",
    ];

    #[test]
    fn test_legacy_all_fields_rejects_undecryptable_extended_fields() {
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        for version in [1u8, 2] {
            let ctx = EncryptionContext {
                algo: EncryptionAlgo::Ed25519,
                client_pub_key: client_pub.clone(),
                pq_bundle: None,
                version,
                encrypt_all_fields: true,
            };
            let original = legacy_all_fields_request(&ctx, &server_pair);

            // Control: valid ciphertexts decrypt in place.
            let mut ok = original.clone();
            decrypt_request_fields(&mut ok, Endpoint::ChatCompletions, &ctx, &server_pair).unwrap();
            assert_eq!(
                ok["messages"][0]["tool_calls"][0]["function"]["arguments"],
                "{\"k\":1}"
            );
            assert_eq!(
                ok["tools"][0]["function"]["parameters"],
                serde_json::json!({"type": "object"})
            );

            // A ciphertext for the other protocol version does not decrypt either.
            let other_version = EncryptionContext {
                version: if version == 1 { 2 } else { 1 },
                ..ctx.clone()
            };
            let wrong_version =
                encrypt_string("synthetic other", &other_version, &server_pair).unwrap();
            let mut tampered = encrypt_string("synthetic tampered", &ctx, &server_pair).unwrap();
            let last = tampered.pop().unwrap();
            tampered.push(if last == '0' { '1' } else { '0' });

            for path in LEGACY_EXTENDED_FIELDS {
                for invalid in [
                    "synthetic plaintext marker",
                    "deadbeef",
                    tampered.as_str(),
                    wrong_version.as_str(),
                ] {
                    let mut request = original.clone();
                    *request.pointer_mut(path).unwrap() = serde_json::json!(invalid);
                    let err = decrypt_request_fields(
                        &mut request,
                        Endpoint::ChatCompletions,
                        &ctx,
                        &server_pair,
                    )
                    .expect_err(path);
                    match err {
                        AppError::BadRequest(message) => {
                            assert!(!message.contains(invalid), "v{version} {path}");
                        }
                        other => panic!("v{version} {path}: unexpected error {other:?}"),
                    }
                }
            }
        }
    }

    #[test]
    fn test_legacy_all_fields_rejects_undecryptable_tool_parameters() {
        // The string `parameters` path has its own branch; check it alone too.
        let server_pair = test_signing_pair();
        let client_pub = hex::decode(&server_pair.ed25519.signing_public_key).unwrap();
        for version in [1u8, 2] {
            let ctx = EncryptionContext {
                algo: EncryptionAlgo::Ed25519,
                client_pub_key: client_pub.clone(),
                pq_bundle: None,
                version,
                encrypt_all_fields: true,
            };
            for invalid in ["{\"type\":\"object\"}", "00", "not hex at all"] {
                let mut request = serde_json::json!({
                    "messages": [],
                    "tools": [{"type": "function", "function": {
                        "name": encrypt_string("synthetic_tool", &ctx, &server_pair).unwrap(),
                        "parameters": invalid
                    }}]
                });
                assert!(
                    decrypt_request_fields(
                        &mut request,
                        Endpoint::ChatCompletions,
                        &ctx,
                        &server_pair
                    )
                    .is_err(),
                    "v{version}"
                );
            }

            // A schema object is plaintext under the all-field contract.
            let mut request = serde_json::json!({
                "messages": [],
                "tools": [{"type": "function", "function": {
                    "parameters": {"type": "object"}
                }}]
            });
            assert!(
                decrypt_request_fields(&mut request, Endpoint::ChatCompletions, &ctx, &server_pair)
                    .is_err(),
                "v{version}"
            );
        }
    }

    #[test]
    fn test_all_fields_predicate() {
        let base = EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: vec![0; 32],
            pq_bundle: None,
            version: 1,
            encrypt_all_fields: false,
        };
        assert!(!base.all_fields());
        for version in [1u8, 2] {
            assert!(!EncryptionContext {
                version,
                ..base.clone()
            }
            .all_fields());
            assert!(EncryptionContext {
                version,
                encrypt_all_fields: true,
                ..base.clone()
            }
            .all_fields());
        }
        assert!(EncryptionContext { version: 3, ..base }.all_fields());
    }
}

#[cfg(test)]
#[path = "encryption_v3_tests.rs"]
mod v3_tests;
