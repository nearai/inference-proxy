use axum::extract::Request;
use axum::http::HeaderMap;
use axum::middleware::Next;
use axum::response::Response;
use sha2::{Digest, Sha256};

use crate::encryption::{EncryptionAlgo, EncryptionContext};
use crate::error::AppError;
use crate::signing::{EphemeralSigner, EphemeralSigners};

const KEY_MODE: &str = "x-key-mode";
const MODEL_PUBLIC_KEY: &str = "x-model-pub-key";

fn single_header<'a>(
    headers: &'a HeaderMap,
    name: &'static str,
) -> Result<Option<&'a str>, AppError> {
    let values = headers.get_all(name);
    let mut values = values.iter();
    let first = values.next();
    if values.next().is_some() {
        return Err(AppError::BadRequest(format!("Duplicate {name} header")));
    }

    first
        .map(|value| {
            value
                .to_str()
                .map_err(|_| AppError::BadRequest(format!("Invalid {name} header")))
        })
        .transpose()
}

/// Validate the requested mode and pin before decrypting or dispatching.
/// The public key is a selector, never an alternative source of key material.
pub(crate) fn select_signer(
    headers: &HeaderMap,
    encryption: Option<&EncryptionContext>,
    available_signers: Option<&EphemeralSigners>,
) -> Result<Option<EphemeralSigner>, AppError> {
    match single_header(headers, KEY_MODE)? {
        None => return Ok(None),
        Some("ephemeral") => {}
        Some(_) => return Err(AppError::BadRequest("Invalid X-Key-Mode".into())),
    }

    let ctx = encryption
        .filter(|ctx| ctx.version == 4)
        .ok_or_else(|| AppError::BadRequest("Ephemeral model keys require E2EE v4".into()))?;

    let pin = single_header(headers, MODEL_PUBLIC_KEY)?
        .ok_or_else(|| AppError::BadRequest("Ephemeral mode requires X-Model-Pub-Key".into()))?;
    let expected_len = match ctx.algo {
        EncryptionAlgo::Pq(_) => 130,
        EncryptionAlgo::Ed25519 => 64,
        EncryptionAlgo::Ecdsa => 128,
    };
    let pin_bytes = (pin.len() == expected_len)
        .then(|| hex::decode(pin).ok())
        .flatten()
        .ok_or_else(|| AppError::BadRequest("Invalid ephemeral model public key".into()))?;

    let signer = available_signers
        .ok_or(AppError::EphemeralModelKeyUnavailable)?
        .signer(ctx.algo);
    // PQ pins include the model name. Check them when the outer model is available.
    if !matches!(ctx.algo, EncryptionAlgo::Pq(_)) && !pin.eq_ignore_ascii_case(signer.identity().2)
    {
        return Err(AppError::StaleModelKey {
            fingerprint: hex::encode(Sha256::digest(pin_bytes)),
        });
    }

    Ok(Some(signer))
}

pub(crate) fn supported_path(path: &str) -> bool {
    use crate::routes::{
        ROUTE_CHAT_COMPLETIONS, ROUTE_COMPLETIONS, ROUTE_EMBEDDINGS, ROUTE_IMAGES_GENERATIONS,
        ROUTE_RERANK, ROUTE_SCORE,
    };

    matches!(
        path,
        ROUTE_CHAT_COMPLETIONS
            | ROUTE_COMPLETIONS
            | ROUTE_EMBEDDINGS
            | ROUTE_RERANK
            | ROUTE_SCORE
            | ROUTE_IMAGES_GENERATIONS
    )
}

/// An explicit key mode must never be ignored by a route without a v4 envelope.
pub(crate) async fn reject_unsupported_mode(
    request: Request,
    next: Next,
) -> Result<Response, AppError> {
    if request.headers().contains_key(KEY_MODE) {
        return Err(AppError::BadRequest(
            "Ephemeral model keys are not supported on this endpoint".into(),
        ));
    }

    Ok(next.run(request).await)
}
