use std::sync::Arc;

use axum::extract::Request;
use axum::http::HeaderMap;
use axum::middleware::Next;
use axum::response::Response;
use sha2::{Digest, Sha256};

use crate::encryption::{EncryptionAlgo, EncryptionContext};
use crate::error::AppError;
use crate::signing::Ed25519Context;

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
    available_signer: Option<&Arc<Ed25519Context>>,
) -> Result<Option<Arc<Ed25519Context>>, AppError> {
    match single_header(headers, KEY_MODE)? {
        None => return Ok(None),
        Some("ephemeral") => {}
        Some(_) => return Err(AppError::BadRequest("Invalid X-Key-Mode".into())),
    }

    if !encryption.is_some_and(|ctx| ctx.version == 4 && ctx.algo == EncryptionAlgo::Ed25519) {
        return Err(AppError::BadRequest(
            "Ephemeral model keys require E2EE v4 with Ed25519".into(),
        ));
    }

    let pin = single_header(headers, MODEL_PUBLIC_KEY)?
        .ok_or_else(|| AppError::BadRequest("Ephemeral mode requires X-Model-Pub-Key".into()))?;
    let mut pinned_key = [0u8; 32];
    hex::decode_to_slice(pin, &mut pinned_key)
        .map_err(|_| AppError::BadRequest("Invalid Ed25519 model public key".into()))?;

    let Some(signer) = available_signer else {
        return Err(AppError::EphemeralModelKeyUnavailable);
    };

    if pinned_key.as_slice() != signer.signing_address_bytes {
        return Err(AppError::StaleModelKey {
            fingerprint: hex::encode(Sha256::digest(pinned_key)),
        });
    }

    Ok(Some(Arc::clone(signer)))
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
