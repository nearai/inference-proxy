use axum::extract::{Path, Query, State};
use axum::response::IntoResponse;
use axum::Json;
use serde::Deserialize;

use crate::auth::RequireAuth;
use crate::cache::{SignatureOwner, SignatureReader};
use crate::error::AppError;
use crate::types::{SignatureResponse, SignedChat};
use crate::AppState;

#[derive(Deserialize)]
pub struct SignatureQuery {
    pub signing_algo: Option<String>,
}

/// GET /v1/signature/{chat_id}?signing_algo=ecdsa
pub async fn signature(
    State(state): State<AppState>,
    auth: RequireAuth,
    Path(chat_id): Path<String>,
    Query(query): Query<SignatureQuery>,
) -> Result<impl IntoResponse, AppError> {
    if state.config.non_tee_deployment {
        return Err(AppError::NotFound(
            "Response signatures are not available on this endpoint: it does not run inside a TEE."
                .to_string(),
        ));
    }
    // A configured TOKEN caller reads any signature. A direct customer key
    // reads only signatures recorded for its own organization and workspace;
    // anything else answers exactly like an unknown id.
    let owner = SignatureOwner::from_auth(&auth);
    let cache_value = SignatureReader::for_auth(&auth, owner.as_ref())
        .and_then(|reader| state.cache.get_chat(&chat_id, reader))
        .ok_or_else(|| AppError::NotFound("Chat id not found or expired".to_string()))?;

    let signed: SignedChat = serde_json::from_str(&cache_value)
        .map_err(|e| AppError::Internal(anyhow::anyhow!("Failed to parse cache value: {e}")))?;

    let signing_algo = query.signing_algo.as_deref().unwrap_or("ecdsa");

    let (signature, signing_address) = match signing_algo {
        "ml-dsa-65" | "ml-dsa-87" => {
            let pq = signed
                .pq
                .filter(|sig| sig.signing_algo == signing_algo)
                .ok_or_else(|| {
                    AppError::NotFound("Requested signature algorithm is unavailable".into())
                })?;
            (pq.signature, pq.signing_address)
        }
        "ecdsa" => signed
            .signature_ecdsa
            .zip(signed.signing_address_ecdsa)
            .ok_or_else(|| {
                AppError::NotFound("Requested signature algorithm is unavailable".into())
            })?,
        "ed25519" => signed
            .signature_ed25519
            .zip(signed.signing_address_ed25519)
            .ok_or_else(|| {
                AppError::NotFound("Requested signature algorithm is unavailable".into())
            })?,
        _ => {
            return Err(AppError::BadRequest(
                "Invalid signing algorithm".to_string(),
            ));
        }
    };

    Ok(Json(
        serde_json::to_value(SignatureResponse {
            text: signed.text,
            signature,
            signing_address,
            signing_algo: signing_algo.to_string(),
        })
        .unwrap(),
    ))
}
