//! What a request may say about the model and the adapter it is served by,
//! and which form fields and image keys reach the engine.
//!
//! The process serves one model, its `MODEL_NAME`. An engine can also pick a
//! LoRA adapter from `model` or from a selector key, so both are checked on
//! the body that is forwarded, and only the proxy itself sets an adapter
//! (`VLLM_PROXY_BACKEND_LORA`).

use serde_json::Value;

use crate::error::AppError;
use crate::AppState;

/// Body keys that make an SGLang engine started with `--enable-lora` serve a
/// request with an adapter. The caller never picks one: the model a process
/// serves is its `MODEL_NAME`, and an adapter is another model.
pub(crate) const LORA_SELECTOR_KEYS: [&str; 3] = ["lora_path", "lora_id", "lora_name"];

/// The model a JSON body is compared with: `MODEL_NAME` in a process that
/// runs with `VLLM_PROXY_STRICT_REQUEST_MODEL`. Otherwise `None`: the process
/// serves its one model whatever the body says.
pub fn checked_model(state: &AppState) -> Option<&str> {
    state
        .config
        .strict_request_model
        .then_some(state.config.model_name.as_str())
}

/// The last check before a JSON body goes to the engine, run on the body that
/// is forwarded (after decryption, so a decrypted field cannot bring in what
/// the plaintext could not). `served_model` is the model this request is
/// served as, `None` when `model` is not checked.
///
/// - A `model` in the body must be `served_model`, byte for byte: no prefix,
///   no case folding and no `base:adapter` form, all of which the engine
///   would resolve to an adapter. A missing `model` is left to the engine's
///   default, as it always was. A `model` that is not a string is a 400.
/// - A LoRA selector key at the top level is a 400, whatever `served_model`
///   is. It is refused, not stripped, so a caller who sends one learns it did
///   nothing.
pub fn guard_request_body(request: &Value, served_model: Option<&str>) -> Result<(), AppError> {
    if let Some(key) = LORA_SELECTOR_KEYS
        .iter()
        .find(|key| request.get(**key).is_some())
    {
        return Err(lora_selector_refused(key));
    }
    match (request.get("model"), served_model) {
        (None, _) | (Some(_), None) => Ok(()),
        (Some(Value::String(requested)), Some(served)) if requested == served => Ok(()),
        (Some(Value::String(requested)), Some(_)) => Err(AppError::ModelNotFound {
            model: Some(requested.clone()),
        }),
        (Some(_), Some(_)) => Err(AppError::BadRequest("`model` must be a string".to_string())),
    }
}

fn lora_selector_refused(key: &str) -> AppError {
    AppError::BadRequest(format!(
        "`{key}` is not supported: the model is chosen by `model` alone"
    ))
}

/// `guard_request_body` for one field of a multipart form (images/edits,
/// audio/transcriptions), where the same `model` and LoRA keys travel as
/// fields. Run on the field as forwarded.
pub fn guard_form_field(state: &AppState, name: &str, value: &[u8]) -> Result<(), AppError> {
    if let Some(key) = LORA_SELECTOR_KEYS.iter().find(|key| **key == name) {
        return Err(lora_selector_refused(key));
    }
    if name == "model"
        && state.config.strict_request_model
        && value != state.config.model_name.as_bytes()
    {
        return Err(AppError::ModelNotFound {
            model: Some(String::from_utf8_lossy(value).into_owned()),
        });
    }
    Ok(())
}

/// Form fields a client may send on `/v1/images/edits`.
pub(crate) const IMAGE_EDIT_FORM_FIELDS: [&str; 17] = [
    "model",
    "prompt",
    "image",
    "image[]",
    "mask",
    "n",
    "size",
    "response_format",
    "output_format",
    "output_compression",
    "quality",
    "background",
    "seed",
    "negative_prompt",
    "guidance_scale",
    "num_inference_steps",
    "user",
];

/// Top-level keys a client may send on `/v1/images/generations`.
pub(crate) const IMAGE_GENERATION_FIELDS: [&str; 18] = [
    "model",
    "prompt",
    "n",
    "size",
    "response_format",
    "output_format",
    "output_compression",
    "quality",
    "style",
    "background",
    "moderation",
    "stream",
    "partial_images",
    "seed",
    "negative_prompt",
    "guidance_scale",
    "num_inference_steps",
    "user",
];

/// `guard_form_field_name` for each top-level key of a JSON body: any key not
/// in `supported` is a 400, so engine-only fields never reach the engine.
pub fn guard_json_field_names(
    route: &str,
    supported: &[&str],
    body: &Value,
) -> Result<(), AppError> {
    if let Some(obj) = body.as_object() {
        for key in obj.keys() {
            guard_form_field_name(route, supported, key)?;
        }
    }
    Ok(())
}

/// Form fields a client may send on `/v1/audio/transcriptions`.
pub(crate) const AUDIO_TRANSCRIPTION_FORM_FIELDS: [&str; 7] = [
    "file",
    "model",
    "language",
    "prompt",
    "response_format",
    "temperature",
    "timestamp_granularities[]",
];

/// Longest field name repeated in the refusal of `guard_form_field_name`.
const FORM_FIELD_ECHO_MAX_BYTES: usize = 64;

/// The name check of one form field of a multipart route, run before the
/// field is read: a field is forwarded to the engine only if its name is one
/// of `supported`, byte for byte. A LoRA key keeps the refusal it has on every
/// route; any other name is a 400. It is refused, not dropped, so a caller who
/// sends one learns it did nothing.
pub fn guard_form_field_name(route: &str, supported: &[&str], name: &str) -> Result<(), AppError> {
    if let Some(key) = LORA_SELECTOR_KEYS.iter().find(|key| **key == name) {
        return Err(lora_selector_refused(key));
    }
    if supported.contains(&name) {
        return Ok(());
    }
    let named = !name.is_empty() && name.len() <= FORM_FIELD_ECHO_MAX_BYTES;
    Err(AppError::BadRequest(if named {
        format!("`{name}` is not a supported form field on {route}")
    } else {
        format!("The form has a field that is not supported on {route}")
    }))
}

/// `guard_request_body` for the passthrough routes (tokenize, embeddings,
/// rerank, score, images): the body's `model` is compared with `MODEL_NAME`
/// in strict mode, and the LoRA keys are always refused.
pub fn guard_passthrough_body(state: &AppState, request: &Value) -> Result<(), AppError> {
    guard_request_body(request, checked_model(state))
}

/// Point the engine at the adapter `MODEL_NAME` stands for
/// (`VLLM_PROXY_BACKEND_LORA`) by setting `lora_path` on a body that has passed
/// `guard_request_body`, so no client value can be there to overwrite.
pub fn apply_backend_lora(state: &AppState, request: &mut Value) {
    if let Some(lora) = &state.config.backend_lora {
        request["lora_path"] = Value::String(lora.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORM_ROUTES: [(&str, &[&str]); 2] = [
        ("/v1/images/edits", &IMAGE_EDIT_FORM_FIELDS),
        ("/v1/audio/transcriptions", &AUDIO_TRANSCRIPTION_FORM_FIELDS),
    ];

    fn form_field_refusal(route: &str, supported: &[&str], name: &str) -> String {
        match guard_form_field_name(route, supported, name) {
            Err(AppError::BadRequest(message)) => message,
            other => panic!("{route} {name:?}: expected a 400, got {other:?}"),
        }
    }

    #[test]
    fn form_fields_on_a_routes_list_are_accepted() {
        for (route, supported) in FORM_ROUTES {
            for name in supported {
                assert!(
                    guard_form_field_name(route, supported, name).is_ok(),
                    "{route} {name}"
                );
            }
        }
        for name in ["model", "prompt", "image", "image[]", "mask", "size"] {
            assert!(IMAGE_EDIT_FORM_FIELDS.contains(&name), "{name}");
        }
        for name in [
            "file",
            "model",
            "language",
            "prompt",
            "response_format",
            "temperature",
            "timestamp_granularities[]",
        ] {
            assert!(AUDIO_TRANSCRIPTION_FORM_FIELDS.contains(&name), "{name}");
        }
    }

    #[test]
    fn a_form_field_off_a_routes_list_is_refused_by_name() {
        for (route, supported, names) in [
            (
                "/v1/images/edits",
                &IMAGE_EDIT_FORM_FIELDS[..],
                &[
                    "url",
                    "url[]",
                    "perf_dump_path",
                    "upscaling_model_path",
                    "enhance_prompt",
                    "file",
                    "unknown",
                ][..],
            ),
            (
                "/v1/audio/transcriptions",
                &AUDIO_TRANSCRIPTION_FORM_FIELDS[..],
                &["url", "stream", "seed", "image", "user", "unknown"][..],
            ),
        ] {
            for name in names {
                assert_eq!(
                    form_field_refusal(route, supported, name),
                    format!("`{name}` is not a supported form field on {route}")
                );
            }
        }
    }

    #[test]
    fn a_form_field_name_is_matched_byte_for_byte() {
        for (route, supported, names) in [
            (
                "/v1/images/edits",
                &IMAGE_EDIT_FORM_FIELDS[..],
                &["Prompt", "IMAGE", " image", "image ", "image[0]", "mask[]"][..],
            ),
            (
                "/v1/audio/transcriptions",
                &AUDIO_TRANSCRIPTION_FORM_FIELDS[..],
                &["File", " file", "file[]", "timestamp_granularities"][..],
            ),
        ] {
            for name in names {
                assert!(
                    form_field_refusal(route, supported, name).contains(name),
                    "{route} {name:?}"
                );
            }
        }
    }

    #[test]
    fn a_form_field_without_a_name_or_with_a_long_one_is_refused_unnamed() {
        let long = "x".repeat(FORM_FIELD_ECHO_MAX_BYTES + 1);
        let longest = "x".repeat(FORM_FIELD_ECHO_MAX_BYTES);
        for (route, supported) in FORM_ROUTES {
            for name in ["", long.as_str()] {
                assert_eq!(
                    form_field_refusal(route, supported, name),
                    format!("The form has a field that is not supported on {route}")
                );
            }
            assert!(form_field_refusal(route, supported, &longest).contains(&longest));
        }
    }

    #[test]
    fn a_lora_form_field_keeps_the_lora_refusal() {
        for (route, supported) in FORM_ROUTES {
            for name in LORA_SELECTOR_KEYS {
                assert_eq!(
                    form_field_refusal(route, supported, name),
                    format!("`{name}` is not supported: the model is chosen by `model` alone")
                );
            }
        }
    }
}
