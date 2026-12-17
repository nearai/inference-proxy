//! Content policy for forwarded JSON bodies. The configured types and their
//! media keys are checked before media inlining and dispatch.

use serde_json::Value;

use crate::error::AppError;
use crate::media_refs::{self, MediaKind};

/// Match explicit types exactly and non-null media keys by modality, even
/// when the type is missing or different. Report the configured name in both cases.
pub fn reject_unsupported_content_parts(
    request_json: &Value,
    rejected: &[String],
) -> Result<(), AppError> {
    if rejected.is_empty() {
        return Ok(());
    }
    let too_deep = |_| AppError::BadRequest("The request input is nested too deeply.".into());
    let check_media = |kind| {
        if let Some(ty) = rejected.iter().find(|ty| match kind {
            MediaKind::Video => matches!(ty.as_str(), "video_url" | "input_video" | "video"),
            MediaKind::Audio => matches!(ty.as_str(), "audio_url" | "input_audio" | "audio"),
            MediaKind::Image => matches!(ty.as_str(), "image_url" | "input_image" | "image"),
        }) {
            return Err(unsupported(ty));
        }
        Ok(())
    };

    for part in media_refs::parts(request_json).map_err(too_deep)? {
        if let Some(ty) = part.obj.get("type").and_then(Value::as_str) {
            if rejected.iter().any(|r| r == ty) {
                return Err(unsupported(ty));
            }
        }
        for &(key, kind) in media_refs::MEDIA_KEYS {
            if part.obj.get(key).is_some_and(|v| !v.is_null()) {
                check_media(kind)?;
            }
        }
        if part.obj.get("input_audio").is_some_and(|v| !v.is_null()) {
            check_media(MediaKind::Audio)?;
        }
        if part.obj.get("file").is_some_and(Value::is_object)
            && rejected.iter().any(|r| r == "file")
        {
            return Err(unsupported("file"));
        }
    }
    Ok(())
}

fn unsupported(part_type: &str) -> AppError {
    metrics::counter!("rejected_content_parts_total", "part_type" => part_type.to_string())
        .increment(1);
    AppError::BadRequest(format!(
        "Content part type '{part_type}' is not supported by this model."
    ))
}

/// Parse the env value: comma-separated, trimmed, empty entries dropped.
pub fn parse_rejected_types(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn rejected() -> Vec<String> {
        parse_rejected_types("video_url, input_audio,,file ")
    }

    #[test]
    fn parses_env_list() {
        assert_eq!(rejected(), vec!["video_url", "input_audio", "file"]);
        assert!(parse_rejected_types("").is_empty());
    }

    #[test]
    fn rejects_listed_part_types_anywhere_in_history() {
        let req = json!({"messages": [
            {"role": "user", "content": "plain text turn"},
            {"role": "assistant", "content": null},
            {"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}}
            ]}
        ]});
        let err = reject_unsupported_content_parts(&req, &rejected()).unwrap_err();
        match err {
            AppError::BadRequest(msg) => assert!(msg.contains("'video_url'"), "{msg}"),
            other => panic!("expected BadRequest, got {other:?}"),
        }
    }

    #[test]
    fn matches_exact_types_in_batched_inputs() {
        for &field in media_refs::INPUT_FIELDS {
            let body = json!({(field): [[{"content": [{"type": "custom"}]}]]});
            assert!(
                matches!(
                    reject_unsupported_content_parts(&body, &["custom".into()]),
                    Err(AppError::BadRequest(_))
                ),
                "{field}"
            );
            assert!(reject_unsupported_content_parts(&body, &["Custom".into()]).is_ok());
        }
    }

    #[test]
    fn media_keys_match_the_configured_modality() {
        for (ty, key) in [
            ("video_url", "video"),
            ("video", "video_url"),
            ("video_url", "input_video"),
            ("input_video", "video"),
            ("audio_url", "input_audio"),
            ("input_audio", "audio_url"),
            ("image_url", "input_image"),
            ("input_image", "image"),
            ("image", "image_url"),
            ("image_url", "image_pil"),
            ("file", "file"),
        ] {
            let body = json!({"input": [{"type": "text", (key): {}}]});
            let err = reject_unsupported_content_parts(&body, &[ty.into()]).unwrap_err();
            assert!(
                matches!(err, AppError::BadRequest(msg) if msg.contains(&format!("'{ty}'"))),
                "{ty} {key}"
            );
        }
    }

    #[test]
    fn allows_null_media_fields_and_document_metadata() {
        let body = json!({
            "input": [
                {"text": "hi", "video": null},
                {"type": "text", "video_url": null},
                {"type": "text", "input_audio": null},
                {"audio": {}}
            ],
            "documents": [{"title": "doc", "text": "x", "file": "q3.pdf"}]
        });
        assert!(reject_unsupported_content_parts(&body, &rejected()).is_ok());
    }

    #[test]
    fn counts_reasoning_parts_by_configured_type() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, || {
            for (key, part) in [
                ("reasoning", json!({"type": "video_url"})),
                (
                    "reasoning_content",
                    json!({"video": "http://example.com/v"}),
                ),
            ] {
                let body = json!({"messages": [{"role": "assistant", (key): [part]}]});
                assert!(reject_unsupported_content_parts(&body, &rejected()).is_err());
            }
        });
        assert!(recorder
            .handle()
            .render()
            .contains(r#"rejected_content_parts_total{part_type="video_url"} 2"#));
    }

    #[test]
    fn rejects_excessive_input_depth() {
        let deep = (0..20).fold(Value::Null, |item, _| json!([item]));
        assert!(matches!(
            reject_unsupported_content_parts(&json!({"input": deep}), &rejected()),
            Err(AppError::BadRequest(_))
        ));
    }

    #[test]
    fn allows_text_and_images_and_mentions_of_video() {
        let req = json!({"messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "this text mentions a video_url but is text"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]}
        ], "tools": [{"function": {"parameters": {"properties": {"video": {"type": "string"}}}}}]});
        assert!(reject_unsupported_content_parts(&req, &rejected()).is_ok());
    }

    #[test]
    fn empty_policy_or_plain_text_is_a_noop() {
        let req = json!({"messages": [{"role": "user", "content": [{"type": "video_url"}]}]});
        assert!(reject_unsupported_content_parts(&req, &[]).is_ok());
        assert!(reject_unsupported_content_parts(&json!({"prompt": "x"}), &rejected()).is_ok());
        assert!(reject_unsupported_content_parts(&json!({"messages": "bad"}), &rejected()).is_ok());
    }
}
