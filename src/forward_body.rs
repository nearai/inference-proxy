//! Preparation of forwarded JSON bodies after decryption and before dispatch.
//!
//! Field rules run first, followed by the content policy and media inlining.
//! Chat computes backend affinity between the content policy and inlining.
//! Every other forwarding route in `routes::POST_ROUTES` calls [`prepare`].

use serde_json::Value;

use crate::config::Config;
use crate::error::AppError;
use crate::request_guard::RequestGuardConfig;

/// Which field rules a body gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rules {
    /// Chat, text completions and tokenize: every rule, sampling included.
    Completion,
    /// Embeddings, rerank, score, image generation and privacy classify: no
    /// sampling rules (`n` there is the image count, bounded by the image
    /// rules instead).
    Passthrough,
}

impl Rules {
    /// Apply field rules, then the content policy. Return whether the body changed.
    pub(crate) fn apply(
        self,
        body: &mut Value,
        guard: &RequestGuardConfig,
        rejected: &[String],
    ) -> Result<bool, AppError> {
        let changed = match self {
            Self::Completion => guard.apply_completion_body(body),
            Self::Passthrough => guard.apply_passthrough_body(body),
        }?;
        crate::content_policy::reject_unsupported_content_parts(body, rejected)?;
        Ok(changed)
    }
}

/// Run the checks and media inlining on `body`. Returns whether the body
/// changed, in which case the caller forwards the re-serialized body instead
/// of the bytes it received.
pub async fn prepare(config: &Config, rules: Rules, body: &mut Value) -> Result<bool, AppError> {
    let stripped = rules.apply(
        body,
        &config.request_guard,
        &config.rejected_content_part_types,
    )?;
    let inlined = crate::media_inline::inline_remote_media(body, &config.media_inline()).await?;
    Ok(stripped || inlined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn both_rule_sets_apply_content_policy_with_the_field_guard_disabled() {
        let guard = RequestGuardConfig {
            enabled: false,
            ..Default::default()
        };
        for rules in [Rules::Completion, Rules::Passthrough] {
            let mut body = json!({"prompt": [{"video": "data:video/mp4;base64,AA=="}]});
            assert!(matches!(
                rules.apply(&mut body, &guard, &["video_url".into()]),
                Err(AppError::BadRequest(_))
            ));
        }
    }
}
