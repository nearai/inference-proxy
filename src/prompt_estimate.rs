//! Estimated prompt size of a chat or text-completion body, in tokens.
//!
//! The size tiers of the engine priority (`priority.rs`,
//! `VLLM_PROXY_PRIORITY_SIZE_TIERS`) are picked from it:
//!
//! ```text
//! countable = (message text + serialized tool_calls + serialized tools) / 4
//! uncounted = media parts × 1024 + messages × 4
//! tokens    = countable + uncounted
//! ```
//!
//! Text is estimated from its bytes; everything else is already a token
//! count. Tool definitions and tool-call arguments are counted because in
//! agentic requests they are most of the prompt. The output window a request
//! reserves (`max_tokens`) is not prompt and is not counted.

use serde_json::Value;

/// The flat cost of a non-text content part: byte-counting base64 media would
/// read a single image as a ~250k-token prompt.
const MEDIA_PART_TOKENS: u64 = 1024;
/// Chat-template overhead per message.
const MESSAGE_TOKENS: u64 = 4;

/// A request's estimated prompt: `text` is byte-estimated, `exact` is already
/// a token count (media parts, template overhead, token ids a caller sent).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Estimate {
    text: u64,
    exact: u64,
}

impl Estimate {
    /// Estimated prompt tokens.
    pub fn tokens(self) -> u64 {
        self.text + self.exact
    }
}

/// `/v1/chat/completions`: the text of every message, the serialized tool
/// calls in its history and the serialized tool definitions; a content part
/// without `text` is media at a flat cost, and every message adds the chat
/// template's overhead.
pub fn chat_estimate(request: &Value) -> Estimate {
    let mut bytes = 0u64;
    let mut media_parts = 0u64;
    let mut messages = 0u64;
    if let Some(list) = request.get("messages").and_then(Value::as_array) {
        messages = list.len() as u64;
        for message in list {
            match message.get("content") {
                Some(Value::String(text)) => bytes += text.len() as u64,
                Some(Value::Array(parts)) => {
                    for part in parts {
                        match part.get("text").and_then(Value::as_str) {
                            Some(text) => bytes += text.len() as u64,
                            None => media_parts += 1,
                        }
                    }
                }
                _ => {}
            }
            bytes += serialized_len(message.get("tool_calls"));
        }
    }
    bytes += serialized_len(request.get("tools"));
    Estimate {
        text: bytes / 4,
        exact: media_parts * MEDIA_PART_TOKENS + messages * MESSAGE_TOKENS,
    }
}

/// `/v1/completions`: a string `prompt` is estimated like chat text; token
/// ids — a flat array, or one array per prompt — are the tokens themselves.
pub fn completion_estimate(request: &Value) -> Estimate {
    let mut bytes = 0u64;
    let mut ids = 0u64;
    match request.get("prompt") {
        Some(Value::String(prompt)) => bytes += prompt.len() as u64,
        Some(Value::Array(items)) => {
            for item in items {
                match item {
                    Value::String(text) => bytes += text.len() as u64,
                    Value::Array(tokens) => {
                        ids += tokens.iter().filter(|t| is_token_id(t)).count() as u64
                    }
                    token => ids += u64::from(is_token_id(token)),
                }
            }
        }
        _ => {}
    }
    Estimate {
        text: bytes / 4,
        exact: ids,
    }
}

/// Serialized length of a tool-call list or tool definition block, which is
/// what the chat template renders into the prompt. Absent or null: nothing.
fn serialized_len(value: Option<&Value>) -> u64 {
    value
        .filter(|value| !value.is_null())
        .and_then(|value| serde_json::to_string(value).ok())
        .map_or(0, |text| text.len() as u64)
}

fn is_token_id(value: &Value) -> bool {
    value.as_i64().is_some() || value.as_u64().is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chat(messages: Value) -> Value {
        json!({"model": "m", "messages": messages})
    }

    #[test]
    fn chat_counts_text_tool_calls_and_tools_with_media_and_template_cost() {
        // 8 bytes of text → 2 tokens, plus the template's 4 per message.
        let estimate = chat_estimate(&chat(json!([{"role": "user", "content": "12345678"}])));
        assert_eq!(estimate.tokens(), 2 + MESSAGE_TOKENS);

        // Array parts: `text` counts by bytes, every other part is media at a
        // flat cost (byte-counting base64 would read one image as ~250k).
        let estimate = chat_estimate(&chat(json!([{
            "role": "user",
            "content": [
                {"type": "text", "text": "1234"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "input_audio", "input_audio": {"data": "AAAA"}},
            ]
        }])));
        assert_eq!(
            estimate.tokens(),
            1 + 2 * MEDIA_PART_TOKENS + MESSAGE_TOKENS
        );

        // Tool definitions and the tool calls in the history occupy the window
        // as the JSON the template renders: `[{"f":"1234"}]` is 14 bytes and
        // `[{"n":"12345678901234"}]` is 24. Agentic bodies are mostly this.
        let estimate = chat_estimate(&json!({
            "messages": [
                {"role": "assistant", "content": null, "tool_calls": [{"f": "1234"}]},
                {"role": "tool", "content": "1234"},
            ],
            "tools": [{"n": "12345678901234"}]
        }));
        assert_eq!(estimate.tokens(), (14 + 4 + 24) / 4 + 2 * MESSAGE_TOKENS);

        // No messages at all: nothing to count.
        assert_eq!(chat_estimate(&json!({"model": "m"})).tokens(), 0);
    }

    #[test]
    fn completions_count_strings_by_bytes_and_token_ids_exactly() {
        let estimate = completion_estimate(&json!({"prompt": "12345678"}));
        assert_eq!(estimate.tokens(), 2);

        // An array of strings sums their bytes.
        let estimate = completion_estimate(&json!({"prompt": ["1234", "12345678"]}));
        assert_eq!(estimate.tokens(), 3);

        // A flat array of token ids is exact.
        let estimate = completion_estimate(&json!({"prompt": [1, 2, 3, 4, 5]}));
        assert_eq!(estimate.tokens(), 5);

        // One array of ids per prompt sums their lengths; anything that is not
        // an integer is not a token.
        let estimate = completion_estimate(&json!({"prompt": [[1, 2, 3], [4, 5]]}));
        assert_eq!(estimate.tokens(), 5);
        let estimate = completion_estimate(&json!({"prompt": [1, null, {"a": 1}, 2.5, 2]}));
        assert_eq!(estimate.tokens(), 2);

        // No prompt: nothing to estimate.
        assert_eq!(completion_estimate(&json!({"model": "m"})).tokens(), 0);
    }

    #[test]
    fn the_reserved_output_window_is_not_prompt() {
        let estimate = chat_estimate(&json!({
            "messages": [{"role": "user", "content": "12345678"}],
            "max_tokens": 4_000,
        }));
        assert_eq!(estimate.tokens(), 2 + MESSAGE_TOKENS);
    }
}
