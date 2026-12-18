# End-to-End Encryption (E2EE)

E2EE encrypts inference requests to the attested model key. In v1-v3, responses
are encrypted to the client's reply public key; in v4, responses are encrypted
with a per-execution symmetric key. Classical profiles derive it from the
request ECDH shared secret. Post-quantum profiles export it from the HPKE
context. Both bind a fresh `response_salt`. Version 4 wraps the full request JSON
inside a single Padme-padded authenticated envelope, binds every response chunk
to the request nonce and sequence index, and emits an authenticated terminal SSE
frame to prevent truncation. Version 3 remains supported for field-level
encryption.

## Version 4

### Request envelope and headers

Send `X-Encryption-Version: 4` and an explicit `X-Signing-Algo`. Classical
profiles (`ecdsa`, `ed25519`) require `X-Client-Pub-Key`. Ephemeral mode
also requires `X-Model-Pub-Key`. The PQ profiles below use a bundle pin
and omit the client public key.

The outer JSON body is restricted to a strict allowlist; unknown or extra
top-level keys are rejected with `400 Bad Request`:

| Endpoints | Allowed outer keys |
| --- | --- |
| `/v1/chat/completions`, `/v1/completions` | `model` (required string), `encrypted_request` (required hex string), `stream` (optional boolean, default `false`) |
| `/v1/embeddings`, `/v1/rerank`, `/v1/score`, `/v1/images/generations` | `model` (required string), `encrypted_request` (required hex string) |

Multipart uploads (`/v1/images/edits`, `/v1/audio/transcriptions`) are rejected
with `400 Bad Request` under `X-Encryption-Version: 4`.

### Ephemeral model key mode

The following section describes classical ephemeral keys. For X-Wing and
ML-DSA, see [post-quantum ephemeral model keys](#post-quantum-ephemeral-model-keys).

TEE proxies automatically generate an Ed25519 signer and an ECDSA signer in
memory at startup. Each key lives for the lifetime of the process. Ephemeral
mode remains opt-in per request; requests without it keep using the default
keys. Ephemeral keys are unavailable in development and non-TEE modes.

Attestation requests default to ECDSA when `signing_algo` is omitted, regardless
of key mode. Request `signing_algo=ed25519` to use an Ed25519 signer and its
derived X25519 request key, or `signing_algo=ecdsa` to use the secp256k1 key for
encryption and receipts. Both algorithms are available from the same process,
without environment-variable configuration.

Request `GET /v1/attestation/report` with `key_mode=ephemeral`,
`signing_algo=ed25519` or `signing_algo=ecdsa`, and a fresh 32-byte hex nonce. Verify the quote and
expected measurements before encrypting to the returned signer. An ephemeral
report has `key_mode: ephemeral` in JSON. Default-mode reports omit `key_mode`;
they never emit `kms`. Verify the following dedicated
64-byte binding using the requested mode, algorithm, canonical model and nonce:

```text
domain = UTF8("nearai-ephemeral-ed25519-model-key-v1") || 0x00
       | UTF8("nearai-ephemeral-ecdsa-model-key-v1") || 0x00

report_data = SHA-256(domain || canonical_public_key
                     || model_utf8_length_u32be || model_utf8
                     || tls_binding) || caller_nonce_32

tls_binding = 0x00 | 0x01 || raw_tls_spki_sha256_32
```

The canonical public key is 32 raw Ed25519 bytes or 64 raw secp256k1 `X || Y`
bytes without the `0x04` prefix. Length is the UTF-8 byte length of the exact
configured model ID, encoded as four big-endian bytes. Do not normalize model
names or hash hexadecimal key text. For ECDSA, also validate the key and check
that its derived address matches the reported receipt signing address.

When `include_tls_fingerprint=true`, an unavailable TLS fingerprint returns
HTTP 503 with error type `tls_fingerprint_unavailable` in either key mode.
The fingerprint is the SHA-256 of the certificate SPKI. Compare it with the
observed peer when verifying a direct TLS connection. An ephemeral verifier
must not fall back to the default report-data layout on a mismatch.
Default/KMS and OHTTP bootstrap evidence retain their existing contracts.
Key lifecycle guarantees depend on the approved measured implementation.

For a request, use the canonical model ID, send `X-Key-Mode: ephemeral`, and
pin the hex-encoded canonical public key in `X-Model-Pub-Key`, in addition
to the regular v4 headers.
The proxy rejects a pin it can no longer serve with HTTP 409 and
`error.code = "stale_model_key"`. Use another untried, verified candidate on a caller-initiated retry, or refresh
evidence if none remains. The
proxy does not fall back to the default key. Fetch the receipt using the
selected signing algorithm and verify it against the original attestation.
Receipt lookup defaults to ECDSA; pass `signing_algo=ed25519` for Ed25519 receipts.
A process without ephemeral signers returns `503 ephemeral_model_key_unavailable`.
Ed25519 cache entries warm before ECDSA; direct ephemeral TLS reports populate
on demand.

A stale-key response sets `x-should-retry: false` and requires caller-initiated
re-attestation rather than an automatic inference replay.

Direct callers may use this mode on all six supported v4 JSON routes. Gateway
clients scope it to Chat Completions and do not request model TLS binding.
Before a planned shutdown, stop admitting new inference while continuing to
serve admitted streams and receipt lookups. Graceful HTTP shutdown alone does
not guarantee that a later, separate receipt lookup can connect. Finish receipt
retrieval before terminating the process.

A later compromise of the live process key can expose captures from that
process's lifetime. This mode does not provide per-request forward secrecy.

### Post-quantum ephemeral model keys

Select `ml-dsa-65` (suite byte 3) or `ml-dsa-87` (suite byte 4) explicitly
for attestation, inference and receipt lookup. Both require ephemeral mode.
The process generates one X-Wing key and a separate signing key for each
profile. A restart invalidates the pins. The client must authenticate the quote
and validate its policy before using either key.

Decode both hex keys in the report. The X-Wing `encryption_public_key` is
1216 bytes. The ML-DSA `signing_public_key` is 1952 or 2592 bytes respectively.
The signing address is the lowercase hex SHA-512 digest of the signing key's
public bytes. Compute the following with UTF-8 strings and byte lengths.

```text
domain = "nearai-ephemeral-xwing-" || signing_algo || "-model-key-v1" || 0x00
keys = domain || encryption_public_key || signing_public_key || u32be(len(model)) || model
tls = 0x00 or (0x01 || SHA256(peer SPKI))
report_data = SHA512(keys || tls || caller_nonce_32)
bundle = SHA512("nearai-e2ee-bundle-v1" || 0x00 || keys)
X-Model-Pub-Key = hex(suite_id_u8 || bundle)
```

Use the raw 64-byte bundle in place of the canonical reply public key in
both v4 AADs. Use HPKE Base with X-Wing (KEM `0x647a`, [draft-ietf-hpke-pq-03](https://www.ietf.org/archive/id/draft-ietf-hpke-pq-03.html)),
HKDF-SHA256 and AES-256-GCM. Use request AAD for both HPKE info and
the first seal operation. Hex-encode the 1120-byte encapsulation followed
by the sealed v4 frame as `encrypted_request`.

[Shared byte vectors](../test-fixtures/pq-interop.json) include the X-Wing
seed and encapsulation randomness, HPKE context, request and response frames,
exporters and signed transcripts. The final sequence in the streaming vector
is a separate boundary check, outside the signed stream.

Export 32 bytes using the exact label `nearai-e2ee-cache-v4` for cache isolation.
Frame sequences start at zero and must be less than 2^32 − 1.

Export a 32-byte response key and a 12-byte base nonce from this context.
Each exporter context concatenates the respective label
(`nearai-e2ee-response-key-v4` or `nearai-e2ee-response-nonce-v4`),
a zero byte, suite byte, request nonce and response salt. XOR the final
eight nonce bytes with the big-endian frame sequence starting at zero.
Use AES-256-GCM with the v4 response AAD. Each hex blob contains the
16-byte salt followed by ciphertext and tag. The nonce is implicit.

After completion, verify one pure ML-DSA signature over a compact UTF-8
JSON array with the following ordered fields. Use lowercase hex for binary
values. Hash the exact encrypted bodies including all SSE delimiters.

```text
"nearai-e2ee-receipt-v1", signing_algo, signing_address, hex(bundle),
hex(request_nonce_16), endpoint_path, model, stream_boolean, "success",
hex(SHA512(request_body)), hex(SHA512(response_body))
```

### Request framing, padding, and AAD

The plaintext inside `encrypted_request` is a binary frame padded with zero
bytes to an exact canonical Padme length bucket (minimum 256-byte blocks up to
4 KiB, Padme buckets rounded up to 256-byte multiples above 4 KiB):

```text
frame = 0x04
        || client_unix_secs_u64_be
        || request_nonce_16
        || inner_len_u32_be
        || inner_json_utf8
        || 0x00 * pad_len
```

- `client_unix_secs_u64_be` must be within `+/- 300` seconds of proxy time.
- `(SHA-256(canonical_reply_public_key), request_nonce_16)` is tracked per proxy
  process in a bounded in-memory replay cache (TTL 660 s, atomic fail-closed at
  capacity without evicting live nonces). Duplicate nonces return `400 Bad Request`
  with `error.code = "e2ee_replay"`. Reservations are released on guaranteed
  pre-execution failures (admission, placement, connect refusal, or upstream
  4xx/429/503 before any generation starts, including first-event streaming
  rejections) so retries succeed. Once dispatch/generation succeeds or fails
  ambiguously, the nonce stays committed. Replay deduplication is per proxy
  process and does not span replicas sharing a KMS key.
- On every supported endpoint, the decrypted inner JSON's `model` must match the
  outer envelope `model`. On endpoints that accept `stream`, the decrypted inner
  JSON's `stream` (default `false`) must also match the outer envelope `stream`
  (outer `stream` must be omitted or a JSON boolean).
- Non-zero padding bytes, non-canonical Padme lengths, non-contributory X25519
  peer keys, inner `auto_redact: true`, or unsupported options (`return_token_ids`,
  `return_prompt_text`, or any non-null `prompt_logprobs`) are rejected with
  `400 Bad Request` using a generic sanitized error message.

Classical request AEAD uses the same cipher suites and HKDF info labels as Version 3
(`0x01` ECDSA / AES-256-GCM, `0x02` Ed25519 / XChaCha20-Poly1305) with:

```text
Request AAD = UTF8("nearai-e2ee-request-v4")
              || suite_id_u8
              || canonical_reply_public_key
              || 0x00 || UTF8(endpoint_path)
              || 0x00 || UTF8(outer_model)
              || 0x00 || outer_stream_u8
```

### Response key derivation, framing, padding, and AAD

For each classical v4 response execution, the model TEE generates a fresh 16-byte
`response_salt` and derives one 32-byte symmetric key from the request's
32-byte ECDH shared secret:

```text
resp_key_info = UTF8("nearai-e2ee-response-key-v4")
                || suite_id_u8
                || canonical_reply_public_key
                || 0x00 || request_nonce_16

resp_key = HKDF-SHA256(
    ikm  = request_shared_secret,
    salt = response_salt_16,
    info = resp_key_info,
    len  = 32
)
```

Each classical v4 response ciphertext blob has layout:

```text
[response_salt (16 bytes)][nonce (12 bytes ECDSA / 24 bytes Ed25519)][ciphertext + tag]
```

Every plaintext response payload is framed and padded with zero bytes to an
exact canonical Padme bucket with a 64-byte minimum block:

```text
frame = inner_len_u32_be || json_utf8 || 0x00 * pad_len
```

Response AEAD binds each ciphertext to the originating `request_nonce_16`,
per-run `response_salt_16` (clients must pin the salt from `chunk_seq = 0` and
reject any change mid-stream), canonical `endpoint_path`, `outer_stream_u8`,
typed `frame_kind_u8` (`0x01` response, `0x02` stream event, `0x03` stream end,
`0x04` stream abort), monotonic `chunk_seq_u64_be` starting at `0`, and
`is_final_u8` (`0x00` intermediate, `0x01` terminal):

```text
Response AAD = UTF8("nearai-e2ee-response-v4")
               || suite_id_u8
               || canonical_reply_public_key
               || 0x00 || request_nonce_16
               || 0x00 || response_salt_16
               || 0x00 || UTF8(endpoint_path)
               || 0x00 || outer_stream_u8
               || 0x00 || frame_kind_u8
               || 0x00 || chunk_seq_u64_be
               || is_final_u8
```

- **Non-streaming JSON (all supported endpoints):** Outer plaintext fields are
  strictly typed routing and billing metadata (`id`, `object`, `created`,
  `model`, `service_tier`, and strictly filtered numeric `usage`). The entire
  authentic upstream response object is encrypted into `encrypted_response` with
  `frame_kind = 0x01, chunk_seq = 0, is_final = 1`. Clients must ignore outer
  fields and construct output exclusively from `encrypted_response`.
  - For `/v1/rerank`, results are sorted descending by `relevance_score` and
    `top_n` / `return_documents: false` are applied inside the TEE before
    sealing.
  - For `/v1/images/generations`, the proxy enforces `response_format = "b64_json"`
    inside the TEE and derives outer `usage.images` from actual `data.len()`.
- **Streaming SSE (`/v1/chat/completions`, direct `/v1/completions`):**
  - Each intermediate event encrypts the complete SSE chunk JSON object into
    `encrypted_event` (`frame_kind = 0x02, chunk_seq = N, is_final = 0`) with
    strictly typed outer metadata (`id`, `object`, `created`, `model`,
    `service_tier`, numeric `usage`).
  - On clean completion, immediately before `data: [DONE]`, the proxy emits a
    terminal event carrying `encrypted_end` (`frame_kind = 0x03, chunk_seq = N,
    is_final = 1`) encrypting `{"chunk_count": N}`. Clients must verify this
    frame and its `chunk_count` before accepting the stream as complete.
  - On a mid-stream upstream or proxy failure, the proxy emits an authenticated
    `encrypted_abort` event (`frame_kind = 0x04, chunk_seq = N, is_final = 1`)
    encrypting `{"chunk_count": N, "error": {"message", "type", "code"}}` and
    does not sign the aborted stream. Clients must never accept unauthenticated
    plaintext choices or `event: error` frames as valid stream output or
    termination.
- **Server-side tools:** `web_context_search` is permitted under v4 (for `n = 1`
  streaming requests) because the entire `tools` array is authenticated inside
  `encrypted_request`. Derived search queries are sent to the configured search
  provider. `web_context_search` remains disabled for legacy field-level E2EE
  (v1-v3).

The [v4 protocol test vectors](../tests/fixtures/e2ee-v4.json) contain public
deterministic test keys, Padme bucket checks, non-contributory X25519 checks,
and independently generated AES-GCM and libsodium XChaCha20-Poly1305
request/response/SSE/abort ciphertexts shared with all four SDKs.

## Version 3

### Request authentication

Send `X-Signing-Algo`, `X-Client-Pub-Key`, and `X-Encryption-Version: 3`.
Each independently encrypted request field uses:

```text
AAD = UTF8("nearai-e2ee-request-v3") || suite_id_u8 || canonical_reply_public_key
      || 0x00 || UTF8(field_label)
```

| Algorithm | Suite ID | Canonical reply public key | AEAD |
| --- | --- | --- | --- |
| ECDSA | `0x01` | 65-byte uncompressed secp256k1 key, including `04` | AES-256-GCM |
| Ed25519 | `0x02` | 32-byte Ed25519 key, before conversion to X25519 | XChaCha20-Poly1305 |

ECDSA headers may contain the 64-byte form without the `04` prefix; the proxy adds
it before building AAD. Hex case does not change the AAD. The domain prefix
`nearai-e2ee-request-v3` is 22 UTF-8 bytes. A single zero byte separates the
canonical key from the ASCII field label. AAD is an AEAD parameter, separate
from the prompt and ciphertext envelope.

Field labels use the paths below. `[]` is literal and applies to every array
position; for example, both `messages[0].content` and `messages[1].content` use
`messages[].content`.

| Request value | Field label |
| --- | --- |
| Message content, including serialized content arrays | `messages[].content` |
| Message reasoning, name, refusal | `messages[].reasoning_content`, `messages[].reasoning`, `messages[].name`, `messages[].refusal` |
| Message audio | `messages[].audio.data` |
| Message tool call name and arguments | `messages[].tool_calls[].function.name`, `messages[].tool_calls[].function.arguments` |
| Message legacy function call | `messages[].function_call.name`, `messages[].function_call.arguments` |
| Tool definition | `tools[].function.name`, `tools[].function.description`, `tools[].function.parameters` |
| Named tool/function choice | `tool_choice.function.name`, `function_call.name` |
| Other endpoint root fields, including each string in array inputs | `prompt`, `input`, `query`, `text_1`, `text_2` |
| Rerank document strings / document text | `documents[]` / `documents[].text` |

### Ciphertext format

Both suites derive the AEAD key with HKDF-SHA256, using `ecdsa_encryption` or
`ed25519_encryption` as the info label. Each field contains a hex-encoded envelope:
ECDSA uses an ephemeral secp256k1 public key (65 bytes), nonce (12 bytes), and
ciphertext with tag. Ed25519 uses an X25519 ephemeral public key (32 bytes),
nonce (24 bytes), and ciphertext with tag.
Use a fresh ephemeral key and nonce for each field, with its field-specific AAD.

Responses use the validated reply key and the same envelope layout with empty AAD.
Clients validate protected containers and field types, and reject authentication failures.
Missing or null optional containers and partial tool-call deltas remain valid.

### Field policy

V3 applies encryption to the following fields when present, independently of
`X-Encrypt-All-Fields`. Required fields are defined by each endpoint's API.

- Chat requests: message content, reasoning, audio data, refusal, message names,
  function tool definitions (name, description, parameters), tool/function call
  names and arguments, and named tool/function choice.
- Chat responses and SSE: content, reasoning, audio data, refusal, tool/function
  names and arguments, tool result output, and logprob tokens and byte arrays,
  including top alternatives.
- Text completions: request `prompt`, response `choices[].text`, and the entire
  non-null `choices[].logprobs` object serialized as JSON. Responses use the same
  field policy for JSON and SSE.

Other endpoint transforms:

| Endpoint | Request fields | Response fields |
| --- | --- | --- |
| Image generation | `prompt` | `data[].b64_json`, `data[].revised_prompt` |
| Image editing | `prompt` | `data[].b64_json`, `data[].revised_prompt` |
| Embeddings | `input` | `data[].embedding`, serialized as JSON |
| Audio transcription | `prompt` | `text` |
| Rerank | `query`, strings in `documents[]` or their `text` fields | `results[].document.text`, `results[].relevance_score` serialized as JSON |
| Score | `text_1`, `text_2` | `score`, serialized as JSON |

Image editing and audio transcription accept multipart media. Their uploaded
image or audio bytes are not encrypted by this field protocol. Requests with
multipart media and all-field encryption are refused until encrypted media
uploads are supported. This includes every V3 media upload and V1/V2 uploads
with `X-Encrypt-All-Fields: true`.

Rerank results are sorted by relevance inside the model proxy before scores are
encrypted.

Optional request fields may be omitted or `null`. Text fields may be empty
strings; non-empty protected text must authenticate and decrypt before inference.
Serialize multimodal content arrays and tool parameter schemas as JSON before
encrypting them; tool schemas must decrypt to valid JSON. Authentication failures
reject the request.

V3 chat and text completions reject enabled `return_token_ids` and
`return_prompt_text` options and any non-null `prompt_logprobs` (including `0`).
Chat and text-completion JSON/SSE responses retain only supported protocol
fields, with filtering inside nested containers. Engine extensions such as
`matched_stop`, `stop_reason`, token IDs, hidden states, and arbitrary metadata
are removed. Standard output logprob tokens and bytes remain encrypted.
Response IDs, model identifiers, usage counts, and completion controls remain visible.

For encrypted requests in every version, upstream HTTP and SSE errors use a
fixed message and safe status/type information.

## Compatibility

V1/v2 select the extended field policy with `X-Encrypt-All-Fields`; non-empty
protected strings must decrypt successfully. Without that flag, legacy
extended fields keep their existing behavior.
V3 requires support in the model proxy and in anything else on the request path
that reads these headers or fields.
Clients must not downgrade to an older protocol version on failure.

For v1-v3, a replay with the original reply key can still be processed; its
response is encrypted to that key. Replay prevention and authentication of
other request metadata are provided by Version 4.

The [protocol test vectors](../tests/fixtures/e2ee-v3.json) contain public test keys
and independent AES-GCM/libsodium ciphertexts. Their format is shared with the
test fixtures in all four SDKs.
