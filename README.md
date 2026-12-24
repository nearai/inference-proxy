# vllm-proxy-rs

Rust proxy for vLLM/sglang inference engines running in GPU TEE environments. Adds Intel TDX + NVIDIA GPU attestation and cryptographic signing (ECDSA secp256k1 + Ed25519) to standard OpenAI-compatible API endpoints.

Rewrite of [nearai/vllm-proxy](https://github.com/nearai/vllm-proxy) (Python).

## Features

- **Dual signing** — every response is signed with both ECDSA (EIP-191, secp256k1) and Ed25519. Signatures are cached and retrievable per chat ID.
- **TEE attestation** — generates Intel TDX quotes via [dstack-sdk](https://github.com/Dstack-TEE/dstack) and NVIDIA GPU evidence via Python subprocess.
- **Backend-agnostic** — works with any OpenAI-compatible backend (vLLM, sglang, etc.).
- **Streaming support** — SSE streams are hashed incrementally and signed on completion.
- **In-memory cache** — moka-based TTL cache for signatures (no Redis dependency).

## Endpoints

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| GET | `/` | No | Health check |
| GET | `/version` | No | Proxy version |
| GET | `/v1/metrics` | No | Backend metrics passthrough |
| GET | `/v1/models` | No | Backend models passthrough |
| POST | `/v1/chat/completions` | Yes | Chat completions (streaming + non-streaming) |
| POST | `/v1/completions` | Yes | Text completions |
| POST | `/v1/embeddings` | Yes | Embeddings |
| POST | `/v1/tokenize` | Yes | Tokenization (no signing) |
| POST | `/v1/rerank` | Yes | Reranking (at most 4,096 `documents`; more is a `400` before dispatch). Concurrent requests are limited: by default 2 per Cloud API organization + workspace, 16 for all Cloud API keys, 16 shared by the config tokens (`VLLM_PROXY_RERANK_MAX_INFLIGHT_*`); over the limit is a `429` with `Retry-After` before dispatch (counted in `inference_proxy_rerank_refused_total{limit}`) |
| POST | `/v1/score` | Yes | Scoring |
| POST | `/v1/privacy/classify` | Yes | Privacy classification |
| POST | `/v1/images/generations` | Yes | Image generation. A top-level key outside the supported list (`IMAGE_GENERATION_FIELDS`) is a 400 |
| POST | `/v1/images/edits` | Yes | Image editing (multipart). A form field outside the supported list (`IMAGE_EDIT_FORM_FIELDS`) is a 400 |
| POST | `/v1/audio/transcriptions` | Yes | Audio transcription (multipart). A form field outside the supported list (`AUDIO_TRANSCRIPTION_FORM_FIELDS`) is a 400 |
| GET | `/v1/signature/{chat_id}` | Yes | Retrieve cached signature |
| GET | `/v1/attestation/report` | No | TEE attestation report. Cached reports remain available when fresh requests are at capacity. |
| POST | `/internal/gpu_evidence` | Trusted token | Sibling-proxy GPU evidence |

All other paths return `404` locally. They are never forwarded to the backend
inference engine.

## Error Handling

All error responses use the OpenAI-compatible JSON format:

```json
{"error": {"message": "...", "type": "...", "param": null, "code": null}}
```

### Proxy-generated errors

| Status | Type | When |
|--------|------|------|
| 400 | `bad_request` | Invalid JSON, bad parameters |
| 401 | `unauthorized` | Invalid or missing Bearer token |
| 404 | `not_found` | Signature chat ID not found |
| 413 | `payload_too_large` | Request body exceeds size limit |
| 429 | `rate_limited` | Per-IP rate limit exceeded |
| 500 | `server_error` | Internal proxy error (details hidden from client) |

### Upstream errors (vLLM/sglang)

Named routes (`/v1/chat/completions`, `/v1/completions`, etc.) pass through the backend error body verbatim, preserving the original status code.

Common upstream errors:

| Status | Type | Example message |
|--------|------|-----------------|
| 400 | `BadRequestError` | `"This model's maximum context length is 2048 tokens. However, you requested 4374 tokens"` |
| 400 | `BadRequestError` | `"temperature must be non-negative, got -0.5"` |
| 400 | `BadRequestError` | `"Stream options can only be defined when 'stream=True'"` |
| 400 | `BadRequestError` | `"please provide at least one prompt"` |
| 400 | `BadRequestError` | `"auto tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set"` |
| 404 | `Not Found` | `"The model 'gpt-5' does not exist"` |
| 422 | `Bad Request` | Pydantic validation details (field type mismatches) |
| 500 | `InternalServerError` | `"Internal server error"` (GPU OOM, engine crash) |
| 501 | `NotImplementedError` | `"Tool usage is only supported for Chat Completions API"` |

### Logging and privacy

All upstream errors are logged with structured fields for diagnostics:

```
WARN request{request_id=abc-123 method=POST path=/v1/chat/completions}:
  Backend returned non-success status
  upstream_status=400 upstream_url=http://vllm:8000/v1/chat/completions
  error_message="This model's maximum context length is 2048 tokens..."
  error_type=BadRequestError
```

**What is logged**: HTTP status codes, backend URLs, error messages (token counts, parameter names), error types, request IDs.

**One line per request.** A successful inference request logs `request completed` (ids, tokens, duration, `auth_path`, `tenant_context`, `caller`). Any other request on an inference, signature, attestation, OHTTP or internal route logs exactly one of:

- `request finished`: the response was sent and no `request completed` line was written (an error status, or a route without a completion line). Fields: `status`, `duration_ms`, `request_bytes` (from `Content-Length`), `outcome` (`complete`, or `body_error` when the body failed while sent), the route pattern, the method and the identity below. Signature and attestation lookups log it only for an error status.
- `request cancelled`: the client went away before the response (`phase="before_response"`) or while its body was being sent (`phase="during_response"`), with `elapsed_ms` and the identity below.

Both lines carry `org_id`, `workspace_id`, `auth_path`, `ingress_route`, `tenant_context` and `caller` once auth has passed, and nothing taken from the request's content, headers, query string or raw path. The `request` span gets the bounded labels only (`auth_path`, `tenant_context`, `caller`), so other lines do not gain tenant ids. When the backend was sent a request id other than `request_id` (the Cloud API key path), the completion, finish, cancel and `Backend returned non-success status` lines also carry it as `upstream_request_id`: a server-generated UUID that the backend logs as its own `request_id`, so the two join even when the request failed. Health, metrics, version, model-list and OHTTP key routes, and unmatched paths, log neither line. `active_connections` counts a request until its response body is sent or dropped.

**Missing tenant.** A request authenticated with a config token on a customer route (chat, completions, embeddings, rerank, score, tokenize, privacy classification, images, audio) that sends no `X-Org-Id` is counted in `inference_proxy_requests_without_tenant_total{route, ingress_route, caller}` and is never refused. A WARN `Trusted request on a customer route has no org id` is written at most once a minute per route and caller, with `suppressed` = how many it stands for. Callers labeled `probe` (or `probe-…`, `probe_…`, see `TOKEN_LABELS`) are not counted.

**What is never logged**: Request bodies, response bodies, prompt content, user messages, completion text.

## Configuration

All configuration is via environment variables:

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `MODEL_NAME` | Yes | — | Model name for cache key namespacing |
| `TOKEN` | Yes | — | Bearer token for API authentication |
| `TOKEN_LABELS` | No | unset | Comma-separated caller label for each `TOKEN` entry, in the same order (e.g. `cloud-api,gateway,probe`). The matched token's label is the request's `caller` on the completion line and on the `inference_proxy_completed_requests_total`, `inference_proxy_input_tokens*` and `inference_proxy_request_duration_seconds` series. Unset: every token is `unlabeled`. A label is 1-32 lowercase letters, digits, `-` or `_`, never a token; the count must match `TOKEN` or startup fails. `api_key` (Cloud API key requests), `unknown` and `unlabeled` are reserved |
| `VLLM_BASE_URL` | No | `http://localhost:8000` | Backend base URL |
| `VLLM_BACKEND_URLS` | No | `VLLM_BASE_URL` | Comma-separated base URLs of the backend pool. With several, a request goes to the healthy backend with the fewest requests in flight, unless conversation affinity or a replica hint picks another, and a health checker runs |
| `HEALTH_CHECK_INTERVAL_SECS` / `HEALTH_CHECK_TIMEOUT_SECS` / `HEALTH_CHECK_MAX_FAILURES` | No | `5` / `3` / `3` | Pool health checker: seconds between rounds, seconds one probe may take, and the consecutive failures that take a backend out. One success brings it back. It probes `VLLM_BACKEND_HEALTH_PATH` and runs only with several backends |
| `VLLM_DATA_PARALLEL_SIZE` | No | unset | Number of independent vLLM DP engines in one backend. When set, assigns new chat conversations round-robin and keeps append-only turns on the same rank via `X-data-parallel-rank`, improving local prefix-cache reuse without trusting a client-supplied rank. Requires exactly one backend URL. |
| `VLLM_BACKEND_CONVERSATION_AFFINITY` | No | `false` | With several `VLLM_BACKEND_URLS`, keep append-only chat conversations on the backend that served their first turn (same salted conversation digest as the DP affinity above) so multi-turn prompts reuse that engine's prefix cache instead of being re-prefilled after every least-connections switch. New conversations still go to the least-loaded healthy backend; an unhealthy pinned backend is skipped. Applies to the exact and alias `/v1/chat/completions` routes; other routes keep least-connections. Mutually exclusive with `VLLM_DATA_PARALLEL_SIZE`. |
| `VLLM_BACKEND_AFFINITY_MAX_IMBALANCE` | No | `8` | Load-balance guard for the affinity above: when the pinned backend has more than this many extra in-flight requests over the least-loaded healthy backend, the turn goes to the least-loaded backend and the conversation is re-pinned there. It also bounds a trusted `x-nearai-replica` hint (see below). |
| `RATE_LIMIT_TRUSTED_PROXIES` | No | empty | Comma-separated proxy IPs or CIDRs for per-client rate limits. By default clients are keyed by socket peer. Behind a reverse proxy, list each trusted hop and configure it to append the observed peer to X-Forwarded-For or overwrite X-Real-IP. The first untrusted hop from the right is the client. |
| `RATE_LIMIT_NO_TRUST_PROXY` | No | `false` | Ignore forwarding headers even when trusted proxies are configured. |
| `DEV` | No | `false` | Dev mode (random signing keys instead of KMS) |
| `GPU_NO_HW_MODE` | No | `false` | Use canned GPU evidence |
| `CHAT_CACHE_EXPIRATION` | No | `1200` | Signature cache TTL in seconds |
| `VLLM_PROXY_MAX_REQUEST_SIZE` | No | `10485760` | Max JSON request body (bytes) |
| `VLLM_PROXY_MAX_IMAGE_REQUEST_SIZE` | No | `52428800` | Max image request body (bytes) |
| `VLLM_PROXY_MAX_AUDIO_REQUEST_SIZE` | No | `104857600` | Max audio request body (bytes) |
| `OHTTP_BUFFER_BUDGET_BYTES` | No | `268435456` | Shared payload bytes for OHTTP requests and buffered standard responses. Capacity exhaustion returns 429. Allow additional memory for decoding and encryption. |
| `OHTTP_MAX_RESPONSE_BYTES` | No | `33554432` | Maximum inner response body for standard OHTTP. Larger responses require chunked OHTTP. |
| `VLLM_PROXY_IMAGE_VALIDATION_DISABLED` | No | `false` | Disable pre-dispatch image URL/data validation |
| `VLLM_PROXY_IMAGE_VALIDATION_TIMEOUT_SECS` | No | `5` | Per-fetch timeout and semaphore acquire deadline for validation |
| `VLLM_PROXY_IMAGE_VALIDATION_MAX_BYTES` | No | `8192` | Max fetched/decode-head bytes used for image sniffing |
| `VLLM_PROXY_IMAGE_VALIDATION_MAX_CONCURRENCY` | No | `8` | Global concurrent outbound image-validation fetches |
| `VLLM_PROXY_IMAGE_VALIDATION_ALLOW_PRIVATE_HOSTS` | No | `false` | Permit private/loopback image hosts for trusted deployments/tests |
| `VLLM_PROXY_IMAGE_VALIDATION_ALLOWED_DOMAINS` | No | empty; Gemma-4 defaults to `prod-files-secure.s3.us-west-2.amazonaws.com` | Exact remote `image_url` host allowlist enforced before fetch and on every redirect hop. When unset, falls back to `VLLM_ALLOWED_MEDIA_DOMAINS`; set explicitly to an empty string to disable the proxy-side domain restriction |
| `VLLM_ALLOWED_MEDIA_DOMAINS` | No | empty | vLLM-compatible media-domain allowlist used by the proxy only when `VLLM_PROXY_IMAGE_VALIDATION_ALLOWED_DOMAINS` is unset |
| `VLLM_PROXY_IMAGE_VALIDATION_REJECT_NON_RGB` | No | `false` (`1` forces strict mode) | Gemma-4 defaults to rejecting observed one-channel PNG/JPEG crash inputs; set `1` to reject broader non-RGB PNG/JPEG classes |
| `VLLM_PROXY_MAX_KEEPALIVE` | No | `100` | Connection pool max idle per host |
| `VLLM_PROXY_STREAM_IDLE_TIMEOUT_SECS` | No | `0` (disabled) | Maximum idle time between upstream SSE chunks after the first client-visible generation-progress event. It does not cap queueing, prefill, or a metadata-only assistant-role event (vLLM may emit that before hidden reasoning). When enabled, internally reassembled JSON fails with 504; native streams terminate with a body error. EOF without `[DONE]` is also treated as incomplete |
| `LISTEN_PORT` | No | `8000` | Server listen port |
| `LISTEN_ADDR` | No | `0.0.0.0` | Interface to bind |
| `RATE_LIMIT_PER_SECOND` / `RATE_LIMIT_BURST_SIZE` | No | `100` / `200` | Requests per second and burst of one client IP; beyond them a request gets 429 `rate_limited` |
| `CLOUD_API_URL` | No | unset | Cloud API base URL: `sk-` keys are checked with `POST /v1/check_api_key`, and the usage of their requests is reported |
| `CLOUD_API_USAGE_TOKEN` | No | unset | Bearer of the usage reports (`POST {CLOUD_API_URL}/v1/internal/usage`). Without it they are skipped with an error log. A report is sent once, off the request path and with a 5 s timeout; it is not retried, and shutdown does not wait for it |
| `VLLM_BACKEND_HEALTH_PATH` | No | `/health` | Path probed by the pool health checker and `/healthz` |
| `ATTESTATION_MAX_INFLIGHT` | No | `5` | Maximum fresh public attestation requests per process, including requests waiting for GPU collection. At capacity the endpoint returns 429 with `Retry-After: 2`. Must be positive. |
| `NON_TEE_DEPLOYMENT` | No | `false` | This proxy runs outside a TEE: `/healthz` skips the dstack probe, the attestation cache refresh is not started, and `/v1/attestation/report`, `/v1/signature/{id}`, `/internal/gpu_evidence` return 404 |
| `VLLM_PROXY_PRIORITY_LOWER_FIRST` | No | `false` | The engine runs the lowest `priority` first (vLLM `--scheduling-policy priority`): the proxy writes the negated value, so `X-NearAI-Priority` keeps one meaning (higher = more important) on SGLang and vLLM. Leave off for SGLang |
| `VLLM_PROXY_PRIORITY_SIZE_TIERS` | No | unset (off) | Size bonus on the engine `priority`, `MAX_TOKENS:BONUS,...,*:BONUS` (e.g. `16000:10,65536:5,*:0`; estimated prompt tokens, ascending, inclusive; bonus 0-99; last entry `*`; malformed = startup error). Engine value = caller value × 100 + bonus, then `VLLM_PROXY_PRIORITY_LOWER_FIRST` negation, so among requests with the same caller value short prompts run first, and none outranks a higher caller value. Set it only for an engine that runs priority scheduling; see [Request priority](#request-priority) |
| `VLLM_PROXY_MAP_QUEUE_FULL_TO_429` | No | `false` | Rewrite the engine's admission rejection (503: SGLang "The request queue is full." / "aborted by a higher priority request"; vLLM `--max-num-queued-reqs` / `--max-num-queued-tokens` "The engine is currently busy…" / "…prefill token backlog limit") to 429 with `Retry-After: 2` and type `overloaded`. Leave off when the caller acts on the 503 itself, for example by retrying on another backend |
| `VLLM_PROXY_ALLOWED_ORG_IDS` | No | empty | Organizations whose cloud-api keys may use this deployment (comma-separated ids from `/v1/check_api_key`); other valid keys get 403 (counted in `cloud_api_org_allowlist_rejections_total`). Empty = everyone. Config-token callers are not gated |
| `VLLM_PROXY_REJECTED_CONTENT_PART_TYPES` | No | empty | Comma-separated content part types refused with 400 before media inlining on all forwarded JSON routes. Non-null media keys match by modality, so `video_url` covers `video_url`, `input_video` and `video` regardless of the part's `type`. |
| `VLLM_PROXY_DISABLED_ROUTES` | No | empty | Comma-separated POST route paths from `routes::POST_ROUTES` (for example `/v1/audio/transcriptions,/v1/images/edits`) omitted from the router. Disabled paths return 404 without buffering the request body or dispatching upstream (including inner OHTTP loopback requests). Unknown paths, or `/ohttp` while `OHTTP_ENABLED` is set, fail startup. |
| `VLLM_PROXY_STRICT_REQUEST_MODEL` | No | off | A body `model` must be `MODEL_NAME` byte for byte (404 `model_not_found` otherwise, 400 for a non-string; a missing `model` is still served), on chat, completions, the JSON routes and the `model` field of the multipart routes. Off, the process serves its one model whatever the body says |
| `VLLM_PROXY_BACKEND_LORA` | No | unset | SGLang with `--enable-lora`: the adapter that `MODEL_NAME` stands for, set as `lora_path` on the chat, completions and embeddings bodies forwarded to the engine. Requires `VLLM_PROXY_STRICT_REQUEST_MODEL=1` (startup fails otherwise). Independent of both, a request carrying `lora_path`, `lora_id` or `lora_name` (a form field on the multipart routes) is always a 400 |
| `VLLM_PROXY_REQUEST_GUARD` | No | on | Request field guard (`src/request_guard.rs`) on every route that forwards a JSON body (chat, completions, tokenize, embeddings, rerank, score, privacy classify, images/generations; `src/forward_body.rs`) and on the fields of the multipart routes (images/edits, audio/transcriptions): out-of-bounds fields are a 400 `invalid_request_error` with `param` set, engine-internal fields are stripped, and `/v1/images/generations` forwards only `IMAGE_GENERATION_FIELDS`. Chat, completions and tokenize get the sampling rules too. `0` turns all of it off (the multipart form-field lists are separate and stay on); for each limit below, `0` turns that rule off. Each POST route declares in `routes::POST_ROUTES` whether its body takes this step |
| `VLLM_PROXY_MAX_TOP_LOGPROBS` | No | `20` | Max `top_logprobs`, and `logprobs` when it is a number |
| `VLLM_PROXY_MAX_N` | No | `8` | Max `n` (chat, completions) |
| `VLLM_PROXY_MAX_LOGIT_BIAS_ENTRIES` / `VLLM_PROXY_MAX_LOGIT_BIAS_VALUE` | No | `300` / `100` | Max `logit_bias` entries and `\|value\|`; keys must be token ids, values finite |
| `VLLM_PROXY_MAX_STOP_SEQUENCES` / `VLLM_PROXY_MAX_STOP_SEQUENCE_CHARS` | No | `16` / `1024` | Max `stop` entries and characters per entry |
| `VLLM_PROXY_MAX_STOP_TOKEN_IDS` | No | `64` | Max `stop_token_ids` entries; each must be a non-negative token id |
| `VLLM_PROXY_VOCAB_SIZE` | No | unset | Token ids in `logit_bias`, `stop_token_ids`, `allowed_token_ids` and inputs sent as token ids (`prompt`, embeddings `input`, rerank and score inputs, `label_token_ids`) must be below this (unset: below 2^31) |
| `VLLM_PROXY_MAX_MODEL_NAME_CHARS` | No | `256` | Max characters in `model` (also the multipart `model` field) |
| `VLLM_PROXY_MAX_CONTENT_PART_UUID_CHARS` | No | `256` | Max characters in a content part `uuid` |
| `VLLM_PROXY_STRIP_CONTENT_PART_UUIDS` | No | on | Remove caller-supplied `uuid` keys from content parts and nested media objects before dispatch |
| `VLLM_PROXY_MAX_IMAGE_N` | No | `10` | Image routes: max `n` |
| `VLLM_PROXY_MAX_IMAGE_SIDE` | No | `2048` | Image routes: max width and height in `size` |
| `VLLM_PROXY_MAX_IMAGE_STEPS` | No | `100` | Image routes: max `num_inference_steps` |
| `VLLM_PROXY_MAX_REGEX_NESTED_PRODUCT` | No | `64` | Structured-output regexes (also JSON-schema `pattern`): max outer bound × variable-range bound nested inside it; an unbounded outer repeat around a variable-range one is refused |
| `VLLM_PROXY_MAX_REGEX_STAR_REPEAT` | No | `32` | Structured-output regexes: max bound of a group that contains `*`, `+` or `{m,}` |
| `VLLM_PROXY_MAX_REGEX_BOUND` | No | `10000` | Structured-output regexes: max single repeat bound |
| `VLLM_PROXY_MAX_REGEX_CHARS` | No | `8192` | Structured-output regexes: max pattern length |
| `VLLM_PROXY_ALLOW_GRAMMAR` | No | off | Forward EBNF grammars (`grammar`, `ebnf`, `guided_grammar`, including a grammar format inside a structural tag); off = 400. The structured-output checks also apply inside `structured_outputs.structural_tag`, which vLLM parses as JSON; a value there that the proxy cannot parse as JSON is a 400 |
| `VLLM_PROXY_REJECT_LOCAL_MEDIA_URLS` | No | on | Media URLs must be http, https or data, on every route that forwards a JSON body: the `image_url`, `input_image`, `image`, `image_pil`, `audio_url`, `video_url` and `video` keys of chat content parts (whatever their `type`), of chat messages in embeddings `input`, of embeddings items and of rerank/score inputs (`src/media_refs.rs`). Independent of `VLLM_PROXY_INLINE_MEDIA` |
| `VLLM_PROXY_INLINE_MEDIA` | No | off | The proxy downloads every http(s) image and audio URL in those same places, on every route that forwards a JSON body, and forwards `data:` URLs, so the engine never fetches a URL (`src/media_inline.rs`). Fail closed: an item that cannot be fetched, is too large or is not a supported format, a remote video, a media value that is not a URL and any other scheme are a 400, and a body that would still hold a non-`data:` media URL is refused. The fetch refuses loopback, private, link-local and other non-public addresses (literal or resolved, on every redirect hop) and honors `VLLM_PROXY_IMAGE_VALIDATION_ALLOWED_DOMAINS`. Limits (shared by all routes): `VLLM_PROXY_INLINE_MEDIA_TIMEOUT_SECS` (10), `_DEADLINE_SECS` (30), `_MAX_ITEMS` (32), `_MAX_IMAGE_BYTES` (10 MiB), `_MAX_AUDIO_BYTES` (25 MiB), `_MAX_TOTAL_BYTES` (50 MiB), `_MAX_IMAGE_PIXELS` (25M), `_MAX_REDIRECTS` (3), `_MAX_CONCURRENCY` (32) |
| `VLLM_PROXY_STRIPPED_REQUEST_FIELDS` | No | see `DEFAULT_STRIPPED_FIELDS` | Top-level keys (and form fields) removed before dispatch. Default: `kv_transfer_params`, `ec_transfer_params`, `vllm_xargs`, `multi_modal_uuids`, `session_params`, `mm_hashes`, `return_hidden_states`, `custom_logit_processor`. Set to replace the list; empty = none. Not separately configurable (on with the guard): `min_tokens` <= `max_tokens`, `logprob_start_len` >= -1, `top_k` of -1 or 0 to 2^31-1, finite sampling floats |
| `VLLM_BACKEND_CONNECT_FAILOVER` | No | `false` | Retry a chat/completions request once on another healthy backend when the connection to the chosen one fails before anything was sent; the unreachable backend leaves the rotation until the health checker sees it again and a pinned conversation follows the request. HTTP errors, queue-full included, are never retried. Metric: `backend_failover_total{outcome}` (`retried`, `exhausted`, `refused`) |
| `VLLM_BACKEND_MAX_INFLIGHT` | No | `0` (unbounded) | At most this many chat/completions requests in flight per backend; other routes are not counted. When no healthy backend is below the bound the request is refused with 429 `overloaded` and `Retry-After` instead of being sent, so the limit is a refusal, not slower streams. Unlike unbounded placement, it never falls back to an unhealthy backend. Size it at the concurrency where the engine's per-token latency is still acceptable, with the engine's `--max-num-seqs` at or above it. Metrics: `admission_rejections_total{reason="host_share"}` for refused requests, `admission_selection_failures_total{requested_tier="base",tier="fallback",reason}` for failed selections (`no_healthy`, `host_limit`, `reservation_contention`, `backpressure`, `mixed`) |
| `VLLM_IMAGES_URL` | No | `{base}/v1/images/generations` | Override images endpoint |
| `VLLM_IMAGES_EDITS_URL` | No | `{base}/v1/images/edits` | Override image edits endpoint |
| `VLLM_TRANSCRIPTIONS_URL` | No | `{base}/v1/audio/transcriptions` | Override transcriptions endpoint |
| `VLLM_RERANK_URL` | No | `{base}/v1/rerank` | Override rerank endpoint |
| `VLLM_PROXY_RERANK_MAX_INFLIGHT_PER_WORKSPACE` | No | `2` | Concurrent `/v1/rerank` requests one Cloud API organization + workspace may run; more is a `429` with `Retry-After` before dispatch. At least 1 |
| `VLLM_PROXY_RERANK_MAX_INFLIGHT_DIRECT` | No | `16` | Concurrent `/v1/rerank` requests all Cloud API keys together may run. At least 1 |
| `VLLM_PROXY_RERANK_MAX_INFLIGHT_TRUSTED` | No | `16` | Concurrent `/v1/rerank` requests all config tokens together may run. At least 1. `DIRECT + TRUSTED` is the most the rerank engine is asked to run at once: keep it within the concurrency the engine serves at an acceptable latency |
| `VLLM_SCORE_URL` | No | `{base}/v1/score` | Override score endpoint |
| `REPLICA_STATE_REDIS_URL` | No | unset (feature off) | Redis URL for opt-in signed host-frame state publishing |
| `REPLICA_STATE_HOST_ID` | Yes, if the URL is set | — | Host identifier used in Redis keys and every published frame |
| `REPLICA_STATE_REDIS_CA_CERT` | No | unset | PEM CA the Redis TLS certificate chains to (`rediss://` only); used for Redis instead of the system trust store. Literal `\n` accepted |
| `REPLICA_STATE_INTERVAL_MS` | No | `500` | Publish interval in ms; must be within `200..=2000` (otherwise the feature is disabled with an error) |

`x-nearai-replica: <index>` (the backend's position in `VLLM_BACKEND_URLS`) is honoured only from callers using the proxy's `TOKEN` (same as `X-NearAI-Priority`), under the guard above. It is ignored for API-key callers. Metrics: `placement_hint_honored_total`, `placement_hint_overridden_total{reason}`.

Some variables are refused: when one of `UNSUPPORTED_SETTINGS` (`src/config.rs`) is set to anything but an off value (such as empty, `0`, `false`, `no` or `off`), the proxy does not start, and the error names the variable.

### Request priority

The proxy sets `priority` on every chat/completions body and discards the client's value. It is the `X-NearAI-Priority` header (an integer from -1000 to 1000, higher = more important) when the caller uses the proxy's `TOKEN`, and 0 for a missing or invalid header and for every other caller. It takes effect when the engine runs priority scheduling: `--enable-priority-scheduling` on SGLang, which ignores the field otherwise, or `--scheduling-policy priority` on vLLM, together with `VLLM_PROXY_PRIORITY_LOWER_FIRST=1` here. `request_priority_total{priority}` counts the caller's values.

`VLLM_PROXY_PRIORITY_SIZE_TIERS` adds a bonus for short prompts, estimated from the body after E2EE decryption: text bytes / 4, tool definitions and tool calls included, plus 1024 tokens per media part and 4 per message; token-id prompts are counted exactly (`src/prompt_estimate.rs`). `request_priority_size_tier_total{tier}` counts requests per tier (its index, `*` last). Without preemption (SGLang `--disable-priority-preemption`) the value only orders the waiting queue and picks which request is displaced when it is full. With preemption, a waiting request preempts a running one when its value is higher by at least `--priority-scheduling-preemption-threshold`. Two different caller values are at least 100 minus the bonus difference apart, so with small bonuses they stay apart by more than any practical threshold.

### Server-side web search

A `/v1/chat/completions` request whose only tool is
`{"type":"web_context_search"}` runs a server-side tool loop against the Brave
LLM Context API. It requires `stream: true` and the variables below; otherwise
it is refused with 400.

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `WEB_CONTEXT_SEARCH_URL` | If web search is used | — | Brave LLM Context endpoint |
| `WEB_CONTEXT_SEARCH_API_KEY` | If web search is used | — | Brave LLM Context API key |
| `BRAVE_LLM_CONTEXT_API_KEY` | No | — | Alias for `WEB_CONTEXT_SEARCH_API_KEY` |
| `AGENT_LOOP_MAX_ITERATIONS` | No | `5` | Caps `web_context_search` tool calls per request |
| `WEB_CONTEXT_SEARCH_TIMEOUT_SECS` | No | `30` | Timeout for one search call |

## Running

```bash
# Dev mode (random signing keys, no TEE required)
DEV=1 MODEL_NAME=my-model TOKEN=secret cargo run

# Production (requires dstack TEE environment)
MODEL_NAME=my-model TOKEN=secret cargo run --release
```

The server listens on `0.0.0.0:8000` by default (configurable via `LISTEN_PORT`).

## Building

The Docker image (`./build-image.sh`) is a slim Ubuntu 22.04 runtime with no vLLM or CUDA; its apt and pip inputs are pinned in `pinned-packages-builder.txt`, `pinned-packages-runtime.txt` and `attestation-constraints.txt` (see the Dockerfile header). To build only the binary:

```bash
cargo build --release
```

The Docker image is built with `./build-image.sh` (or `make build`, which also
loads it into the local Docker daemon as `vllm-proxy-rs:latest`); see
[Reproducible build & verification](#reproducible-build--verification).

## Reproducible build & verification

The published image, `nearaidev/vllm-proxy-rs`, is reproducible: rebuilding a
commit gives the same image digest, bit for bit. External verifiers rely on this
to check that a deployed proxy runs the source it claims to run.

### What external verifiers do

Every deployment pins the proxy image by digest, so each served model runs one
image built from one commit of this repository. For each model, a verifier
records that source commit and then:

1. Checks the image's build provenance. `build.yml` publishes a GitHub artifact
   attestation and a keyless cosign signature for every image it pushes, and
   both name the source commit.
2. Rebuilds the commit from a fresh clone. The only inputs it sets are two
   environment variables, and each image rebuild gets 60 minutes:

   ```bash
   git clone https://github.com/nearai/inference-proxy && cd inference-proxy
   git checkout <commit>
   ENABLE_NV_ATTESTATION_SDK=1 SOURCE_DATE_EPOCH=0 bash build-image.sh
   tar -xOf oci.tar index.json | jq -r '.manifests[0].digest'   # must equal the deployed digest
   ```

To find the commit behind a published digest:

```bash
gh api /repos/nearai/inference-proxy/attestations/sha256:<hex> \
  --jq '.attestations[0].bundle.dsseEnvelope.payload' | base64 -d \
  | jq -r '.predicate.buildDefinition.resolvedDependencies[0].digest.gitCommit'
```

### The contract

- The command above, run on a fresh clone of a published commit, must produce
  the published digest: today, and when the commit is rebuilt months later.
- **Never add a required build environment variable or argument without
  coordinating with external verifiers first.** Their build environment is
  fixed. A new Dockerfile build arg must default to the value CI builds with.
- `build-image.sh` writes `./oci.tar`, which holds exactly one image manifest,
  and prints its digest. Its default path needs `docker` with buildx, `git`,
  `jq` and `tar`. It must not depend on `skopeo`, which only `--push` uses
  (some verifier environments replace it with a stub). `LOAD_IMAGE=1` also
  loads the image into the local Docker daemon; the digest is the same.
- Check out with umask 022, the default for CI runners and root. A file the
  Dockerfile copies without `--chmod` keeps its checkout mode in the image, so
  a clone made with umask 0002 (the default for many interactive Ubuntu
  accounts) can give a different digest.

### Expected rebuild time

Two things set the rebuild time: the builder stage (Ubuntu packages, Rust
toolchain, cargo build) and the size of the runtime base image, which is
downloaded, unpacked and exported in full. With the vLLM-based runtime image
(September 2026), a rebuild with no cached layers took 4 to 5 minutes on a
24-thread x86_64 machine with a 10 Gbit/s link, and about 7 minutes on our CI
hosts. Downloading and unpacking the 12.5 GB base took about 1.5 minutes, in
parallel with the builder stage, and writing the 12.5 GB archive 1.3 to 2
minutes. Slow package mirrors add minutes, and shared, busy hosts have needed
close to 30 minutes. The verifier-parity job below reports the time of every
rebuild in its run summary and warns above 30 minutes.

### How CI checks it

`reproducible-build.yml` runs on every merge to `main` that touches a build
input, weekly on `main` (Mondays 03:00 UTC, to catch drift in the archives and
registries the build reads), and on manual dispatch:

- two builds in parallel, normally on two different hosts, and two in a row on
  one host, whose archives must be identical byte for byte;
- a verifier-parity rebuild: a fresh `git clone` of the commit under umask 022,
  `env -i PATH=… HOME=… ENABLE_NV_ATTESTATION_SDK=1 SOURCE_DATE_EPOCH=0 bash build-image.sh`
  with a 60-minute limit, digest read from `index.json`;
- every digest must match the others and the digest `build.yml` published for
  the same commit (read from its one successful `Reproducible Docker Image`
  job, and for `main` also from the `staging-<date>-<sha>` tag on Docker Hub).
  Auxiliary `Security audit` checks are excluded because they have no
  downloadable logs;
- a pins guard: one build runs with `LOAD_IMAGE=1`, and every committed
  `pinned-packages-*.txt` must equal the package list that build installed.

Failures on `main` post an alert to Slack. To check a branch before merging,
dispatch `build.yml` on it first (so there is a published digest to compare
with), then `reproducible-build.yml`:

```bash
gh workflow run build.yml --ref <branch> -R nearai/inference-proxy
gh workflow run reproducible-build.yml --ref <branch> -R nearai/inference-proxy
```

### Hermetic inputs and how to bump them

Everything the build downloads is pinned; the Dockerfile header describes each
pin. Every bump changes the image digest, which is expected: bump in a pull
request and dispatch `reproducible-build.yml` on its branch.

| Input | Pinned in | How to bump |
|---|---|---|
| Base images | `FROM …@sha256:` lines in `Dockerfile` | Replace the digest (`docker buildx imagetools inspect <image>:<tag>`), then regenerate the pin files. |
| Ubuntu packages | `UBUNTU_SNAPSHOT` in `Dockerfile`, plus the pin files | Pick a snapshot timestamp in the past (`YYYYMMDDTHHMMSSZ`; the service also answers for future timestamps, whose content is not frozen yet), check that `https://snapshot.ubuntu.com/ubuntu/<timestamp>/dists/<suite>/InRelease` exists for every suite the Dockerfile uses, then regenerate the pin files. |
| Pin files | `pinned-packages-*.txt`, one per stage that installs Ubuntu packages | Empty them (`: > pinned-packages-builder.txt`), run `LOAD_IMAGE=1 ENABLE_NV_ATTESTATION_SDK=1 ./build-image.sh`, copy each `pinned-packages-*.resolved.txt` over its committed file, rebuild, and check that `diff -u` between each pair is empty (the CI pins guard runs the same diff). Always use `ENABLE_NV_ATTESTATION_SDK=1`: its package set includes the other one. |
| libnvat | `LIBNVAT_VERSION` in `Dockerfile` | Pick a version listed in NVIDIA's `ubuntu2204` repository index, then regenerate the pin files. |
| rustup | `RUSTUP_VERSION`, `RUSTUP_INIT_SHA256` in `Dockerfile` | Take the version from `https://static.rust-lang.org/rustup/release-stable.toml`, download `rustup-init` for it, hash it yourself and compare with the published `rustup-init.sha256`. |
| Rust toolchain | `--default-toolchain` in `Dockerfile` | Change the version. Published toolchain releases never change. |
| NVIDIA apt keyring | `CUDA_KEYRING_SHA256` in `Dockerfile` | `sha256sum` of the new `cuda-keyring` .deb. |
| Python packages | `NV_ATTESTATION_SDK_VERSION`, `NV_PPCIE_VERIFIER_VERSION` in `Dockerfile`, `attestation-constraints.txt` | Regenerate the constraints with the recipe in the file header. |
| Rust crates | `Cargo.lock` (with checksums) | `cargo update`. |
| BuildKit | `BUILDKIT_IMAGE` in `build-image.sh` (tag and digest) | BuildKit versions serialize layers differently, so a new version also changes the digest. |

### What the Ubuntu snapshot pin guarantees

- The snapshot service keeps each dated archive immutable:
  `https://snapshot.ubuntu.com/ubuntu/<timestamp>` serves the Ubuntu archive
  as it was at that time, and apt checks every package it downloads against
  that snapshot's indexes, which are signed with Ubuntu's archive key.
  Installing from the same timestamp gives the same versions and the same files.
- The committed exact versions are the second check. apt holds every package at
  the version listed in `pinned-packages-*.txt` (pin priority 1001): it installs
  that version or fails, never another one, and the CI pins guard compares what
  was installed with the committed list.

All APT stages use up to five command attempts, with 30-, 60-, 120- and
240-second waits between attempts and 30-second HTTP/HTTPS timeouts, on top of
APT's own per-file retries, so a snapshot.ubuntu.com outage of a few minutes
does not fail the build. Exhausted retries, incomplete package indexes, missing
packages and checksum mismatches still fail the build.

What it does not guarantee:

- Availability. If the snapshot service stops serving a timestamp, commits that
  use it can no longer be rebuilt. The build fails; it does not silently
  produce a different image. The same holds for the base images on Docker Hub,
  crates.io, the Rust release server, NVIDIA's repository and PyPI.
- Byte identity beyond the archive signatures. The pin files record versions,
  not package hashes: we trust the snapshot service to keep serving the same
  signed indexes for a timestamp, and the rebuilt digest is the final check.
- Inputs outside the snapshot. NVIDIA's apt repository has no snapshot service
  (libnvat is pinned to an exact version; if NVIDIA dropped it, older commits
  would stop building). Python packages are pinned by version, not by hash, and
  a project can add files to an existing version. The throwaway `ca-bootstrap`
  stage installs `ca-certificates` from the live Ubuntu archive, but only its CA
  bundle is used, to reach the snapshot over TLS, and nothing from that stage
  reaches the image. Any stage that still installs from the live archive is
  called out in the Dockerfile header.

## Testing

```bash
cargo test
```

The suite includes unit tests for signing, cache, config, errors,
attestation helpers, SSE parsing, and integration tests
with wiremock mock backends for cryptographic signature verification,
multipart endpoints, streaming completions, E2EE, and web tools.

## Project Structure

```
src/
  lib.rs              # Public module exports, AppState, request ID middleware
  main.rs             # Entry point, server startup, graceful shutdown
  config.rs           # Env var configuration
  error.rs            # AppError -> OpenAI-style JSON error responses
  types.rs            # SignedChat, AttestationReport, SignatureResponse
  signing.rs          # ECDSA (secp256k1) + Ed25519 signing, key derivation
  attestation.rs      # TDX + GPU attestation report generation
  cache.rs            # moka in-memory cache with TTL
  proxy.rs            # Generic proxy helpers (JSON, streaming SSE, multipart)
  auth.rs             # Bearer token auth extractor
  routes/
    mod.rs            # Router assembly
    health.rs         # GET /, GET /version
    chat.rs           # POST /v1/chat/completions
    completions.rs    # POST /v1/completions
    passthrough.rs    # embeddings, rerank, score, images, audio, tokenize
    signature.rs      # GET /v1/signature/{chat_id}
    attestation.rs    # GET /v1/attestation/report
    metrics.rs        # GET /v1/metrics, GET /v1/models
tests/
  integration.rs      # Integration tests with wiremock
```

## Signing

Every signed response produces a `SignedChat` cached by response ID:

```json
{
  "text": "{sha256_request}:{sha256_response}",
  "signature_ecdsa": "0x{r}{s}{v}",
  "signing_address_ecdsa": "0x{ethereum_address}",
  "signature_ed25519": "{hex_signature}",
  "signing_address_ed25519": "{hex_public_key}"
}
```

- **ECDSA**: EIP-191 `personal_sign` format, recoverable secp256k1 signature
- **Ed25519**: Direct message signing, 64-byte signature

`GET /v1/signature/{id}` with a configured `TOKEN` returns any cached signature. With a
Cloud API key (`sk-`) it returns only signatures of responses served to a key of the same
organization and workspace; any other id, including one cached for a `TOKEN` caller,
answers 404 like an unknown id. The cache is per process: a signature is only found on
the instance that served the response.

In production, signing keys are derived from dstack KMS (`DstackClient::get_key`). In dev mode (`DEV=1`), random keys are generated at startup.
