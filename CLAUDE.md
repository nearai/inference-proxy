# CLAUDE.md

## Contribution privacy

Keep contributions, including those prepared with AI agents, focused on the change and how it was tested. Before publishing, review all content and remove any confidential or sensitive information.

## Build & Test

```bash
cargo build --release    # Release build
cargo check              # Fast type-check
cargo test               # Run all tests (116 unit + 77 integration)
cargo test <test_name>   # Run a specific test
cargo fmt                # Format code
```

No special env vars needed for tests — integration tests use wiremock and fixed signing keys.

For changes that touch NVML, the libnvat SDK FFI, dstack TDX, or
proxy-to-proxy contracts (e.g. `/internal/gpu_evidence`), `cargo test`
isn't enough — see [docs/testing-on-cvm.md](docs/testing-on-cvm.md)
for the real-CVM smoke-test recipe (build a branch image with
`gh workflow run build.yml --ref <branch>`, deploy a 2-proxy stack
inside a gpu0X CVM, probe both happy and leader-down paths).

## Architecture

This is a Rust rewrite of [nearai/vllm-proxy](https://github.com/nearai/vllm-proxy). It proxies OpenAI-compatible API requests to a vLLM/sglang backend, adding cryptographic signing and TEE attestation.

**Key flow**: Request arrives -> auth check -> read body -> forward to backend -> hash request+response -> sign with ECDSA+Ed25519 -> cache signature -> return response.

### Module map

- `lib.rs` — `AppState` (shared state via Arc), `request_id_middleware`, public module exports
- `config.rs` — `Config::from_env()`, all env vars loaded at startup
- `signing.rs` — `EcdsaContext` (secp256k1 EIP-191), `Ed25519Context`, `SigningPair`
- `proxy.rs` — `proxy_json_request()`, `proxy_streaming_request()`, `proxy_multipart_request()`, `proxy_simple()` — the core proxy+sign+cache helpers that routes delegate to
- `cache.rs` — `ChatCache` wrapping moka with TTL, key format `{model}:chat:{id}`; each entry records the direct-key owner (`SignatureOwner`: org + workspace, from the request's `UsageReporter` via `proxy::signature_owner`). A config `TOKEN` reads every entry, an `sk-` key only its owner's (`SignatureReader`)
- `attestation.rs` — `AttestationCache`, `generate_attestation()`, GPU evidence collection with retry/serialization, dstack TDX quotes
- `auth.rs` — `RequireAuth` axum extractor (validates Bearer token)
- `api_key_cache.rs` — `ApiKeyCache`: coalesces concurrent `sk-` key checks; later requests revalidate so revocation is observed
- `routes/` — thin handlers that parse request, call proxy helpers
- `replica_state/` — opt-in publishing of one signed host frame per tick to Redis (`spawn_replica_state_publisher`)
- `usage_report.rs` — sends a finished usage report to cloud-api in its own task (`submit`): one attempt with a 5 s timeout, never awaited, not even at shutdown
- `backend_pool.rs`, `backend_affinity.rs`, `routes/completion_placement.rs` — the backend pool with its health checker, conversation affinity, and the placement of chat/completions requests
- `model_guard.rs` — what a request may say about the model and LoRA adapter that serve it (`VLLM_PROXY_STRICT_REQUEST_MODEL`, `VLLM_PROXY_BACKEND_LORA`), and the form-field and image-key allowlists
- `prompt_estimate.rs` — estimated prompt tokens of a chat or completions body, for `VLLM_PROXY_PRIORITY_SIZE_TIERS`

### Important patterns

- `dstack-sdk` is on crates.io now (was previously a git dependency). Path: `dstack_sdk::dstack_client::DstackClient`
- `generate_attestation()` takes `AttestationParams` struct + optional `&AttestationCache`
- Attestation nonces are cryptographically bound to GPU evidence and TDX quotes — cannot cache across different nonces
- Nonce-less attestation requests can be cached (caller accepts whatever nonce we generate)
- GPU evidence collection spawns a Python subprocess calling NVIDIA's `cc_admin.collect_gpu_evidence_remote()` — serialized behind a semaphore to avoid NVML driver contention
- `reqwest::multipart::Part::mime_str()` consumes self — use `.expect()` not `?` in chains
- Streaming uses `tokio::spawn` + `mpsc` channel: background task hashes chunks and signs on stream completion
- `strip_empty_tool_calls` in `routes/chat.rs` is a vLLM bug workaround (still needed as of vLLM v0.15.1)
- `tool_calls::normalize_tool_call_arguments` repairs `tool_calls[].function.arguments` in history (empty, missing, double-encoded, non-object) before dispatch; SGLang otherwise 400s the whole request (nearai/inference-proxy#239)
- Signed text format: `"{model_name}:{sha256_request}:{sha256_response}"` signed by both algos
- `serde_json::to_string` matches Python's `json.dumps(separators=(",",":"))`
- `serde_json` is built with `preserve_order`: a body the proxy parses and re-serializes keeps the caller's key order. Grammar-constrained engines write fields in the order of a schema's `properties`, so sorting them (the default `BTreeMap`) changed what the model generates

### Dependencies to know about

- `futures-util` — needed for `StreamExt` on reqwest byte streams
- `http-body-util` — needed for `BodyExt::frame()` / `BodyExt::collect()` on axum Body
- `k256` — secp256k1 ECDSA with `PrehashSigner` trait from `signature::hazmat`
- `sha3` — Keccak256 for Ethereum address derivation and EIP-191

## Code style

- Run `cargo fmt` before committing
- Error types in `error.rs` produce OpenAI-compatible JSON: `{"error": {"message": ..., "type": ..., "param": null, "code": null}}`
- Internal errors hide details from clients (returns generic "Internal server error")
- Named route upstream errors are passed through verbatim (status code + body)
- `parse_upstream_error()` in `proxy.rs` handles both vLLM flat (`{"message":"..."}`) and nested (`{"error":{"message":"..."}}`) formats
- Log upstream status and a bounded error kind; raw upstream error messages may contain request data
- `request_id_middleware` wraps requests in a tracing span — all log lines automatically include `request_id`, `method`, `path`
- Unit tests live in `#[cfg(test)] mod tests` within each source file
- Integration tests in `tests/integration.rs` use `tower::ServiceExt::oneshot` with wiremock
- When adding fields to `Config` or `AppState`, also update both `build_test_app_*` helpers in `tests/integration.rs`

## Deployment

- Docker image: `nearaidev/vllm-proxy-rs` (published with digest-pinned refs in cvm-conf)
- The image build is reproducible and externally verified: `ENABLE_NV_ATTESTATION_SDK=1 SOURCE_DATE_EPOCH=0 bash build-image.sh` on a fresh clone must produce the digest CI published, and `reproducible-build.yml` checks exactly that. Never add a required build env var or argument without coordinating with external verifiers first. See README "Reproducible build & verification" for the contract, the pinned inputs and how to bump them.
- Deployed via compose files in [nearai/cvm-compose-files](https://github.com/nearai/cvm-compose-files)
- Each proxy instance needs: `MODEL_NAME`, `TOKEN`, `VLLM_BASE_URL`, `TLS_CERT_PATH`
- Optional: `CLOUD_API_URL` (enables usage reporting + `sk-` API key auth via cloud-api), `LOG_FORMAT=json` (structured JSON logs)
- Pre-dispatch image validation is enabled by default for chat-completions image inputs. `VLLM_PROXY_IMAGE_VALIDATION_DISABLED=1` disables it. Tunables: `VLLM_PROXY_IMAGE_VALIDATION_TIMEOUT_SECS` (default 5), `VLLM_PROXY_IMAGE_VALIDATION_MAX_BYTES` (8192), `VLLM_PROXY_IMAGE_VALIDATION_MAX_CONCURRENCY` (8), `VLLM_PROXY_IMAGE_VALIDATION_ALLOW_PRIVATE_HOSTS` (default off), `VLLM_PROXY_IMAGE_VALIDATION_ALLOWED_DOMAINS` (exact remote `image_url` host allowlist checked before fetch and on every redirect; falls back to `VLLM_ALLOWED_MEDIA_DOMAINS` when unset; Gemma-4 defaults to `prod-files-secure.s3.us-west-2.amazonaws.com`; explicitly set empty to disable the proxy-side domain restriction), `VLLM_PROXY_IMAGE_VALIDATION_REJECT_NON_RGB` (default off; `1` forces strict non-RGB PNG/JPEG rejection. Gemma-4 model names still auto-reject observed one-channel PNG/JPEG crash inputs).
- `VLLM_PROXY_INLINE_MEDIA=1` (default off, `media_inline.rs`): the proxy downloads every http(s) image and audio URL in a forwarded JSON body and forwards `data:` URLs, so the engine can run with no route out. Every route that forwards a JSON body runs it with the field rules through `forward_body::prepare` (chat runs the two halves separately); `routes::POST_ROUTES` declares each POST route's body handling, and media is found by key, whatever the part `type`, in chat parts, embeddings inputs and rerank/score inputs (`media_refs.rs`). Fail closed: a remote item that can't be fetched, is too large or isn't JPEG/PNG/WebP/GIF (images) or WAV/MP3/FLAC/OGG/WebM/M4A (audio) is a 400, and so are any video (remote or `data:`), a value that is not a URL and any other scheme. `input_audio` and `data:` image/audio items only get the size caps. Runs before image validation and reuses its fetch client, host rules and domain allowlist. Limits: `VLLM_PROXY_INLINE_MEDIA_TIMEOUT_SECS` (10, per item including redirects), `_DEADLINE_SECS` (30, per request), `_MAX_ITEMS` (32), `_MAX_IMAGE_BYTES` (10 MiB), `_MAX_AUDIO_BYTES` (25 MiB), `_MAX_TOTAL_BYTES` (50 MiB), `_MAX_IMAGE_PIXELS` (25M, from the header; an image whose size cannot be read is refused), `_MAX_REDIRECTS` (3), `_MAX_CONCURRENCY` (32). Inlining grows the forwarded body, so pair it with a larger `VLLM_PROXY_MAX_REQUEST_SIZE` only if clients send large inline media themselves.
- `ATTESTATION_CACHE_TTL` (default 300s) — TTL for cached nonce-less attestation reports; background refresh runs at half-TTL
- `DSTACK_SOCKET_PATH` (default `/var/run/dstack.sock`) — probed by `GET /healthz` so upstream load balancers (e.g. model-proxy) can detach this instance when the dstack guest-agent socket is unreachable. `/v1/models` alone won't catch this failure mode — sglang/vLLM keep serving while `/v1/attestation/report` silently 500s. The backend leg of `/healthz` probes `/health` (not `/v1/models`) since `/v1/models` serializes against the OpenAI request loop and can stall for >1s during prefill, producing spurious 503s on otherwise-healthy hosts.
- Image base: slim Ubuntu 22.04 runtime, no vLLM/CUDA; apt and pip inputs pinned in `pinned-packages-builder.txt`, `pinned-packages-runtime.txt` and `attestation-constraints.txt` (bump procedure in the Dockerfile header)

### Outside a TEE

The proxy can also run outside a CVM in front of several engines. The pool is
static (`VLLM_BACKEND_URLS`), and every policy is opt-in; without them the
proxy behaves as it does in a CVM. README documents each variable:

- `NON_TEE_DEPLOYMENT` (404s the attestation, signature and GPU-evidence
  routes; `/healthz` skips dstack), `VLLM_BACKEND_HEALTH_PATH`,
  `HEALTH_CHECK_*`, `LISTEN_ADDR`
- `VLLM_BACKEND_CONNECT_FAILOVER` (one retry on another backend, only when the
  connection itself fails), `VLLM_PROXY_MAP_QUEUE_FULL_TO_429`,
  `VLLM_PROXY_REJECTED_CONTENT_PART_TYPES`, `VLLM_PROXY_ALLOWED_ORG_IDS`
- `VLLM_BACKEND_MAX_INFLIGHT` bounds `Backend::completion_conns`, which counts
  only chat/completions requests placed by the reserving selection.
  `active_conns` counts every request and is the least-connections signal. A
  bounded selection never picks an unhealthy backend; an unbounded one does
  when all are unhealthy. A refusal at placement answers `Retry-After: 1`, a
  refused fail-over `Retry-After: 2`; the metric names, label values and log
  target of a refusal are fixed.

Request priority (`priority.rs`, no configuration): every chat/completions body
gets `priority` set by the proxy — the `X-NearAI-Priority` header value for
callers using the config `TOKEN`, 0 for everyone else; client values are
discarded. `VLLM_PROXY_PRIORITY_SIZE_TIERS` adds a bonus for short prompts, and
`VLLM_PROXY_PRIORITY_LOWER_FIRST` negates the result for vLLM.

`Config::from_env()` refuses a setting of `UNSUPPORTED_SETTINGS` (`config.rs`)
that is not off. When dropping support for a setting, add it to that list:
ignoring it would silently run something else than what was configured.

### Cloud API integration

- `CLOUD_API_URL` enables two features: (1) `sk-live-`/`sk-test-` API key validation via `POST /v1/check_api_key` (concurrent requests can share one in-flight check; a later request revalidates the key, `api_key_cache.rs`), (2) fire-and-forget usage reporting via `POST /v1/internal/usage`
- Usage reporting is in `proxy.rs`: `spawn_usage_report()` posts to `/v1/internal/usage` with the shared `CLOUD_API_USAGE_TOKEN` as Bearer and the subject identity (org/workspace/api_key_id, from the `/v1/check_api_key` response) in the body (`complete_usage_body`). The legacy `sk-`-authenticated `POST /v1/usage` endpoint was removed from cloud-api; if `CLOUD_API_USAGE_TOKEN` (or any identity field) is missing, reporting is **skipped with an error log** — there is no fallback. Failures are logged as warnings. The checked report is serialized once and handed to `usage_report::submit`, which sends it in its own task: one attempt with a 5 s timeout, and nothing awaited at shutdown. The lines it ends with are logged under the target `vllm_proxy_rs::proxy`.
- **MODEL_NAME must exactly match `model_name` in cloud-api's model table** — cloud-api does NOT check model aliases, so a mismatch causes silent 404s on usage reporting
