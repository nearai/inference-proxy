//! Engine prompt-cache namespace (`cache_salt`) for chat/completions bodies.
//!
//! The engine only reuses a cached prefix between requests that carry the same
//! `cache_salt`. The value the engine sees must therefore be chosen by a
//! trusted party, never by the client:
//!
//! - A caller authenticated with the proxy's own config token (`TOKEN`) is a
//!   trusted gateway that sets its own value. When it sends the
//!   `X-NearAI-Cache-Salt` header (for verbatim request-body forwarding), the
//!   proxy writes that value into `cache_salt` after hashing the wire body;
//!   otherwise the body is left as it arrived for backward compatibility.
//! - A caller authenticated with a Cloud API key (`sk-`) always gets a
//!   `cache_salt` set by the proxy, whether or not it sent one. The value is a
//!   SHA-256 digest over a fixed domain string, the authenticated organization
//!   and workspace, and the client's own `cache_salt` if any. The client can
//!   still split its own traffic into separate namespaces, but every value it
//!   can reach is bound to its own organization and workspace.
//!
//! Nothing here is logged or recorded as a metric: neither the identity, nor
//! the client value, nor the digest.

use axum::http::HeaderMap;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::auth::{AuthPath, RequireAuth};
use crate::error::AppError;

/// Body field the engine reads.
pub const CACHE_SALT_FIELD: &str = "cache_salt";

/// Header a trusted gateway may use to pass `cache_salt` without mutating the
/// client's JSON request body before signing.
pub const CACHE_SALT_HEADER: &str = "x-nearai-cache-salt";

/// Maximum accepted length of a trusted `X-NearAI-Cache-Salt` header value.
const MAX_TRUSTED_CACHE_SALT_BYTES: usize = 256;

/// Domain separation for the digest. Bump the version to move every direct
/// caller to a fresh namespace.
const DOMAIN: &[u8] = b"nearai.inference-proxy.direct-cache-salt.v1";

/// Domain separation for combining a trusted gateway namespace header with an
/// E2EE v4 inner client `cache_salt` that the gateway could not inspect.
const GATEWAY_V4_DOMAIN: &[u8] = b"nearai.inference-proxy.gateway-v4-cache-salt.v1";

/// Domain separation for E2EE v4 requests carrying an inner client `cache_salt`
/// without a trusted gateway `X-NearAI-Cache-Salt` header.
const V4_INNER_ONLY_DOMAIN: &[u8] = b"nearai.inference-proxy.v4-inner-cache-salt.v1";

/// Domain separation for per-request TEE-derived fallback isolation when an
/// E2EE v4 request has neither a gateway namespace header nor an inner salt.
const V4_EPHEMERAL_DOMAIN: &[u8] = b"nearai.inference-proxy.v4-ephemeral-cache-salt.v1";

/// Tags for the client's own value, so absent, a string and any other JSON
/// value never hash alike.
const CLIENT_ABSENT: u8 = 0;
const CLIENT_STRING: u8 = 1;
const CLIENT_OTHER_JSON: u8 = 2;

/// Set `cache_salt` on a chat/completions body according to who sent it.
///
/// Trusted config-token callers: if `X-NearAI-Cache-Salt` is present, its
/// validated value overwrites `cache_salt` in the body (so gateways can forward
/// unmodified client wire bytes for signing); otherwise the body is untouched.
/// Cloud API key callers: ignore the header and overwrite `cache_salt` with
/// [`direct_cache_salt`]. A key without an organization or a workspace is
/// refused with [`AppError::BillingUnavailable`], as for usage accounting; the
/// proxy never falls back to a shared namespace.
pub fn apply(
    request_json: &mut Value,
    headers: &HeaderMap,
    auth: &RequireAuth,
) -> Result<(), AppError> {
    apply_with_mode(request_json, headers, auth, None)
}

/// Variant for E2EE v4 requests:
/// - With `X-NearAI-Cache-Salt`: domain-separate the v4 namespace from
///   plaintext/v3 traffic and combine deterministically with any decrypted
///   inner client `cache_salt` so org prefix caching and client partitions are
///   preserved without cross-org leaks.
/// - Without `X-NearAI-Cache-Salt`: never leave the request in an unpartitioned
///   shared cache; hash a supplied inner `cache_salt`, or derive a per-request
///   TEE-secret namespace from `ephemeral_seed`.
pub fn apply_for_e2ee_v4(
    request_json: &mut Value,
    headers: &HeaderMap,
    auth: &RequireAuth,
    ephemeral_seed: Option<&[u8]>,
) -> Result<(), AppError> {
    apply_with_mode(request_json, headers, auth, Some(ephemeral_seed))
}

fn apply_with_mode(
    request_json: &mut Value,
    headers: &HeaderMap,
    auth: &RequireAuth,
    v4_ephemeral_seed: Option<Option<&[u8]>>,
) -> Result<(), AppError> {
    // Pass through only when both trust signals agree; anything else is
    // treated as a direct caller.
    if auth.request_source.auth_path == AuthPath::TrustedConfigToken && auth.cloud_api_key.is_none()
    {
        if let Some(raw) = headers.get(CACHE_SALT_HEADER) {
            let salt = raw
                .to_str()
                .ok()
                .filter(|s| {
                    !s.is_empty()
                        && s.len() <= MAX_TRUSTED_CACHE_SALT_BYTES
                        && s.bytes().all(|b| (0x21..=0x7e).contains(&b))
                })
                .ok_or_else(|| {
                    AppError::BadRequest("Invalid X-NearAI-Cache-Salt header".to_string())
                })?;
            if let Some(body) = request_json.as_object_mut() {
                let effective = if v4_ephemeral_seed.is_some() {
                    gateway_v4_cache_salt(salt, body.get(CACHE_SALT_FIELD))
                } else {
                    salt.to_string()
                };
                body.insert(CACHE_SALT_FIELD.to_string(), Value::String(effective));
            }
        } else if let Some(ephemeral_seed) = v4_ephemeral_seed {
            if let Some(body) = request_json.as_object_mut() {
                let effective = match body.get(CACHE_SALT_FIELD) {
                    None | Some(Value::Null) => v4_ephemeral_cache_salt(ephemeral_seed),
                    Some(client) => v4_inner_only_cache_salt(client),
                };
                body.insert(CACHE_SALT_FIELD.to_string(), Value::String(effective));
            }
        }
        return Ok(());
    }
    let (Some(org), Some(workspace)) = (
        non_empty(auth.org_id.as_deref()),
        non_empty(auth.workspace_id.as_deref()),
    ) else {
        return Err(AppError::BillingUnavailable);
    };
    let Some(body) = request_json.as_object_mut() else {
        return Ok(());
    };
    let salt = direct_cache_salt(org, workspace, body.get(CACHE_SALT_FIELD));
    body.insert(CACHE_SALT_FIELD.to_string(), Value::String(salt));
    Ok(())
}

fn gateway_v4_cache_salt(gateway_salt: &str, client: Option<&Value>) -> String {
    let mut hasher = Sha256::new();
    write_field(&mut hasher, GATEWAY_V4_DOMAIN);
    write_field(&mut hasher, gateway_salt.as_bytes());
    write_client_value(&mut hasher, client);
    hex::encode(hasher.finalize())
}

fn v4_inner_only_cache_salt(client: &Value) -> String {
    let mut hasher = Sha256::new();
    write_field(&mut hasher, V4_INNER_ONLY_DOMAIN);
    write_client_value(&mut hasher, Some(client));
    hex::encode(hasher.finalize())
}

fn v4_ephemeral_cache_salt(ephemeral_seed: Option<&[u8]>) -> String {
    let mut hasher = Sha256::new();
    write_field(&mut hasher, V4_EPHEMERAL_DOMAIN);
    if let Some(seed) = ephemeral_seed {
        write_field(&mut hasher, seed);
    } else {
        let mut fallback = [0u8; 32];
        rand::Rng::fill_bytes(&mut rand::rng(), &mut fallback);
        write_field(&mut hasher, &fallback);
    }
    hex::encode(hasher.finalize())
}

fn write_client_value(hasher: &mut Sha256, client: Option<&Value>) {
    match client {
        None | Some(Value::Null) => hasher.update([CLIENT_ABSENT]),
        Some(Value::String(s)) => {
            hasher.update([CLIENT_STRING]);
            write_field(hasher, s.as_bytes());
        }
        Some(other) => {
            hasher.update([CLIENT_OTHER_JSON]);
            write_field(hasher, other.to_string().as_bytes());
        }
    }
}

/// Hex SHA-256 over the domain, the organization, the workspace and the
/// client's own value. Each variable-length input is length-prefixed so no two
/// different inputs share an encoding. A JSON `null` counts as absent.
pub fn direct_cache_salt(org: &str, workspace: &str, client: Option<&Value>) -> String {
    let mut hasher = Sha256::new();
    write_field(&mut hasher, DOMAIN);
    write_field(&mut hasher, org.as_bytes());
    write_field(&mut hasher, workspace.as_bytes());
    write_client_value(&mut hasher, client);
    hex::encode(hasher.finalize())
}

fn write_field(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.filter(|value| !value.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::{IngressRouteKind, RequestSource, CALLER_API_KEY, CALLER_UNLABELED};
    use serde_json::json;

    fn direct(org: Option<&str>, workspace: Option<&str>) -> RequireAuth {
        RequireAuth {
            cloud_api_key: Some("sk-test-synthetic".to_string()),
            org_id: org.map(str::to_string),
            workspace_id: workspace.map(str::to_string),
            api_key_id: Some("key-1".to_string()),
            request_id: None,
            request_source: RequestSource {
                auth_path: AuthPath::CloudApiKey,
                ingress_route: IngressRouteKind::Missing,
                caller: CALLER_API_KEY,
            },
        }
    }

    fn trusted() -> RequireAuth {
        RequireAuth {
            cloud_api_key: None,
            org_id: None,
            workspace_id: None,
            api_key_id: None,
            request_id: None,
            request_source: RequestSource {
                auth_path: AuthPath::TrustedConfigToken,
                ingress_route: IngressRouteKind::Missing,
                caller: CALLER_UNLABELED,
            },
        }
    }

    fn applied(body: Value, auth: &RequireAuth) -> Value {
        applied_with_headers(body, &HeaderMap::new(), auth)
    }

    fn applied_with_headers(body: Value, headers: &HeaderMap, auth: &RequireAuth) -> Value {
        let mut body = body;
        apply(&mut body, headers, auth).unwrap();
        body
    }

    #[test]
    fn direct_caller_always_gets_a_proxy_value() {
        let auth = direct(Some("org-a"), Some("ws-a"));
        let without = applied(json!({"model": "m"}), &auth);
        let salt = without[CACHE_SALT_FIELD].as_str().unwrap();
        assert_eq!(salt.len(), 64);
        assert!(salt.chars().all(|c| c.is_ascii_hexdigit()));

        let with = applied(json!({"model": "m", "cache_salt": "mine"}), &auth);
        assert_ne!(with[CACHE_SALT_FIELD], "mine");
        assert_ne!(with[CACHE_SALT_FIELD], without[CACHE_SALT_FIELD]);
        // Other fields are untouched.
        assert_eq!(with["model"], "m");
    }

    #[test]
    fn same_client_value_lands_in_different_namespaces_per_tenant() {
        let body = json!({"cache_salt": "shared"});
        let a = applied(body.clone(), &direct(Some("org-a"), Some("ws-1")));
        let b = applied(body.clone(), &direct(Some("org-b"), Some("ws-1")));
        let c = applied(body.clone(), &direct(Some("org-a"), Some("ws-2")));
        assert_ne!(a[CACHE_SALT_FIELD], b[CACHE_SALT_FIELD]);
        assert_ne!(a[CACHE_SALT_FIELD], c[CACHE_SALT_FIELD]);
        assert_ne!(b[CACHE_SALT_FIELD], c[CACHE_SALT_FIELD]);
        // Without a client value too.
        let a = applied(json!({}), &direct(Some("org-a"), Some("ws-1")));
        let b = applied(json!({}), &direct(Some("org-b"), Some("ws-1")));
        assert_ne!(a[CACHE_SALT_FIELD], b[CACHE_SALT_FIELD]);
    }

    #[test]
    fn value_is_stable_for_one_tenant_and_one_client_value() {
        let auth = direct(Some("org-a"), Some("ws-a"));
        let first = applied(json!({"cache_salt": "s1"}), &auth);
        let again = applied(json!({"cache_salt": "s1"}), &auth);
        let other = applied(json!({"cache_salt": "s2"}), &auth);
        assert_eq!(first[CACHE_SALT_FIELD], again[CACHE_SALT_FIELD]);
        assert_ne!(first[CACHE_SALT_FIELD], other[CACHE_SALT_FIELD]);
        // Re-applying the derivation to its own output does not return it.
        let twice = applied(first.clone(), &auth);
        assert_ne!(twice[CACHE_SALT_FIELD], first[CACHE_SALT_FIELD]);
    }

    #[test]
    fn inputs_are_unambiguous() {
        // Moving bytes across a boundary changes the digest.
        assert_ne!(
            direct_cache_salt("ab", "c", None),
            direct_cache_salt("a", "bc", None)
        );
        assert_ne!(
            direct_cache_salt("a", "b", Some(&json!("c"))),
            direct_cache_salt("a", "bc", None)
        );
        // Absent and null are the same; an empty string, a number and its
        // string form are each distinct.
        let absent = direct_cache_salt("o", "w", None);
        assert_eq!(absent, direct_cache_salt("o", "w", Some(&Value::Null)));
        let empty = direct_cache_salt("o", "w", Some(&json!("")));
        let number = direct_cache_salt("o", "w", Some(&json!(1)));
        let number_string = direct_cache_salt("o", "w", Some(&json!("1")));
        assert_ne!(absent, empty);
        assert_ne!(number, number_string);
        assert_ne!(number, absent);
    }

    #[test]
    fn non_string_client_values_are_replaced_not_forwarded() {
        let auth = direct(Some("org-a"), Some("ws-a"));
        for client in [
            json!(null),
            json!(7),
            json!(["x"]),
            json!({"k": "v"}),
            json!(true),
        ] {
            let body = applied(json!({"cache_salt": client.clone()}), &auth);
            let salt = body[CACHE_SALT_FIELD].as_str().unwrap();
            assert_eq!(salt.len(), 64, "{client}");
        }
    }

    #[test]
    fn direct_caller_without_an_owner_is_refused() {
        for auth in [
            direct(None, Some("ws")),
            direct(Some("org"), None),
            direct(Some(""), Some("ws")),
            direct(Some("org"), Some("")),
        ] {
            let mut body = json!({"cache_salt": "mine"});
            assert!(matches!(
                apply(&mut body, &HeaderMap::new(), &auth),
                Err(AppError::BillingUnavailable)
            ));
        }
    }

    #[test]
    fn trusted_caller_body_is_untouched_without_header() {
        for body in [
            json!({"model": "m", "cache_salt": "gateway-derived"}),
            json!({"model": "m"}),
            json!({"model": "m", "cache_salt": null}),
        ] {
            assert_eq!(applied(body.clone(), &trusted()), body);
        }
    }

    #[test]
    fn trusted_caller_header_overwrites_body_cache_salt() {
        let mut headers = HeaderMap::new();
        headers.insert(CACHE_SALT_HEADER, "gateway-salt-123".parse().unwrap());
        for body in [
            json!({"model": "m", "cache_salt": "client-supplied"}),
            json!({"model": "m"}),
            json!({"model": "m", "cache_salt": null}),
        ] {
            let out = applied_with_headers(body, &headers, &trusted());
            assert_eq!(out[CACHE_SALT_FIELD], "gateway-salt-123");
            assert_eq!(out["model"], "m");
        }
    }

    #[test]
    fn trusted_caller_invalid_cache_salt_header_is_rejected() {
        for bad in ["", "   ", "has space", &"a".repeat(257)] {
            let mut headers = HeaderMap::new();
            headers.insert(CACHE_SALT_HEADER, bad.parse().unwrap());
            let mut body = json!({"model": "m", "cache_salt": "client"});
            assert!(
                matches!(
                    apply(&mut body, &headers, &trusted()),
                    Err(AppError::BadRequest(_))
                ),
                "invalid cache_salt header {bad:?} must be rejected"
            );
        }
    }

    #[test]
    fn direct_caller_ignores_cache_salt_header() {
        let mut headers = HeaderMap::new();
        headers.insert(CACHE_SALT_HEADER, "spoofed-salt".parse().unwrap());
        let auth = direct(Some("org-a"), Some("ws-a"));
        let out = applied_with_headers(json!({"model": "m"}), &headers, &auth);
        assert_eq!(
            out[CACHE_SALT_FIELD],
            direct_cache_salt("org-a", "ws-a", None)
        );
    }

    #[test]
    fn mixed_trust_signals_are_treated_as_direct() {
        // A config-token path that somehow carries an API key is not trusted.
        let mut auth = trusted();
        auth.cloud_api_key = Some("sk-test-synthetic".to_string());
        let mut body = json!({"cache_salt": "mine"});
        assert!(matches!(
            apply(&mut body, &HeaderMap::new(), &auth),
            Err(AppError::BillingUnavailable)
        ));
        auth.org_id = Some("org-a".to_string());
        auth.workspace_id = Some("ws-a".to_string());
        let body = applied(json!({"cache_salt": "mine"}), &auth);
        assert_eq!(
            body[CACHE_SALT_FIELD],
            direct_cache_salt("org-a", "ws-a", Some(&json!("mine")))
        );
    }

    #[test]
    fn non_object_body_is_left_alone() {
        let mut body = json!([1, 2]);
        apply(&mut body, &HeaderMap::new(), &direct(Some("o"), Some("w"))).unwrap();
        assert_eq!(body, json!([1, 2]));
    }

    #[test]
    fn v4_with_header_domain_separates_and_combines_inner_salt() {
        let mut headers = HeaderMap::new();
        headers.insert(CACHE_SALT_HEADER, "gateway-org-salt".parse().unwrap());
        let seed_a = [0x11u8; 32];
        let seed_b = [0x22u8; 32];

        let mut no_inner_a = json!({"model": "m"});
        let mut no_inner_b = json!({"model": "m"});
        apply_for_e2ee_v4(&mut no_inner_a, &headers, &trusted(), Some(&seed_a)).unwrap();
        apply_for_e2ee_v4(&mut no_inner_b, &headers, &trusted(), Some(&seed_b)).unwrap();
        // Deterministic per org (preserves prefix caching) and distinct from
        // raw plaintext/v3 gateway header value.
        assert_eq!(no_inner_a[CACHE_SALT_FIELD], no_inner_b[CACHE_SALT_FIELD]);
        assert_ne!(no_inner_a[CACHE_SALT_FIELD], "gateway-org-salt");

        let mut with_inner = json!({"model": "m", "cache_salt": "session-1"});
        apply_for_e2ee_v4(&mut with_inner, &headers, &trusted(), Some(&seed_a)).unwrap();
        assert_ne!(with_inner[CACHE_SALT_FIELD], no_inner_a[CACHE_SALT_FIELD]);
        assert_ne!(with_inner[CACHE_SALT_FIELD], "session-1");
        assert_ne!(with_inner[CACHE_SALT_FIELD], "gateway-org-salt");
    }

    #[test]
    fn v4_without_header_never_leaves_unpartitioned_cache() {
        let headers = HeaderMap::new();
        let seed_a = [0x33u8; 32];
        let seed_b = [0x44u8; 32];

        let mut no_inner_a = json!({"model": "m"});
        let mut no_inner_b = json!({"model": "m"});
        apply_for_e2ee_v4(&mut no_inner_a, &headers, &trusted(), Some(&seed_a)).unwrap();
        apply_for_e2ee_v4(&mut no_inner_b, &headers, &trusted(), Some(&seed_b)).unwrap();
        let salt_a = no_inner_a[CACHE_SALT_FIELD].as_str().unwrap();
        let salt_b = no_inner_b[CACHE_SALT_FIELD].as_str().unwrap();
        assert_eq!(salt_a.len(), 64);
        assert_ne!(salt_a, salt_b);

        let mut with_inner_a = json!({"model": "m", "cache_salt": "client-secret"});
        let mut with_inner_b = json!({"model": "m", "cache_salt": "client-secret"});
        apply_for_e2ee_v4(&mut with_inner_a, &headers, &trusted(), Some(&seed_a)).unwrap();
        apply_for_e2ee_v4(&mut with_inner_b, &headers, &trusted(), Some(&seed_b)).unwrap();
        assert_eq!(
            with_inner_a[CACHE_SALT_FIELD],
            with_inner_b[CACHE_SALT_FIELD]
        );
        assert_ne!(with_inner_a[CACHE_SALT_FIELD], "client-secret");
        assert_ne!(with_inner_a[CACHE_SALT_FIELD], salt_a);
    }
}
