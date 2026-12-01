use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tracing::{debug, info, warn};

use crate::proxy::sanitized_upstream_url_for_logs;

/// A single backend instance (e.g., one vLLM process).
pub struct Backend {
    pub base_url: String,
    pub healthy: AtomicBool,
    /// Every request placed on this backend (least-connections signal).
    pub active_conns: AtomicU32,
    /// Only the chat and text completions placed by a reserving selection
    /// (`VLLM_BACKEND_MAX_INFLIGHT` is applied to this, so embeddings,
    /// images, probes and the like cannot fill it).
    pub completion_conns: AtomicU32,
    pub consecutive_failures: AtomicU32,
}

impl Backend {
    fn new(base_url: String) -> Self {
        Self {
            base_url,
            healthy: AtomicBool::new(true),
            active_conns: AtomicU32::new(0),
            completion_conns: AtomicU32::new(0),
            consecutive_failures: AtomicU32::new(0),
        }
    }

    /// Build a full URL by appending a path to this backend's base URL.
    pub fn url(&self, path: &str) -> String {
        let base = self.base_url.trim_end_matches('/');
        let path = path.trim_start_matches('/');
        if path.is_empty() {
            base.to_string()
        } else {
            format!("{base}/{path}")
        }
    }
}

impl std::fmt::Debug for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Backend")
            .field("base_url", &self.base_url)
            .field("healthy", &self.healthy.load(Ordering::Relaxed))
            .field("active_conns", &self.active_conns.load(Ordering::Relaxed))
            .field(
                "completion_conns",
                &self.completion_conns.load(Ordering::Relaxed),
            )
            .finish()
    }
}

/// RAII guard that decrements the connection counters on drop.
pub struct BackendGuard {
    backend: Arc<Backend>,
    /// The slot was reserved on `completion_conns` too.
    completion: bool,
}

impl BackendGuard {
    pub fn new(backend: Arc<Backend>) -> Self {
        backend.active_conns.fetch_add(1, Ordering::Relaxed);
        Self {
            backend,
            completion: false,
        }
    }

    /// Wrap a slot that `BackendPool::reserve` already took on both
    /// `completion_conns` and `active_conns` (no second increment).
    fn reserved(backend: Arc<Backend>) -> Self {
        Self {
            backend,
            completion: true,
        }
    }

    pub fn backend(&self) -> &Arc<Backend> {
        &self.backend
    }
}

impl Drop for BackendGuard {
    fn drop(&mut self) {
        self.backend.active_conns.fetch_sub(1, Ordering::Relaxed);
        if self.completion {
            self.backend
                .completion_conns
                .fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Why `BackendPool::select_with_preference` chose the backend it did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionOutcome {
    /// Only one backend in the pool.
    Single,
    /// No preference given: plain least-connections.
    New,
    /// The preferred backend was healthy and within the imbalance bound.
    Pinned,
    /// The preferred backend was healthy but too far above the least-loaded one.
    Rebalanced,
    /// The preferred backend was unhealthy.
    Unhealthy,
}

impl SelectionOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            SelectionOutcome::Single => "single",
            SelectionOutcome::New => "new",
            SelectionOutcome::Pinned => "pinned",
            SelectionOutcome::Rebalanced => "rebalanced",
            SelectionOutcome::Unhealthy => "unhealthy",
        }
    }
}

/// Result of a reserving selection: the backend, its stable index in the
/// pool, why it was chosen, and the in-flight slot already taken on it.
pub struct Selection {
    pub backend: Arc<Backend>,
    /// Position of `backend` in the pool (stable for the process lifetime).
    pub index: usize,
    pub outcome: SelectionOutcome,
    pub guard: BackendGuard,
}

/// What a placement may consider besides health and least-connections.
#[derive(Clone, Copy)]
pub struct Policy {
    /// Per-backend bound on the completions in flight (`None` = unbounded).
    pub max_conns: Option<u32>,
}

impl Policy {
    /// Health and least-connections only.
    pub const NONE: Policy = Policy { max_conns: None };
}

/// Minimum attempts to turn a pick into a reservation before giving up; a
/// lost race (another request took the last slot under the bound) picks
/// again, and a burst can lose once per backend, so the pool scales this.
const RESERVE_ATTEMPTS: usize = 16;

/// Pool of backends for the same model, with least-connections selection.
pub struct BackendPool {
    backends: Vec<Arc<Backend>>,
}

impl BackendPool {
    pub fn new(base_urls: Vec<String>) -> Self {
        assert!(!base_urls.is_empty(), "at least one backend URL required");
        let backends = base_urls
            .into_iter()
            .map(|u| Arc::new(Backend::new(u)))
            .collect();
        Self { backends }
    }

    /// Number of backends in the pool.
    pub fn len(&self) -> usize {
        self.backends.len()
    }

    /// Whether the pool is empty (always false — constructor requires ≥1 backend).
    pub fn is_empty(&self) -> bool {
        self.backends.is_empty()
    }

    /// Select a backend using least-connections among healthy backends. If
    /// none is healthy, picks the least-loaded backend anyway. No slot is
    /// reserved; callers create their own `BackendGuard`.
    pub fn select(&self) -> Arc<Backend> {
        let index = self
            .least_index(|_, backend| backend.healthy.load(Ordering::Relaxed))
            .unwrap_or_else(|| {
                self.least_index(|_, _| true)
                    .expect("backends is non-empty")
            });
        self.backends[index].clone()
    }

    /// Least-connections selection with an optional preferred backend; the
    /// returned `Selection` holds the in-flight slot.
    ///
    /// The preferred backend wins when it is healthy and carries at most
    /// `max_imbalance` more in-flight requests than the least-loaded healthy
    /// backend; otherwise selection falls back to plain least-connections. An
    /// index outside the pool is treated as no preference. With every backend
    /// unhealthy the least-loaded one is returned anyway (a probe will re-mark
    /// it; refusing everything would be worse).
    pub fn select_with_preference(
        &self,
        preferred: Option<usize>,
        max_imbalance: u32,
    ) -> Selection {
        self.reserve(preferred, max_imbalance, &Policy::NONE, None, true)
            .expect("unbounded selection always yields a backend")
    }

    /// `select_with_preference` under a `Policy`: only backends that have
    /// fewer than `max_conns` completions in flight. The slot is taken
    /// atomically, so concurrent selections cannot overshoot the bound. A
    /// preferred backend at the bound is treated like an overloaded one and
    /// the turn is rebalanced; `None` when no backend is eligible.
    pub fn select_with_preference_bounded(
        &self,
        preferred: Option<usize>,
        max_imbalance: u32,
        policy: &Policy,
    ) -> Option<Selection> {
        // Without a bound, degrade when every backend is unhealthy; with one,
        // refusing is the point.
        self.reserve(
            preferred,
            max_imbalance,
            policy,
            None,
            policy.max_conns.is_none(),
        )
    }

    /// Least-loaded eligible backend other than `excluded` (connection
    /// fail-over), under the same policy as `select_with_preference_bounded`;
    /// `None` when there is none.
    pub fn select_excluding(&self, excluded: usize, policy: &Policy) -> Option<Selection> {
        if self.backends.len() == 1 {
            return None;
        }
        self.reserve(None, 0, policy, Some(excluded), false)
    }

    /// Whether some backend other than `index` is healthy (fail-over could
    /// go somewhere, the bound aside).
    pub fn has_healthy_other_than(&self, index: usize) -> bool {
        self.backends
            .iter()
            .enumerate()
            .any(|(i, b)| i != index && b.healthy.load(Ordering::Relaxed))
    }

    /// Pick, then take the slot with a compare-and-swap so the bound holds
    /// under concurrency; a lost race picks again. `excluded` is never picked.
    fn reserve(
        &self,
        preferred: Option<usize>,
        max_imbalance: u32,
        policy: &Policy,
        excluded: Option<usize>,
        degrade_when_all_unhealthy: bool,
    ) -> Option<Selection> {
        let attempts = (self.backends.len() * 4).max(RESERVE_ATTEMPTS);
        for _ in 0..attempts {
            let Some((index, outcome)) = self.pick(
                preferred,
                max_imbalance,
                policy,
                excluded,
                degrade_when_all_unhealthy,
            ) else {
                self.record_selection_refusal(policy, excluded, None);
                return None;
            };
            let backend = &self.backends[index];
            // Rust 1.99 renamed this to `try_update`, which is unavailable
            // on the reproducible image build's pinned Rust 1.93 toolchain.
            #[allow(deprecated)]
            let taken = backend.completion_conns.fetch_update(
                Ordering::AcqRel,
                Ordering::Acquire,
                |conns| {
                    policy
                        .max_conns
                        .is_none_or(|max| conns < max)
                        .then(|| conns.saturating_add(1))
                },
            );
            if taken.is_ok() {
                backend.active_conns.fetch_add(1, Ordering::Relaxed);
                return Some(Selection {
                    backend: backend.clone(),
                    index,
                    outcome,
                    guard: BackendGuard::reserved(backend.clone()),
                });
            }
        }
        self.record_selection_refusal(policy, excluded, Some("reservation_contention"));
        None
    }

    /// Count why a bounded selection found no backend. The two tier labels
    /// are constant.
    fn record_selection_refusal(
        &self,
        policy: &Policy,
        excluded: Option<usize>,
        reason: Option<&'static str>,
    ) {
        let Some(max) = policy.max_conns else {
            return;
        };
        let mut healthy = false;
        let mut limited = false;
        // A fail-over takes the backend it excludes out of rotation first,
        // but a health probe can bring it back before this counts.
        let mut excluded_is_healthy = false;
        for (index, backend) in self.backends.iter().enumerate() {
            if !backend.healthy.load(Ordering::Relaxed) {
                continue;
            }
            healthy = true;
            limited |= backend.completion_conns.load(Ordering::Relaxed) >= max;
            excluded_is_healthy |= excluded == Some(index);
        }
        let reason = reason.unwrap_or(match (healthy, limited, excluded_is_healthy) {
            (false, _, _) => "no_healthy",
            (_, true, true) => "mixed",
            (_, true, false) => "host_limit",
            (_, false, true) => "backpressure",
            _ => "reservation_contention",
        });
        metrics::counter!(
            "admission_selection_failures_total",
            "requested_tier" => "base",
            "tier" => "fallback",
            "reason" => reason
        )
        .increment(1);
    }

    /// The selection policy on a snapshot of the counters (no reservation).
    fn pick(
        &self,
        preferred: Option<usize>,
        max_imbalance: u32,
        policy: &Policy,
        excluded: Option<usize>,
        degrade_when_all_unhealthy: bool,
    ) -> Option<(usize, SelectionOutcome)> {
        let under_bound = |backend: &Backend| {
            policy
                .max_conns
                .is_none_or(|max| backend.completion_conns.load(Ordering::Relaxed) < max)
        };
        if self.backends.len() == 1 {
            let only = &self.backends[0];
            let usable = only.healthy.load(Ordering::Relaxed) || degrade_when_all_unhealthy;
            return (usable && under_bound(only)).then_some((0, SelectionOutcome::Single));
        }

        let eligible = |index: usize, backend: &Backend| {
            excluded != Some(index)
                && backend.healthy.load(Ordering::Relaxed)
                && under_bound(backend)
        };
        let least_index = match self.least_index(eligible) {
            Some(index) => index,
            // Everything unhealthy: degrade to the least-loaded backend rather
            // than refusing every request (a probe will re-mark them). Never
            // for a bounded or fail-over selection.
            None if degrade_when_all_unhealthy => {
                self.least_index(|_, backend| under_bound(backend))?
            }
            None => return None,
        };
        let Some(preferred_index) = preferred.filter(|index| *index < self.backends.len()) else {
            return Some((least_index, SelectionOutcome::New));
        };

        let candidate = &self.backends[preferred_index];
        if !candidate.healthy.load(Ordering::Relaxed) {
            return Some((least_index, SelectionOutcome::Unhealthy));
        }
        if !eligible(preferred_index, candidate) {
            return Some((least_index, SelectionOutcome::Rebalanced));
        }
        let within_bound = candidate.active_conns.load(Ordering::Relaxed)
            <= self.backends[least_index]
                .active_conns
                .load(Ordering::Relaxed)
                .saturating_add(max_imbalance);
        if within_bound {
            Some((preferred_index, SelectionOutcome::Pinned))
        } else {
            Some((least_index, SelectionOutcome::Rebalanced))
        }
    }

    /// Index of the backend with the fewest connections among those
    /// `eligible` accepts.
    fn least_index(&self, eligible: impl Fn(usize, &Backend) -> bool) -> Option<usize> {
        self.backends
            .iter()
            .enumerate()
            .filter(|(index, backend)| eligible(*index, backend))
            .min_by_key(|(_, backend)| backend.active_conns.load(Ordering::Relaxed))
            .map(|(index, _)| index)
    }

    /// Select a backend and return (full_url, guard).
    /// The guard tracks active connections and decrements on drop.
    pub fn select_url(&self, path: &str) -> (String, BackendGuard) {
        let backend = self.select();
        let url = backend.url(path);
        let guard = BackendGuard::new(backend);
        (url, guard)
    }

    /// Get a reference to the backends (for health checking).
    pub fn backends(&self) -> &[Arc<Backend>] {
        &self.backends
    }
}

/// Spawn a background health check task that pings each backend periodically.
pub fn spawn_health_check(
    pool: Arc<BackendPool>,
    client: reqwest::Client,
    interval: Duration,
    timeout: Duration,
    max_failures: u32,
    health_path: &str,
) {
    let health_path = health_path.to_string();
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(interval);
        tick.tick().await; // skip immediate first tick
        loop {
            tick.tick().await;
            for backend in pool.backends() {
                let url = backend.url(&health_path);
                let result = client.get(&url).timeout(timeout).send().await;

                match result {
                    Ok(resp) if resp.status().is_success() => {
                        let was_unhealthy = !backend.healthy.load(Ordering::Relaxed);
                        backend.consecutive_failures.store(0, Ordering::Relaxed);
                        backend.healthy.store(true, Ordering::Relaxed);
                        if was_unhealthy {
                            info!(backend = %sanitized_upstream_url_for_logs(&backend.base_url), "Backend recovered");
                        }
                    }
                    Ok(resp) => {
                        let failures =
                            backend.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
                        if failures >= max_failures {
                            let was_healthy = backend.healthy.swap(false, Ordering::Relaxed);
                            if was_healthy {
                                warn!(
                                    backend = %sanitized_upstream_url_for_logs(&backend.base_url),
                                    status = %resp.status(),
                                    failures,
                                    "Backend marked unhealthy"
                                );
                            }
                        } else {
                            debug!(
                                backend = %sanitized_upstream_url_for_logs(&backend.base_url),
                                status = %resp.status(),
                                failures,
                                max_failures,
                                "Backend health check failed"
                            );
                        }
                    }
                    Err(e) => {
                        let failures =
                            backend.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
                        if failures >= max_failures {
                            let was_healthy = backend.healthy.swap(false, Ordering::Relaxed);
                            if was_healthy {
                                warn!(
                                    backend = %sanitized_upstream_url_for_logs(&backend.base_url),
                                    error = %e.without_url(),
                                    failures,
                                    "Backend marked unhealthy"
                                );
                            }
                        } else {
                            debug!(
                                backend = %sanitized_upstream_url_for_logs(&backend.base_url),
                                error = %e.without_url(),
                                failures,
                                max_failures,
                                "Backend health check failed"
                            );
                        }
                    }
                }
            }
            let healthy = pool
                .backends()
                .iter()
                .filter(|b| b.healthy.load(Ordering::Relaxed))
                .count();
            metrics::gauge!("backend_pool_size").set(pool.len() as f64);
            metrics::gauge!("backend_pool_healthy").set(healthy as f64);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_single_backend_always_selected() {
        let pool = BackendPool::new(vec!["http://localhost:8000".to_string()]);
        let b = pool.select();
        assert_eq!(b.base_url, "http://localhost:8000");
    }

    #[test]
    fn test_least_connections_selection() {
        let pool = BackendPool::new(vec![
            "http://b1:8000".to_string(),
            "http://b2:8000".to_string(),
        ]);
        // Simulate b1 having more connections
        set_conns(&pool, 0, 5);
        set_conns(&pool, 1, 1);

        let selected = pool.select();
        assert_eq!(selected.base_url, "http://b2:8000");
    }

    #[test]
    fn test_unhealthy_backend_skipped() {
        let pool = BackendPool::new(vec![
            "http://b1:8000".to_string(),
            "http://b2:8000".to_string(),
        ]);
        pool.backends[0].healthy.store(false, Ordering::Relaxed);

        let selected = pool.select();
        assert_eq!(selected.base_url, "http://b2:8000");
    }

    #[test]
    fn test_all_unhealthy_still_selects() {
        let pool = BackendPool::new(vec![
            "http://b1:8000".to_string(),
            "http://b2:8000".to_string(),
        ]);
        pool.backends[0].healthy.store(false, Ordering::Relaxed);
        pool.backends[1].healthy.store(false, Ordering::Relaxed);
        set_conns(&pool, 0, 3);
        set_conns(&pool, 1, 1);

        let selected = pool.select();
        assert_eq!(selected.base_url, "http://b2:8000");
    }

    fn two_backends() -> BackendPool {
        BackendPool::new(vec![
            "http://b1:8000".to_string(),
            "http://b2:8000".to_string(),
        ])
    }

    #[test]
    fn test_preference_pins_within_imbalance_bound() {
        let pool = two_backends();
        set_conns(&pool, 0, 4);
        set_conns(&pool, 1, 1);

        // 4 <= 1 + 8: the preferred backend keeps the request.
        let selection = pool.select_with_preference(Some(0), 8);
        assert_eq!(selection.index, 0);
        assert_eq!(selection.outcome, SelectionOutcome::Pinned);
        assert_eq!(selection.backend.base_url, "http://b1:8000");
    }

    #[test]
    fn test_preference_rebalances_beyond_imbalance_bound() {
        let pool = two_backends();
        set_conns(&pool, 0, 4);
        set_conns(&pool, 1, 1);

        // 4 > 1 + 2: fall back to least-connections.
        let selection = pool.select_with_preference(Some(0), 2);
        assert_eq!(selection.index, 1);
        assert_eq!(selection.outcome, SelectionOutcome::Rebalanced);
    }

    #[test]
    fn test_preference_skips_unhealthy_backend() {
        let pool = two_backends();
        pool.backends[0].healthy.store(false, Ordering::Relaxed);

        let selection = pool.select_with_preference(Some(0), 8);
        assert_eq!(selection.index, 1);
        assert_eq!(selection.outcome, SelectionOutcome::Unhealthy);
    }

    #[test]
    fn test_no_or_invalid_preference_is_least_connections() {
        let pool = two_backends();
        set_conns(&pool, 0, 2);

        let selection = pool.select_with_preference(None, 8);
        assert_eq!(selection.index, 1);
        assert_eq!(selection.outcome, SelectionOutcome::New);

        let selection = pool.select_with_preference(Some(7), 8);
        assert_eq!(selection.index, 1);
        assert_eq!(selection.outcome, SelectionOutcome::New);
    }

    #[test]
    fn test_single_backend_ignores_preference() {
        let pool = BackendPool::new(vec!["http://b1:8000".to_string()]);
        let selection = pool.select_with_preference(Some(3), 0);
        assert_eq!(selection.index, 0);
        assert_eq!(selection.outcome, SelectionOutcome::Single);
    }

    #[test]
    fn test_backend_guard_tracks_connections() {
        let pool = BackendPool::new(vec!["http://b1:8000".to_string()]);
        assert_eq!(pool.backends[0].active_conns.load(Ordering::Relaxed), 0);

        let guard = BackendGuard::new(pool.backends[0].clone());
        assert_eq!(pool.backends[0].active_conns.load(Ordering::Relaxed), 1);

        drop(guard);
        assert_eq!(pool.backends[0].active_conns.load(Ordering::Relaxed), 0);
    }

    fn bounded(max_conns: u32) -> Policy {
        Policy {
            max_conns: Some(max_conns),
        }
    }

    /// Simulate `n` requests on backend `index` (both counters).
    fn set_conns(pool: &BackendPool, index: usize, n: u32) {
        pool.backends()[index]
            .active_conns
            .store(n, Ordering::Relaxed);
        pool.backends()[index]
            .completion_conns
            .store(n, Ordering::Relaxed);
    }

    #[test]
    fn test_bounded_selection_skips_backends_at_the_share() {
        let pool = two_backends();
        set_conns(&pool, 0, 2);
        set_conns(&pool, 1, 1);
        // Share 2: only b2 has room, and the reservation is taken on it.
        let sel = pool
            .select_with_preference_bounded(None, 8, &bounded(2))
            .unwrap();
        assert_eq!(sel.index, 1);
        assert_eq!(pool.backends()[1].active_conns.load(Ordering::Relaxed), 2);
        drop(sel);
        assert_eq!(pool.backends()[1].active_conns.load(Ordering::Relaxed), 1);
        // A pin on the full backend is rebalanced even within the imbalance bound.
        let sel = pool
            .select_with_preference_bounded(Some(0), 8, &bounded(2))
            .unwrap();
        assert_eq!(sel.index, 1);
        assert_eq!(sel.outcome, SelectionOutcome::Rebalanced);
        drop(sel);
        // Everyone at the share: nothing to pick.
        set_conns(&pool, 1, 2);
        assert!(pool
            .select_with_preference_bounded(Some(1), 8, &bounded(2))
            .is_none());
        assert!(pool
            .select_with_preference_bounded(None, 8, &bounded(2))
            .is_none());
        // Without a bound the same state still selects.
        assert!(pool
            .select_with_preference_bounded(None, 8, &Policy::NONE)
            .is_some());
    }

    #[test]
    fn test_bounded_selection_single_backend() {
        let pool = BackendPool::new(vec!["http://only:8000".to_string()]);
        set_conns(&pool, 0, 3);
        assert!(pool
            .select_with_preference_bounded(None, 0, &bounded(3))
            .is_none());
        let sel = pool
            .select_with_preference_bounded(None, 0, &bounded(4))
            .unwrap();
        assert_eq!(sel.outcome, SelectionOutcome::Single);
        assert_eq!(pool.backends()[0].active_conns.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn test_select_excluding_picks_another_healthy_backend() {
        let pool = two_backends();
        assert_eq!(pool.select_excluding(0, &Policy::NONE).unwrap().index, 1);
        assert_eq!(pool.select_excluding(1, &Policy::NONE).unwrap().index, 0);
        pool.backends()[1].healthy.store(false, Ordering::Relaxed);
        assert!(pool.select_excluding(0, &Policy::NONE).is_none());
        pool.backends()[1].healthy.store(true, Ordering::Relaxed);
        set_conns(&pool, 1, 2);
        assert!(pool.select_excluding(0, &bounded(2)).is_none());
        let single = BackendPool::new(vec!["http://only:8000".to_string()]);
        assert!(single.select_excluding(0, &Policy::NONE).is_none());
    }

    #[test]
    fn test_bounded_reservation_never_overshoots_under_concurrency() {
        let pool = Arc::new(two_backends());
        let bound = 3u32;
        let overshoot = Arc::new(AtomicBool::new(false));
        let handles: Vec<_> = (0..16)
            .map(|_| {
                let pool = pool.clone();
                let overshoot = overshoot.clone();
                std::thread::spawn(move || {
                    for _ in 0..500 {
                        if let Some(sel) =
                            pool.select_with_preference_bounded(None, 8, &bounded(bound))
                        {
                            if sel.backend.completion_conns.load(Ordering::Relaxed) > bound {
                                overshoot.store(true, Ordering::Relaxed);
                            }
                            std::hint::spin_loop();
                            drop(sel);
                        }
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
        assert!(
            !overshoot.load(Ordering::Relaxed),
            "a backend exceeded its share"
        );
        assert_eq!(pool.backends()[0].active_conns.load(Ordering::Relaxed), 0);
        assert_eq!(pool.backends()[1].active_conns.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_reservation_counts_lane_and_total_separately() {
        let pool = two_backends();
        // Other traffic (a plain guard) does not consume the bound.
        let plain = BackendGuard::new(pool.backends()[0].clone());
        let plain2 = BackendGuard::new(pool.backends()[0].clone());
        let sel = pool
            .select_with_preference_bounded(Some(0), 8, &bounded(1))
            .unwrap();
        assert_eq!(sel.index, 0, "the bound applies to completions only");
        assert_eq!(
            pool.backends()[0].completion_conns.load(Ordering::Relaxed),
            1
        );
        assert_eq!(pool.backends()[0].active_conns.load(Ordering::Relaxed), 3);
        drop(sel);
        assert_eq!(
            pool.backends()[0].completion_conns.load(Ordering::Relaxed),
            0
        );
        assert_eq!(pool.backends()[0].active_conns.load(Ordering::Relaxed), 2);
        drop((plain, plain2));
        assert_eq!(pool.backends()[0].active_conns.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_bounded_single_backend_honors_health() {
        let pool = BackendPool::new(vec!["http://only:8000".to_string()]);
        pool.backends()[0].healthy.store(false, Ordering::Relaxed);
        assert!(pool
            .select_with_preference_bounded(None, 0, &bounded(4))
            .is_none());
        // Unbounded: the degradation still serves it.
        assert_eq!(pool.select_with_preference(None, 0).index, 0);
        assert!(!pool.has_healthy_other_than(0));
    }

    #[test]
    fn test_a_burst_across_a_large_pool_finds_every_free_slot() {
        let pool = Arc::new(BackendPool::new(
            (0..40).map(|i| format!("http://b{i}:8000")).collect(),
        ));
        let barrier = Arc::new(std::sync::Barrier::new(40));
        let handles: Vec<_> = (0..40)
            .map(|_| {
                let pool = pool.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    pool.select_with_preference_bounded(None, 8, &bounded(1))
                })
            })
            .collect();
        let selections: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(
            selections.iter().all(|s| s.is_some()),
            "40 requests, 40 backends with share 1: nobody should be refused"
        );
        let mut indexes: Vec<_> = selections
            .iter()
            .map(|s| s.as_ref().unwrap().index)
            .collect();
        indexes.sort_unstable();
        indexes.dedup();
        assert_eq!(indexes.len(), 40);
    }

    #[test]
    fn test_select_url_builds_correct_url() {
        let pool = BackendPool::new(vec!["http://b1:8000".to_string()]);
        let (url, _guard) = pool.select_url("/v1/chat/completions");
        assert_eq!(url, "http://b1:8000/v1/chat/completions");
    }

    #[test]
    fn test_backend_url_handles_trailing_slash() {
        let b = Backend::new("http://b1:8000/".to_string());
        assert_eq!(b.url("/v1/models"), "http://b1:8000/v1/models");
        assert_eq!(b.url(""), "http://b1:8000");
    }

    #[test]
    fn test_only_an_unbounded_selection_degrades_when_all_are_unhealthy() {
        let pool = two_backends();
        for backend in pool.backends() {
            backend.healthy.store(false, Ordering::Relaxed);
        }
        // With the whole pool down, degrading is still better than refusing
        // everything, but not under a bound and never for a fail-over.
        assert!(pool
            .select_with_preference_bounded(None, 8, &Policy::NONE)
            .is_some());
        assert!(pool
            .select_with_preference_bounded(None, 8, &bounded(4))
            .is_none());
        assert!(pool.select_excluding(0, &Policy::NONE).is_none());
    }

    #[test]
    fn test_a_pin_at_the_bound_is_rebalanced() {
        let pool = two_backends();
        set_conns(&pool, 0, 2);
        let sel = pool
            .select_with_preference_bounded(Some(0), 8, &bounded(2))
            .unwrap();
        assert_eq!((sel.index, sel.outcome), (1, SelectionOutcome::Rebalanced));
    }

    #[test]
    fn test_a_bounded_selection_moves_an_unhealthy_pin() {
        let pool = two_backends();
        set_conns(&pool, 0, 2);
        pool.backends()[0].healthy.store(false, Ordering::Relaxed);
        let sel = pool
            .select_with_preference_bounded(Some(0), 8, &bounded(2))
            .unwrap();
        assert_eq!((sel.index, sel.outcome), (1, SelectionOutcome::Unhealthy));
    }

    #[test]
    fn test_a_bound_applies_to_new_conversations_and_failover() {
        let pool = two_backends();
        set_conns(&pool, 0, 2);
        set_conns(&pool, 1, 1);
        let policy = bounded(2);
        let sel = pool
            .select_with_preference_bounded(None, 8, &policy)
            .unwrap();
        assert_eq!((sel.index, sel.outcome), (1, SelectionOutcome::New));
        drop(sel);
        let sel = pool.select_excluding(1, &policy);
        assert!(sel.is_none(), "host 0 is full, host 1 is excluded");
        set_conns(&pool, 0, 0);
        assert_eq!(pool.select_excluding(1, &policy).unwrap().index, 0);
    }

    #[test]
    fn test_under_the_bound_a_pin_is_still_rebalanced_on_imbalance() {
        let pool = two_backends();
        set_conns(&pool, 0, 9);
        let sel = pool
            .select_with_preference_bounded(Some(0), 8, &bounded(100))
            .unwrap();
        assert_eq!((sel.index, sel.outcome), (1, SelectionOutcome::Rebalanced));
    }

    #[test]
    fn test_selection_failures_are_counted_by_reason() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            // Every healthy backend at the bound.
            let pool = two_backends();
            set_conns(&pool, 0, 2);
            set_conns(&pool, 1, 2);
            assert!(pool
                .select_with_preference_bounded(None, 8, &bounded(2))
                .is_none());
            // A fail-over whose excluded backend is healthy again: the other
            // one at the bound, then down.
            assert!(pool.select_excluding(0, &bounded(2)).is_none());
            set_conns(&pool, 0, 0);
            pool.backends()[1].healthy.store(false, Ordering::Relaxed);
            assert!(pool.select_excluding(0, &bounded(2)).is_none());
            // No healthy backend, with and without a fail-over.
            pool.backends()[0].healthy.store(false, Ordering::Relaxed);
            assert!(pool
                .select_with_preference_bounded(None, 8, &bounded(2))
                .is_none());
            assert!(pool.select_excluding(0, &bounded(2)).is_none());
            // Not counted without a bound.
            assert!(pool.select_excluding(0, &Policy::NONE).is_none());
        });
        let rendered = handle.render();
        let mut series: Vec<_> = rendered
            .lines()
            .filter(|line| line.starts_with("admission_selection_failures_total{"))
            .collect();
        series.sort_unstable();
        let count = |reason: &str, n: u32| {
            format!(
                "admission_selection_failures_total{{requested_tier=\"base\",\
                 tier=\"fallback\",reason=\"{reason}\"}} {n}"
            )
        };
        assert_eq!(
            series,
            [
                count("backpressure", 1),
                count("host_limit", 1),
                count("mixed", 1),
                count("no_healthy", 2),
            ]
        );
    }
}
