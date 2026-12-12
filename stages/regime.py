"""Point-in-time market regime labels: a rule layer and an optional HMM layer.

All inputs are one market-level series in strictly increasing time order.
Row t of every output uses data up to and including the close of bar t.
Trade on it from bar t+1 at the earliest: see `to_tradable`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NAMES = {
    ("low", "up"): "calm_up",
    ("high", "up"): "volatile_up",
    ("high", "down"): "volatile_down",
    ("low", "down"): "calm_down",
}


def _check_index(x: pd.Series | pd.DataFrame) -> None:
    if not x.index.is_monotonic_increasing or not x.index.is_unique:
        raise ValueError("index must be strictly increasing; pass one market series at a time")


def past_median(x: pd.Series, min_obs: int) -> pd.Series:
    """Expanding median of observations strictly before each row."""
    return x.expanding(min_periods=min_obs).median().shift(1)


def confirm(raw: pd.Series, k: int) -> pd.Series:
    """Switch state only after k consecutive bars of the new state. Causal. k=1 is off."""
    out, current, candidate, run = [], None, None, 0
    for value in raw:
        if pd.isna(value):
            out.append(None)
            continue
        if current is None:
            current = value
        elif value == current:
            candidate, run = None, 0
        else:
            run = run + 1 if value == candidate else 1
            candidate = value
            if run >= k:
                current, candidate, run = value, None, 0
        out.append(current)
    return pd.Series(out, index=raw.index, dtype=object)


def rule_regime(
    price: pd.Series,
    *,
    bars_per_year: float,
    vol_window: int = 60,
    trend_window: int = 200,
    min_median_obs: int = 252,
    confirm_bars: int = 3,
) -> pd.DataFrame:
    """Volatility (against its own past median) x trend (against its own moving average)."""
    _check_index(price)
    if price.isna().any() or (price <= 0).any():
        raise ValueError("price must be positive and complete; fix gaps upstream")
    ret = np.log(price).diff()
    vol = ret.rolling(vol_window).std() * np.sqrt(bars_per_year)
    threshold = past_median(vol, min_median_obs)
    average = price.rolling(trend_window).mean()
    valid = vol.notna() & threshold.notna() & average.notna()

    vol_raw = pd.Series(np.where(vol >= threshold, "high", "low"), price.index, dtype=object)
    trend_raw = pd.Series(np.where(price > average, "up", "down"), price.index, dtype=object)
    vol_state = confirm(vol_raw.where(valid), confirm_bars)
    trend_state = confirm(trend_raw.where(valid), confirm_bars)
    regime = [NAMES.get(pair) for pair in zip(vol_state, trend_state)]
    return pd.DataFrame(
        {
            "vol": vol,
            "vol_threshold": threshold,
            "trend_gap": price / average - 1,
            "vol_state": vol_state,
            "trend_state": trend_state,
            "regime": pd.Series(regime, price.index, dtype=object),
        }
    )


def fit_hmm(X: np.ndarray, *, n_states: int, n_restarts: int, seed: int, tol: float = 1e-4):
    """Best of several k-means-seeded EM fits, single-threaded so reruns match."""
    from hmmlearn.hmm import GaussianHMM
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    best, best_score = None, -np.inf
    ridge = np.eye(X.shape[1]) * 1e-6
    pooled = np.atleast_2d(np.cov(X.T))
    with threadpool_limits(1):
        for s in range(seed, seed + n_restarts):
            try:
                km = KMeans(n_clusters=n_states, random_state=s, n_init=10).fit(X)
                model = GaussianHMM(
                    n_components=n_states, covariance_type="full", n_iter=200,
                    tol=tol, random_state=s, init_params="st",
                )
                model.means_ = km.cluster_centers_
                groups = [X[km.labels_ == k] for k in range(n_states)]
                model.covars_ = np.array(
                    [(np.atleast_2d(np.cov(g.T)) if len(g) > X.shape[1] else pooled) + ridge
                     for g in groups]
                )
                score = float(model.fit(X).score(X))
            except ValueError:
                continue
            if np.isfinite(score) and score > best_score:
                best, best_score = model, score
    if best is None:
        raise RuntimeError(f"no HMM restart survived on {len(X)} observations")
    return best


def state_order(model, order_by: str | int) -> np.ndarray:
    """Ascending order: 'variance' (trace of covariance) or the mean of column `order_by`."""
    if order_by == "variance":
        return np.argsort([np.trace(c) for c in model.covars_])
    return np.argsort(model.means_[:, order_by])


def filtered_probs(model, X: np.ndarray) -> np.ndarray:
    """P(state_t | x_1..x_t). Never use predict / predict_proba: both read the future."""
    from scipy.special import logsumexp
    from scipy.stats import multivariate_normal

    emission = np.column_stack(
        [multivariate_normal(m, c).logpdf(X) for m, c in zip(model.means_, model.covars_)]
    ).reshape(len(X), -1)
    log_A = np.log(model.transmat_ + 1e-300)
    log_p = np.empty_like(emission)
    for t in range(len(X)):
        prior = (
            np.log(model.startprob_ + 1e-300)
            if t == 0
            else logsumexp(log_p[t - 1][:, None] + log_A, axis=0)
        )
        log_p[t] = prior + emission[t]
        log_p[t] -= logsumexp(log_p[t])
    return np.exp(log_p)


def hmm_regime(
    obs: pd.DataFrame,
    *,
    burnin: int,
    refit_every: int,
    holdout_start=None,
    n_states: int = 2,
    n_restarts: int = 10,
    order_by: str | int = "variance",
    seed: int = 0,
) -> pd.DataFrame:
    """Walk forward: fit on obs[:i], emit filtered probabilities for obs[i:i+refit_every]."""
    _check_index(obs)
    if obs.isna().any().any():
        raise ValueError("drop warm-up rows before calling; gaps break the recursion")
    X = obs.to_numpy(float)
    frozen_at = len(X) if holdout_start is None else int((obs.index < holdout_start).sum())
    out = np.full((len(X), n_states), np.nan)
    model = order = None
    for start in range(burnin, len(X), refit_every):
        if start <= frozen_at or model is None:
            if start > frozen_at:
                raise ValueError("burn-in runs into the holdout")
            model = fit_hmm(X[:start], n_states=n_states, n_restarts=n_restarts, seed=seed)
            order = state_order(model, order_by)
        stop = min(start + refit_every, len(X))
        out[start:stop] = filtered_probs(model, X[:stop])[start:stop][:, order]
    result = pd.DataFrame(out, obs.index, [f"p_state_{k}" for k in range(n_states)])
    p = np.clip(out, 1e-12, 1)
    result["entropy"] = -(p * np.log(p)).sum(axis=1)
    return result


def to_tradable(labels: pd.DataFrame | pd.Series):
    """Row t now holds what was known at the close of bar t-1."""
    return labels.shift(1)


def assert_causal(build, data, cuts=(0.6, 0.8, 0.95)) -> None:
    """Deleting the future must not change the past. Run this on every regime column."""
    full = build(data)
    for cut in cuts:
        n = int(len(data) * cut)
        pd.testing.assert_frame_equal(build(data.iloc[:n]), full.iloc[:n], check_exact=False,
                                      rtol=1e-8, atol=1e-8)


def regime_report(regime: pd.Series) -> pd.DataFrame:
    """Bars, share, episodes and median run length per state."""
    r = regime.dropna()
    run_id = (r != r.shift()).cumsum()
    runs = r.groupby(run_id).agg(["first", "size"])
    table = runs.groupby("first")["size"].agg(bars="sum", episodes="count", median_run="median")
    table["share"] = table["bars"] / len(r)
    return table
