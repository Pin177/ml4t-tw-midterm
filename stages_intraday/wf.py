"""Walk-forward 共用：fold 定義、時期回測串接、參數高原、配對 bootstrap（methodology 10.9）。"""
import numpy as np
import pandas as pd

import common as C
import engine as E
import s10_baseline as base

DATA_START = pd.Timestamp("2025-12-15")
TEST_MONTHS = pd.period_range("2026-02", "2026-07", freq="M")
FOLDS = [dict(fold=k + 1, test_start=p.start_time, test_end=p.end_time.normalize() + pd.Timedelta(hours=23))
         for k, p in enumerate(TEST_MONTHS)]


def month_starts(a, b):
    """a（含）到 b（不含）之間每個月的起點，第一個月以後才當內層驗證月。"""
    return [p.start_time for p in pd.period_range(a, b - pd.Timedelta(days=1), freq="M")]


def backtest(bars, accept, a, b, costs=None):
    """a ≤ t < b 的 K 棒；accept：以翻多 K 棒為索引的 bool（None = 全收）。"""
    b_ = bars[(bars.index >= a) & (bars.index < b)]
    return base.run_baseline(b_, accept, costs=costs)


def chain(results):
    r = pd.concat([E.daily_returns(x) for x in results])
    eq = C.CAPITAL * (1 + r).cumprod()
    return r, eq


def chained_stats(results):
    r, eq = chain(results)
    t = pd.concat([x.trades for x in results if len(x.trades)], ignore_index=True) \
        if any(len(x.trades) for x in results) else pd.DataFrame()
    out = dict(total_return=eq.iloc[-1] / C.CAPITAL - 1, sharpe=C.daily_sharpe(r),
               mdd_daily=float((eq / eq.cummax().clip(lower=C.CAPITAL) - 1).min()),
               days=len(r), trades=len(t))
    if len(t):
        out.update(win_rate=(t["pnl"] > 0).mean(), avg_R=t["R"].mean(), trades_per_day=len(t) / len(r),
                   cost_total=t["cost"].sum(), gross_pnl=t["gross_pnl"].sum(),
                   eod_exits=int(t["exit_reason"].str.startswith("eod").sum()))
    return out, r


def plateau(table, params, value="sharpe", n_col="trades", min_n=1):
    """相鄰組合 = 只有一個參數差一格。分數 = 自己與相鄰組合 value 的平均；交易數 < min_n 不能被選。"""
    grids = {p: sorted(table[p].unique()) for p in params}
    pos = {p: {v: i for i, v in enumerate(grids[p])} for p in params}
    key = {tuple(r[p] for p in params): r[value] for _, r in table.iterrows()}
    scores = []
    for _, r in table.iterrows():
        vals = [r[value]]
        for p in params:
            for d in (-1, 1):
                k = pos[p][r[p]] + d
                if 0 <= k < len(grids[p]):
                    nb = tuple(grids[q][k] if q == p else r[q] for q in params)
                    if nb in key:
                        vals.append(key[nb])
        scores.append(np.mean(vals))
    table = table.assign(plateau=scores)
    ok = table[table[n_col] >= min_n]
    if ok.empty:
        return table, None
    best = ok.sort_values(["plateau", n_col], ascending=[False, False]).iloc[0]
    return table, best


def paired_bootstrap(r_a, r_b, n_boot=2000, block=5, seed=0):
    """日報酬配對區塊 bootstrap：Sharpe(a) − Sharpe(b) 與平均日報酬差的 95% 區間。"""
    d = pd.concat([r_a, r_b], axis=1, keys=["a", "b"]).fillna(0.0).to_numpy()
    n = len(d)
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    sd, md = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        st = rng.integers(0, n - block + 1, size=k)
        s = np.concatenate([d[j:j + block] for j in st])[:n]
        sd[i] = E.sharpe_np(s[:, 0]) - E.sharpe_np(s[:, 1])
        md[i] = (s[:, 0] - s[:, 1]).mean()
    obs = E.sharpe_np(d[:, 0]) - E.sharpe_np(d[:, 1])
    return dict(sharpe_diff=obs, sharpe_diff_lo=np.percentile(sd, 2.5), sharpe_diff_hi=np.percentile(sd, 97.5),
                mean_diff_bp=(d[:, 0] - d[:, 1]).mean() * 1e4,
                mean_diff_lo_bp=np.percentile(md, 2.5) * 1e4, mean_diff_hi_bp=np.percentile(md, 97.5) * 1e4)


class Prep:
    """訓練集中位數補值，需要時標準化。"""

    def __init__(self, scale=True):
        self.scale = scale

    def fit(self, X):
        self.med = X.median()
        Z = X.fillna(self.med).fillna(0.0)
        self.mu, self.sd = Z.mean(), Z.std(ddof=0).replace(0, 1)
        return self

    def __call__(self, X):
        Z = X.fillna(self.med).fillna(0.0)
        return ((Z - self.mu) / self.sd if self.scale else Z).to_numpy(float)
