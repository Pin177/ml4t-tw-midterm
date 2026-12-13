"""Stage 3 模型比較：M0–M7，3 個擴展 fold ＋ 內層逐年驗證（methodology 7.4–7.8）。

用法（stages/ 底下）：../.venv/bin/python s32_models.py [--skip-random] [--skip-ablation]
輸出：reports/stage3/models/
"""
import argparse
import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import backtest as bt
import s20_filters as s20
import s30_events as s30
from s31_factors import FOLDS

warnings.filterwarnings("ignore")
OUT = s30.OUT / "models"
SEED = 0
INNER_FIRST_YEAR = 2015  # BTC：內層驗證從 2015 起（訓練至少 2013–2014）
PCTS = [0, 10, 20, 30, 40, 50, 60, 70]
MIN_ACCEPT = 5
CAPITAL, RISK = 1_000_000, 0.01


# ---------------------------------------------------------------- 模型包裝
class Prep:
    """訓練集中位數補值；需要時標準化。"""

    def __init__(self, scale):
        self.scale = scale

    def fit(self, X):
        self.med = X.median().fillna(0.0)  # 訓練期整欄缺值（例如 BTC 2017 前的 ETH）→ 補 0，該欄在訓練中為常數
        Z = X.fillna(self.med)
        self.mu, self.sd = Z.mean(), Z.std(ddof=0).replace(0, 1)
        return self

    def __call__(self, X):
        Z = X.fillna(self.med)
        return ((Z - self.mu) / self.sd if self.scale else Z).to_numpy(float)


class Model:
    """kind: clf（分數 = P(標籤 = 1)，whipsaw 用 1 − P）、reg（分數 = 預測 R）、single（單因子）。"""

    def __init__(self, spec, params, cols):
        self.spec, self.p, self.cols = spec, params, cols

    def fit(self, d):
        X, y = d[self.cols], d[self.spec["label"]].astype(float)
        if self.spec["kind"] == "reg":
            lo, hi = y.quantile(0.05), y.quantile(0.95)
            y = y.clip(lo, hi)
        self.prep = Prep(self.spec.get("scale", False)).fit(X)
        Z = self.prep(X)
        if self.spec["kind"] == "single":
            x = self.prep(d[[self.p["factor"]]])[:, 0] * self.p["dir"]
            self.cut = np.percentile(x, self.p["q"])
            return self
        if self.spec["kind"] == "clf" and y.nunique() < 2:
            self.const = float(y.iloc[0]) if len(y) else 0.5
            self.est = None
            return self
        self.est = self.spec["make"](self.p, Z, y.to_numpy())
        self.est.fit(Z, y.to_numpy())
        return self

    def score(self, d):
        if self.spec["kind"] == "single":
            x = self.prep(d[[self.p["factor"]]])[:, 0] * self.p["dir"]
            return x - self.cut  # ≥ 0 代表通過
        Z = self.prep(d[self.cols])
        if self.spec["kind"] == "clf":
            p = np.full(len(d), self.const) if self.est is None else self.est.predict_proba(Z)[:, 1]
            return 1 - p if self.spec.get("invert") else p
        return self.est.predict(Z)


def tree_make(cls):
    def make(p, Z, y):
        base = cls(max_depth=p["depth"], min_samples_leaf=p["leaf"], max_leaf_nodes=p["nodes"],
                   random_state=SEED)
        alphas = base.cost_complexity_pruning_path(Z, y).ccp_alphas
        alpha = float(np.percentile(alphas, p["ccp_pct"])) if len(alphas) else 0.0
        return cls(max_depth=p["depth"], min_samples_leaf=p["leaf"], max_leaf_nodes=p["nodes"],
                   ccp_alpha=max(alpha, 0.0), random_state=SEED)
    return make


def lgbm(cls_name):
    def make(p, Z, y):
        import lightgbm as lgb
        cls = lgb.LGBMClassifier if cls_name == "clf" else lgb.LGBMRegressor
        return cls(n_estimators=p["trees"], num_leaves=4, max_depth=2, learning_rate=0.05,
                   min_child_samples=p["mcs"], random_state=SEED, verbose=-1, n_jobs=1)
    return make


def rulefit(p, Z, y):
    from imodels import RuleFitRegressor
    return RuleFitRegressor(max_rules=p["rules"], tree_size=4, random_state=SEED)


def grid(**kw):
    keys = list(kw)
    return [dict(zip(keys, v)) for v in itertools.product(*kw.values())]


TREE_GRID = grid(depth=[1, 2, 3], leaf=[5, 8, 12], nodes=[4, 8], ccp_pct=[0, 25, 50])
SPECS = {
    "M1_single": dict(kind="single", label="R", grid=None),
    "M2_logit_A": dict(kind="clf", label="win", scale=True, grid=grid(C=[0.01, 0.1, 1]),
                       make=lambda p, Z, y: LogisticRegression(C=p["C"], max_iter=2000)),
    "M2_logit_B": dict(kind="clf", label="whipsaw_10", invert=True, scale=True, grid=grid(C=[0.01, 0.1, 1]),
                       make=lambda p, Z, y: LogisticRegression(C=p["C"], max_iter=2000)),
    "M2_ridge_C": dict(kind="reg", label="R", scale=True, grid=grid(alpha=[1, 10, 100]),
                       make=lambda p, Z, y: Ridge(alpha=p["alpha"])),
    "M3_tree_A": dict(kind="clf", label="win", grid=TREE_GRID, make=tree_make(DecisionTreeClassifier)),
    "M3_tree_B": dict(kind="clf", label="whipsaw_10", invert=True, grid=TREE_GRID,
                      make=tree_make(DecisionTreeClassifier)),
    "M4_tree_C": dict(kind="reg", label="R", grid=TREE_GRID, make=tree_make(DecisionTreeRegressor)),
    "M5_rf_A": dict(kind="clf", label="win", grid=grid(depth=[2, 3], leaf=[5, 10]),
                    make=lambda p, Z, y: RandomForestClassifier(
                        n_estimators=300, max_depth=p["depth"], min_samples_leaf=p["leaf"],
                        max_features="sqrt", random_state=SEED, n_jobs=1)),
    "M5_rf_C": dict(kind="reg", label="R", grid=grid(depth=[2, 3], leaf=[5, 10]),
                    make=lambda p, Z, y: RandomForestRegressor(
                        n_estimators=300, max_depth=p["depth"], min_samples_leaf=p["leaf"],
                        max_features="sqrt", random_state=SEED, n_jobs=1)),
    "M6_lgbm_A": dict(kind="clf", label="win", grid=grid(trees=[50, 100], mcs=[5, 10]), make=lgbm("clf")),
    "M6_lgbm_C": dict(kind="reg", label="R", grid=grid(trees=[50, 100], mcs=[5, 10]), make=lgbm("reg")),
    "M7_rulefit_C": dict(kind="reg", label="R", grid=grid(rules=[5, 10]), make=rulefit),
}


def single_grid(cols):
    return [dict(factor=c, dir=dr, q=q) for c in cols for dr in (1, -1) for q in [20, 40, 60, 80]]


# ---------------------------------------------------------------- 選擇
def trained(ev, before):
    return ev[(ev["exit_date"] < before) & ev["R"].notna()]


def inner_scores(ev, spec, params, cols, dev_end_year):
    out = []
    for Y in range(INNER_FIRST_YEAR, dev_end_year + 1):
        start = pd.Timestamp(f"{Y}-01-01")
        tr = trained(ev, start)
        pr = ev[(ev["signal_date"].dt.year == Y) & ev["R"].notna()]
        if len(pr) == 0:
            continue
        s = Model(spec, params, cols).fit(tr).score(pr)
        out.append(pr[["signal_date", "R"]].assign(score=s))
    if not out:
        return pd.DataFrame(columns=["signal_date", "R", "score"])
    return pd.concat(out, ignore_index=True)


def thresholds(spec, scores):
    if spec["kind"] == "single":
        return [("rule", 0.0)]
    ts = [(f"p{q}", np.percentile(scores, q)) for q in PCTS]
    if spec["kind"] == "reg":
        ts.append(("zero", 0.0))
    return ts


def select(ev, name, cols, dev_end_year, log):
    spec = SPECS[name]
    configs = single_grid(cols) if spec["kind"] == "single" else spec["grid"]
    best = None
    for ci, params in enumerate(configs):
        sc = inner_scores(ev, spec, params, cols, dev_end_year)
        if len(sc) == 0:
            continue
        for tname, t in thresholds(spec, sc["score"]):
            acc = sc["score"] >= t
            obj = sc.loc[acc, "R"].sum()
            row = dict(model=name, config=ci, params=json.dumps(params), threshold=tname, t=t,
                       inner_n=len(sc), accepted=int(acc.sum()), objective=obj)
            log.append(row)
            if acc.sum() < MIN_ACCEPT:
                continue
            key = (round(obj, 10), -ci, acc.sum())  # 同分：設定較簡單（排在前面）、接受較多
            if best is None or key > best[0]:
                best = (key, params, tname, t, row)
    return best


# ---------------------------------------------------------------- 回測與指標
def engine(ctx, accepted_dates, a, b):
    passed = pd.Series(False, index=ctx["m"].index)
    passed[pd.DatetimeIndex(accepted_dates)] = True
    sig = s20.period_signal(ctx["st"], ctx["seg"], ctx["flip_dn"], passed, a, b)
    return bt.run(ctx["m"].loc[a:b], sig, CAPITAL, RISK)


def chain(eqs):
    r = pd.concat([e.pct_change().fillna(e.iloc[0] / CAPITAL - 1) for e in eqs])
    return CAPITAL * (1 + r).cumprod(), r


def trading_metrics(eq, r, trades, pos, close):
    if trades.empty:
        trades = pd.DataFrame(columns=["pnl", "R", "exit_date", "lots", "entry_price",
                                       "entry_cost", "exit_cost"], dtype=float)
    s = bt.stats(eq, pos, close)
    dn = r[r < 0]
    s["sortino"] = r.mean() / np.sqrt((dn ** 2).mean()) * np.sqrt(bt.ANN) if len(dn) else np.nan
    s["calmar"] = s["cagr"] / -s["max_drawdown"] if s["max_drawdown"] < 0 else np.nan
    c = trades[trades["exit_date"].notna()] if len(trades) else trades
    wins, losses = c["pnl"][c["pnl"] > 0], c["pnl"][c["pnl"] < 0]
    s.update(trades=len(trades), win_rate=(c["pnl"] > 0).mean() if len(c) else np.nan,
             profit_factor=wins.sum() / -losses.sum() if len(losses) else np.nan,
             payoff=wins.mean() / -losses.mean() if len(wins) and len(losses) else np.nan,
             exp_R_per_trade=c["R"].mean() if len(c) else np.nan,
             cost=(trades["entry_cost"].sum() + trades["exit_cost"].sum()) if len(trades) else 0.0)
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    traded = (trades["lots"] * bt.LOT * trades["entry_price"]).sum() * 2 if len(trades) else 0
    s["turnover_per_year"] = traded / eq.mean() / yrs
    return s


def filter_metrics(cand, acc, top_cut):
    c = cand[cand["R"].notna()]
    a = acc.reindex(c.index).fillna(False).astype(bool)
    w = c["R"] > 0
    top = c["R"] >= top_cut
    ws = c["whipsaw_10"] == 1
    return dict(candidates=len(c), accepted=int(a.sum()), acceptance_rate=a.mean(),
                accepted_mean_R=c.loc[a, "R"].mean(), rejected_mean_R=c.loc[~a, "R"].mean(),
                accepted_total_R=c.loc[a, "R"].sum(),
                losing_rejection_rate=(~a[~w]).mean() if (~w).any() else np.nan,
                winning_retention_rate=a[w].mean() if w.any() else np.nan,
                top10_retention=a[top].mean() if top.any() else np.nan, top10_n=int(top.sum()),
                whipsaw_rate_accepted=c.loc[a, "whipsaw_10"].mean(),
                whipsaw_loss_accepted_R=c.loc[a & ws, "R"].sum(),
                whipsaw_loss_all_R=c.loc[ws, "R"].sum())


def pred_metrics(spec, sc):
    d = sc[sc["R"].notna()]
    out = dict(ic=d["score"].corr(d["R"]), rank_ic=d["score"].corr(d["R"], method="spearman"))
    if spec["kind"] == "clf":
        y = d["whipsaw_10"] if spec["label"].startswith("whipsaw") else d["win"]
        p = 1 - d["score"] if spec.get("invert") else d["score"]
        if y.nunique() == 2:
            out.update(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                       brier=brier_score_loss(y, p.clip(0, 1)))
    if spec["kind"] == "reg":
        out.update(mae=(d["score"] - d["R"]).abs().mean(), rmse=np.sqrt(((d["score"] - d["R"]) ** 2).mean()))
    return out


# ---------------------------------------------------------------- 主流程
def run_model(ev, ctx, name, cols, log, keep=None):
    """回傳每個 fold 的接受結果與模型物件。keep：額外記錄（樹規則、重要性）。"""
    spec = SPECS.get(name)
    folds = []
    for fold in FOLDS:
        a, b = pd.Timestamp(fold["test"][0]), pd.Timestamp(fold["test"][1])
        cand = ev[(ev["signal_date"] >= a) & (ev["signal_date"] <= b)]
        if name == "M0":
            folds.append(dict(fold=fold["fold"], cand=cand, acc=pd.Series(True, index=cand.index),
                              score=None, params=None, threshold=None))
            continue
        dev_end_year = pd.Timestamp(fold["dev_end"]).year
        flog = []
        best = select(ev, name, cols, dev_end_year, flog)
        log += [dict(fold=fold["fold"], **r) for r in flog]
        if best is None:
            folds.append(dict(fold=fold["fold"], cand=cand, acc=pd.Series(False, index=cand.index),
                              score=None, params=None, threshold="none"))
            continue
        _, params, tname, t, row = best
        dev = trained(ev, a)
        mdl = Model(spec, params, cols).fit(dev)
        s = pd.Series(mdl.score(cand), index=cand.index)
        folds.append(dict(fold=fold["fold"], cand=cand, acc=s >= t, score=s, params=params,
                          threshold=tname, t=t, inner_objective=row["objective"],
                          inner_accepted=row["accepted"], inner_n=row["inner_n"], model=mdl, dev=dev))
    return folds


def evaluate(ev, ctx, name, folds, top_cut, cost_mult=1.0):
    eqs, trades, poss, rows = [], [], [], []
    old = (bt.FEE, bt.TAX, bt.SLIP_TICKS)
    bt.FEE, bt.TAX, bt.SLIP_TICKS = old[0] * cost_mult, old[1] * cost_mult, int(round(old[2] * cost_mult))
    try:
        for f in folds:
            fold = FOLDS[f["fold"] - 1]
            a, b = pd.Timestamp(fold["test"][0]), pd.Timestamp(fold["test"][1])
            res = engine(ctx, f["cand"].loc[f["acc"], "signal_date"], a, b)
            eqs.append(res.equity)
            trades.append(res.trades.assign(fold=f["fold"]))
            poss.append(res.position)
            mm = ctx["m"].loc[a:b]
            fr = dict(model=name, fold=f["fold"], params=json.dumps(f["params"]), threshold=f["threshold"],
                      **trading_metrics(res.equity, res.equity.pct_change().fillna(res.equity.iloc[0] / CAPITAL - 1),
                                        res.trades, res.position, mm["close"]),
                      **filter_metrics(f["cand"], f["acc"], top_cut))
            if f.get("score") is not None:
                fr.update(pred_metrics(SPECS[name], f["cand"].assign(score=f["score"])))
                fr.update(inner_objective=f["inner_objective"], inner_accepted=f["inner_accepted"],
                          inner_n=f["inner_n"])
            rows.append(fr)
    finally:
        bt.FEE, bt.TAX, bt.SLIP_TICKS = old
    eq, r = chain(eqs)
    tr = pd.concat(trades, ignore_index=True)
    pos = pd.concat(poss)
    close = ctx["m"]["close"].reindex(eq.index)
    allc = pd.concat([f["cand"] for f in folds])
    alla = pd.concat([f["acc"] for f in folds])
    tot = dict(model=name, fold="all", **trading_metrics(eq, r, tr, pos, close),
               **filter_metrics(allc, alla, top_cut))
    sc = [f["cand"].assign(score=f["score"]) for f in folds if f.get("score") is not None]
    if len(sc) == len(folds) and name != "M0":
        tot.update(pred_metrics(SPECS[name], pd.concat(sc)))
    return rows, tot, eq, r, tr


def random_benchmark(ctx, folds, n_draws, cache):
    """每個 fold 隨機接受相同筆數的翻多，用完整回測，串接測試期。"""
    key = tuple(int(f["acc"].sum()) for f in folds)
    if key in cache:
        return cache[key]
    rng = np.random.default_rng(SEED)
    sh, tot = [], []
    for _ in range(n_draws):
        eqs = []
        for f in folds:
            fold = FOLDS[f["fold"] - 1]
            a, b = pd.Timestamp(fold["test"][0]), pd.Timestamp(fold["test"][1])
            k = int(f["acc"].sum())
            pick = rng.choice(f["cand"]["signal_date"].to_numpy(), size=k, replace=False) if k else []
            eqs.append(engine(ctx, pick, a, b).equity)
        eq, r = chain(eqs)
        sh.append(r.mean() / r.std() * np.sqrt(bt.ANN) if r.std() > 0 else 0.0)
        tot.append(eq.iloc[-1] / CAPITAL - 1)
    cache[key] = (np.array(sh), np.array(tot))
    return cache[key]


def block_bootstrap(r_model, r_base, n=2000, block=20):
    d = (r_model - r_base).dropna().to_numpy()
    rm, rb = r_model.to_numpy(), r_base.to_numpy()
    rng = np.random.default_rng(SEED)
    T = len(d)
    nb = int(np.ceil(T / block))
    md, sd = [], []
    for _ in range(n):
        starts = rng.integers(0, T - block + 1, nb)
        ix = np.concatenate([np.arange(s, s + block) for s in starts])[:T]
        md.append(d[ix].mean() * bt.ANN)
        a, b = rm[ix], rb[ix]
        sd.append(a.mean() / a.std() * np.sqrt(bt.ANN) - b.mean() / b.std() * np.sqrt(bt.ANN))
    q = lambda x: np.percentile(x, [2.5, 97.5])
    return dict(ann_return_diff_lo=q(md)[0], ann_return_diff_hi=q(md)[1],
                sharpe_diff_lo=q(sd)[0], sharpe_diff_hi=q(sd)[1])


def explain(name, folds, cols):
    """樹規則、葉節點統計、重要性、係數。"""
    from sklearn.tree import export_text
    rules, leaves, imp = [], [], []
    for f in folds:
        mdl = f.get("model")
        if mdl is None or getattr(mdl, "est", None) is None:
            continue
        est = mdl.est
        if hasattr(est, "tree_"):
            rules.append(f"### {name} fold {f['fold']}  params={f['params']}  threshold={f['threshold']} (t={f['t']:.4f})\n"
                         + export_text(est, feature_names=cols, decimals=4))
            for part, d in [("dev", f["dev"]), ("test", f["cand"][f["cand"]["R"].notna()])]:
                lid = est.apply(mdl.prep(d[cols]))
                g = d.assign(leaf=lid).groupby("leaf")
                st = g.agg(n=("R", "size"), win_rate=("win", "mean"), mean_R=("R", "mean"),
                           whipsaw_rate=("whipsaw_10", "mean"))
                leaves.append(st.reset_index().assign(model=name, fold=f["fold"], part=part))
        if hasattr(est, "feature_importances_"):
            imp.append(dict(model=name, fold=f["fold"], kind="importance",
                            **dict(zip(cols, est.feature_importances_))))
        elif hasattr(est, "coef_"):
            imp.append(dict(model=name, fold=f["fold"], kind="coef",
                            **dict(zip(cols, np.ravel(est.coef_)))))
        elif hasattr(est, "_get_rules"):
            r = est._get_rules()
            r = r[r["coef"] != 0].sort_values("importance", ascending=False)
            rules.append(f"### {name} fold {f['fold']}  params={f['params']}\n"
                         + r[["rule", "coef", "support", "importance"]].to_string(index=False))
    return rules, leaves, imp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-random", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--draws", type=int, default=500)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ev, ctx = s30.build_events()
    cols = s30.FEATURES
    test_c = ev[(ev["signal_date"] >= bt.TEST_START) & ev["R"].notna()]
    top_cut = test_c["R"].quantile(0.9)

    names = ["M0"] + list(SPECS)
    log, fold_rows, tot_rows, eq_all, r_all, trades_all = [], [], [], {}, {}, []
    rules, leaves, imps, chosen = [], [], [], {}
    for name in names:
        folds = run_model(ev, ctx, name, cols, log)
        chosen[name] = folds
        rows, tot, eq, r, tr = evaluate(ev, ctx, name, folds, top_cut)
        fold_rows += rows
        tot_rows.append(tot)
        eq_all[name], r_all[name] = eq, r
        trades_all.append(tr.assign(model=name))
        ru, le, im = explain(name, folds, cols)
        rules += ru
        leaves += le
        imps += im
        print(f"{name:14s} sharpe={tot['sharpe']:.2f} ret={tot['total_return']:.1%} "
              f"acc={tot['acceptance_rate']:.0%} accR={tot['accepted_mean_R']:+.2f} "
              f"top10={tot['top10_retention']:.0%}  ({time.time() - t0:.0f}s)", flush=True)

    tot = pd.DataFrame(tot_rows)
    # 成本加倍（模型與門檻不變）
    for name in names:
        _, t2, _, _, _ = evaluate(ev, ctx, name, chosen[name], top_cut, cost_mult=2.0)
        tot.loc[tot["model"] == name, "sharpe_cost2x"] = t2["sharpe"]
        tot.loc[tot["model"] == name, "total_return_cost2x"] = t2["total_return"]
    # block bootstrap vs M0
    for name in names[1:]:
        for k, v in block_bootstrap(r_all[name], r_all["M0"]).items():
            tot.loc[tot["model"] == name, k] = v
    # 相同接受率的隨機拒絕
    if not a.skip_random:
        cache = {}
        for name in names[1:]:
            sh, rt = random_benchmark(ctx, chosen[name], a.draws, cache)
            row = tot["model"] == name
            tot.loc[row, "random_sharpe_median"] = np.median(sh)
            tot.loc[row, "random_sharpe_p95"] = np.percentile(sh, 95)
            tot.loc[row, "model_sharpe_pctile_vs_random"] = (sh < tot.loc[row, "sharpe"].iloc[0]).mean()
            tot.loc[row, "random_return_median"] = np.median(rt)
            print(f"random {name} done ({time.time() - t0:.0f}s)", flush=True)

    tot.to_csv(OUT / "results_all.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT / "results_by_fold.csv", index=False)
    pd.DataFrame(log).to_csv(OUT / "trial_log.csv", index=False)
    pd.concat(trades_all, ignore_index=True).to_csv(OUT / "test_trades.csv", index=False)
    pd.DataFrame({k: v for k, v in eq_all.items()}).to_csv(OUT / "equity.csv")
    (OUT / "tree_rules.md").write_text("\n\n".join(rules))
    if leaves:
        pd.concat(leaves, ignore_index=True).to_csv(OUT / "tree_leaves.csv", index=False)
    pd.DataFrame(imps).to_csv(OUT / "importance.csv", index=False)

    # 每筆候選事件的接受與分數
    dec = []
    for name in names:
        for f in chosen[name]:
            dec.append(f["cand"][["signal_date", "R", "win", "whipsaw_10"]].assign(
                model=name, fold=f["fold"], accepted=f["acc"].to_numpy(),
                score=np.nan if f.get("score") is None else f["score"].to_numpy()))
    pd.concat(dec, ignore_index=True).to_csv(OUT / "decisions.csv", index=False)

    # ablation：逐一移除 feature
    if not a.skip_ablation:
        ab = []
        for name in ["M2_ridge_C", "M3_tree_A", "M4_tree_C"]:
            base_tot = tot.loc[tot["model"] == name].iloc[0]
            for c in cols:
                sub = [x for x in cols if x != c]
                folds = run_model(ev, ctx, name, sub, [])
                _, t2, _, _, _ = evaluate(ev, ctx, name, folds, top_cut)
                ab.append(dict(model=name, dropped=c, sharpe=t2["sharpe"], total_return=t2["total_return"],
                               accepted_total_R=t2["accepted_total_R"], acceptance_rate=t2["acceptance_rate"],
                               d_sharpe=t2["sharpe"] - base_tot["sharpe"],
                               d_accepted_total_R=t2["accepted_total_R"] - base_tot["accepted_total_R"]))
            print(f"ablation {name} done ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(ab).to_csv(OUT / "ablation.csv", index=False)

    n_trials = len(log)
    config = dict(seed=SEED, folds=FOLDS, inner_first_year=INNER_FIRST_YEAR, pcts=PCTS,
                  min_accept=MIN_ACCEPT, capital=CAPITAL, risk=RISK, features=cols,
                  top10_cut_R=float(top_cut), trials_logged=n_trials,
                  grids={k: (v["grid"] if v["grid"] is not None else "single_grid") for k, v in SPECS.items()})
    (OUT / "config.json").write_text(json.dumps(config, indent=1, ensure_ascii=False, default=str))
    print(f"trials={n_trials}  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
