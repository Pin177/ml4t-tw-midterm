"""Stage 3 日內 meta-labeling：每次翻多決定 Allow / Reject（methodology 10.10）。

- 事件：s30_events 的 1 分 K 翻多（反事實標籤：win、whipsaw_10、R）。
- 外層：6 個測試月（2026-02 ~ 07），擴展視窗；purge：只用出場時間早於預測區間起點的事件。
- 內層：開發期內逐月擴展（第一個月只當訓練），集合內層樣本外分數選超參數與門檻；
  目標 = 被接受、且初始資金下至少能買 1 口的內層事件 R 總和。
- 測試月用完整引擎回測（每月 1,000,000 元起），對照 M0（全收）、相同接受數的隨機拒絕、成本加倍。

用法：.venv/bin/python stages_intraday/s32_models.py [--freq 1] [--mode concat|daily] [--draws 500]
輸出：reports/intraday/stage3/
"""
import argparse
import itertools
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import common as C
import engine as E
import features as F
import s30_events as s30
import wf

warnings.filterwarnings("ignore")
OUT = C.REPORT / "stage3"
SEED = 0
PCTS = [0, 10, 20, 30, 40, 50, 60, 70]
MIN_ACCEPT = 20


def grid(**kw):
    return [dict(zip(kw, v)) for v in itertools.product(*kw.values())]


def tree_make(cls):
    def make(p, Z, y):
        b = cls(max_depth=p["depth"], min_samples_leaf=p["leaf"], max_leaf_nodes=p["nodes"], random_state=SEED)
        alphas = b.cost_complexity_pruning_path(Z, y).ccp_alphas
        alpha = float(np.percentile(alphas, p["ccp_pct"])) if len(alphas) else 0.0
        return cls(max_depth=p["depth"], min_samples_leaf=p["leaf"], max_leaf_nodes=p["nodes"],
                   ccp_alpha=max(alpha, 0.0), random_state=SEED)
    return make


def lgbm(kind):
    def make(p, Z, y):
        import lightgbm as lgb
        cls = lgb.LGBMClassifier if kind == "clf" else lgb.LGBMRegressor
        return cls(n_estimators=p["trees"], num_leaves=4, max_depth=2, learning_rate=0.05,
                   min_child_samples=p["mcs"], subsample=1.0, random_state=SEED, verbose=-1, n_jobs=1)
    return make


TREE_GRID = grid(depth=[1, 2, 3], leaf=[10, 20, 40], nodes=[4, 8], ccp_pct=[0, 25, 50])
SPECS = {
    "M1_single": dict(kind="single", label="R"),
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
    "M6_lgbm_A": dict(kind="clf", label="win", grid=grid(trees=[50, 100], mcs=[10, 20]), make=lgbm("clf")),
    "M6_lgbm_C": dict(kind="reg", label="R", grid=grid(trees=[50, 100], mcs=[10, 20]), make=lgbm("reg")),
}


class Model:
    def __init__(self, spec, params, cols):
        self.spec, self.p, self.cols = spec, params, cols

    def fit(self, d):
        X, y = d[self.cols], d[self.spec["label"]].astype(float)
        self.prep = wf.Prep(self.spec.get("scale", False)).fit(X)
        if self.spec["kind"] == "single":
            x = self.prep(d[[self.p["factor"]]])[:, 0] * self.p["dir"]
            self.cut = np.percentile(x, self.p["q"])
            return self
        if self.spec["kind"] == "reg":
            y = y.clip(y.quantile(0.05), y.quantile(0.95))
        self.est = None
        if self.spec["kind"] == "clf" and y.nunique() < 2:
            self.const = float(y.iloc[0]) if len(y) else 0.5
            return self
        Z = self.prep(X)
        self.est = self.spec["make"](self.p, Z, y.to_numpy())
        self.est.fit(Z, y.to_numpy())
        return self

    def score(self, d):
        if self.spec["kind"] == "single":
            return self.prep(d[[self.p["factor"]]])[:, 0] * self.p["dir"] - self.cut
        Z = self.prep(d[self.cols])
        if self.spec["kind"] == "clf":
            p = np.full(len(d), self.const) if self.est is None else self.est.predict_proba(Z)[:, 1]
            return 1 - p if self.spec.get("invert") else p
        return self.est.predict(Z)


def configs(name, cols):
    if SPECS[name]["kind"] == "single":
        return [dict(factor=c, dir=d, q=q) for c in cols for d in (1, -1) for q in [20, 40, 60, 80]]
    return SPECS[name]["grid"]


def inner_scores(ev, spec, params, cols, test_start):
    inner = wf.month_starts(wf.DATA_START, test_start)[1:]
    out = []
    for k, ms in enumerate(inner):
        me = inner[k + 1] if k + 1 < len(inner) else test_start
        tr = ev[ev["exit_time"] < ms]
        pr = ev[(ev["signal_time"] >= ms) & (ev["signal_time"] < me)]
        if len(pr) and len(tr) >= 30:
            out.append(pr[["R", "contracts_at_start"]].assign(score=Model(spec, params, cols).fit(tr).score(pr)))
    return pd.concat(out) if out else pd.DataFrame(columns=["R", "contracts_at_start", "score"])


def select(ev, name, cols, test_start, log, fold):
    spec = SPECS[name]
    best = None
    for ci, params in enumerate(configs(name, cols)):
        sc = inner_scores(ev, spec, params, cols, test_start)
        if sc.empty:
            continue
        ts = [("rule", 0.0)] if spec["kind"] == "single" else \
            [(f"p{q}", float(np.percentile(sc["score"], q))) for q in PCTS] + \
            ([("zero", 0.0)] if spec["kind"] == "reg" else [])
        tradable = sc["contracts_at_start"] > 0
        for tname, t in ts:
            acc = sc["score"] >= t
            obj = sc.loc[acc & tradable, "R"].sum()
            row = dict(model=name, fold=fold, config=ci, params=json.dumps(params), threshold=tname, t=t,
                       inner_n=len(sc), accepted=int(acc.sum()), objective=obj)
            log.append(row)
            if acc.sum() < MIN_ACCEPT:
                continue
            key = (round(obj, 10), -ci, int(acc.sum()))
            if best is None or key > best[0]:
                best = (key, params, tname, t, row)
    return best


def accept_series(ev_idx_times, mask):
    return pd.Series(np.asarray(mask, bool), index=pd.DatetimeIndex(ev_idx_times))


def run_model(bars, ev, name, cols, log):
    folds = []
    for fold in wf.FOLDS:
        a, b = fold["test_start"], fold["test_end"]
        cand = ev[(ev["signal_time"] >= a) & (ev["signal_time"] <= b)]
        if name == "M0":
            folds.append(dict(fold=fold, cand=cand, acc=pd.Series(True, index=cand.index), score=None, params=None))
            continue
        best = select(ev, name, cols, a, log, fold["fold"])
        if best is None:
            folds.append(dict(fold=fold, cand=cand, acc=pd.Series(False, index=cand.index), score=None,
                              params=None, threshold="none"))
            continue
        _, params, tname, t, row = best
        mdl = Model(SPECS[name], params, cols).fit(ev[ev["exit_time"] < a])
        s = pd.Series(mdl.score(cand), index=cand.index)
        folds.append(dict(fold=fold, cand=cand, acc=s >= t, score=s, params=params, threshold=tname, t=t,
                          inner_objective=row["objective"], inner_accepted=row["accepted"], model=mdl))
    return folds


def evaluate(bars, folds, costs=None):
    res = []
    for f in folds:
        acc = accept_series(f["cand"]["signal_time"], f["acc"].reindex(f["cand"].index).fillna(False))
        res.append(wf.backtest(bars, acc, f["fold"]["test_start"], f["fold"]["test_end"], costs=costs))
    return res


def filter_metrics(folds):
    c = pd.concat([f["cand"] for f in folds])
    a = pd.concat([f["acc"] for f in folds]).reindex(c.index).fillna(False).astype(bool)
    w = c["R"] > 0
    top = c["R"] >= c["R"].quantile(0.9)
    out = dict(candidates=len(c), accepted=int(a.sum()), acceptance_rate=a.mean(),
               accepted_mean_R=c.loc[a, "R"].mean(), rejected_mean_R=c.loc[~a, "R"].mean(),
               losing_rejection_rate=(~a[~w]).mean(), winning_retention_rate=a[w].mean(),
               top10_retention=a[top].mean(), whipsaw_rate_accepted=c.loc[a, "whipsaw_10"].mean(),
               whipsaw_rate_all=c["whipsaw_10"].mean())
    # 接受 − 拒絕的平均 R，以交易日為群集的 bootstrap
    if 0 < a.sum() < len(a):
        rng = np.random.default_rng(SEED)
        days = c["day"].to_numpy()
        ud = np.unique(days)
        groups = {d: np.flatnonzero(days == d) for d in ud}
        R, A = c["R"].to_numpy(), a.to_numpy()
        diffs = []
        for _ in range(2000):
            idx = np.concatenate([groups[d] for d in rng.choice(ud, len(ud))])
            ra, rr = R[idx][A[idx]], R[idx][~A[idx]]
            if len(ra) and len(rr):
                diffs.append(ra.mean() - rr.mean())
        out.update(acc_minus_rej_R=c.loc[a, "R"].mean() - c.loc[~a, "R"].mean(),
                   acc_minus_rej_lo=np.percentile(diffs, 2.5), acc_minus_rej_hi=np.percentile(diffs, 97.5))
    sc = [f["cand"].assign(score=f["score"]) for f in folds if f.get("score") is not None]
    if len(sc) == len(folds):
        d = pd.concat(sc)
        out.update(rank_ic=d["score"].corr(d["R"], method="spearman"),
                   auc_win=roc_auc_score(d["win"], d["score"]) if d["win"].nunique() == 2 else np.nan)
    return out


def random_benchmark(bars, folds, draws, cache):
    key = tuple(int(f["acc"].sum()) for f in folds)
    if key in cache:
        return cache[key]
    rng = np.random.default_rng(SEED)
    sh, tot = [], []
    for _ in range(draws):
        res = []
        for f in folds:
            k = int(f["acc"].sum())
            m = np.zeros(len(f["cand"]), bool)
            if k:
                m[rng.choice(len(f["cand"]), size=k, replace=False)] = True
            res.append(wf.backtest(bars, accept_series(f["cand"]["signal_time"], m),
                                   f["fold"]["test_start"], f["fold"]["test_end"]))
        r, eq = wf.chain(res)
        sh.append(C.daily_sharpe(r))
        tot.append(eq.iloc[-1] / C.CAPITAL - 1)
    cache[key] = (np.array(sh), np.array(tot))
    return cache[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", type=int, default=1)
    ap.add_argument("--mode", choices=["concat", "daily"], default="concat")
    ap.add_argument("--draws", type=int, default=500)
    args = ap.parse_args()
    out = OUT / s30.tag(args.freq, args.mode)
    out.mkdir(parents=True, exist_ok=True)
    bars, f = s30.prepare(args.freq, mode=args.mode)
    ev = s30.build_events(bars, f)
    cols = F.FEATURES

    names = ["M0"] + list(SPECS)
    log, fold_rows, rows, rets, cache, keep = [], [], [], {}, {}, {}
    for name in names:
        folds = run_model(bars, ev, name, cols, log)
        res = evaluate(bars, folds)
        res2 = evaluate(bars, folds, E.Costs().scaled(2))
        s, r = wf.chained_stats(res)
        s2, _ = wf.chained_stats(res2)
        rets[name] = r
        fm = filter_metrics(folds)
        row = dict(model=name, **s, sharpe_cost2x=s2["sharpe"], total_return_cost2x=s2["total_return"], **fm)
        if name != "M0":
            row.update(wf.paired_bootstrap(r, rets["M0"]))
            sh, tot = random_benchmark(bars, folds, args.draws, cache)
            row.update(random_sharpe_mean=sh.mean(), random_sharpe_p5=np.percentile(sh, 5),
                       random_sharpe_p95=np.percentile(sh, 95), pct_random_below=(sh < s["sharpe"]).mean(),
                       random_total_mean=tot.mean())
        rows.append(row)
        for fo, x in zip(folds, res):
            st = E.stats(x)
            fold_rows.append(dict(model=name, fold=fo["fold"]["fold"], params=json.dumps(fo["params"]),
                                  threshold=fo.get("threshold"), candidates=len(fo["cand"]),
                                  accepted=int(fo["acc"].sum()), inner_objective=fo.get("inner_objective"),
                                  **{k: st.get(k) for k in ["total_return", "sharpe", "trades", "win_rate", "avg_R"]}))
        keep[name] = folds
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()
                     if k in ["total_return", "sharpe", "trades", "acceptance_rate", "sharpe_diff_lo",
                              "sharpe_diff_hi", "pct_random_below"]})

    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "folds.csv", index=False)
    pd.DataFrame(log).to_csv(out / "trials.csv", index=False)
    pd.DataFrame(rets).to_csv(out / "daily_returns.csv")
    # 最後一個 fold 的決策樹規則與 LightGBM 重要性（供理解）
    from sklearn.tree import export_text
    notes = []
    for name in ["M3_tree_A", "M3_tree_B", "M4_tree_C"]:
        for fo in keep[name]:
            m = fo.get("model")
            if m is not None and m.est is not None:
                notes.append(f"## {name} fold {fo['fold']['fold']} params={fo['params']} threshold={fo['threshold']}\n"
                             + export_text(m.est, feature_names=cols, decimals=4))
    (out / "tree_rules.txt").write_text("\n".join(notes))
    imp = {}
    for name in ["M6_lgbm_A", "M6_lgbm_C"]:
        for fo in keep[name]:
            m = fo.get("model")
            if m is not None and m.est is not None:
                imp[f"{name}_f{fo['fold']['fold']}"] = pd.Series(m.est.booster_.feature_importance("gain"), index=cols)
    pd.DataFrame(imp).to_csv(out / "lgbm_importance.csv")
    sel = pd.DataFrame([dict(model=n, fold=fo["fold"]["fold"], params=json.dumps(fo["params"]),
                             threshold=fo.get("threshold")) for n in names for fo in keep[n]])
    sel.to_csv(out / "selected.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.round(3).T.to_string())
    print("trials:", len(log))


if __name__ == "__main__":
    main()
