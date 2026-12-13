"""Stage 4：用跨股票事件訓練 meta-label 模型，評估跨股票測試事件與 0050 實際交易（methodology 8.2）。

沿用 s32_models 的模型包裝、內層逐年驗證、門檻選擇、完整回測與對照組。
用法（stages/ 底下）：../.venv/bin/python s42_pooled.py [--skip-random] [--features v1|v2|v3]
輸出：reports/stage4/
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

import s30_events as s30
import s32_models as s32
import s41_pool_events as s41
from s31_factors import FOLDS

OUT = s41.OUT
SEED = 0


def lgbm(kind):
    def make(p, Z, y):
        import lightgbm as lgb
        cls = lgb.LGBMClassifier if kind == "clf" else lgb.LGBMRegressor
        return cls(n_estimators=p["trees"], num_leaves=p["leaves"], learning_rate=0.05,
                   min_child_samples=max(5, int(p["mcs"] * len(y))), random_state=SEED, verbose=-1, n_jobs=1)
    return make


def rf(cls):
    return lambda p, Z, y: cls(n_estimators=300, max_depth=p["depth"], min_samples_leaf=p["leaf"],
                               max_features="sqrt", random_state=SEED, n_jobs=-1)


def rulefit(p, Z, y):
    from imodels import RuleFitRegressor
    return RuleFitRegressor(max_rules=p["rules"], tree_size=4, random_state=SEED)


g = s32.grid
TREE = g(depth=[2, 3, 4], leaf=[0.02, 0.05, 0.10], nodes=[4, 8, 16], ccp_pct=[0, 25, 50])
SPECS = {
    "P2_logit_A": dict(kind="clf", label="win", scale=True, grid=g(C=[0.01, 0.1, 1]),
                       make=lambda p, Z, y: LogisticRegression(C=p["C"], max_iter=2000)),
    "P2_ridge_C": dict(kind="reg", label="R", scale=True, grid=g(alpha=[1, 10, 100]),
                       make=lambda p, Z, y: Ridge(alpha=p["alpha"])),
    "P3_tree_A": dict(kind="clf", label="win", grid=TREE, make=s32.tree_make(DecisionTreeClassifier)),
    "P3_tree_B": dict(kind="clf", label="whipsaw_10", invert=True, grid=TREE,
                      make=s32.tree_make(DecisionTreeClassifier)),
    "P4_tree_C": dict(kind="reg", label="R", grid=TREE, make=s32.tree_make(DecisionTreeRegressor)),
    "P5_rf_A": dict(kind="clf", label="win", grid=g(depth=[3, 4], leaf=[0.02, 0.05]), make=rf(RandomForestClassifier)),
    "P5_rf_C": dict(kind="reg", label="R", grid=g(depth=[3, 4], leaf=[0.02, 0.05]), make=rf(RandomForestRegressor)),
    "P6_lgbm_A": dict(kind="clf", label="win", grid=g(trees=[100, 200], leaves=[4, 8], mcs=[0.02, 0.05]),
                      make=lgbm("clf")),
    "P6_lgbm_C": dict(kind="reg", label="R", grid=g(trees=[100, 200], leaves=[4, 8], mcs=[0.02, 0.05]),
                      make=lgbm("reg")),
    "P7_rulefit_C": dict(kind="reg", label="R", grid=g(rules=[10, 20]), make=rulefit),
}
s32.SPECS.update(SPECS)
s32.MIN_ACCEPT = 30


def pooled_metrics(cand, acc, score, spec, top_cut):
    """跨股票測試事件：接受與拒絕的平均 R 差（以訊號月份為群集 bootstrap）。"""
    c = cand.assign(acc=acc.to_numpy(), score=score.to_numpy())
    c = c[c["R"].notna()]
    diff = c.loc[c["acc"], "R"].mean() - c.loc[~c["acc"], "R"].mean()
    month = c["signal_date"].dt.to_period("M")
    groups = {k: v.index.to_numpy() for k, v in c.groupby(month)}
    keys = list(groups)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(2000):
        ix = np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
        b = c.loc[ix]
        if b["acc"].all() or (~b["acc"]).all():
            continue
        boots.append(b.loc[b["acc"], "R"].mean() - b.loc[~b["acc"], "R"].mean())
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    y = c["whipsaw_10"] if spec["label"].startswith("whipsaw") else c["win"]
    p = 1 - c["score"] if spec.get("invert") else c["score"]
    top = c["R"] >= top_cut
    w = c["R"] > 0
    return dict(pool_candidates=len(c), pool_acceptance=c["acc"].mean(),
                pool_accepted_mean_R=c.loc[c["acc"], "R"].mean(), pool_rejected_mean_R=c.loc[~c["acc"], "R"].mean(),
                pool_diff_R=diff, pool_diff_lo=lo, pool_diff_hi=hi,
                pool_top10_retention=c.loc[top, "acc"].mean(), pool_winning_retention=c.loc[w, "acc"].mean(),
                pool_losing_rejection=(~c.loc[~w, "acc"]).mean(),
                pool_auc=(roc_auc_score(y[p.notna()], p[p.notna()])
                          if spec["kind"] == "clf" and y[p.notna()].nunique() == 2 else np.nan),
                pool_ic=c["score"].corr(c["R"]), pool_rank_ic=c["score"].corr(c["R"], method="spearman"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-random", action="store_true")
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--features", choices=["v1", "v2", "v3"], default="v1")
    a = ap.parse_args()
    t0 = time.time()
    global OUT
    if a.features in ("v2", "v3"):
        OUT = s41.OUT.parent / f"stage4_{a.features}"
    OUT.mkdir(parents=True, exist_ok=True)

    pool, missing = s41.build_pool()
    pool.to_csv(OUT / "pool_events.csv", index=False)
    cols = {"v1": s41.FEATURES, "v2": s41.FEATURES_V2, "v3": s41.FEATURES_V3}[a.features]
    _, ctx = s30.build_events()  # BTC 回測所需的市場資料
    e0 = pool[pool["asset"] == s41.MAIN]
    test0 = e0[(e0["signal_date"] >= s41.bt.TEST_START) & e0["R"].notna()]
    top_cut0 = test0["R"].quantile(0.9)
    pt = pool[(pool["signal_date"] >= s41.bt.TEST_START) & pool["R"].notna()]
    top_cut_pool = pt["R"].quantile(0.9)

    rows_all, rows_fold, log, eq_all, r_all, chosen, dec, rules, imps = [], [], [], {}, {}, {}, [], [], []
    names = ["M0"] + list(SPECS)
    for name in names:
        folds, pooled_rows = [], []
        for fold in FOLDS:
            ta, tb = pd.Timestamp(fold["test"][0]), pd.Timestamp(fold["test"][1])
            cand0 = e0[(e0["signal_date"] >= ta) & (e0["signal_date"] <= tb)]
            candp = pool[(pool["signal_date"] >= ta) & (pool["signal_date"] <= tb)]
            if name == "M0":
                folds.append(dict(fold=fold["fold"], cand=cand0, acc=pd.Series(True, index=cand0.index),
                                  score=None, params=None, threshold=None))
                continue
            flog = []
            best = s32.select(pool, name, cols, pd.Timestamp(fold["dev_end"]).year, flog)
            log += [dict(fold=fold["fold"], **r) for r in flog]
            if best is None:  # 與 Stage 3 相同：沒有設定達到最少接受筆數 → 該 fold 全部拒絕
                folds.append(dict(fold=fold["fold"], cand=cand0, acc=pd.Series(False, index=cand0.index),
                                  score=None, params=None, threshold="none", n_train=0, pool_cand=candp,
                                  pool_acc=pd.Series(False, index=candp.index),
                                  pool_score=pd.Series(np.nan, index=candp.index)))
                dec.append(candp[["asset", "signal_date", "R", "win", "whipsaw_10"]].assign(
                    model=name, fold=fold["fold"], accepted=False, score=np.nan))
                continue
            _, params, tname, t, row = best
            dev = s32.trained(pool, ta)
            mdl = s32.Model(SPECS[name], params, cols).fit(dev)
            s0 = pd.Series(mdl.score(cand0), index=cand0.index)
            sp = pd.Series(mdl.score(candp), index=candp.index)
            folds.append(dict(fold=fold["fold"], cand=cand0, acc=s0 >= t, score=s0, params=params, threshold=tname,
                              t=t, inner_objective=row["objective"], inner_accepted=row["accepted"],
                              inner_n=row["inner_n"], model=mdl, dev=dev, n_train=len(dev),
                              pool_cand=candp, pool_acc=sp >= t, pool_score=sp))
            dec.append(candp[["asset", "signal_date", "R", "win", "whipsaw_10"]].assign(
                model=name, fold=fold["fold"], accepted=(sp >= t).to_numpy(), score=sp.to_numpy()))
            est = mdl.est
            if hasattr(est, "tree_"):
                rules.append(f"### {name} fold {fold['fold']}  params={params}  threshold={tname} (t={t:.4f})  "
                             f"train events={len(dev)}\n" + export_text(est, feature_names=cols, decimals=4))
            if hasattr(est, "feature_importances_"):
                imps.append(dict(model=name, fold=fold["fold"], kind="importance",
                                 **dict(zip(cols, est.feature_importances_))))
            elif hasattr(est, "coef_"):
                imps.append(dict(model=name, fold=fold["fold"], kind="coef", **dict(zip(cols, np.ravel(est.coef_)))))
            elif hasattr(est, "_get_rules"):
                rr = est._get_rules()
                rr = rr[rr["coef"] != 0].sort_values("importance", ascending=False).head(15)
                rules.append(f"### {name} fold {fold['fold']}  params={params}\n"
                             + rr[["rule", "coef", "support", "importance"]].to_string(index=False))
        chosen[name] = folds
        fr, tot, eq, r, tr = s32.evaluate(e0, ctx, name, folds, top_cut0)
        if name != "M0":
            allp = pd.concat([f["pool_cand"] for f in folds])
            tot.update(pooled_metrics(allp, pd.concat([f["pool_acc"] for f in folds]),
                                      pd.concat([f["pool_score"] for f in folds]), SPECS[name], top_cut_pool))
            for f, x in zip(fr, folds):
                x_m = pooled_metrics(x["pool_cand"], x["pool_acc"], x["pool_score"], SPECS[name], top_cut_pool)
                f.update({k: x_m[k] for k in ["pool_acceptance", "pool_accepted_mean_R", "pool_rejected_mean_R",
                                              "pool_diff_R", "pool_auc", "pool_rank_ic"]}, n_train=x["n_train"])
        else:
            tot.update(pool_candidates=int(pt.shape[0]), pool_acceptance=1.0, pool_accepted_mean_R=pt["R"].mean())
        rows_all.append(tot)
        rows_fold += fr
        eq_all[name], r_all[name] = eq, r
        print(f"{name:13s} BTC sharpe={tot['sharpe']:.2f} ret={tot['total_return']:.1%} acc={tot['acceptance_rate']:.0%} | "
              f"pool acc={tot.get('pool_acceptance', 1):.0%} accR={tot.get('pool_accepted_mean_R', np.nan):+.3f} "
              f"rejR={tot.get('pool_rejected_mean_R', np.nan):+.3f} diff CI=[{tot.get('pool_diff_lo', np.nan):+.3f}, "
              f"{tot.get('pool_diff_hi', np.nan):+.3f}]  ({time.time() - t0:.0f}s)", flush=True)

    tot = pd.DataFrame(rows_all)
    for name in names:
        _, t2, _, _, _ = s32.evaluate(e0, ctx, name, chosen[name], top_cut0, cost_mult=2.0)
        tot.loc[tot["model"] == name, "sharpe_cost2x"] = t2["sharpe"]
    for name in names[1:]:
        for k, v in s32.block_bootstrap(r_all[name], r_all["M0"]).items():
            tot.loc[tot["model"] == name, k] = v
    if not a.skip_random:
        cache = {}
        for name in names[1:]:
            sh, rt = s32.random_benchmark(ctx, chosen[name], a.draws, cache)
            row = tot["model"] == name
            tot.loc[row, "random_sharpe_median"] = np.median(sh)
            tot.loc[row, "model_sharpe_pctile_vs_random"] = (sh < tot.loc[row, "sharpe"].iloc[0]).mean()

    tot.to_csv(OUT / "results_all.csv", index=False)
    pd.DataFrame(rows_fold).to_csv(OUT / "results_by_fold.csv", index=False)
    pd.DataFrame(log).to_csv(OUT / "trial_log.csv", index=False)
    pd.concat(dec, ignore_index=True).to_csv(OUT / "decisions_pool.csv", index=False)
    pd.DataFrame(eq_all).to_csv(OUT / "equity_main.csv")
    pd.DataFrame(imps).to_csv(OUT / "importance.csv", index=False)
    (OUT / "tree_rules.md").write_text("\n\n".join(rules))
    cfg = dict(seed=SEED, folds=FOLDS, features=cols, min_accept=s32.MIN_ACCEPT, pcts=s32.PCTS,
               inner_first_year=s32.INNER_FIRST_YEAR, missing_price_data=missing,
               top10_cut_R_main=float(top_cut0), top10_cut_R_pool=float(top_cut_pool), trials_logged=len(log),
               grids={k: v["grid"] for k, v in SPECS.items()})
    (OUT / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False, default=str))
    print(f"trials={len(log)} total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
