"""Stage 4 單一 feature 研究（跨股票事件，v1 + v2 共 42 個）。

- 開發期（各 fold 只用出場日早於測試期的事件）：feature 與 R、勝負、whipsaw 的 Spearman，三分位平均 R。
- 測試期 2013–2021 的 Spearman 另外列出（標示為測試期，只供對照，不用來選 feature）。
- 信賴區間：以訊號月份為群集的 bootstrap（同月事件彼此相關）。
用法（stages/ 底下）：../.venv/bin/python s44_feature_ic.py
輸出：reports/stage4_v2/feature_ic.csv、feature_buckets.csv、figures/feature_ic.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import s41_pool_events as s41
from s31_factors import FOLDS

import sys
OUT = s41.OUT.parent / ("stage4_v3" if "--v3" in sys.argv else "stage4_v2")
SEED = 0


def cluster_ci(d, col, n=1000):
    d = d[[col, "R", "signal_date"]].dropna()
    groups = [g.index.to_numpy() for _, g in d.groupby(d["signal_date"].dt.to_period("M"))]
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        ix = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        b = d.loc[ix]
        vals.append(b[col].corr(b["R"], method="spearman"))
    return np.nanpercentile(vals, [2.5, 97.5])


def main():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    ev = pd.read_csv(OUT / "pool_events.csv", parse_dates=["signal_date", "exit_date"])
    ev = ev[ev["R"].notna()]
    feats = s41.FEATURES_V3 if "--v3" in sys.argv else s41.FEATURES_V2
    rows, bks = [], []
    for fold in FOLDS:
        d = ev[ev["exit_date"] < pd.Timestamp(fold["test"][0])].reset_index(drop=True)
        for c in feats:
            x = d[[c, "R", "win", "whipsaw_10", "signal_date"]].dropna()
            row = dict(fold=fold["fold"], feature=c, n=len(x), is_new=c not in s41.FEATURES,
                       ic_R=x[c].corr(x["R"], method="spearman"),
                       ic_win=x[c].corr(x["win"], method="spearman"),
                       ic_whipsaw=x[c].corr(x["whipsaw_10"], method="spearman"))
            if fold["fold"] == 3:
                row["ci_lo"], row["ci_hi"] = cluster_ci(d, c)
            rows.append(row)
            if x[c].nunique() > 3:
                b = pd.qcut(x[c].rank(method="first"), 3, labels=["low", "mid", "high"])
                g = x.groupby(b, observed=True).agg(n=("R", "size"), mean_R=("R", "mean"), win=("win", "mean"),
                                                    whipsaw=("whipsaw_10", "mean"))
                bks.append(g.reset_index(names="bucket").assign(fold=fold["fold"], feature=c))
    t = ev[ev["signal_date"] >= "2013-01-01"].reset_index(drop=True)
    for c in feats:
        x = t[[c, "R"]].dropna()
        rows.append(dict(fold="test_2013_2021", feature=c, n=len(x), is_new=c not in s41.FEATURES,
                         ic_R=x[c].corr(x["R"], method="spearman")))
    ic = pd.DataFrame(rows)
    ic.to_csv(OUT / "feature_ic.csv", index=False)
    pd.concat(bks, ignore_index=True).to_csv(OUT / "feature_buckets.csv", index=False)

    piv = ic.pivot(index="feature", columns="fold", values="ic_R").loc[feats]
    f3 = ic[ic["fold"] == 3].set_index("feature").loc[feats]
    order = piv[3].abs().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 11))
    y = np.arange(len(order))
    ax.errorbar(f3.loc[order, "ic_R"], y, xerr=[f3.loc[order, "ic_R"] - f3.loc[order, "ci_lo"],
                                                f3.loc[order, "ci_hi"] - f3.loc[order, "ic_R"]],
                fmt="o", color="tab:blue", label="dev fold 3 (exited < 2019), 95% CI month-cluster")
    ax.scatter(piv.loc[order, 1], y + 0.2, marker="|", color="grey", label="dev fold 1 (< 2013)")
    ax.scatter(piv.loc[order, "test_2013_2021"], y - 0.2, marker="x", color="tab:red", label="test 2013-2021 (reference only)")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, [f"{c} *" if c not in s41.FEATURES else c for c in order], fontsize=8)
    ax.set_xlabel("Spearman(feature, event R)")
    ax.set_title("Pooled Supertrend events: single-feature IC  (* = new in v2)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "feature_ic.png", dpi=110)
    plt.close(fig)
    pd.set_option("display.width", 200)
    print(pd.concat([piv, f3[["ci_lo", "ci_hi"]]], axis=1).round(3).sort_values(3))


if __name__ == "__main__":
    main()
