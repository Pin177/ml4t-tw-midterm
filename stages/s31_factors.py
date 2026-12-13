"""Stage 3 因子研究：每個 fold 只用自己的開發期事件（methodology 7.7）。

用法（stages/ 底下）：../.venv/bin/python s31_factors.py
輸出：reports/stage3/factors/
"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import s30_events as s30

OUT = s30.OUT / "factors"
# BTC：研究期 2013–2021，測試期 2016–2021 分 3 段，每段 2 年
FOLDS = [dict(fold=1, dev_end="2015-12-31", test=("2016-01-01", "2017-12-31")),
         dict(fold=2, dev_end="2017-12-31", test=("2018-01-01", "2019-12-31")),
         dict(fold=3, dev_end="2019-12-31", test=("2020-01-01", "2021-12-31"))]
ONEHOT = ["rg_calm_up", "rg_volatile_up", "rg_volatile_down", "rg_calm_down"]


def dev_events(ev, fold):
    end = pd.Timestamp(fold["dev_end"])
    return ev[(ev["exit_date"] <= end) & ev["R"].notna()].copy()


def pf(r):
    neg = -r[r < 0].sum()
    return r[r > 0].sum() / neg if neg > 0 else np.nan


def bucket_stats(g):
    return pd.Series(dict(
        n=len(g), mean_net_return=g["net_return"].mean(), mean_R=g["R"].mean(),
        win_rate=g["win"].mean(), profit_factor=pf(g["R"]),
        whipsaw_rate=g["whipsaw_10"].mean(),
        whipsaw_loss_R=g.loc[g["whipsaw_10"] == 1, "R"].sum()))


def buckets(d, col):
    x = d[col]
    if len(x) < 6:  # BTC：ETH 相對強弱 2017-08 前沒有資料
        return pd.DataFrame(columns=["n"])
    if col in ONEHOT:
        b = x.map({0.0: "0", 1.0: "1"})
    else:
        b = pd.qcut(x.rank(method="first"), 3, labels=["low", "mid", "high"])
    return d.groupby(b, observed=True).apply(bucket_stats, include_groups=False)


def interaction(d, a, b):
    ha, hb = d[a] > d[a].median(), d[b] > d[b].median()
    cell = d.groupby([ha, hb])["R"].mean()
    get = lambda i, j: cell.get((i, j), np.nan)
    return dict(a=a, b=b, LL=get(False, False), LH=get(False, True), HL=get(True, False),
                HH=get(True, True), interaction=get(True, True) - get(True, False) - get(False, True)
                + get(False, False), min_cell_n=int(d.groupby([ha, hb]).size().min()))


def heat(mat, title, path, center=True):
    fig, ax = plt.subplots(figsize=(9, 7.5))
    v = np.nanmax(np.abs(mat.to_numpy())) if center else None
    im = ax.imshow(mat.to_numpy(float), cmap="RdBu_r" if center else "viridis",
                   vmin=-v if center else None, vmax=v if center else None)
    ax.set_xticks(range(len(mat.columns)), mat.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(mat.index)), mat.index, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = pd.read_csv(s30.OUT / "events.csv", parse_dates=["signal_date", "entry_date", "exit_date"])
    F = s30.FEATURES
    summary = []
    for fold in FOLDS:
        d = dev_events(ev, fold)
        k = fold["fold"]
        d[F].describe().T.assign(missing=d[F].isna().sum()).to_csv(OUT / f"fold{k}_distribution.csv")
        sp = d[F].corr(method="spearman")
        sp.to_csv(OUT / f"fold{k}_spearman_matrix.csv")
        d[F].corr().to_csv(OUT / f"fold{k}_pearson_matrix.csv")
        heat(sp, f"Fold {k} dev (events exited <= {fold['dev_end']}, n={len(d)}): Spearman among factors",
             OUT / f"fold{k}_spearman_matrix.png")

        half = d["signal_date"] <= d["signal_date"].iloc[len(d) // 2 - 1]
        up = (d["rg_calm_up"] == 1) | (d["rg_volatile_up"] == 1)
        dn = (d["rg_calm_down"] == 1) | (d["rg_volatile_down"] == 1)
        for c in F:
            sub = lambda mask: d.loc[mask, [c, "R"]].dropna()
            ic = lambda s: s[c].corr(s["R"], method="spearman") if len(s) > 5 and s[c].nunique() > 1 else np.nan
            summary.append(dict(
                fold=k, factor=c, n=int(d[c].notna().sum()),
                ic_R=ic(sub(d.index == d.index)),
                ic_net_return=d[c].corr(d["net_return"], method="spearman"),
                ic_whipsaw10=d[c].corr(d["whipsaw_10"], method="spearman"),
                ic_R_first_half=ic(sub(half)), ic_R_second_half=ic(sub(~half)),
                ic_R_trend_up=ic(sub(up)), ic_R_trend_down=ic(sub(dn))))

        bk = pd.concat({c: b for c in F if len(b := buckets(d.dropna(subset=[c]), c))}, names=["factor", "bucket"])
        bk.to_csv(OUT / f"fold{k}_buckets.csv")

        cont = [c for c in F if c not in ONEHOT]
        inter = pd.DataFrame([interaction(d.dropna(subset=[a, b]), a, b)
                              for a, b in itertools.combinations(cont, 2) if d[[a, b]].dropna().shape[0] >= 8])
        inter.to_csv(OUT / f"fold{k}_interactions.csv", index=False)
        mat = pd.DataFrame(np.nan, index=cont, columns=cont)
        for _, r in inter.iterrows():
            mat.loc[r["a"], r["b"]] = mat.loc[r["b"], r["a"]] = r["interaction"]
        heat(mat, f"Fold {k} dev: 2x2 median-split interaction on mean R\n"
                  "(HH - HL - LH + LL; each cell ~n/4 events, noisy)", OUT / f"fold{k}_interaction.png")

    s = pd.DataFrame(summary)
    s.to_csv(OUT / "single_factor_ic.csv", index=False)
    piv = s.pivot(index="factor", columns="fold", values="ic_R").loc[F]
    pd.set_option("display.width", 200)
    print(piv.round(3))


if __name__ == "__main__":
    main()
