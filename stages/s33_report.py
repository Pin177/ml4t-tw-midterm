"""Stage 3 報告：圖表與摘要（methodology 7.9）。先跑 s30、s31、s32。

用法（stages/ 底下）：../.venv/bin/python s33_report.py
輸出：reports/stage3/summary.md、reports/stage3/figures/
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import plot_tree

import backtest as bt
import s10_supertrend_baseline as base
import s30_events as s30
import s32_models as s32
from s31_factors import FOLDS

ROOT = s30.OUT
MD, FIG = ROOT / "models", ROOT / "figures"
NAMES = {"M0": "M0 原始 Supertrend", "M1_single": "M1 單因子門檻",
         "M2_logit_A": "M2 Logistic・獲利", "M2_logit_B": "M2 Logistic・whipsaw",
         "M2_ridge_C": "M2 Ridge・報酬", "M3_tree_A": "M3 決策樹・獲利", "M3_tree_B": "M3 決策樹・whipsaw",
         "M4_tree_C": "M4 決策樹・報酬", "M5_rf_A": "M5 RF・獲利", "M5_rf_C": "M5 RF・報酬",
         "M6_lgbm_A": "M6 LightGBM・獲利", "M6_lgbm_C": "M6 LightGBM・報酬", "M7_rulefit_C": "M7 RuleFit・報酬"}


def pct(x, d=1):
    return "—" if pd.isna(x) else f"{x * 100:.{d}f}%"


def num(x, d=2, sign=False):
    return "—" if pd.isna(x) else (f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def table(df, cols, heads):
    out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f(r) for f in cols) + " |")
    return "\n".join(out)


def buy_hold_chain(m):
    eqs = []
    for f in FOLDS:
        a, b = f["test"]
        eq, _ = base.buy_and_hold(m.loc[a:b], s32.CAPITAL)
        eqs.append(eq)
    return s32.chain(eqs)[0]


def figures(eq, m):
    FIG.mkdir(parents=True, exist_ok=True)
    bh = buy_hold_chain(m)
    show = ["M0", "M1_single", "M2_logit_A", "M2_ridge_C", "M3_tree_B", "M4_tree_C", "M7_rulefit_C"]
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for c in show:
        ax[0].plot(eq.index, eq[c] / s32.CAPITAL, lw=1.6 if c == "M0" else 1, label=c,
                   color="black" if c == "M0" else None)
        dd = eq[c] / eq[c].cummax() - 1
        ax[1].plot(dd.index, dd, lw=1.6 if c == "M0" else 1, color="black" if c == "M0" else None)
    for f in FOLDS[1:]:
        for x in ax:
            x.axvline(pd.Timestamp(f["test"][0]), color="grey", ls=":", lw=0.8)
    ax[0].set_ylabel("equity / capital")
    ax[0].legend(fontsize=8, ncol=4)
    ax[0].set_title("BTC test periods 2016-2021 (3 folds chained; 1% risk per trade)")
    ax[1].set_ylabel("drawdown")
    fig.tight_layout()
    fig.savefig(FIG / "equity_drawdown.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(bh.index, bh / s32.CAPITAL, color="grey", label="buy & hold BTC")
    ax.plot(eq.index, eq["M0"] / s32.CAPITAL, color="black", label="M0")
    ax.legend()
    ax.set_title("Scale reference: buy & hold vs M0 (same test periods)")
    fig.tight_layout()
    fig.savefig(FIG / "equity_vs_buyhold.png", dpi=110)
    plt.close(fig)


def accepted_rejected_plot(dec):
    models = [k for k in NAMES if k != "M0"]
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, mname in enumerate(models):
        d = dec[(dec["model"] == mname) & dec["R"].notna()]
        for acc, off, col in [(True, -0.15, "tab:blue"), (False, 0.15, "tab:red")]:
            y = d.loc[d["accepted"] == acc, "R"]
            ax.scatter(np.full(len(y), i + off) + np.random.default_rng(0).uniform(-0.05, 0.05, len(y)),
                       y, s=10, color=col, alpha=0.6, label=("accepted" if acc else "rejected") if i == 0 else None)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(models)), models, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("event R (counterfactual)")
    ax.legend()
    ax.set_title("BTC test candidates 2016-2021: accepted vs rejected")
    fig.tight_layout()
    fig.savefig(FIG / "accepted_vs_rejected.png", dpi=110)
    plt.close(fig)


def importance_plot(imp):
    for kind in ["importance", "coef"]:
        d = imp[imp["kind"] == kind]
        if d.empty:
            continue
        cols = [c for c in s30.FEATURES if c in d]
        mat = d.set_index(d["model"] + " f" + d["fold"].astype(str))[cols]
        fig, ax = plt.subplots(figsize=(12, 0.35 * len(mat) + 2))
        v = np.nanmax(np.abs(mat.to_numpy(float)))
        im = ax.imshow(mat.to_numpy(float), cmap="RdBu_r" if kind == "coef" else "viridis",
                       vmin=-v if kind == "coef" else 0, vmax=v)
        ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=8)
        ax.set_yticks(range(len(mat)), mat.index, fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(f"{kind} by model and fold (stability)")
        fig.tight_layout()
        fig.savefig(FIG / f"stability_{kind}.png", dpi=110)
        plt.close(fig)


def tree_plots(ev, ctx):
    for name in ["M3_tree_A", "M3_tree_B", "M4_tree_C"]:
        folds = s32.run_model(ev, ctx, name, s30.FEATURES, [])
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        for ax, f in zip(axes, folds):
            mdl = f.get("model")
            if mdl is None or mdl.est is None:
                ax.set_axis_off()
                continue
            plot_tree(mdl.est, feature_names=s30.FEATURES, filled=True, ax=ax, fontsize=7,
                      impurity=False, proportion=False, precision=3)
            ax.set_title(f"{name} fold {f['fold']} (threshold {f['threshold']}, t={f['t']:.3f})", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / f"tree_{name}.png", dpi=110)
        plt.close(fig)


def quantile_table(dec):
    rows = []
    for mname, d in dec[dec["score"].notna() & dec["R"].notna()].groupby("model"):
        d = d.copy()
        d["bucket"] = d.groupby("fold")["score"].transform(
            lambda s: pd.qcut(s.rank(method="first"), 3, labels=False) if s.nunique() > 1 else 1)
        g = d.groupby("bucket")["R"].agg(["size", "mean"])
        rows.append(dict(model=mname, low_n=g["size"].get(0), low_R=g["mean"].get(0),
                         mid_R=g["mean"].get(1), high_n=g["size"].get(2), high_R=g["mean"].get(2)))
    return pd.DataFrame(rows)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    tot = pd.read_csv(MD / "results_all.csv")
    byf = pd.read_csv(MD / "results_by_fold.csv")
    dec = pd.read_csv(MD / "decisions.csv")
    imp = pd.read_csv(MD / "importance.csv")
    eq = pd.read_csv(MD / "equity.csv", index_col=0, parse_dates=True)
    ic = pd.read_csv(ROOT / "factors" / "single_factor_ic.csv")
    cfg = json.loads((MD / "config.json").read_text())
    abl = pd.read_csv(MD / "ablation.csv") if (MD / "ablation.csv").exists() else None
    ev, ctx = s30.build_events()

    figures(eq, ctx["m"])
    accepted_rejected_plot(dec)
    importance_plot(imp)
    tree_plots(ev, ctx)
    q = quantile_table(dec)

    tot["name"] = tot["model"].map(NAMES)
    t1 = table(tot, [lambda r: r["name"], lambda r: pct(r["total_return"]), lambda r: num(r["sharpe"]),
                     lambda r: num(r["sortino"]), lambda r: num(r["calmar"]), lambda r: pct(r["max_drawdown"]),
                     lambda r: f"{int(r['trades'])}", lambda r: pct(r["win_rate"], 0),
                     lambda r: num(r["profit_factor"]), lambda r: num(r["payoff"]),
                     lambda r: num(r["exp_R_per_trade"], sign=True), lambda r: pct(r["avg_exposure"])],
               ["模型", "總報酬", "Sharpe", "Sortino", "Calmar", "最大回撤", "交易", "勝率", "PF", "賺賠比",
                "每筆 R", "平均曝險"])
    t2 = table(tot, [lambda r: r["name"], lambda r: pct(r["acceptance_rate"], 0),
                     lambda r: num(r["accepted_mean_R"], sign=True), lambda r: num(r["rejected_mean_R"], sign=True),
                     lambda r: num(r["accepted_total_R"], 1, sign=True),
                     lambda r: pct(r["losing_rejection_rate"], 0), lambda r: pct(r["winning_retention_rate"], 0),
                     lambda r: f"{pct(r['top10_retention'], 0)}（{int(r['top10_n'])} 筆）",
                     lambda r: pct(r["whipsaw_rate_accepted"], 0),
                     lambda r: num(r["whipsaw_loss_accepted_R"], 1, sign=True)],
               ["模型", "接受率", "接受的平均 R", "拒絕的平均 R", "接受的 R 總和", "虧損交易拒絕率",
                "獲利交易保留率", "Top 10% 保留", "接受中的 whipsaw 率", "接受中的 whipsaw 損失 R"])
    has_rand = "random_sharpe_median" in tot
    t3 = table(tot[tot["model"] != "M0"],
               [lambda r: r["name"], lambda r: num(r["sharpe"]),
                lambda r: f"[{num(r['sharpe_diff_lo'])}, {num(r['sharpe_diff_hi'])}]",
                lambda r: num(r.get("random_sharpe_median")) if has_rand else "—",
                lambda r: pct(r.get("model_sharpe_pctile_vs_random"), 0) if has_rand else "—",
                lambda r: num(r["sharpe_cost2x"])],
               ["模型", "Sharpe", "與 M0 的 Sharpe 差 95% CI（block bootstrap）", "相同接受率隨機拒絕的 Sharpe 中位數",
                "模型勝過隨機的比例", "成本加倍後 Sharpe"])
    m0_cost2x = tot.loc[tot["model"] == "M0", "sharpe_cost2x"].iloc[0]

    pf = byf.pivot(index="model", columns="fold", values="sharpe").reindex(list(NAMES))
    pa = byf.pivot(index="model", columns="fold", values="acceptance_rate").reindex(list(NAMES))
    t4 = ["| 模型 | fold 1 Sharpe | fold 2 | fold 3 | fold 1 接受率 | fold 2 | fold 3 |", "|" + "---|" * 7]
    for k in NAMES:
        t4.append(f"| {NAMES[k]} | " + " | ".join(num(pf.loc[k, i]) for i in [1, 2, 3]) + " | "
                  + " | ".join(pct(pa.loc[k, i], 0) for i in [1, 2, 3]) + " |")
    t4 = "\n".join(t4)

    sel = byf[byf["model"] != "M0"][["model", "fold", "params", "threshold", "inner_n", "inner_accepted",
                                      "inner_objective"]]
    t5 = table(sel, [lambda r: r["model"], lambda r: str(r["fold"]), lambda r: f"`{r['params']}`",
                     lambda r: str(r["threshold"]),
                     lambda r: f"{r['inner_accepted']:.0f}／{r['inner_n']:.0f}" if pd.notna(r["inner_n"]) else "—",
                     lambda r: num(r["inner_objective"], 1, sign=True)],
               ["模型", "fold", "選出參數", "門檻", "內層接受／事件", "內層 R 總和"])

    pm = tot[tot["model"] != "M0"]
    t6 = table(pm, [lambda r: r["name"], lambda r: num(r.get("roc_auc")), lambda r: num(r.get("pr_auc")),
                    lambda r: num(r.get("brier"), 3), lambda r: num(r.get("mae")), lambda r: num(r.get("rmse")),
                    lambda r: num(r.get("ic"), sign=True), lambda r: num(r.get("rank_ic"), sign=True)],
               ["模型", "ROC-AUC", "PR-AUC", "Brier", "MAE", "RMSE", "IC", "Rank IC"])
    q["name"] = q["model"].map(NAMES)
    t7 = table(q, [lambda r: r["name"], lambda r: num(r["low_R"], sign=True), lambda r: num(r["mid_R"], sign=True),
                   lambda r: num(r["high_R"], sign=True), lambda r: f"{int(r['low_n'])}／{int(r['high_n'])}"],
               ["模型", "低分 1/3 平均 R", "中", "高分 1/3", "筆數（低／高）"])

    icp = ic.pivot(index="factor", columns="fold", values="ic_R").loc[s30.FEATURES]
    ich = ic[ic["fold"] == 3].set_index("factor").loc[s30.FEATURES]
    t8 = ["| 因子 | fold 1 | fold 2 | fold 3 | fold 3 前半 | fold 3 後半 | 型態 |", "|" + "---|" * 7]
    for c in s30.FEATURES:
        kind = "0/1" if c.startswith("rg_") else "連續"
        t8.append(f"| `{c}` | " + " | ".join(num(icp.loc[c, i], sign=True) for i in [1, 2, 3]) + " | "
                  + f"{num(ich.loc[c, 'ic_R_first_half'], sign=True)} | {num(ich.loc[c, 'ic_R_second_half'], sign=True)} | {kind} |")
    t8 = "\n".join(t8)

    t9 = ""
    if abl is not None:
        rows = ["| 移除的因子 | " + " | ".join(f"{m} ΔSharpe／ΔR 總和" for m in abl["model"].unique()) + " |",
                "|" + "---|" * (1 + abl["model"].nunique())]
        for c in s30.FEATURES:
            cells = []
            for mname in abl["model"].unique():
                r = abl[(abl["model"] == mname) & (abl["dropped"] == c)].iloc[0]
                cells.append(f"{num(r['d_sharpe'], sign=True)}／{num(r['d_accepted_total_R'], 1, sign=True)}")
            rows.append(f"| `{c}` | " + " | ".join(cells) + " |")
        t9 = "\n".join(rows)

    m0 = tot[tot["model"] == "M0"].iloc[0]
    md = f"""# Stage 3：多因子濾網研究（Supertrend meta-labeling）

> 只列數字與觀察，不判斷因子或模型的去留。規則見 `docs/methodology.md` 第 7 節。
> BTC/USD（Bitstamp）。測試期 2016–2021（3 個擴展 fold，每段 2 年，各自從空手、1,000,000 美元、每筆風險 1% 開始），全部用完整回測引擎、扣成本（手續費 0.1%＋滑價 0.05% 每邊）。
> ⚠️ 2017–2021 在 Stage 2 已被看過，結果偏樂觀。最終 holdout（2022–2026）尚未使用。

## 1. 資料規模

- 事件：2013–2021 共 {len(ev)} 次翻多（{int(ev['R'].notna().sum())} 筆已出場），勝率 {pct(ev['win'].mean(), 0)}，平均 R {num(ev['R'].mean(), sign=True)}。
- 測試期候選事件 {int(m0['candidates'])} 筆；Top 10% 的門檻是 R ≥ {cfg['top10_cut_R']:.2f}，只有 {int(m0['top10_n'])} 筆。
- 每個 fold 最終模型的訓練事件：{'／'.join(str(int(((ev['exit_date'] < f['test'][0]) & ev['R'].notna()).sum())) for f in FOLDS)} 筆；內層驗證事件：{'／'.join(f"{v:.0f}" for v in byf.loc[byf['model'] == 'M2_ridge_C', 'inner_n'])} 筆（fold 1／2／3）。
- 試驗數：{cfg['trials_logged']} 組（設定 × 門檻 × fold），另有 ablation 重跑。

## 2. 交易績效（2016–2021 串接）

{t1}

![equity](figures/equity_drawdown.png)

平均曝險約 10%，報酬的絕對值很小；同期買進持有見 `figures/equity_vs_buyhold.png`。

## 3. 濾網指標（以原始 Supertrend 的候選交易為基準）

{t2}

![accepted](figures/accepted_vs_rejected.png)

## 4. 是否只是靠少做交易

{t3}

- M0 成本加倍後 Sharpe：{num(m0_cost2x)}。
- 「模型勝過隨機的比例」：在每個 fold 隨機接受相同筆數的翻多（{'500' if has_rand else '—'} 次，完整回測），模型 Sharpe 高於隨機結果的比例。

## 5. 各 fold

{t4}

## 6. 預測能力（測試期事件）

{t6}

分數三分位（每個 fold 內分組再合併）的實際平均 R：

{t7}

## 7. 選出的參數（內層逐年驗證）

{t5}

決策樹規則（可讀的 if-else）：`models/tree_rules.md`；葉節點的筆數、勝率、平均 R、whipsaw 率：`models/tree_leaves.csv`；樹圖：`figures/tree_*.png`。

## 8. 單因子研究（各 fold 的開發期內）

因子與 R 的 Spearman 相關：

{t8}

分桶、相關矩陣、雙因子交互作用：`factors/`（每個 fold 一份），heatmap 見 `factors/fold*_interaction.png`、`factors/fold*_spearman_matrix.png`。

## 9. Ablation（逐一移除因子，重跑選擇與測試）

{t9 or '未執行'}

Δ 為移除後減去完整版本；正值代表移除該因子後反而變好。

## 10. 研究限制

- **樣本太少**：每個 fold 只有 40–70 筆訓練事件、測試期每段約 15 筆。Top 10% 只有 {int(m0['top10_n'])} 筆，保留率每差 1 筆就差 {100 / max(int(m0['top10_n']), 1):.0f} 個百分點。
- **報酬高度集中**：少數大賺的交易決定了大部分損益，拒絕其中一筆就足以讓結果翻轉。
- **多重檢定**：{cfg['trials_logged']} 組試驗、13 個模型；表現最好的模型有很大成分可能是運氣。
- **測試期被看過**：2017–2021 在 Stage 2 用過；只有最終 holdout 是乾淨的。
- **內層驗證的分數門檻**是用逐年模型的樣本外分數決定，最終模型重訓後分數尺度可能不同（尤其決策樹的機率只有少數幾種值）。
- 缺值以訓練集中位數補值（整欄缺值補 0）：ETH 相對強弱 2017-08 前、HMM 2014 年前。

## 11. 重現

- `stages/s30_events.py` → `s31_factors.py` → `s32_models.py` → `s33_report.py`（在 `stages/` 底下執行）。
- 設定、seed、範圍：`models/config.json`；所有試驗：`models/trial_log.csv`；每筆候選事件的分數與決策：`models/decisions.csv`。
"""
    (ROOT / "summary.md").write_text(md)
    print("ok")


if __name__ == "__main__":
    main()
