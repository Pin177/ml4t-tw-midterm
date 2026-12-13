"""Stage 4 報告。先跑 s40、s41、s42。

用法（stages/ 底下）：../.venv/bin/python s43_report.py [--v2|--v3]
輸出：reports/stage4/summary.md、reports/stage4/figures/
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import s41_pool_events as s41
import s42_pooled as s42
from s31_factors import FOLDS
from s33_report import num, pct, table

OUT = s41.OUT
FIG = OUT / "figures"
NAMES = {"M0": "M0 原始 Supertrend", "P2_logit_A": "Logistic・獲利", "P2_ridge_C": "Ridge・報酬",
         "P3_tree_A": "決策樹・獲利", "P3_tree_B": "決策樹・whipsaw", "P4_tree_C": "決策樹・報酬",
         "P5_rf_A": "RF・獲利", "P5_rf_C": "RF・報酬", "P6_lgbm_A": "LightGBM・獲利",
         "P6_lgbm_C": "LightGBM・報酬", "P7_rulefit_C": "RuleFit・報酬"}


def score_buckets(dec):
    rows = []
    for m, d in dec.groupby("model"):
        d = d[d["R"].notna() & d["score"].notna()].copy()
        d = d[d.groupby("fold")["score"].transform("size") >= 5]  # 全部拒絕的 fold 沒有分數
        if d.empty:
            continue
        d["q"] = d.groupby("fold")["score"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
        g = d.groupby("q")["R"].agg(["mean", "size"])
        rows.append(dict(model=m, **{f"q{int(k) + 1}": v for k, v in g["mean"].items()},
                         n_per_bucket=int(g["size"].median())))
    return pd.DataFrame(rows)


def main():
    import sys
    global OUT, FIG
    if "--v2" in sys.argv or "--v3" in sys.argv:
        v = "v3" if "--v3" in sys.argv else "v2"
        OUT = s41.OUT.parent / f"stage4_{v}"
        FIG = OUT / "figures"
        feats = s41.FEATURES_V3 if v == "v3" else s41.FEATURES_V2
    else:
        feats = s41.FEATURES
    FIG.mkdir(parents=True, exist_ok=True)
    tot = pd.read_csv(OUT / "results_all.csv")
    byf = pd.read_csv(OUT / "results_by_fold.csv")
    dec = pd.read_csv(OUT / "decisions_pool.csv", parse_dates=["signal_date"])
    eq = pd.read_csv(OUT / "equity_main.csv", index_col=0, parse_dates=True)
    imp = pd.read_csv(OUT / "importance.csv")
    diag = pd.read_csv(s41.OUT / "diagnosis.csv", index_col=0)["value"]
    pool = pd.read_csv(OUT / "pool_events.csv", parse_dates=["signal_date"])
    cfg = json.loads((OUT / "config.json").read_text())
    uni = pd.read_csv(s41.UNI / "universe.csv")
    tot["name"] = tot["model"].map(NAMES)

    # 圖：分數五分位的實際 R（跨股票測試事件）
    sb = score_buckets(dec)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.08
    for i, (_, r) in enumerate(sb.iterrows()):
        ax.bar(np.arange(5) + (i - len(sb) / 2) * w, [r.get(f"q{k}") for k in range(1, 6)], width=w, label=r["model"])
    base = pool[(pool["signal_date"] >= s41.bt.TEST_START) & pool["R"].notna()]["R"].mean()
    ax.axhline(base, color="black", lw=1, ls="--", label="all candidates")
    ax.set_xticks(range(5), ["q1 (low score)", "q2", "q3", "q4", "q5 (high score)"])
    ax.set_ylabel("mean event R")
    ax.legend(fontsize=7, ncol=4)
    ax.set_title("Pooled test events 2016-2021: realised R by model-score quintile (within fold)")
    fig.tight_layout()
    fig.savefig(FIG / "score_quintiles_pool.png", dpi=110)
    plt.close(fig)

    show = ["M0", "P2_logit_A", "P2_ridge_C", "P3_tree_B", "P4_tree_C", "P6_lgbm_C", "P7_rulefit_C"]
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for c in show:
        if c not in eq:
            continue
        ax[0].plot(eq.index, eq[c] / 1e6, lw=1.6 if c == "M0" else 1, color="black" if c == "M0" else None, label=c)
        ax[1].plot(eq.index, eq[c] / eq[c].cummax() - 1, lw=1.6 if c == "M0" else 1,
                   color="black" if c == "M0" else None)
    ax[0].legend(fontsize=8, ncol=4)
    ax[0].set_title("BTC trading, test periods 2016-2021 (models trained on pooled events)")
    ax[1].set_ylabel("drawdown")
    fig.tight_layout()
    fig.savefig(FIG / "equity_main.png", dpi=110)
    plt.close(fig)

    for kind in ["importance", "coef"]:
        d = imp[imp["kind"] == kind]
        if d.empty:
            continue
        cols = [c for c in feats if c in d]
        mat = d.set_index(d["model"] + " f" + d["fold"].astype(str))[cols]
        fig, ax = plt.subplots(figsize=(12, 0.35 * len(mat) + 2))
        v = np.nanmax(np.abs(mat.to_numpy(float)))
        im = ax.imshow(mat.to_numpy(float), cmap="RdBu_r" if kind == "coef" else "viridis",
                       vmin=-v if kind == "coef" else 0, vmax=v)
        ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=8)
        ax.set_yticks(range(len(mat)), mat.index, fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(f"{kind} by model and fold")
        fig.tight_layout()
        fig.savefig(FIG / f"stability_{kind}.png", dpi=110)
        plt.close(fig)

    m = tot[tot["model"] != "M0"]
    t_pool = table(m, [lambda r: r["name"], lambda r: pct(r["pool_acceptance"], 0),
                       lambda r: num(r["pool_accepted_mean_R"], 3, True), lambda r: num(r["pool_rejected_mean_R"], 3, True),
                       lambda r: f"{num(r['pool_diff_R'], 3, True)} [{num(r['pool_diff_lo'], 3, True)}, {num(r['pool_diff_hi'], 3, True)}]",
                       lambda r: num(r["pool_auc"]), lambda r: num(r["pool_rank_ic"], 3, True),
                       lambda r: pct(r["pool_top10_retention"], 0), lambda r: pct(r["pool_winning_retention"], 0),
                       lambda r: pct(r["pool_losing_rejection"], 0)],
                  ["模型", "接受率", "接受的平均 R", "拒絕的平均 R", "差（95% CI，月份群集 bootstrap）", "AUC",
                   "Rank IC", "Top 10% 保留", "獲利交易保留", "虧損交易拒絕"])
    has_rand = "model_sharpe_pctile_vs_random" in tot
    t_0050 = table(tot, [lambda r: r["name"], lambda r: pct(r["total_return"]), lambda r: num(r["sharpe"]),
                         lambda r: pct(r["max_drawdown"]), lambda r: f"{int(r['trades'])}",
                         lambda r: pct(r["acceptance_rate"], 0), lambda r: num(r["accepted_mean_R"], 2, True),
                         lambda r: pct(r["top10_retention"], 0),
                         lambda r: "—" if pd.isna(r.get("sharpe_diff_lo")) else f"[{num(r['sharpe_diff_lo'])}, {num(r['sharpe_diff_hi'])}]",
                         lambda r: pct(r.get("model_sharpe_pctile_vs_random"), 0) if has_rand else "—",
                         lambda r: num(r["sharpe_cost2x"])],
                    ["模型", "總報酬", "Sharpe", "最大回撤", "交易", "接受率", "接受的平均 R", "Top 10% 保留",
                     "與 M0 Sharpe 差 95% CI", "勝過隨機", "成本加倍 Sharpe"])

    f_rows = ["| 模型 | " + " | ".join(f"fold {k} 差 R／AUC／BTC Sharpe" for k in (1, 2, 3)) + " |", "|" + "---|" * 4]
    for k in NAMES:
        if k == "M0":
            continue
        cells = []
        for fo in (1, 2, 3):
            r = byf[(byf["model"] == k) & (byf["fold"] == fo)]
            r = r.iloc[0] if len(r) else None
            cells.append("—" if r is None else f"{num(r['pool_diff_R'], 3, True)}／{num(r['pool_auc'])}／{num(r['sharpe'])}")
        f_rows.append(f"| {NAMES[k]} | " + " | ".join(cells) + " |")
    m0f = byf[byf["model"] == "M0"].set_index("fold")["sharpe"]
    f_rows.append("| M0（BTC Sharpe） | " + " | ".join(num(m0f.get(k)) for k in (1, 2, 3)) + " |")
    t_fold = "\n".join(f_rows)

    sel = byf[byf["model"] != "M0"][["model", "fold", "params", "threshold", "n_train", "inner_n", "inner_accepted"]]
    t_sel = table(sel, [lambda r: r["model"], lambda r: str(r["fold"]), lambda r: f"`{r['params']}`",
                        lambda r: str(r["threshold"]),
                        lambda r: "—" if pd.isna(r["n_train"]) else f"{int(r['n_train'])}",
                        lambda r: "—" if pd.isna(r["inner_n"]) else f"{int(r['inner_accepted'])}／{int(r['inner_n'])}"],
                  ["模型", "fold", "選出參數", "門檻", "最終訓練事件", "內層接受／事件"])

    pe = pool[pool["R"].notna()]
    md = f"""# Stage 4（BTC）：跨幣種事件的 meta-labeling

> 只列數字與觀察，去留由研究者決定。規則見 `docs/methodology.md` 第 8 節。
> ⚠️ 2016–2021 在 Stage 2、3 已被看過，結果偏樂觀；最終 holdout（2022–2026）未使用。

## 1. BTC 事件的結構（2013–2021，`diagnosis.csv`）

| 項目 | 數值 |
|---|---|
| 事件數 | {int(diag['events'])} |
| R 總和 | {num(diag['total_R'], 1, True)} |
| 拿掉最好的 3／5／9 筆後的 R 總和 | {num(diag['total_R_without_top3'], 1, True)}／{num(diag['total_R_without_top5'], 1, True)}／{num(diag['total_R_without_top9'], 1, True)} |
| 勝率；平均贏／平均輸 | {pct(diag['win_rate'], 0)}；{num(diag['avg_win_R'], 2, True)}R／{num(diag['avg_loss_R'], 2, True)}R |
| 拒絕一筆交易划算所需的勝率上限 | {pct(diag['breakeven_win_prob_to_reject'], 0)} |
| 平均每筆 R；平均每筆來回成本 | {num(diag['avg_R'], 2, True)}R；{num(diag['avg_cost_in_R'], 2)}R |
| R 與持有天數／MFE 的 Spearman | {num(diag['spearman_R_vs_holding_days'])}／{num(diag['spearman_R_vs_mfe'])} |
| IC 標準誤：n = 40／70／400／1,500 | {num(diag['ic_se_n40'], 3)}／{num(diag['ic_se_n70'], 3)}／{num(diag['ic_se_n400'], 3)}／{num(diag['ic_se_n1500'], 3)} |
| 2 個標準誤測到 IC 0.10／0.05 所需事件數 | {int(diag['n_needed_ic0.10_2se'])}／{int(diag['n_needed_ic0.05_2se'])} |

## 2. 資料

- 幣種池：2018–2021 每年前 20 大（前一年 Binance USDT 成交額；2018 只有 5 個），聯集 {uni['coin'].nunique()} 個；加上 BTC（Bitstamp，2013 起）。
- 事件：{len(pool)} 筆（{int(pe.shape[0])} 筆已出場），勝率 {pct(pe['win'].mean(), 0)}，平均 R {num(pe['R'].mean(), 3, True)}。
- 測試期（2016–2021）跨幣種候選事件 {int(tot.loc[tot['model'] == 'M0', 'pool_candidates'].iloc[0])} 筆；BTC 候選事件 {int(tot.loc[tot['model'] == 'M0', 'candidates'].iloc[0])} 筆。
- 試驗數：{cfg['trials_logged']} 組。

## 3. 跨幣種測試事件（2016–2021）：濾網有沒有分出好壞

{t_pool}

全部候選的平均 R：{num(tot.loc[tot['model'] == 'M0', 'pool_accepted_mean_R'].iloc[0], 3, True)}。

![quintiles](figures/score_quintiles_pool.png)

## 4. 套用到 BTC 的實際交易（完整回測）

{t_0050}

![equity](figures/equity_main.png)

## 5. 各 fold

{t_fold}

## 6. 選出的參數

{t_sel}

樹規則：`tree_rules.md`；重要性／係數：`figures/stability_*.png`、`importance.csv`。

## 7. 限制

- 加密貨幣日線 Supertrend 翻多很少（每個幣每年約 3–4 次），跨幣種事件只有約 250 筆，遠少於 0050 股票池；2016–2017 的開發期幾乎只有 BTC 自己的事件。
- 與 Stage 3 相同的規則：內層驗證沒有任何設定達到最少接受筆數時，該 fold **全部拒絕**（不交易），選出參數表中門檻標示 `none`。fold 1（2016–2017）的開發期只有 BTC 事件，多數模型因此在 2016–2017 不交易，這會壓低它們和 M0 的比較。
- 幣種之間高度相關（大多跟著 BTC），有效樣本數比筆數少；信賴區間以月份群集 bootstrap 處理。
- 2016–2021 已被看過多次；最終 holdout 才是乾淨的檢驗。
"""
    (OUT / "summary.md").write_text(md)
    print("ok")


if __name__ == "__main__":
    main()
