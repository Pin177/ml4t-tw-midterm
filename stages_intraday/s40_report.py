"""日內研究報告：圖表與表格（reports/intraday/figures/、reports/intraday/tables.md）。

用法：.venv/bin/python stages_intraday/s40_report.py
summary.md 是人工撰寫，引用這裡產生的表格與圖。
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

FIG = C.REPORT / "figures"
# 參考色盤（dataviz skill references/palette.md 淺色版），依固定順序使用
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
GRAY = "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Heiti TC", "PingFang TC", "Arial Unicode MS", "sans-serif"],
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 12, "axes.titlecolor": TEXT, "figure.dpi": 130,
    "axes.unicode_minus": False,
})


def fmt(df, pct=(), dec=2):
    d = df.copy()
    for c in d.columns:
        if c in pct:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.2%}")
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:,.{dec}f}")
    return md(d)


def md(d):
    d = d.astype(object).where(d.notna(), "")
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def line_chart(series, title, path, ylabel="權益（元）"):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for k, (name, s) in enumerate(series.items()):
        color = GRAY if name.startswith(("baseline", "M0", "日盤買進")) else SERIES[k % len(SERIES)]
        ax.plot(s.index, s.values, lw=2, color=color, label=name)
    ax.axhline(C.CAPITAL, color=TEXT2, lw=0.8)
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.2f}M"))
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    R = C.REPORT
    out = []

    # ---- baseline
    b = pd.read_csv(R / "baseline" / "summary.csv", index_col=0).T
    cols = ["total_return", "sharpe", "sharpe_ci_lo", "sharpe_ci_hi", "mdd_bar", "mdd_daily", "trades", "win_rate",
            "avg_R", "trades_per_day", "gross_pnl", "cost_total", "cost_to_gross_abs", "eod_exits", "eod_same_bar",
            "skip_zero_contracts", "flips_up"]
    out.append("## Baseline\n\n" + fmt(b[cols].reset_index().rename(columns={"index": "row"}),
                                       pct=["total_return", "mdd_bar", "mdd_daily", "win_rate"]))
    late = pd.read_csv(R / "baseline" / "late_entries.csv")
    out.append("### 收盤前與跨日進場\n\n" + fmt(late, pct=["win_rate"]))
    es = pd.read_csv(R / "events" / "event_summary.csv", index_col=0).T
    out.append("### 事件層級（每次翻多 1 口）\n\n" + fmt(es.reset_index().rename(columns={"index": "row"}),
                                                  pct=["win_rate", "eod_share", "whipsaw_10_rate",
                                                       "zero_contract_share"]))
    d = pd.read_csv(R / "baseline" / "daily_equity.csv", index_col=0, parse_dates=True)
    line_chart({"1 分 K": d["1min"], "5 分 K": d["5min"], "15 分 K": d["15min"],
                "日盤買進持有 1 口": d["day_buy_hold_1lot"]},
               "Baseline 研究期權益（2025-12-15 ～ 2026-07-31）", FIG / "baseline_equity.png")

    # ---- 事件：時段
    ev = pd.read_csv(R / "events" / "events_1min.csv", parse_dates=["signal_time"])
    ev["hour"] = pd.cut(ev["min_since_open"], [0, 30, 60, 120, 180, 240, 270, 301], right=False,
                        labels=["08:45–09:15", "09:15–09:45", "09:45–10:45", "10:45–11:45", "11:45–12:45",
                                "12:45–13:15", "13:15–13:45"])
    g = ev.groupby("hour", observed=True).agg(events=("R", "size"), win_rate=("win", "mean"), avg_R=("R", "mean"),
                                              avg_net_pts=("pnl_per_contract", lambda x: x.mean() / 50),
                                              eod_share=("exit_reason", lambda x: x.str.startswith("eod").mean()),
                                              zero_contract_share=("contracts_at_start", lambda x: (x == 0).mean()))
    out.append("### 1 分 K 翻多依時段（事件層級）\n\n" + fmt(g.reset_index(), pct=["win_rate", "eod_share",
                                                                             "zero_contract_share"]))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(range(len(g)), g["avg_R"], color=SERIES[0], width=0.6)
    for i, (v, n) in enumerate(zip(g["avg_R"], g["events"])):
        ax.annotate(f"n={n}", (i, v), xytext=(0, 3 if v >= 0 else -11), textcoords="offset points",
                    ha="center", fontsize=8, color=TEXT2)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(range(len(g)), g.index.astype(str), fontsize=8)
    ax.set_ylabel("平均 R（1 口）")
    ax.set_title("1 分 K 翻多：訊號時段與平均 R（研究期，事件層級）", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "events_by_time.png")
    plt.close(fig)

    # ---- stage 2
    s2 = pd.read_csv(R / "stage2" / "1min" / "summary.csv")
    out.append("## Stage 2（1 分 K，測試月 2026-02 ～ 07 串接）\n\n" + fmt(
        s2[["filter", "total_return", "sharpe", "mdd_daily", "trades", "win_rate", "avg_R", "sharpe_cost2x",
            "sharpe_diff", "sharpe_diff_lo", "sharpe_diff_hi", "mean_diff_bp", "mean_diff_lo_bp", "mean_diff_hi_bp"]],
        pct=["total_return", "mdd_daily", "win_rate"]))
    f2 = pd.read_csv(R / "stage2" / "1min" / "folds.csv")
    out.append("### 各 fold\n\n" + fmt(
        f2[["filter", "fold", "month", "params", "plateau", "train_sharpe", "train_trades", "test_flips", "accept_rate",
            "total_return", "sharpe", "trades", "win_rate", "avg_R"]], pct=["total_return", "win_rate", "accept_rate"]))
    r2 = pd.read_csv(R / "stage2" / "1min" / "daily_returns.csv", index_col=0, parse_dates=True)
    line_chart({k: C.CAPITAL * (1 + r2[k]).cumprod() for k in r2.columns},
               "Stage 2 濾網：測試月串接權益（1 分 K）", FIG / "stage2_equity.png")

    # ---- stage 3
    s3 = pd.read_csv(R / "stage3" / "1min" / "summary.csv")
    out.append("## Stage 3（1 分 K meta-labeling，測試月串接）\n\n" + fmt(
        s3[["model", "total_return", "sharpe", "mdd_daily", "trades", "acceptance_rate", "sharpe_cost2x",
            "sharpe_diff_lo", "sharpe_diff_hi", "random_sharpe_mean", "random_sharpe_p5", "random_sharpe_p95",
            "pct_random_below"]], pct=["total_return", "mdd_daily", "acceptance_rate", "pct_random_below"]))
    out.append("### 事件層級\n\n" + fmt(
        s3[["model", "candidates", "accepted", "accepted_mean_R", "rejected_mean_R", "acc_minus_rej_R",
            "acc_minus_rej_lo", "acc_minus_rej_hi", "rank_ic", "auc_win", "losing_rejection_rate",
            "winning_retention_rate", "top10_retention"]],
        pct=["losing_rejection_rate", "winning_retention_rate", "top10_retention"], dec=3))
    f3 = pd.read_csv(R / "stage3" / "1min" / "folds.csv")
    out.append("### 各 fold\n\n" + fmt(f3, pct=["total_return", "win_rate"]))

    m = s3[s3["model"] != "M0"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(m))
    ax.hlines(y, m["random_sharpe_p5"], m["random_sharpe_p95"], color=GRID, lw=6, label="隨機拒絕 5–95%")
    ax.scatter(m["random_sharpe_mean"], y, color=GRAY, s=30, zorder=3, label="隨機拒絕平均")
    ax.scatter(m["sharpe"], y, color=SERIES[0], s=50, zorder=4, label="模型")
    m0 = s3.loc[s3["model"] == "M0", "sharpe"].iloc[0]
    ax.axvline(m0, color=SERIES[1], lw=1.5, label=f"M0 全收 {m0:.2f}")
    ax.set_yticks(y, m["model"], fontsize=9)
    ax.set_xlabel("測試月串接 Sharpe（日報酬年化）")
    ax.set_title("Stage 3：模型 vs 相同接受數的隨機拒絕（1 分 K）", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(FIG / "stage3_vs_random.png")
    plt.close(fig)
    r3 = pd.read_csv(R / "stage3" / "1min" / "daily_returns.csv", index_col=0, parse_dates=True)
    pick = ["M0", "M2_logit_A", "M2_ridge_C", "M3_tree_A", "M6_lgbm_A", "M6_lgbm_C"]
    line_chart({k: C.CAPITAL * (1 + r3[k]).cumprod() for k in pick if k in r3},
               "Stage 3：測試月串接權益（1 分 K，部分模型）", FIG / "stage3_equity.png")

    # ---- 每日重置 vs 跨日串接（methodology 10.11）
    bd = R / "baseline_daily_reset" / "summary.csv"
    if bd.exists():
        bdf = pd.read_csv(bd, index_col=0).T
        keys = ["5min", "5min_cost2x", "1min", "1min_cost2x", "15min"]
        both = pd.concat([b.loc[keys].assign(mode="concat"), bdf.loc[keys].assign(mode="daily")])
        cmp_cols = ["mode", "total_return", "sharpe", "sharpe_ci_lo", "sharpe_ci_hi", "mdd_daily", "flips_up",
                    "trades", "trades_per_day", "win_rate", "avg_R", "skip_zero_contracts", "zero_contract_share",
                    "gross_pnl", "cost_total", "cost_to_gross_abs", "eod_exits", "flips_up_last_bar_dropped"]
        out.append("## 每日重置 vs 跨日串接：Baseline\n\n" + fmt(
            both[cmp_cols].reset_index().rename(columns={"index": "row"}),
            pct=["total_return", "mdd_daily", "win_rate", "zero_contract_share"]))
        esd = pd.read_csv(R / "events" / "event_summary_daily.csv", index_col=0).T
        out.append("### 每日重置：事件層級\n\n" + fmt(esd.reset_index().rename(columns={"index": "row"}),
                                                pct=["win_rate", "eod_share", "whipsaw_10_rate", "zero_contract_share"]))
        dd = pd.read_csv(R / "baseline_daily_reset" / "daily_equity.csv", index_col=0, parse_dates=True)
        line_chart({"5 分 K 跨日串接": d["5min"], "5 分 K 每日重置": dd["5min"],
                    "1 分 K 跨日串接": d["1min"], "1 分 K 每日重置": dd["1min"]},
                   "Baseline：每日重置 vs 跨日串接", FIG / "baseline_daily_vs_concat.png")
        for stage, key in [("stage2", "filter"), ("stage3", "model")]:
            for fq in ["5min", "1min"]:
                p = R / stage / f"{fq}_daily" / "summary.csv"
                if not p.exists():
                    continue
                sd = pd.read_csv(p)
                cols_ = [key, "total_return", "sharpe", "mdd_daily", "trades", "win_rate", "avg_R", "sharpe_cost2x",
                         "sharpe_diff", "sharpe_diff_lo", "sharpe_diff_hi"]
                if stage == "stage3":
                    cols_ += ["acceptance_rate", "random_sharpe_mean", "random_sharpe_p5", "random_sharpe_p95",
                              "pct_random_below", "accepted_mean_R", "rejected_mean_R", "auc_win", "rank_ic"]
                cols_ = [x for x in cols_ if x in sd]
                out.append(f"## 每日重置：{stage}（{fq}，測試月串接）\n\n" + fmt(
                    sd[cols_], pct=["total_return", "mdd_daily", "win_rate", "acceptance_rate", "pct_random_below"]))
                fp = R / stage / f"{fq}_daily" / "folds.csv"
                out.append("### 各 fold\n\n" + fmt(pd.read_csv(fp), pct=["total_return", "win_rate", "accept_rate"]))
        cd = R / "events" / "causality_daily.csv"
        if cd.exists():
            out.append("## 每日重置：因果性檢查\n\n" + md(pd.read_csv(cd, index_col=0).reset_index()))

    c = pd.read_csv(R / "events" / "causality.csv", index_col=0)
    out.append("## 因果性檢查（截斷後最大差異）\n\n" + md(c.reset_index()))
    (R / "tables.md").write_text("# 日內研究表格（自動產生）\n\n" + "\n\n".join(out) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
