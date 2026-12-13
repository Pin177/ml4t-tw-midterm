"""Stage 3 為什麼效果差：把幾個結構性原因量化（只用 2013–2021 的 BTC 事件，純描述）。

用法（stages/ 底下）：../.venv/bin/python s40_diagnosis.py
輸出：reports/stage4/diagnosis.csv、印出摘要
"""
import numpy as np
import pandas as pd

import backtest as bt
import s30_events as s30

OUT = s30.s20.bt.REPORTS / "stage4"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = pd.read_csv(s30.OUT / "events.csv", parse_dates=["signal_date", "exit_date"])
    e = ev[ev["R"].notna()]
    R = e["R"].sort_values(ascending=False)
    n = len(R)
    win, loss = e.loc[e["R"] > 0, "R"], e.loc[e["R"] <= 0, "R"]
    out = {}
    out["events"] = n
    out["total_R"] = R.sum()
    for k in (3, 5, 9):
        out[f"total_R_without_top{k}"] = R.iloc[k:].sum()
    out["win_rate"] = (e["R"] > 0).mean()
    out["avg_win_R"] = win.mean()
    out["avg_loss_R"] = loss.mean()
    # 拒絕一筆交易「划算」的條件：P(win) × avg_win + (1 − P) × avg_loss < 0
    out["breakeven_win_prob_to_reject"] = -loss.mean() / (win.mean() - loss.mean())
    # 成本占每筆風險的比例（以平均進場價與每股風險估計）
    rt_cost = e["entry_price"] * (2 * bt.FEE + bt.TAX) + 2 * bt.SLIP_TICKS * e["entry_price"].map(bt.tick)
    out["avg_cost_in_R"] = (rt_cost / e["risk_per_share"]).mean()
    out["avg_R"] = e["R"].mean()
    # 交易結果主要由進場後的趨勢長度決定
    out["spearman_R_vs_holding_days"] = e["R"].corr(e["holding_days"], method="spearman")
    out["spearman_R_vs_mfe"] = e["R"].corr(e["mfe"], method="spearman")
    # 統計檢定力：Spearman IC 的標準誤 ≈ 1/sqrt(n−1)
    for m in (40, 70, 400, 1500):
        out[f"ic_se_n{m}"] = 1 / np.sqrt(m - 1)
    out["n_needed_ic0.10_2se"] = int(np.ceil((2 / 0.10) ** 2 + 1))
    out["n_needed_ic0.05_2se"] = int(np.ceil((2 / 0.05) ** 2 + 1))
    s = pd.Series(out)
    s.to_csv(OUT / "diagnosis.csv", header=["value"])
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
