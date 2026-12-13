"""日內 Baseline：Supertrend(10, 3) 翻多買、翻空賣、收盤強制平倉（methodology 10.4–10.6）。

用法：.venv/bin/python stages_intraday/s10_baseline.py [--mode concat|daily]
輸出：reports/intraday/baseline/（concat）、reports/intraday/baseline_daily_reset/（daily）
"""
import json

import numpy as np
import pandas as pd

import common as C
import engine as E
from s10_supertrend_baseline import supertrend  # stages/ 的原始實作，未修改

OUT = C.REPORT / "baseline"


MODES = ("concat", "daily")


def per_day(bars, fn):
    """fn(當天的 K 棒) → 同索引的 Series／DataFrame；逐日計算後接回（每日重置模式）。"""
    return pd.concat([fn(g) for _, g in bars.groupby("day", sort=False)])


def _supertrend_day(g):
    if len(g) < 10:  # 暖機不足：整天沒有有效值
        return pd.DataFrame({"atr": np.nan, "line": np.nan, "trend": 0}, index=g.index)
    return supertrend(g["high"], g["low"], g["close"])


def add_supertrend(bars, mode="concat"):
    """mode = concat：日盤 K 棒跨日串接計算（不重置）；daily：每個交易日開盤重新計算。"""
    assert mode in MODES
    if mode == "concat":
        st = supertrend(bars["high"], bars["low"], bars["close"])
        prev = st["trend"].shift(1)
    else:
        st = per_day(bars, _supertrend_day)
        prev = st["trend"].groupby(bars["day"]).shift(1)
    bars = bars.join(st.rename(columns={"line": "st_line", "trend": "st_trend", "atr": "st_atr"}))
    bars["flip_up"] = (bars["st_trend"] == 1) & (prev == -1)
    bars["flip_dn"] = (bars["st_trend"] == -1) & (prev == 1)
    if mode == "daily":
        # 每天獨立：當天最後一根的翻多不帶到隔天開盤（另記錄筆數）
        bars["flip_up_last_bar"] = bars["flip_up"] & bars["is_last"]
        bars["flip_up"] = bars["flip_up"] & ~bars["is_last"]
    return bars


def build(minutes, mode="concat"):
    """回傳 bars（含 st 欄位）與翻轉旗標。"""
    return add_supertrend(C.load_bars(minutes), mode)


def run_baseline(bars, accept=None, costs=None, start=None, end=None):
    """accept：翻多 K 棒是否進場（None = 全收）。start / end：只回測這段（指標仍用全序列）。"""
    b = bars if start is None else bars.loc[start:end]
    enter = b["flip_up"] if accept is None else b["flip_up"] & accept.reindex(b.index).fillna(False).astype(bool)
    return E.run(b, enter, b["flip_dn"], b["st_line"], costs=costs)


def day_buy_hold(m1, costs=None, contracts=1):
    """每天第一根開盤買 1 口、最後一根（1 分 K）開盤賣；不複利。"""
    costs = costs or E.Costs()
    g = m1.groupby("day")
    o_in, o_out = g["open"].first(), g["open"].last()
    fill_in, fill_out = o_in + costs.slip, o_out - costs.slip
    cost = contracts * (2 * costs.fee + (fill_in + fill_out) * C.POINT_VALUE * costs.tax)
    pnl = contracts * (fill_out - fill_in) * C.POINT_VALUE - cost
    eq = C.CAPITAL + pnl.cumsum()
    r = eq.pct_change().fillna(eq.iloc[0] / C.CAPITAL - 1)
    return dict(total_return=eq.iloc[-1] / C.CAPITAL - 1, sharpe=C.daily_sharpe(r),
                mdd_daily=float((eq / eq.cummax().clip(lower=C.CAPITAL) - 1).min()),
                days=len(eq), trades=len(eq), win_rate=(pnl > 0).mean(),
                gross_points_per_day=(o_out - o_in).mean(), trades_per_day=1.0), eq


def late_table(bars, t):
    """收盤前進場與「前一天最後一根翻多、隔天開盤進場」的交易。"""
    if t.empty:
        return pd.DataFrame()
    # 距當天最後一根 K 棒結束的分鐘數（結算日 13:30 收盤）
    last_time = bars.groupby("day").apply(lambda d: d.index[-1])
    left = (bars["day"].map(last_time) - bars.index) / pd.Timedelta(minutes=1)
    t = t.assign(entry_min_to_close=left.to_numpy()[t["entry_i"]],
                 overnight_signal=bars["is_last"].to_numpy()[t["signal_i"]])
    rows = []
    for name, mask in [("訊號在前一日最後一根（隔天開盤進場）", t["overnight_signal"]),
                       ("最後一根開盤進場（同價平倉）", t["exit_reason"] == "eod_same_bar"),
                       ("收盤前 ≤5 分鐘進場", t["entry_min_to_close"] <= 5),
                       ("收盤前 ≤15 分鐘進場", t["entry_min_to_close"] <= 15),
                       ("收盤前 ≤30 分鐘進場", t["entry_min_to_close"] <= 30),
                       ("全部", pd.Series(True, index=t.index))]:
        s = t[mask]
        rows.append(dict(group=name, trades=len(s), win_rate=(s["pnl"] > 0).mean() if len(s) else np.nan,
                         avg_R=s["R"].mean() if len(s) else np.nan, sum_R=s["R"].sum(),
                         net_pnl=s["pnl"].sum(), cost=s["cost"].sum()))
    return pd.DataFrame(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="concat")
    mode = ap.parse_args().mode
    out = OUT if mode == "concat" else C.REPORT / "baseline_daily_reset"
    out.mkdir(parents=True, exist_ok=True)
    m1 = C.load_research()
    rows, lates, daily = {}, [], {}
    for mins in C.FREQS:
        bars = build(mins, mode)
        for cm in [1, 2]:
            res = run_baseline(bars, costs=E.Costs().scaled(cm))
            s = E.stats(res)
            r = E.daily_returns(res)
            lo, hi = E.block_bootstrap(r.to_numpy(), E.sharpe_np)
            s.update(sharpe_ci_lo=lo, sharpe_ci_hi=hi, flips_up=int(bars["flip_up"].sum()),
                     flips_per_day=bars["flip_up"].sum() / bars["day"].nunique(),
                     flips_up_last_bar_dropped=int(bars.get("flip_up_last_bar", pd.Series(False)).sum()),
                     zero_contract_share=s["skip_zero_contracts"] / max(int(bars["flip_up"].sum()), 1))
            key = f"{mins}min" + ("" if cm == 1 else "_cost2x")
            rows[key] = s
            if cm == 1:
                res.trades.assign(freq=mins).to_csv(out / f"trades_{mins}min.csv", index=False)
                daily[f"{mins}min"] = res.daily
                lates.append(late_table(bars, res.trades).assign(freq=f"{mins}min"))
                # 每月
                mr = r.groupby(r.index.to_period("M")).apply(lambda x: (1 + x).prod() - 1)
                mr.to_csv(out / f"monthly_{mins}min.csv")
    for cm in [1, 2]:
        s, eq = day_buy_hold(m1, E.Costs().scaled(cm))
        r = eq.pct_change().fillna(eq.iloc[0] / C.CAPITAL - 1)
        s["sharpe_ci_lo"], s["sharpe_ci_hi"] = E.block_bootstrap(r.to_numpy(), E.sharpe_np)
        rows["day_buy_hold_1lot" + ("" if cm == 1 else "_cost2x")] = s
        if cm == 1:
            daily["day_buy_hold_1lot"] = eq
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv")
    pd.DataFrame(daily).to_csv(out / "daily_equity.csv")
    late = pd.concat(lates, ignore_index=True)
    late.to_csv(out / "late_entries.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
    print(summary)
    print(late)


if __name__ == "__main__":
    main()
