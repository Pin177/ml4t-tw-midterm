"""Baseline：Supertrend(10, 3) 翻多買、翻空賣，固定風險整張交易。

用法：.venv/bin/python stages/s10_supertrend_baseline.py [--capital 1000000] [--risk 0.01]
輸出：reports/baseline/
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import backtest as bt

OUT = Path(__file__).resolve().parents[1] / "reports" / "baseline"
ATR_N, MULT = 10, 3.0


def rma(x, n):
    """Wilder 平滑（TradingView ta.atr）：前 n 筆簡單平均起算。"""
    out = np.full(len(x), np.nan)
    v = x.to_numpy()
    out[n - 1] = v[:n].mean()
    for i in range(n, len(v)):
        out[i] = (out[i - 1] * (n - 1) + v[i]) / n
    return pd.Series(out, index=x.index)


def supertrend(h, l, c, n=ATR_N, mult=MULT):
    """回傳 line（下軌或上軌）與 trend（1 多、−1 空），都是當天收盤後的值。"""
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    tr.iloc[0] = h.iloc[0] - l.iloc[0]
    atr = rma(tr, n)
    hl2 = (h + l) / 2
    up0, dn0 = (hl2 - mult * atr).to_numpy(), (hl2 + mult * atr).to_numpy()
    cv = c.to_numpy()
    up, dn = up0.copy(), dn0.copy()
    trend = np.zeros(len(c), dtype=int)
    start = n - 1
    trend[start] = 1 if cv[start] > hl2.iloc[start] else -1
    for i in range(start + 1, len(c)):
        up[i] = up0[i] if (up0[i] > up[i - 1] or cv[i - 1] < up[i - 1]) else up[i - 1]
        dn[i] = dn0[i] if (dn0[i] < dn[i - 1] or cv[i - 1] > dn[i - 1]) else dn[i - 1]
        if trend[i - 1] == -1:
            trend[i] = 1 if cv[i] > dn[i - 1] else -1
        else:
            trend[i] = -1 if cv[i] < up[i - 1] else 1
    line = np.where(trend == 1, up, dn)
    line[:start] = np.nan
    trend[:start] = 0
    return pd.DataFrame({"atr": atr, "line": line, "trend": trend}, index=c.index)


def signals(m):
    st = supertrend(m["adj_high"], m["adj_low"], m["adj_close"])
    prev = st["trend"].shift(1)
    flip_up = (st["trend"] == 1) & (prev == -1)
    flip_dn = (st["trend"] == -1) & (prev == 1)
    sig = pd.DataFrame({
        "enter": flip_up.shift(1, fill_value=False),     # d 收盤翻多 → d+1 開盤買
        "exit": flip_dn.shift(1, fill_value=False),      # d 收盤翻空 → d+1 開盤賣
        "stop_adj": st["line"].shift(1),                  # 進場停損 = d 收盤的 Supertrend 線
        "long_ok": (st["trend"] == 1).shift(1, fill_value=False),
    })
    return st, sig


def buy_and_hold(m, capital):
    """第一個可交易日開盤買進最多張數，持有到期末。"""
    r = m.iloc[0]
    px = r["open"] + bt.SLIP_TICKS * bt.tick(r["open"])
    n = int(capital // (px * bt.LOT * (1 + bt.FEE)))
    cash = capital - n * bt.LOT * px - bt.fee(n * bt.LOT * px)
    cash = cash + (n * bt.LOT * m["cash_div"]).cumsum()
    return cash + n * bt.LOT * m["close"], pd.Series(n, index=m.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float, default=1_000_000)
    ap.add_argument("--risk", type=float, default=0.01)
    a = ap.parse_args()

    m = bt.load_0050()
    st, sig = signals(m)
    first = st.index[st["trend"] != 0][1]  # Supertrend 暖機後才開始
    m, sig = m.loc[first:], sig.loc[first:]

    res = bt.run(m, sig, a.capital, a.risk)
    bh_eq, bh_pos = buy_and_hold(m, a.capital)

    OUT.mkdir(parents=True, exist_ok=True)
    rows = {"supertrend": bt.stats(res.equity, res.position, m["close"]),
            "buy_and_hold": bt.stats(bh_eq, bh_pos, m["close"])}
    tdf = res.trades
    closed = tdf[tdf["exit_date"].notna()]
    rows["supertrend"].update(
        trades=len(tdf), win_rate=(closed["pnl"] > 0).mean(),
        avg_R=closed["R"].mean(), median_R=closed["R"].median(),
        worst_R=closed["R"].min(), best_R=closed["R"].max(),
        trades_loss_beyond_1R=int((closed["R"] < -1).sum()),
        trades_limited_by_cash=int(tdf["limited_by_cash"].sum()),
        avg_lots=tdf["lots"].mean(), **res.events)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv")

    tdf["hold_days"] = [len(m.loc[a:b]) - 1 if pd.notna(b) else np.nan
                        for a, b in zip(tdf["entry_date"], tdf["exit_date"])]
    tdf.to_csv(OUT / "trades.csv", index=False)

    daily = pd.DataFrame({"equity": res.equity, "lots": res.position, "bh_equity": bh_eq,
                          "close": m["close"], "adj_close": m["adj_close"],
                          "st_line": st["line"], "st_trend": st["trend"]})
    daily.to_csv(OUT / "daily.csv")

    ye = res.equity.resample("YE").last()
    yb = bh_eq.resample("YE").last()
    yearly = pd.DataFrame({
        "supertrend": ye.pct_change().fillna(ye.iloc[0] / a.capital - 1).to_numpy(),
        "buy_and_hold": yb.pct_change().fillna(yb.iloc[0] / a.capital - 1).to_numpy(),
        "trades_entered": tdf.groupby(pd.to_datetime(tdf["entry_date"]).dt.year).size()
        .reindex(ye.index.year).fillna(0).astype(int).to_numpy(),
    }, index=ye.index.year)
    yearly.to_csv(OUT / "yearly.csv")

    pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
    print(f"期間 {m.index[0].date()} ~ {m.index[-1].date()}，資金 {a.capital:,.0f}，每筆風險 {a.risk:.1%}")
    print(summary)
    print(yearly)


if __name__ == "__main__":
    main()
