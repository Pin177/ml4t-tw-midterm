"""Stage 2 濾網用的指標。每個值都是「當天收盤後」可得；決策時再 shift(1)。"""
import numpy as np
import pandas as pd

import backtest as bt


def rma(x, n):
    """Wilder 平滑，從第一個有效值起算前 n 筆簡單平均；容許開頭的空值。"""
    v = x.to_numpy(float)
    out = np.full(len(v), np.nan)
    ok = np.flatnonzero(~np.isnan(v))
    if len(ok) < n:
        return pd.Series(out, index=x.index)
    s = ok[0]
    out[s + n - 1] = v[s:s + n].mean()
    for i in range(s + n, len(v)):
        out[i] = (out[i - 1] * (n - 1) + v[i]) / n
    return pd.Series(out, index=x.index)


def adx(h, l, c, n):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=c.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=c.index)
    tr.iloc[0] = pdm.iloc[0] = mdm.iloc[0] = np.nan
    atr = rma(tr, n)
    pdi, mdi = 100 * rma(pdm, n) / atr, 100 * rma(mdm, n) / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return pd.DataFrame({"adx": rma(dx, n), "pdi": pdi, "mdi": mdi})


def ama(price, n=20, fast=2, slow=60):
    """Kaufman AMA：效率比 n 日，平滑係數介於 2/(fast+1) 與 2/(slow+1)。"""
    p = price.to_numpy(float)
    out = np.full(len(p), np.nan)
    fs, ss = 2 / (fast + 1), 2 / (slow + 1)
    out[n] = p[n]
    for i in range(n + 1, len(p)):
        vol = np.abs(np.diff(p[i - n:i + 1])).sum()
        er = abs(p[i] - p[i - n]) / vol if vol > 0 else 0.0
        sc = (er * (fs - ss) + ss) ** 2
        out[i] = out[i - 1] + sc * (p[i] - out[i - 1])
    return pd.Series(out, index=price.index)


def rsi(c, n=14):
    d = c.diff()
    g, lo = rma(d.clip(lower=0), n), rma((-d).clip(lower=0), n)
    return 100 - 100 / (1 + g / lo)


def tsmc_adjusted(index):
    px = pd.read_parquet(bt.RAW / "px_2330.parquet")
    px["date"] = pd.to_datetime(px["date"])
    px = px[(px["date"] <= bt.END) & (px["close"] > 0)].set_index("date").sort_index()["close"]
    div = pd.read_parquet(bt.RAW / "div_2330.parquet")
    div["date"] = pd.to_datetime(div["date"])
    factor = pd.Series(1.0, index=px.index)
    for _, r in div[div["date"] <= bt.END].iterrows():
        factor[factor.index < r["date"]] *= r["after_price"] / r["before_price"]
    return (px * factor).reindex(index).ffill()
