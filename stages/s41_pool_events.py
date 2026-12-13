"""Stage 4 跨幣種事件：同一套 Supertrend(10, 3) 套在每年幣種池的每個幣上（methodology 第 8 節，BTC 版）。

- 幣種池：data/raw/crypto/universe.csv（第 Y 年 = 第 Y−1 年 Binance USDT 成交額前 20 大，2018 起），訊號日在該年才算事件。
- BTC（Bitstamp）的事件一律納入（交易標的），2013 起。
- 成本：手續費 0.1%、滑價 0.05%（每邊），無稅、無漲跌停、無股利。
用法（stages/ 底下）：../.venv/bin/python s41_pool_events.py
輸出：reports/btc/stage4/pool_events.csv
"""
import numpy as np
import pandas as pd

import backtest as bt
import indicators as ind
import s10_supertrend_baseline as base
import s20_filters as s20

ROOT = s20.ROOT
UNI = bt.RAW
BIN = bt.RAW / "binance"
OUT = bt.REPORTS / "stage4"
END = bt.END
MAIN = bt.MAIN
ASSET_FEATURES = ["adx_14", "di_diff_14", "ama_slope", "rsi", "rsi_minus_ma", "st_dist_atr",
                  "atr_pct", "prev_down_len", "prev_trade_ret", "rs_mkt_20", "rs_mkt_60"]
MARKET_FEATURES = ["rg_calm_up", "rg_volatile_up", "rg_volatile_down", "rg_calm_down",
                   "hmm_p_high", "hmm_entropy", "mkt_trend_up", "mkt_ret_20"]
FEATURES = ASSET_FEATURES + MARKET_FEATURES
# v2 新增（methodology 8.3）
NEW_ASSET_FEATURES = ["er_20", "r2_60", "slope_60", "dist_ma200", "ma50_slope_10", "pos_52w", "dist_high_60",
                      "atr_ratio_10_50", "bb_width_rel", "rv_20", "vol_surge", "vol_trend_20_60",
                      "flips_120", "prev_up_len", "prev_down_depth", "signal_bar_ret", "close_loc",
                      "ret_5", "ret_20"]
NEW_MARKET_FEATURES = ["breadth_ma50", "breadth_ad_20", "mkt_vol_20"]  # 除息季不適用加密貨幣
FEATURES_V2 = FEATURES + NEW_ASSET_FEATURES + NEW_MARKET_FEATURES
MOON_FEATURES = ["moon_sin", "moon_cos", "moon_full_window"]
FEATURES_V3 = FEATURES_V2 + MOON_FEATURES
SYNODIC = 29.530588853                          # 朔望月（天）
NEW_MOON_REF = pd.Timestamp("2000-01-06 18:14")  # UTC，參考新月


def moon_features(dates):
    """訊號日收盤時（BTC 日線 = 當天 UTC 24:00）的月相。事先可算出，沒有前視問題。"""
    t = pd.DatetimeIndex(dates) + pd.Timedelta(hours=bt.CLOSE_UTC_HOURS)
    age = ((t - NEW_MOON_REF) / pd.Timedelta(days=1)) % SYNODIC  # 0 = 新月，約 14.77 = 滿月
    ang = 2 * np.pi * age / SYNODIC
    return pd.DataFrame({"moon_sin": np.sin(ang), "moon_cos": np.cos(ang),
                         "moon_full_window": (np.abs(age - SYNODIC / 2) <= 3).astype(float)}, index=dates)


def load_asset(sid):
    if sid == MAIN:
        m = bt.load_main()
        return m[["open", "high", "low", "close", "volume", "adj_open", "adj_high", "adj_low", "adj_close", "factor"]]
    p = BIN / f"{sid}USDT.parquet"
    if not p.exists():
        return None
    px = pd.read_parquet(p)
    px = px[(px.index <= END) & (px["open"] > 0) & (px["close"] > 0) & (px["high"] > 0)]
    if px.empty:
        return None
    px = px[~px.index.duplicated()].sort_index()[["open", "high", "low", "close", "volume"]]
    adj = px[["open", "high", "low", "close"]].add_prefix("adj_")
    return pd.concat([px, adj], axis=1).assign(factor=1.0)


def market_frame():
    m, st, seg, flip_up, flip_dn, f, reg = s20.build()
    mk = f[["rg_calm_up", "rg_volatile_up", "rg_volatile_down", "rg_calm_down", "hmm_p_high", "hmm_entropy"]].copy()
    mk["mkt_trend_up"] = (st["trend"] == 1).astype(float)
    mk["mkt_ret_20"] = m["adj_close"].pct_change(20)
    mk["mkt_ret_60"] = m["adj_close"].pct_change(60)
    mk["mkt_vol_20"] = np.log(m["adj_close"]).diff().rolling(20).std() * np.sqrt(bt.ANN)
    mk = mk.join(breadth(), how="left")
    return mk


def breadth():
    """市場寬度：Binance 所有 USDT 幣種（排除 BTC、穩定幣等，見 data/fetch_crypto.py），至少 10 個有效幣種才計算。2017-08 起。"""
    cl = {}
    for p in BIN.glob("*.parquet"):
        if p.stem == "BTCUSDT":
            continue
        d = pd.read_parquet(p)
        if not d.empty:
            cl[p.stem] = d["close"]
    c = pd.DataFrame(cl).sort_index().loc[:END]
    ma = c.rolling(50, min_periods=50).mean()
    valid = ma.notna() & c.notna()
    above = ((c > ma) & valid).sum(axis=1) / valid.sum(axis=1).replace(0, np.nan)
    r = c.pct_change(fill_method=None)
    ad = ((r > 0).sum(axis=1) - (r < 0).sum(axis=1)) / r.notna().sum(axis=1).replace(0, np.nan)
    ad = ad.where(r.notna().sum(axis=1) >= 10)
    return pd.DataFrame({"breadth_ma50": above.where(valid.sum(axis=1) >= 10),
                         "breadth_ad_20": ad.rolling(20).mean()})


def asset_events(sid, a, mk, years=None):
    tax, tick, k = bt.TAX, bt.tick, bt.SLIP_TICKS
    h, l, c = a["adj_high"], a["adj_low"], a["adj_close"]
    st = base.supertrend(h, l, c)
    tr = st["trend"]
    flip_up = (tr == 1) & (tr.shift(1) == -1)
    flip_dn = (tr == -1) & (tr.shift(1) == 1)

    f = pd.DataFrame(index=a.index)
    x = ind.adx(h, l, c, 14)
    f["adx_14"], f["di_diff_14"] = x["adx"], x["pdi"] - x["mdi"]
    am = ind.ama(c)
    f["ama_slope"] = am / am.shift(1) - 1
    r = ind.rsi(c)
    f["rsi"], f["rsi_minus_ma"] = r, r - r.rolling(9).mean()
    f["st_dist_atr"] = (c - st["line"]) / st["atr"]
    f["atr_pct"] = st["atr"] / c
    lc = np.log(c)
    f["er_20"] = (c - c.shift(20)).abs() / c.diff().abs().rolling(20).sum()
    t = np.arange(60.0)
    tc = t - t.mean()

    def _fit(y):
        yc = y - y.mean()
        b = (tc * yc).sum() / (tc ** 2).sum()
        ss = (yc ** 2).sum()
        return b, (1 - ((yc - b * tc) ** 2).sum() / ss) if ss > 0 else np.nan

    fits = lc.rolling(60).apply(lambda y: _fit(y)[1], raw=True)
    f["r2_60"] = fits
    f["slope_60"] = lc.rolling(60).apply(lambda y: _fit(y)[0], raw=True) * bt.ANN
    ma200, ma50 = c.rolling(200).mean(), c.rolling(50).mean()
    f["dist_ma200"] = c / ma200 - 1
    f["ma50_slope_10"] = ma50 / ma50.shift(10) - 1
    hi252, lo252 = h.rolling(365).max(), l.rolling(365).min()  # 52 週 = 365 天
    f["pos_52w"] = (c - lo252) / (hi252 - lo252)
    f["dist_high_60"] = c / h.rolling(60).max() - 1
    pc = c.shift(1)
    trr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    f["atr_ratio_10_50"] = trr.rolling(10).mean() / trr.rolling(50).mean()
    bw = 4 * c.rolling(20).std() / c.rolling(20).mean()
    f["bb_width_rel"] = bw / bw.rolling(120).median()
    f["rv_20"] = lc.diff().rolling(20).std() * np.sqrt(bt.ANN)
    v = a["volume"].replace(0, np.nan)
    f["vol_surge"] = v / v.rolling(20).mean().shift(1)
    f["vol_trend_20_60"] = v.rolling(20).mean() / v.rolling(60).mean()
    flips = (tr != tr.shift(1)) & (tr.shift(1) != 0)
    f["flips_120"] = flips.astype(float).rolling(120).sum()
    f["signal_bar_ret"] = c.pct_change()
    rng_ = (h - l).replace(0, np.nan)
    f["close_loc"] = (c - l) / rng_
    f["ret_5"], f["ret_20"] = c.pct_change(5), c.pct_change(20)
    mkr = mk.reindex(a.index, method="ffill")
    f["rs_mkt_20"] = c.pct_change(20) - mkr["mkt_ret_20"]
    f["rs_mkt_60"] = c.pct_change(60) - mkr["mkt_ret_60"]
    for col in MARKET_FEATURES + NEW_MARKET_FEATURES:
        f[col] = mkr[col]
    f = f.join(moon_features(f.index))

    idx = a.index
    dn_pos = np.flatnonzero(flip_dn.to_numpy())
    up_pos = np.flatnonzero(flip_up.to_numpy())
    rows = []
    for i in np.flatnonzero(flip_up.to_numpy()):
        d = idx[i]
        if (years is not None and d.year not in years) or d < bt.START:
            continue
        if i + 1 >= len(idx):
            continue
        e = idx[i + 1]
        en = a.at[e, "open"] + k * tick(a.at[e, "open"])
        stop = st["line"].iloc[i] / a.at[e, "factor"]
        risk = en * (1 + bt.FEE) - (stop - k * tick(stop)) * (1 - bt.FEE - tax)
        prev = dn_pos[dn_pos < i]
        prev_up = up_pos[up_pos < i]
        row = dict(asset=sid, signal_date=d, entry_date=e, entry_price=en, stop=stop, risk_per_share=risk,
                   prev_down_len=float(i - prev[-1]) if len(prev) else np.nan)
        if len(prev) and len(prev_up) and prev_up[-1] < prev[-1]:
            row["prev_up_len"] = float(prev[-1] - prev_up[-1])
            seg_hi = h.iloc[prev_up[-1]:prev[-1] + 1].max()
            row["prev_down_depth"] = l.iloc[prev[-1]:i + 1].min() / seg_hi - 1
        else:
            row["prev_up_len"] = row["prev_down_depth"] = np.nan
        later = dn_pos[dn_pos > i]
        if len(later) == 0 or later[0] + 1 >= len(idx) or risk <= 0:
            row["exit_reason"] = "open" if risk > 0 else "bad_stop"
            rows.append(row)
            continue
        xi = later[0] + 1
        xd = idx[xi]
        ex = a.at[xd, "open"] - k * tick(a.at[xd, "open"])
        gross = (ex * a.at[xd, "factor"]) / (en * a.at[e, "factor"])  # 還原價：股利再投入
        net = gross * (1 - bt.FEE - tax) / (1 + bt.FEE) - 1
        hi = max(a["adj_high"].iloc[i + 1:xi].max(), a["adj_open"].iloc[xi]) if xi > i + 1 else a["adj_open"].iloc[xi]
        en_adj = en * a.at[e, "factor"]
        row.update(exit_signal_date=idx[later[0]], exit_date=xd, net_return=net,
                   R=net * en * (1 + bt.FEE) / risk, holding_days=xi - (i + 1),
                   mfe=hi / en_adj - 1, exit_reason="supertrend_flip")
        rows.append(row)
    ev = pd.DataFrame(rows)
    if ev.empty:
        return ev
    prev_ret = ev["net_return"].shift(1) if "net_return" in ev else np.nan
    known = ev["exit_date"].shift(1) <= ev["signal_date"] if "exit_date" in ev else False
    ev["prev_trade_ret"] = prev_ret.where(known) if "net_return" in ev else np.nan
    event_cols = {"prev_down_len", "prev_trade_ret", "prev_up_len", "prev_down_depth"}
    feats = f.loc[ev["signal_date"], [c for c in FEATURES_V3 if c not in event_cols]]
    return pd.concat([ev.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)


def build_pool(verbose=True):
    uni = pd.read_csv(UNI / "universe.csv")
    years = uni.groupby("coin")["universe_year"].apply(set).to_dict()
    mk = market_frame()
    out = [asset_events(MAIN, load_asset(MAIN), mk)]
    missing = []
    for sid, ys in sorted(years.items()):
        a = load_asset(sid)
        if a is None or len(a) < 100:
            missing.append(sid)
            continue
        e = asset_events(sid, a, mk, ys)
        if len(e):
            out.append(e)
    ev = pd.concat(out, ignore_index=True)
    ev["win"] = (ev["net_return"] > 0).astype(float).where(ev["net_return"].notna())
    ev["whipsaw_10"] = ((ev["net_return"] < 0) & (ev["holding_days"] <= 10)).astype(float) \
        .where(ev["net_return"].notna())
    if verbose:
        print(f"events {len(ev)} ({ev['asset'].nunique()} assets); missing price data: {missing}")
    return ev, missing


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev, missing = build_pool()
    ev.to_csv(OUT / "pool_events.csv", index=False)
    e = ev[ev["R"].notna()]
    print(e.groupby(e["signal_date"].dt.year).size().to_dict())
    print(e[["R", "net_return", "holding_days"]].describe().round(3))
    print("win", round(e["win"].mean(), 3), "BTC events", int((e["asset"] == MAIN).sum()))


if __name__ == "__main__":
    main()
