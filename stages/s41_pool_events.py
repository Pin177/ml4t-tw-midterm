"""Stage 4 跨股票事件：同一套 Supertrend(10, 3) 套在每年股票池的每一檔股票上（methodology 第 8 節）。

- 股票池：data/raw/universe/universe.csv（第 Y 年 = 第 Y−1 年成交值前 30 大），訊號日在該年才算事件。
- 0050 的事件一律納入（交易標的）。
- 標籤用還原價計算（除權息、減資、分割都還原；股利視為再投入），扣手續費、證交稅（股票 0.3%、ETF 0.1%）、買賣各 2 檔。
用法（stages/ 底下）：../.venv/bin/python s41_pool_events.py
輸出：reports/stage4/pool_events.csv
"""
import numpy as np
import pandas as pd

import backtest as bt
import indicators as ind
import s10_supertrend_baseline as base
import s20_filters as s20

ROOT = s20.ROOT
UNI = ROOT / "data" / "raw" / "universe"
OUT = ROOT / "reports" / "stage4"
END = pd.Timestamp("2021-12-31")
TAX_STOCK, TAX_ETF = 0.003, 0.001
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
NEW_MARKET_FEATURES = ["breadth_ma50", "breadth_ad_20", "mkt_vol_20", "div_season"]
FEATURES_V2 = FEATURES + NEW_ASSET_FEATURES + NEW_MARKET_FEATURES
MOON_FEATURES = ["moon_sin", "moon_cos", "moon_full_window"]
FEATURES_V3 = FEATURES_V2 + MOON_FEATURES
SYNODIC = 29.530588853                          # 朔望月（天）
NEW_MOON_REF = pd.Timestamp("2000-01-06 18:14")  # UTC，參考新月


def moon_features(dates):
    """訊號日台北 13:30 收盤（UTC 05:30）的月相。事先可算出，沒有前視問題。"""
    t = pd.DatetimeIndex(dates) + pd.Timedelta(hours=5, minutes=30)
    age = ((t - NEW_MOON_REF) / pd.Timedelta(days=1)) % SYNODIC  # 0 = 新月，約 14.77 = 滿月
    ang = 2 * np.pi * age / SYNODIC
    return pd.DataFrame({"moon_sin": np.sin(ang), "moon_cos": np.cos(ang),
                         "moon_full_window": (np.abs(age - SYNODIC / 2) <= 3).astype(float)}, index=dates)
ZIP = ROOT / "data" / "raw" / "trading_data" / "research"


def stock_tick(p):
    for lim, t in [(10, 0.01), (50, 0.05), (100, 0.1), (500, 0.5), (1000, 1.0)]:
        if p < lim:
            return t
    return 5.0


def load_asset(sid):
    if sid == "0050":
        px = pd.read_parquet(bt.RAW / "px_0050.parquet")
        div = pd.read_parquet(bt.RAW / "div_0050.parquet")
    else:
        px = pd.read_parquet(UNI / f"px_{sid}.parquet")
        div = pd.read_parquet(UNI / f"div_{sid}.parquet")
    if px.empty:
        return None
    px["date"] = pd.to_datetime(px["date"])
    px = px[(px["date"] <= END) & (px["open"] > 0) & (px["close"] > 0) & (px["max"] > 0)]
    px = px.set_index("date").sort_index().rename(columns={"max": "high", "min": "low"})
    px = px[["open", "high", "low", "close", "Trading_Volume"]].rename(columns={"Trading_Volume": "volume"})
    px = px[~px.index.duplicated()]
    factor = pd.Series(1.0, index=px.index)
    if not div.empty:
        div["date"] = pd.to_datetime(div["date"])
        for _, r in div[div["date"] <= END].iterrows():
            if r["before_price"] > 0 and r["after_price"] > 0:
                factor[factor.index < r["date"]] *= r["after_price"] / r["before_price"]
    # 減資、分割：恢復交易日之前的價格乘上「參考價 ÷ 停止交易前收盤」
    for name, before, after in [("cr", "ClosingPriceonTheLastTradingDay", "PostReductionReferencePrice"),
                                ("split", "before_price", "after_price")]:
        p = UNI / f"{name}_{sid}.parquet"
        if sid == "0050" or not p.exists():
            continue
        ca = pd.read_parquet(p)
        if ca.empty or before not in ca or after not in ca:
            continue
        ca["date"] = pd.to_datetime(ca["date"])
        for _, r in ca[ca["date"] <= END].iterrows():
            if r[before] > 0 and r[after] > 0:
                factor[factor.index < r["date"]] *= r[after] / r[before]
    adj = px[["open", "high", "low", "close"]].mul(factor, axis=0).add_prefix("adj_")
    return pd.concat([px, adj], axis=1).assign(factor=factor)


def market_frame():
    m, st, seg, flip_up, flip_dn, f, reg = s20.build()
    mk = f[["rg_calm_up", "rg_volatile_up", "rg_volatile_down", "rg_calm_down", "hmm_p_high", "hmm_entropy"]].copy()
    mk["mkt_trend_up"] = (st["trend"] == 1).astype(float)
    mk["mkt_ret_20"] = m["adj_close"].pct_change(20)
    mk["mkt_ret_60"] = m["adj_close"].pct_change(60)
    mk["mkt_vol_20"] = np.log(m["adj_close"]).diff().rolling(20).std() * np.sqrt(245)
    mk["div_season"] = mk.index.month.isin([6, 7, 8]).astype(float)
    mk = mk.join(breadth(), how="left")
    return mk


def breadth():
    """市場寬度：研究者提供的 trading_data（只讀 ≤ 2021 的 research/），上市櫃普通股。2007-04 起。"""
    c = pd.read_parquet(ZIP / "close.parquet")
    c.index = pd.to_datetime(c.index)
    c = c.loc[:END, [x for x in c.columns if x.isdigit() and len(x) == 4 and not x.startswith("00")]]
    ma = c.rolling(50, min_periods=50).mean()
    valid = ma.notna() & c.notna()
    above = ((c > ma) & valid).sum(axis=1) / valid.sum(axis=1).replace(0, np.nan)
    r = c.pct_change(fill_method=None)
    ad = ((r > 0).sum(axis=1) - (r < 0).sum(axis=1)) / r.notna().sum(axis=1).replace(0, np.nan)
    out = pd.DataFrame({"breadth_ma50": above.where(valid.sum(axis=1) >= 200),
                        "breadth_ad_20": ad.rolling(20).mean()})
    return out


def asset_events(sid, a, mk, years=None):
    is_etf = sid.startswith("00")
    tax = TAX_ETF if is_etf else TAX_STOCK
    tick = bt.tick if is_etf else stock_tick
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
    f["slope_60"] = lc.rolling(60).apply(lambda y: _fit(y)[0], raw=True) * 245
    ma200, ma50 = c.rolling(200).mean(), c.rolling(50).mean()
    f["dist_ma200"] = c / ma200 - 1
    f["ma50_slope_10"] = ma50 / ma50.shift(10) - 1
    hi252, lo252 = h.rolling(252).max(), l.rolling(252).min()
    f["pos_52w"] = (c - lo252) / (hi252 - lo252)
    f["dist_high_60"] = c / h.rolling(60).max() - 1
    pc = c.shift(1)
    trr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    f["atr_ratio_10_50"] = trr.rolling(10).mean() / trr.rolling(50).mean()
    bw = 4 * c.rolling(20).std() / c.rolling(20).mean()
    f["bb_width_rel"] = bw / bw.rolling(120).median()
    f["rv_20"] = lc.diff().rolling(20).std() * np.sqrt(245)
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
    # 還原後仍超過漲跌停的跳動（未知的公司行動或資料錯誤）
    r1 = c.pct_change().abs().to_numpy()
    lim = np.where(idx < pd.Timestamp("2015-06-01"), 0.075, 0.105)
    jump = np.flatnonzero(r1 > lim)
    dn_pos = np.flatnonzero(flip_dn.to_numpy())
    up_pos = np.flatnonzero(flip_up.to_numpy())
    rows = []
    for i in np.flatnonzero(flip_up.to_numpy()):
        d = idx[i]
        if years is not None and d.year not in years:
            continue
        if i + 1 >= len(idx):
            continue
        e = idx[i + 1]
        en = a.at[e, "open"] + 2 * tick(a.at[e, "open"])
        stop = st["line"].iloc[i] / a.at[e, "factor"]
        risk = en * (1 + bt.FEE) - (stop - 2 * tick(stop)) * (1 - bt.FEE - tax)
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
        row["bad_jump"] = bool(((jump >= i - 60) & (jump <= xi)).any())
        ex = a.at[xd, "open"] - 2 * tick(a.at[xd, "open"])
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
    uni = pd.read_csv(UNI / "universe.csv", dtype={"stock_id": str})
    years = uni.groupby("stock_id")["universe_year"].apply(set).to_dict()
    mk = market_frame()
    out = []
    a = load_asset("0050")
    out.append(asset_events("0050", a, mk))
    missing, excluded = [], []
    for sid, ys in sorted(years.items()):
        p = UNI / f"px_{sid}.parquet"
        a = load_asset(sid) if p.exists() else None
        if a is None or len(a) < 100:
            missing.append(sid)
            continue
        # 有減資紀錄，或入選期間（前一年起）出現還原後仍超過漲跌停的跳動 → 整檔排除
        cr = UNI / f"cr_{sid}.parquet"
        r1 = a["adj_close"].pct_change().abs()
        lim = pd.Series(np.where(a.index < pd.Timestamp("2015-06-01"), 0.075, 0.105), index=a.index)
        span = (a.index.year >= min(ys) - 1) & (a.index.year <= max(ys))
        if (cr.exists() and not pd.read_parquet(cr).empty) or (r1[span] > lim[span]).any():
            excluded.append(sid)
            continue
        e = asset_events(sid, a, mk, ys)
        if len(e):
            out.append(e)
    ev = pd.concat(out, ignore_index=True)
    ev["bad_jump"] = ev["bad_jump"].fillna(False).astype(bool)
    n_bad = int(ev["bad_jump"].sum())
    ev = ev[~ev["bad_jump"]].reset_index(drop=True)
    ev["win"] = (ev["net_return"] > 0).astype(float).where(ev["net_return"].notna())
    ev["whipsaw_10"] = ((ev["net_return"] < 0) & (ev["holding_days"] <= 10)).astype(float) \
        .where(ev["net_return"].notna())
    if verbose:
        print(f"events {len(ev)} ({ev['asset'].nunique()} assets); excluded stocks ({len(excluded)}): {excluded}; "
              f"dropped events for jumps: {n_bad}; missing price data: {missing}")
    return ev, missing + [f"excluded:{x}" for x in excluded]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev, missing = build_pool()
    ev.to_csv(OUT / "pool_events.csv", index=False)
    e = ev[ev["R"].notna()]
    print(e.groupby(e["signal_date"].dt.year).size().to_dict())
    print(e[["R", "net_return", "holding_days"]].describe().round(3))
    print("win", round(e["win"].mean(), 3), "0050 events", int((e["asset"] == "0050").sum()))


if __name__ == "__main__":
    main()
