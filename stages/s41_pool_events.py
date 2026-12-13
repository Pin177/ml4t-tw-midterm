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
    px = px[["open", "high", "low", "close"]]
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
    adj = px.mul(factor, axis=0).add_prefix("adj_")
    return pd.concat([px, adj], axis=1).assign(factor=factor)


def market_frame():
    m, st, seg, flip_up, flip_dn, f, reg = s20.build()
    mk = f[["rg_calm_up", "rg_volatile_up", "rg_volatile_down", "rg_calm_down", "hmm_p_high", "hmm_entropy"]].copy()
    mk["mkt_trend_up"] = (st["trend"] == 1).astype(float)
    mk["mkt_ret_20"] = m["adj_close"].pct_change(20)
    mk["mkt_ret_60"] = m["adj_close"].pct_change(60)
    return mk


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
    mkr = mk.reindex(a.index, method="ffill")
    f["rs_mkt_20"] = c.pct_change(20) - mkr["mkt_ret_20"]
    f["rs_mkt_60"] = c.pct_change(60) - mkr["mkt_ret_60"]
    for col in MARKET_FEATURES:
        f[col] = mkr[col]

    idx = a.index
    # 還原後仍超過漲跌停的跳動（未知的公司行動或資料錯誤）
    r1 = c.pct_change().abs().to_numpy()
    lim = np.where(idx < pd.Timestamp("2015-06-01"), 0.075, 0.105)
    jump = np.flatnonzero(r1 > lim)
    dn_pos = np.flatnonzero(flip_dn.to_numpy())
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
        row = dict(asset=sid, signal_date=d, entry_date=e, entry_price=en, stop=stop, risk_per_share=risk,
                   prev_down_len=float(i - prev[-1]) if len(prev) else np.nan)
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
    feats = f.loc[ev["signal_date"], [c for c in FEATURES if c != "prev_down_len" and c != "prev_trade_ret"]]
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
