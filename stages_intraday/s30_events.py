"""日內事件資料集：每次 Supertrend 翻多一筆，含反事實交易結果（methodology 10.8）。

每筆以 1 口小台計算（不受權益與 1% 風險限制），另記錄初始資金下引擎會買幾口（0 口代表引擎會跳過）。
用法：.venv/bin/python stages_intraday/s30_events.py
輸出：reports/intraday/events/events_{N}min.csv、causality.csv
"""
import numpy as np
import pandas as pd

import common as C
import engine as E
import features as F
import s10_baseline as base

OUT = C.REPORT / "events"
WHIPSAW_K = [5, 10, 20, 30]


def tag(minutes, mode):
    return f"{minutes}min" + ("" if mode == "concat" else "_daily")


def prepare(minutes, use_cache=True, mode="concat"):
    """bars（含 Supertrend）與 feature。HMM 結果快取在 data/processed/tx_intraday/。"""
    bars = base.build(minutes, mode)
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    cache = C.PROCESSED / f"hmm_{tag(minutes, mode)}.parquet"
    if use_cache and cache.exists():
        hmm = pd.read_parquet(cache)
        assert hmm.index.equals(bars.index)
    else:
        hmm = F.hmm_features(bars) if mode == "concat" else F.hmm_features_daily(bars)
        hmm.to_parquet(cache)
    return bars, F.base_features(bars, hmm=hmm, mode=mode)


def build_events(bars, f, costs=None):
    costs = costs or E.Costs()
    o, h, l = (bars[k].to_numpy(float) for k in ("open", "high", "low"))
    last = bars["is_last"].to_numpy(bool)
    day_id = bars["day"].factorize()[0]
    last_of_day = pd.Series(np.arange(len(bars))).groupby(day_id).transform("max").to_numpy()
    flip_up = np.flatnonzero(bars["flip_up"].to_numpy())
    flip_dn = np.flatnonzero(bars["flip_dn"].to_numpy())
    line = bars["st_line"].to_numpy(float)
    rows = []
    for i in flip_up:
        j = i + 1
        if j >= len(bars):
            continue
        L = last_of_day[j]
        later = flip_dn[flip_dn >= j]
        x = later[0] if len(later) else None
        if x is not None and x + 1 <= L:
            e, reason = x + 1, "supertrend_flip"
        else:
            e, reason = L, ("eod_same_bar" if j == L else "eod")
        if e >= len(bars) or (reason != "supertrend_flip" and not last[L]):
            continue
        en, ex = o[j] + costs.slip, o[e] - costs.slip
        stop = line[i]
        per = E.per_contract_risk(en, stop, costs)
        pnl = (ex - en) * C.POINT_VALUE - 2 * costs.fee - (en + ex) * C.POINT_VALUE * costs.tax
        hi = max(h[j:e].max(), o[e]) if e > j else o[e]
        lo = min(l[j:e].min(), o[e]) if e > j else o[e]
        n_risk = int(C.CAPITAL * C.RISK_PCT // per) if per > 0 else 0
        n_margin = int(C.CAPITAL // (en * C.POINT_VALUE * C.MARGIN_RATE))
        rows.append(dict(
            signal_i=i, entry_i=j, exit_i=e, signal_time=bars.index[i], entry_time=bars.index[j],
            exit_time=bars.index[e], day=bars["day"].iloc[i], entry_price=en, exit_price=ex, stop=stop,
            stop_dist_pts=en - stop, risk_per_contract=per, pnl_per_contract=pnl,
            gross_pts=o[e] - o[j], net_return=pnl / (en * C.POINT_VALUE), R=pnl / per if per > 0 else np.nan,
            holding_bars=e - j, mfe_pts=hi - en, mae_pts=lo - en,
            mfe_R=(hi - en) * C.POINT_VALUE / per, mae_R=(lo - en) * C.POINT_VALUE / per,
            exit_reason=reason, overnight_signal=bool(last[i]),
            contracts_at_start=max(min(n_risk, n_margin), 0) if en > stop else 0))
    ev = pd.DataFrame(rows)
    ev["win"] = (ev["pnl_per_contract"] > 0).astype(float)
    for k in WHIPSAW_K:
        ev[f"whipsaw_{k}"] = ((ev["pnl_per_contract"] < 0) & (ev["holding_bars"] <= k)).astype(float)
    feats = f.iloc[ev["signal_i"].to_numpy()].reset_index(drop=True)
    ev = pd.concat([ev, feats], axis=1)
    ev["prev_trade_ret"] = F.add_prev_trade_ret(f, ev)
    return ev


def event_summary(ev):
    def one(s):
        return dict(events=len(s), win_rate=s["win"].mean(), avg_R=s["R"].mean(), median_R=s["R"].median(),
                    sum_R=s["R"].sum(), avg_gross_pts=s["gross_pts"].mean(),
                    avg_net_pts=(s["pnl_per_contract"] / C.POINT_VALUE).mean(),
                    avg_cost_pts=(s["gross_pts"] - s["pnl_per_contract"] / C.POINT_VALUE).mean(),
                    avg_stop_dist_pts=s["stop_dist_pts"].mean(), avg_hold_bars=s["holding_bars"].mean(),
                    eod_share=s["exit_reason"].str.startswith("eod").mean(),
                    whipsaw_10_rate=s["whipsaw_10"].mean(),
                    zero_contract_share=(s["contracts_at_start"] == 0).mean())
    return one(ev)


def causality(minutes, mode="concat"):
    """截斷未來 K 棒後重算 Supertrend 與所有 feature，比較截斷點之前的值。"""
    def build_fn(raw):
        b = raw[["open", "high", "low", "close", "volume", "day", "bar_in_day", "is_last", "is_first"]].copy()
        b = base.add_supertrend(b, mode)
        out = F.base_features(b, mode=mode)
        out["st_line"], out["st_trend"] = b["st_line"], b["st_trend"].astype(float)
        out["flip_up"] = b["flip_up"].astype(float)
        return out
    raw = C.load_bars(minutes)
    w = F.causality_check(build_fn, raw)
    return w


def main():
    import sys
    mode = "daily" if "--daily" in sys.argv else "concat"
    freqs = C.FREQS if mode == "concat" else [5, 1]
    sfx = "" if mode == "concat" else "_daily"
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for m in freqs:
        bars, f = prepare(m, mode=mode)
        ev = build_events(bars, f)
        ev.to_csv(OUT / f"events_{tag(m, mode)}.csv", index=False)
        t = tag(m, mode)
        rows[t] = event_summary(ev)
        rows[f"{t}_sizable"] = event_summary(ev[ev["contracts_at_start"] > 0])
        ev2 = build_events(bars, f, E.Costs().scaled(2))
        rows[f"{t}_cost2x"] = event_summary(ev2)
        print(t, "翻多時 feature 缺值比例：", ev[F.FEATURES].isna().mean().round(3)[lambda x: x > 0].to_dict())
    pd.DataFrame(rows).to_csv(OUT / f"event_summary{sfx}.csv")
    print(pd.DataFrame(rows).round(4).to_string())
    if "--causality" in sys.argv:
        res = {}
        for m in freqs:
            res[tag(m, mode)] = causality(m, mode)
        c = pd.DataFrame(res)
        c.to_csv(OUT / f"causality{sfx}.csv")
        print(c.to_string())
        assert (c.fillna(0) < 1e-8).all().all(), "因果性檢查失敗"
        print("因果性檢查通過：截斷未來資料後，所有 feature、Supertrend 線與翻多旗標都不變")


if __name__ == "__main__":
    main()
