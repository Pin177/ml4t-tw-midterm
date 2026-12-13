"""Stage 3 事件資料集：每次 Supertrend 翻多一筆，含反事實交易結果（methodology 7.2、7.3）。

用法（stages/ 底下）：../.venv/bin/python s30_events.py
輸出：reports/stage3/events.csv
"""
import numpy as np
import pandas as pd

import backtest as bt
import s20_filters as s20

OUT = s20.bt.REPORTS / "stage3"
WHIPSAW_K = [5, 10, 15, 20]
FEATURES = ["adx_14", "di_diff_14", "rs_5", "rs_20", "rs_60", "rs_eth_20", "rs_eth_60", "ama_slope",
            "rg_calm_up", "rg_volatile_up", "rg_volatile_down", "rg_calm_down",
            "hmm_p_high", "hmm_entropy", "rsi", "rsi_minus_ma",
            "st_dist_atr", "atr_pct", "prev_down_len", "prev_trade_ret"]


def build_events():
    m, st, seg, flip_up, flip_dn, f, reg = s20.build()
    f["di_diff_14"] = f["pdi_14"] - f["mdi_14"]
    f["st_dist_atr"] = (m["adj_close"] - st["line"]) / st["atr"]
    f["atr_pct"] = st["atr"] / m["adj_close"]

    idx = m.index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    dn_pos = pos[flip_dn].to_numpy()
    rows = []
    for d in idx[flip_up.to_numpy()]:
        i = pos[d]
        if i + 1 >= len(idx):
            continue
        e = idx[i + 1]
        en = m.at[e, "open"] + bt.SLIP_TICKS * bt.tick(m.at[e, "open"])
        stop = st.at[d, "line"] / m.at[e, "factor"]
        risk = en * (1 + bt.FEE) - (stop - bt.SLIP_TICKS * bt.tick(stop)) * (1 - bt.FEE - bt.TAX)
        prev_dn = dn_pos[dn_pos < i]
        row = dict(signal_date=d, entry_date=e, side="long", entry_price=en, stop=stop,
                   risk_per_share=risk,
                   prev_down_len=float(i - prev_dn[-1]) if len(prev_dn) else np.nan)
        later = dn_pos[dn_pos > i]
        if len(later) == 0 or later[0] + 1 >= len(idx):
            row.update(exit_reason="open")
            rows.append(row)
            continue
        x = later[0]
        xd = idx[x + 1]
        ex = m.at[xd, "open"] - bt.SLIP_TICKS * bt.tick(m.at[xd, "open"])
        div = m["cash_div"].iloc[i + 2:x + 2].sum()  # 進場日之後到出場日（含）的除息
        pnl = ex * (1 - bt.FEE - bt.TAX) - en * (1 + bt.FEE) + div
        # MFE / MAE：還原價，進場日到出場前一天的高低點，加上出場日開盤
        en_adj = en * m.at[e, "factor"]
        hi = max(m["adj_high"].iloc[i + 1:x + 1].max(), m["adj_open"].iloc[x + 1])
        lo = min(m["adj_low"].iloc[i + 1:x + 1].min(), m["adj_open"].iloc[x + 1])
        mfe, mae = hi / en_adj - 1, lo / en_adj - 1
        row.update(exit_signal_date=idx[x], exit_date=xd, exit_price=ex, dividends=div,
                   pnl_per_share=pnl, net_return=pnl / (en * (1 + bt.FEE)), R=pnl / risk,
                   holding_days=x + 1 - (i + 1), mfe=mfe, mae=mae,
                   mfe_R=mfe * en / risk, mae_R=mae * en / risk, exit_reason="supertrend_flip")
        rows.append(row)

    ev = pd.DataFrame(rows)
    ev = ev[ev["signal_date"] >= bt.START].reset_index(drop=True)  # 2012 只當暖機
    ev["win"] = (ev["net_return"] > 0).astype(float).where(ev["net_return"].notna())
    for k in WHIPSAW_K:
        ev[f"whipsaw_{k}"] = ((ev["net_return"] < 0) & (ev["holding_days"] <= k)).astype(float) \
            .where(ev["net_return"].notna())
    # 前一筆事件的淨報酬：前一筆的出場日不晚於本次訊號日才算已知
    prev_ret = ev["net_return"].shift(1)
    known = ev["exit_date"].shift(1) <= ev["signal_date"]
    ev["prev_trade_ret"] = prev_ret.where(known)
    feats = f.loc[ev["signal_date"], [c for c in FEATURES if c in f]].reset_index(drop=True)
    ev = pd.concat([ev, feats], axis=1)
    return ev, dict(m=m, st=st, seg=seg, flip_up=flip_up, flip_dn=flip_dn, f=f, reg=reg)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev, _ = build_events()
    ev.to_csv(OUT / "events.csv", index=False)
    pd.set_option("display.width", 200)
    print(len(ev), "events;", ev["exit_reason"].value_counts().to_dict())
    print(ev[["net_return", "R", "holding_days", "mfe", "mae"] +
             [f"whipsaw_{k}" for k in WHIPSAW_K]].describe().T.round(3))
    print(ev[FEATURES].isna().sum().to_dict())


if __name__ == "__main__":
    main()
