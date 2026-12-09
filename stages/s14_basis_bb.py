"""B5：價差收回布林下軌 + 0050 價格在下軌之上 → 進場；價格回到中軌或 ATR 停損 → 出場
（docs/methodology.md 第 13 節）。

規則（0050 用日線還原價；布林通道天數 N = 20 固定，倍數 K 最佳化，價差與價格共用 K）：
- 進場（空手）：決策日 t 的 08:30，用到 t−1 的資料：
  1. 價差收回：價差(t−2) < 下軌(t−2) 且 價差(t−1) ≥ 下軌(t−1)（價差日期為觀察日）。
  2. 0050 收盤(t−1) ≥ 0050 下軌(t−1)。
  兩者同時成立 → t 日開盤買。
- 出場（先到者）：
  1. 中軌：收盤(t) ≥ 0050 中軌(t)（20 日均線）→ t+1 日開盤賣（進場當天收盤也判斷）。
  2. 停損：前日最高價 − 1.5 × 5 日 ATR，進場當天不檢查；ratchet（只往上移）、daily（每天重算）兩種。
- 出場當天不再進場。成本、滑價、漲跌停、視窗與 s10 相同。

用法：python stages/s14_basis_bb.py --until holdout
輸出：reports/basis_bb/
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s01_features import adjusted_0050  # noqa: E402
from s10_basis import (COMMISSION, MIN_BUYS, PANEL, SELL_TAX, SLIP_TICKS, WINDOWS, Market,  # noqa: E402
                       buy_and_hold, stats, summer_share, tick, trade_stats, window_periods)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "basis_bb"

BB_N = 20
KS = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5]
ATR_K = 1.5
STOPS = ["ratchet", "daily"]


def signals(panel, close, K):
    """回傳 (entry, exit_close)：entry 以決策日為 index；exit_close 以收盤日為 index。"""
    # 價差：panel 的 tx_basis 第 t 列 = 觀察日 t−1 的值，直接在這個序列上算通道，結果就對齊決策日
    b = panel["tx_basis"]
    lo_b = b.rolling(BB_N).mean() - K * b.rolling(BB_N).std()
    reclaim = (b.shift(1) < lo_b.shift(1)) & (b >= lo_b)
    mid_p = close.rolling(BB_N).mean()
    lo_p = mid_p - K * close.rolling(BB_N).std()
    price_ok = (close >= lo_p).shift(1)  # 到 t−1 收盤
    entry = (reclaim.reindex(close.index).fillna(False) & price_ok.fillna(False)).astype(bool)
    exit_close = (close >= mid_p).fillna(False)
    return entry, exit_close


def backtest(mkt, days, entry_sig, exit_sig, stop_mode):
    m = mkt.df.loc[days]
    en, ex = entry_sig.loc[days].to_numpy(), exit_sig.loc[days].to_numpy()
    ob, os_, c = m["buy_adj"].to_numpy(), m["sell_adj"].to_numpy(), m["adj_close"].to_numpy()
    ao, al, hi_prev = m["adj_open"].to_numpy(), m["adj_low"].to_numpy(), m["adj_high_prev"].to_numpy()
    atr, fac, dna = m["atr_prev"].to_numpy(), m["factor"].to_numpy(), m["dn_adj"].to_numpy()
    lu, ld = m["lim_up"].to_numpy(), m["lim_dn"].to_numpy()
    n = len(days)
    rets = np.zeros(n)
    long, pend = False, False
    buys, blocked, days_long = 0, 0, 0
    stop = prev_c = np.nan
    trades, entry = [], None
    for i in range(n):
        if not long:
            if en[i]:
                if lu[i]:
                    blocked += 1
                    continue
                long, buys, stop = True, buys + 1, np.nan
                entry = {"entry": days[i], "entry_i": i, "buy_adj": ob[i], "buy_raw": ob[i] / fac[i]}
                rets[i] = (1 - COMMISSION) * c[i] / ob[i] - 1
                prev_c = c[i]
                days_long += 1
                pend = bool(ex[i])
            continue
        fill = how = None
        if pend:  # 中軌出場：開盤賣
            if ld[i]:
                blocked += 1
            else:
                fill, how = os_[i], "mid_open"
        if fill is None:
            lvl = hi_prev[i] - ATR_K * atr[i]
            stop = lvl if (stop_mode == "daily" or np.isnan(stop)) else max(stop, lvl)
            if ao[i] <= stop:
                fill, how = os_[i], "stop_gap_open"
            elif al[i] <= stop:
                raw_stop = stop / fac[i]
                fill, how = (raw_stop - SLIP_TICKS * float(tick(raw_stop))) * fac[i], "stop_intraday"
            if fill is not None and fill <= dna[i] + 1e-9:
                blocked += 1
                fill = None
        if fill is not None:
            rets[i] = fill / prev_c * (1 - COMMISSION - SELL_TAX) - 1
            long, pend = False, False
            entry.update({"exit": days[i], "how": how, "sell_adj": fill, "sell_raw": fill / fac[i],
                          "days": i - entry["entry_i"],
                          "ret": float(np.prod(1 + rets[entry["entry_i"]:i + 1]) - 1)})
            trades.append(entry)
            entry = None
            continue
        rets[i] = c[i] / prev_c - 1
        prev_c = c[i]
        days_long += 1
        pend = pend or bool(ex[i])
    if entry is not None:
        entry.update({"exit": days[-1], "how": "open_at_end", "sell_adj": c[-1], "sell_raw": c[-1] / fac[-1],
                      "days": n - 1 - entry["entry_i"], "ret": float(np.prod(1 + rets[entry["entry_i"]:]) - 1)})
        trades.append(entry)
    hows = pd.Series([t["how"] for t in trades]).value_counts().to_dict() if trades else {}
    info = {"buys": buys, "blocked": blocked, "exposure": days_long / n,
            "n_mid_exit": hows.get("mid_open", 0),
            "n_stop_exit": hows.get("stop_gap_open", 0) + hows.get("stop_intraday", 0)}
    return pd.Series(rets, index=days), info, trades


def plateau(scores):
    out = {}
    for j, K in enumerate(KS):
        if scores[K] is None:
            continue
        nb = [scores[KS[q]] for q in (j - 1, j, j + 1) if 0 <= q < len(KS) and scores[KS[q]] is not None]
        out[K] = float(np.mean(nb))
    return out


def run(until):
    panel = pd.read_parquet(PANEL)
    assert panel.index.max() <= pd.Timestamp("2021-12-31")
    mkt = Market()
    _, adj = adjusted_0050()
    adj = adj.loc[:"2021-12-31"]
    mkt.df["adj_high_prev"] = adj["high"].shift(1)
    sigs = {K: signals(panel, adj["close"], K) for K in KS}
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    periods = ["train", "test"] + (["holdout"] if until == "holdout" else [])
    trial_rows, sel_rows, res_rows, trade_rows = [], [], [], []
    for w, start in WINDOWS:
        per = window_periods(panel.index, start)
        per = {k: v.intersection(mkt.df.index) for k, v in per.items()}
        bh = stats(buy_and_hold(mkt, per["test"]))
        for sm in STOPS:
            sc = {"test_sharpe": {}, "test_excess": {}}
            rows = {}
            for K in KS:
                r, info, _ = backtest(mkt, per["test"], *sigs[K], sm)
                st = stats(r)
                ok = info["buys"] >= MIN_BUYS
                row = {"window": w, "stop": sm, "K": K, **{f"test_{k2}": v2 for k2, v2 in st.items()}, **info,
                       "test_excess": st["total"] - bh["total"], "eligible": ok, "round": "B5", "commit": commit}
                rows[K] = row
                sc["test_sharpe"][K] = st["sharpe"] if ok else (0.0 if info["buys"] == 0 else None)
                sc["test_excess"][K] = row["test_excess"] if ok else (-bh["total"] if info["buys"] == 0 else None)
            for obj, s in sc.items():
                pl = plateau(s)
                for K, v in pl.items():
                    rows[K][f"plateau_{obj}"] = v
                cand = {K: v for K, v in pl.items() if rows[K]["eligible"]}
                if not cand:
                    sel_rows.append({"window": w, "stop": sm, "objective": obj, "note": "no eligible"})
                    continue
                best = max(cand, key=lambda q: (cand[q], q))
                sel_rows.append({"window": w, "stop": sm, "objective": obj, "K": best, "plateau_score": cand[best],
                                 "raw_score": s[best]})
                for k in periods:
                    r, info, tr = backtest(mkt, per[k], *sigs[best], sm)
                    b = stats(buy_and_hold(mkt, per[k]))
                    st = stats(r)
                    res_rows.append({"window": w, "stop": sm, "objective": obj, "period": k,
                                     "start": per[k][0].date(), "end": per[k][-1].date(), "K": best, **st, **info,
                                     **trade_stats(tr), "summer_share": summer_share(r, tr, per[k]),
                                     **{f"bh_{k2}": v2 for k2, v2 in b.items()}, "excess": st["total"] - b["total"]})
                    for t in tr:
                        trade_rows.append({"window": w, "stop": sm, "objective": obj, "period": k, "K": best,
                                           **{k2: (v2.date() if isinstance(v2, pd.Timestamp) else v2)
                                              for k2, v2 in t.items()}})
            trial_rows += list(rows.values())
        print(f"視窗 {w} 完成", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = "" if until == "holdout" else "_testonly"
    for name, rows in [("trial_log", trial_rows), ("selected", sel_rows), ("results", res_rows),
                       ("trades", trade_rows)]:
        pd.DataFrame(rows).to_csv(OUT / f"{name}{sfx}.csv", index=False)
    print(f"→ {OUT}，試驗數 {len(trial_rows)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", choices=["test", "holdout"], required=True)
    run(ap.parse_args().until)
