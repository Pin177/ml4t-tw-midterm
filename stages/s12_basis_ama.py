"""價差布林觸發 + 0050 AMA 動能進場 + 停損／AMA 出場（docs/methodology.md 第 11 節）。

規則（全部用 0050 日線、還原價）：
- 觸發：價差（tx_basis，到 t−1）跌破 20 日布林下軌（中線 − 1.5σ）。每段回測從該段第一天開始看，
  第一次跌破之後永遠有效。
- 進場（空手、已觸發）：ΔAMA(t−1) > k × avg5(t−1)，t 日開盤買進。
  ΔAMA(i) = AMA(i) − AMA(i−1)；avg5(i) = (|ΔAMA(i−1)| + … + |ΔAMA(i−5)|) / 5。AMA 參數 (a, b, c) =
  (效率比天數, 快線, 慢線)。
- 出場（進場當天不檢查停損）：
  1. AMA：t 日收盤 ΔAMA(t) < avg5(t) / k → t+1 日開盤賣出（進場當天收盤也會判斷）。
  2. 停損：停損價 = 前日最高價 − 1.5 × 5 日 ATR（到前日）。兩種版本：
     ratchet（只往上移）、daily（每天重算、可上可下）。
     開盤 ≤ 停損價 → 開盤賣；盤中最低 ≤ 停損價 → 以停損價賣。
- 出場當天不再進場。成本、滑價、漲跌停與 s10 相同。

用法：python stages/s12_basis_ama.py --until holdout [--stops none]
輸出：reports/basis_ama/（--stops none → reports/basis_ama_nostop/，B4：拔掉 ATR 停損）
"""
import argparse
import itertools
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
OUT = ROOT / "reports" / "basis_ama"

BB_N, BB_K = 20, 1.5
ATR_K = 1.5
A_S, B_S, C_S = [5, 10, 20], [2, 3, 5], [20, 30, 50]
K_S = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
GRID = [dict(a=a, b=b, c=c, k=k) for a, b, c, k in itertools.product(A_S, B_S, C_S, K_S)]
AXES = {"a": A_S, "b": B_S, "c": C_S, "k": K_S}
STOPS = ["ratchet", "daily"]


def kama(p, n, fast, slow):
    p = np.asarray(p, dtype=float)
    change = np.abs(p - np.roll(p, n))
    noise = pd.Series(np.abs(np.diff(p, prepend=np.nan))).rolling(n).sum().to_numpy()
    er = np.where(noise > 0, change / noise, 0.0)
    er[:n] = np.nan
    f, s = 2 / (fast + 1), 2 / (slow + 1)
    sc = (er * (f - s) + s) ** 2
    ama = np.full(len(p), np.nan)
    ama[0] = p[0]
    for i in range(1, len(p)):
        ama[i] = ama[i - 1] + (sc[i] if np.isfinite(sc[i]) else s ** 2) * (p[i] - ama[i - 1])
    ama[:max(n, slow)] = np.nan  # 暖身
    return ama


class AmaTable:
    """每組 (a,b,c) 的 ΔAMA 與 avg5，index = 交易日（當天收盤算好）。"""

    def __init__(self, close):
        self.idx = close.index
        self.tab = {}
        for a, b, c in itertools.product(A_S, B_S, C_S):
            d = pd.Series(kama(close, a, b, c), index=close.index).diff()
            avg5 = d.abs().shift(1).rolling(5).mean()
            self.tab[(a, b, c)] = (d, avg5)

    def get(self, a, b, c):
        return self.tab[(a, b, c)]


def basis_breach(panel):
    """第 t 天（決策日）：到 t−1 的價差是否低於到 t−1 的 20 日布林下軌。"""
    b = panel["tx_basis"]
    mid, sd = b.rolling(BB_N).mean(), b.rolling(BB_N).std()
    return (b < mid - BB_K * sd).fillna(False)


def backtest(mkt, days, breach, d, avg5, k, stop_mode):
    m = mkt.df.loc[days]
    br = breach.loc[days].to_numpy()
    # 決策日 t 的進場條件用 t−1 收盤的 ΔAMA；出場條件用 t 收盤（隔天開盤執行）
    d_prev, a_prev = d.shift(1).loc[days].to_numpy(), avg5.shift(1).loc[days].to_numpy()
    d_now, a_now = d.loc[days].to_numpy(), avg5.loc[days].to_numpy()
    ob, os_, c = m["buy_adj"].to_numpy(), m["sell_adj"].to_numpy(), m["adj_close"].to_numpy()
    ao, al, hi_prev = m["adj_open"].to_numpy(), m["adj_low"].to_numpy(), m["adj_high_prev"].to_numpy()
    atr, fac, dna, lu = m["atr_prev"].to_numpy(), m["factor"].to_numpy(), m["dn_adj"].to_numpy(), m["lim_up"].to_numpy()
    ld = m["lim_dn"].to_numpy()
    n = len(days)
    rets = np.zeros(n)
    armed, long, pend_exit = False, False, False
    buys, blocked, days_long, first_arm = 0, 0, 0, None
    stop = prev_c = np.nan
    trades, entry = [], None
    for i in range(n):
        if br[i] and not armed:
            armed, first_arm = True, days[i]
        if not long:
            if armed and d_prev[i] > k * a_prev[i]:
                if lu[i]:
                    blocked += 1
                    continue
                long, buys, stop = True, buys + 1, np.nan
                entry = {"entry": days[i], "entry_i": i, "buy_adj": ob[i], "buy_raw": ob[i] / fac[i],
                         "dama_entry": float(d_prev[i]), "avg5_entry": float(a_prev[i])}
                rets[i] = (1 - COMMISSION) * c[i] / ob[i] - 1
                prev_c = c[i]
                days_long += 1
                pend_exit = d_now[i] < a_now[i] / k
            continue
        fill = how = None
        if pend_exit:  # AMA 出場：開盤賣
            if ld[i]:  # 開盤跌停賣不掉
                blocked += 1
            else:
                fill, how = os_[i], "ama_open"
        if fill is None and stop_mode != "none":  # none：不用 ATR 停損，只用 AMA 出場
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
            long, pend_exit = False, False
            entry.update({"exit": days[i], "how": how, "sell_adj": fill, "sell_raw": fill / fac[i],
                          "days": i - entry["entry_i"],
                          "ret": float(np.prod(1 + rets[entry["entry_i"]:i + 1]) - 1)})
            trades.append(entry)
            entry = None
            continue
        rets[i] = c[i] / prev_c - 1
        prev_c = c[i]
        days_long += 1
        pend_exit = pend_exit or d_now[i] < a_now[i] / k
    if entry is not None:
        entry.update({"exit": days[-1], "how": "open_at_end", "sell_adj": c[-1], "sell_raw": c[-1] / fac[-1],
                      "days": n - 1 - entry["entry_i"], "ret": float(np.prod(1 + rets[entry["entry_i"]:]) - 1)})
        trades.append(entry)
    hows = pd.Series([t["how"] for t in trades]).value_counts().to_dict() if trades else {}
    info = {"buys": buys, "blocked": blocked, "exposure": days_long / n, "first_arm": first_arm,
            "n_ama_exit": hows.get("ama_open", 0),
            "n_stop_exit": hows.get("stop_gap_open", 0) + hows.get("stop_intraday", 0)}
    return pd.Series(rets, index=days), info, trades


def plateau(scores):
    """scores：{參數 tuple: 分數或 None}。高原分數 = 自己與各軸相鄰格點（有分數者）的平均。"""
    keys = list(AXES)
    out = {}
    for g, v in scores.items():
        if v is None:
            continue
        vals = [v]
        for j, ax in enumerate(keys):
            pos = AXES[ax].index(g[j])
            for dp in (-1, 1):
                if 0 <= pos + dp < len(AXES[ax]):
                    nb = list(g)
                    nb[j] = AXES[ax][pos + dp]
                    s = scores.get(tuple(nb))
                    if s is not None:
                        vals.append(s)
        out[g] = float(np.mean(vals))
    return out


def run(until, stops, out):
    panel = pd.read_parquet(PANEL)
    assert panel.index.max() <= pd.Timestamp("2021-12-31")
    mkt = Market()
    raw, adj = adjusted_0050()
    adj = adj.loc[:"2021-12-31"]
    mkt.df["adj_high_prev"] = adj["high"].shift(1)
    ama = AmaTable(adj["close"])
    breach = basis_breach(panel).reindex(mkt.df.index).fillna(False)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    periods = ["train", "test"] + (["holdout"] if until == "holdout" else [])
    trial_rows, sel_rows, res_rows, trade_rows = [], [], [], []
    for w, start in WINDOWS:
        per = window_periods(panel.index, start)
        per = {k: v.intersection(mkt.df.index) for k, v in per.items()}
        bh = stats(buy_and_hold(mkt, per["test"]))
        for sm in stops:
            sc = {"test_sharpe": {}, "test_excess": {}}
            rows = {}
            for g in GRID:
                d, a5 = ama.get(g["a"], g["b"], g["c"])
                r, info, _ = backtest(mkt, per["test"], breach, d, a5, g["k"], sm)
                st = stats(r)
                ok = info["buys"] >= MIN_BUYS
                key = (g["a"], g["b"], g["c"], g["k"])
                row = {"window": w, "stop": sm, **g, **{f"test_{k2}": v2 for k2, v2 in st.items()}, **info,
                       "test_excess": st["total"] - bh["total"], "eligible": ok, "round": "B4" if sm == "none" else "B3", "commit": commit}
                rows[key] = row
                sc["test_sharpe"][key] = st["sharpe"] if ok else (0.0 if info["buys"] == 0 else None)
                sc["test_excess"][key] = row["test_excess"] if ok else (-bh["total"] if info["buys"] == 0 else None)
            for obj, s in sc.items():
                pl = plateau(s)
                for key, v in pl.items():
                    rows[key][f"plateau_{obj}"] = v
                cand = {key: v for key, v in pl.items() if rows[key]["eligible"]}
                if not cand:
                    sel_rows.append({"window": w, "stop": sm, "objective": obj, "note": "no eligible"})
                    continue
                best = max(cand, key=lambda q: (cand[q], q))
                g = dict(zip(AXES, best))
                sel_rows.append({"window": w, "stop": sm, "objective": obj, **g, "plateau_score": cand[best],
                                 "raw_score": s[best]})
                d, a5 = ama.get(g["a"], g["b"], g["c"])
                for k in periods:
                    r, info, tr = backtest(mkt, per[k], breach, d, a5, g["k"], sm)
                    b = stats(buy_and_hold(mkt, per[k]))
                    st = stats(r)
                    res_rows.append({"window": w, "stop": sm, "objective": obj, "period": k,
                                     "start": per[k][0].date(), "end": per[k][-1].date(), **g, **st, **info,
                                     **trade_stats(tr), "summer_share": summer_share(r, tr, per[k]),
                                     **{f"bh_{k2}": v2 for k2, v2 in b.items()}, "excess": st["total"] - b["total"]})
                    for t in tr:
                        trade_rows.append({"window": w, "stop": sm, "objective": obj, "period": k, **g,
                                           **{k2: (v2.date() if isinstance(v2, pd.Timestamp) else v2)
                                              for k2, v2 in t.items()}})
            trial_rows += list(rows.values())
        print(f"視窗 {w} 完成", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    sfx = "" if until == "holdout" else "_testonly"
    for name, rows in [("trial_log", trial_rows), ("selected", sel_rows), ("results", res_rows),
                       ("trades", trade_rows)]:
        pd.DataFrame(rows).to_csv(out / f"{name}{sfx}.csv", index=False)
    print(f"→ {out}，試驗數 {len(trial_rows)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", choices=["test", "holdout"], required=True)
    ap.add_argument("--stops", default="ratchet,daily", help="ratchet,daily 或 none（只用 AMA 出場）")
    a = ap.parse_args()
    stops = a.stops.split(",")
    run(a.until, stops, OUT if stops != ["none"] else ROOT / "reports" / "basis_ama_nostop")
