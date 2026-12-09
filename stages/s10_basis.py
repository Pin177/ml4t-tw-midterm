"""台指期價差（扣除季節性）單一指標策略，1.5 × 5 日 ATR 移動停損出場（docs/methodology.md）。

用法：
    python stages/s10_basis.py --until test      # 只跑到測試期（不看段內 holdout）
    python stages/s10_basis.py --until holdout   # 三個視窗一次跑完

輸出（reports/basis/）：
    trial_log.csv   每個視窗 × 每個 p 的測試期成績與參數高原分數
    selected.csv    每個視窗 × 每個目標選出的 p
    results.csv     選出的 p 在各時期的回測成績與買進持有對照
    trades.csv      選出的 p 在各時期的每筆交易（之後信心模型的標記來源）
    signal_ic.csv   s 對 5 日報酬的 IC
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s01_features import adjusted_0050, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel.parquet"
OUT = ROOT / "reports" / "basis"

WINDOWS = [(1, 2006), (2, 2010), (3, 2014)]
WINDOW_YEARS = 8
SPLIT = (0.6, 0.2, 0.2)

PS = [50, 60, 65, 70, 75, 80, 85, 90, 95]
MIN_BUYS = 5
ATR_N, ATR_K = 5, 1.5
COMMISSION, SELL_TAX, SLIP_TICKS = 0.001425, 0.001, 2


# ============================================================ 視窗
def window_periods(cal, start_year):
    days = cal[(cal >= pd.Timestamp(start_year, 1, 1)) & (cal < pd.Timestamp(start_year + WINDOW_YEARS, 1, 1))]
    n = len(days)
    a, b = int(round(n * SPLIT[0])), int(round(n * (SPLIT[0] + SPLIT[1])))
    return {"train": days[:a], "test": days[a:b], "holdout": days[b:]}


# ============================================================ 指標
class BasisIndicator:
    """s(t) = −[tx_basis(t) − 訓練期同月份平均價差]；月份取價差觀察日（t−1）所在月份。"""

    def __init__(self, panel, train_days):
        self.obs_month = pd.Series(panel.index.month, index=panel.index).shift(1)
        d = panel.loc[train_days, ["tx_basis"]].assign(m=self.obs_month.loc[train_days]).dropna()
        self.month_mean = d.groupby("m")["tx_basis"].mean()
        self.train_s = self.signal(panel, d.index).to_numpy()

    def signal(self, panel, days):
        b = panel.loc[days, "tx_basis"]
        m = self.obs_month.loc[days].map(self.month_mean)
        return -(b - m)

    def threshold(self, p):
        return np.percentile(self.train_s, p)


# ============================================================ 市場資料
def tick(price):
    return np.where(price < 50, 0.01, 0.05)


def limit_prices(raw, ref_prev):
    pct = np.where(raw.index < pd.Timestamp("2015-06-01"), 0.07, 0.10)
    up_raw, dn_raw = ref_prev * (1 + pct), ref_prev * (1 - pct)
    up = np.floor(up_raw / tick(up_raw) + 1e-9) * tick(up_raw)
    dn = np.ceil(dn_raw / tick(dn_raw) - 1e-9) * tick(dn_raw)
    return up, dn


class Market:
    def __init__(self):
        raw, adj = adjusted_0050()
        div = load("div_0050").set_index("date")
        ref = raw["close"].shift(1)
        common = ref.index.intersection(div.index)
        ref.loc[common] = div.loc[common, "after_price"]  # 除息日用參考價
        up, dn = limit_prices(raw, ref.to_numpy())
        df = pd.DataFrame({
            "open": raw["open"], "adj_open": adj["open"], "adj_close": adj["close"], "adj_low": adj["low"],
            "lim_up": np.abs(raw["open"] - up) < 1e-6, "lim_dn": np.abs(raw["open"] - dn) < 1e-6,
        })
        df["factor"] = df["adj_open"] / df["open"]
        t = tick(raw["open"].to_numpy())
        df["buy_adj"] = (raw["open"] + SLIP_TICKS * t) * df["factor"]
        df["sell_adj"] = (raw["open"] - SLIP_TICKS * t) * df["factor"]
        df["dn_adj"] = dn * df["factor"]
        pc = adj["close"].shift(1)
        tr = pd.concat([adj["high"] - adj["low"], (adj["high"] - pc).abs(), (adj["low"] - pc).abs()], axis=1).max(axis=1)
        df["atr_prev"] = tr.rolling(ATR_N).mean().shift(1)  # 第 t 天可用：到 t−1 為止
        self.df = df


# ============================================================ 回測
def backtest(mkt, s, P):
    """s：每日指標（index = 決策日）。回傳每日報酬、統計、交易明細。"""
    m = mkt.df.loc[s.index]
    sv = s.to_numpy()
    ob, os_, c = m["buy_adj"].to_numpy(), m["sell_adj"].to_numpy(), m["adj_close"].to_numpy()
    ao, al, atr = m["adj_open"].to_numpy(), m["adj_low"].to_numpy(), m["atr_prev"].to_numpy()
    fac, dna = m["factor"].to_numpy(), m["dn_adj"].to_numpy()
    lu = m["lim_up"].to_numpy()
    n = len(sv)
    rets = np.zeros(n)
    long, buys, stops, blocked, days_long = False, 0, 0, 0, 0
    prev_c = stop = hi = np.nan
    trades, entry = [], None
    for i in range(n):
        if not long:
            if sv[i] > P:
                if lu[i]:
                    blocked += 1
                    continue
                long, buys = True, buys + 1
                stop, hi = ob[i] - ATR_K * atr[i], c[i]
                entry = {"entry": s.index[i], "entry_i": i, "s_entry": float(sv[i]), "buy_adj": ob[i],
                         "buy_raw": ob[i] / fac[i], "stop0": stop}
                rets[i] = (1 - COMMISSION) * c[i] / ob[i] - 1
                prev_c = c[i]
                days_long += 1
            continue
        # 持有中：開盤前更新移動停損（只往上）
        stop = max(stop, hi - ATR_K * atr[i])
        if ao[i] <= stop or al[i] <= stop:
            if ao[i] <= stop:
                fill, how = os_[i], "gap_open"
            else:
                raw_stop = stop / fac[i]
                fill, how = (raw_stop - SLIP_TICKS * float(tick(raw_stop))) * fac[i], "intraday"
            if fill <= dna[i] + 1e-9:
                blocked += 1
            else:
                rets[i] = fill / prev_c * (1 - COMMISSION - SELL_TAX) - 1
                long, stops = False, stops + 1
                entry.update({"exit": s.index[i], "how": how, "sell_adj": fill, "sell_raw": fill / fac[i],
                              "days": i - entry["entry_i"],
                              "ret": float(np.prod(1 + rets[entry["entry_i"]:i + 1]) - 1)})
                trades.append(entry)
                entry = None
                continue
        rets[i] = c[i] / prev_c - 1
        prev_c = c[i]
        hi = max(hi, c[i])
        days_long += 1
    if entry is not None:  # 期末未平倉，以最後收盤計價
        entry.update({"exit": s.index[-1], "how": "open_at_end", "sell_adj": c[-1], "sell_raw": c[-1] / fac[-1],
                      "days": n - 1 - entry["entry_i"],
                      "ret": float(np.prod(1 + rets[entry["entry_i"]:]) - 1)})
        trades.append(entry)
    info = {"buys": buys, "stops": stops, "blocked": blocked, "exposure": days_long / n}
    return pd.Series(rets, index=s.index), info, trades


def buy_and_hold(mkt, days):
    m = mkt.df.loc[days]
    c = m["adj_close"].to_numpy()
    r = np.empty(len(c))
    r[0] = (1 - COMMISSION) * c[0] / m["buy_adj"].iloc[0] - 1
    r[1:] = c[1:] / c[:-1] - 1
    return pd.Series(r, index=days)


def stats(r):
    eq = (1 + r).cumprod()
    total = eq.iloc[-1] - 1
    sd = r.std()
    return {"total": total, "annual": (1 + total) ** (252 / len(r)) - 1,
            "sharpe": r.mean() / sd * np.sqrt(252) if sd > 0 else 0.0, "mdd": (eq / eq.cummax() - 1).min()}


def trade_stats(trades):
    if not trades:
        return {"win_rate": np.nan, "avg_win": np.nan, "avg_loss": np.nan}
    r = np.array([t["ret"] for t in trades if t["how"] != "open_at_end"] or [np.nan])
    return {"win_rate": np.mean(r > 0), "avg_win": r[r > 0].mean() if (r > 0).any() else np.nan,
            "avg_loss": r[r <= 0].mean() if (r <= 0).any() else np.nan}


def summer_share(rets, trades, days):
    pos = pd.Series(False, index=days)
    for t in trades:
        pos.loc[t["entry"]:t["exit"]] = True
    summer = days.month.isin([6, 7, 8])
    return pos[summer].sum() / max(pos.sum(), 1)


def spearman(a, b):
    return pd.Series(np.asarray(a)).corr(pd.Series(np.asarray(b)), method="spearman")


# ============================================================ 參數高原
def plateau(scores):
    """scores：依 PS 排序的目標值（不合格者為 None）。回傳每個 p 的高原分數（自己與相鄰 p 的平均）。"""
    out = {}
    for j, p in enumerate(PS):
        if scores[p] is None:
            continue
        nb = [scores[PS[k]] for k in (j - 1, j, j + 1) if 0 <= k < len(PS)]
        nb = [v for v in nb if v is not None]
        out[p] = float(np.mean(nb))
    return out


# ============================================================ 主流程
def run(until):
    panel = pd.read_parquet(PANEL)
    assert panel.index.max() <= pd.Timestamp("2021-12-31")
    mkt = Market()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    periods = ["train", "test"] + (["holdout"] if until == "holdout" else [])
    trial_rows, sel_rows, res_rows, trade_rows, ic_rows = [], [], [], [], []
    for w, start in WINDOWS:
        per = window_periods(panel.index, start)
        ind = BasisIndicator(panel, per["train"])
        sig = {k: ind.signal(panel, per[k]).dropna() for k in periods}
        for k in periods:
            d = panel.loc[sig[k].index, "ret_5"].dropna()
            ic_rows.append({"window": w, "period": k, "ic_s_ret5": spearman(sig[k].loc[d.index], d)})
        bh = stats(buy_and_hold(mkt, sig["test"].index))
        scores = {"test_sharpe": {}, "test_excess": {}}
        for p in PS:
            P = ind.threshold(p)
            r, info, tr = backtest(mkt, sig["test"], P)
            st = stats(r)
            ok = info["buys"] >= MIN_BUYS
            row = {"window": w, "p": p, "P": P, **{f"test_{k2}": v2 for k2, v2 in st.items()}, **info,
                   "test_excess": st["total"] - bh["total"], "eligible": ok, "round": "B2", "commit": commit}
            trial_rows.append(row)
            scores["test_sharpe"][p] = st["sharpe"] if ok else (0.0 if info["buys"] == 0 else None)
            scores["test_excess"][p] = row["test_excess"] if ok else (-bh["total"] if info["buys"] == 0 else None)
        for obj, sc in scores.items():
            pl = plateau(sc)
            for p, v in pl.items():
                next(t for t in trial_rows if t["window"] == w and t["p"] == p)[f"plateau_{obj}"] = v
            cand = {p: v for p, v in pl.items() if next(t for t in trial_rows if t["window"] == w and t["p"] == p)["eligible"]}
            best = max(cand, key=lambda p: (cand[p], p))
            sel_rows.append({"window": w, "objective": obj, "p": best, "P": ind.threshold(best),
                             "plateau_score": cand[best]})
            for k in periods:
                r, info, tr = backtest(mkt, sig[k], ind.threshold(best))
                b = stats(buy_and_hold(mkt, sig[k].index))
                st = stats(r)
                res_rows.append({"window": w, "objective": obj, "period": k, "start": sig[k].index[0].date(),
                                 "end": sig[k].index[-1].date(), "p": best, **st, **info, **trade_stats(tr),
                                 "summer_share": summer_share(r, tr, sig[k].index),
                                 **{f"bh_{k2}": v2 for k2, v2 in b.items()}, "excess": st["total"] - b["total"]})
                for t in tr:
                    trade_rows.append({"window": w, "objective": obj, "period": k, "p": best,
                                       **{k2: (v2.date() if isinstance(v2, pd.Timestamp) else v2) for k2, v2 in t.items()}})
        print(f"視窗 {w}：訓練 {per['train'][0].date()}~{per['train'][-1].date()}，測試 {per['test'][0].date()}~"
              f"{per['test'][-1].date()}，holdout {per['holdout'][0].date()}~{per['holdout'][-1].date()}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = "" if until == "holdout" else "_testonly"
    for name, rows in [("trial_log", trial_rows), ("selected", sel_rows), ("results", res_rows),
                       ("trades", trade_rows), ("signal_ic", ic_rows)]:
        pd.DataFrame(rows).to_csv(OUT / f"{name}{sfx}.csv", index=False)
    print(f"→ {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", choices=["test", "holdout"], required=True)
    run(ap.parse_args().until)
