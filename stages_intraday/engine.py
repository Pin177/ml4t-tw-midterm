"""日內回測引擎：小台整數口、固定風險、收盤強制平倉、不留倉過夜（methodology 10.4–10.5）。

輸入以「訊號 K 棒 t」為索引（t 收盤後才知道）：
- enter[t]：t 收盤翻多且被接受 → t+1 開盤買（空手時才有效）
- exit[t]：t 收盤翻空 → t+1 開盤賣（持有時才有效）
- stop[t]：t 收盤的 Supertrend 線，進場後固定，只用來回推口數
每天最後一根 K 棒開盤強制平倉。t 是當天最後一根時，t+1 是下一個交易日第一根（照規則開盤買）。
t+1 剛好是當天最後一根時，同一個開盤價買進又強制平倉（只付成本，報告另列）。
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

import common as C


@dataclass
class Costs:
    fee: float = C.FEE_PER_SIDE
    tax: float = C.TAX_RATE
    slip: float = C.SLIP_POINTS

    def scaled(self, k):
        return Costs(self.fee * k, self.tax * k, self.slip * k)


def per_contract_risk(fill, stop, costs):
    """每口風險 = (成交價 − (停損 − 滑價)) × 50 ＋ 來回手續費與期交稅。"""
    stop_fill = stop - costs.slip
    return ((fill - stop_fill) * C.POINT_VALUE + 2 * costs.fee
            + (fill + stop_fill) * C.POINT_VALUE * costs.tax)


@dataclass
class Result:
    equity: pd.Series      # 每根 K 棒收盤的權益
    daily: pd.Series       # 每天收盤權益（都已平倉）
    position: pd.Series
    trades: pd.DataFrame
    events: dict


def run(bars, enter, exit_, stop, capital=C.CAPITAL, risk_pct=C.RISK_PCT, costs=None):
    costs = costs or Costs()
    o = bars["open"].to_numpy(float)
    c = bars["close"].to_numpy(float)
    last = bars["is_last"].to_numpy(bool)
    idx = bars.index
    en = enter.reindex(idx).fillna(False).to_numpy(bool)
    ex = exit_.reindex(idx).fillna(False).to_numpy(bool)
    sp = stop.reindex(idx).to_numpy(float)

    cash, n = float(capital), 0
    eq = np.empty(len(o))
    pos = np.zeros(len(o), dtype=int)
    trades, tr = [], None
    ev = dict(skip_zero_contracts=0, skip_stop_above_fill=0, skip_nan_stop=0)
    pend_buy = pend_sell = False
    sig_i = -1

    def close_trade(i, reason):
        nonlocal cash, n, tr
        px = o[i] - costs.slip
        cost = n * (costs.fee + px * C.POINT_VALUE * costs.tax)
        cash += n * (px - tr["entry_price"]) * C.POINT_VALUE - cost
        tr.update(exit_i=i, exit_time=idx[i], exit_price=px, exit_cost=cost,
                  exit_slip_value=n * costs.slip * C.POINT_VALUE, exit_reason=reason)
        tr["pnl"] = cash - tr["cash_before"]
        tr["gross_pnl"] = n * (o[i] - (tr["entry_price"] - costs.slip)) * C.POINT_VALUE
        tr["R"] = tr["pnl"] / tr["risk_amount"]
        trades.append(tr)
        tr, n = None, 0

    for i in range(len(o)):
        # ---- 第 i 根開盤：先出場，再進場，最後一根開盤強制平倉
        if n and pend_sell:
            close_trade(i, "supertrend_flip")
        if n == 0 and pend_buy:
            s = sp[sig_i]
            px = o[i] + costs.slip
            if np.isnan(s):
                ev["skip_nan_stop"] += 1
            elif s >= px:
                ev["skip_stop_above_fill"] += 1
            else:
                risk_amt = cash * risk_pct
                per = per_contract_risk(px, s, costs)
                n_risk = int(risk_amt // per)
                n_margin = int(cash // (px * C.POINT_VALUE * C.MARGIN_RATE))
                k = min(n_risk, n_margin)
                if k == 0:
                    ev["skip_zero_contracts"] += 1
                else:
                    cost = k * (costs.fee + px * C.POINT_VALUE * costs.tax)
                    cash -= cost
                    n = k
                    tr = dict(signal_i=sig_i, signal_time=idx[sig_i], entry_i=i, entry_time=idx[i],
                              entry_price=px, stop=s, contracts=k, cash_before=cash + cost,
                              risk_amount=risk_amt, planned_risk=k * per, entry_cost=cost,
                              entry_slip_value=k * costs.slip * C.POINT_VALUE,
                              limited_by_margin=n_margin < n_risk)
        pend_buy = pend_sell = False
        if n and last[i]:
            close_trade(i, "eod_same_bar" if tr["entry_i"] == i else "eod")
        # ---- 第 i 根收盤：記錄權益，讀訊號
        eq[i] = cash + (n * (c[i] - tr["entry_price"]) * C.POINT_VALUE if n else 0.0)
        pos[i] = n
        if n and ex[i]:
            pend_sell = True
        if n == 0 and en[i]:
            pend_buy, sig_i = True, i

    equity = pd.Series(eq, index=idx)
    daily = equity.groupby(bars["day"].to_numpy()).last()
    t = pd.DataFrame(trades)
    if len(t):
        t["hold_bars"] = t["exit_i"] - t["entry_i"]
        t["cost"] = t["entry_cost"] + t["exit_cost"] + t["entry_slip_value"] + t["exit_slip_value"]
    return Result(equity, daily, pd.Series(pos, index=idx), t, ev)


def daily_returns(res, capital=C.CAPITAL):
    d = res.daily
    return d.pct_change().fillna(d.iloc[0] / capital - 1)


def stats(res, capital=C.CAPITAL):
    r = daily_returns(res, capital)
    eq = res.equity
    t = res.trades
    out = dict(total_return=res.daily.iloc[-1] / capital - 1,
               sharpe=C.daily_sharpe(r),
               mdd_bar=float((eq / eq.cummax().clip(lower=capital) - 1).min()),
               mdd_daily=float((res.daily / res.daily.cummax().clip(lower=capital) - 1).min()),
               days=len(r), trades=len(t))
    if len(t):
        out.update(win_rate=(t["pnl"] > 0).mean(), avg_R=t["R"].mean(), median_R=t["R"].median(),
                   trades_per_day=len(t) / len(r), avg_contracts=t["contracts"].mean(),
                   avg_hold_bars=t["hold_bars"].mean(),
                   gross_pnl=t["gross_pnl"].sum(), cost_total=t["cost"].sum(), net_pnl=t["pnl"].sum(),
                   cost_to_gross_abs=t["cost"].sum() / abs(t["gross_pnl"].sum()) if t["gross_pnl"].sum() else np.nan,
                   eod_exits=int(t["exit_reason"].str.startswith("eod").sum()),
                   eod_same_bar=int((t["exit_reason"] == "eod_same_bar").sum()),
                   limited_by_margin=int(t["limited_by_margin"].sum()),
                   loss_beyond_1R=int((t["R"] < -1).sum()))
    else:
        out.update(win_rate=np.nan, avg_R=np.nan, trades_per_day=0.0)
    out.update(res.events)
    return out


def block_bootstrap(r, stat, n_boot=2000, block=5, seed=0):
    """日報酬的移動區塊 bootstrap：回傳 stat 的 2.5%、97.5% 分位數。"""
    r = np.asarray(r, float)
    n = len(r)
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=k)
        s = np.concatenate([r[j:j + block] for j in starts])[:n]
        vals[b] = stat(s)
    return np.percentile(vals, [2.5, 97.5])


def sharpe_np(r):
    sd = r.std(ddof=1)
    return r.mean() / sd * np.sqrt(C.DAYS_PER_YEAR) if sd > 0 else 0.0
