"""共用回測引擎：0050 整張交易、固定風險資金管理、成本、漲跌停。

每一個策略只要提供三個以「決策日 t」為索引的欄位（都只能用到 t−1 收盤為止的資料）：
- enter：t 開盤要買進（空手時才有效）
- exit：t 開盤要賣出（持有時才有效）
- stop_adj：買進時用來回推風險的停損價（還原價尺度）
- long_ok（可省略）：t−1 收盤時仍允許持有多單；漲停買不到而順延時，用它確認訊號仍有效
- segment（可省略）：多頭段編號；同一段只嘗試進場一次（買到、0 張或停損高於成交價都算嘗試過）

資金管理（docs/methodology.md 5.3）：
- 預計風險金額 = 權益 × risk_pct
- 每股風險 = 買進成交價 × (1 + 手續費) − (停損價 − 2 檔) × (1 − 手續費 − 證交稅)
- 張數 = min(預計風險 ÷ (每股風險 × 1000), 現金可買張數)，無條件捨去；0 張就不進場
- 整張交易（1 張 = 1000 股），不買零股
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "finmind"
END = pd.Timestamp("2021-12-31")  # 最終 holdout 之前

LOT = 1000
FEE = 0.001425
FEE_MIN = 20.0
TAX = 0.001
SLIP_TICKS = 2


def tick(p):
    return 0.01 if p < 50 else 0.05


def fee(amount):
    return max(amount * FEE, FEE_MIN)


# ---------------------------------------------------------------- 資料
def load_0050():
    """實際價格、還原價格、除息現金、漲跌停價。"""
    px = pd.read_parquet(RAW / "px_0050.parquet")
    px["date"] = pd.to_datetime(px["date"])
    px = px[(px["date"] <= END) & (px["open"] > 0) & (px["close"] > 0)]
    px = px.set_index("date").sort_index().rename(columns={"max": "high", "min": "low"})
    px = px[["open", "high", "low", "close"]]

    div = pd.read_parquet(RAW / "div_0050.parquet")
    div["date"] = pd.to_datetime(div["date"])
    div = div[div["date"] <= END]

    factor = pd.Series(1.0, index=px.index)
    cash_div = pd.Series(0.0, index=px.index)
    ref = px["close"].shift(1)  # 漲跌停基準：前一日收盤，除息日用參考價
    for _, r in div.iterrows():
        factor[factor.index < r["date"]] *= r["after_price"] / r["before_price"]
        if r["date"] in px.index:
            cash_div[r["date"]] = r["before_price"] - r["after_price"]
            ref[r["date"]] = r["after_price"]
    adj = px.mul(factor, axis=0)

    lim = np.where(px.index < pd.Timestamp("2015-06-01"), 0.07, 0.10)
    up_raw, dn_raw = ref * (1 + lim), ref * (1 - lim)
    up = [np.floor(u / tick(u) + 1e-9) * tick(u) if pd.notna(u) else np.nan for u in up_raw]
    dn = [np.ceil(d / tick(d) - 1e-9) * tick(d) if pd.notna(d) else np.nan for d in dn_raw]

    m = px.copy()
    m[["adj_open", "adj_high", "adj_low", "adj_close"]] = adj.values
    m["factor"] = factor
    m["cash_div"] = cash_div
    m["limit_up"] = np.round(up, 2)
    m["limit_down"] = np.round(dn, 2)
    return m


# ---------------------------------------------------------------- 回測
@dataclass
class Result:
    equity: pd.Series
    position: pd.Series  # 持有張數
    trades: pd.DataFrame
    events: dict = field(default_factory=dict)


def run(m, sig, capital=1_000_000, risk_pct=0.01):
    """m：load_0050() 的結果；sig：enter / exit / stop_adj，索引為決策日 t。"""
    sig = sig.reindex(m.index)
    cash, lots = float(capital), 0
    eq, pos, trades = [], [], []
    ev = {"buy_blocked_limit_up": 0, "sell_blocked_limit_down": 0,
          "skip_zero_lots": 0, "skip_stop_above_fill": 0}
    pending_buy = pending_sell = False
    tried = set()
    has_seg = "segment" in sig
    tr = None

    for t, r in m.iterrows():
        # 除息：持有中於除息日入帳現金股利（實際發放日較晚，簡化處理）
        if lots and r["cash_div"] > 0:
            d = lots * LOT * r["cash_div"]
            cash += d
            tr["dividends"] += d

        s = sig.loc[t]
        want_sell = lots > 0 and (bool(s["exit"]) or pending_sell)
        long_ok = bool(s["long_ok"]) if "long_ok" in sig else not bool(s["exit"])
        seg = s["segment"] if has_seg else None
        want_buy = (lots == 0 and (bool(s["enter"]) or pending_buy) and long_ok
                    and not (has_seg and (pd.isna(seg) or seg in tried)))
        if lots == 0 and not long_ok:
            pending_buy = False

        if want_sell:
            if np.isclose(r["open"], r["limit_down"]):
                ev["sell_blocked_limit_down"] += 1
                pending_sell = True
            else:
                px = r["open"] - SLIP_TICKS * tick(r["open"])
                amt = lots * LOT * px
                c = fee(amt) + amt * TAX
                cash += amt - c
                tr.update(exit_date=t, exit_price=px, exit_cost=c)
                tr["pnl"] = cash - tr["cash_before"]
                tr["R"] = tr["pnl"] / tr["risk_amount"]
                trades.append(tr)
                tr, lots, pending_sell = None, 0, False

        elif want_buy:
            pending_buy = False
            if np.isclose(r["open"], r["limit_up"]):
                ev["buy_blocked_limit_up"] += 1
                pending_buy = True  # 順延；隔天仍要訊號未翻空才會買
            else:
                px = r["open"] + SLIP_TICKS * tick(r["open"])
                if has_seg:
                    tried.add(seg)
                stop = s["stop_adj"] / r["factor"]  # 換回當天實際價格
                stop_fill = stop - SLIP_TICKS * tick(stop)
                per_share = px * (1 + FEE) - stop_fill * (1 - FEE - TAX)
                risk_amt = cash * risk_pct
                if stop >= px:
                    ev["skip_stop_above_fill"] += 1
                else:
                    n_risk = int(risk_amt // (per_share * LOT))
                    n_cash = int(cash // (px * LOT * (1 + FEE)))
                    while n_cash > 0 and n_cash * LOT * px + fee(n_cash * LOT * px) > cash:
                        n_cash -= 1
                    n = min(n_risk, n_cash)
                    # 最低手續費可能讓實際風險略超過；超過就少買一張
                    while n > 0 and (n * LOT * px + fee(n * LOT * px)
                                     - n * LOT * stop_fill * (1 - TAX) + fee(n * LOT * stop_fill)) > risk_amt:
                        n -= 1
                    if n == 0:
                        ev["skip_zero_lots"] += 1
                    else:
                        amt = n * LOT * px
                        c = fee(amt)
                        tr = dict(entry_date=t, entry_price=px, stop=stop, lots=n,
                                  cash_before=cash, risk_amount=risk_amt,
                                  planned_risk=n * LOT * per_share, entry_cost=c,
                                  dividends=0.0, limited_by_cash=n_cash < n_risk)
                        cash -= amt + c
                        lots = n

        if lots == 0:
            pending_sell = False
        eq.append(cash + lots * LOT * r["close"])
        pos.append(lots)

    if tr is not None:  # 期末未平倉：按收盤計價，不扣出場成本
        tr.update(exit_date=pd.NaT, exit_price=np.nan, exit_cost=0.0)
        tr["pnl"] = eq[-1] - tr["cash_before"]
        tr["R"] = tr["pnl"] / tr["risk_amount"]
        trades.append(tr)

    return Result(pd.Series(eq, index=m.index), pd.Series(pos, index=m.index),
                  pd.DataFrame(trades), ev)


def stats(equity, position=None, close=None):
    r = equity.pct_change().dropna()
    yrs = (equity.index[-1] - equity.index[0]).days / 365.25
    out = {
        "total_return": equity.iloc[-1] / equity.iloc[0] - 1,
        "cagr": (equity.iloc[-1] / equity.iloc[0]) ** (1 / yrs) - 1,
        "sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0.0,
        "max_drawdown": (equity / equity.cummax() - 1).min(),
    }
    if position is not None:
        val = position * LOT * close
        out["time_in_market"] = (position > 0).mean()
        out["avg_exposure"] = (val / equity).mean()
        out["avg_exposure_when_held"] = (val / equity)[position > 0].mean()
    return out
