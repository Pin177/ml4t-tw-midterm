"""共用回測引擎（比特幣分支）：BTC/USD 現貨、固定風險資金管理、成本。

每一個策略只要提供三個以「決策日 t」為索引的欄位（都只能用到 t−1 收盤為止的資料）：
- enter：t 開盤要買進（空手時才有效）
- exit：t 開盤要賣出（持有時才有效）
- stop_adj：買進時用來回推風險的停損價
- long_ok（可省略）：t−1 收盤時仍允許持有多單
- segment（可省略）：多頭段編號；同一段只嘗試進場一次

資金管理（docs/methodology.md 5.3，與 0050 相同的規則，單位換成 BTC）：
- 預計風險金額 = 權益 × risk_pct
- 每單位風險 = 買進成交價 × (1 + 手續費) − (停損價 − 滑價) × (1 − 手續費)
- 單位數 = min(預計風險 ÷ (每單位風險 × LOT), 現金可買單位數)，無條件捨去；0 就不進場
- LOT = 0.0001 BTC（最小下單單位）；手續費 0.1%、滑價 0.05%（每邊）；無交易稅、無漲跌停、無股利
- 日線以 UTC 00:00 切；第 d 天收盤翻轉 → 第 d+1 天開盤成交
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "crypto"
REPORTS = ROOT / "reports" / "btc"
MAIN = "BTC"
WARMUP_START = pd.Timestamp("2012-01-01")  # 只供指標暖機
START = pd.Timestamp("2013-01-01")         # 研究期起點
TEST_START = "2016-01-01"                  # Stage 3/4 測試期起點
END = pd.Timestamp("2021-12-31")           # 最終 holdout 之前
ANN = 365                                  # 年化（每天都交易）
CLOSE_UTC_HOURS = 24                       # 日線收盤 = 當天 UTC 24:00

LOT = 0.0001
FEE = 0.001
FEE_MIN = 0.0
TAX = 0.0
SLIP_TICKS = 1
SLIP_PCT = 0.0005


def tick(p):
    """滑價單位：價格的 0.05%（SLIP_TICKS 個）。"""
    return SLIP_PCT * p


def fee(amount):
    return max(amount * FEE, FEE_MIN)


# ---------------------------------------------------------------- 資料
def load_main():
    """BTC/USD（Bitstamp）。沒有還原、股利、漲跌停：欄位與 0050 版本相容。"""
    px = pd.read_parquet(RAW / "btc_bitstamp.parquet")
    px = px[(px.index >= WARMUP_START) & (px.index <= END)]
    px = px[(px["open"] > 0) & (px["close"] > 0)].sort_index()
    m = px[["open", "high", "low", "close"]].copy()
    for c in ["open", "high", "low", "close"]:
        m[f"adj_{c}"] = m[c]
    m["volume"] = px["volume"]
    m["factor"] = 1.0
    m["cash_div"] = 0.0
    m["limit_up"] = np.nan
    m["limit_down"] = np.nan
    return m


load_0050 = load_main  # 舊名稱相容


# ---------------------------------------------------------------- 回測
@dataclass
class Result:
    equity: pd.Series
    position: pd.Series  # 持有張數
    trades: pd.DataFrame
    events: dict = field(default_factory=dict)


def run(m, sig, capital=1_000_000, risk_pct=0.01):
    """m：load_main() 的結果；sig：enter / exit / stop_adj，索引為決策日 t。"""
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
        "sharpe": r.mean() / r.std() * np.sqrt(ANN) if r.std() > 0 else 0.0,
        "max_drawdown": (equity / equity.cummax() - 1).min(),
    }
    if position is not None:
        val = position * LOT * close
        out["time_in_market"] = (position > 0).mean()
        out["avg_exposure"] = (val / equity).mean()
        out["avg_exposure_when_held"] = (val / equity)[position > 0].mean()
    return out
