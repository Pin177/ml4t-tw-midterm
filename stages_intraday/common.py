"""台指期日內研究的共用設定與資料讀取（docs/methodology.md 第 10 節）。

時間戳記慣例：原始檔的時間是 **K 棒結束時間**（日盤第一根標 08:46，涵蓋 08:45:00–08:46:00；
最後一根標 13:45，涵蓋 13:44:00–13:45:00）。本專案沿用此慣例：K 棒以結束時間為索引，
「第 t 根收盤」= 該時間點，「第 t+1 根開盤」= 第 t 根結束的那一刻。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "stages"))  # 放在最後，避免同名模組蓋掉本目錄；沿用 stages/ 的 supertrend、indicators、regime

RAW = ROOT / "data" / "raw" / "tx_intraday"
RESEARCH_CSV = RAW / "research" / "tx00_1min_research.csv"
HOLDOUT_CSV = RAW / "holdout" / "tx00_1min_holdout.csv"
PROCESSED = ROOT / "data" / "processed" / "tx_intraday"
REPORT = ROOT / "reports" / "intraday"

RESEARCH_START = pd.Timestamp("2025-12-12")
HOLDOUT_START = pd.Timestamp("2026-08-01")   # ⚠️ 研究過程不得讀取之後的資料
HOLDOUT_END = pd.Timestamp("2026-12-11 23:59")

DAY_FIRST = "08:46"   # 日盤第一根（結束時間）
DAY_LAST = "13:45"    # 日盤最後一根（結束時間）
FREQS = [1, 5, 15]    # 分鐘

# ---------------------------------------------------------------- 交易與成本（小台 MTX）
POINT_VALUE = 50          # 小台每點 50 元
FEE_PER_SIDE = 30.0       # 每口每邊手續費（假設）
TAX_RATE = 0.00002        # 期交稅 = 合約價值 × 0.002%（每邊）
SLIP_POINTS = 1.0         # 每邊滑價 1 點
MARGIN_RATE = 0.135       # 原始保證金 ≈ 合約價值 × 13.5%（假設；實際以期交所公告金額為準）
CAPITAL = 1_000_000
RISK_PCT = 0.01
DAYS_PER_YEAR = 245


def _read(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.set_index("datetime").sort_index()


def day_session(df):
    """只留日盤 08:46–13:45（結束時間），並加上交易日欄位。"""
    t = df.index.strftime("%H:%M")
    out = df[(t >= DAY_FIRST) & (t <= DAY_LAST)].copy()
    # 少數 K 棒收盤落在高低區間外（研究期 2 根，都是結算日 13:30），把高低點擴到包含開收盤
    out["high"] = out[["open", "high", "close"]].max(axis=1)
    out["low"] = out[["open", "low", "close"]].min(axis=1)
    out["day"] = out.index.normalize()
    return out


def load_research():
    """研究期 1 分 K 日盤。讀進來的第一步就切掉 2026-08-01 以後（split_data.py 已先切過一次）。"""
    df = _read(RESEARCH_CSV)
    df = df[df.index < HOLDOUT_START]
    assert df.index.max() < HOLDOUT_START
    return day_session(df)


def load_holdout_period(allow=False):
    """holdout 期間的資料。只有 holdout.py 帶 --holdout 旗標時才會呼叫。"""
    if not allow:
        raise PermissionError("holdout 資料只能由 stages_intraday/holdout.py --holdout 讀取")
    return day_session(pd.concat([_read(RESEARCH_CSV), _read(HOLDOUT_CSV)]))


def resample(m1, minutes):
    """由 1 分 K 組成 N 分 K（結束時間標記，每天從 08:45 起算，不跨日）。"""
    if minutes == 1:
        return m1.copy()
    day_open = m1["day"] + pd.Timedelta(hours=8, minutes=45)
    k = ((m1.index - day_open) / pd.Timedelta(minutes=1)).astype(int)  # 1..300
    bucket = day_open + pd.to_timedelta(np.ceil(k / minutes) * minutes, unit="min")
    g = m1.groupby(bucket.values)
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum(),
                        "day": g["day"].first(), "n_1min": g["open"].size()})
    out.index.name = "datetime"
    return out


def add_session_cols(df):
    """每根 K 棒在當天的序號、是否最後一根。"""
    df = df.copy()
    df["bar_in_day"] = df.groupby("day").cumcount()
    df["is_last"] = df["day"].ne(df["day"].shift(-1))
    df["is_first"] = df["day"].ne(df["day"].shift(1))
    return df


def load_bars(minutes):
    return add_session_cols(resample(load_research(), minutes))


def daily_sharpe(daily_ret):
    r = pd.Series(daily_ret).dropna()
    return float(r.mean() / r.std() * np.sqrt(DAYS_PER_YEAR)) if r.std() > 0 else 0.0
