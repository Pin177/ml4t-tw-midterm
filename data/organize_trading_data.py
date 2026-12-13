"""把研究者提供的 trading_data.zip 整理成研究期與 holdout 兩部分。

zip 內容（2007-04-23 ~ 2026-10-27，未還原的實際價格）：
- open / high / low / close / volume.parquet：寬表，index = 日期，欄 = 代號（上市、上櫃、ETF，共 2789 檔）
- index_daily.parquet：TAIEX（價格指數）與 TPEX 的日線與成交金額

輸出：
- data/raw/trading_data/research/  只含 2021-12-31 以前（研究程式只能讀這裡）
- data/raw/trading_data/holdout/   2022-01-01 以後，⚠️ 最終 holdout 之前不得讀取
- data/raw/trading_data/trading_data.zip  原始檔

用法：.venv/bin/python data/organize_trading_data.py <解壓後的 trading_data 資料夾>
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "data" / "raw" / "trading_data"
CUT = pd.Timestamp("2021-12-31")


def main(src):
    src = Path(src)
    (DST / "research").mkdir(parents=True, exist_ok=True)
    (DST / "holdout").mkdir(parents=True, exist_ok=True)
    for name in ["open", "high", "low", "close", "volume"]:
        d = pd.read_parquet(src / f"{name}.parquet")
        d.index = pd.to_datetime(d.index)
        d.loc[:CUT].to_parquet(DST / "research" / f"{name}.parquet")
        d.loc[CUT + pd.Timedelta(days=1):].to_parquet(DST / "holdout" / f"{name}.parquet")
        print(name, "research", d.loc[:CUT].shape, "holdout", d.loc[CUT + pd.Timedelta(days=1):].shape)
    ix = pd.read_parquet(src / "index_daily.parquet")
    ix["date"] = pd.to_datetime(ix["date"])
    ix[ix["date"] <= CUT].to_parquet(DST / "research" / "index_daily.parquet")
    ix[ix["date"] > CUT].to_parquet(DST / "holdout" / "index_daily.parquet")
    print("index_daily research", int((ix["date"] <= CUT).sum()), "holdout", int((ix["date"] > CUT).sum()))


if __name__ == "__main__":
    main(sys.argv[1])
