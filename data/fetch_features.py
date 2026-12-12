"""下載特徵篩選需要的原始資料（FinMind 公開 API，不用 token），存成 data/raw/finmind/*.parquet。

篩選只能用到 2021-12-31，所以這裡所有請求的結束日都固定在 SCREEN_END，不會抓到 holdout。
重跑時已存在的檔案會跳過。
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw" / "finmind"
API = "https://api.finmindtrade.com/api/v4/data"
START = "2004-01-01"
SCREEN_END = "2021-12-31"
DELAY = 2.0


def get(dataset, data_id, start, end):
    assert end <= SCREEN_END, "不可以抓 holdout 期間的資料"
    q = urllib.parse.urlencode({"dataset": dataset, "data_id": data_id, "start_date": start, "end_date": end})
    for attempt in range(5):
        try:
            req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as r:
                j = json.load(r)
            if j.get("status") != 200:
                raise RuntimeError(j.get("msg"))
            time.sleep(DELAY)
            return pd.DataFrame(j["data"])
        except Exception as e:  # 網路錯誤或額度用完：等一下再試
            wait = 60 * (attempt + 1)
            print(f"  {dataset} {data_id} {start}: {e}; {wait}s 後重試", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"下載失敗：{dataset} {data_id} {start}")


def save(name, frames):
    df = pd.concat(frames, ignore_index=True) if isinstance(frames, list) else frames
    df.to_parquet(RAW / f"{name}.parquet", index=False)
    print(f"{name}: {len(df)} 筆", flush=True)


def simple(name, dataset, data_id, start=START):
    if (RAW / f"{name}.parquet").exists():
        return
    save(name, get(dataset, data_id, start, SCREEN_END))


def chunked(name, dataset, data_id, months):
    """大資料集按 months 個月切段下載。"""
    if (RAW / f"{name}.parquet").exists():
        return
    edges = pd.date_range(START, SCREEN_END, freq=f"{months}MS")
    frames = []
    for s in edges:
        e = min(s + pd.DateOffset(months=months) - pd.Timedelta(days=1), pd.Timestamp(SCREEN_END))
        frames.append(get(dataset, data_id, s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")))
        print(f"  {name} {s:%Y-%m} ok", flush=True)
    save(name, frames)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    simple("px_0050", "TaiwanStockPrice", "0050")
    simple("px_2330", "TaiwanStockPrice", "2330")
    simple("px_taiex", "TaiwanStockPrice", "TAIEX")
    simple("div_0050", "TaiwanStockDividendResult", "0050")
    simple("div_2330", "TaiwanStockDividendResult", "2330")
    simple("rev_2330", "TaiwanStockMonthRevenue", "2330", start="2002-01-01")
    simple("bs_2330", "TaiwanStockBalanceSheet", "2330", start="2011-01-01")
    simple("usdtwd", "TaiwanExchangeRate", "USD")
    chunked("tx", "TaiwanFuturesDaily", "TX", 12)
    chunked("txo", "TaiwanOptionDaily", "TXO", 3)


if __name__ == "__main__":
    sys.exit(main())
