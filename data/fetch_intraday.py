"""下載證交所加權指數盤中資料（MI_5MINS_INDEX），組成小時 K 線（規格書 Feature 11）。

- 每個交易日一個請求，原始回應壓縮存到 data/raw/twse_intraday/YYYYMMDD.json.gz，重跑會跳過已存在的日期。
- 交易日取自 data/raw/finmind/px_taiex.parquet，只抓 2005-01-01 ~ 2021-12-31，不會抓到 holdout。
- 每次請求間隔 3 秒，避免被證交所封鎖。

用法：
    python data/fetch_intraday.py fetch   # 下載（約 3.5 小時，可中斷、可接續）
    python data/fetch_intraday.py build   # 組成小時線 → data/processed/taiex_hourly.parquet
"""
import gzip
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw" / "twse_intraday"
OUT = BASE / "processed" / "taiex_hourly.parquet"
URL = "https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_INDEX?date={}&response=json"
START, SCREEN_END = "2005-01-01", "2021-12-31"
DELAY = 3.0


def trading_days():
    d = pd.read_parquet(BASE / "raw" / "finmind" / "px_taiex.parquet", columns=["date"])
    d = pd.to_datetime(d["date"])
    return sorted(d[(d >= START) & (d <= SCREEN_END)])


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    days = trading_days()
    todo = [d for d in days if not (RAW / f"{d:%Y%m%d}.json.gz").exists()]
    print(f"共 {len(days)} 天，待下載 {len(todo)} 天", flush=True)
    for i, d in enumerate(todo):
        assert d <= pd.Timestamp(SCREEN_END)
        for attempt in range(5):
            try:
                req = urllib.request.Request(URL.format(f"{d:%Y%m%d}"), headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    body = r.read()
                j = json.loads(body)
                if j.get("stat") != "OK" or not j.get("data"):
                    raise RuntimeError(j.get("stat"))
                (RAW / f"{d:%Y%m%d}.json.gz").write_bytes(gzip.compress(body))
                break
            except Exception as e:
                wait = 30 * (attempt + 1)
                print(f"  {d:%Y-%m-%d}: {e}；{wait}s 後重試", flush=True)
                time.sleep(wait)
        else:
            print(f"  {d:%Y-%m-%d}: 放棄", flush=True)
        time.sleep(DELAY)
        if i % 100 == 0:
            print(f"  {i}/{len(todo)} {d:%Y-%m-%d}", flush=True)


def hour_bin(t):
    h = int(t[:2])
    return min(h, 13)  # 13:00–13:30 為最後半根


def build():
    rows = []
    for f in sorted(RAW.glob("*.json.gz")):
        j = json.loads(gzip.decompress(f.read_bytes()))
        day = pd.Timestamp(f.name[:8])
        last = {}
        for r in j["data"]:
            t, v = r[0], r[1].replace(",", "")
            if t < "09:00" or t > "13:30:59":
                continue
            last[hour_bin(t)] = float(v)  # 時段內最後一筆 = 收盤值
        for h, v in sorted(last.items()):
            rows.append({"date": day, "hour": h, "close": v})
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"{df['date'].nunique()} 天，{len(df)} 根小時線；每天根數：{df.groupby('date').size().value_counts().to_dict()}")


if __name__ == "__main__":
    {"fetch": fetch, "build": build}[sys.argv[1]]()
