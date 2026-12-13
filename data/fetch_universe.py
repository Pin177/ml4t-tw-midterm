"""跨股票樣本的股票池與價格（Stage 4）。

步驟 1（universe）：證交所 MI_INDEX 全市場日行情（2004-02-11 起才有）。每年 Y（2005–2021）的股票池 = 第 Y−1 年 4 個抽樣日（2、5、8、11 月中）
  成交金額合計前 30 大的普通股（4 碼數字、不含 00 開頭的 ETF）。只用前一年的資料，沒有前視偏誤。
步驟 2（prices）：FinMind 下載股票池聯集的日線、除權息、減資參考價、分割參考價（2003-01-01 ~ 2021-12-31）。

用法：.venv/bin/python data/fetch_universe.py universe|prices
結束日寫死 2021-12-31，不會抓到 holdout。
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import fetch_features as ff  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UNI = RAW / "universe"
END = "2021-12-31"
TOP_N = 30


def twse_day(d):
    u = f"https://www.twse.com.tw/exchangeReport/MI_INDEX?response=json&date={d:%Y%m%d}&type=ALLBUT0999"
    for attempt in range(4):
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                j = json.load(r)
            time.sleep(3)
            if j.get("stat") != "OK":
                return None
            for t in j.get("tables", []):
                if t.get("fields") and t["fields"][0] == "證券代號" and "成交金額" in t["fields"]:
                    df = pd.DataFrame(t["data"], columns=t["fields"])
                    df["成交金額"] = pd.to_numeric(df["成交金額"].str.replace(",", ""), errors="coerce")
                    return df[["證券代號", "證券名稱", "成交金額"]]
            return None
        except Exception as e:
            print(f"  {d:%Y-%m-%d}: {e}; retry", flush=True)
            time.sleep(30 * (attempt + 1))
    return None


def universe():
    UNI.mkdir(parents=True, exist_ok=True)
    rows = []
    for year in range(2004, 2021):  # 第 year 年的成交值決定第 year+1 年的股票池（證交所資料 2004-02-11 起）
        frames = []
        for month in (2, 5, 8, 11):
            for day in range(15, 25):  # 找當月 15 日起第一個交易日
                d = pd.Timestamp(year=year, month=month, day=day)
                if d.weekday() >= 5:
                    continue
                df = twse_day(d)
                if df is not None and len(df):
                    frames.append(df.assign(sample_date=d))
                    print(f"{d:%Y-%m-%d}: {len(df)} 檔", flush=True)
                    break
        v = pd.concat(frames)
        v = v[v["證券代號"].str.fullmatch(r"[1-9]\d{3}")]
        top = v.groupby(["證券代號"]).agg(name=("證券名稱", "last"), value=("成交金額", "sum")) \
            .sort_values("value", ascending=False).head(TOP_N).reset_index()
        rows.append(top.assign(universe_year=year + 1, rank=range(1, TOP_N + 1)))
    out = pd.concat(rows, ignore_index=True).rename(columns={"證券代號": "stock_id"})
    out.to_csv(UNI / "universe.csv", index=False)
    print(out.groupby("universe_year").size().to_dict(), "union", out["stock_id"].nunique())


def prices():
    u = pd.read_csv(UNI / "universe.csv", dtype={"stock_id": str})
    ids = sorted(u["stock_id"].unique())
    for i, sid in enumerate(ids):
        for name, ds in [("px", "TaiwanStockPrice"), ("div", "TaiwanStockDividendResult"),
                         ("cr", "TaiwanStockCapitalReductionReferencePrice")]:
            # 分割（面額變更）在 2021 年前很少見；殘留的異常跳動由事件剔除規則處理
            p = UNI / f"{name}_{sid}.parquet"
            if p.exists():
                continue
            for attempt in range(8):  # FinMind 每小時額度用完時，等 10 分鐘再試
                try:
                    df = ff.get(ds, sid, "2003-01-01", END)
                    break
                except RuntimeError as e:
                    print(f"  {e}；等 10 分鐘", flush=True)
                    time.sleep(600)
            else:
                raise RuntimeError(f"放棄：{ds} {sid}")
            df.to_parquet(p)
        print(f"{i + 1}/{len(ids)} {sid}", flush=True)


if __name__ == "__main__":
    {"universe": universe, "prices": prices}[sys.argv[1]]()
