"""比特幣分支的資料（研究期只到 2021-12-31，所有請求的結束時間都不超過這天）。

- BTC/USD 日線：Bitstamp（2012 起；2012 只當指標暖機，研究期 2013–2021）
- SPY 日線（還原收盤）：Yahoo Finance
- Binance 現貨所有 USDT 交易對的日線（含已下市；交易對清單取自 data.binance.vision），2017-08 起
- 股票池：第 Y 年 = 第 Y−1 年 USDT 成交額前 20 大（排除 BTC、穩定幣、法幣、槓桿代幣、黃金代幣）

用法（專案根目錄）：.venv/bin/python data/fetch_crypto.py [btc|spy|binance|universe|all]
輸出：data/raw/crypto/
"""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "crypto"
BIN = OUT / "binance"
END = pd.Timestamp("2021-12-31")
END_TS = int(pd.Timestamp("2021-12-31 23:59:59", tz="UTC").timestamp())
UA = {"User-Agent": "research-client"}
TOP_N = 20
EXCLUDE = {"USDC", "BUSD", "TUSD", "PAX", "USDP", "USDS", "USDSB", "DAI", "UST", "USTC", "FDUSD", "SUSD",
           "EUR", "GBP", "AUD", "BRL", "TRY", "RUB", "BIDR", "IDRT", "NGN", "UAH", "BVND", "ZAR",
           "PAXG", "BTC", "WBTC", "BTCST", "BKRW", "USDN", "AEUR", "EURI", "USD1"}


def get(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            print(f"  {url[:90]}: {e}; retry", flush=True)
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"下載失敗：{url}")


def btc():
    rows, start = [], int(pd.Timestamp("2012-01-01", tz="UTC").timestamp())
    while start <= END_TS:
        end = min(start + 999 * 86400, END_TS)
        d = json.loads(get(f"https://www.bitstamp.net/api/v2/ohlc/btcusd/?step=86400&limit=1000"
                           f"&start={start}&end={end}"))["data"]["ohlc"]
        rows += d
        start = end + 86400
        time.sleep(0.5)
    df = pd.DataFrame(rows).astype(float).drop_duplicates("timestamp")
    df["date"] = pd.to_datetime(df["timestamp"], unit="s")
    df = df[df["date"] <= END].set_index("date").sort_index()[["open", "high", "low", "close", "volume"]]
    df.to_parquet(OUT / "btc_bitstamp.parquet")
    print("btc", df.index[0].date(), df.index[-1].date(), len(df))


def spy():
    p1 = int(pd.Timestamp("2011-06-01", tz="UTC").timestamp())
    d = json.loads(get(f"https://query1.finance.yahoo.com/v8/finance/chart/SPY?period1={p1}&period2={END_TS}"
                       f"&interval=1d&events=div,split"))["chart"]["result"][0]
    df = pd.DataFrame({"close": d["indicators"]["quote"][0]["close"],
                       "adj_close": d["indicators"]["adjclose"][0]["adjclose"]},
                      index=pd.to_datetime(d["timestamp"], unit="s").normalize())
    df = df[df.index <= END].dropna()
    df.index.name = "date"
    df.to_parquet(OUT / "spy.parquet")
    print("spy", df.index[0].date(), df.index[-1].date(), len(df))


def symbols():
    out, marker = [], ""
    while True:
        x = get("https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/"
                f"&prefix=data/spot/monthly/klines/&marker={marker}").decode()
        out += re.findall(r"<Prefix>data/spot/monthly/klines/([A-Z0-9]+)/</Prefix>", x)
        m = re.search(r"<NextMarker>(.*?)</NextMarker>", x)
        if "<IsTruncated>true" not in x or not m:
            break
        marker = m.group(1)
    usdt = sorted(s for s in set(out) if s.endswith("USDT"))
    keep = [s for s in usdt if s[:-4] not in EXCLUDE and not re.search(r"(UP|DOWN|BULL|BEAR)$", s[:-4])]
    return keep + ["BTCUSDT"]


def klines(sym):
    rows, start = [], int(pd.Timestamp("2017-07-01", tz="UTC").timestamp()) * 1000
    while start <= END_TS * 1000:
        d = json.loads(get(f"https://api.binance.com/api/v3/klines?symbol={sym}&interval=1d"
                           f"&startTime={start}&endTime={END_TS * 1000}&limit=1000"))
        if not d:
            break
        rows += d
        start = d[-1][0] + 86400_000
        if len(d) < 1000:
            break
        time.sleep(0.2)
    cols = ["t", "open", "high", "low", "close", "volume", "ct", "quote_volume", "n", "tb", "tq", "x"]
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["t"], unit="ms")
    df = df.set_index("date")[["open", "high", "low", "close", "volume", "quote_volume"]].astype(float)
    return df[df.index <= END]


def binance():
    BIN.mkdir(parents=True, exist_ok=True)
    syms = symbols()
    print(len(syms), "USDT symbols", flush=True)
    for i, s in enumerate(syms):
        p = BIN / f"{s}.parquet"
        if p.exists():
            continue
        try:
            df = klines(s)
        except RuntimeError as e:  # 例如無效交易對
            print("  skip", s, e, flush=True)
            df = pd.DataFrame()
        df.to_parquet(p)
        if i % 50 == 0:
            print(f"{i}/{len(syms)} {s} {len(df)}", flush=True)
        time.sleep(0.15)


def universe():
    vol = {}
    for p in BIN.glob("*.parquet"):
        s = p.stem
        if s == "BTCUSDT":
            continue
        df = pd.read_parquet(p)
        if df.empty:
            continue
        vol[s[:-4]] = df["quote_volume"].groupby(df.index.year).sum()
    v = pd.DataFrame(vol).T
    rows = []
    for Y in range(2018, 2022):
        top = v[Y - 1].dropna().sort_values(ascending=False).head(TOP_N)
        rows += [dict(universe_year=Y, coin=c, rank=k + 1, prev_year_quote_volume=q)
                 for k, (c, q) in enumerate(top.items())]
    u = pd.DataFrame(rows)
    u.to_csv(OUT / "universe.csv", index=False)
    print(u.groupby("universe_year")["coin"].apply(lambda x: " ".join(x)).to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("btc", btc), ("spy", spy), ("binance", binance), ("universe", universe)]:
        if what in (name, "all"):
            fn()
