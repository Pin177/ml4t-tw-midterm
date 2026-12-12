# 0050 Supertrend 策略

以 Supertrend 為主訊號交易 0050（日線，只做多或空手），再研究信心模型過濾或調整進場。目前在設計階段，規則見 [docs/methodology.md](docs/methodology.md)。

前一階段的 feature 篩選與模型研究保留在 branch `etf0050-features`。

## 樣本切分

| 區間 | 用途 |
| --- | --- |
| 2004-01 ~ 2021-12 | 研究與建模 |
| 2022-01 ~ 2026-11 | 最終 holdout，只跑一次，研究階段完全不下載 |

## 執行

Python 3.14，從 repo 根目錄：

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python data/fetch_features.py   # 下載原始資料到 data/raw/finmind/
(cd stages && ../.venv/bin/python s10_supertrend_baseline.py)  # baseline → reports/baseline/
```

## 資料

全部來自 [FinMind](https://finmindtrade.com/) 公開 API，轉載證交所、期交所、公開資訊觀測站和臺灣銀行的資料，不是官方來源。原始資料不放進 git。
