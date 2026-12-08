# 0050 特徵篩選

用台指選擇權、台指期、台積電基本面、匯率和波動率等 feature，預測 0050 的報酬與波動。目前在第一階段：逐一檢驗每個 feature 有沒有預測力，還沒有建立策略。

規格、假說和判斷標準都寫在 [docs/feature_spec.md](docs/feature_spec.md)，在跑任何測試之前已經 commit 鎖定。

## 樣本切分

| 區間 | 用途 |
| --- | --- |
| 2004-01 ~ 2021-12 | feature 篩選與建模 |
| 2022-01 ~ 2026-11 | holdout，最後只跑一次，篩選階段完全不下載 |

## 執行

Python 3.14，從 repo 根目錄：

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python data/fetch_features.py   # 下載原始資料到 data/raw/finmind/，約 15 分鐘
.venv/bin/python stages/s01_features.py   # 計算特徵與目標 → data/processed/panel.parquet
.venv/bin/python stages/s02_screen.py     # v1 篩選檢定 → reports/feature_screen.*
(cd stages && ../.venv/bin/python s03_reference.py)  # v2 參考表 → reports/feature_reference.csv
.venv/bin/python stages/s04_windows.py --until holdout   # 三視窗驗證（預設第 2 輪）→ reports/windows/
```

## 資料

全部來自 [FinMind](https://finmindtrade.com/) 公開 API（未使用 token），它轉載證交所、期交所、公開資訊觀測站和台灣銀行的資料，不是官方來源。原始資料不放進 git。

| 資料 | 起始 |
| --- | --- |
| 0050、台積電、加權指數日線，0050 除息 | 2004 |
| 台積電月營收 | 2002 |
| 台積電季報（IFRS） | 2012 Q1 |
| 台銀美元即期匯率 | 2006 |
| 台指期、台指選擇權各履約價日行情 | 2004 |

## 檔案

| 路徑 | 用途 |
| --- | --- |
| `docs/methodology.md` | 整體機制、時間軸與注意事項 |
| `docs/feature_spec.md` | 特徵規格書（v2，鎖定） |
| `data/fetch_features.py` | 下載原始資料，結束日寫死在 2021-12-31 |
| `stages/s01_features.py` | 依規格書的時間軸計算特徵與目標 |
| `stages/s02_screen.py` | IC、區塊 bootstrap、前後半段、placebo、Bonferroni |
| `reports/` | 篩選結果 |

```bash
.venv/bin/python stages/s05_dashboard.py   # 進出場 dashboard → reports/dashboard/index.html
```
