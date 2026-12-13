# 0050 機器學習交易研究與期末報告

本分支保留 0050 特徵篩選與第 1–6 輪完整實驗。期末主模型採第 5a 輪 Ridge，最後 holdout 依凍結規格單次執行；報告、簡報與重現方式見下方「期末報告版本」。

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

## 期末報告版本（etf0050-final-report）

主候選為第 5a 輪 Ridge。`setup.yaml` 是 YAML 1.2 相容的 JSON 設定，
`reports/final/frozen.json` 與 `model.pkl` 保存讀取最後測試前已固定的規格及模型。
本地分支由 `etf0050-features` 的 f777700 建立，凍結模型的 commit 為 bdb0584。

### 資料與模型流程

從 repo 根目錄使用 Python 3.14 環境；`requirements-final.lock.txt` 記錄此版的確切套件版本，`reports/final/runtime_versions.json` 記錄執行環境：

```bash
# 原有開發資料，均只下載至 2021-12-31
python data/fetch_features.py
python data/fetch_intraday.py fetch
python data/fetch_intraday.py build
python stages/s01_features.py
# 將該次開發 panel 保留為獨立快照
cp data/processed/panel.parquet data/processed/development_panel.parquet
# 全新研究線才可執行 prepare；本版 frozen.json 已存在，程式會拒絕覆寫
python stages/final_5a.py prepare
# 凍結與保存版本之後，下載最後期間原始資料，可中斷接續
python stages/final_5a.py fetch
# 每個凍結版本只允許一次 evaluate，exclusive marker 防止不小心重跑
python stages/final_5a.py evaluate
```

已完成的版本請保留 `EVALUATION_STARTED.json` 與 `COMPLETED.json`，不要刪除 marker
來假裝重新封存。同一最後期間的成本掃描與統計區間，使用固定模型及固定參數，
是同次執行中的診斷，沒有用來再次挑模型。

最後期間資料建在此獨立 worktree 的 `data/raw`，不會修改其他 worktree 的 raw 檔。
原始資料不進 Git。保留同次下載的原始快照與 SHA256 清單，因供應商可能修正資料。
完整原始檔很大，不包含在成果壓縮檔。

### 只重建圖表與報告，不重跑最後模型

使用 `daily_returns.csv`、`predictions.parquet`、`headline.csv`、`cost_sweep.csv`、
`dsr.csv` 與本地 `data/processed/final_panel.parquet`：

```bash
python -m unittest discover -s tests -v
python stages/rebuild_final_headline.py --output reports/final/headline_rebuilt.csv
python docs/build_final_report.py
python docs/build_final_slides.py
```

報告 builder 需要 `reportlab`、`pypdf`、`matplotlib`，使用本地
`.build/deps` 與 macOS 的 Arial Unicode 字型。其他作業系統請替換為涵蓋繁體中文的字型。
簡報採本地可編輯 OOXML，因 Spaces 簡報服務回傳 artifact_preparation_failed；
圖表內含原生圖表與資料工作簿，另附同內容 PDF 與 10 分鐘講稿。

`reports/final/headline.csv` 為總表數字來源；`all_round_results.csv` 是 216 列完整策略結果，
含兩種選參目標與參數高原／單點最佳；`historical_trial_ledger.csv` 有 6,480 筆歷史策略層試驗。
各模型 IC、係數與初始篩選明細保留於原 `reports` 檔案，結果壓縮包也包含這些表。

### Holdout 與研究限制

依研究者聲明，建立此 branch 後未查看 main 的結果，2022–2026 保留為本線最後 holdout。
5a 先凍結，再下載與單次評估；助手撰稿時於凍結後查讀另一研究歷史，未據此調參。
main 的研究成果不列為研究者的期中成果。段內 holdout 已參與後續設計與特徵篩選，
仍屬探索性結果。詳見 `reports/final/evidence_scope.md`。

### 第二輪補充比較

使用者在看到5a最後結果後追加第二輪C-only。維持原定2014–2021的75/25訓練／選參切分，
標準化與門檻只用訓練，主目標扣成本Sharpe高原，選參後不重訓。
`reports/supplement_r2/frozen.json` 與1079748保存設定與模型；288組新增試驗使本線合計6,864組。
其2022–2026結果屬事後追加的探索比較。一次預測與逐日回測結果保存在該目錄；
係數報表的Pipeline介面修正僅讀保存結果完成，沒有重跑預測或回測。

```bash
# 新的補充版本才可prepare/evaluate；既有結果會由marker阻擋覆寫
python stages/supplement_r2.py prepare
python stages/supplement_r2.py fetch
python stages/supplement_r2.py evaluate
```
