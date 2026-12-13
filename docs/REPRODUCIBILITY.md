# 重現、核對與資料流程

## 1. 新 clone：只用已保存證據核對結果

已提交的檔案足以核對總表與重建文件，不需要原始 API 快取，也不需要重新訓練或執行 holdout。

```bash
git clone https://github.com/Pin177/ml4t-tw-midterm.git
cd ml4t-tw-midterm
# PR 合併前切到 etf0050-final-report；合併後 main 即為這個版本
git switch etf0050-final-report
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-final.lock.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/check_final_outputs.py
.venv/bin/python stages/rebuild_final_headline.py --output /tmp/0050-headline-rebuilt.csv
```

鎖定版本記錄原執行環境，不代表每個作業系統都有相同 wheel。macOS 的 LightGBM 需要 OpenMP；本研究原環境以 Homebrew 安裝 `libomp`。其他平台依自身套件環境處理。只有歷史 LightGBM 輪次會使用該模型；主模型與第二輪都是 Ridge。

### 核對來源

| 證據 | 用途 |
| --- | --- |
| `reports/final/frozen.json`、`setup.yaml` | 主模型與規格，含精確切分、門檻、成本與統計算法 |
| `reports/final/model.pkl` | 已凍結模型，SHA256 見 frozen.json |
| `reports/final/input_panel.parquet` | 版本化的報告特徵／標籤快照；優先於本地工作檔 |
| `reports/final/predictions.parquet` | 一次評估保存的預測 |
| `reports/final/daily_returns.csv`、`trades.csv` | 逐日報酬、交易與訊號動作 |
| `reports/final/cost_sweep.csv`、`dsr.csv` | 固定參數成本掃描與原主測試搜尋校正 |
| `reports/supplement_r2/` | 第二輪凍結、預測、損益、比較、6,864 次搜尋感度 |

`rebuild_final_headline.py` 用保存的逐日報酬、交易、預測、特徵快照及成本掃描重建總表。它不讀取 pickle，不呼叫模型預測、不重新選參。輸出預設為 `headline_rebuilt.csv`，原始 `headline.csv` 保留。

`tests/check_final_outputs.py` 會核對驗證成績與凍結記錄一致、逐日報酬能還原總報酬、相同固定交易下增加成本不提高總報酬、IC 標籤不跨期間，以及原主測試策略試驗數為 6,576。

## 2. 重建 PDF、簡報與講稿

```bash
.venv/bin/python docs/build_final_report.py
.venv/bin/python docs/build_final_slides.py
```

- 輸出位於 `output/pdf/`、`output/slides/`，不覆寫 `deliverables/` 裡已審閱的交件檔案。
- 報告正文 14 頁、附錄 15 頁；簡報共 12 張，包含逐張講稿。
- 文件使用 macOS 的 `/System/Library/Fonts/Supplemental/Arial Unicode.ttf`。其他系統須在兩個 builder 替換為涵蓋繁體中文、可嵌入的字型，並重新檢查排版。
- `matplotlib`、`reportlab`、`pypdf` 等依賴列在 requirements。`.build/deps` 是原作者的可選本地套件路徑；正常安裝套件後不需該目錄。
- PowerPoint 內保留可編輯文字、表格、原生圖表與嵌入資料工作簿。另附投影 PDF；檔案結構及字型檢查與 PDF 視覺檢查不等同在每種 Office 版本實測。

目前報告包含第二輪補充結果，但它的追加性質與主測試分開標示。重新排版不會讓已經看過的資料恢復為新 holdout。

## 3. 原始資料與早期實驗

原始快取保存在 `data/raw/finmind/`、`data/raw/twse_intraday/`，不進 Git。已提交的 SHA256 清單可核對原作者快照；API 的後續修正可能導致重新下載不再完全相同。

若要重建 2021 年以前的開發資料：

```bash
.venv/bin/python data/fetch_features.py
.venv/bin/python data/fetch_intraday.py fetch
.venv/bin/python data/fetch_intraday.py build
.venv/bin/python stages/s01_features.py
cp data/processed/panel.parquet data/processed/development_panel.parquet
.venv/bin/python stages/s02_screen.py
(cd stages && ../.venv/bin/python s03_reference.py)
```

`fetch_features.py` 固定下載至 2021-12-31。證交所盤中資料是逐日請求，可能需數小時，並可能遇到暫時重新導向；腳本使用本地快取接續。實際 API 配額、可用性與資料格式依供應者狀態而定。

歷史三視窗程式：

```bash
# 僅重建選參期，避免覆寫保存的段內測試結果
.venv/bin/python stages/s04_windows.py --variant r5_ridge --until test
```

可選版本為 `stack`、`c_only`、`r3_stack`、`r3_c_only`、`r4_enet`、`r5_ridge`、`r5_lgbm`、`r6_ridge`、`r6_lgbm`。歷史 `--until holdout` 指各窗的段內測試，不是 2022–2026 的最終測試；仍應在獨立重現目錄執行，以免覆寫既有證據。

## 4. 已完成的最後測試不能從頭重跑

`stages/final_5a.py`、`stages/supplement_r2.py` 的 `prepare / fetch / evaluate` 是原始實驗流程，不是新 clone 的 quick start。

- `prepare` 在 frozen.json 已存在時拒絕覆寫模型。
- 最後評估使用 exclusive `EVALUATION_STARTED.json` 防止意外重跑。
- `COMPLETED.json` 保存完成記錄。不得刪除 marker 後宣稱這是新的未見資料測試。
- 第二輪曾在保存一次預測與損益後，因 Pipeline 的係數輸出介面失敗；後續 `finalize` 僅讀保存結果完成報表，沒有再次預測或回測。

研究擴充應建立新版本與新證據邊界，完整記錄是重現、修錯或新的探索。已發布結果保留。

## 5. 分割還原單獨匯出

有本地原始 FinMind 價格與除息資料時：

```bash
.venv/bin/python stages/export_0050_adjusted.py \
  --raw-dir data/raw/finmind \
  --end 2026-11-30 \
  --output data/processed/0050_adjusted.parquet
```

匯出同時保留原始 OHLC、調整因子與還原 OHLC。輸入必須為未還原價，除息表不能重複包含分割事件。純報告核對使用已提交的特徵快照即可，不需要執行這一步。
