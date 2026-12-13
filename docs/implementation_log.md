# 實作紀錄

> 依時間記錄實作過程。規則見 `docs/methodology.md`。

## 2026-12-12

### 步驟 1：開新 branch（研究者決定）

- `etf0050-supertrend` 從 `etf0050-features` 分出，刪除前一階段的報告、模型程式、規格書與實作紀錄（保留在 `etf0050-features`）。

### 步驟 2：Baseline 回測（methodology 第 5 節）

- `stages/backtest.py`：共用引擎（整張交易、固定風險張數、成本、漲跌停、除息現金）。
- `stages/s10_supertrend_baseline.py`：Supertrend(10, 3)，輸出 `reports/baseline/`（summary、trades、daily、yearly）。
- 手算檢查第一筆（2004-02-16）：開盤 49.46 + 2 檔 = 49.48；停損 47.29；每股風險約 2.395 元；1% 風險 10,000 元 → 4 張，與程式一致。

### 步驟 3：修正 baseline 報表

- 上一個 commit 的 `reports/baseline/` 是用 `--risk 0.02` 檢查時留下的輸出，不是文件寫的預設 1%。已用 1% 重新產生；數字和第一次 1% 的執行完全相同。

### 步驟 4：Stage 2 濾網（methodology 第 6 節）

- `stages/indicators.py`：ADX、AMA、RSI、台積電還原價。`stages/regime.py`：直接取自 `03_市場狀態regime實作規格.md` 第 9 節，未修改。
- 新下載 `div_2330`（FinMind `TaiwanStockDividendResult`，2004–2021，26 筆），用於台積電還原。安裝 `hmmlearn`。
- `stages/backtest.py` 加入 `segment`：同一段多頭只嘗試進場一次。改完重跑 baseline，結果與之前完全相同。
- `stages/test_regime.py`：規則版與 HMM 版 `assert_causal` 都通過；全樣本中位數版本有被抓到。
- `stages/s20_filters.py --until test`：只跑到最佳化，確認可執行後 commit（`465e901`），再 `--until val` 一次跑完驗證期。
- HMM 走動估計約 5 分鐘，結果快取在 `data/processed/hmm_regime.parquet`。
- 結果：`reports/stage2/summary.md`。試驗數 330 組。

## 2026-12-13

### 步驟 5：Stage 2 第 2 輪（methodology 6b，研究者決定）

- 研究者確認：進出場只看 Supertrend，不另設停損出場；停損點只用來算張數（和原本程式相同，只是把文件寫清楚）。
- `stages/s21_meta.py`：5 個濾網全部改成 meta-labeling，只在翻多當天判斷、不補進場；固定機率門檻 {0.30, 0.35, 0.40, 0.45}。沿用 `s20_filters.py` 的資料、標籤、回測與參數高原。
- 先 `--until test`，commit（`6fcc281`）後再 `--until val`。
- 結果：`reports/stage2_r2/summary.md`。試驗數 480 組，Stage 2 累計 810 組。
- 研究者決定：第 2 輪不採用（2026-12-13），結果只留存紀錄。

### 步驟 6：Stage 3 多因子濾網研究框架（methodology 第 7 節）

- 研究者決定：只做多、只用 0050 日線事件、擴展視窗 3 個 fold、新增 4 個 Supertrend 狀態因子、做 RuleFit。
- 安裝 `matplotlib`、`imodels`（RuleFit，需要 `six`）。
- `stages/s30_events.py`：事件資料集 88 筆（87 筆已出場），含反事實淨報酬、R、MFE／MAE、whipsaw 標籤。每股損益與 Stage 2 的標籤完全一致（差 0），停損、出場價與 baseline 交易一致。
- `stages/s31_factors.py`：各 fold 開發期內的因子研究。
- `stages/s32_models.py`：M0–M7，內層逐年驗證選參數與門檻，外層 3 個 fold 用完整回測評估；隨機拒絕對照、成本加倍、block bootstrap、ablation。
- `stages/s33_report.py`：圖表與 `reports/stage3/summary.md`。

### 步驟 7：診斷與 Stage 4 跨股票事件（methodology 第 8 節）

- `stages/s40_diagnosis.py`：量化 Stage 3 學不起來的原因（樣本數、報酬集中、成本、檢定力）。
- `data/fetch_universe.py`：證交所 MI_INDEX（2004-02-11 起）選每年股票池（前一年成交值前 30 大），聯集 143 檔；FinMind 下載日線與除權息。減資資料因 FinMind 免費額度用完只取得 7 檔；研究者決定：有減資紀錄或入選期間有無法解釋跳動的股票整檔排除（16 檔），剩 128 檔、1,656 筆事件。
- 研究者提供 `trading_data.zip`（2007-04 ~ 2026-10，未還原 OHLCV）：`data/organize_trading_data.py` 切成 research（≤ 2021）與 holdout（2022 起）；0050、2330、TAIEX 與 FinMind 逐日相同。這一輪沒有用到它的內容（價格與 FinMind 相同，缺減資資訊）。
- `stages/s41_pool_events.py`、`s42_pooled.py`、`s43_report.py`：結果 `reports/stage4/summary.md`。試驗數 6,894 組。

### 步驟 8：新增 feature（v2）與月相（v3）（methodology 8.3、8.4）

- v2：新增 23 個 feature（趨勢品質、突破位置、波動、量能、Supertrend 歷史、訊號 K 棒、市場寬度等），共 42 個；原 19 個數值逐筆核對不變。市場寬度用研究者提供的 trading_data（只讀 research/ ≤ 2021）。
- v3：v2 ＋ 月相 3 個（`moon_sin`、`moon_cos`、`moon_full_window`），用已知滿月／新月日期驗證。
- `stages/s44_feature_ic.py`：單一 feature 的 Spearman（各 fold 開發期、月份群集 CI、測試期對照）。
- 結果：`reports/stage4_v2/`、`reports/stage4_v3/`。同一套驗證規則，試驗數各 6,894 組。

## 2026-12-13（branch `tx-intraday-supertrend`）

### 步驟 9：台指期日內 Supertrend（methodology 第 10 節）

- 從 `etf0050-supertrend`（`f679e94`）開新 branch `tx-intraday-supertrend`。研究者提供 TX00 1 分 K（2025-12-12 ～ 2026-12-11），複製到 `data/raw/tx_intraday/`（不進 git）。
- 確認時間戳記是 K 棒結束時間：日盤第一根 08:46、最後一根 13:45；結算日 13:30 收盤（285 根）。
- `stages_intraday/split_data.py`：以每行開頭的日期字串切成 research（171,419 行，含夜盤）與 holdout（102,001 行）兩個檔，不解析 holdout 內容。研究期日盤 150 天、44,880 根 1 分 K。2 根結算日 13:30 的 K 棒收盤在高低區間外，讀檔時修正。
- `common.py`（資料讀取、常數、N 分 K 組成）、`engine.py`（小台整數口、固定風險、保證金上限、收盤強制平倉）、`s10_baseline.py`。手算第一筆（2025-12-15 09:14 翻多）：成交 27,859 + 1 = 27,860，停損 27,777.1，每口風險約 4,310 元，1% = 10,000 元 → 2 口，與程式一致。
- `features.py`、`s30_events.py`：事件資料集（1／5／15 分 K 各 620／112／43 筆翻多）。引擎實際交易與事件資料逐筆核對（出場時點、原因、每口損益）完全一致。`--causality`：截斷 50%／75%／90% 重算，所有 feature（含 HMM）、Supertrend 線與翻多旗標都不變。
- HMM 在 1 分 K 約 80 秒，快取在 `data/processed/tx_intraday/`。
- `stages/` 有同名模組（`s20_filters`、`s30_events`），`common.py` 把 `stages/` 加在 `sys.path` 最後，避免蓋掉本目錄的模組。
- `wf.py`、`s20_filters.py`（Stage 2，只跑 1 分 K）、`s32_models.py`（Stage 3）、`s40_report.py`（圖表與 `tables.md`）。
- `holdout.py`：需 `--holdout` 才執行，**未執行**。
- 結果：`reports/intraday/summary.md`（人工撰寫）、`reports/intraday/tables.md`（自動產生）。Stage 2 試驗數 456 組、Stage 3 試驗數 10,110 組。因果性檢查截斷前後差異全部為 0（另以刻意前視欄位確認檢查會抓到）。
- 第一次因果性表格因 `0 × inf = NaN` 顯示成 NaN（assert 仍通過），修正 `features.causality_check` 後重跑。

### 步驟 10：每日重置指標模式（methodology 10.11，研究者要求「改成每天開盤重新計算指標，5 分 K 再跑一次」）

- `s10_baseline.add_supertrend(bars, mode)`、`features.base_features(..., mode)`、`features.hmm_features_daily`：`mode="daily"` 逐日計算 Supertrend、ADX、AMA、RSI、regime（視窗縮成 12／24 根）；HMM 觀測值只用當天、filtered 遞迴每天重置、參數每 5 天用過去交易日重估。當天最後一根的翻多不帶到隔天。
- 各腳本加 `--mode daily`（`s30_events.py --daily`），輸出另放 `*_daily`／`baseline_daily_reset/`。用 concat 模式重跑 baseline 與事件，結果與上一個 commit 完全相同（`summary.csv` 只多了 `flips_up_last_bar_dropped`、`zero_contract_share` 兩列）。
- 實測暖機：Supertrend 第 10 根有狀態、第 11 根起可翻轉（實際最早第 12 根）；±DI 第 15 根、ADX(14) 第 28 根、AMA 斜率第 22 根、RSI 第 15 根、RSI 均線第 23 根、regime 第 24 根、HMM 第 12 根。
- 因果性檢查（5、1 分 K 每日重置）：差異全部為 0。
- 5 分 K 每日重置：研究期 39 次翻多、10 筆交易；Stage 2 沒有組合達到最少交易數（456 組試驗，全部不交易），Stage 3 每個 fold 訓練事件都少於 30 筆，沒有選出模型（試驗 0）。
- `s20_filters.py`：沒有任何組合可選時 `info` 為 None 會出錯，改成空 dict（不影響之前的結果）。
- 1 分 K 每日重置的 Stage 2（456 組）、Stage 3（10,110 組）也一併跑完。結果：`reports/intraday/summary.md` 第 6 節。
