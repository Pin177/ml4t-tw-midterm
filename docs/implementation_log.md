# 實作紀錄

> 依時間記錄實作過程。規則見 `docs/methodology.md`。

## 2026-12-12

### 步驟 1：開新 branch（研究者決定）

- `etf0050-supertrend` 從 `etf0050-features` 分出，刪除前一階段的報告、模型程式、規格書與實作紀錄（保留在 `etf0050-features`）。

### 步驟 2：Baseline 回測（methodology 第 5 節）

- `stages/backtest.py`：共用引擎（整張交易、固定風險張數、成本、漲跌停、除息現金）。
- `stages/s10_supertrend_baseline.py`：Supertrend(10, 3)，輸出 `reports/baseline/`（summary、trades、daily、yearly）。
- 手算檢查第一筆（2004-02-16）：開盤 49.46 + 2 檔 = 49.48；停損 47.29；每股風險約 2.395 元；1% 風險 10,000 元 → 4 張，與程式一致。
