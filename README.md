# 0050 機器學習交易研究

ML4T 期末專案：以台指期價差、匯率與價格趨勢等資訊，研究 0050 日線的做多／空手擇時。此版本取代原本 `main` 的個股月頻研究，保留本研究第 1–6 輪的程式、規格、失敗結果與完整試驗紀錄。

主模型是事前選定的 **第 5a 輪 Ridge**。看到最後結果後，另依研究者要求追加 **第 2 輪 C-only Ridge** 比較。兩輪都只以 2021 年底以前的資料訓練與選參，補充比較的事後性質另行標示。

## 先看成果

| 檔案 | 內容 |
| --- | --- |
| [期末報告 PDF](deliverables/0050_final_report_v1.pdf) | 正文 14 頁＋附錄 15 頁，完整機制、切分、所有輪次與最後結果 |
| [簡報 PowerPoint](deliverables/0050_final_presentation_v1.pptx) | 12 張，可編輯文字、表格與原生圖表 |
| [投影用簡報 PDF](deliverables/0050_final_presentation_v1.pdf) | 同版簡報，方便直接投影 |
| [10 分鐘講稿](deliverables/speaker_notes.md) | 逐張時間安排、重點與 Q&A |
| [專案說明](docs/PROJECT.md) | 研究問題、各輪修改原因、結果與限制 |
| [重現指南](docs/REPRODUCIBILITY.md) | 新 clone 的離線核對、重建文件與原始資料流程 |
| [main 整體置換說明](docs/MAIN_REPLACEMENT.md) | PR 合併範圍與完整檔案樹驗證方式 |

報告仍是初稿，交件前須補入組員資訊、本人期中原提案與教師回饋的正式對照。

## 最後期間結果

2022-01 至 2026-11，扣手續費、ETF 證交稅與滑價，使用同樣的交易日與成交慣例：

| 策略 | 總報酬 | 年化報酬 | Sharpe | 最大回撤 |
| --- | ---: | ---: | ---: | ---: |
| **5a Ridge（事前主模型）** | **5.47%** | 1.14% | **0.157** | −32.00% |
| 第 2 輪 Ridge（事後追加） | 33.29% | 6.31% | 0.438 | −32.84% |
| 非 ML 負價差規則 | 7.84% | 1.62% | 0.222 | −12.48% |
| 0050 買進持有 | 205.69% | 26.85% | 1.068 | −33.96% |

**兩個 ML 版本均未勝過被動持有。** 5a 的訊號 IC 從驗證期 0.343 轉為最後期間 −0.113，第二輪最後 IC 約 −0.00008。完整信賴區間、成本敏感度與 DSR 見報告及 [數字來源](reports/final/headline.csv)、[第二輪比較](reports/supplement_r2/comparison.csv)。

## 固定時間切分

| 期間 | 精確日期 | 用途 |
| --- | --- | --- |
| 訓練 | 2014-01-02–2019-12-30 | 配適標準化、模型、OOF 訊號與門檻 |
| 驗證 | 2019-12-31–2021-12-30 | 選天期、門檻及參數高原 |
| 最後 holdout | 2022-01-01–2026-11-30 | 固定模型後單次評估，依實際交易日 |

這是原規格將 2014–2021 視窗的 **60:20 正規化為 75%／25%**。訓練尾端刪除跨界標籤，選參後不重訓。早期三個 8 年開發視窗的精確切點與各輪修訂見 [研究機制](docs/methodology.md)。

## 新 clone 可以先做什麼

使用 Python 3.14；鎖定版本與環境分別見 [requirements-final.lock.txt](requirements-final.lock.txt)、[runtime_versions.json](reports/final/runtime_versions.json)。

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-final.lock.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/check_final_outputs.py
.venv/bin/python stages/rebuild_final_headline.py --output /tmp/0050-headline-rebuilt.csv
```

上述核對使用 Git 內已保存的報酬、預測與 [特徵快照](reports/final/input_panel.parquet)，**不需下載原始資料，也不重新執行模型**。LightGBM 在 macOS 另需 OpenMP；若安裝遇到 `libomp` 問題，見重現指南。

```bash
# 以保存結果重建報告與簡報；目前文件字型配置以 macOS 為準
.venv/bin/python docs/build_final_report.py
.venv/bin/python docs/build_final_slides.py
```

重建檔案寫入 `output/`；已審閱的交件檔案保存在 `deliverables/`。完整資料下載、歷史實驗與文件字型需求見 [重現指南](docs/REPRODUCIBILITY.md)。

## 程式與證據位置

| 路徑 | 用途 |
| --- | --- |
| `docs/feature_spec.md` | 原始假說、特徵卡與逐版變更 |
| `docs/methodology.md` | 時間軸、交易、成本、驗證與選參機制 |
| `docs/implementation_log.md` | 每輪實作與執行紀錄 |
| `data/` | FinMind 與證交所資料下載程式；原始快取不進 Git |
| `stages/s01_features.py` | 特徵、標籤、除息與 2025 年分割還原 |
| `stages/s04_windows.py` | 第 1–6 輪模型、三視窗與參數高原 |
| `stages/final_5a.py` | 已凍結 5a 的原始準備、下載、單次評估流程 |
| `stages/supplement_r2.py` | 第二輪的追加比較與結果恢復流程 |
| `reports/windows/` | 全輪結果與 6,480 筆歷史策略層試驗 |
| `reports/final/` | 5a 凍結設定、模型、一次預測、逐日損益與診斷 |
| `reports/supplement_r2/` | 第二輪凍結設定、結果與追加搜尋校正 |
| `deliverables/` | 版本化的報告、簡報與講稿 |

## 證據邊界

- 早期段內 holdout 已參與後續設計與第 5 輪特徵篩選，屬探索性資料。
- 最後期間在本研究線事前保留；5a 於 `bdb0584` 凍結後才下載與評估。
- 第二輪是看到 5a 結果後追加，於 `1079748` 固定設定，不能追認為事前選定的主測試。
- 歷史 6,480 組，加最終 5a 72 組及非 ML 24 組，原主測試計 6,576 組；追加第二輪 288 組後合計 6,864 組。
- 保留 `EVALUATION_STARTED.json`、`COMPLETED.json` 與原始結果；不刪除 marker 重新宣稱資料未見。

這個 PR 以 0050 專案完整取代舊 `main` 的目前檔案內容；舊版本仍保留在 Git 歷史，不變更其他研究分支或 worktree。
