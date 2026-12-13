# main 的整體置換範圍

此 PR 的目的，是讓合併後 `main` 的目前檔案內容完整切換為 0050 期末專案，而非把新檔案疊到舊版個股研究旁邊。

## 合併後保留

- 0050 初始特徵規格、第 1–6 輪程式與所有結果。
- 5a 主模型的凍結設定、單次最後評估與統計診斷。
- 使用者追加的第二輪比較及其事後探索標示。
- 版本化報告、簡報、講稿、專案說明、重現指南與報告輸入快照。
- 原始快取維持不進 Git；保留資料 SHA256 與執行記錄。

## 從目前 main 移除

舊版個股月頻研究的 `run_all.py`、`run_log.csv`、notebooks、原始個股建模／模擬腳本、`docs/build_proposal.py`、舊版績效報表與圖表，以及已追蹤的法人資料 parquet。相同名稱的 README、setup、requirements、特徵相關表等以本專案版本取代。

舊內容保留在 Git 歷史，沒有重寫遠端 main 的歷史。其他分支及 Claude 的 worktree 不在此 PR 的置換範圍。

## 為什麼需要整體置換合併

遠端 `main` 在分支分出後，另有更新舊版 `docs/build_proposal.py` 的提交；0050 專案已刪除該檔案。為符合研究者要求，PR 分支會以 `ours` merge strategy 記錄最新 main 為祖先，但完整保留此 0050 專案的檔案樹。這是事先決定的整體置換，並非逐檔混入舊研究的修改。

## 合併前驗證

在 PR 分支更新到最新 main 後，須確認：

1. `origin/main` 已是 PR head 的祖先，沒有未處理的分歧或衝突。
2. 合併預覽產生的 tree 與 PR head 的 tree 相同。
3. 舊 main 才有的檔案，全部出現在 PR 的刪除清單。
4. 新 clone 不依賴作者的 raw 快取，即可跑統計檢查與重建總表。
5. 只推送 PR 分支；本次不直接合併或 force-push main。

可用下列指令核對實際 PR head：

```bash
git fetch origin
git merge-base --is-ancestor origin/main HEAD
git diff --name-status origin/main HEAD
git merge-tree --write-tree origin/main HEAD
git rev-parse HEAD^{tree}
```

最後兩個指令輸出的 tree ID 應相同。若 main 在驗證後又新增提交，必須先重新處理與檢查，再合併 PR。
