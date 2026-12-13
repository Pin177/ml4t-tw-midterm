"""日內 holdout 檢驗（2026-08-01 ~ 2026-12-11）。⚠️ 研究者決定何時跑；只跑一次。

沒有 --holdout 旗標就直接結束，不讀任何 holdout 資料。
內容：baseline（1／5／15 分 K）在 holdout 期間的結果。指標用研究期＋holdout 串接的序列計算
（holdout 第一根的 Supertrend 狀態延續研究期），回測只取 holdout 期間的 K 棒。
濾網與模型的 holdout 檢驗要等研究者選定要檢驗哪些設定後再加入，這裡不預先決定。

用法：.venv/bin/python stages_intraday/holdout.py --holdout
輸出：reports/intraday/holdout/（寫入時間戳記，第二次執行會拒絕）
"""
import argparse
import json
import sys
from datetime import datetime

import pandas as pd

import common as C

OUT = C.REPORT / "holdout"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true", help="確認要執行 holdout 檢驗")
    a = ap.parse_args()
    if not a.holdout:
        print("未帶 --holdout，不執行。holdout 由研究者決定何時跑。")
        sys.exit(0)
    flag = OUT / "holdout_touched.json"
    if flag.exists():
        sys.exit(f"holdout 已經跑過：{flag.read_text()}")
    OUT.mkdir(parents=True, exist_ok=True)
    flag.write_text(json.dumps({"run_at": datetime.now().isoformat(timespec="seconds")}))

    import engine as E
    import s10_baseline as base
    from s10_supertrend_baseline import supertrend

    m1 = C.load_holdout_period(allow=True)
    rows = {}
    for mins in C.FREQS:
        bars = C.add_session_cols(C.resample(m1, mins))
        st = supertrend(bars["high"], bars["low"], bars["close"])
        bars = bars.join(st.rename(columns={"line": "st_line", "trend": "st_trend", "atr": "st_atr"}))
        prev = bars["st_trend"].shift(1)
        bars["flip_up"] = (bars["st_trend"] == 1) & (prev == -1)
        bars["flip_dn"] = (bars["st_trend"] == -1) & (prev == 1)
        h = bars[bars.index >= C.HOLDOUT_START]
        for cm in (1, 2):
            res = base.run_baseline(h, costs=E.Costs().scaled(cm))
            rows[f"{mins}min" + ("" if cm == 1 else "_cost2x")] = E.stats(res)
            if cm == 1:
                res.trades.to_csv(OUT / f"trades_{mins}min.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv")
    print(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
