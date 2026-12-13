"""把 TX00 1 分 K 原始檔切成研究期與 holdout 兩個檔（methodology 第 10 節）。

只比對每一行開頭的日期字串，不解析 holdout 的任何價格；研究程式只讀 research 檔。
用法：.venv/bin/python stages_intraday/split_data.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "tx_intraday" / "TX00_full_1min_20251213_20261213.csv"
RESEARCH = ROOT / "data" / "raw" / "tx_intraday" / "research" / "tx00_1min_research.csv"
HOLDOUT = ROOT / "data" / "raw" / "tx_intraday" / "holdout" / "tx00_1min_holdout.csv"
HOLDOUT_START = "2026-08-01"


def main():
    RESEARCH.parent.mkdir(parents=True, exist_ok=True)
    HOLDOUT.parent.mkdir(parents=True, exist_ok=True)
    n_r = n_h = 0
    with open(SRC, encoding="utf-8-sig") as f, open(RESEARCH, "w") as fr, open(HOLDOUT, "w") as fh:
        header = f.readline().strip()
        fr.write(header + "\n")
        fh.write(header + "\n")
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line[:10] < HOLDOUT_START:
                fr.write(line + "\n")
                n_r += 1
            else:
                fh.write(line + "\n")
                n_h += 1
    print(f"research rows {n_r:,}  holdout rows {n_h:,} (holdout 內容未解析)")


if __name__ == "__main__":
    main()
