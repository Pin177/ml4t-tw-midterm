"""規格書 v2 6.1：單一 feature 表現，純參考，不設門檻。

每個 feature 對 x 日、y 日報酬與波動（預設 x=1、y=5）計算：
IC、95% 區塊 bootstrap CI、前後半段 IC、placebo（錯開 20 天）IC、方向是否和預期一致。
輸出 reports/feature_reference.csv。
"""
from pathlib import Path

import numpy as np
import pandas as pd

from s02_screen import block_bootstrap, spearman

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel.parquet"
OUT = ROOT / "reports" / "feature_reference.csv"
SEED = 20261203
X, Y = 1, 5

# feature → 對報酬的預期方向（+1 / -1 / 0 = 不確定）
FEATURES = {
    "call_wall_dist": 0,
    "tsmc_bm": +1,
    "tsmc_rev_accel": +1,
    "usdtwd_chg_1": -1,
    "usdtwd_chg_5": -1,
    "usdtwd_chg_20": -1,
    "usdtwd_ama_slope_1": -1,
    "usdtwd_ama_slope_5": -1,
    "usdtwd_er": 0,
    "etf0050_ama_slope_1": +1,
    "etf0050_ama_slope_5": +1,
    "etf0050_er": 0,
    "tx_basis": 0,
    "iv30": +1,
    "rv20": +1,
    "vrp": +1,
}
VOL_FEATURES = {"iv30": +1, "rv20": +1, "vrp": 0, "etf0050_er": 0, "usdtwd_er": 0}


def measure(p, feat, label, sign, rng):
    d = p[[feat, label]].dropna()
    x, y = d[feat].to_numpy(), d[label].to_numpy()
    ic = spearman(x, y)
    lo, hi = np.quantile(block_bootstrap(x, y, 20, rng), [0.025, 0.975])
    h = len(d) // 2
    pl = p[[label]].assign(f=p[feat].shift(20)).dropna()
    return {
        "feature": feat, "label": label, "start": d.index[0].date(), "n": len(d),
        "expected": {1: "+", -1: "-", 0: "不確定"}[sign],
        "ic": ic, "ci_lo": lo, "ci_hi": hi,
        "direction_matches": (np.sign(ic) == sign) if sign else None,
        "ci_excludes_0": bool(lo > 0 or hi < 0),
        "ic_first_half": spearman(x[:h], y[:h]), "ic_second_half": spearman(x[h:], y[h:]),
        "ic_placebo": spearman(pl["f"].to_numpy(), pl[label].to_numpy()),
    }


# v4（2026-12-04）新增：另外輸出，不改動 v2 參考表的數字
FEATURES_V4 = {
    "etf0050_ama_acc_1": +1, "etf0050_ama_acc_5": +1,
    "usdtwd_ama_acc_1": -1, "usdtwd_ama_acc_5": -1,
    "taiex_h_ama_slope_1": +1, "taiex_h_ama_slope_5": +1,
    "taiex_h_ama_acc_1": +1, "taiex_h_ama_acc_5": +1,
}


def main_v4():
    p = pd.read_parquet(PANEL)
    assert p.index.max() <= pd.Timestamp("2021-12-31")
    rng = np.random.default_rng(20261204)
    feats = {f: sg for f, sg in FEATURES_V4.items() if f in p.columns}
    rows = [measure(p, f, f"ret_{h}", sg, rng) for f, sg in feats.items() for h in (X, Y)]
    r = pd.DataFrame(rows)
    r.to_csv(OUT.with_name("feature_reference_v4.csv"), index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(r.drop(columns=["start"]).to_string(index=False))


def main():
    p = pd.read_parquet(PANEL)
    assert p.index.max() <= pd.Timestamp("2021-12-31")
    rng = np.random.default_rng(SEED)
    rows = [measure(p, f, f"ret_{h}", s, rng) for f, s in FEATURES.items() for h in (X, Y)]
    rows += [measure(p, f, f"vol_{h}", s, rng) for f, s in VOL_FEATURES.items() for h in (X, Y)]
    r = pd.DataFrame(rows)
    r.to_csv(OUT, index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(r.drop(columns=["start"]).to_string(index=False))


if __name__ == "__main__":
    import sys
    main_v4() if "--v4" in sys.argv else main()
