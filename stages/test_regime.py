"""regime 規格書第 7 節的正確性檢查。用法（stages/ 底下）：../.venv/bin/python test_regime.py [--hmm]"""
import sys

import numpy as np
import pandas as pd

import backtest as bt
import regime as rg

BPY = bt.ANN
price = bt.load_main()["adj_close"]

build = lambda p: rg.rule_regime(p, bars_per_year=BPY)
rg.assert_causal(build, price)
print("規則版 assert_causal：通過")


def leaky(p):  # 故意用全樣本中位數
    out = rg.rule_regime(p, bars_per_year=BPY)
    out["vol_threshold"] = out["vol"].median()
    return out


try:
    rg.assert_causal(leaky, price)
    raise SystemExit("錯誤：全樣本中位數版本沒有被抓到")
except AssertionError:
    print("全樣本中位數版本：assert_causal 有抓到")

if "--hmm" in sys.argv:
    lr = np.log(price).diff()
    obs = (lr * 100).to_frame("ret").assign(vol=lr.rolling(21).std() * 100 * BPY ** 0.5).dropna()
    hb = lambda o: rg.hmm_regime(o, burnin=756, refit_every=63, holdout_start=pd.Timestamp("2022-01-01"))
    rg.assert_causal(hb, obs)
    print("HMM assert_causal：通過")
