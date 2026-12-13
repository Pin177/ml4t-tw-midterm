"""Stage 2 第 2 輪：5 個濾網全部改成 meta-labeling，只在翻多當天判斷要不要進場（methodology 6b）。

用法（在 stages/ 底下）：
  ../.venv/bin/python s21_meta.py --until test      # 只跑到最佳化
  ../.venv/bin/python s21_meta.py --until val       # 跑完驗證期
輸出：reports/stage2_r2/
"""
import argparse
import itertools

import numpy as np
import pandas as pd

import s20_filters as s20

OUT = s20.ROOT / "reports" / "stage2_r2"
GRID = {"C": [0.01, 0.1, 1, 10], "thr": [0.30, 0.35, 0.40, 0.45]}
FEATURES = {
    "adx": ["adx_14", "di_diff_14"],
    "tsmc_rs": ["rs_5", "rs_20", "rs_60"],
    "ama_slope": ["ama_slope"],
    "regime_rule": ["rg_calm_up", "rg_volatile_up", "rg_volatile_down", "rg_calm_down"],
    "regime_hmm": ["hmm_p_high", "hmm_entropy"],
    "rsi": ["rsi", "rsi_minus_ma"],
}


def model(lab, f, cols, start, end, C):
    X, y = s20.ml_samples(lab, f, cols, start, end)
    mdl, mu, sd = s20.fit(X, y, C)
    return dict(mdl=mdl, mu=mu, sd=sd, n=len(y), pos=y.mean())


def flip_pass(f, cols, mo, thr, flip_up):
    """只在翻多當天判斷：預測勝率 ≥ 門檻才通過。"""
    out = pd.Series(False, index=f.index)
    if mo["mdl"] is None:
        return out
    X = f.loc[flip_up, cols]
    X = X[X.notna().all(axis=1)]
    p = mo["mdl"].predict_proba(((X - mo["mu"]) / mo["sd"]).to_numpy())[:, 1]
    out[X.index] = p >= thr
    return out


def run(name, ctx, until):
    m, st, seg, flip_dn, f, lab, flip_up = (ctx[k] for k in
                                            ["m", "st", "seg", "flip_dn", "f", "lab", "flip_up"])
    cols = FEATURES[name]
    trials, picks, coefs = [], [], []
    for w in s20.WINDOWS:
        tr_a, tr_b = s20.span(w["ml_train"])
        te_a, te_b = s20.span(w["ml_test"])
        rows = []
        for C in GRID["C"]:
            mo = model(lab, f, cols, tr_a, tr_b, C)
            for thr in GRID["thr"]:
                s, _ = s20.backtest(m, st, seg, flip_dn, flip_pass(f, cols, mo, thr, flip_up), te_a, te_b)
                rows.append(dict(C=C, thr=thr, n_train=mo["n"], train_win_rate=mo["pos"], **s))
        df, best = s20.plateau(pd.DataFrame(rows), GRID, s20.MIN_BUYS["ml"])
        trials.append(df.assign(filter=name, window=w["w"], stage="test"))

        def final_pass(bp, w=w):
            mo = model(lab, f, cols, tr_a, te_b, bp["C"])  # 訓練 + 測試 8 年重訓
            if mo["mdl"] is not None:
                coefs.append(dict(filter=name, window=w["w"], C=bp["C"], thr=bp["thr"],
                                  n_train=mo["n"], train_win_rate=mo["pos"],
                                  intercept=mo["mdl"].intercept_[0],
                                  **{c: v for c, v in zip(cols, mo["mdl"].coef_[0])}))
            return flip_pass(f, cols, mo, bp["thr"], flip_up)

        picks.append(s20.pick_row(name, w, best, GRID, ctx, until, final_pass))
    return trials, picks, coefs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", choices=["test", "val"], default="test")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    m, st, seg, flip_up, flip_dn, f, reg = s20.build()
    f["di_diff_14"] = f["pdi_14"] - f["mdi_14"]
    lab = s20.labels(m, seg, flip_up, flip_dn)
    ctx = dict(m=m, st=st, seg=seg, flip_up=flip_up, flip_dn=flip_dn, f=f, reg=reg, lab=lab,
               val_trades=[], val_equity={})

    trials, picks, coefs = [], [], []
    for name in FEATURES:
        t, p, cf = run(name, ctx, a.until)
        trials += t
        picks += p
        coefs += cf

    sfx = "" if a.until == "val" else "_testonly"
    pd.concat(trials, ignore_index=True).to_csv(OUT / f"trial_log{sfx}.csv", index=False)
    sel = pd.DataFrame(picks)
    if a.until == "val":
        sel = pd.concat([pd.DataFrame(s20.baseline_rows(ctx)), sel], ignore_index=True)
        comb = s20.combined(ctx)
        comb.to_csv(OUT / "combined_2012_2021.csv", index=False)
        pd.concat(ctx["val_trades"], ignore_index=True).to_csv(OUT / "val_trades.csv", index=False)
        pd.DataFrame(coefs).to_csv(OUT / "ml_coefficients.csv", index=False)
        print(comb.to_string())
    sel.to_csv(OUT / f"selected{sfx}.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    cols = ["filter", "window", "params", "plateau", "opt_sharpe", "opt_buys", "note"]
    cols += [c for c in ["val_total_return", "val_sharpe", "val_max_drawdown", "val_buys",
                         "val_win_rate", "val_avg_R"] if c in sel]
    print(sel[[c for c in cols if c in sel]].to_string())


if __name__ == "__main__":
    main()
