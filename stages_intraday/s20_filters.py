"""Stage 2 日內濾網：每個濾網單獨加在 baseline 上，只在翻多 K 棒決定要不要進場（methodology 10.9）。

- 規則型：ADX(n) > 門檻 且 +DI > −DI；擴展訓練期回測所有組合，以 Sharpe 參數高原挑選。
- ML：logistic（L2），feature 各濾網一組，固定機率門檻；在訓練期內做逐月擴展的內層樣本外回測，
  以內層 Sharpe 的參數高原挑選 C 與門檻，再用訓練期全部已出場事件重訓、預測測試月。
- 測試月：2026-02 ~ 2026-07，每月從空手、1,000,000 元開始，串接成 6 個月樣本外。

用法：.venv/bin/python stages_intraday/s20_filters.py [--freq 1] [--mode concat|daily]
輸出：reports/intraday/stage2/
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import common as C
import engine as E
import features as F
import s30_events as s30
import wf

warnings.filterwarnings("ignore")
OUT = C.REPORT / "stage2"
ADX_GRID = dict(n=[10, 14, 20], thr=[15, 20, 25, 30])
ML_GRID = dict(C=[0.01, 0.1, 1, 10], thr=[0.30, 0.35, 0.40, 0.45])
MIN_TRADES = dict(rule=20, ml=10)


def accept_series(ev, mask):
    return pd.Series(np.asarray(mask, bool), index=pd.DatetimeIndex(ev["signal_time"]))


def adx_accept(ev, n, thr):
    return accept_series(ev, (ev[f"adx_{n}"] > thr) & (ev[f"di_diff_{n}"] > 0))


def fit_predict(train, pred, cols, Cval):
    prep = wf.Prep().fit(train[cols])
    y = train["win"].to_numpy()
    if len(np.unique(y)) < 2:
        return np.full(len(pred), y.mean() if len(y) else 0.5)
    mdl = LogisticRegression(C=Cval, max_iter=2000).fit(prep(train[cols]), y)
    return mdl.predict_proba(prep(pred[cols]))[:, 1]


def run_rule(bars, ev, fold, log):
    a, b = wf.DATA_START, fold["test_start"]
    rows = []
    for n in ADX_GRID["n"]:
        for thr in ADX_GRID["thr"]:
            res = wf.backtest(bars, adx_accept(ev, n, thr), a, b)
            s = E.stats(res)
            rows.append(dict(n=n, thr=thr, sharpe=s["sharpe"], trades=s["trades"], total_return=s["total_return"]))
    table, best = wf.plateau(pd.DataFrame(rows), ["n", "thr"], min_n=MIN_TRADES["rule"])
    log += [dict(filter="adx", fold=fold["fold"], stage="train", **r) for r in table.to_dict("records")]
    if best is None:
        return None, None
    params = dict(n=int(best["n"]), thr=float(best["thr"]))
    return params, dict(plateau=best["plateau"], train_sharpe=best["sharpe"], train_trades=int(best["trades"]))


def run_ml(bars, ev, cols, fold, log, name):
    test_start = fold["test_start"]
    inner = wf.month_starts(wf.DATA_START, test_start)[1:]  # 第一個月只當訓練
    if not inner:
        return None, None
    probs = {}
    for Cval in ML_GRID["C"]:
        parts = []
        for k, ms in enumerate(inner):
            me = inner[k + 1] if k + 1 < len(inner) else test_start
            tr = ev[(ev["exit_time"] < ms)]
            pr = ev[(ev["signal_time"] >= ms) & (ev["signal_time"] < me)]
            if len(pr):
                parts.append(pd.Series(fit_predict(tr, pr, cols, Cval), index=pr.index))
        probs[Cval] = pd.concat(parts)
    rows = []
    for Cval in ML_GRID["C"]:
        for thr in ML_GRID["thr"]:
            p = probs[Cval]
            acc = pd.Series(False, index=ev.index)
            acc[p.index] = p >= thr
            res = wf.backtest(bars, accept_series(ev, acc), inner[0], test_start)
            s = E.stats(res)
            rows.append(dict(C=Cval, thr=thr, sharpe=s["sharpe"], trades=s["trades"],
                             total_return=s["total_return"], accept_rate=float((p >= thr).mean())))
    table, best = wf.plateau(pd.DataFrame(rows), ["C", "thr"], min_n=MIN_TRADES["ml"])
    log += [dict(filter=name, fold=fold["fold"], stage="inner", **r) for r in table.to_dict("records")]
    if best is None:
        return None, None
    return dict(C=float(best["C"]), thr=float(best["thr"])), dict(
        plateau=best["plateau"], train_sharpe=best["sharpe"], train_trades=int(best["trades"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", type=int, default=1)
    ap.add_argument("--mode", choices=["concat", "daily"], default="concat")
    args = ap.parse_args()
    out = OUT / s30.tag(args.freq, args.mode)
    out.mkdir(parents=True, exist_ok=True)
    bars, f = s30.prepare(args.freq, mode=args.mode)
    ev = s30.build_events(bars, f)

    filters = ["baseline", "adx"] + list(F.FILTER_GROUPS)
    log, fold_rows = [], []
    test_res = {k: [] for k in filters}
    test_res2 = {k: [] for k in filters}
    for fold in wf.FOLDS:
        a, b = fold["test_start"], fold["test_end"]
        test_ev = ev[(ev["signal_time"] >= a) & (ev["signal_time"] <= b)]
        for name in filters:
            if name == "baseline":
                params, info, acc = None, {}, None
            elif name == "adx":
                params, info = run_rule(bars, ev, fold, log)
                acc = adx_accept(ev, **params) if params else accept_series(ev, np.zeros(len(ev)))
            else:
                cols = F.FILTER_GROUPS[name]
                params, info = run_ml(bars, ev, cols, fold, log, name)
                acc = pd.Series(False, index=ev.index)
                if params:
                    tr = ev[ev["exit_time"] < a]
                    p = fit_predict(tr, test_ev, cols, params["C"])
                    acc[test_ev.index] = p >= params["thr"]
                acc = accept_series(ev, acc)
            res = wf.backtest(bars, acc, a, b)
            res2 = wf.backtest(bars, acc, a, b, costs=E.Costs().scaled(2))
            test_res[name].append(res)
            test_res2[name].append(res2)
            s = E.stats(res)
            acc_rate = 1.0 if acc is None else float(acc.reindex(pd.DatetimeIndex(test_ev["signal_time"])).mean()) \
                if len(test_ev) else np.nan
            fold_rows.append(dict(filter=name, fold=fold["fold"], month=str(a.to_period("M")),
                                  params=json.dumps(params), **(info or {}), test_flips=len(test_ev),
                                  accept_rate=acc_rate,
                                  **{k: s.get(k) for k in ["total_return", "sharpe", "mdd_daily", "trades",
                                                           "win_rate", "avg_R", "skip_zero_contracts"]}))
        print(f"fold {fold['fold']} done")

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(out / "folds.csv", index=False)
    pd.DataFrame(log).to_csv(out / "trials.csv", index=False)
    rows, rets = [], {}
    base_r = wf.chain(test_res["baseline"])[0]
    for name in filters:
        s, r = wf.chained_stats(test_res[name])
        s2, _ = wf.chained_stats(test_res2[name])
        rets[name] = r
        bs = wf.paired_bootstrap(r, base_r) if name != "baseline" else {}
        rows.append(dict(filter=name, **s, sharpe_cost2x=s2["sharpe"], total_return_cost2x=s2["total_return"], **bs))
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(rets).to_csv(out / "daily_returns.csv")
    pd.set_option("display.width", 250)
    print(folds.round(4).to_string())
    print(summ.round(4).to_string())
    print("trials:", len(log))


if __name__ == "__main__":
    main()
