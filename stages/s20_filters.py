"""Stage 2：每個濾網單獨加在 Supertrend baseline 上（docs/methodology.md 第 6 節）。

用法（在 stages/ 底下）：
  ../.venv/bin/python s20_filters.py --until test      # 只跑到最佳化，不碰驗證期
  ../.venv/bin/python s20_filters.py --until val       # 跑完驗證期
輸出：reports/stage2/
"""
import argparse
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import backtest as bt
import indicators as ind
import regime as rg
import s10_supertrend_baseline as base

ROOT = Path(__file__).resolve().parents[1]
OUT = bt.REPORTS / "stage2"
CACHE = ROOT / "data" / "processed" / "hmm_regime_btc.parquet"
CAPITAL, RISK = 1_000_000, 0.01
BPY = bt.ANN

# BTC 研究期只有 9 年（2013–2021）：0050 的 8＋2／6＋2＋2 年視窗按比例減半，每次移動 1 年
WINDOWS = [dict(w=i + 1, y0=y) for i, y in enumerate(range(2013, 2018))]
for w in WINDOWS:
    y = w["y0"]
    w.update(rule_train=(y, y + 3), ml_train=(y, y + 2), ml_test=(y + 3, y + 3), val=(y + 4, y + 4))

RULE_GRIDS = {
    "adx": {"n": [10, 14, 20], "thr": [15, 20, 25, 30]},
    "spy_rs": {"N": [1, 5, 10, 20, 40, 60]},
}
ML_GRID = {"C": [0.01, 0.1, 1, 10], "pct": [30, 50, 70]}
ML_FEATURES = {
    "ama_slope": ["ama_slope"],
    "regime_rule": ["rg_calm_up", "rg_volatile_up", "rg_volatile_down", "rg_calm_down"],
    "regime_hmm": ["hmm_p_high", "hmm_entropy"],
    "rsi": ["rsi", "rsi_minus_ma"],
}
MIN_BUYS = {"rule": 5, "ml": 3}


def span(y):
    return pd.Timestamp(f"{y[0]}-01-01"), pd.Timestamp(f"{y[1]}-12-31")


# ---------------------------------------------------------------- 資料與指標
def build():
    m = bt.load_main()
    h, l, c = m["adj_high"], m["adj_low"], m["adj_close"]
    st = base.supertrend(h, l, c)
    trend = st["trend"]
    flip_up = (trend == 1) & (trend.shift(1) == -1)
    flip_dn = (trend == -1) & (trend.shift(1) == 1)
    seg = flip_up.cumsum().where((trend == 1) & (flip_up.cumsum() > 0))

    f = pd.DataFrame(index=m.index)
    for n in RULE_GRIDS["adx"]["n"]:
        a = ind.adx(h, l, c, n)
        f[f"adx_{n}"], f[f"pdi_{n}"], f[f"mdi_{n}"] = a["adx"], a["pdi"], a["mdi"]
    spy = ind.spy_adjusted(m.index)
    for N in RULE_GRIDS["spy_rs"]["N"]:
        f[f"rs_{N}"] = spy.pct_change(N) - c.pct_change(N)  # SPY 減 BTC：正 = BTC 相對弱（正背離）
    eth = ind.eth_close(m.index)
    for N in [20, 60]:
        f[f"rs_eth_{N}"] = eth.pct_change(N, fill_method=None) - c.pct_change(N)
    am = ind.ama(c)
    f["ama_slope"] = am / am.shift(1) - 1
    r = ind.rsi(c)
    f["rsi"], f["rsi_minus_ma"] = r, r - r.rolling(9).mean()

    reg = rg.rule_regime(c, bars_per_year=BPY)
    for name in ["calm_up", "volatile_up", "volatile_down", "calm_down"]:
        f[f"rg_{name}"] = (reg["regime"] == name).astype(float).where(reg["regime"].notna())
    hmm = hmm_features(c)
    f["hmm_p_high"], f["hmm_entropy"] = hmm["p_state_1"], hmm["entropy"]
    return m, st, seg, flip_up, flip_dn, f, reg


def hmm_features(c):
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    lr = np.log(c).diff()
    obs = (lr * 100).to_frame("ret").assign(vol=lr.rolling(21).std() * 100 * BPY ** 0.5).dropna()
    out = rg.hmm_regime(obs, burnin=756, refit_every=63, holdout_start=pd.Timestamp("2022-01-01"))
    out = out.reindex(c.index)
    out.to_parquet(CACHE)
    return out


def labels(m, seg, flip_up, flip_dn):
    """每段多頭照 baseline 規則交易的每股淨損益（實際價格，含現金股利）。"""
    idx = m.index
    rows = []
    for d0 in idx[flip_up.to_numpy()]:
        i0 = idx.get_loc(d0)
        if i0 + 1 >= len(idx):
            continue
        later = flip_dn[idx[i0 + 1:]]
        later = later[later]
        if later.empty or idx.get_loc(later.index[0]) + 1 >= len(idx):
            rows.append(dict(flip_date=d0, segment=seg[d0], exit_date=pd.NaT, label=np.nan))
            continue
        e_day = idx[idx.get_loc(later.index[0]) + 1]
        en = m.loc[idx[i0 + 1], "open"]
        en += bt.SLIP_TICKS * bt.tick(en)
        ex = m.loc[e_day, "open"]
        ex -= bt.SLIP_TICKS * bt.tick(ex)
        div = m.loc[idx[i0 + 2]:e_day, "cash_div"].sum()
        pnl = ex * (1 - bt.FEE - bt.TAX) - en * (1 + bt.FEE) + div
        rows.append(dict(flip_date=d0, segment=seg[d0], exit_date=e_day,
                         pnl_per_share=pnl, label=float(pnl > 0)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 回測一段時期
def period_signal(st, seg, flip_dn, passed, start, end):
    """passed：第 d 天收盤濾網是否通過（索引為 d）。回傳以決策日 t 為索引的訊號。"""
    seg_t = seg.shift(1)
    sig = pd.DataFrame({
        "enter": ((st["trend"] == 1) & passed.fillna(False).astype(bool)).shift(1, fill_value=False),
        "exit": flip_dn.shift(1, fill_value=False),
        "stop_adj": st["line"].shift(1),
        "long_ok": (st["trend"] == 1).shift(1, fill_value=False),
        "segment": seg_t,
    }).loc[start:end]
    # 時期開始時已在進行中的多頭不進場
    started = seg_t.groupby(seg_t).transform(lambda s: s.index[0]).loc[start:end]
    sig.loc[started < start, "segment"] = np.nan
    return sig


def backtest(m, st, seg, flip_dn, passed, start, end):
    sig = period_signal(st, seg, flip_dn, passed, start, end)
    mm = m.loc[start:end]
    res = bt.run(mm, sig, CAPITAL, RISK)
    s = bt.stats(res.equity, res.position, mm["close"])
    t = res.trades
    closed = t[t["exit_date"].notna()] if len(t) else t
    s.update(buys=len(t),
             win_rate=(closed["pnl"] > 0).mean() if len(closed) else np.nan,
             avg_R=closed["R"].mean() if len(closed) else np.nan,
             skip_zero_lots=res.events["skip_zero_lots"])
    if s["buys"] == 0:
        s["sharpe"] = 0.0
    return s, res


# ---------------------------------------------------------------- 參數高原
def plateau(df, grid, min_buys):
    keys = list(grid)
    pos = {k: {v: i for i, v in enumerate(grid[k])} for k in keys}
    look = {tuple(r[k] for k in keys): r["sharpe"] for _, r in df.iterrows()}
    scores, nb_min = [], []
    for _, r in df.iterrows():
        vals = [look[tuple(r[k] for k in keys)]]
        for k in keys:
            for step in (-1, 1):
                j = pos[k][r[k]] + step
                if 0 <= j < len(grid[k]):
                    key = tuple(grid[kk][j] if kk == k else r[kk] for kk in keys)
                    vals.append(look[key])
        scores.append(np.mean(vals))
        nb_min.append(min(vals[1:]) if len(vals) > 1 else np.nan)
    df = df.assign(plateau=scores, neighbor_min=nb_min)
    ok = df[df["buys"] >= min_buys]
    if ok.empty:
        return df, None
    best = ok.sort_values(["plateau", "buys"], ascending=False).iloc[0]
    return df, best


# ---------------------------------------------------------------- 規則型
def rule_pass(f, name, p):
    if name == "adx":
        n = int(p["n"])
        return (f[f"adx_{n}"] > p["thr"]) & (f[f"pdi_{n}"] > f[f"mdi_{n}"])
    if name == "spy_rs":
        return f[f"rs_{int(p['N'])}"] > 0
    raise KeyError(name)


def run_rule(name, ctx, until):
    m, st, seg, flip_dn, f = ctx["m"], ctx["st"], ctx["seg"], ctx["flip_dn"], ctx["f"]
    grid = RULE_GRIDS[name]
    trials, picks = [], []
    for w in WINDOWS:
        a, b = span(w["rule_train"])
        rows = []
        for combo in itertools.product(*grid.values()):
            p = dict(zip(grid, combo))
            s, _ = backtest(m, st, seg, flip_dn, rule_pass(f, name, p), a, b)
            rows.append({**p, **s})
        df, best = plateau(pd.DataFrame(rows), grid, MIN_BUYS["rule"])
        trials.append(df.assign(filter=name, window=w["w"], stage="train"))
        picks.append(pick_row(name, w, best, grid, ctx, until,
                              lambda bp: rule_pass(f, name, bp)))
    return trials, picks


# ---------------------------------------------------------------- ML
def fit(X, y, C):
    mu, sd = X.mean(), X.std(ddof=0).replace(0, 1)
    if y.nunique() < 2:
        return None, mu, sd
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mdl = LogisticRegression(C=C, max_iter=1000).fit(((X - mu) / sd).to_numpy(), y.to_numpy())
    return mdl, mu, sd


def ml_pass(f, cols, mdl, mu, sd, thr):
    X = f[cols]
    ok = X.notna().all(axis=1)
    out = pd.Series(False, index=f.index)
    if mdl is None:
        return out  # 訓練樣本只有一種標籤：不進場
    p = mdl.predict_proba(((X[ok] - mu) / sd).to_numpy())[:, 1]
    out[ok] = p > thr
    return out


def ml_samples(lab, f, cols, start, end):
    s = lab[(lab["flip_date"] >= start) & (lab["exit_date"] <= end) & lab["label"].notna()]
    X = f.loc[s["flip_date"], cols].reset_index(drop=True)
    y = s["label"].reset_index(drop=True)
    ok = X.notna().all(axis=1)
    return X[ok], y[ok]


def ml_model(lab, f, cols, start, end, C, pct):
    X, y = ml_samples(lab, f, cols, start, end)
    mdl, mu, sd = fit(X, y, C)
    if mdl is None:
        return dict(mdl=None, mu=mu, sd=sd, thr=np.nan, n=len(y), pos=y.mean())
    pr = mdl.predict_proba(((X - mu) / sd).to_numpy())[:, 1]
    return dict(mdl=mdl, mu=mu, sd=sd, thr=np.percentile(pr, pct), n=len(y), pos=y.mean())


def run_ml(name, ctx, until):
    m, st, seg, flip_dn, f, lab = (ctx[k] for k in ["m", "st", "seg", "flip_dn", "f", "lab"])
    cols = ML_FEATURES[name]
    trials, picks, coefs = [], [], []
    for w in WINDOWS:
        tr_a, tr_b = span(w["ml_train"])
        te_a, te_b = span(w["ml_test"])
        rows = []
        for C, pct in itertools.product(ML_GRID["C"], ML_GRID["pct"]):
            mo = ml_model(lab, f, cols, tr_a, tr_b, C, pct)
            ps = ml_pass(f, cols, mo["mdl"], mo["mu"], mo["sd"], mo["thr"])
            s, _ = backtest(m, st, seg, flip_dn, ps, te_a, te_b)
            rows.append(dict(C=C, pct=pct, n_train=mo["n"], train_win_rate=mo["pos"], **s))
        df, best = plateau(pd.DataFrame(rows), ML_GRID, MIN_BUYS["ml"])
        trials.append(df.assign(filter=name, window=w["w"], stage="test"))

        def final_pass(bp, w=w):
            mo = ml_model(lab, f, cols, tr_a, te_b, bp["C"], bp["pct"])  # 訓練 + 測試重訓
            if mo["mdl"] is not None:
                coefs.append(dict(filter=name, window=w["w"], C=bp["C"], pct=bp["pct"],
                                  n_train=mo["n"], train_win_rate=mo["pos"], thr=mo["thr"],
                                  intercept=mo["mdl"].intercept_[0],
                                  **{c: v for c, v in zip(cols, mo["mdl"].coef_[0])}))
            return ml_pass(f, cols, mo["mdl"], mo["mu"], mo["sd"], mo["thr"])

        picks.append(pick_row(name, w, best, ML_GRID, ctx, until, final_pass))
    return trials, picks, coefs


# ---------------------------------------------------------------- 驗證
def pick_row(name, w, best, grid, ctx, until, make_pass):
    row = dict(filter=name, window=w["w"], val=f"{w['val'][0]}–{w['val'][1]}")
    if best is None:
        row["note"] = "沒有組合達到最少買進次數"
        return row
    p = {k: best[k] for k in grid}
    row.update(params=", ".join(f"{k}={v:g}" for k, v in p.items()),
               plateau=best["plateau"], opt_sharpe=best["sharpe"], opt_buys=best["buys"])
    if until == "val":
        a, b = span(w["val"])
        s, res = backtest(ctx["m"], ctx["st"], ctx["seg"], ctx["flip_dn"], make_pass(p), a, b)
        row.update({f"val_{k}": v for k, v in s.items()})
        ctx["val_trades"].append(res.trades.assign(filter=name, window=w["w"]))
        ctx["val_equity"][(name, w["w"])] = res.equity
    return row


def baseline_rows(ctx):
    rows = []
    allpass = pd.Series(True, index=ctx["m"].index)
    for w in WINDOWS:
        a, b = span(w["val"])
        s, res = backtest(ctx["m"], ctx["st"], ctx["seg"], ctx["flip_dn"], allpass, a, b)
        rows.append(dict(filter="baseline", window=w["w"], val=f"{w['val'][0]}–{w['val'][1]}",
                         **{f"val_{k}": v for k, v in s.items()}))
        ctx["val_trades"].append(res.trades.assign(filter="baseline", window=w["w"]))
        ctx["val_equity"][("baseline", w["w"])] = res.equity
        bh, _ = base.buy_and_hold(ctx["m"].loc[a:b], CAPITAL)
        ctx["val_equity"][("buy_and_hold", w["w"])] = bh
    return rows


def combined(ctx):
    """2017–2021：5 段驗證期的日報酬接起來。"""
    rows = []
    names = sorted({k[0] for k in ctx["val_equity"]})
    trades = pd.concat(ctx["val_trades"], ignore_index=True)
    for n in names:
        eqs = [ctx["val_equity"].get((n, w["w"])) for w in WINDOWS]
        if any(e is None for e in eqs):
            continue
        r = pd.concat([e.pct_change().fillna(e.iloc[0] / CAPITAL - 1) for e in eqs])
        eq = CAPITAL * (1 + r).cumprod()
        s = bt.stats(eq)
        t = trades[trades["filter"] == n]
        t = t[t["exit_date"].notna()]
        rows.append(dict(filter=n, **s, buys=len(trades[trades["filter"] == n]) if n != "buy_and_hold" else np.nan,
                         win_rate=(t["pnl"] > 0).mean() if len(t) else np.nan,
                         avg_R=t["R"].mean() if len(t) else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- regime 診斷（規格書第 7 節）
def regime_diagnostics(ctx):
    c = ctx["m"]["adj_close"]
    rows = []
    for vw, tw, k in itertools.product([40, 60, 90], [150, 200, 250], [1, 3, 5]):
        rep = rg.regime_report(rg.rule_regime(c, bars_per_year=BPY, vol_window=vw,
                                              trend_window=tw, confirm_bars=k)["regime"])
        for state, r in rep.iterrows():
            rows.append(dict(vol_window=vw, trend_window=tw, confirm=k, state=state, **r))
    sens = pd.DataFrame(rows)
    lab = ctx["lab"].dropna(subset=["label"])
    lab = lab.assign(regime=ctx["reg"]["regime"].reindex(lab["flip_date"]).to_numpy(),
                     hmm_p_high=ctx["f"]["hmm_p_high"].reindex(lab["flip_date"]).to_numpy())
    by_state = lab.groupby("regime", dropna=False).agg(
        trades=("label", "size"), win_rate=("label", "mean"), avg_pnl_per_share=("pnl_per_share", "mean"))
    return sens, rg.regime_report(ctx["reg"]["regime"]), by_state


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", choices=["test", "val"], default="test")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    m, st, seg, flip_up, flip_dn, f, reg = build()
    lab = labels(m, seg, flip_up, flip_dn)
    ctx = dict(m=m, st=st, seg=seg, flip_dn=flip_dn, f=f, reg=reg, lab=lab,
               val_trades=[], val_equity={})
    lab.to_csv(OUT / "labels.csv", index=False)

    trials, picks, coefs = [], [], []
    for name in RULE_GRIDS:
        t, p = run_rule(name, ctx, a.until)
        trials += t
        picks += p
    for name in ML_FEATURES:
        t, p, cf = run_ml(name, ctx, a.until)
        trials += t
        picks += p
        coefs += cf

    sfx = "" if a.until == "val" else "_testonly"
    pd.concat(trials, ignore_index=True).to_csv(OUT / f"trial_log{sfx}.csv", index=False)
    sel = pd.DataFrame(picks)
    if a.until == "val":
        sel = pd.concat([pd.DataFrame(baseline_rows(ctx)), sel], ignore_index=True)
        comb = combined(ctx)
        comb.to_csv(OUT / "combined_2017_2021.csv", index=False)
        pd.concat(ctx["val_trades"], ignore_index=True).to_csv(OUT / "val_trades.csv", index=False)
        pd.DataFrame(coefs).to_csv(OUT / "ml_coefficients.csv", index=False)
        print(comb.to_string())
    sel.to_csv(OUT / f"selected{sfx}.csv", index=False)

    sens, rep, by_state = regime_diagnostics(ctx)
    sens.to_csv(OUT / "regime_sensitivity.csv", index=False)
    rep.to_csv(OUT / "regime_report.csv")
    by_state.to_csv(OUT / "regime_baseline_trades.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print(sel.to_string())


if __name__ == "__main__":
    main()
