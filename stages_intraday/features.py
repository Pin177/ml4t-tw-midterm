"""日內 feature（methodology 10.7）。每一列只用到該 K 棒收盤為止的資料。

- ADX、AMA、RSI：沿用 stages/indicators.py，算在日盤跨日串接的實際價格上（同 Supertrend）。
- Regime（規則版、HMM）：沿用 stages/regime.py，算在「去除隔夜跳空」的價格上：
  每天第一根的報酬改用該根的 收盤 ÷ 開盤，其餘用 收盤 ÷ 前一根收盤。
- 日內特有：距開盤分鐘數、距收盤分鐘數、開盤以來報酬、當日已實現波動、當日高低區間位置、
  成交量相對值（同時段前 20 日平均）、開盤跳空、前一日日盤報酬、當日已翻多次數。
"""
import numpy as np
import pandas as pd

import common as C
import indicators as ind
import regime as rg

HMM_PARAMS = dict(burnin_days=20, refit_days=5, n_restarts=5, vol_window=21)
RULE_PARAMS = dict(vol_window=60, trend_window=200, min_median_obs=252, confirm_bars=3)
VOL_REL_DAYS = 20

FEATURES = ["adx_14", "di_diff_14", "ama_slope", "rsi", "rsi_minus_ma",
            "rg_calm_up", "rg_volatile_up", "rg_volatile_down", "rg_calm_down",
            "hmm_p_high", "hmm_entropy",
            "st_dist_atr", "atr_pct", "prev_down_len", "prev_trade_ret", "flips_today",
            "min_since_open", "min_to_close", "ret_since_open", "rv_today", "day_range_pos",
            "vol_rel", "gap_open", "prev_day_ret"]
FILTER_GROUPS = {
    "ama_slope": ["ama_slope"],
    "rsi": ["rsi", "rsi_minus_ma"],
    "regime_rule": ["rg_calm_up", "rg_volatile_up", "rg_volatile_down", "rg_calm_down"],
    "regime_hmm": ["hmm_p_high", "hmm_entropy"],
}


def gapless_logret(bars):
    lr = np.log(bars["close"]).diff()
    first = bars["is_first"].to_numpy()
    lr[first] = np.log(bars["close"] / bars["open"])[first]
    return lr


def bars_per_day(bars):
    return int(bars.groupby("day").size().max())


def hmm_features(bars):
    bpd = bars_per_day(bars)
    lr = gapless_logret(bars)
    bpy = C.DAYS_PER_YEAR * bpd
    obs = (lr * 100).to_frame("ret").assign(
        vol=lr.rolling(HMM_PARAMS["vol_window"]).std() * 100 * np.sqrt(bpy)).dropna()
    out = rg.hmm_regime(obs, burnin=HMM_PARAMS["burnin_days"] * bpd,
                        refit_every=HMM_PARAMS["refit_days"] * bpd,
                        n_restarts=HMM_PARAMS["n_restarts"])
    return out.reindex(bars.index)


def base_features(bars, hmm=None):
    """bars：s10_baseline.build() 的結果（含 st_line、st_trend、st_atr、flip_up、flip_dn）。"""
    h, l, c = bars["high"], bars["low"], bars["close"]
    f = pd.DataFrame(index=bars.index)
    a = ind.adx(h, l, c, 14)
    f["adx_14"], f["di_diff_14"] = a["adx"], a["pdi"] - a["mdi"]
    for n in (10, 20):
        a = ind.adx(h, l, c, n)
        f[f"adx_{n}"], f[f"di_diff_{n}"] = a["adx"], a["pdi"] - a["mdi"]
    am = ind.ama(c)
    f["ama_slope"] = am / am.shift(1) - 1
    r = ind.rsi(c)
    f["rsi"], f["rsi_minus_ma"] = r, r - r.rolling(9).mean()

    bpd = bars_per_day(bars)
    gl = np.exp(gapless_logret(bars).fillna(0).cumsum()) * c.iloc[0]
    reg = rg.rule_regime(gl, bars_per_year=C.DAYS_PER_YEAR * bpd, **RULE_PARAMS)
    for name in ["calm_up", "volatile_up", "volatile_down", "calm_down"]:
        f[f"rg_{name}"] = (reg["regime"] == name).astype(float).where(reg["regime"].notna())
    if hmm is None:
        hmm = hmm_features(bars)
    f["hmm_p_high"], f["hmm_entropy"] = hmm["p_state_1"], hmm["entropy"]

    # Supertrend 狀態
    f["st_dist_atr"] = (c - bars["st_line"]) / bars["st_atr"]
    f["atr_pct"] = bars["st_atr"] / c
    pos = pd.Series(np.arange(len(bars)), index=bars.index, dtype=float)
    last_dn = pos.where(bars["flip_dn"]).ffill()
    f["prev_down_len"] = pos - last_dn  # 本次翻多那根距上一次翻空的 K 棒數（只在翻多列有意義）
    f["flips_today"] = bars.groupby("day")["flip_up"].cumsum() - bars["flip_up"].astype(int)

    # 日內
    day = bars["day"]
    t_end = bars.index.to_series()
    f["min_since_open"] = (t_end - (day + pd.Timedelta(hours=8, minutes=45))) / pd.Timedelta(minutes=1)
    # 結算日（13:30 收盤）事先已知：每月第三個星期三
    settle = (day.dt.weekday == 2) & (day.dt.day.between(15, 21))
    close_t = day + pd.to_timedelta(np.where(settle, 13 * 60 + 30, 13 * 60 + 45), unit="min")
    f["min_to_close"] = (close_t - t_end) / pd.Timedelta(minutes=1)
    g = bars.groupby("day")
    d_open = g["open"].transform("first")
    f["ret_since_open"] = c / d_open - 1
    lr = gapless_logret(bars)
    f["rv_today"] = np.sqrt((lr ** 2).groupby(day).cumsum() / (g.cumcount() + 1))
    hi, lo = g["high"].cummax(), g["low"].cummin()
    f["day_range_pos"] = ((c - lo) / (hi - lo)).where(hi > lo, 0.5)
    slot = bars["bar_in_day"]
    vol_by_slot = bars["volume"].groupby(slot)
    past_mean = vol_by_slot.transform(lambda v: v.shift(1).rolling(VOL_REL_DAYS, min_periods=5).mean())
    f["vol_rel"] = bars["volume"] / past_mean
    daily = g.agg(o=("open", "first"), c=("close", "last"))
    f["gap_open"] = day.map(daily["o"] / daily["c"].shift(1) - 1)
    f["prev_day_ret"] = day.map((daily["c"] / daily["o"] - 1).shift(1))
    return f


def add_prev_trade_ret(f, events):
    """前一筆事件的 net_return；前一筆的出場 K 棒（開盤出場）不晚於本次訊號 K 棒才算已知。"""
    prev_ret = events["net_return"].shift(1)
    known = events["exit_i"].shift(1) <= events["signal_i"]
    return prev_ret.where(known)


def causality_check(build_fn, bars, cuts=(0.5, 0.75, 0.9), cols=None):
    """截斷未來 K 棒後重算，被截斷前的每一列必須完全相同。回傳每個欄位的最大差異。"""
    full = build_fn(bars)
    cols = cols or list(full.columns)
    worst = pd.Series(0.0, index=cols)
    for cut in cuts:
        n = int(len(bars) * cut)
        part = build_fn(bars.iloc[:n])
        a, b = full.iloc[:n][cols], part[cols]
        both_nan = a.isna() & b.isna()
        diff = (a.astype(float) - b.astype(float)).abs().where(~both_nan)
        mism_nan = (a.isna() ^ b.isna()).sum()
        cur = diff.max().fillna(0.0).where(mism_nan == 0, np.inf)
        worst = np.maximum(worst, cur)
    return worst
