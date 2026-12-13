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
# 每日重置模式：一天只有 57–60 根 5 分 K，60／200 根的視窗不可能在當天有效，縮短到當天內可用
RULE_PARAMS_DAILY = dict(vol_window=12, trend_window=24, min_median_obs=6, confirm_bars=3)
HMM_PARAMS_DAILY = dict(burnin_days=20, refit_days=5, n_restarts=5, vol_window=12)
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


def _day_logret(bars):
    """當天內的對數報酬：第一根用 收盤 ÷ 開盤，不使用前一天的資料。"""
    return gapless_logret(bars)


def hmm_features_daily(bars):
    """每日重置版 HMM：觀測值只用當天的 K 棒（報酬、當天內 12 根波動），filtered 機率的遞迴每天開盤
    從起始機率重新開始；模型參數（平均、共變異、轉移矩陣）無法只用一天幾十根估計，
    改成每 5 個交易日用「之前所有交易日」的當天觀測值重估（同參數估計的走動方式，不含當天及之後）。"""
    p = HMM_PARAMS_DAILY
    bpy = C.DAYS_PER_YEAR * bars_per_day(bars)
    lr = _day_logret(bars)
    vol = lr.groupby(bars["day"]).transform(lambda x: x.rolling(p["vol_window"]).std())
    obs = pd.DataFrame({"ret": lr * 100, "vol": vol * 100 * np.sqrt(bpy)}, index=bars.index).dropna()
    days = bars["day"].drop_duplicates().to_numpy()
    obs_day = bars["day"].reindex(obs.index).to_numpy()
    out = np.full((len(bars), 2), np.nan)
    pos = pd.Series(np.arange(len(bars)), index=bars.index)
    model = order = None
    for k in range(p["burnin_days"], len(days), p["refit_days"]):
        X_fit = obs[obs_day < days[k]].to_numpy(float)
        model = rg.fit_hmm(X_fit, n_states=2, n_restarts=p["n_restarts"], seed=0)
        order = rg.state_order(model, "variance")
        for d in days[k:k + p["refit_days"]]:
            od = obs[obs_day == d]
            if len(od):
                out[pos[od.index].to_numpy()] = rg.filtered_probs(model, od.to_numpy(float))[:, order]
    res = pd.DataFrame(out, bars.index, ["p_state_0", "p_state_1"])
    pr = np.clip(out, 1e-12, 1)
    res["entropy"] = np.where(np.isnan(out[:, 0]), np.nan, -(pr * np.log(pr)).sum(axis=1))
    return res


def _ama_day(c, n=20):
    return ind.ama(c) if len(c) > n + 1 else pd.Series(np.nan, index=c.index)


def _regime_day(c, bpy):
    if len(c) < 2:
        return pd.Series(None, index=c.index, dtype=object)
    return rg.rule_regime(c, bars_per_year=bpy, **RULE_PARAMS_DAILY)["regime"]


def base_features(bars, hmm=None, mode="concat"):
    """bars：s10_baseline.build() 的結果（含 st_line、st_trend、st_atr、flip_up、flip_dn）。
    mode = concat：跨日串接；daily：每個交易日開盤重新計算（ADX、AMA、RSI、regime、HMM 都只用當天 K 棒）。"""
    from s10_baseline import per_day
    h, l, c = bars["high"], bars["low"], bars["close"]
    f = pd.DataFrame(index=bars.index)
    day = bars["day"]
    if mode == "concat":
        adx = lambda n: ind.adx(h, l, c, n)  # noqa: E731
        am = ind.ama(c)
        r = ind.rsi(c)
        r_ma = r.rolling(9).mean()
    else:
        adx = lambda n: per_day(bars, lambda g: ind.adx(g["high"], g["low"], g["close"], n))  # noqa: E731
        am = per_day(bars, lambda g: _ama_day(g["close"]))
        r = per_day(bars, lambda g: ind.rsi(g["close"]))
        r_ma = r.groupby(day).transform(lambda x: x.rolling(9).mean())
    a = adx(14)
    f["adx_14"], f["di_diff_14"] = a["adx"], a["pdi"] - a["mdi"]
    for n in (10, 20):
        a = adx(n)
        f[f"adx_{n}"], f[f"di_diff_{n}"] = a["adx"], a["pdi"] - a["mdi"]
    prev_am = am.shift(1) if mode == "concat" else am.groupby(day).shift(1)
    f["ama_slope"] = am / prev_am - 1
    f["rsi"], f["rsi_minus_ma"] = r, r - r_ma

    bpd = bars_per_day(bars)
    if mode == "concat":
        gl = np.exp(gapless_logret(bars).fillna(0).cumsum()) * c.iloc[0]
        regime = rg.rule_regime(gl, bars_per_year=C.DAYS_PER_YEAR * bpd, **RULE_PARAMS)["regime"]
    else:
        regime = per_day(bars, lambda g: _regime_day(g["close"], C.DAYS_PER_YEAR * bpd))
    for name in ["calm_up", "volatile_up", "volatile_down", "calm_down"]:
        f[f"rg_{name}"] = (regime == name).astype(float).where(regime.notna())
    if hmm is None:
        hmm = hmm_features(bars) if mode == "concat" else hmm_features_daily(bars)
    f["hmm_p_high"], f["hmm_entropy"] = hmm["p_state_1"], hmm["entropy"]

    # Supertrend 狀態
    f["st_dist_atr"] = (c - bars["st_line"]) / bars["st_atr"]
    f["atr_pct"] = bars["st_atr"] / c
    pos = pd.Series(np.arange(len(bars)), index=bars.index, dtype=float)
    if mode == "concat":
        last_dn = pos.where(bars["flip_dn"]).ffill()
    else:  # 當天內最近一次翻空；當天還沒翻空就從 Supertrend 第一根有效 K 棒起算
        valid_from = pos.where(bars["st_trend"] != 0).groupby(day).transform("min")
        last_dn = pos.where(bars["flip_dn"]).groupby(day).ffill().fillna(valid_from)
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
