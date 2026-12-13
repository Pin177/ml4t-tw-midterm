"""從 data/raw/finmind 建立每日特徵與目標，寫到 data/processed/panel.parquet。

時間軸（docs/feature_spec.md 4.1）：
- 每一列是決策日 t：8:30 算訊號，只能用第 t-1 天收盤為止的資料；第 t 天開盤成交。
- 價格類特徵用第 t-1 天的值（shift 1）。
- 營收、季報依公告期限決定第一個可用的決策日。
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "finmind"
OUT = ROOT / "data" / "processed"
SCREEN_END = pd.Timestamp("2021-12-31")


def load(name, end=SCREEN_END):
    df = pd.read_parquet(RAW / f"{name}.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df[df["date"] <= pd.Timestamp(end)]


# ---------------------------------------------------------------- 價格
def prices(name, end=SCREEN_END):
    df = load(name, end=end).set_index("date").sort_index()
    df = df.rename(columns={"max": "high", "min": "low"})[["open", "high", "low", "close", "Trading_Volume"]]
    df = df[(df["open"] > 0) & (df["close"] > 0)]
    return df


# Effective on the first post-split trading day, not the suspension start.
# Official issuer announcement, 2025-06-17:
# https://www.twse.com.tw/zh/ETFortune/announcement?company=A00005&date=20250617&fund=0050&seq=1&type=all
SPLITS_0050 = ((pd.Timestamp("2025-06-18"), 4.0),)


def adjustment_factors_0050(index, dividends):
    """Backward-adjust raw OHLC; retain raw prices for execution/tick sizes.

    Only events up to the supplied price endpoint are applied. Input must be
    unadjusted FinMind prices and dividend-only reference-price records.
    Split events must not also appear in the dividend table.
    """
    index = pd.DatetimeIndex(index)
    if index.empty or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Price dates must be nonempty, unique and sorted")
    div = dividends.copy()
    div["date"] = pd.to_datetime(div["date"])
    div = div[div["date"] <= index[-1]]
    if div["date"].duplicated().any():
        raise ValueError("Duplicate dividend events")
    factor = pd.Series(1.0, index=index)
    for _, r in div.iterrows():
        before, after = float(r["before_price"]), float(r["after_price"])
        if not np.isfinite([before, after]).all() or not 0 < after <= before:
            raise ValueError("Invalid dividend reference prices")
        if any(r["date"] == day for day, _ in SPLITS_0050):
            raise ValueError("Split date also in dividend table: avoid double adjustment")
        factor.loc[index < r["date"]] *= after / before
    for day, ratio in SPLITS_0050:
        if day <= index[-1]:
            factor.loc[index < day] /= ratio
    return factor


def reference_prices_0050(raw, dividends):
    """Raw-price reference for daily limits, including split resumption."""
    ref = raw["close"].shift(1).copy()
    for day, ratio in SPLITS_0050:
        if day in ref.index:
            # Exchange reference is rounded to the post-split price tick.
            value = ref.loc[day] / ratio
            unit = 0.01 if value < 50 else 0.05
            ref.loc[day] = np.floor(value / unit + 0.5 + 1e-9) * unit
    for _, row in dividends.iterrows():
        day = pd.Timestamp(row["date"])
        if day in ref.index:
            ref.loc[day] = row["after_price"]
    return ref


def adjusted_0050(end=SCREEN_END):
    px = prices("px_0050", end=end)
    div = load("div_0050", end=end)
    factor = adjustment_factors_0050(px.index, div)
    adj = px[["open", "high", "low", "close"]].mul(factor, axis=0)
    return px, adj


# ---------------------------------------------------------------- 期貨、選擇權
def monthly(df):
    """只留一般月契約（contract_date 是 6 位數字），日盤。"""
    cd = df["contract_date"].astype(str).str.strip()
    keep = cd.str.fullmatch(r"\d{6}") & (df["trading_session"] == "position")
    out = df[keep].copy()
    out["contract_date"] = cd[keep]
    return out


def expiry_dates(df):
    """每個契約最後出現的日期 = 到期日（到期日事先就已知，不是偷看未來）。"""
    return df.groupby("contract_date")["date"].max()


def near_contracts(dates, expiry, k=2):
    """每個交易日 d，回傳到期日 > d 的最近 k 個契約。到期當天不算近月。"""
    exp = expiry.sort_values()
    out = {}
    for d in dates:
        live = exp[exp > d]
        out[d] = list(live.index[:k])
    return out


def black76(F, K, T, sigma, call):
    if sigma <= 0 or T <= 0:
        return max(F - K, 0) if call else max(K - F, 0)
    s = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * s * s) / s
    d2 = d1 - s
    return F * norm.cdf(d1) - K * norm.cdf(d2) if call else K * norm.cdf(-d2) - F * norm.cdf(-d1)


def implied_vol(price, F, K, T, call):
    intrinsic = max(F - K, 0) if call else max(K - F, 0)
    if not np.isfinite(price) or price <= intrinsic + 1e-9:
        return np.nan
    try:
        return brentq(lambda s: black76(F, K, T, s, call) - price, 1e-4, 5.0)
    except ValueError:
        return np.nan


def option_features(taiex_close):
    tx = monthly(load("tx"))
    txo = monthly(load("txo"))
    txo = txo[txo["strike_price"] > 0]
    tx_exp = expiry_dates(tx)
    opt_exp = expiry_dates(txo)
    tx_px = tx.set_index(["date", "contract_date"])
    days = sorted(set(txo["date"]) & set(taiex_close.index))
    nears = near_contracts(days, opt_exp, k=2)
    tx_nears = near_contracts(sorted(set(tx["date"])), tx_exp, k=1)
    by_day = dict(tuple(txo.groupby("date")))

    rows = []
    for d in days:
        S = taiex_close[d]
        g = by_day[d]
        rec = {"date": d}
        # call wall：近月、收盤價 ±10% 內 call 未平倉最大的履約價
        c1 = nears[d][0] if nears[d] else None
        if c1 is not None:
            calls = g[(g["contract_date"] == c1) & (g["call_put"] == "call")]
            calls = calls[(calls["strike_price"] >= 0.9 * S) & (calls["strike_price"] <= 1.1 * S)]
            if len(calls) and calls["open_interest"].max() > 0:
                top = calls[calls["open_interest"] == calls["open_interest"].max()]
                wall = top.loc[(top["strike_price"] - S).abs().idxmin(), "strike_price"]
                rec["call_wall"] = wall
                rec["call_wall_dist"] = (wall - S) / S
            exp1 = opt_exp[c1]
            rec["days_to_expiry"] = (exp1 - d).days
        # 隱含波動：近月、次月價平買賣權結算價，以同月份台指期結算價為 F
        ivs = []
        for c in nears[d]:
            try:
                F = tx_px.loc[(d, c), "settlement_price"]
            except KeyError:
                continue
            if isinstance(F, pd.Series):
                F = F.iloc[0]
            T = max((opt_exp[c] - d).days, 1) / 365
            h = g[g["contract_date"] == c].pivot_table(index="strike_price", columns="call_put",
                                                      values="settlement_price", aggfunc="first")
            if not {"call", "put"} <= set(h.columns):
                continue
            h = h[(h["call"] > 0) & (h["put"] > 0)]
            if h.empty:
                continue
            K = h.index[np.argmin(np.abs(h.index - F))]
            v = np.nanmean([implied_vol(h.loc[K, "call"], F, K, T, True),
                            implied_vol(h.loc[K, "put"], F, K, T, False)])
            if np.isfinite(v):
                ivs.append((T, v))
        if ivs:
            T30 = 30 / 365
            if len(ivs) == 2 and ivs[0][0] != ivs[1][0]:
                (t1, v1), (t2, v2) = ivs
                w = v1 ** 2 * t1 + (v2 ** 2 * t2 - v1 ** 2 * t1) * (T30 - t1) / (t2 - t1)
                rec["iv30"] = np.sqrt(w / T30) if w > 0 else np.nan
            else:
                rec["iv30"] = ivs[0][1]
        # 台指期近月價差
        if tx_nears.get(d):
            try:
                F1 = tx_px.loc[(d, tx_nears[d][0]), "close"]
                F1 = F1.iloc[0] if isinstance(F1, pd.Series) else F1
                if F1 > 0:
                    rec["tx_basis"] = (F1 - S) / S
            except KeyError:
                pass
        rows.append(rec)
    return pd.DataFrame(rows).set_index("date")


# ---------------------------------------------------------------- 基本面
def first_trading_day_after(day, cal):
    i = cal.searchsorted(day, side="right")
    return cal[i] if i < len(cal) else pd.NaT


def revenue_accel(cal):
    rev = pd.read_parquet(RAW / "rev_2330.parquet")
    rev["month"] = pd.to_datetime(dict(year=rev["revenue_year"], month=rev["revenue_month"], day=1))
    s = rev.groupby("month")["revenue"].last().sort_index().asfreq("MS")
    yoy = s / s.shift(12) - 1
    accel = (yoy - yoy.shift(1)).dropna()
    # 第 m 月營收：次月 10 日之後的第一個交易日才算拿得到
    avail = [first_trading_day_after(m + pd.DateOffset(months=1, days=9), cal) for m in accel.index]
    out = pd.Series(accel.values, index=pd.DatetimeIndex(avail)).dropna()
    out = out[~out.index.isna()].groupby(level=0).last()
    return out.reindex(cal, method="ffill")


DEADLINE = {3: (5, 15, 0), 6: (8, 14, 0), 9: (11, 14, 0), 12: (3, 31, 1)}


def book_to_market(cal, close_2330):
    bs = pd.read_parquet(RAW / "bs_2330.parquet")
    bs["date"] = pd.to_datetime(bs["date"])
    wide = bs.pivot_table(index="date", columns="type", values="value", aggfunc="first")
    eq = wide["EquityAttributableToOwnersOfParent"]
    shares = wide["OrdinaryShare"] / 10  # 面額 10 元
    avail = []
    for q in wide.index:
        m, dd, add_year = DEADLINE[q.month]
        avail.append(first_trading_day_after(pd.Timestamp(q.year + add_year, m, dd), cal))
    book = pd.DataFrame({"eq": eq.values, "sh": shares.values}, index=pd.DatetimeIndex(avail))
    book = book[~book.index.isna()].groupby(level=0).last().reindex(cal, method="ffill")
    mcap = close_2330.shift(1).reindex(cal) * book["sh"]  # 前一交易日收盤市值
    return book["eq"] / mcap


def fx_changes(cal):
    fx = load("usdtwd")
    fx = fx[(fx["spot_buy"] > 0) & (fx["spot_sell"] > 0)]
    mid = ((fx["spot_buy"] + fx["spot_sell"]) / 2).groupby(fx["date"]).last().sort_index()
    out = {}
    for n in (1, 5, 20):
        chg = mid / mid.shift(n) - 1
        # 決策日 t 只能用 t 之前（不含 t）的匯率
        out[f"usdtwd_chg_{n}"] = chg.reindex(cal - pd.Timedelta(days=1), method="ffill").values
    return pd.DataFrame(out, index=cal)


# ---------------------------------------------------------------- AMA
AMA_N, AMA_FAST, AMA_SLOW, AMA_WARMUP = 10, 2, 30, 30
AMA_K = (1, 5)


def kama(price):
    """Kaufman AMA 與效率比（規格書 Feature 8、9）。前 AMA_WARMUP 個值設為缺值。"""
    p = price.to_numpy(dtype=float)
    change = np.abs(p - np.roll(p, AMA_N))
    noise = pd.Series(np.abs(np.diff(p, prepend=np.nan))).rolling(AMA_N).sum().to_numpy()
    er = np.where(noise > 0, change / noise, 0.0)
    er[:AMA_N] = np.nan
    fast, slow = 2 / (AMA_FAST + 1), 2 / (AMA_SLOW + 1)
    sc = (er * (fast - slow) + slow) ** 2
    ama = np.full(len(p), np.nan)
    ama[0] = p[0]
    for i in range(1, len(p)):
        a = sc[i] if np.isfinite(sc[i]) else slow ** 2
        ama[i] = ama[i - 1] + a * (p[i] - ama[i - 1])
    ama[:AMA_WARMUP] = np.nan
    er[:AMA_WARMUP] = np.nan
    return pd.Series(ama, index=price.index), pd.Series(er, index=price.index)


def ama_features(price, prefix):
    ama, er = kama(price)
    out = {}
    for k in AMA_K:
        slope = ama / ama.shift(k) - 1
        out[f"{prefix}_ama_slope_{k}"] = slope
        out[f"{prefix}_ama_acc_{k}"] = slope - slope.shift(k)  # 規格書 Feature 10、11
    out[f"{prefix}_er"] = er
    return pd.DataFrame(out)


def taiex_hourly_features(cal):
    """Feature 11：加權指數小時線 AMA。第 d 天最後一根小時線的狀態，移到下一個交易日使用。"""
    path = ROOT / "data" / "processed" / "taiex_hourly.parquet"
    if not path.exists():
        return pd.DataFrame(index=cal)
    h = pd.read_parquet(path).sort_values(["date", "hour"]).reset_index(drop=True)
    h = h[h["date"] <= SCREEN_END]
    f = ama_features(h["close"], "taiex_h")
    f = f[[c for c in f.columns if "_ama_" in c]]
    f["date"] = h["date"].to_numpy()
    daily = f.groupby("date").last()  # 收盤時（最後一根）的狀態
    return daily.reindex(cal).shift(1)


def fx_mid():
    fx = load("usdtwd")
    fx = fx[(fx["spot_buy"] > 0) & (fx["spot_sell"] > 0)]
    return ((fx["spot_buy"] + fx["spot_sell"]) / 2).groupby(fx["date"]).last().sort_index()


# ---------------------------------------------------------------- 主程式
def main():
    px, adj = adjusted_0050()
    cal = px.index
    taiex = prices("px_taiex")
    tsmc = prices("px_2330")

    p = pd.DataFrame(index=cal)
    # 目標：第 t 天開盤 → 第 t+x-1 天收盤
    for x in (1, 2, 5, 10, 20, 21, 63):
        p[f"ret_{x}"] = adj["close"].shift(-(x - 1)) / adj["open"] - 1
    park_var = np.log(px["high"] / px["low"]) ** 2 / (4 * np.log(2))
    for x in (1, 2, 5, 10, 20):  # 第 t ~ t+x-1 天 Parkinson 變異數平均，年化
        p[f"vol_{x}"] = np.sqrt(park_var.rolling(x).mean().shift(-(x - 1)) * 252)

    # 價格類特徵在第 t-1 天收盤算好，shift(1) 移到決策日 t
    opt = option_features(taiex["close"]).reindex(cal)
    for c in ("call_wall_dist", "tx_basis", "iv30", "days_to_expiry"):
        p[c] = opt[c].shift(1)
    logret = np.log(adj["close"]).diff()
    p["rv20"] = (logret.rolling(20).std() * np.sqrt(252)).shift(1)
    p["vrp"] = p["iv30"] - p["rv20"]

    p["tsmc_rev_accel"] = revenue_accel(cal)
    p["tsmc_bm"] = book_to_market(cal, tsmc["close"])
    p = p.join(fx_changes(cal))
    # AMA：0050 用第 t-1 天收盤；匯率用日期早於 t 的最後一筆
    p = p.join(ama_features(adj["close"], "etf0050").shift(1))
    fx_ama = ama_features(fx_mid(), "usdtwd")
    p = p.join(pd.DataFrame(fx_ama.reindex(cal - pd.Timedelta(days=1), method="ffill").values,
                            index=cal, columns=fx_ama.columns))
    p = p.join(taiex_hourly_features(cal))

    p = p[p.index <= SCREEN_END]
    OUT.mkdir(parents=True, exist_ok=True)
    p.to_parquet(OUT / "panel.parquet")
    print(p.describe().T[["count", "mean", "std", "min", "max"]].to_string())
    print("首筆有值日期：")
    print(p.apply(lambda s: s.first_valid_index()).to_string())


if __name__ == "__main__":
    main()
