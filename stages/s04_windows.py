"""三個獨立 8 年視窗的模型訓練、參數最佳化與回測（docs/methodology.md 第 6–11 節）。

用法：
    python stages/s04_windows.py --until test      # 只跑到測試期（不看段內 holdout）
    python stages/s04_windows.py --until holdout   # 三個視窗一次跑完，含段內 holdout

輸出（reports/windows/）：
    trial_log.csv        每個視窗 × 每組參數的測試期成績與高原分數
    selected.csv         每個視窗 × 每個目標選出的參數
    results.csv          選出參數在測試期、段內 holdout 的回測成績與買進持有對照
    model_metrics.csv    模型 A、B、C 與對照組在各時期的預測表現
"""
import argparse
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s01_features import adjusted_0050, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel.parquet"
# 版本（輪次、輸出資料夾、C 是否只用 feature、x 候選、收盤賣門檻 u 候選；u = 100 代表永遠開盤賣）
W = ROOT / "reports" / "windows"
VARIANTS = {
    "stack": dict(round="1", out=W, c_only=False, xs=(1, 2), us=(100,)),
    "c_only": dict(round="2", out=W / "round2_c_only", c_only=True, xs=(1, 2), us=(100,)),
    "r3_stack": dict(round="3a", out=W / "round3a_exit_stack", c_only=False, xs=(1,), us=(50, 70, 90, 100)),
    "r3_c_only": dict(round="3b", out=W / "round3b_exit_c_only", c_only=True, xs=(1,), us=(50, 70, 90, 100)),
    # 第 4 輪：完整 22 個 feature（k = 0 代表兩種 AMA 天數都放入），C 用 Elastic Net
    "r4_enet": dict(round="4", out=W / "round4_enet", c_only=True, xs=(1, 2), us=(100,), ks=(0,), model="enet"),
    # 第 5 輪：1 日模型與 y 日模型各用自己的 feature（規格書第 10 節），目標 1%/99% 截尾
    "r5_ridge": dict(round="5a", out=W / "round5a_ridge", c_only=True, xs=(1,), us=(100,), ks=(1,), model="r5_ridge"),
    "r5_lgbm": dict(round="5b", out=W / "round5b_lgbm", c_only=True, xs=(1,), us=(100,), ks=(1,), model="r5_lgbm"),
    # 第 6 輪：第 5 輪＋1.5 × 5 日 ATR 停損（methodology 9.8）
    "r6_ridge": dict(round="6a", out=W / "round6a_ridge_stop", c_only=True, xs=(1,), us=(100,), ks=(1,),
                     model="r5_ridge", stop=1.5),
    "r6_lgbm": dict(round="6b", out=W / "round6b_lgbm_stop", c_only=True, xs=(1,), us=(100,), ks=(1,),
                    model="r5_lgbm", stop=1.5),
    # 單一指標：只用台指期價差（branch etf0050-basis，methodology 9.9）
    "basis": dict(round="B1", out=W / "basis_only", c_only=True, xs=(1,), ys=(5,), us=(100,), ks=(1,), model="basis"),
}
ATR_N = 5

# 第 5 輪的 feature（規格書第 10 節）
R5_X_COLS = ["tx_basis", "taiex_h_ama_slope_1", "usdtwd_ama_acc_1", "etf0050_ama_slope_1", "taiex_h_ama_acc_1"]
R5_Y_COLS = ["tx_basis", "usdtwd_ama_slope_1", "usdtwd_chg_20", "etf0050_ama_slope_1"]
WINSOR = (1, 99)
# LightGBM 固定的保守參數；樹的數量在訓練期內層折選
LGBM_FIXED = dict(max_depth=3, num_leaves=7, learning_rate=0.05, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=20261208, verbose=-1, n_jobs=1)
LGBM_TREES = [50, 100, 200, 400]
VARIANT = "c_only"  # 目前的基準版本：第 2 輪（2026-12-03 研究者決定改回）
PARAMS = ["x", "y", "k", "b", "q", "u"]

WINDOWS = [(1, 2006), (2, 2010), (3, 2014)]  # 每個視窗 8 個日曆年
WINDOW_YEARS = 8
SPLIT = (0.6, 0.2, 0.2)
N_INNER = 5
LAMBDAS = [0.001, 0.01, 0.1, 1, 10, 100, 1000]

YS = (5, 10, 20)
BS, QS = (60, 65, 70, 80, 90), (20, 30, 40, 50, 60)
MIN_BUYS = 5

COMMISSION, SELL_TAX, SLIP_TICKS = 0.001425, 0.001, 2


def feature_cols(k):
    if k == 0:  # 第 4 輪完整版
        return ["tx_basis", "iv30", "rv20", "vrp", "usdtwd_chg_1", "usdtwd_chg_5", "usdtwd_chg_20", "usdtwd_er",
                "etf0050_er", "tsmc_rev_accel"] + [
            f"{p}_{kind}_{kk}" for p in ("usdtwd_ama", "etf0050_ama", "taiex_h_ama")
            for kind in ("slope", "acc") for kk in (1, 5)]
    return ["tx_basis", "iv30", "rv20", "vrp", "usdtwd_chg_1", "usdtwd_chg_5", "usdtwd_chg_20",
            f"usdtwd_ama_slope_{k}", "usdtwd_er", f"etf0050_ama_slope_{k}", "etf0050_er", "tsmc_rev_accel"]


# ============================================================ 視窗切分
def window_periods(cal, start_year):
    days = cal[(cal >= pd.Timestamp(start_year, 1, 1)) & (cal < pd.Timestamp(start_year + WINDOW_YEARS, 1, 1))]
    n = len(days)
    a, b = int(round(n * SPLIT[0])), int(round(n * (SPLIT[0] + SPLIT[1])))
    return {"train": days[:a], "test": days[a:b], "holdout": days[b:]}


# ============================================================ 模型
class ENet:
    """Elastic Net：feature 標準化、目標除以訓練期標準差後再配適，預測時乘回來。"""

    def __init__(self, alpha, l1):
        self.alpha, self.l1 = alpha, l1

    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        self.ysd = y.std() or 1.0
        self.m = ElasticNet(alpha=self.alpha, l1_ratio=self.l1, max_iter=20000).fit(self.sc.transform(X), y / self.ysd)
        self.coef_ = self.m.coef_
        return self

    def predict(self, X):
        return self.m.predict(self.sc.transform(X)) * self.ysd


ENET_ALPHAS = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
ENET_L1 = [0.1, 0.5, 0.9]


def enet_select(X, y, folds):
    """依內層折的樣本外均方誤差挑 (alpha, l1_ratio)；回傳參數字串、樣本外預測、用整個訓練期配適的模型。"""
    best = None
    for l1, a in itertools.product(ENET_L1, ENET_ALPHAS):
        oof = np.full(len(y), np.nan)
        for tr, te in folds:
            oof[te] = ENet(a, l1).fit(X[tr], y[tr]).predict(X[te])
        loss = np.mean((oof - y) ** 2)
        if best is None or loss < best[0]:
            best = (loss, a, l1, oof)
    _, a, l1, oof = best
    return f"a={a},l1={l1}", oof, ENet(a, l1).fit(X, y)


def ridge(lam):
    return make_pipeline(StandardScaler(), Ridge(alpha=lam))


def logit(lam):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1 / lam, max_iter=2000))


def inner_folds(n, gap):
    """訓練期切 N_INNER 段連續區塊；每段前後各刪 gap 列，避免目標重疊。"""
    edges = np.linspace(0, n, N_INNER + 1).astype(int)
    for s, e in zip(edges[:-1], edges[1:]):
        tr = np.r_[0:max(s - gap, 0), min(e + gap, n):n]
        yield tr, np.arange(s, e)


def cv_select(make, X, y, folds, classify):
    """依內層折的樣本外損失挑 λ，回傳 (λ, 該 λ 的樣本外預測)。"""
    best = None
    for lam in LAMBDAS:
        oof = np.full(len(y), np.nan)
        for tr, te in folds:
            m = make(lam).fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1] if classify else m.predict(X[te])
        if classify:
            p = np.clip(oof, 1e-6, 1 - 1e-6)
            loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        else:
            loss = np.mean((oof - y) ** 2)
        if best is None or loss < best[0]:
            best = (loss, lam, oof)
    return best[1], best[2]


class StackModel:
    """一組 (x, y, k) 在一個視窗訓練期上的 A、B、C 模型（methodology 6.1）。"""

    def __init__(self, panel, train_days, x, y, k):
        self.x, self.y, self.k = x, y, k
        self.cols = feature_cols(k)
        d = panel.loc[train_days]
        # 訓練期最後 y-1 天的目標會跨進測試期，刪除
        d = d.iloc[: len(d) - (y - 1)] if y > 1 else d
        need = self.cols + [f"ret_{x}", f"ret_{y}", f"vol_{x}", f"vol_{y}"]
        d = d.dropna(subset=need)
        self.train_index = d.index
        X = d[self.cols].to_numpy()
        folds = list(inner_folds(len(d), y))
        self.lams, self.final, oof_ab = {}, {}, {}
        for h in (x, y):
            up = (d[f"ret_{h}"] > 0).astype(int).to_numpy()
            lv = np.log(np.maximum(d[f"vol_{h}"].to_numpy(), 0.01))
            lam_a, oof_ab[f"pa_{h}"] = cv_select(logit, X, up, folds, True)
            lam_b, oof_ab[f"vb_{h}"] = cv_select(ridge, X, lv, folds, False)
            self.final[f"pa_{h}"] = logit(lam_a).fit(X, up)
            self.final[f"vb_{h}"] = ridge(lam_b).fit(X, lv)
            self.lams[f"A{h}"], self.lams[f"B{h}"] = lam_a, lam_b
        # C：A、B 的樣本外預測 + feature
        Xc = np.column_stack([X] + [oof_ab[c] for c in self.c_inputs])
        self.c_oof = {}
        for h in (x, y):
            r = d[f"ret_{h}"].to_numpy()
            if VARIANTS[VARIANT].get("model") == "enet":
                lam_c, self.c_oof[h], self.final[f"c_{h}"] = enet_select(Xc, r, folds)
            else:
                lam_c, self.c_oof[h] = cv_select(ridge, Xc, r, folds, False)
                self.final[f"c_{h}"] = ridge(lam_c).fit(Xc, r)
            self.lams[f"C{h}"] = lam_c
        # 第 4 輪：所有 C 係數都是 0 時沒有訊號，不交易
        if VARIANTS[VARIANT].get("model") == "enet" and all(
                not np.any(self.final[f"c_{h}"].coef_) for h in (x, y)):
            self.no_signal = True
        # 門檻基準：訓練期樣本外 s
        self.s_oof = self.c_oof[y] - self.c_oof[x]

    no_signal = False

    def coefficients(self):
        """C 的係數（feature 已標準化，目標除以訓練期標準差），供第 4 輪記錄權重。"""
        names = self.cols + self.c_inputs
        return {h: pd.Series(self.final[f"c_{h}"].coef_, index=names) for h in (self.x, self.y)}

    @property
    def ab_cols(self):
        return [f"pa_{self.x}", f"pa_{self.y}", f"vb_{self.x}", f"vb_{self.y}"]

    @property
    def c_inputs(self):
        """C 的額外輸入：c_only 版本不用 A、B（A、B 仍訓練，只用於對照組與報表）。"""
        return [] if VARIANTS[VARIANT]["c_only"] else self.ab_cols

    def predict(self, panel, days):
        d = panel.loc[days].dropna(subset=self.cols)
        X = d[self.cols].to_numpy()
        ab = {c: (self.final[c].predict_proba(X)[:, 1] if c.startswith("pa") else self.final[c].predict(X))
              for c in self.ab_cols}
        Xc = np.column_stack([X] + [ab[c] for c in self.c_inputs])
        out = pd.DataFrame(index=d.index)
        for h in (self.x, self.y):
            out[f"c_{h}"] = self.final[f"c_{h}"].predict(Xc)
            # 對照組：(2p-1) × 預期幅度
            out[f"base_{h}"] = (2 * ab[f"pa_{h}"] - 1) * np.exp(ab[f"vb_{h}"]) * np.sqrt(h / 252)
            out[f"pa_{h}"], out[f"vb_{h}"] = ab[f"pa_{h}"], ab[f"vb_{h}"]
        out["s"] = np.nan if self.no_signal else out[f"c_{self.y}"] - out[f"c_{self.x}"]
        out["s_base"] = out[f"base_{self.y}"] - out[f"base_{self.x}"]
        return out


class TwoModel:
    """第 5 輪：1 日模型、y 日模型各自的 feature；預測報酬，s = Ĉ_y − Ĉ_1。

    目標以訓練期報酬的 1%／99% 分位截尾後再配適（只用於訓練，回測用真實報酬）。
    """

    no_signal = False

    def __init__(self, panel, train_days, x, y, k, kind):
        self.x, self.y, self.k, self.kind = x, y, k, kind
        self.hcols = {x: R5_X_COLS, y: R5_Y_COLS}
        self.cols = sorted(set(R5_X_COLS) | set(R5_Y_COLS))
        d = panel.loc[train_days]
        d = d.iloc[: len(d) - (y - 1)] if y > 1 else d
        d = d.dropna(subset=self.cols + [f"ret_{x}", f"ret_{y}"])
        self.train_index = d.index
        folds = list(inner_folds(len(d), y))
        self.lams, self.final, self.c_oof, self.clip = {}, {}, {}, {}
        for h in (x, y):
            X = d[self.hcols[h]].to_numpy()
            raw = d[f"ret_{h}"].to_numpy()
            lo, hi = np.percentile(raw, WINSOR)
            self.clip[h] = (lo, hi)
            r = np.clip(raw, lo, hi)
            if kind == "r5_ridge":
                lam, self.c_oof[h] = cv_select(ridge, X, r, folds, False)
                self.final[f"c_{h}"] = ridge(lam).fit(X, r)
            else:
                lam, self.c_oof[h] = lgbm_select(X, r, folds)
                self.final[f"c_{h}"] = lgbm(lam).fit(X, r)
            self.lams[f"C{h}"] = lam
        self.s_oof = self.c_oof[y] - self.c_oof[x]

    def coefficients(self):
        """ridge：標準化後的係數；LightGBM：feature 重要性（分裂增益占比）。"""
        out = {}
        for h in (self.x, self.y):
            m = self.final[f"c_{h}"]
            if self.kind == "r5_ridge":
                v = m[-1].coef_
            else:
                g = m.booster_.feature_importance(importance_type="gain")
                v = g / g.sum() if g.sum() > 0 else g
            out[h] = pd.Series(v, index=self.hcols[h])
        return out

    def predict(self, panel, days):
        d = panel.loc[days].dropna(subset=self.cols)
        out = pd.DataFrame(index=d.index)
        for h in (self.x, self.y):
            out[f"c_{h}"] = self.final[f"c_{h}"].predict(d[self.hcols[h]].to_numpy())
            out[f"base_{h}"] = out[f"pa_{h}"] = out[f"vb_{h}"] = np.nan
        out["s"] = out[f"c_{self.y}"] - out[f"c_{self.x}"]
        out["s_base"] = np.nan
        return out


class BasisSignal:
    """不訓練模型：訊號 s = −台指期價差（逆價差越深，s 越高）。

    門檻基準：訓練期每天 s 的分位數（沒有配適，不需要樣本外預測）。
    y 只用於報表中的 IC（s 對 5 日報酬），不影響交易。
    """

    no_signal = False

    def __init__(self, panel, train_days, x, y, k):
        self.x, self.y, self.k = x, y, k
        self.cols = ["tx_basis"]
        d = panel.loc[train_days].dropna(subset=self.cols)
        self.train_index = d.index
        self.s_oof = -d["tx_basis"].to_numpy()
        self.c_oof = {x: np.full(len(d), np.nan)}
        self.lams = {}

    def predict(self, panel, days):
        d = panel.loc[days].dropna(subset=self.cols)
        out = pd.DataFrame(index=d.index)
        for h in (self.x, self.y):
            out[f"c_{h}"] = -d["tx_basis"] if h == self.y else np.nan
            out[f"base_{h}"] = out[f"pa_{h}"] = out[f"vb_{h}"] = np.nan
        out["s"] = -d["tx_basis"]
        out["s_base"] = np.nan
        return out


def lgbm(n_trees):
    import lightgbm
    return lightgbm.LGBMRegressor(n_estimators=n_trees, **LGBM_FIXED)


def lgbm_select(X, y, folds):
    best = None
    for n in LGBM_TREES:
        oof = np.full(len(y), np.nan)
        for tr, te in folds:
            oof[te] = lgbm(n).fit(X[tr], y[tr]).predict(X[te])
        loss = np.mean((oof - y) ** 2)
        if best is None or loss < best[0]:
            best = (loss, n, oof)
    return best[1], best[2]


# ============================================================ 回測
def tick(price):
    return np.where(price < 50, 0.01, 0.05)


def limit_prices(raw, ref_prev):
    """漲跌停價：前一日收盤（除息日用參考價）× (1 ± 幅度)，依升降單位取整。"""
    pct = np.where(raw.index < pd.Timestamp("2015-06-01"), 0.07, 0.10)
    up_raw, dn_raw = ref_prev * (1 + pct), ref_prev * (1 - pct)
    up = np.floor(up_raw / tick(up_raw) + 1e-9) * tick(up_raw)
    dn = np.ceil(dn_raw / tick(dn_raw) - 1e-9) * tick(dn_raw)
    return up, dn


class Market:
    def __init__(self):
        raw, adj = adjusted_0050()
        div = load("div_0050").set_index("date")
        prev_close = raw["close"].shift(1)
        ref = prev_close.copy()
        common = ref.index.intersection(div.index)
        ref.loc[common] = div.loc[common, "after_price"]  # 除息日用參考價
        up, dn = limit_prices(raw, ref.to_numpy())
        self.df = pd.DataFrame({
            "open": raw["open"], "adj_open": adj["open"], "adj_close": adj["close"],
            "lim_up": (np.abs(raw["open"] - up) < 1e-6), "lim_dn": (np.abs(raw["open"] - dn) < 1e-6),
            "lim_dn_close": (np.abs(raw["close"] - dn) < 1e-6),
        })
        self.df["factor"] = self.df["adj_open"] / self.df["open"]
        t = tick(raw["open"].to_numpy())
        self.df["buy_adj"] = (raw["open"] + SLIP_TICKS * t) * self.df["factor"]
        self.df["sell_adj"] = (raw["open"] - SLIP_TICKS * t) * self.df["factor"]
        tc = tick(raw["close"].to_numpy())
        self.df["sell_close_adj"] = (raw["close"] - SLIP_TICKS * tc) * adj["close"] / raw["close"]
        # 第 6 輪停損用：還原後的高低價、跌停價，與前一天為止的 5 日 ATR（還原價計算，除息不產生假波動）
        pc = adj["close"].shift(1)
        trange = pd.concat([adj["high"] - adj["low"], (adj["high"] - pc).abs(), (adj["low"] - pc).abs()], axis=1).max(axis=1)
        self.df["atr_prev"] = trange.rolling(ATR_N).mean().shift(1)
        self.df["adj_low"] = adj["low"]
        self.df["dn_adj"] = dn * self.df["factor"]


def backtest(mkt, s, B, Q, c1=None, U=np.inf, log=None, stop_k=None):
    """s：時期內每日訊號（index = 決策日）。回傳每日報酬與統計。
    c1、U：第 3 輪出場時機。要賣出（s < Q）時，若今天預期報酬 c1 > U，抱到收盤再賣；否則開盤賣。
    log：給 list 時記錄每個動作 (日序, 動作)，供 dashboard 使用，不影響計算。
    stop_k：第 6 輪停損。停損價 = 買進成交價（還原）− stop_k × 前一天為止的 5 日 ATR，進場後固定不動。
      進場隔天起，若當天沒有因訊號開盤賣出：開盤價 ≤ 停損價 → 開盤賣；否則盤中最低價 ≤ 停損價 → 以停損價減 2 檔成交。
      成交價不高於跌停價時視為賣不掉（跌停），隔天再判斷。"""
    ev = log.append if log is not None else (lambda e: None)
    m = mkt.df.loc[s.index]
    sv = s.to_numpy()
    c1v = c1.reindex(s.index).to_numpy() if c1 is not None else np.full(len(sv), -np.inf)
    sc, ldc = m["sell_close_adj"].to_numpy(), m["lim_dn_close"].to_numpy()
    close_sells = 0
    o_b, o_s, c = m["buy_adj"].to_numpy(), m["sell_adj"].to_numpy(), m["adj_close"].to_numpy()
    lu, ld = m["lim_up"].to_numpy(), m["lim_dn"].to_numpy()
    n = len(sv)
    rets = np.zeros(n)
    long, buys, blocked, days_long, stops = False, 0, 0, 0, 0
    if stop_k is not None:
        atr, ao, al = m["atr_prev"].to_numpy(), m["adj_open"].to_numpy(), m["adj_low"].to_numpy()
        fac, dna = m["factor"].to_numpy(), m["dn_adj"].to_numpy()
        stop_px = np.nan
    prev_c = np.nan
    for i in range(n):
        if not long and sv[i] > B:
            if lu[i]:
                blocked += 1
                ev((i, "buy_blocked"))
            else:
                ev((i, "buy"))
                long, buys = True, buys + 1
                if stop_k is not None:
                    stop_px = o_b[i] - stop_k * atr[i]
                rets[i] = (1 - COMMISSION) * c[i] / o_b[i] - 1
                prev_c = c[i]
                days_long += 1
                continue
        elif long and sv[i] < Q and c1v[i] > U:
            if ldc[i]:  # 收盤跌停賣不掉，照常計算今天損益，隔天再判斷
                blocked += 1
                ev((i, "sell_blocked"))
            else:
                ev((i, "sell_close"))
                long, close_sells = False, close_sells + 1
                rets[i] = sc[i] / prev_c * (1 - COMMISSION - SELL_TAX) - 1
                days_long += 1  # 收盤才賣，當天整天都持有
                continue
        elif long and sv[i] < Q:
            if ld[i]:
                blocked += 1
                ev((i, "sell_blocked"))
            else:
                ev((i, "sell"))
                long = False
                rets[i] = o_s[i] / prev_c * (1 - COMMISSION - SELL_TAX) - 1
                continue
        if long and stop_k is not None and (ao[i] <= stop_px or al[i] <= stop_px):
            fill = o_s[i] if ao[i] <= stop_px else (stop_px / fac[i] - SLIP_TICKS * tick(stop_px / fac[i])) * fac[i]
            if fill <= dna[i] + 1e-9:
                blocked += 1
                ev((i, "stop_blocked"))
            else:
                ev((i, "stop", float(fill)))
                long, stops = False, stops + 1
                rets[i] = fill / prev_c * (1 - COMMISSION - SELL_TAX) - 1
                continue
        if long:
            rets[i] = c[i] / prev_c - 1
            prev_c = c[i]
            days_long += 1
    return pd.Series(rets, index=s.index), {"buys": buys, "blocked": blocked, "exposure": days_long / n,
                                            "close_sells": close_sells, **({"stops": stops} if stop_k is not None else {})}


def buy_and_hold(mkt, days):
    m = mkt.df.loc[days]
    c = m["adj_close"].to_numpy()
    r = np.empty(len(c))
    r[0] = (1 - COMMISSION) * c[0] / m["buy_adj"].iloc[0] - 1
    r[1:] = c[1:] / c[:-1] - 1
    return pd.Series(r, index=days)


def stats(r):
    eq = (1 + r).cumprod()
    total = eq.iloc[-1] - 1
    sd = r.std()
    return {
        "total": total,
        "annual": (1 + total) ** (252 / len(r)) - 1,
        "sharpe": r.mean() / sd * np.sqrt(252) if sd > 0 else 0.0,
        "mdd": (eq / eq.cummax() - 1).min(),
    }


# ============================================================ 參數高原
def neighbours(combo, grid):
    """只有一個參數差一格的組合（methodology 9.3）。"""
    out = []
    for i, values in enumerate(grid):
        j = values.index(combo[i])
        for jj in (j - 1, j + 1):
            if 0 <= jj < len(values) and jj != j:
                c = list(combo)
                c[i] = values[jj]
                if c[PARAMS.index("q")] < c[PARAMS.index("b")]:
                    out.append(tuple(c))
    return out


def plateau(trials, objective):
    v = VARIANTS[VARIANT]
    grid = [list(v["xs"]), list(v.get("ys", YS)), list(v.get("ks", (1, 5))), list(BS), list(QS), list(v["us"])]
    key = trials.set_index(PARAMS)
    rows = []
    for combo, r in key.iterrows():
        nb = [n for n in neighbours(combo, grid) if n in key.index]
        vals = key.loc[nb, objective].to_numpy() if nb else np.array([])
        allv = np.r_[r[objective], vals]
        rows.append({"plateau": allv.mean(), "nb_min": vals.min() if len(vals) else np.nan,
                     "nb_std": vals.std() if len(vals) else np.nan, "n_nb": len(vals)})
    return pd.DataFrame(rows, index=key.index).reset_index()


def choose(trials, objective):
    p = plateau(trials, objective)
    t = trials.merge(p, on=PARAMS)
    ok = t[t["buys"] >= MIN_BUYS]
    if ok.empty:
        return None, None, t
    best_plateau = ok.sort_values(["plateau", "buys"], ascending=False).iloc[0]
    best_point = ok.sort_values([objective, "buys"], ascending=False).iloc[0]
    return best_plateau, best_point, t


# ============================================================ 主流程
def model_metrics(pred, panel, model, period, w):
    rows = []
    d = pred.join(panel[[f"ret_{model.x}", f"ret_{model.y}"]])
    for h in (model.x, model.y):
        dd = d.dropna(subset=[f"ret_{h}"])
        if len(dd) < 30:
            continue
        r = dd[f"ret_{h}"]
        rows.append({
            "window": w, "period": period, "x": model.x, "y": model.y, "k": model.k, "horizon": h, "n": len(dd),
            "auc_A": auc(dd[f"pa_{h}"].to_numpy(), (r > 0).to_numpy()),
            "ic_B": spearman(dd[f"vb_{h}"], panel.loc[dd.index, f"vol_{h}"]),
            "ic_C": spearman(dd[f"c_{h}"], r), "ic_base": spearman(dd[f"base_{h}"], r),
            "hit_C": np.mean(np.sign(dd[f"c_{h}"]) == np.sign(r)),
        })
    dd = d.dropna(subset=[f"ret_{model.x}", f"ret_{model.y}"])
    if len(dd) >= 30:
        realized = dd[f"ret_{model.y}"] - dd[f"ret_{model.x}"]
        rows.append({"window": w, "period": period, "x": model.x, "y": model.y, "k": model.k, "horizon": "y-x",
                     "n": len(dd), "ic_C": spearman(dd["s"], realized), "ic_base": spearman(dd["s_base"], realized)})
    return rows


def thresholds(mdl, b, q, u):
    """門檻都以訓練期樣本外預測的分位數換算；u = 100 代表永遠開盤賣。"""
    U = np.inf if u >= 100 else np.percentile(mdl.c_oof[mdl.x], u)
    return np.percentile(mdl.s_oof, b), np.percentile(mdl.s_oof, q), U


def spearman(a, b):
    return pd.Series(np.asarray(a)).corr(pd.Series(np.asarray(b)), method="spearman")


def auc(score, label):
    label = label.astype(bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = pd.Series(score).rank().to_numpy()
    return (ranks[label].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def run(until):
    v = VARIANTS[VARIANT]
    ROUND, OUT = v["round"], v["out"]
    panel = pd.read_parquet(PANEL)
    assert panel.index.max() <= pd.Timestamp("2021-12-31")
    mkt = Market()
    cal = panel.index
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    trial_rows, sel_rows, res_rows, met_rows, coef_rows = [], [], [], [], []

    for w, start in WINDOWS:
        per = window_periods(cal, start)
        print(f"視窗 {w}: 訓練 {per['train'][0].date()}~{per['train'][-1].date()}  "
              f"測試 {per['test'][0].date()}~{per['test'][-1].date()}  "
              f"holdout {per['holdout'][0].date()}~{per['holdout'][-1].date()}", flush=True)
        models, test_pred = {}, {}
        bh_test = stats(buy_and_hold(mkt, per["test"]))
        rows = []
        for x, y, k in itertools.product(v["xs"], v.get("ys", YS), v.get("ks", (1, 5))):
            if v.get("model") == "basis":
                mdl = BasisSignal(panel, per["train"], x, y, k)
            elif str(v.get("model", "")).startswith("r5_"):
                mdl = TwoModel(panel, per["train"], x, y, k, v["model"])
            else:
                mdl = StackModel(panel, per["train"], x, y, k)
            models[(x, y, k)] = mdl
            if v.get("model") in ("enet", "r5_ridge", "r5_lgbm"):
                for h, cs in mdl.coefficients().items():
                    for f, cval in cs.items():
                        coef_rows.append({"window": w, "x": x, "y": y, "horizon": h, "feature": f, "coef": cval,
                                          "params": mdl.lams[f"C{h}"], "no_signal": mdl.no_signal})
            pred = mdl.predict(panel, per["test"])
            test_pred[(x, y, k)] = pred
            met_rows += model_metrics(mdl.predict(panel, per["train"]), panel, mdl, "train(in-sample)", w)
            met_rows += model_metrics(pred, panel, mdl, "test", w)
            for b, q, u in itertools.product(BS, QS, v["us"]):
                if q >= b:
                    continue
                B, Q, U = thresholds(mdl, b, q, u)
                r, info = backtest(mkt, pred["s"], B, Q, pred[f"c_{x}"], U, stop_k=v.get("stop"))
                st = stats(r)
                rows.append({"round": ROUND, "commit": commit, "window": w, "x": x, "y": y, "k": k, "b": b, "q": q,
                             "u": u, "B": B, "Q": Q, "U": U, **{f"lam_{kk}": lv for kk, lv in mdl.lams.items()},
                             "test_sharpe": st["sharpe"], "test_excess": st["total"] - bh_test["total"],
                             "test_total": st["total"], **info})
            print(f"  模型 x={x} y={y} k={k} 完成", flush=True)
        trials = pd.DataFrame(rows)

        for objective in ("test_sharpe", "test_excess"):
            best_p, best_pt, scored = choose(trials, objective)
            trials = trials.merge(scored[PARAMS + ["plateau", "nb_min", "nb_std"]]
                                  .rename(columns={"plateau": f"plateau_{objective}", "nb_min": f"nbmin_{objective}",
                                                   "nb_std": f"nbstd_{objective}"}),
                                  on=PARAMS)
            for kind, best in (("plateau", best_p), ("single_best", best_pt)):
                if best is None:
                    continue
                combo = tuple(int(best[c]) for c in PARAMS)
                sel_rows.append({"window": w, "objective": objective, "kind": kind,
                                 **dict(zip(PARAMS, combo)),
                                 "plateau_score": best["plateau"], "own_score": best[objective],
                                 "nb_min": best["nb_min"], "nb_std": best["nb_std"], "test_buys": best["buys"]})
                mdl = models[combo[:3]]
                B, Q, U = thresholds(mdl, *combo[3:])
                periods = ["test"] + (["holdout"] if until == "holdout" else [])
                for period in periods:
                    pred = test_pred[combo[:3]] if period == "test" else mdl.predict(panel, per["holdout"])
                    r, info = backtest(mkt, pred["s"], B, Q, pred[f"c_{mdl.x}"], U, stop_k=v.get("stop"))
                    bh = stats(buy_and_hold(mkt, per[period]))
                    st = stats(r)
                    res_rows.append({"window": w, "objective": objective, "kind": kind, "period": period,
                                     "start": per[period][0].date(), "end": per[period][-1].date(),
                                     **dict(zip(PARAMS, combo)),
                                     **st, **info, "turnover_per_year": info["buys"] * 2 * 252 / len(r),
                                     "bh_total": bh["total"], "bh_sharpe": bh["sharpe"], "bh_mdd": bh["mdd"],
                                     "excess": st["total"] - bh["total"]})
                    if period == "holdout" and kind == "plateau":
                        met_rows += model_metrics(pred, panel, mdl, "holdout", w)
        trial_rows.append(trials)

    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "" if until == "holdout" else "_testonly"
    pd.concat(trial_rows).to_csv(OUT / f"trial_log{suffix}.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / f"selected{suffix}.csv", index=False)
    pd.DataFrame(res_rows).to_csv(OUT / f"results{suffix}.csv", index=False)
    pd.DataFrame(met_rows).drop_duplicates().to_csv(OUT / f"model_metrics{suffix}.csv", index=False)
    if coef_rows:
        pd.DataFrame(coef_rows).to_csv(OUT / f"coefficients{suffix}.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.4f}".format):
        print(pd.DataFrame(sel_rows).to_string(index=False))
        print(pd.DataFrame(res_rows).drop(columns=["start", "end"]).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", choices=["test", "holdout"], required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), default="c_only")
    a = ap.parse_args()
    VARIANT = a.variant
    run(a.until)
