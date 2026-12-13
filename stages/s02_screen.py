"""依 docs/feature_spec.md 1.5 與 4.4 的規則篩選每個 feature。

輸出：
- reports/feature_screen.csv   每個檢定一列
- reports/feature_quintiles.csv 五分位條件平均
- reports/feature_subgroups.csv 結算週、除息季等分組
- reports/feature_correlation.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel.parquet"
REPORTS = ROOT / "reports"
SEED = 20261202
B = 2000
ALPHA = 0.05

# (feature, 目標, 預期方向 +1 / -1 / 0=不確定, 是否算入通過判斷)
TESTS = [
    ("call_wall_dist", "ret_1", 0),
    ("tsmc_bm", "ret_21", +1),
    ("tsmc_rev_accel", "ret_21", +1),
    ("usdtwd_chg_1", "ret_1", -1),
    ("usdtwd_chg_5", "ret_1", -1),
    ("usdtwd_chg_20", "ret_1", -1),
    ("tx_basis", "ret_1", 0),
    ("iv30", "ret_1", +1),
    ("rv20", "ret_1", +1),
    ("vrp", "ret_1", +1),
    ("iv30", "vol_1", +1),
    ("rv20", "vol_1", +1),
]
EXTRA = [  # 只報告，不算入檢定次數
    ("tsmc_bm", "ret_63", +1),
    ("tsmc_rev_accel", "ret_63", +1),
]
M = len(TESTS)


def rank(a):
    return a.argsort(axis=-1).argsort(axis=-1).astype(float)


def spearman(x, y):
    return np.corrcoef(rank(x), rank(y))[0, 1]


def block_bootstrap(x, y, block, rng):
    n = len(x)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(B, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(B, -1)[:, :n]
    rx, ry = rank(x[idx]), rank(y[idx])
    rx -= rx.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    return (rx * ry).sum(1) / np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))


def one_test(p, feat, label, sign, rng):
    d = p[[feat, label]].dropna()
    x, y = d[feat].to_numpy(), d[label].to_numpy()
    n = len(d)
    ic = spearman(x, y)
    boot20 = block_bootstrap(x, y, 20, rng)
    boot63 = block_bootstrap(x, y, 63, rng)
    lo, hi = np.quantile(boot20, [ALPHA / 2, 1 - ALPHA / 2])
    blo, bhi = np.quantile(boot20, [ALPHA / M / 2, 1 - ALPHA / M / 2])
    lo63, hi63 = np.quantile(boot63, [ALPHA / 2, 1 - ALPHA / 2])
    half = n // 2
    ic_a = spearman(x[:half], y[:half])
    ic_b = spearman(x[half:], y[half:])
    plac = p[[label]].assign(f=p[feat].shift(20)).dropna()
    ic_pl = spearman(plac["f"].to_numpy(), plac[label].to_numpy())
    # 命中率：feature 高於中位數時，目標方向是否和預期一致
    hit = np.nan
    if sign != 0:
        hit = np.mean(np.sign(y - np.median(y)) == sign * np.sign(x - np.median(x)))

    ci_ok = (lo > 0) if sign > 0 else (hi < 0) if sign < 0 else False
    bonf_ok = (blo > 0) if sign > 0 else (bhi < 0) if sign < 0 else False
    halves_ok = np.sign(ic_a) == np.sign(ic_b)
    placebo_ok = abs(ic_pl) < 0.5 * abs(ic)
    passed = bool(sign != 0 and ci_ok and halves_ok and placebo_ok)
    return {
        "feature": feat, "label": label, "expected_sign": {1: "+", -1: "-", 0: "不確定"}[sign],
        "start": d.index[0].date(), "end": d.index[-1].date(), "n": n,
        "ic": ic, "ci_lo": lo, "ci_hi": hi, "ci_lo_bonf": blo, "ci_hi_bonf": bhi,
        "ci_lo_block63": lo63, "ci_hi_block63": hi63,
        "ic_first_half": ic_a, "ic_second_half": ic_b, "ic_placebo": ic_pl, "hit_rate": hit,
        "rule1_ci": ci_ok, "rule2_halves": halves_ok, "rule3_placebo": placebo_ok,
        "pass": passed, "pass_bonferroni": bool(passed and bonf_ok),
    }


def quintiles(p, feat, label):
    d = p[[feat, label]].dropna()
    q = pd.qcut(d[feat].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    g = d.groupby(q, observed=True)[label].agg(["mean", "count"])
    return [{"feature": feat, "label": label, "quintile": int(k), "mean": v["mean"], "count": int(v["count"])}
            for k, v in g.iterrows()]


def subgroups(p):
    rows = []
    groups = {
        "call_wall_dist": {"結算週(到期<=7天)": p["days_to_expiry"] <= 7, "非結算週": p["days_to_expiry"] > 7},
        "tx_basis": {"6-8月除息季": p.index.month.isin([6, 7, 8]), "其他月份": ~p.index.month.isin([6, 7, 8])},
    }
    for feat, gs in groups.items():
        for name, mask in gs.items():
            d = p.loc[mask, [feat, "ret_1"]].dropna()
            rows.append({"feature": feat, "label": "ret_1", "group": name, "n": len(d),
                         "ic": spearman(d[feat].to_numpy(), d["ret_1"].to_numpy())})
    return rows


def main():
    p = pd.read_parquet(PANEL)
    assert p.index.max() <= pd.Timestamp("2021-12-31")
    rng = np.random.default_rng(SEED)
    res = [one_test(p, f, l, s, rng) | {"counted": True} for f, l, s in TESTS]
    res += [one_test(p, f, l, s, rng) | {"counted": False} for f, l, s in EXTRA]
    res = pd.DataFrame(res)
    REPORTS.mkdir(exist_ok=True)
    res.to_csv(REPORTS / "feature_screen.csv", index=False)

    qs = [r for f, l, _ in TESTS + EXTRA for r in quintiles(p, f, l)]
    pd.DataFrame(qs).to_csv(REPORTS / "feature_quintiles.csv", index=False)
    pd.DataFrame(subgroups(p)).to_csv(REPORTS / "feature_subgroups.csv", index=False)
    feats = sorted({f for f, _, _ in TESTS})
    p[feats].corr(method="spearman").to_csv(REPORTS / "feature_correlation.csv")

    cols = ["feature", "label", "expected_sign", "n", "ic", "ci_lo", "ci_hi", "ic_first_half",
            "ic_second_half", "ic_placebo", "rule1_ci", "rule2_halves", "rule3_placebo", "pass", "pass_bonferroni"]
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(res[cols].to_string(index=False))


if __name__ == "__main__":
    main()
