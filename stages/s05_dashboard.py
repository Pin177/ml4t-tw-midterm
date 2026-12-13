"""策略進出場 dashboard（測試期）。

重建各輪選出的參數高原組合（兩個最佳化目標），在測試期重跑回測並記錄每個動作，
輸出單一 HTML：reports/dashboard/index.html（用瀏覽器直接打開）。
重跑的測試期總報酬必須和各輪 results.csv 一致，否則中止。

用法：python stages/s05_dashboard.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s04_windows as s4  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "dashboard" / "index.html"
VERSIONS = [("stack", "第 1 輪（A+B+C）"), ("r5_ridge", "第 5a 輪（ridge）"), ("r5_lgbm", "第 5b 輪（LightGBM）")]
OBJ_NAME = {"test_sharpe": "Sharpe", "test_excess": "超額報酬"}


def build_model(variant, panel, train, x, y, k):
    model = s4.VARIANTS[variant].get("model", "")
    if str(model).startswith("r5_"):
        return s4.TwoModel(panel, train, x, y, k, model)
    return s4.StackModel(panel, train, x, y, k)


def trades_from(events, rets, m, days):
    out, entry = [], None
    for i, act in events:
        if act == "buy":
            entry = i
        elif act in ("sell", "sell_close") and entry is not None:
            out.append((entry, i, act))
            entry = None
    if entry is not None:
        out.append((entry, len(days) - 1, "open"))
    rows = []
    for a, b, how in out:
        ret = float(np.prod(1 + rets[a:b + 1]) - 1)
        buy_raw = float(m["buy_adj"].iloc[a] / m["factor"].iloc[a])
        if how == "sell":
            sell_raw, sell_adj = float(m["sell_adj"].iloc[b] / m["factor"].iloc[b]), float(m["sell_adj"].iloc[b])
        elif how == "sell_close":
            sell_adj = float(m["sell_close_adj"].iloc[b])
            sell_raw = float(sell_adj * m["open"].iloc[b] / m["adj_open"].iloc[b])
        else:
            sell_adj = float(m["adj_close"].iloc[b])
            sell_raw = float(sell_adj * m["open"].iloc[b] / m["adj_open"].iloc[b])
        rows.append({
            "entry": str(days[a].date()), "exit": str(days[b].date()), "how": how,
            "buy_adj": float(m["buy_adj"].iloc[a]), "sell_adj": sell_adj,
            "buy_raw": round(buy_raw, 2), "sell_raw": round(sell_raw, 2),
            "days": int(b - a + (0 if how == "sell" else 1)), "ret": ret,
        })
    return rows


def main():
    panel = pd.read_parquet(s4.PANEL)
    mkt = s4.Market()
    cal = panel.index
    data = []
    for variant, vname in VERSIONS:
        s4.VARIANT = variant
        v = s4.VARIANTS[variant]
        sel = pd.read_csv(v["out"] / "selected.csv").query("kind == 'plateau'")
        res = pd.read_csv(v["out"] / "results.csv").query("kind == 'plateau' and period == 'test'")
        for w, start in s4.WINDOWS:
            per = s4.window_periods(cal, start)
            sw = sel[sel.window == w]
            models = {}
            for _, r in sw.iterrows():
                x, y, k, b, q, u = (int(r[c]) if c in r else 100 for c in s4.PARAMS)  # 第 1 輪沒有 u 欄，等於 u = 100
                key = (x, y, k)
                if key not in models:
                    mdl = build_model(variant, panel, per["train"], x, y, k)
                    models[key] = (mdl, mdl.predict(panel, per["test"]))
                mdl, pred = models[key]
                B, Q, U = s4.thresholds(mdl, b, q, u)
                ev = []
                rets_s, info = s4.backtest(mkt, pred["s"], B, Q, pred[f"c_{x}"], U, log=ev)
                st = s4.stats(rets_s)
                want = res[(res.window == w) & (res.objective == r.objective)].iloc[0]
                assert abs(st["total"] - want["total"]) < 1e-9, (variant, w, r.objective, st["total"], want["total"])
                days = rets_s.index
                m = mkt.df.loc[days]
                bh = s4.buy_and_hold(mkt, days)
                pos = np.zeros(len(days), dtype=int)
                for a, bb, how in [(t["entry"], t["exit"], t["how"]) for t in trades_from(ev, rets_s.to_numpy(), m, days)]:
                    ia, ib = days.get_loc(pd.Timestamp(a)), days.get_loc(pd.Timestamp(bb))
                    pos[ia:(ib if how == "sell" else ib + 1)] = 1
                eq, eqb = (1 + rets_s).cumprod(), (1 + bh).cumprod()
                data.append({
                    "version": vname, "window": w, "objective": OBJ_NAME[r.objective],
                    "params": {"x": x, "y": y, "b": b, "q": q},
                    "period": f"{days[0].date()} ~ {days[-1].date()}",
                    "dates": [str(d.date()) for d in days],
                    "close": m["adj_close"].round(4).tolist(),
                    "s": pred["s"].reindex(days).round(7).tolist(),
                    "B": float(B), "Q": float(Q), "pos": pos.tolist(),
                    "eq": (eq - 1).round(6).tolist(), "eq_bh": (eqb - 1).round(6).tolist(),
                    "dd": (eq / eq.cummax() - 1).round(6).tolist(), "dd_bh": (eqb / eqb.cummax() - 1).round(6).tolist(),
                    "events": [{"i": i, "act": a} for i, a in ev],
                    "trades": trades_from(ev, rets_s.to_numpy(), m, days),
                    "stats": {**{k2: float(v2) for k2, v2 in st.items()}, **{k2: float(v2) for k2, v2 in info.items()},
                              **{f"bh_{k2}": float(v2) for k2, v2 in s4.stats(bh).items()}},
                    "adj_buy": m["buy_adj"].round(4).tolist(), "adj_sell": m["sell_adj"].round(4).tolist(),
                })
                print(f"{vname} 視窗 {w} {OBJ_NAME[r.objective]}：測試期報酬 {st['total']:.2%}（與 results.csv 一致）")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    html = (Path(__file__).resolve().parent / "dashboard_template.html").read_text(encoding="utf-8")
    OUT.write_text(html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
