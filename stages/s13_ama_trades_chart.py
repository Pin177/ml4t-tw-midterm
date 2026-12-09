"""B3 進出場圖：reports/basis_ama/trades_chart.html（Plotly）。
加 --nostop → B4（只用 AMA 出場）：reports/basis_ama_nostop/trades_chart.html。

上圖：0050 還原價 K 線、AMA、持有期間的停損價、進場 ▲ / 出場 ▼（顏色 = 該筆賺或賠）。
下圖：台指期價差（觀察日）與 20 日布林通道，跌破下軌的日子標點。
背景分訓練／測試／段內 holdout。選單切換視窗與停損版本（參數用 Sharpe 目標選出的那組）。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s01_features import adjusted_0050  # noqa: E402
from s10_basis import ATR_N, PANEL, WINDOWS, window_periods  # noqa: E402
from s12_basis_ama import ATR_K, BB_K, BB_N, kama  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NOSTOP = "--nostop" in sys.argv  # B4：只用 AMA 出場
SRC = ROOT / "reports" / ("basis_ama_nostop" if NOSTOP else "basis_ama")
OUT = SRC / "trades_chart.html"
STOP_MODES = ["none"] if NOSTOP else ["ratchet", "daily"]
STOP_NAMES = {"ratchet": "只往上移", "daily": "每天重算", "none": "無（只用 AMA 出場）"}


def r4(x):
    return [None if pd.isna(v) else round(float(v), 4) for v in x]


panel = pd.read_parquet(PANEL)
raw, adj = adjusted_0050()
adj = adj.loc[:"2021-12-31"]
pc = adj["close"].shift(1)
tr = pd.concat([adj["high"] - adj["low"], (adj["high"] - pc).abs(), (adj["low"] - pc).abs()], axis=1).max(axis=1)
stop_lvl = adj["high"].shift(1) - ATR_K * tr.rolling(ATR_N).mean().shift(1)  # 第 t 天的停損價（到 t−1）

# 價差：panel 已對齊決策日，畫圖用觀察日；布林通道在觀察日序列上算（與策略相同，只是日期前移一天）
basis = panel["tx_basis"].shift(-1) * 100
mid, sd = basis.rolling(BB_N).mean(), basis.rolling(BB_N).std()
lo = mid - BB_K * sd

trades = pd.read_csv(SRC / "trades.csv", parse_dates=["entry", "exit"])
trades = trades[trades["objective"] == "test_sharpe"]
sel = pd.read_csv(SRC / "selected.csv")
sel = sel[sel["objective"] == "test_sharpe"]

data = {}
for w, start in WINDOWS:
    per = window_periods(panel.index, start)
    days = per["train"].append(per["test"]).append(per["holdout"]).intersection(adj.index)
    a = adj.loc[days]
    data[w] = {
        "d": [t.strftime("%Y-%m-%d") for t in days],
        "o": r4(a["open"]), "h": r4(a["high"]), "l": r4(a["low"]), "c": r4(a["close"]),
        "basis": r4(basis.reindex(days)), "mid": r4(mid.reindex(days)), "lo": r4(lo.reindex(days)),
        "up": r4((mid + BB_K * sd).reindex(days)),
        "periods": {k: [per[k][0].strftime("%Y-%m-%d"), per[k][-1].strftime("%Y-%m-%d")] for k in per},
        "cfg": {},
    }
    for sm in STOP_MODES:
        s = sel[(sel["window"] == w) & (sel["stop"] == sm)].iloc[0]
        ama = pd.Series(kama(adj["close"], int(s.a), int(s.b), int(s.c)), index=adj.index)
        t = trades[(trades["window"] == w) & (trades["stop"] == sm)].sort_values("entry")
        stop = pd.Series(np.nan, index=days)
        for _, x in (t.iterrows() if sm != "none" else []):  # 持有中（進場隔天 ~ 出場日）的停損價
            hold = days[(days > x.entry) & (days <= x.exit)]
            lv = stop_lvl.reindex(hold)
            stop.loc[hold] = lv.cummax() if sm == "ratchet" else lv
        data[w]["cfg"][sm] = {
            "params": f"a={int(s.a)}, b={int(s.b)}, c={int(s.c)}, k={s.k:g}",
            "ama": r4(ama.reindex(days)), "stop": r4(stop),
            "trades": [{"e": x.entry.strftime("%Y-%m-%d"), "x": x.exit.strftime("%Y-%m-%d"),
                        "ba": round(x.buy_adj, 4), "sa": round(x.sell_adj, 4), "br": round(x.buy_raw, 3),
                        "sr": round(x.sell_raw, 3), "how": x.how, "ret": round(x.ret, 4), "days": int(x.days),
                        "p": x.period} for _, x in t.iterrows()],
        }

TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"><title>B3 進出場圖</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body{font-family:-apple-system,"PingFang TC",sans-serif;margin:20px;color:#1f2328}
h1{font-size:19px;margin:0 0 6px} .bar{display:flex;gap:16px;align-items:center;margin:8px 0;font-size:14px}
select{font-size:14px;padding:3px 6px} #info{color:#57606a;font-size:13px}
#c{height:820px} table{border-collapse:collapse;font-size:12px;margin-top:10px}
td,th{border-bottom:1px solid #eaeef2;padding:3px 8px;text-align:right} th{background:#f6f8fa}
.w{color:#1a7f37}.l{color:#cf222e}
</style></head><body>
<h1>__TITLE__</h1>
<div class="bar">
 <label>視窗 <select id="w"><option value="1">1（2006–2013）</option><option value="2">2（2010–2017）</option><option value="3" selected>3（2014–2021）</option></select></label>
 <label>停損 <select id="s">__STOPOPTS__</select></label>
 <label>顯示 <select id="p"><option value="all">全部時期</option><option value="train">訓練</option><option value="test">測試</option><option value="holdout" selected>段內 holdout</option></select></label>
 <span id="info"></span>
</div>
<div id="c"></div>
<div id="tbl"></div>
<script>
const D = __DATA__;
const PCOL = {train:'rgba(84,174,255,0.07)', test:'rgba(212,167,44,0.10)', holdout:'rgba(130,80,223,0.08)'};
const PNAME = {train:'訓練', test:'測試', holdout:'段內 holdout'};
const HOW = {stop_intraday:'盤中停損', stop_gap_open:'開盤跳空停損', ama_open:'AMA 出場（開盤）', open_at_end:'期末未平倉'};
function draw(){
  const w=document.getElementById('w').value, s=document.getElementById('s').value, pv=document.getElementById('p').value;
  const W=D[w], C=W.cfg[s], T=C.trades;
  const win=T.filter(t=>t.ret>0), los=T.filter(t=>t.ret<=0);
  const ex=(arr,key,px)=>({x:arr.map(t=>t[key]), y:arr.map(t=>t[px])});
  const tip=t=>`${PNAME[t.p]}｜進 ${t.e} @ ${t.br}<br>出 ${t.x} @ ${t.sr}（${HOW[t.how]}）<br>持有 ${t.days} 天，報酬 ${(t.ret*100).toFixed(2)}%`;
  const traces=[
    {type:'candlestick', x:W.d, open:W.o, high:W.h, low:W.l, close:W.c, name:'0050（還原價）',
     increasing:{line:{color:'#cf222e',width:1}}, decreasing:{line:{color:'#1a7f37',width:1}}, xaxis:'x', yaxis:'y', hoverinfo:'skip'},
    {x:W.d, y:C.ama, name:'AMA', mode:'lines', line:{color:'#0969da',width:1.5}, hovertemplate:'AMA %{y:.2f}<extra></extra>'},
    {x:W.d, y:C.stop, name:'停損價（持有中）', mode:'lines', line:{color:'#bc4c00',width:1.5,dash:'dot'}, connectgaps:false, showlegend:C.stop.some(v=>v!==null), hovertemplate:'停損 %{y:.2f}<extra></extra>'},
    {...ex(T,'e','ba'), name:'進場', mode:'markers', marker:{symbol:'triangle-up',size:13,color:'#1f2328',line:{color:'#fff',width:1.5}}, text:T.map(tip), hovertemplate:'%{text}<extra>進場</extra>'},
    {...ex(win,'x','sa'), name:'出場（賺）', mode:'markers', marker:{symbol:'triangle-down',size:13,color:'#1a7f37',line:{color:'#fff',width:1.5}}, text:win.map(tip), hovertemplate:'%{text}<extra>出場</extra>'},
    {...ex(los,'x','sa'), name:'出場（賠）', mode:'markers', marker:{symbol:'triangle-down',size:13,color:'#cf222e',line:{color:'#fff',width:1.5}}, text:los.map(tip), hovertemplate:'%{text}<extra>出場</extra>'},
    {x:W.d, y:W.lo, name:'價差下軌', yaxis:'y2', mode:'lines', line:{color:'#8c959f',width:1}, showlegend:false, hovertemplate:'下軌 %{y:.3f}%<extra></extra>'},
    {x:W.d, y:W.up, name:'價差通道', yaxis:'y2', mode:'lines', line:{color:'#8c959f',width:1}, fill:'tonexty', fillcolor:'rgba(140,149,159,0.15)', hovertemplate:'上軌 %{y:.3f}%<extra></extra>'},
    {x:W.d, y:W.basis, name:'台指期價差', yaxis:'y2', mode:'lines', line:{color:'#6639ba',width:1.3}, hovertemplate:'價差 %{y:.3f}%<extra></extra>'},
    {x:W.d.filter((_,i)=>W.basis[i]!==null&&W.lo[i]!==null&&W.basis[i]<W.lo[i]), y:W.basis.filter((v,i)=>v!==null&&W.lo[i]!==null&&v<W.lo[i]),
     name:'跌破下軌', yaxis:'y2', mode:'markers', marker:{color:'#cf222e',size:5}, hovertemplate:'跌破 %{x}<extra></extra>'},
  ];
  const shapes=[]; for(const k in W.periods){const [a,b]=W.periods[k]; shapes.push({type:'rect',xref:'x',yref:'paper',x0:a,x1:b,y0:0,y1:1,fillcolor:PCOL[k],line:{width:0},layer:'below'});}
  const ann=Object.entries(W.periods).map(([k,[a,b]])=>({x:a,y:1.0,xref:'x',yref:'paper',text:PNAME[k],showarrow:false,xanchor:'left',yanchor:'bottom',font:{size:13,color:'#57606a'}}));
  const rng = pv==='all' ? [W.d[0], W.d[W.d.length-1]] : W.periods[pv];
  Plotly.newPlot('c', traces, {
    hovermode:'closest', margin:{l:60,r:20,t:30,b:40}, legend:{orientation:'h',y:-0.06},
    xaxis:{range:rng, rangeslider:{visible:false}, anchor:'y2', gridcolor:'#eaeef2', type:'date', rangebreaks:[{bounds:['sat','mon']}]},
    yaxis:{domain:[0.34,1], title:'0050 還原價', gridcolor:'#eaeef2'},
    yaxis2:{domain:[0,0.28], title:'價差 (%)', ticksuffix:'%', gridcolor:'#eaeef2', zeroline:true, zerolinecolor:'#d0d7de'},
    shapes, annotations:ann, plot_bgcolor:'#fff'
  }, {responsive:true}).then(()=>fitY());
  const sh=T.filter(t=>pv==='all'||t.p===pv);
  const tot=sh.reduce((a,t)=>a*(1+t.ret),1)-1, wn=sh.filter(t=>t.ret>0).length;
  document.getElementById('info').textContent=`參數 ${C.params}｜此範圍 ${sh.length} 筆交易，勝 ${wn} 筆，複利合計 ${(tot*100).toFixed(1)}%`;
  document.getElementById('tbl').innerHTML='<table><tr><th>時期</th><th>進場日</th><th>買價</th><th>出場日</th><th>賣價</th><th>出場方式</th><th>持有天數</th><th>報酬</th></tr>'+
    sh.map(t=>`<tr><td>${PNAME[t.p]}</td><td>${t.e}</td><td>${t.br}</td><td>${t.x}</td><td>${t.sr}</td><td>${HOW[t.how]}</td><td>${t.days}</td><td class="${t.ret>0?'w':'l'}">${(t.ret*100).toFixed(2)}%</td></tr>`).join('')+'</table>'+
    '<p id="info">價格為還原價（含息調整）；表格中的買賣價為實際成交價（未還原）。報酬已扣手續費、證交稅與 2 tick 滑價。</p>';
  const g=document.getElementById('c'); g.removeAllListeners&&g.removeAllListeners('plotly_relayout');
  g.on('plotly_relayout', e=>{ if(Object.keys(e).some(k=>k.startsWith('xaxis.range')||k==='xaxis.autorange')) fitY(); });
}
function fitY(){
  const g=document.getElementById('c'), r=g.layout.xaxis.range.map(v=>String(v).slice(0,10)), w=document.getElementById('w').value, s=document.getElementById('s').value;
  const W=D[w], C=W.cfg[s]; let a=1e9,b=-1e9,c=1e9,d=-1e9;
  for(let i=0;i<W.d.length;i++){ if(W.d[i]<r[0]||W.d[i]>r[1]) continue;
    for(const v of [W.h[i],W.l[i],C.ama[i],C.stop[i]]) if(v!==null){a=Math.min(a,v);b=Math.max(b,v);}
    for(const v of [W.basis[i],W.lo[i],W.up[i]]) if(v!==null){c=Math.min(c,v);d=Math.max(d,v);} }
  const p1=(b-a)*0.05, p2=(d-c)*0.08;
  Plotly.relayout(g,{'yaxis.range':[a-p1,b+p1],'yaxis2.range':[c-p2,d+p2]});
}
['w','s','p'].forEach(id=>document.getElementById(id).onchange=draw); draw();
</script></body></html>"""

title = ("B4 進出場圖：價差布林觸發 + 0050 AMA 動能，只用 AMA 出場" if NOSTOP
         else "B3 進出場圖：價差布林觸發 + 0050 AMA 動能") + "（參數為 Sharpe 目標選出）"
opts = "".join(f'<option value="{m}">{STOP_NAMES[m]}</option>' for m in STOP_MODES)
html = TEMPLATE.replace("__DATA__", json.dumps(data)).replace("__TITLE__", title).replace("__STOPOPTS__", opts)
OUT.write_text(html, encoding="utf-8")
print(OUT, f"{OUT.stat().st_size/1e6:.1f} MB")
