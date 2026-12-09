"""台指期價差 + 布林通道圖（中線 20 日均線，上下軌 ±1.5 個標準差）。

輸出 reports/basis/basis_bollinger.html（Plotly，可縮放、滑鼠停留看數值）。
只用篩選期資料（到 2021-12-31），不碰最終 holdout。
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel.parquet"
OUT = ROOT / "reports" / "basis" / "basis_bollinger.html"
N, K = 20, 1.5

panel = pd.read_parquet(PANEL)
assert panel.index.max() <= pd.Timestamp("2021-12-31")
# panel 的 tx_basis 已 shift(1) 對齊決策日；畫圖改回實際觀察日（前一個交易日）
b = panel["tx_basis"].shift(-1).dropna() * 100  # 以 % 表示
mid = b.rolling(N).mean()
sd = b.rolling(N).std()
up, lo = mid + K * sd, mid - K * sd

def ser(x):
    return [None if pd.isna(v) else round(float(v), 4) for v in x]

data = dict(d=[t.strftime("%Y-%m-%d") for t in b.index], b=ser(b), m=ser(mid), u=ser(up), l=ser(lo))
above = int((b > up).sum()); below = int((b < lo).sum()); n = int(up.notna().sum())

html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<title>台指期價差與布林通道</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
 body{{font-family:-apple-system,"PingFang TC",sans-serif;margin:24px;color:#1f2328;background:#fff}}
 h1{{font-size:20px;margin:0 0 4px}} p{{margin:2px 0;color:#57606a;font-size:13px}}
 #c{{height:640px}}
</style></head><body>
<h1>台指期價差與布林通道（{N} 日，±{K} 個標準差）</h1>
<p>價差 = (台指期近月收盤 − 加權指數收盤) ÷ 加權指數，單位 %。負值為逆價差。資料 {data['d'][0]} ～ {data['d'][-1]}（不含最終 holdout）。</p>
<p>有通道的 {n} 天中，價差高於上軌 {above} 天（{above/n:.1%}），低於下軌 {below} 天（{below/n:.1%}）。下方滑桿可拖曳縮放時間範圍。</p>
<div id="c"></div>
<script>
const D = {json.dumps(data)};
const band = {{color:'rgba(87,96,106,0)'}};
Plotly.newPlot('c', [
  {{x:D.d, y:D.l, name:'下軌 (−{K}σ)', mode:'lines', line:{{color:'#8c959f', width:1}}, hovertemplate:'%{{y:.3f}}%'}},
  {{x:D.d, y:D.u, name:'上軌 (+{K}σ)', mode:'lines', line:{{color:'#8c959f', width:1}}, fill:'tonexty', fillcolor:'rgba(140,149,159,0.15)', hovertemplate:'%{{y:.3f}}%'}},
  {{x:D.d, y:D.m, name:'中線 ({N} 日均線)', mode:'lines', line:{{color:'#8c959f', width:1.5, dash:'dash'}}, hovertemplate:'%{{y:.3f}}%'}},
  {{x:D.d, y:D.b, name:'台指期價差', mode:'lines', line:{{color:'#0969da', width:1.5}}, hovertemplate:'%{{y:.3f}}%'}},
], {{
  hovermode:'x unified', margin:{{l:60,r:20,t:20,b:40}},
  legend:{{orientation:'h', y:1.06}},
  yaxis:{{title:'價差 (%)', zeroline:true, zerolinecolor:'#d0d7de', gridcolor:'#eaeef2', ticksuffix:'%'}},
  xaxis:{{gridcolor:'#eaeef2', rangeslider:{{visible:true, thickness:0.07}},
    range:['2019-01-01','{data['d'][-1]}'],
    rangeselector:{{buttons:[{{count:6,label:'6月',step:'month',stepmode:'backward'}},{{count:1,label:'1年',step:'year',stepmode:'backward'}},{{count:3,label:'3年',step:'year',stepmode:'backward'}},{{step:'all',label:'全部'}}]}}}},
  plot_bgcolor:'#fff', paper_bgcolor:'#fff'
}}, {{responsive:true}}).then(fitY);
// 依目前看得到的時間範圍重算 y 軸
function fitY(){{
  const g=document.getElementById('c'), r=g.layout.xaxis.range; let lo=Infinity, hi=-Infinity;
  for(let i=0;i<D.d.length;i++){{ if(D.d[i]<r[0].slice(0,10)||D.d[i]>r[1].slice(0,10)) continue;
    for(const v of [D.b[i],D.u[i],D.l[i]]) if(v!==null){{lo=Math.min(lo,v);hi=Math.max(hi,v);}} }}
  const pad=(hi-lo)*0.06; Plotly.relayout(g,{{'yaxis.range':[lo-pad,hi+pad]}});
}}
document.getElementById('c').on('plotly_relayout', e=>{{ if(Object.keys(e).some(k=>k.startsWith('xaxis'))) fitY(); }});
</script></body></html>"""
OUT.write_text(html, encoding="utf-8")
print(OUT, "| days with band", n, "| above", above, "| below", below)
