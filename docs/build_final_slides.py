"""Local slide fallback after Spaces artifact_preparation_failed.

Writes native editable OOXML text, tables, charts and embedded chart workbooks,
plus a matching PDF for easy presentation/review. No model is executed.
"""
import sys,io,zipfile,json,math
from pathlib import Path
from html import escape
from xml.sax.saxutils import escape as xe
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.build/deps'))
import numpy as np
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from PIL import Image as PILImage

R=ROOT/'reports/final';OUT=ROOT/'output/slides';OUT.mkdir(parents=True,exist_ok=True)
NAVY='183348';TEAL='007F83';RED='BB4B38';GREY='607482';PALE='EDF3F5';WHITE='FFFFFF'
FONT='Arial Unicode MS';FONTFILE='/System/Library/Fonts/Supplemental/Arial Unicode.ttf'
pdfmetrics.registerFont(TTFont('CJK',FONTFILE))
EMU=9525
NS='http://schemas.openxmlformats.org'
PNS=NS+'/presentationml/2006/main';ANS=NS+'/drawingml/2006/main';RNS=NS+'/officeDocument/2006/relationships';CNS=NS+'/drawingml/2006/chart';PKG=NS+'/package/2006/relationships'
S=[]


def text(slide,x,y,w,h,t,size=26,color=NAVY,bold=False,role='Body',align='l'):
    slide['objects'].append(dict(kind='text',x=x,y=y,w=w,h=h,text=str(t),size=size,color=color,bold=bold,role=role,align=align))


def new(title,subtitle=''):
    slide=dict(title=title,objects=[],notes='');S.append(slide)
    text(slide,55,37,1170,65,title,38,bold=True,role='Title')
    if subtitle:text(slide,57,111,1160,55,subtitle,22,color=GREY,role='Subtitle')
    text(slide,57,673,1130,22,'ML4T 期末研究｜結果與證據限制一併呈現',13,color=GREY,role='Footer')
    text(slide,1190,671,40,25,str(len(S)),15,color=GREY,role='Slide number')
    return slide


def table(slide,x,y,width,headers,rows,widths=None,rowh=43,size=21):
    slide['objects'].append(dict(kind='table',x=x,y=y,w=width,h=(len(rows)+1)*rowh,headers=headers,rows=rows,widths=widths or [width/len(headers)]*len(headers),rowh=rowh,size=size))


def chart(slide,x,y,w,h,categories,series,ytitle='',percent=False):
    slide['objects'].append(dict(kind='chart',x=x,y=y,w=w,h=h,categories=list(map(str,categories)),series=series,ytitle=ytitle,percent=percent))


def note(slide,t):slide['notes']=t

def pct(x):return f'{x:.1%}'
def n(x):return f'{x:.2f}'


def author():
    global headline,daily,freeze
    headline=pd.read_csv(R/'headline.csv');daily=pd.read_csv(R/'daily_returns.csv',parse_dates=['date']);freeze=json.loads((R/'frozen.json').read_text())
    r2path=ROOT/'reports/supplement_r2';h2=None
    if (r2path/'COMPLETED.json').exists():
        h2=pd.read_csv(r2path/'headline.csv').query("period=='holdout'").iloc[0]
        daily=pd.concat([daily,pd.read_csv(r2path/'daily_returns.csv',parse_dates=['date'])],ignore_index=True)
    v=headline[(headline.period=='validation')&(headline.strategy=='5a')].iloc[0]
    h=headline[(headline.period=='holdout')&(headline.strategy=='5a')].iloc[0]
    b=headline[(headline.period=='holdout')&(headline.strategy=='buy_hold')].iloc[0]
    nm=headline[(headline.period=='holdout')&(headline.strategy=='non_ml_basis')].iloc[0]
    s=dict(title='0050 機器學習交易研究',objects=[],notes='');S.append(s)
    text(s,65,90,1120,50,'ML4T 期末報告',25,color=TEAL,role='Subtitle')
    text(s,65,205,1130,150,'從弱訊號篩選到\n固定 Ridge 模型的最後評估',52,bold=True,role='Title')
    text(s,68,415,1090,90,'原始規劃、六輪實驗與完整結果\n最終候選：第 5a 輪，維持原規則',28,color=GREY)
    text(s,68,604,900,40,'2026 年 12 月 13 日｜初稿',22,color=GREY)
    note(s,'0:00–0:30。今天報告這條0050研究線從初始規劃到最終模型的過程。我會交代原本假說、每一輪為何修改、為何最後選 Ridge，最後完整呈現一次固定模型評估與研究限制。來源：docs/feature_spec.md、implementation_log.md、reports/final/frozen.json。')

    s=new('從 0050 初始特徵規劃到雙天期擇時','研究標的與保留期間固定，依開發結果逐輪修改模型')
    table(s,57,184,1165,['項目','0050 初版','最終 5a'],[['標的／頻率','0050，每日','不變'],['機制／特徵','價差、基本面、匯率、波動等候選','價差、匯率與 AMA 趨勢'],['決策／成交','08:30 決策，當日開盤','不變，完整計入成本'],['篩選／模型','先檢查單一特徵，架構待定','六輪比較後選雙天期 Ridge']],[160,490,515],68,25)
    text(s,60,550,1150,100,'假說：前一日的定價壓力與資金流向代理，\n可能提供 0050 較後段報酬的排序資訊',27,color=TEAL)
    note(s,'0:30–1:15。這條branch最初就以0050日線為研究標的。機制假說是期現貨價差反映短期定價壓力，匯率代理資金流向，再與價格趨勢整合。這只是待驗假說，不能把相關當成因果。本人期中原提案與老師回饋原文尚未提供，先以0050初版規格交代變更，來源：docs/feature_spec.md。')

    s=new('三個開發視窗與一次固定模型評估','模型訓練、選參與報告期間依時間分開')
    table(s,57,180,1165,['視窗','訓練','選參','段內測試'],[['1','2006–2010','2010–2012','2012–2013'],['2','2010–2014','2014–2016','2016–2017'],['3','2014–2018','2018–2020','2020–2021'],['最終 5a','2014/1–2019/12','2019/12–2021/12','2022/1–2026/11']],[140,340,340,345],56,23)
    text(s,60,495,1140,111,'段內資料已參與後續設計，屬探索結果\n最終 2022–2026 事前保留，凍結模型後只跑一次',26,color=RED)
    note(s,'1:15–2:00。前三窗各自60/20/20。最終按原規劃2014到2021，以75/25切成訓練與選參。選參後不再訓練。要特別說明段內holdout不是一直乾淨，後續輪次已參考過它。2022–2026保留作本線holdout，模型與規則凍結後只跑一次。內層blocked CV也不是純向前驗證。精確日期見報告第2頁。')

    s=new('1 日與 10 日模型各有自己的輸入','s = 預測 10 日報酬 − 預測 1 日報酬')
    table(s,57,185,1165,['1 日模型：5 個特徵','10 日模型：4 個特徵'],[['台指期價差','台指期價差'],['加權小時 AMA 斜率／加速度','美元匯率 AMA 斜率'],['美元匯率 AMA 加速度','美元匯率 20 日變動'],['0050 日線 AMA 斜率','0050 日線 AMA 斜率']],[582,583],60,25)
    text(s,60,515,1140,85,'目標：今日開盤到第 h 天收盤的還原報酬\n只用先前資訊；成本與滑價以未還原成交價計算',26,color=TEAL)
    note(s,'2:00–2:45。最後實際輸入是5個與4個特徵，不是較早規格候選的9個與7個。標籤從當天開盤起算，避免把賺不到的隔夜跳空放進目標。訓練刪去跨界標籤並做1/99截尾。0050除息與2025/6/18的1拆4累乘還原，原始價格保留計算滑價與漲跌停。來源：s04_windows.py R5_X_COLS/R5_Y_COLS、s01_features.py。')

    s=new('第 1–3 輪：堆疊與出場時機未穩定加分','每輪都保留結果，不把試過的失敗版本刪掉')
    table(s,57,183,1165,['輪次','做了什麼、為什麼','結果'],[['1','方向 A＋波動 B＋整合 C','A 弱，B 能預測波動，C 增益不穩'],['2','C 直接吃特徵，檢查堆疊增益','一窗改善、兩窗變差'],['3a','堆疊模型加入預測今日強則收盤賣','觸發少，無穩定改善'],['3b','直接 C 加相同出場規則','貢獻小，參數搜尋增加']],[95,575,495],76,23)
    text(s,60,590,1140,65,'前三階段累計 5,184 組策略參數試驗',27,color=TEAL)
    note(s,'2:45–3:35。第一輪先分方向與波動再整合，但方向A幾乎接近隨機，波動B主要抓持續性。第二輪拿掉A/B額外輸入，只保留直接C，結果沒有全面提升。第三輪想在賣出訊號出現但今天仍可能上漲時改收盤賣，固定參數拆解貢獻約負0.5到正2.9個百分點，多數視窗不觸發。來源：各輪summary.md。')

    s=new('第 4–6 輪：簡化模型與 ATR 停損','分開天期輸入後表現較均衡，新增停損未改善固定參數結果')
    table(s,57,180,1165,['版本','修改目的','觀察'],[['4 Elastic Net','22 特徵，以稀疏正則化篩選','11／36 模型歸零，第三窗回撤 −25.1%'],['5a Ridge','分開輸入，截尾目標，保留線性模型','跨窗較均衡、解釋直接'],['5b LightGBM','同規格檢查非線性是否加分','最好表現集中第三窗'],['6a／6b','加 1.5 × 5 日 ATR 停損','固定原參數時，六組段內報酬全降']],[210,430,525],76,23)
    text(s,60,585,1140,64,'第 6 輪的亮點包含重新選參效果，不能全部歸功於停損',24,color=RED)
    note(s,'3:35–4:25。第四輪有長天期模型歸零，訊號退化成短期預測負號，第三窗IC也反轉。第五輪將兩種天期輸入分開並截尾目標，Ridge較均衡。第六輪重新最佳化後某些結果變好，但固定第五輪參數只加停損，六組報酬都下降，因此最後不採停損。來源：round4_enet/summary.md、round5_summary.md、round6_summary.md與stop_attribution.csv。')

    s=new('全部版本並列，5a 的最差視窗較好','段內 Sharpe 已扣成本；這是探索性選版，不是顯著優勝證明')
    d=pd.read_csv(R/'all_round_results.csv');d=d[(d.period=='holdout')&(d.kind=='plateau')&(d.objective=='test_sharpe')]
    rows=[]
    for name,z in d.groupby('round',sort=False):
        zz=z.sort_values('window');rows.append([name]+[n(x) for x in zz.sharpe]+[pct(zz.mdd.min())])
    rows.append(['買進持有']+[n(x) for x in d[d['round']=='5a'].sort_values('window').bh_sharpe]+['—'])
    table(s,57,177,1165,['版本','窗 1','窗 2','窗 3','最深回撤'],rows,[245,220,220,220,260],40,22)
    note(s,'4:25–5:20。逐列交代：第1輪0.76、0.95、1.77；第2輪第一窗退到0.18；3a全面弱；3b部分改善；第4輪第三窗有風險；5a為0.91、1.21、2.09；5b第三窗2.46最高但前兩窗弱；6a明顯變弱；6b亮點仍集中第三窗。最終選5a看重最差窗與簡單解釋，不以單窗最高點決定。被動三窗均高，5a並未在這三窗的Sharpe勝過被動。完整兩種目標、單點最佳、所有報酬與參數在報告附錄A。')

    s=new('5a 的最終參數在讀取最後結果前固定','凍結 commit bdb0584，選參後不再重訓')
    table(s,57,184,1165,['項目','凍結值'],[['訓練／選參','2014/1/2–2019/12/30／2019/12/31–2021/12/30'],['預測天期／Ridge λ','1 日與 10 日／兩者都是 1000'],['買入／賣出分位','60／20，來自訓練 OOF 訊號'],['交易與風控','全額或空手，開盤成交，不加停損'],['非 ML 基準','負價差訊號，獨立以相同驗證高原選 90／20'],['搜尋帳本','5a 凍結時6,576；追加第二輪288後，累計6,864']],[260,905],65,24)
    note(s,'5:20–6:05。最終訓練與門檻不是直接拿第三窗最漂亮的參數。重新依預定2014到2021的訓練選參分段，選出y10、b60、q20。λ都選到1000上限，顯示訊號弱、需強收縮。非ML負價差基準用同樣交易成本與門檻高原程序。內層模型超參數另外揭露，不把策略參數試驗數等同完全獨立次數。來源：setup.yaml、frozen.json、final_selection_trials.csv。')

    s=new('最後測試與基準使用相同成交與成本','Sharpe 區間使用 20 日區塊 bootstrap，IC 區間採 Newey–West')
    if h2 is not None:
        table(s,57,177,1165,['指標','5a 驗證','5a 最後','第2輪補充','非 ML 最後','被動最後'],[['總報酬',pct(v.total),pct(h.total),pct(h2.total),pct(nm.total),pct(b.total)],['淨 Sharpe',n(v.sharpe),n(h.sharpe),n(h2.sharpe),n(nm.sharpe),n(b.sharpe)],['Sharpe 95% CI',f'[{v.sharpe_lo:.2f}, {v.sharpe_hi:.2f}]',f'[{h.sharpe_lo:.2f}, {h.sharpe_hi:.2f}]',f'[{h2.sharpe_lo:.2f}, {h2.sharpe_hi:.2f}]',f'[{nm.sharpe_lo:.2f}, {nm.sharpe_hi:.2f}]',f'[{b.sharpe_lo:.2f}, {b.sharpe_hi:.2f}]'],['最大回撤',pct(v.mdd),pct(h.mdd),pct(h2.mdd),pct(nm.mdd),pct(b.mdd)],['訊號 IC',f'{v.ic:.3f}',f'{h.ic:.3f}',f'{h2.ic:.5f}',f'{nm.ic:.3f}','不適用'],['持有比例',pct(v.exposure),pct(h.exposure),pct(h2.exposure),pct(nm.exposure),'100%']],[195,190,190,190,200,200],58,20)
    else:
        table(s,57,177,1165,['指標','5a 驗證','5a 最後','非 ML 最後','被動最後'],[['總報酬',pct(v.total),pct(h.total),pct(nm.total),pct(b.total)],['淨 Sharpe',n(v.sharpe),n(h.sharpe),n(nm.sharpe),n(b.sharpe)],['Sharpe 95% CI',f'[{v.sharpe_lo:.2f}, {v.sharpe_hi:.2f}]',f'[{h.sharpe_lo:.2f}, {h.sharpe_hi:.2f}]',f'[{nm.sharpe_lo:.2f}, {nm.sharpe_hi:.2f}]',f'[{b.sharpe_lo:.2f}, {b.sharpe_hi:.2f}]'],['最大回撤',pct(v.mdd),pct(h.mdd),pct(nm.mdd),pct(b.mdd)],['訊號 IC',f'{v.ic:.3f}',f'{h.ic:.3f}',f'{nm.ic:.3f}','不適用'],['持有比例',pct(v.exposure),pct(h.exposure),pct(nm.exposure),'100%']],[200,240,240,245,240],58,22)
    text(s,60,586,1140,48,f'5a 最後毛／淨 Sharpe：{h.gross_sharpe:.2f}／{h.sharpe:.2f}，額外損平成本 {h.break_even_extra_bps:.1f} bps／邊',22,color=TEAL)
    note(s,'6:05–7:00。從完整表讀出驗證與最後期間的變化，並跟非ML及被動比較。報酬和Sharpe看同一期間同一成交規則。95%區間有多寬也必須一起講，不宣稱點估計差就是顯著。第二輪是在看到5a後追加，屬補充探索；切分和成交成本相同。損平成本是原成本之外再加的每邊費用，使總報酬回零，不是打敗0050的成本。來源：headline.csv、cost_sweep.csv。')

    s=new('權益曲線呈現整段結果','2022 年開始為最後期間，兩期各自從空手起算')
    d=daily.pivot(index='date',columns='strategy',values='net_return').sort_index();eq=(1+d).cumprod().resample('ME').last()
    cats=eq.index.strftime('%Y-%m').tolist()
    chart(s,60,178,1155,435,cats,[dict(name=label,values=eq[nm0].tolist(),color=c) for nm0,label,c in ([('5a','5a Ridge',TEAL),('non_ml_basis','非 ML 價差',RED),('buy_hold','0050 被動',GREY)]+([('round2','第2輪補充','70619C')] if h2 is not None else []))],ytitle='資產起始值 1')
    text(s,70,615,1130,35,'月末截點顯示，完整日報酬與逐筆動作保留於結果檔',19,color=GREY)
    note(s,'7:00–7:50。這是全部期間，不只挑最好的一年。圖用每月最後交易日資產值，報告提供每日圖。2022年前為選參驗證，2022年後是固定模型的最後評估。可直接在圖上指認主要上漲、落後與回撤區間。兩期銜接僅供展示，期間邊界會依規格空手重新開始。來源：daily_returns.csv。')

    s=new('滾動表現與回撤檢查穩定性','126 日滾動指標只作診斷，不拿來回頭更換模型')
    hold=daily[daily.period=='holdout'].pivot(index='date',columns='strategy',values='net_return').sort_index()
    rolling=(hold.rolling(126).mean()/hold.rolling(126).std()*np.sqrt(252)).resample('ME').last().dropna()
    eq0=(1+hold).cumprod();dd=(eq0/eq0.cummax().clip(lower=1)-1).resample('ME').min()
    chart(s,60,180,560,420,rolling.index.strftime('%Y-%m'),[dict(name='5a 126日 Sharpe',values=rolling['5a'].tolist(),color=TEAL)],ytitle='Sharpe')
    chart(s,650,180,560,420,dd.index.strftime('%Y-%m'),[dict(name=label,values=dd[nm0].tolist(),color=c) for nm0,label,c in ([('5a','5a 回撤',TEAL),('buy_hold','被動回撤',GREY)]+([('round2','第2輪回撤','70619C')] if h2 is not None else []))],ytitle='回撤',percent=True)
    note(s,'7:50–8:40。總Sharpe可能掩蓋狀態依賴。左圖看126日滾動Sharpe，右圖看月內最低回撤截點，報告另有每日回撤與滾動IC。這些窗口高度重疊，不能當成很多個獨立證據。不能看到哪段好，就事後設計只交易那段的新規則。來源：daily_returns.csv，公式見report builder。')

    s=new('結論必須連同證據限制一起報告','一個下一步：固定規則，從現在開始累積前瞻紙上交易')
    ds=pd.read_csv(R/'dsr.csv');ds=ds[ds.period=='holdout'].iloc[0]
    text(s,60,191,1140,100,f'最後 IC {h.ic:.3f}，Newey–West 95% CI [{h.ic_lo:.3f}, {h.ic_hi:.3f}]\n5a 淨 Sharpe {h.sharpe:.2f}，被動 {b.sharpe:.2f}，搜尋校正 DSR {ds.dsr:.6f}',28,color=TEAL)
    text(s,60,323,1140,170,'驗證排序能力未能延續到最後期間\n2026 年 5a −21.9%，被動 +50.7%\n毛 Sharpe 僅0.33，成本無法單獨解釋落差',27,color=RED)
    if h2 is not None:
        text(s,60,484,1140,37,f'追加第2輪：總報酬 {h2.total:.1%}，Sharpe {h2.sharpe:.2f}，回撤 {h2.mdd:.1%}',23,color='70619C')
    text(s,60,529,1130,82,'保留目前模型與規則，開始前瞻紙上交易\n事前固定觀察期與成功標準，再用新資料檢驗',26)
    note(s,'8:40–10:00。最終IC從0.343轉成負0.113，區間仍包含零，不能證明最後有正預測力。淨Sharpe0.16、回撤32%，遠遜被動的Sharpe1.07而回撤相近。2026年5a虧21.9%，被動賺50.7%，是最大差距來源。毛Sharpe也只有0.33，因此不能把失敗都歸咎成本。DSR依6576個策略層候選估計，但候選相關、內層搜尋及人工設計選擇不能精確折成獨立試驗。最終holdout依事前規格與凍結執行紀錄定義，段內研究探索與內層驗證限制則照實保留。下一步只提出前瞻紙上交易，規則固定，不回頭再調這段。Q&A：為何Ridge？跨窗均衡、簡單；為何無停損？固定參數六組報酬全降；為何未用真walk-forward？忠實保留5a設計並揭露，不在結果後換規格。')
    (OUT/'speaker_notes.md').write_text('# 10 分鐘講稿與 Q&A\n\n'+'\n\n'.join(f'## {i+1}. {s["title"]}\n\n{s["notes"]}' for i,s in enumerate(S)))
    (R/'slide_data.json').write_text(json.dumps(S,ensure_ascii=False,default=lambda x:float(x)))


def pxml(obj,idx):
    x,y,w,h=[int(obj[k]*EMU) for k in ['x','y','w','h']]
    pars=[]
    for line in obj['text'].split('\n'):
        pars.append(f'<a:p><a:pPr algn="{obj.get("align","l")}"/><a:r><a:rPr lang="zh-TW" sz="{int(round(obj["size"]*.75*2)/2*100)}" b="{int(obj.get("bold",False))}"><a:solidFill><a:srgbClr val="{obj["color"]}"/></a:solidFill><a:latin typeface="{FONT}"/><a:ea typeface="{FONT}"/><a:cs typeface="{FONT}"/></a:rPr><a:t>{xe(line)}</a:t></a:r><a:endParaRPr lang="zh-TW"/></a:p>')
    return f'<p:sp><p:nvSpPr><p:cNvPr id="{idx}" name="{xe(obj.get("role","Text"))}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr><p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="t"/><a:lstStyle/>{"".join(pars)}</p:txBody></p:sp>'


def txcell(value,size,color= NAVY,bg=WHITE,bold=False):
    r=f'<a:r><a:rPr lang="zh-TW" sz="{int(round(size*.75*2)/2*100)}" b="{int(bold)}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="{FONT}"/><a:ea typeface="{FONT}"/></a:rPr><a:t>{xe(str(value))}</a:t></a:r>'
    return f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/><a:p>{r}</a:p></a:txBody><a:tcPr marL="76200" marR="76200" marT="57150" marB="0"><a:solidFill><a:srgbClr val="{bg}"/></a:solidFill></a:tcPr></a:tc>'


def tablexml(o,idx):
    grid=''.join(f'<a:gridCol w="{int(v*EMU)}"/>' for v in o['widths'])
    rows='<a:tr h="'+str(int(o['rowh']*EMU))+'">'+''.join(txcell(v,o['size'],WHITE,NAVY,True) for v in o['headers'])+'</a:tr>'
    for i,row in enumerate(o['rows']):rows+=f'<a:tr h="{int(o["rowh"]*EMU)}">'+''.join(txcell(v,o['size'],NAVY,WHITE if i%2==0 else PALE) for v in row)+'</a:tr>'
    return frame(idx,'Result table',o,f'<a:graphicData uri="{ANS}/table"><a:tbl><a:tblPr/><a:tblGrid>{grid}</a:tblGrid>{rows}</a:tbl></a:graphicData>')


def frame(idx,name,o,graphic):
    return f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{idx}" name="{name}"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x="{int(o["x"]*EMU)}" y="{int(o["y"]*EMU)}"/><a:ext cx="{int(o["w"]*EMU)}" cy="{int(o["h"]*EMU)}"/></p:xfrm><a:graphic>{graphic}</a:graphic></p:graphicFrame>'


def workbook(o):
    z=io.BytesIO()
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as p:
        p.writestr('[Content_Types].xml',f'<Types xmlns="{NS}/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/></Types>')
        p.writestr('_rels/.rels',f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{RNS}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        p.writestr('xl/workbook.xml',f'<workbook xmlns="{NS}/spreadsheetml/2006/main" xmlns:r="{RNS}"><sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>')
        p.writestr('xl/_rels/workbook.xml.rels',f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{RNS}/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="{RNS}/styles" Target="styles.xml"/></Relationships>')
        p.writestr('xl/styles.xml',f'<styleSheet xmlns="{NS}/spreadsheetml/2006/main"><fonts count="1"><font><sz val="11"/><name val="{FONT}"/></font></fonts><fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')
        vals=[['Period']+[s['name'] for s in o['series']]]+[[cat]+[s['values'][i] for s in o['series']] for i,cat in enumerate(o['categories'])]
        rows=[]
        for i,row in enumerate(vals,1):
            cells=[]
            for j,v in enumerate(row):
                ref=f'{chr(65+j)}{i}'
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{xe(str(v))}</t></is></c>' if isinstance(v,str) else f'<c r="{ref}"><v>{v}</v></c>')
            rows.append(f'<row r="{i}">{"".join(cells)}</row>')
        p.writestr('xl/worksheets/sheet1.xml',f'<worksheet xmlns="{NS}/spreadsheetml/2006/main"><sheetData>{"".join(rows)}</sheetData></worksheet>')
    return z.getvalue()


def chartxml(o):
    cats=o['categories'];count=len(cats);sers=[]
    for i,s in enumerate(o['series']):
        col=chr(66+i);pts=''.join(f'<c:pt idx="{j}"><c:v>{v}</c:v></c:pt>' for j,v in enumerate(s['values']))
        catpts=''.join(f'<c:pt idx="{j}"><c:v>{xe(c)}</c:v></c:pt>' for j,c in enumerate(cats))
        sers.append(f'<c:ser><c:idx val="{i}"/><c:order val="{i}"/><c:tx><c:v>{xe(s["name"])}</c:v></c:tx><c:spPr><a:ln w="25400"><a:solidFill><a:srgbClr val="{s["color"]}"/></a:solidFill></a:ln></c:spPr><c:marker><c:symbol val="none"/></c:marker><c:cat><c:strRef><c:f>Data!$A$2:$A${count+1}</c:f><c:strCache><c:ptCount val="{count}"/>{catpts}</c:strCache></c:strRef></c:cat><c:val><c:numRef><c:f>Data!${col}$2:${col}${count+1}</c:f><c:numCache><c:formatCode>General</c:formatCode><c:ptCount val="{count}"/>{pts}</c:numCache></c:numRef></c:val><c:smooth val="0"/></c:ser>')
    textstyle=f'<c:txPr><a:bodyPr/><a:lstStyle/><a:p><a:pPr><a:defRPr sz="1100"><a:solidFill><a:srgbClr val="{GREY}"/></a:solidFill><a:latin typeface="{FONT}"/><a:ea typeface="{FONT}"/></a:defRPr></a:pPr><a:endParaRPr lang="zh-TW"/></a:p></c:txPr>'
    fmt='0%' if o['percent'] else '0.0'
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><c:chartSpace xmlns:c="{CNS}" xmlns:a="{ANS}" xmlns:r="{RNS}"><c:lang val="zh-TW"/><c:chart><c:autoTitleDeleted val="1"/><c:plotArea><c:layout/><c:lineChart><c:grouping val="standard"/><c:varyColors val="0"/>{''.join(sers)}<c:marker val="0"/><c:smooth val="0"/><c:axId val="100"/><c:axId val="200"/></c:lineChart><c:catAx><c:axId val="100"/><c:scaling><c:orientation val="minMax"/></c:scaling><c:delete val="0"/><c:axPos val="b"/><c:tickLblPos val="nextTo"/>{textstyle}<c:crossAx val="200"/><c:crosses val="min"/><c:auto val="1"/><c:lblAlgn val="ctr"/><c:lblOffset val="100"/><c:tickLblSkip val="{max(1,count//6)}"/><c:tickMarkSkip val="1"/></c:catAx><c:valAx><c:axId val="200"/><c:scaling><c:orientation val="minMax"/></c:scaling><c:delete val="0"/><c:axPos val="l"/><c:majorGridlines/><c:numFmt formatCode="{fmt}" sourceLinked="0"/><c:tickLblPos val="nextTo"/>{textstyle}<c:crossAx val="100"/><c:crosses val="min"/><c:crossBetween val="between"/></c:valAx></c:plotArea><c:legend><c:legendPos val="t"/><c:layout/>{textstyle}</c:legend><c:plotVisOnly val="1"/><c:dispBlanksAs val="gap"/></c:chart>{textstyle}<c:externalData r:id="rId1"><c:autoUpdate val="0"/></c:externalData></c:chartSpace>'''


def pptx():
    files={};overrides=[];chartid=0
    def put(name,data,ctype=None):
        files[name]=data
        if ctype:overrides.append((name,ctype))
    def rel(items):return f'<Relationships xmlns="{PKG}">'+''.join(f'<Relationship Id="{i}" Type="{RNS}/{t}" Target="{target}"/>' for i,t,target in items)+'</Relationships>'
    group='<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
    put('_rels/.rels',rel([('rId1','officeDocument','ppt/presentation.xml')]))
    ids=''.join(f'<p:sldId id="{255+i}" r:id="rId{i}"/>' for i in range(1,len(S)+1))
    put('ppt/presentation.xml',f'<p:presentation xmlns:p="{PNS}" xmlns:a="{ANS}" xmlns:r="{RNS}"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rIdMaster"/></p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="rIdNotes"/></p:notesMasterIdLst><p:sldIdLst>{ids}</p:sldIdLst><p:sldSz cx="12192000" cy="6858000" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle/></p:presentation>','application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml')
    put('ppt/_rels/presentation.xml.rels',rel([(f'rId{i}','slide',f'slides/slide{i}.xml') for i in range(1,len(S)+1)]+[('rIdMaster','slideMaster','slideMasters/slideMaster1.xml'),('rIdNotes','notesMaster','notesMasters/notesMaster1.xml'),('rIdTheme','theme','theme/theme1.xml')]))
    theme=f'<a:theme xmlns:a="{ANS}" name="Research"><a:themeElements><a:clrScheme name="Research"><a:dk1><a:srgbClr val="{NAVY}"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="{GREY}"/></a:dk2><a:lt2><a:srgbClr val="{PALE}"/></a:lt2>'+''.join(f'<a:accent{i}><a:srgbClr val="{c}"/></a:accent{i}>' for i,c in enumerate([TEAL,RED,GREY,'A7C6C8','DDAA88','9AAA99'],1))+f'<a:hlink><a:srgbClr val="007F83"/></a:hlink><a:folHlink><a:srgbClr val="607482"/></a:folHlink></a:clrScheme><a:fontScheme name="Research"><a:majorFont><a:latin typeface="{FONT}"/><a:ea typeface="{FONT}"/><a:cs typeface="{FONT}"/></a:majorFont><a:minorFont><a:latin typeface="{FONT}"/><a:ea typeface="{FONT}"/><a:cs typeface="{FONT}"/></a:minorFont></a:fontScheme><a:fmtScheme name="Research"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst>'+''.join('<a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/></a:ln>' for _ in range(3))+'</a:lnStyleLst><a:effectStyleLst>'+('<a:effectStyle><a:effectLst/></a:effectStyle>'*3)+'</a:effectStyleLst><a:bgFillStyleLst>'+('<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'*3)+'</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>'
    put('ppt/theme/theme1.xml',theme,'application/vnd.openxmlformats-officedocument.theme+xml')
    put('ppt/slideMasters/slideMaster1.xml',f'<p:sldMaster xmlns:p="{PNS}" xmlns:a="{ANS}" xmlns:r="{RNS}"><p:cSld><p:spTree>{group}</p:spTree></p:cSld><p:clrMap accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" bg1="lt1" bg2="lt2" folHlink="folHlink" hlink="hlink" tx1="dk1" tx2="dk2"/><p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>','application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml')
    put('ppt/slideMasters/_rels/slideMaster1.xml.rels',rel([('rId1','slideLayout','../slideLayouts/slideLayout1.xml'),('rId2','theme','../theme/theme1.xml')]))
    put('ppt/slideLayouts/slideLayout1.xml',f'<p:sldLayout xmlns:p="{PNS}" xmlns:a="{ANS}" xmlns:r="{RNS}" type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>{group}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>','application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml')
    put('ppt/slideLayouts/_rels/slideLayout1.xml.rels',rel([('rId1','slideMaster','../slideMasters/slideMaster1.xml')]))
    put('ppt/notesMasters/notesMaster1.xml',f'<p:notesMaster xmlns:p="{PNS}" xmlns:a="{ANS}" xmlns:r="{RNS}"><p:cSld><p:spTree>{group}</p:spTree></p:cSld><p:clrMap accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" bg1="lt1" bg2="lt2" folHlink="folHlink" hlink="hlink" tx1="dk1" tx2="dk2"/><p:notesStyle/></p:notesMaster>','application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml')
    put('ppt/notesMasters/_rels/notesMaster1.xml.rels',rel([('rId1','theme','../theme/theme1.xml')]))
    for i,s in enumerate(S,1):
        objs=[];rels=[('rIdLayout','slideLayout','../slideLayouts/slideLayout1.xml'),('rIdNotes','notesSlide',f'../notesSlides/notesSlide{i}.xml')]
        for idx,o in enumerate(s['objects'],2):
            if o['kind']=='text':objs.append(pxml(o,idx))
            elif o['kind']=='table':objs.append(tablexml(o,idx))
            else:
                chartid+=1;rid=f'rIdChart{chartid}';rels.append((rid,'chart',f'../charts/chart{chartid}.xml'))
                objs.append(frame(idx,'Editable result chart',o,f'<a:graphicData uri="{CNS}"><c:chart xmlns:c="{CNS}" r:id="{rid}"/></a:graphicData>'))
                put(f'ppt/charts/chart{chartid}.xml',chartxml(o),'application/vnd.openxmlformats-officedocument.drawingml.chart+xml')
                put(f'ppt/charts/_rels/chart{chartid}.xml.rels',rel([('rId1','package',f'../embeddings/data{chartid}.xlsx')]))
                put(f'ppt/embeddings/data{chartid}.xlsx',workbook(o),'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        put(f'ppt/slides/slide{i}.xml',f'<p:sld xmlns:p="{PNS}" xmlns:a="{ANS}" xmlns:r="{RNS}"><p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg><p:spTree>{group}{"".join(objs)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>','application/vnd.openxmlformats-officedocument.presentationml.slide+xml')
        put(f'ppt/slides/_rels/slide{i}.xml.rels',rel(rels))
        noteobj=dict(x=0,y=0,w=600,h=800,text=s['notes'],size=18,color=NAVY,role='Speaker notes')
        nx=pxml(noteobj,2).replace('<p:nvPr/>','<p:nvPr><p:ph type="body" idx="1"/></p:nvPr>')
        put(f'ppt/notesSlides/notesSlide{i}.xml',f'<p:notes xmlns:p="{PNS}" xmlns:a="{ANS}" xmlns:r="{RNS}"><p:cSld><p:spTree>{group}{nx}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>','application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml')
        put(f'ppt/notesSlides/_rels/notesSlide{i}.xml.rels',rel([('rId1','notesMaster','../notesMasters/notesMaster1.xml'),('rId2','slide',f'../slides/slide{i}.xml')]))
    put('[Content_Types].xml',f'<Types xmlns="{NS}/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'+''.join(f'<Override PartName="/{n}" ContentType="{c}"/>' for n,c in overrides)+'</Types>')
    with zipfile.ZipFile(OUT/'0050_final_presentation_v1.pptx','w',zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items():z.writestr(name,data)


def wrap(line,size,width):
    out=[];cur=''
    for ch in line:
        if cur and pdfmetrics.stringWidth(cur+ch,'CJK',size)>width:out.append(cur);cur=ch
        else:cur+=ch
    out.append(cur);return out


def pdf():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Arial Unicode MS'
    c=canvas.Canvas(str(OUT/'0050_final_presentation_v1.pdf'),pagesize=(960,540))
    for s in S:
        for o in s['objects']:
            x,y,w,h=[o[k]*.75 for k in ['x','y','w','h']]
            if o['kind']=='text':
                fs=o['size']*.75;c.setFont('CJK',fs);c.setFillColor(colors.HexColor('#'+o['color']));yy=540-y-fs
                for line in o['text'].split('\n'):
                    for t in wrap(line,fs,w):c.drawString(x,yy,t);yy-=fs*1.3
            elif o['kind']=='table':
                rh=o['rowh']*.75;fs=o['size']*.75
                for ri,row in enumerate([o['headers']]+o['rows']):
                    yy=540-y-ri*rh;xx=x
                    for cw,value in zip(o['widths'],row):
                        ww=cw*.75;c.setFillColor(colors.HexColor('#'+(NAVY if ri==0 else WHITE if ri%2==1 else PALE)));c.rect(xx,yy-rh,ww,rh,stroke=0,fill=1)
                        c.setFillColor(colors.HexColor('#'+(WHITE if ri==0 else NAVY)));c.setFont('CJK',fs)
                        for li,t in enumerate(wrap(str(value),fs,ww-12)):c.drawString(xx+6,yy-fs-5-li*fs*1.18,t)
                        xx+=ww
            else:
                fig,ax=plt.subplots(figsize=(o['w']/130,o['h']/130))
                for series in o['series']:ax.plot(np.arange(len(o['categories'])),series['values'],label=series['name'],color='#'+series['color'],lw=1.6)
                ticks=np.linspace(0,len(o['categories'])-1,6,dtype=int);ax.set_xticks(ticks,[o['categories'][t] for t in ticks],fontsize=8)
                if o['percent']:
                    from matplotlib.ticker import PercentFormatter
                    ax.yaxis.set_major_formatter(PercentFormatter(1))
                ax.set_ylabel(o['ytitle'],fontsize=9);ax.legend(fontsize=8,loc='upper left',ncol=min(3,len(o['series'])));ax.spines[['top','right']].set_visible(False)
                if o['categories'][0]<'2022-01' and o['categories'][-1]>'2022-01':
                    ix=next(j for j,v in enumerate(o['categories']) if v>='2022-01');ax.axvline(ix,color='#'+NAVY,ls='--',lw=.8)
                fig.tight_layout();buf=io.BytesIO();fig.savefig(buf,format='png',dpi=160);plt.close(fig);buf.seek(0)
                from reportlab.lib.utils import ImageReader
                c.drawImage(ImageReader(buf),x,540-y-h,width=w,height=h,mask='auto')
        c.showPage()
    c.save()


if __name__=='__main__':author();pptx();pdf();print('12-slide PPTX, PDF and speaker notes created')
