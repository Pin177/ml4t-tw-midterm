"""Build the report, figures and slide source from committed result tables."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.build/deps'))
sys.path.insert(0,str(ROOT/'stages'))
import json,os
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.build/matplotlib'))
from html import escape
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,KeepTogether
from final_diagnostics import ic_ci
from report_data import load_report_panel

R=ROOT/'reports/final';FIG=R/'figures';FIG.mkdir(exist_ok=True)
OUT=ROOT/'output/pdf';OUT.mkdir(parents=True,exist_ok=True)
CJK='/System/Library/Fonts/Supplemental/Arial Unicode.ttf'
pdfmetrics.registerFont(TTFont('CJK',CJK))
NAVY='#183348';TEAL='#007F83';RED='#BB4B38';GREY='#607482'
plt.rcParams.update({'font.family':'Arial Unicode MS','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':NAVY,'text.color':NAVY,'axes.titlecolor':NAVY,'figure.facecolor':'white','axes.facecolor':'white','savefig.dpi':180})
B=ParagraphStyle('body',fontName='CJK',fontSize=10.5,leading=16,spaceAfter=8,wordWrap='CJK',textColor=colors.HexColor(NAVY))
H=ParagraphStyle('heading',parent=B,fontSize=18,leading=25,spaceAfter=16)
SUB=ParagraphStyle('sub',parent=B,fontSize=12,leading=18,spaceBefore=6,spaceAfter=7,textColor=colors.HexColor(TEAL))
CELL=ParagraphStyle('cell',parent=B,fontSize=8,leading=11,spaceAfter=0)
SMALL=ParagraphStyle('small',parent=B,fontSize=8.5,leading=12,textColor=colors.HexColor(GREY))
HEAD=ParagraphStyle('head',parent=CELL,textColor=colors.white)
story=[];source=[];page_no=0

def P(t,style=B):
    story.append(Paragraph(escape(str(t)).replace('\n','<br/>'),style));source.append(str(t)+'\n')

def T(headers,rows,widths=None,size=8):
    sty=ParagraphStyle('c',parent=CELL,fontSize=size,leading=size+3)
    data=[[Paragraph(escape(str(v)),HEAD) for v in headers]]+[[Paragraph(escape(str(v)).replace('\n','<br/>'),sty) for v in row] for row in rows]
    tab=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
    tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(NAVY)),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#EDF3F5')]),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#B4C3CA'))]))
    story.append(tab);story.append(Spacer(1,10));source.append('| '+' | '.join(headers)+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)+'\n')

def page(title):
    global page_no
    if page_no:story.append(PageBreak())
    page_no+=1;P(title,H);source.append('\n')

def risk(t):P('What could break this? '+t,SMALL)
def image(name,height=245):story.append(Image(str(FIG/name),width=510,height=height,kind='proportional'));story.append(Spacer(1,7))
def pct(v):return f'{float(v):.1%}'
def num(v):return f'{float(v):.2f}'
def ci(a,b):return f'[{a:.2f}, {b:.2f}]'


def load():
    global headline,daily,pred,panel,freeze,dsr,cost,coeff,allresults,rounds,summary
    headline=pd.read_csv(R/'headline.csv');daily=pd.read_csv(R/'daily_returns.csv',parse_dates=['date']);pred=pd.read_parquet(R/'predictions.parquet');panel=load_report_panel()
    extra=ROOT/'reports/supplement_r2/daily_returns.csv'
    if extra.exists():daily=pd.concat([daily,pd.read_csv(extra,parse_dates=['date'])],ignore_index=True)
    freeze=json.loads((R/'frozen.json').read_text());dsr=pd.read_csv(R/'dsr.csv');cost=pd.read_csv(R/'cost_sweep.csv');coeff=pd.read_csv(R/'final_coefficients.csv')
    folders={'1':'','2':'round2_c_only','3a':'round3a_exit_stack','3b':'round3b_exit_c_only','4':'round4_enet','5a':'round5a_ridge','5b':'round5b_lgbm','6a':'round6a_ridge_stop','6b':'round6b_lgbm_stop'}
    rounds={n:pd.read_csv(ROOT/'reports/windows'/folder/'results.csv').assign(round=n) for n,folder in folders.items()}
    allresults=pd.concat(rounds.values(),ignore_index=True);allresults.to_csv(R/'all_round_results.csv',index=False)
    summary=allresults[(allresults.period=='holdout')&(allresults.kind=='plateau')&(allresults.objective=='test_sharpe')]


def figures():
    cols={'5a':TEAL,'non_ml_basis':RED,'buy_hold':GREY};labels={'5a':'5a Ridge','non_ml_basis':'非 ML 價差','buy_hold':'0050 買進持有'}
    plotcols=cols.copy()
    if 'round2' in daily.strategy.unique():plotcols['round2']='#70619C';labels['round2']='第2輪（補充）'
    fig,ax=plt.subplots(figsize=(9,4.2))
    for n,c in plotcols.items():
        d=daily[daily.strategy==n].sort_values('date');ax.plot(d.date,np.cumprod(1+d.net_return),label=labels[n],color=c,lw=1.8)
    ax.axvline(pd.Timestamp('2022-01-01'),color=NAVY,ls='--',lw=1);ax.text(pd.Timestamp('2022-02-01'),ax.get_ylim()[1]*.75,'最終期間開始',fontsize=9)
    ax.set(ylabel='累積資產（起始 1）',title='扣成本權益曲線');ax.legend(loc='upper left',ncol=len(plotcols),fontsize=8);fig.tight_layout();fig.savefig(FIG/'equity.png');plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(9,5.1),sharex=True)
    for n,c in plotcols.items():
        d=daily[(daily.strategy==n)&(daily.period=='holdout')].set_index('date').net_return
        eq=(1+d).cumprod();dd=eq/eq.cummax().clip(lower=1)-1
        axes[0].plot(d.index,d.rolling(126).mean()/d.rolling(126).std()*np.sqrt(252),label=labels[n],color=c,lw=1.4)
        axes[1].plot(dd.index,dd*100,color=c,lw=1.3)
    axes[0].set(ylabel='126 日 Sharpe',title='固定模型的時間穩定性');axes[0].axhline(0,color=GREY,lw=.5);axes[0].legend(fontsize=8,ncol=3)
    axes[1].set(ylabel='最大回撤路徑（%）');fig.tight_layout();fig.savefig(FIG/'rolling_drawdown.png');plt.close(fig)
    target=panel[f'ret_{int(freeze["selected"]["y"])}']-panel.ret_1
    ds=pred.index[pred.index>='2022-01-01'];target.loc[ds[-9:]]=np.nan
    values=[]
    for i in range(125,len(ds)):
        ix=ds[i-125:i+1];z=pd.concat([pred.loc[ix,'s'],target.loc[ix]],axis=1).dropna()
        values.append((ds[i],z.iloc[:,0].corr(z.iloc[:,1],method='spearman')))
    fig,ax=plt.subplots(figsize=(9,2.7));ax.plot([v[0] for v in values],[v[1] for v in values],color=TEAL);ax.axhline(0,color=GREY,lw=.7);ax.set(ylabel='Spearman IC',title='5a 訊號的 126 日滾動 IC');fig.tight_layout();fig.savefig(FIG/'rolling_ic.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.4))
    for n,c in cols.items():
        d=cost[(cost.period=='holdout')&(cost.strategy==n)];axes[0].plot(d.cost_multiple,d.sharpe,'o-',color=c,label=labels[n])
    axes[0].set(xlabel='原設定成本倍數',ylabel='Sharpe',title='固定訊號成本敏感度');axes[0].legend(fontsize=8)
    for i,period in enumerate(['validation','holdout']):
        v=headline[(headline.period==period)&(headline.strategy=='5a')].iloc[0]
        axes[1].bar(np.array([0,1])+i*.32,[v.gross_sharpe,v.sharpe],width=.3,label='驗證' if i==0 else '最終',color=[GREY,TEAL][i])
    axes[1].set(xticks=[.16,1.16],xticklabels=['毛 Sharpe','淨 Sharpe'],title='交易成本的影響');axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/'costs.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.2))
    for ax,h in zip(axes,sorted(coeff.horizon.unique())):
        d=coeff[coeff.horizon==h].sort_values('coefficient');ax.barh(d.feature,d.coefficient*10000,color=[TEAL if x>=0 else RED for x in d.coefficient]);ax.axvline(0,color=GREY,lw=.5);ax.set(title=f'{h} 日模型標準化係數',xlabel='每 1 個訓練期標準差的報酬變化（bps）');ax.tick_params(axis='y',labelsize=8);ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    fig.tight_layout();fig.savefig(FIG/'coefficients.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,3.8))
    for i,(n,d) in enumerate(summary.groupby('round',sort=False)):
        x=np.arange(3)+(i-4)*.085;ax.bar(x,d.sort_values('window').sharpe,width=.08,label=n,color=plt.cm.viridis(i/9))
    bh=summary[summary['round']=='5a'].sort_values('window').bh_sharpe
    ax.plot(np.arange(3),bh,'ko--',label='買進持有');ax.set(xticks=np.arange(3),xticklabels=['視窗 1','視窗 2','視窗 3'],ylabel='扣成本 Sharpe',title='全部版本的段內結果（探索性）');ax.legend(ncol=6,fontsize=8);fig.tight_layout();fig.savefig(FIG/'rounds.png');plt.close(fig)


def report():
    val=headline[(headline.period=='validation')&(headline.strategy=='5a')].iloc[0]
    ho=headline[(headline.period=='holdout')&(headline.strategy=='5a')].iloc[0]
    bh=headline[(headline.period=='holdout')&(headline.strategy=='buy_hold')].iloc[0]
    nm=headline[(headline.period=='holdout')&(headline.strategy=='non_ml_basis')].iloc[0]
    page('1 研究假說與初始規劃的改變')
    P('0050 機器學習交易研究',SUB);P('期末報告初稿｜2026 年 12 月 13 日',SMALL)
    P('本研究檢驗：前一日公開的台指期價差、匯率與價格趨勢，是否含有可用來判斷 0050 後續報酬的資訊。機制假說是期現貨價差與資金流向代理反映短期定價壓力，而機器學習將多個弱訊號整合為持有或空手的決策。')
    P('本稿以此 branch 在 2026/12/2 鎖定的 0050 初版規格為研究起點，追蹤每次修改的機制、原因與結果。研究者的期中原提案及教師回饋原文尚未提供，本稿先對照 0050 初版，交件前再補正式的期中變更對照。')
    T(['項目','0050 初版規劃','最後 5a'],[['標的／頻率','0050／日線，僅做多','不變，全額或空手'],['假說／特徵','價差、call wall、基本面、匯率、波動','價差、匯率與 AMA，兩天期分開輸入'],['資料範圍','開發至 2021，2022–2026 保留','不變，最後才執行 holdout'],['篩選','12 次單變量檢定，三道規則','保留失敗紀錄，改看模型層級'],['模型','先檢查特徵預測力，架構待定','六輪比較後選雙天期 Ridge'],['風險／成交','08:30 決策、當天開盤','成本完整，最後不加入 ATR 停損']],[75,210,225])
    P(f'5a 最終期間淨 Sharpe {ho.sharpe:.2f}，0050 被動基準 {bh.sharpe:.2f}。本稿同時報告不確定性與搜尋偏誤，避免只用終值判斷研究成敗。')
    risk('期現貨價差含股利與持有成本，匯率也只是資金流向代理。相關性不能直接證明所述經濟機制。')

    page('2 設定、切分與證據邊界')
    P('0050 研究線原始卡片於 2026/12/2 鎖定：開發資料只到 2021 年底，2022/1–2026/11 留作最後測試。價格特徵一律落後一個交易日；交易只做多或空手，不槓桿、不放空。')
    import s04_windows as w
    dev=panel.loc[panel.index <= '2021-12-31']
    rr=[]
    for i,start in w.WINDOWS:
        per=w.window_periods(dev.index,start)
        rr.append([str(i)]+[f'{v[0]:%Y/%m/%d}\n至 {v[-1]:%Y/%m/%d}' for v in per.values()])
    T(['視窗','訓練 60%','選參 20%','段內 20%'],rr,[40,156,157,157])
    P('三個視窗各自從頭建模與選參，視窗之間的訓練日可重疊，三段段內測試互不重疊。每輪先鎖定流程，再一次跑完三窗；但後續研究設計已看過先前段內結果，因此第 2 輪後不能視為完全獨立的確認測試。')
    T(['最終 5a','固定設定'],[['模型訓練',f'{freeze["train"][0]} 至 {freeze["train"][1]}'],['選參驗證',f'{freeze["validation"][0]} 至 {freeze["validation"][1]}'],['最後測試','2022-01-01 至 2026-11-30，依實際交易日'],['版本／再訓練','bdb0584／選參後不再訓練'],['內層折','5 個連續區塊，前後排除 y 天']],[100,410])
    risk('內層是可使用其他較晚訓練區塊的 purged blocked CV，不是嚴格單向 walk-forward；目標截尾界限亦取整個外層訓練期。這些限制須與最後測試的時間隔離分開理解。')

    page('3 資料來源與時點正確性')
    T(['資料','實際來源／最早可用時間'],[['0050、2330、加權日線','FinMind 轉載交易所，t−1 收盤後'],['台指期與選擇權','FinMind 轉載期交所，t−1 日盤行情'],['美元兌新台幣','臺灣銀行牌告即期買賣中價，嚴格早於 t'],['台積電營收／季報','FinMind 轉載公開資訊觀測站，公告期限後首交易日'],['加權指數盤中','證交所 MI_5MINS_INDEX，每日組 5 根小時／半小時收盤值'],['0050 除息／分割','除息參考價資料；分割依元大投信公告']],[135,375])
    P('價格來源保留未還原 OHLC 供成交與檔位計算；特徵、標籤與持有損益使用一致的還原 OHLC。不能把已還原價格再除以 4。2025/6/11–6/17 停止交易，6/18 恢復，沒有捏造停牌期間的 0050 成交價。為保持原特徵定義，復牌日沿用前次 0050 交易日對齊的落後特徵，未額外利用停牌期間新資訊。')
    P('分割前價格乘 1/4，與歷次除息 after_price / before_price 因子累乘。還原使用精確 1/4；188.65 / 4 = 47.1625，官方交易參考價四捨五入為 47.16，兩者用途不同。測試確認既有 4,446 筆開發樣本的還原因子與舊版完全一致。實際 6/10 與 6/18 原始收盤為 188.65 與 47.57；還原後跨停牌期間報酬約 +0.864%，已移除分割造成的約 −74.8% 假跌幅。')
    quality=pd.read_csv(R/'data_quality.csv');T(['品質檢查','本次輸出'],[['最終交易日數',str(int(ho.n))],['使用特徵缺值／非有限值',f'{quality.missing.sum()}／{quality.nonfinite.sum()}'],['原始資料與特徵檢查','唯一排序日期、完整截止日、停牌日期隔離'],['原始來源限制','FinMind 為第三方轉載；未取得逐筆歷史修正版本']],[180,330])
    risk('第三方資料修正、期貨換月及原始公布時間誤差都會影響真實可得資訊。歷史季報採法定期限仍不能恢復資料庫曾經的修正版本。')

    page('4 標籤與最後採用的特徵')
    P('決策日 t 的 h 日目標定義為調整後 Close(t+h−1) / Open(t) − 1。x=1 是當日開盤至收盤，y∈{5,10,20}，訊號 s=Ĉy−Ĉ1。它近似衡量扣除當日盤中變動後的較後段報酬差，不是精確的複利遠期報酬，也不等於策略當日獲利。')
    P('訓練資料最後 y−1 天刪除，避免標籤跨入選參期。標籤在訓練期以第 1／99 分位截尾，實際回測使用未截尾報酬。模型標準化只用訓練資料，買賣門檻取訓練期 OOF 訊號的分位數。')
    T(['特徵','1 日模型','y 日模型','定義'],[['tx_basis','✓','✓','(近月期貨收盤−加權收盤)／加權收盤'],['taiex_h_ama_slope_1','✓','—','加權指數小時 AMA 一根斜率'],['taiex_h_ama_acc_1','✓','—','小時 AMA 斜率變化'],['usdtwd_ama_acc_1','✓','—','美元匯率日線 AMA 加速度'],['etf0050_ama_slope_1','✓','✓','0050 日線 AMA 一日斜率'],['usdtwd_ama_slope_1','—','✓','美元匯率 AMA 一日斜率'],['usdtwd_chg_20','—','✓','美元匯率 20 日變動率']],[135,50,50,275])
    P('AMA 固定效率比回看 10 根、快慢參數 2／30，前 30 根暖機。1 日與 y 日模型分別使用 5 個和 4 個特徵；不得把規格書較早的 9／7 個候選誤寫為最終實際輸入。')
    risk('y 日標籤高度重疊，日數不是獨立樣本數。AMA 與匯率特徵共線，係數會受樣本區間與正則化影響。')

    page('4.1 初始篩選包含哪些失敗')
    P('最初規則要求 IC 信賴區間不含零且符合事前方向、前後半段同號，以及錯開 20 天後 placebo 明顯減弱；12 次檢定另做 Bonferroni 校正。沒有特徵同時通過全部預先規則，這個負結果保留。')
    d=pd.read_csv(ROOT/'reports/feature_screen.csv');T(['特徵','目標','IC','95% CI'],[[r.feature,str(r.label),f'{r.ic:.3f}',f'[{r.ci_lo:.3f}, {r.ci_hi:.3f}]'] for _,r in d.iterrows()],[145,100,60,205])
    P('台指期價差對一日報酬呈穩定負 IC，但事前未指定方向，只能列為發現，不能追認為已通過原假說。call wall 接近零；營收與帳面市值比弱。波動預測未來波動的 IC 很高，但 placebo 也高，主要反映持續性。')
    P('v2 改把單變量篩選當參考，交給正則化與模型層級判斷。第 5 輪先以 1 日 |IC|≥0.02、5／10／20 日 |IC| 皆≥0.02 形成 9／7 個候選，實作再縮成 5／4 個。縮減的逐項理由未完整寫入舊規格，本稿依程式呈現，不補造事前理由。這張參考表用過段內期間，因此 5a／5b 的段內分數有選擇偏誤。折溢價因缺歷史 NAV 暫緩，帳面市值比因資料較晚起始未列入最終輸入。')
    risk('看過結果後放寬門檻會改變原本證據意義。失敗特徵與反向結果都不能從報告刪除。')

    page('5 模型迭代：第 1 至第 3 輪')
    T(['版本','做法與原因','看到什麼'],[['1','A Logistic 預測方向、B Ridge 預測波動、C Ridge 整合 OOF 與 12 特徵','A 接近隨機；B 預測波動有力；C 不穩定勝過不用 C 的預測對照'],['2','C 直接吃特徵，檢查 A／B 堆疊有沒有增益','第二窗改善，第一／三窗較差，沒有一致提升'],['3a','堆疊架構、x 固定 1，訊號要賣但預測今日強則改收盤賣','很少觸發，沒有穩定收益'],['3b','直接 C 加同樣出場時機規則','多數效果很小，增加搜尋維度未換得穩健改善']],[50,245,215])
    P('第 1、2 輪每窗 12 組模型 × 24 組門檻 = 288 組；第 3a／3b 每窗 6 組模型 × 24 門檻 × 4 個出場門檻 = 576 組。第 1、2 輪各 864 組，第 3a／3b 各 1,728 組。')
    P('第 3 輪固定原參數、只將收盤出場門檻改回永遠開盤賣，貢獻落在約 −0.5 至 +2.9 個百分點，多數視窗沒有觸發。這個拆解說明改變選參結果和出場機制本身不能混為一談。')
    T(['版本','窗1 報酬／Sharpe','窗2','窗3'],[[n]+[f'{r.total:.1%} / {r.sharpe:.2f}' for _,r in summary[summary['round']==n].sort_values('window').iterrows()] for n in ['1','2','3a','3b']],[50,153,153,154])
    risk('多層 OOF 並未完全巢狀隔離，原設計的門檻 OOF 有輕微洩漏。段內結果交易少，又因反覆設計已成探索資料。')

    page('5.1 第 4 至第 6 輪與最終選版')
    T(['版本','變更與理由','結論'],[['4','22 特徵、Elastic Net，想由稀疏正則化處理共線與篩選','36 個 C 模型有 11 個係數全零；長天期歸零使訊號變成短天期預測負號，第三窗回撤 −25.1%'],['5a','分開 1 日／y 日特徵，目標截尾，Ridge','三窗較均衡，最差 Sharpe 0.91；採為最終候選'],['5b','同樣資料與交易，改 LightGBM','第三窗 Sharpe 2.46，但前兩窗 0.47／0.96'],['6a／6b','第 5 輪加固定 1.5 × 5 日 ATR 停損，重新選參','固定第 5 輪參數後只加停損，六組段內報酬全下降']],[55,225,230])
    image('rounds.png',235)
    P('選 5a 的理由是簡單可解釋、最差視窗較好，且不依賴單一第三窗亮點。這是開發結果上的選擇，不是顯著優於所有模型的統計結論。所有其他版本均保留在附錄。')
    risk('選擇較均衡版本仍有研究者自由度。第 5 輪特徵已看過段內資料，不能用那三段宣稱穩健泛化。')

    page('5.2 最終模型與非 ML 基準')
    P('最終選參延用原定 2014–2021 視窗，依 60:20 正規化為 75% 訓練、25% 驗證。候選 y 為 5／10／20，買入分位 b 為 60／65／70／80／90，賣出 q 為 20／30／40／50／60 且 q<b，共 72 組。')
    P('每組與僅一個參數相差一格的相鄰組合取平均，最高者為參數高原；自身驗證買進少於 5 次不列入選擇，同分優先買進次數較多。主目標在此次凍結前固定為扣成本 Sharpe，沒有同時從兩個目標挑最後結果。')
    T(['模型設定','固定值'],[['x／y／k','1／10／1'],['b／q','60／20'],['買入 B／賣出 Q',f'{freeze["B"]:.6f}／{freeze["Q"]:.6f}'],['Ridge λ（1 日／10 日）','1000／1000'],['選參後重新訓練','否，保留訓練期固定模型'],['非 ML 基準','s = −前一日 tx_basis，24 組門檻以相同驗證高原規則選'],['非 ML b／q','90／20'],['被動基準','0050 在各期第一天開盤買入並持有']],[180,330])
    image('coefficients.png',200)
    risk('λ 都達網格上限，代表收縮很強，模型更接近弱預測器。門檻只使用排序，預測幅度小也會交易，沒有保證單筆期望報酬足以覆蓋成本。')

    page('6 回測、交易成本與風控')
    P('每日 08:30 以先前資訊計算訊號，空手且 s>B 則當天開盤買入全額；持有且 s<Q 則開盤全賣。每段從空手開始，期末收盤計價，不強制平倉。現金利率為零。0050 停牌期間沒有新決策或成交，跨停牌報酬在下一個交易日反映。')
    T(['項目','設定'],[['買賣手續費','每邊 0.1425%，全額'],['ETF 證交稅','只在賣出收 0.1%'],['滑價','買入開盤加 2 檔，賣出開盤減 2 檔'],['價格檔位','使用未還原價；50 元以下 0.01，以上 0.05'],['漲跌停','2015/6/1 前 ±7%，其後 ±10%；觸及無法成交則延後'],['風控','只做多／空手；無槓桿；不加入第 6 輪 ATR 停損'],['換手率','實際買賣動作數 × 252／交易日數，全額單邊名目換手']],[150,360])
    image('costs.png',240)
    P(f'5a 最終毛 Sharpe {ho.gross_sharpe:.2f}，淨 Sharpe {ho.sharpe:.2f}。固定訊號另做 0／0.5／1／1.5／2／3 倍成本敏感度；損益兩平額外成本為每邊 {ho.break_even_extra_bps:.1f} bps，定義為在原成本上再加費直到期末資產回到 1，不代表能打敗被動基準。若原成本下已虧損，額外容許成本記為 0。')
    risk('開盤全部成交、固定兩檔滑價與忽略市場衝擊是簡化假設；日線 ATR 停損無法知道盤中成交順序，所以最後沒有靠該機制提高結果。')

    page('6.1 總表、信賴區間與搜尋校正')
    T(['指標','5a 驗證','5a 最終','非 ML 最終','被動最終'],[
      ['總報酬',pct(val.total),pct(ho.total),pct(nm.total),pct(bh.total)],
      ['年化報酬',pct(val.annual),pct(ho.annual),pct(nm.annual),pct(bh.annual)],
      ['淨 Sharpe',num(val.sharpe),num(ho.sharpe),num(nm.sharpe),num(bh.sharpe)],
      ['Sharpe 95% CI',ci(val.sharpe_lo,val.sharpe_hi),ci(ho.sharpe_lo,ho.sharpe_hi),ci(nm.sharpe_lo,nm.sharpe_hi),ci(bh.sharpe_lo,bh.sharpe_hi)],
      ['IC',f'{val.ic:.3f}',f'{ho.ic:.3f}',f'{nm.ic:.3f}','不適用'],
      ['IC NW 95% CI',ci(val.ic_lo,val.ic_hi),ci(ho.ic_lo,ho.ic_hi),ci(nm.ic_lo,nm.ic_hi),'不適用'],
      ['最大回撤',pct(val.mdd),pct(ho.mdd),pct(nm.mdd),pct(bh.mdd)],
      ['年換手／持有比',f'{val.turnover:.2f}／{val.exposure:.0%}',f'{ho.turnover:.2f}／{ho.exposure:.0%}',f'{nm.turnover:.2f}／{nm.exposure:.0%}',f'{bh.turnover:.2f}／100%'],
      ['毛 Sharpe',num(val.gross_sharpe),num(ho.gross_sharpe),num(nm.gross_sharpe),num(bh.gross_sharpe)],
      ['額外損平 bps/邊',num(val.break_even_extra_bps),num(ho.break_even_extra_bps),num(nm.break_even_extra_bps),num(bh.break_even_extra_bps)],
      ['風險 overlay','無，持有或空手','無，持有或空手','相同','被動持有']],[100,102,103,103,102],7.5)
    P('Sharpe = 日報酬平均／標準差 × √252，無風險利率設零。IC 為訊號對實際 ret_y−ret_1 的時序 Spearman 相關，以秩相關 influence function 的 Newey–West 長期變異數近似 95% 區間，帶寬至少 y−1。Sharpe 區間使用循環區塊 bootstrap，區塊 20 日、2,000 次、固定種子；它不是模型優於基準的配對顯著性檢定。')
    d=dsr[dsr.period=='holdout'].iloc[0]
    P(f'DSR 使用本研究線策略層 6,576 組搜尋（歷史 6,480＋最終 ML 72＋非 ML 24），以所有開發期候選 Sharpe 的離散程度估計搜尋門檻。最終 DSR={d.dsr:.6f}，對應預期最大年化 Sharpe 門檻 {d.expected_max_sharpe_annual:.2f}。內層模型超參數另外揭露，不能把這個 DSR 當成無條件的成功機率。追加第二輪後的搜尋數與感度另列附錄F。')
    risk('候選高度相關、期間不同、內層與人工搜尋難以精確折算。DSR 與 bootstrap 都依賴模型假設，不能取代對開發期探索自由度的完整揭露。')

    page('7 最終結果與權益曲線')
    P(f'最後測試期 5a 累積報酬 {ho.total:.1%}、年化 {ho.annual:.1%}、Sharpe {ho.sharpe:.2f}、最大回撤 {ho.mdd:.1%}。同期間非 ML 價差基準報酬 {nm.total:.1%}、Sharpe {nm.sharpe:.2f}；買進持有報酬 {bh.total:.1%}、Sharpe {bh.sharpe:.2f}。')
    image('equity.png',300)
    P('圖中驗證期與最後測試期銜接顯示，垂直線標出 2022 年開始。兩期都依規格從空手起算，銜接資產只是展示，模型沒有跨線再訓練。所有結果來自同一固定模型，沒有依最後測試結果更換 y、門檻或停損。')
    P(f'相較驗證，IC 從 {val.ic:.3f} 變為 {ho.ic:.3f}，淨 Sharpe 從 {val.sharpe:.2f} 變為 {ho.sharpe:.2f}。需同時看訊號是否仍有排序力、現金期間的機會成本，以及樣本內選參造成的驗證樂觀程度。')
    risk('最後期間長度與市場狀態和驗證不同。保留期間未用於調參，但單次測試仍有抽樣與市場狀態的不確定性。')

    page('7.1 時間穩定性與回撤')
    image('rolling_drawdown.png',330)
    image('rolling_ic.png',190)
    P('滾動指標只作診斷，沒有用來回頭選門檻或變更交易。126 日窗口彼此重疊，短期數值跳動不能當作獨立多次實驗。回撤依策略日報酬計算，峰值包含起始資產 1。',SMALL)
    risk('單一年度或單一復甦行情可能主導總成績，滾動相關改善也可能沒有轉成可成交的淨報酬。')

    page('7.2 價值在哪些年份流失')
    annual=[]
    for (year,n),d in daily[daily.period=='holdout'].groupby([daily.date.dt.year,'strategy']):
        rr=d.net_return.to_numpy();annual.append(dict(year=year,strategy=n,total=np.prod(1+rr)-1))
    a=pd.DataFrame(annual).pivot(index='year',columns='strategy',values='total')
    if 'round2' in a.columns:
        T(['年份','5a','第2輪（補充）','非 ML 價差','0050 被動'],[[str(y),pct(r['5a']),pct(r['round2']),pct(r['non_ml_basis']),pct(r['buy_hold'])] for y,r in a.iterrows()],[70,110,110,110,110])
    else:
        T(['年份','5a','非 ML 價差','0050 被動'],[[str(y),pct(r['5a']),pct(r['non_ml_basis']),pct(r['buy_hold'])] for y,r in a.iterrows()],[80,143,143,144])
    P('2026 年只到 11 月底。上表把實際連續持倉報酬依曆年分組，不在每年重新開倉；因此不能把年度列看成重新最佳化的策略。')
    T(['診斷層','應如何解讀'],[['訊號','看最終 IC 與 NW 區間，不能只看模型係數方向'],['部位','全額／零造成曝險不連續，多頭中空手會錯過上漲'],['交易','比較毛淨 Sharpe 與成本曲線，確認成本是否主要來源'],['風控','第 6 輪停損缺乏一致改善，最後維持 5a 規則'],['泛化','λ 上限、交易少與跨窗參數變動，表示可預測訊號弱']],[90,420])
    P(f'最終共買進 {int(ho.buys)} 次，持有比例 {ho.exposure:.1%}，漲跌停受阻 {int(ho.blocked)} 次。交易筆數少時，平均績效與損平成本都可能被少數長行情支配。')
    P('主要落差集中在 2026 年：截至 11 月，5a 為 −21.9%，被動為 +50.7%；2025 年也只賺 6.3%，低於被動 36.9%。5a 最大回撤從 2026/7/3 的資產高點延伸至 11/20。持有約57%的時間，仍承受32%回撤，未換得明顯風險保護。毛 Sharpe 也僅0.33，因此成本不是主要且唯一的失敗來源。')
    risk('年度拆解是看到結果後的解釋，不能反推「只在好年份交易」的新規則。因果歸因仍需要額外預先設計。')

    page('7.3 結論、證據限制與一個下一步')
    classification=('符號反轉，最終 IC 區間全為負' if ho.ic_hi<0 else '排序點估計反轉，但 IC 區間仍包含零' if ho.ic<0 else '尚無定論，IC 區間包含零' if ho.ic_lo<=0<=ho.ic_hi else '訊號仍正但衰退' if ho.ic<val.ic else '訊號排序能力保留')
    P(f'結果診斷：{classification}。驗證 IC 為正且區間排除零，最後轉為負點估計且區間含零，未支持保留期間的正預測力。5a 的總報酬與 Sharpe 都遠低於被動，回撤卻相近；本研究不能據此宣稱穩定的擇時超額價值。訊號衰退與部位落差比成本更能解釋失敗，成本仍進一步拖累。')
    P('最終 holdout 為事前保留的 2022–2026，未用於本研究線的模型選擇與參數調整。本次先在 bdb0584 凍結 5a，再下載該期間原始資料並執行一次。凍結後的操作與統計診斷修改均留下紀錄，沒有改動模型、門檻、交易規則或測試期間。')
    P('真正需要保留的限制是開發期：段內 holdout 已參與後續設計，5a 特徵篩選也使用過該期間。內層為 purged blocked CV，並非嚴格向前驗證；門檻與多次模型選擇仍有探索自由度。本稿因此把歷史六輪定位為探索，把本次固定 5a 單次測試作為保留期間的最終評估。')
    if (ROOT/'reports/supplement_r2/COMPLETED.json').exists():
        P('看到5a結果後追加的第二輪，最後總報酬33.3%、Sharpe0.44，比5a好，但回撤仍達32.8%，且IC約0；兩者均未追上被動基準。第二輪以同樣時間切分、訓練與驗證選參完成，完整補充結果見附錄F。')
    P('一個下一步：保留目前模型與交易規則，做自凍結日起的前瞻紙上交易，事先固定觀察期與成功標準，再累積真正新的決策資料。先以這個檢驗處理證據問題，不再利用本次最後測試重調模型。',SUB)
    P('交件前仍須補入組員資訊、本人期中提案與教師回饋對照，以及截止與上傳位置。本稿只使用可核對的資料與版本紀錄，不替缺少的文件編造內容。')
    risk('若研究者繼續依這段結果反覆調整，新的回測仍屬探索，不能再把同一期間當最終確認樣本。')

    # Appendix: all versions, both objectives, plateau and single-best, both periods.
    rows=[]
    for _,r in allresults.iterrows():
        rows.append([r['round'],str(int(r.window)),'S' if r.objective=='test_sharpe' else 'E','P' if r.kind=='plateau' else 'M','V' if r.period=='test' else 'H',f'{int(r.x)}/{int(r.y)}/{int(r.k)}',f'{int(r.b)}/{int(r.q)}',str(int(r.get('u',100))) if pd.notna(r.get('u',100)) else '100',pct(r.total),num(r.sharpe),pct(r.mdd),str(int(r.buys))])
    for i in range(0,len(rows),28):
        page(f'附錄 A 全部回測結果（{i+1}–{min(i+28,len(rows))}／{len(rows)}）')
        P('S=Sharpe 選參、E=超額報酬選參；P=參數高原、M=單點最佳；V=選參期、H=段內測試。報酬均扣成本。兩種目標選到同一組時仍完整保留。',SMALL)
        T(['輪','窗','目','選','期','x/y/k','b/q','u','報酬','Sharpe','回撤','買進'],rows[i:i+28],[24,22,20,20,20,49,45,27,67,48,67,41],7)
    modelrows=[]
    folders={'1':'','2':'round2_c_only','3a':'round3a_exit_stack','3b':'round3b_exit_c_only','4':'round4_enet','5a':'round5a_ridge','5b':'round5b_lgbm','6a':'round6a_ridge_stop','6b':'round6b_lgbm_stop'}
    def shown(v):return '—' if pd.isna(v) else f'{v:.3f}'
    for name,folder in folders.items():
        directory=ROOT/'reports/windows'/folder
        selected=pd.read_csv(directory/'selected.csv')
        selected=selected[selected.kind=='plateau']
        met=pd.read_csv(directory/'model_metrics.csv')
        for _,sel in selected.iterrows():
            mm=met[(met.period=='holdout')&(met.window==sel.window)&(met.x==sel.x)&(met.y==sel.y)&(met.k==sel.k)]
            if mm.empty:continue
            def one(h,c):
                z=mm[mm.horizon.astype(str)==str(h)]
                return z[c].iloc[0] if len(z) and c in z else np.nan
            modelrows.append([name,str(int(sel.window)),'S' if sel.objective=='test_sharpe' else 'E',f'{int(sel.x)}/{int(sel.y)}/{int(sel.k)}',shown(one(int(sel.x),'ic_C')),shown(one(int(sel.y),'ic_C')),shown(one('y-x','ic_C')),shown(one('y-x','ic_base')),shown(one(int(sel.y),'auc_A')),shown(one(int(sel.y),'ic_B'))])
    for i in range(0,len(modelrows),22):
        page(f'附錄 B 選定模型的段內診斷（{i+1}–{min(i+22,len(modelrows))}）')
        P('各輪兩種目標的參數高原模型。ICx／ICy 是 C 對各天期報酬的 IC；ICs 對 ret_y−ret_x；base 是原 A／B 公式預測對照，仍使用 ML，不等於最後的非 ML 負價差策略。既有檔只有點估計，沒有追認為含信賴區間的確認證據。',SMALL)
        T(['輪','窗','目','x/y/k','ICx','ICy','ICs','base ICs','A AUCy','B ICy'],modelrows[i:i+22],[28,24,24,59,61,61,61,68,63,61],7)
    page('附錄 C 初始規劃與版本追蹤')
    P('初版規格於 2026/12/2 鎖定，研究標的是 0050 日線，08:30 決策、當日開盤成交。初始卡片關注 call wall、折溢價、台積電帳面市值比與營收、匯率、台指期價差及波動率。')
    T(['階段','規劃／修改','原因或限制'],[['v1','單變量 IC、前後半段、placebo、Bonferroni','先檢查候選的證據，12 次正式檢定均未全過'],['資料調整','折溢價暫緩，自算 IV30 替代官方歷史 VIXTWN','缺歷史 NAV，官方波動率下載歷史不足'],['v2／v3','AMA、x/y 天期、模型層級與三視窗','研究者改採整合弱訊號，流程先鎖定再跑'],['v4','加速度與加權指數小時 AMA','檢驗更快的趨勢變化，無免費0050長期盤中資料'],['v5／第5輪','依天期分開輸入，截尾，Ridge／LightGBM','探索後進一步簡化，實際輸入以程式為準'],['第6輪','固定 ATR 停損與效果拆解','檢查風控本身是否改善，最後不採用']],[65,225,220])
    P('版本證據：f816e35（初版特徵規格）、6b97c80／cb13ae0（驗證與高原規則）、489afde（第1輪程式）、0094872（第2輪）、6b32a2f（第3輪）、667f96b（第5輪）、527f0a7（第6輪），最後以 bdb0584 凍結 5a。')
    P('期中原提案與教師回饋待研究者提供後，再將本頁與正文第1頁補成正式的期中到期末變更對照。完整版本與執行記錄保留於 repo。')
    risk('部分舊規格仍停在候選清單，實作已進一步簡化。應同時核對版本與程式，不能把後來選擇補寫成最初假說。')
    page('附錄 D 試驗帳本、版本與重現方式')
    T(['項目','次數／檔案'],[['第1／第2輪','864／864'],['第3a／第3b輪','1,728／1,728'],['第4輪','432'],['第5a／5b輪合計','432'],['第6a／6b輪合計','432'],['歷史策略層','6,480'],['最終 5a／非 ML','72／24'],['5a評估時搜尋合計','6,576'],['後續追加第二輪','288，累計6,864；詳附錄F'],['內層搜尋','Ridge 7 個 λ；Elastic Net 21 組；LightGBM 4 個樹數，各有5折，未等同獨立策略試驗']],[170,340])
    P('原始 repo：https://github.com/Pin177/ml4t-tw-midterm。工作分支 etf0050-final-report，凍結 commit bdb0584。程式、結果與交件檔案以 etf0050-final-report 分支及其 PR 版本為準；原始資料另以 SHA256 清單核對。')
    P('setup.yaml / reports/final/frozen.json 保存最終設定；model.pkl 保存凍結模型。predictions.parquet、daily_returns.csv、trades.csv 保存一次評估的輸出；headline.csv、cost_sweep.csv、dsr.csv 與 figures 可由這些輸出核對。all_round_results.csv 及 historical_trial_ledger.csv 提供全輪明細。')
    P('根目錄 README 的期末段落列出資料重建、評估守門與報告重建指令。已完成的最後測試不可直接重跑 evaluate；報告重新排版只讀保存結果，不重新預測、不重新選參。')
    risk('FinMind 與證交所後續修正可能改變重新下載結果；必須保留原始快照與 SHA256 清單，不能保證只靠網址就重現同一歷史版本。')
    page('附錄 E 參考來源與閱讀對照')
    refs=[('課程期末規範','ML4T Final Report Guide，2026/12/8，OneDrive zip 內 4 頁'),('教材第1章','流程紀律、探索與確認、regime 使用限制'),('教材第2–4章','資料時間語意、交易機制、時點正確與歷史修正'),('教材第5章','合成資料作穩健性工具，本研究未用來製造額外績效樣本'),('教材第6章','固定 setup、時序驗證、基準與搜尋帳本'),('教材第7章','標籤、特徵篩選、placebo、多重搜尋與機制反證'),('0050 分割官方公告','https://www.twse.com.tw/zh/ETFortune/announcement?company=A00005&date=20250617&fund=0050&seq=1&type=all'),('原始期末研究紀錄','docs/feature_spec.md、methodology.md、implementation_log.md'),('資料來源','https://api.finmindtrade.com/api/v4/data；https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_INDEX')]
    T(['來源','用途'],refs,[125,385])
    P('本稿以課程要求作架構，數字直接讀取 repo 結果表。參數、成本、時點、期間與報告算法均可在來源程式查核。沒有以網路上他人的策略績效替代本研究結果。')
    risk('教學要求的審核結果由老師決定，本稿公開限制不代表自動免除規範。')
    extra=ROOT/'reports/supplement_r2'
    if (extra/'COMPLETED.json').exists():
        ec=json.loads((extra/'frozen.json').read_text());eh=pd.read_csv(extra/'headline.csv');eds=pd.read_csv(extra/'dsr_search_sensitivity.csv')
        page('附錄 F 第二輪 C-only 的追加比較')
        P('此比較由研究者在看到 5a 最後測試結果後追加，因此屬補充探索，不能追認為另一個事前選定的確認測試。時間規則與主實驗相同：2014/1/2–2019/12/30 訓練、2019/12/31–2021/12/30 選參，固定後才評估 2022–2026。')
        es=ec['selected'];P(f'第二輪只用模型 C，12 個輸入；不做第5輪目標截尾。288 組驗證參數仍採扣成本 Sharpe 高原選擇。選得 x={int(es["x"])}, y={int(es["y"])}, k={int(es["k"])}, b={int(es["b"])}, q={int(es["q"])}。標準化、OOF門檻與正則化只用訓練；選參後不重訓。')
        rv=eh[eh.period=='validation'].iloc[0];rh=eh[eh.period=='holdout'].iloc[0]
        T(['指標','第2輪驗證','第2輪最後','5a最後','被動最後'],[['總報酬',pct(rv.total),pct(rh.total),pct(ho.total),pct(bh.total)],['Sharpe',num(rv.sharpe),num(rh.sharpe),num(ho.sharpe),num(bh.sharpe)],['Sharpe 95% CI',ci(rv.sharpe_lo,rv.sharpe_hi),ci(rh.sharpe_lo,rh.sharpe_hi),ci(ho.sharpe_lo,ho.sharpe_hi),ci(bh.sharpe_lo,bh.sharpe_hi)],['最大回撤',pct(rv.mdd),pct(rh.mdd),pct(ho.mdd),pct(bh.mdd)],['IC',f'{rv.ic:.3f}',f'{rh.ic:.5f}',f'{ho.ic:.3f}','不適用'],['IC 95% CI',ci(rv.ic_lo,rv.ic_hi),ci(rh.ic_lo,rh.ic_hi),ci(ho.ic_lo,ho.ic_hi),'不適用'],['買進／持有比',f'{int(rv.buys)}／{rv.exposure:.0%}',f'{int(rh.buys)}／{rh.exposure:.0%}',f'{int(ho.buys)}／{ho.exposure:.0%}','1／100%']],[100,102,103,103,102],7.5)
        P(f'追加288組後，本線策略搜尋累計6,864組。附加搜尋校正感度：第二輪 DSR={eds[eds.strategy=="round2"].dsr.iloc[0]:.6f}，5a DSR={eds[eds.strategy=="5a"].dsr.iloc[0]:.6f}。主文5a的6,576次是原凍結時的搜尋數，原始輸出保留，不回寫成另一個實驗。')
        q=json.loads((extra/'data_quality.json').read_text());P(f'最終期因特徵缺少而無新決策的天數：{q["missing_signal_days"]}。評估保留完整0050交易日；若缺訊號就不做新決策、維持既有部位並照日計價。原有段內結果未覆寫。')
        risk('追加比較已知道5a的最後表現，任何事後挑較好模型的決定都需要未來新資料確認；不能將差異的點估計視為顯著優勝。')
    def footer(canvas,doc):
        canvas.setFont('CJK',8);canvas.setFillColor(colors.HexColor(GREY));canvas.drawString(42,25,'ML4T 期末報告初稿｜5a 單次 holdout，研究限制見第 14 頁');canvas.drawRightString(A4[0]-42,25,str(doc.page))
    SimpleDocTemplate(str(OUT/'0050_final_report_v1.pdf'),pagesize=A4,leftMargin=42,rightMargin=42,topMargin=38,bottomMargin=43,title='0050 機器學習交易研究：期末報告初稿',author='ML4T Research').build(story,onFirstPage=footer,onLaterPages=footer)
    (R/'report_source.md').write_text('\n'.join(source))


if __name__=='__main__':load();figures();report()
