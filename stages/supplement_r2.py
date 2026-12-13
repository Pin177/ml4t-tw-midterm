"""User-requested round-2 comparison after seeing 5a. Exploratory, not confirmation."""
import argparse,itertools,json,pickle,hashlib,time,urllib.parse
from pathlib import Path
import numpy as np
import pandas as pd
import s01_features as f
import s04_windows as w
from final_5a import request_json,save_json,ROOT,RAW,END,START
from final_diagnostics import metrics,ic_ci,sharpe_ci
from scipy.stats import norm,skew,kurtosis

OUT=ROOT/'reports/supplement_r2'


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'frozen.json').exists():raise RuntimeError('Supplement already frozen')
    panel=pd.read_parquet(ROOT/'data/processed/development_panel.parquet')
    main=pickle.loads((ROOT/'reports/final/model.pkl').read_bytes())
    train,validation=main['train'],main['validation'];market=w.Market();w.VARIANT='c_only'
    bh=w.stats(w.buy_and_hold(market,validation));rows=[];models={}
    for x,y,k in itertools.product((1,2),w.YS,(1,5)):
        mdl=w.StackModel(panel,train,x,y,k);models[x,y,k]=mdl;pred=mdl.predict(panel,validation)
        for b,q in itertools.product(w.BS,w.QS):
            if q>=b:continue
            B,Q,_=w.thresholds(mdl,b,q,100);r,info=w.backtest(market,pred.s,B,Q);st=w.stats(r)
            rows.append(dict(x=x,y=y,k=k,b=b,q=q,u=100,B=B,Q=Q,test_sharpe=st['sharpe'],test_excess=st['total']-bh['total'],test_total=st['total'],**info))
    trials=pd.DataFrame(rows);best,_,scored=w.choose(trials,'test_sharpe')
    if best is None:raise RuntimeError('No eligible candidate')
    mdl=models[int(best.x),int(best.y),int(best.k)];B,Q,_=w.thresholds(mdl,int(best.b),int(best.q),100)
    (OUT/'model.pkl').write_bytes(pickle.dumps(dict(model=mdl,B=B,Q=Q,train=train,validation=validation)))
    scored.to_csv(OUT/'selection_trials.csv',index=False)
    cfg=dict(version='supplement-r2-v1',status='exploratory_after_5a_results',requested_after='reports/final/COMPLETED.json',
      selected=best.to_dict(),B=B,Q=Q,lambdas=mdl.lams,features=mdl.cols,
      train=[str(train[0].date()),str(train[-1].date())],validation=[str(validation[0].date()),str(validation[-1].date())],holdout=[START,END],
      refit_after_selection=False,objective='test_sharpe parameter plateau',portfolio_trials=288,total_study_portfolio_trials=6864,
      unchanged='original round 2: C-only, 12 features, no target winsorization, x in 1/2, y in 5/10/20, k in 1/5, same cost/open fills, no stop',
      missing_signal_policy='keep full market calendar; no new decision on missing features, retain position and mark daily returns',
      model_sha256=hashlib.sha256((OUT/'model.pkl').read_bytes()).hexdigest())
    save_json(OUT/'frozen.json',cfg);print(json.dumps(cfg,ensure_ascii=False,indent=2),flush=True)


def fetch():
    assert (OUT/'frozen.json').exists()
    assert not (OUT/'EVALUATION_STARTED.json').exists()
    q=urllib.parse.urlencode(dict(dataset='TaiwanStockMonthRevenue',data_id='2330',start_date=START,end_date=END))
    dst=RAW/'rev_2330_holdout.parquet'
    if not dst.exists():
        j=request_json('https://api.finmindtrade.com/api/v4/data?'+q)
        if j.get('status')!=200:raise RuntimeError(str(j)[:200])
        pd.DataFrame(j['data']).to_parquet(dst,index=False)
    old=pd.read_parquet(RAW/'rev_2330.parquet');old=old[pd.to_datetime(old.date)<START]
    pd.concat([old,pd.read_parquet(dst)],ignore_index=True).to_parquet(RAW/'rev_2330.parquet',index=False)
    frames=[]
    for s in pd.date_range(START,END,freq='3MS'):
        e=min(s+pd.DateOffset(months=3)-pd.Timedelta(days=1),pd.Timestamp(END))
        dst=RAW/f'txo_{s:%Y%m}_holdout.parquet'
        if not dst.exists():
            q=urllib.parse.urlencode(dict(dataset='TaiwanOptionDaily',data_id='TXO',start_date=f'{s:%Y-%m-%d}',end_date=f'{e:%Y-%m-%d}'))
            j=request_json('https://api.finmindtrade.com/api/v4/data?'+q)
            if j.get('status')!=200 or not j.get('data'):raise RuntimeError(str(j)[:200])
            pd.DataFrame(j['data']).to_parquet(dst,index=False);time.sleep(.5)
        d=pd.read_parquet(dst);frames.append(d);print(dst.name,len(d),flush=True)
    old=pd.read_parquet(RAW/'txo.parquet');old=old[pd.to_datetime(old.date)<START]
    pd.concat([old]+frames,ignore_index=True).to_parquet(RAW/'txo.parquet',index=False)


def panel_and_market():
    p=pd.read_parquet(ROOT/'data/processed/final_panel.parquet');dev=pd.read_parquet(ROOT/'data/processed/development_panel.parquet')
    raw,adj=f.adjusted_0050(end=END);cal=raw.index
    load0=f.load
    def option_load(name,end=END):
        d=load0(name,end=end)
        return d[d.date>='2021-11-01'].copy() if name in ['tx','txo'] else d
    f.load=option_load
    try:
        ix=f.prices('px_taiex',end=END).close
        opt=f.option_features(ix.loc[ix.index>='2021-11-01']).reindex(cal)
    finally:f.load=load0
    for c in ['iv30','call_wall_dist','days_to_expiry']:p[c]=opt[c].shift(1)
    # Basis already matches the frozen 5a implementation; rebuild RV and macro inputs.
    p['rv20']=(np.log(adj.close).diff().rolling(20).std()*np.sqrt(252)).shift(1);p['vrp']=p.iv30-p.rv20
    p['tsmc_rev_accel']=f.revenue_accel(cal)
    fx=load0('usdtwd',end=END);fx=fx[(fx.spot_buy>0)&(fx.spot_sell>0)]
    mid=((fx.spot_buy+fx.spot_sell)/2).groupby(fx.date).last().sort_index()
    for n in [1,5]:p[f'usdtwd_chg_{n}']=(mid/mid.shift(n)-1).reindex(cal-pd.Timedelta(days=1),method='ffill').to_numpy()
    for h in [1,2,5,10,20]:
        p[f'ret_{h}']=adj.close.shift(-(h-1))/adj.open-1
        pv=np.log(raw.high/raw.low)**2/(4*np.log(2))
        p[f'vol_{h}']=np.sqrt(pv.rolling(h).mean().shift(-(h-1))*252)
    # Keep every development value identical to the original round-2 data snapshot.
    for c in dev.columns:
        if c not in p:p[c]=np.nan
        p.loc[dev.index,c]=dev[c]
    old_adj,old_load=w.adjusted_0050,w.load
    w.adjusted_0050=lambda:(raw,adj);w.load=lambda name:load0(name,end=END)
    try:mkt=w.Market()
    finally:w.adjusted_0050=old_adj;w.load=old_load
    return p,mkt


def evaluate():
    cfg=json.loads((OUT/'frozen.json').read_text());assert hashlib.sha256((OUT/'model.pkl').read_bytes()).hexdigest()==cfg['model_sha256']
    p,mkt=panel_and_market();w.VARIANT='c_only';bundle=pickle.loads((OUT/'model.pkl').read_bytes());mdl=bundle['model']
    days=p.index[(p.index>=START)&(p.index<=END)]
    missing=p.loc[days,mdl.cols].isna().any(axis=1)
    save_json(OUT/'data_quality.json',dict(n=len(days),missing_signal_days=int(missing.sum()),missing_dates=[str(d.date()) for d in days[missing]]))
    with (OUT/'EVALUATION_STARTED.json').open('x') as fp:json.dump(dict(started_at=pd.Timestamp.now(tz='UTC').isoformat(),setup=cfg),fp,default=str)
    pred=mdl.predict(p,bundle['validation'].append(days));pred.to_parquet(OUT/'predictions.parquet');rows=[];daily=[];trades=[]
    for period,pdays in [('validation',bundle['validation']),('holdout',days)]:
        signal=pred.s.reindex(pdays);log=[];r,info=w.backtest(mkt,signal,bundle['B'],bundle['Q'],log=log)
        st=metrics(r);lo,hi=sharpe_ci(r);target=(p[f'ret_{mdl.y}']-p[f'ret_{mdl.x}']).loc[pdays].copy();target.iloc[-(mdl.y-1):]=np.nan
        rows.append(dict(period=period,strategy='round2',**st,sharpe_lo=lo,sharpe_hi=hi,**info,turnover=sum(e[1] in ['buy','sell'] for e in log)*252/len(r),**ic_ci(signal,target,mdl.y)))
        daily.append(pd.DataFrame(dict(date=pdays,period=period,strategy='round2',net_return=r.to_numpy())))
        trades.extend(dict(period=period,date=pdays[e[0]],action=e[1]) for e in log)
    pd.DataFrame(rows).to_csv(OUT/'headline.csv',index=False);pd.concat(daily).to_csv(OUT/'daily_returns.csv',index=False);pd.DataFrame(trades).to_csv(OUT/'trades.csv',index=False)
    finalize()


def finalize():
    # Resume report generation only from saved single-run returns/predictions.
    if (OUT/'COMPLETED.json').exists():raise RuntimeError('Already finalized')
    assert (OUT/'EVALUATION_STARTED.json').exists() and (OUT/'predictions.parquet').exists()
    w.VARIANT='c_only';bundle=pickle.loads((OUT/'model.pkl').read_bytes());mdl=bundle['model']
    rows=pd.read_csv(OUT/'headline.csv')
    co=[]
    for h in (mdl.x,mdl.y):
        vs=pd.Series(mdl.final[f'c_{h}'][-1].coef_,index=mdl.cols)
        for name,value in vs.items():co.append(dict(horizon=h,feature=name,coefficient=value))
    pd.DataFrame(co).to_csv(OUT/'coefficients.csv',index=False)
    orig=pd.read_csv(ROOT/'reports/final/headline.csv')
    comp=pd.concat([orig,rows],ignore_index=True);comp.to_csv(OUT/'comparison.csv',index=False)
    # Search-accounting sensitivity after the added 288 development choices.
    old=pd.read_csv(ROOT/'reports/final/historical_trial_ledger.csv').test_sharpe
    final=pd.read_csv(ROOT/'reports/final/final_selection_trials.csv').test_sharpe
    baseline=pd.read_csv(ROOT/'reports/final/baseline_selection_trials.csv').test_sharpe
    new=pd.read_csv(OUT/'selection_trials.csv').test_sharpe
    values=pd.concat([old,final,baseline,new]).dropna().to_numpy()/np.sqrt(252);N=len(values);gamma=.5772156649015329
    hurdle=values.std(ddof=1)*((1-gamma)*norm.ppf(1-1/N)+gamma*norm.ppf(1-1/(N*np.e)))
    stats=[]
    for name,path in [('5a',ROOT/'reports/final/daily_returns.csv'),('round2',OUT/'daily_returns.csv')]:
        d=pd.read_csv(path);r=d[(d.period=='holdout')&(d.strategy==name)].net_return.to_numpy();sr=r.mean()/r.std(ddof=1)
        den=np.sqrt(1-skew(r,bias=False)*sr+(kurtosis(r,fisher=False,bias=False)-1)*sr*sr/4)
        stats.append(dict(strategy=name,portfolio_trials=N,expected_max_sharpe_annual=hurdle*np.sqrt(252),dsr=norm.cdf((sr-hurdle)*np.sqrt(len(r)-1)/den)))
    pd.DataFrame(stats).to_csv(OUT/'dsr_search_sensitivity.csv',index=False)
    save_json(OUT/'COMPLETED.json',dict(completed_at=pd.Timestamp.now(tz='UTC').isoformat(),holdout_runs=1,status='exploratory_after_5a'))
    print(rows.to_string(index=False),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['prepare','fetch','evaluate','finalize']);args=a.parse_args();{'prepare':prepare,'fetch':fetch,'evaluate':evaluate,'finalize':finalize}[args.phase]()
