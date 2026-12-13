"""Frozen final 5a protocol: prepare -> fetch -> evaluate (one exclusive run)."""
import argparse
import concurrent.futures
import gzip
import hashlib
import itertools
import json
import pickle
import time
import urllib.parse
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import s01_features as f
import s04_windows as w

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/final'
RAW = ROOT / 'data/raw/finmind'
END = '2026-11-30'
START = '2022-01-01'


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=lambda o: float(o) if isinstance(o, np.generic) else str(o)))


def prepare():
    if (OUT/'frozen.json').exists():
        raise RuntimeError('Frozen setup already exists; do not replace it')
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(ROOT/'data/processed/development_panel.parquet')
    assert panel.index.max() < pd.Timestamp(START)
    days = panel.index[(panel.index >= '2014-01-01') & (panel.index <= '2021-12-31')]
    cut = int(round(len(days)*0.75))
    train, validation = days[:cut], days[cut:]
    w.VARIANT = 'r5_ridge'
    market = w.Market()
    bh = w.stats(w.buy_and_hold(market, validation))
    rows=[]; models={}
    for y in w.YS:
        mdl=w.TwoModel(panel,train,1,y,1,'r5_ridge');models[y]=mdl
        pred=mdl.predict(panel,validation)
        for b,q in itertools.product(w.BS,w.QS):
            if q>=b:continue
            B,Q,U=w.thresholds(mdl,b,q,100)
            r,info=w.backtest(market,pred.s,B,Q)
            st=w.stats(r)
            rows.append(dict(x=1,y=y,k=1,b=b,q=q,u=100,test_sharpe=st['sharpe'],test_excess=st['total']-bh['total'],test_total=st['total'],**info))
    trials=pd.DataFrame(rows)
    best,_,scored=w.choose(trials,'test_sharpe')
    if best is None:raise RuntimeError('No eligible candidate')
    mdl=models[int(best.y)]
    B,Q,_=w.thresholds(mdl,int(best.b),int(best.q),100)
    # Deterministic non-ML comparison: negative prior-day futures basis.
    # Same full/zero exposure, decision/fill rules, costs and training quantiles.
    # Its 24 threshold pairs are selected on the same validation interval.
    train_s=-panel.loc[train,'tx_basis'].dropna();val_s=-panel.loc[validation,'tx_basis']
    base=[]
    for b,q in itertools.product(w.BS,w.QS):
        if q>=b:continue
        B0,Q0=np.percentile(train_s,[b,q]);r,info=w.backtest(market,val_s,B0,Q0)
        base.append(dict(b=b,q=q,B=B0,Q=Q0,test_sharpe=w.stats(r)['sharpe'],**info))
    base=pd.DataFrame(base)
    scores=[]
    for _,a in base.iterrows():
        vals=[a.test_sharpe]
        for c,grid in [('b',list(w.BS)),('q',list(w.QS))]:
            ix=grid.index(int(a[c]))
            for j in [ix-1,ix+1]:
                if 0<=j<len(grid):
                    other='q' if c=='b' else 'b'
                    n=base[(base[c]==grid[j])&(base[other]==a[other])]
                    vals.extend(n.test_sharpe.tolist())
        scores.append(np.mean(vals))
    base['plateau']=scores
    basebest=base[base.buys>=5].sort_values(['plateau','buys'],ascending=False).iloc[0]
    bundle=dict(model=mdl,baseline=basebest.to_dict(),B=B,Q=Q,train=train,validation=validation)
    (OUT/'model.pkl').write_bytes(pickle.dumps(bundle))
    scored.to_csv(OUT/'final_selection_trials.csv',index=False)
    base.to_csv(OUT/'baseline_selection_trials.csv',index=False)
    freeze=dict(version='final-5a-v1',variant='r5_ridge',selected=best.to_dict(),B=B,Q=Q,lambdas=mdl.lams,
      baseline=basebest.to_dict(),train=[str(train[0].date()),str(train[-1].date())],validation=[str(validation[0].date()),str(validation[-1].date())],
      holdout=[START,END],train_fraction=0.75,refit_after_selection=False,rule='full/zero long; signal=C_y-C_1; buy s>B, sell s<Q at next open; no stop',
      cost=dict(commission=w.COMMISSION,sell_tax=w.SELL_TAX,slippage_ticks=w.SLIP_TICKS),
      inference=dict(ic='Spearman with Newey-West influence-function 95% CI, lag=max(horizon-1,automatic)',sharpe_ci='circular block bootstrap 20 trading days, 2000 replicates',
      cost_sweep_multipliers=[0,0.5,1,1.5,2,3],break_even='additional one-way proportional fill fee over configured costs, fixed signal',
      search_counts=dict(historical_portfolio_trials=6480,final_ml=72,final_baseline=24,total_portfolio_trials=6576),
      dsr='all logged development portfolio-trial daily Sharpe dispersion, N=6576; includes correlated and repeated periods; inner model choices disclosed separately'),
      risk_overlay='none; long-only full/zero; daily return risk metrics',model_sha256=hashlib.sha256((OUT/'model.pkl').read_bytes()).hexdigest())
    save_json(OUT/'frozen.json',freeze)
    # JSON is a YAML 1.2-compatible configuration, avoiding another runtime dependency.
    (ROOT/'setup.yaml').write_text((OUT/'frozen.json').read_text())
    print(json.dumps(freeze,ensure_ascii=False,indent=2,default=str),flush=True)


def request_json(url):
    for attempt in range(5):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(req,timeout=45) as res: return json.load(res)
        except Exception:
            if attempt==4:raise
            time.sleep(2*(attempt+1))


def fetch():
    assert (OUT/'frozen.json').exists()
    assert not (OUT/'EVALUATION_STARTED.json').exists()
    jobs=[('px_0050','TaiwanStockPrice','0050'),('px_taiex','TaiwanStockPrice','TAIEX'),('div_0050','TaiwanStockDividendResult','0050'),('usdtwd','TaiwanExchangeRate','USD')]
    jobs += [(f'tx_{year}','TaiwanFuturesDaily','TX') for year in range(2022,2027)]
    for name,dataset,data_id in jobs:
        dst=RAW/f'{name}_holdout.parquet'
        if dst.exists():continue
        start=f'{name[-4:]}-01-01' if name.startswith('tx_') else START
        end=min(f'{name[-4:]}-12-31',END) if name.startswith('tx_') else END
        query=urllib.parse.urlencode(dict(dataset=dataset,data_id=data_id,start_date=start,end_date=end))
        j=request_json('https://api.finmindtrade.com/api/v4/data?'+query)
        if j.get('status')!=200 or not j.get('data'):raise RuntimeError(str(j)[:200])
        pd.DataFrame(j['data']).to_parquet(dst,index=False)
        print(name,len(j['data']),flush=True);time.sleep(0.5)
    # Combine only into the isolated worktree, preserving original pre-2022 files.
    for name,_,_ in jobs[:4]:
        old=pd.read_parquet(RAW/f'{name}.parquet');old=old[pd.to_datetime(old.date)<START]
        new=pd.read_parquet(RAW/f'{name}_holdout.parquet')
        pd.concat([old,new],ignore_index=True).to_parquet(RAW/f'{name}.parquet',index=False)
    old=pd.read_parquet(RAW/'tx.parquet');old=old[pd.to_datetime(old.date)<START]
    tx=pd.concat([old]+[pd.read_parquet(RAW/f'tx_{y}_holdout.parquet') for y in range(2022,2027)],ignore_index=True)
    tx.to_parquet(RAW/'tx.parquet',index=False)
    cal=pd.to_datetime(pd.read_parquet(RAW/'px_taiex.parquet').date)
    days=sorted(cal[(cal>=START)&(cal<=END)])
    intraday=ROOT/'data/raw/twse_intraday';intraday.mkdir(parents=True,exist_ok=True)
    def one(d):
        dst=intraday/f'{d:%Y%m%d}.json.gz'
        if dst.exists():return
        j=request_json(f'https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_INDEX?date={d:%Y%m%d}&response=json')
        if j.get('stat')!='OK' or not j.get('data'):raise RuntimeError(f'{d}: {j.get("stat")}')
        dst.write_bytes(gzip.compress(json.dumps(j).encode()))
        time.sleep(3.0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for i,_ in enumerate(pool.map(one,days)):
            if i%50==0:print('intraday',i,'/',len(days),flush=True)
    print("All raw holdout data cached",flush=True)


def build_panel():
    f.SCREEN_END=pd.Timestamp(END)
    raw=f.prices('px_0050',end=END);div=f.load('div_0050',end=END)
    factor=f.adjustment_factors_0050(raw.index,div)
    adj=raw[['open','high','low','close']].mul(factor,axis=0)
    cal=raw.index
    # Use development hourly bars and the newly fetched final-test bars.
    hourly=pd.read_parquet(ROOT/'data/processed/taiex_hourly.parquet')
    hourly=hourly[pd.to_datetime(hourly.date)<START]
    rows=[]
    for path in sorted((ROOT/'data/raw/twse_intraday').glob('*.json.gz')):
        j=json.loads(gzip.decompress(path.read_bytes()));last={}
        for r in j['data']:
            t=r[0]
            if '09:00'<=t<='13:30:59':last[min(int(t[:2]),13)]=float(r[1].replace(',',''))
        if len(last)!=5:raise RuntimeError(f'Incomplete hourly bars: {path.name}')
        rows.extend(dict(date=pd.Timestamp(path.name[:8]),hour=h,close=v) for h,v in sorted(last.items()))
    h=pd.concat([hourly,pd.DataFrame(rows)],ignore_index=True).sort_values(['date','hour']).reset_index(drop=True)
    features=f.ama_features(h.close,'taiex_h');features['date']=h.date.to_numpy()
    daily=features.groupby('date').last().reindex(cal).shift(1)
    tx=f.monthly(f.load('tx',end=END));ex=f.expiry_dates(tx);near=f.near_contracts(sorted(set(tx.date)),ex,k=1)
    indexed=tx.set_index(['date','contract_date']);taiex=f.prices('px_taiex',end=END).close
    basis={}
    for day in cal:
        if near.get(day):
            val=indexed.loc[(day,near[day][0]),'close']
            if isinstance(val,pd.Series):val=val.iloc[0]
            if val>0:basis[day]=(val-taiex.loc[day])/taiex.loc[day]
    fx=f.load('usdtwd',end=END);fx=fx[(fx.spot_buy>0)&(fx.spot_sell>0)]
    mid=((fx.spot_buy+fx.spot_sell)/2).groupby(fx.date).last().sort_index()
    fxama=f.ama_features(mid,'usdtwd').reindex(cal-pd.Timedelta(days=1),method='ffill');fxama.index=cal
    panel=pd.DataFrame(index=cal)
    for n in [1,5,10,20]:panel[f'ret_{n}']=adj.close.shift(-(n-1))/adj.open-1
    panel['tx_basis']=pd.Series(basis).reindex(cal).shift(1)
    panel=panel.join(f.ama_features(adj.close,'etf0050').shift(1)).join(daily.filter(regex='^taiex_h_')).join(fxama)
    panel['usdtwd_chg_20']=(mid/mid.shift(20)-1).reindex(cal-pd.Timedelta(days=1),method='ffill').to_numpy()
    # Do not silently change the development feature implementation.
    dev=pd.read_parquet(ROOT/'data/processed/development_panel.parquet')
    for c in w.R5_X_COLS+w.R5_Y_COLS:
        common=dev.index.intersection(panel.index)
        np.testing.assert_allclose(panel.loc[common,c],dev.loc[common,c],rtol=1e-9,atol=1e-11,equal_nan=True,err_msg=c)
    return panel,raw,adj,div,h


def evaluate():
    freeze=json.loads((OUT/'frozen.json').read_text())
    assert hashlib.sha256((OUT/'model.pkl').read_bytes()).hexdigest()==freeze['model_sha256']
    panel,raw,adj,div,h=build_panel()
    # Preflight checks before exclusive evaluation marker and any model prediction.
    days=panel.index[(panel.index>=START)&(panel.index<=END)]
    cols=sorted(set(w.R5_X_COLS+w.R5_Y_COLS))
    if panel.loc[days,cols].isna().any().any():raise RuntimeError('Missing holdout features')
    if raw.index.duplicated().any():raise RuntimeError('Duplicate raw dates')
    if any((raw.index>='2025-06-11')&(raw.index<='2025-06-17')):raise RuntimeError('Unexpected trading during split suspension')
    if (panel.index.max()<pd.Timestamp('2026-11-30')):raise RuntimeError('Incomplete final data endpoint')
    hourly_close=h[h.hour==13].set_index('date').close
    index_close=f.prices('px_taiex',end=END).close
    common=hourly_close.index.intersection(index_close.index)
    if ((hourly_close.loc[common]-index_close.loc[common]).abs()>1).any():
        raise RuntimeError('Hourly final bar disagrees with daily index close')
    code_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'stages').glob('*.py')}
    with (OUT/'EVALUATION_STARTED.json').open('x') as fp:json.dump(dict(started_at=pd.Timestamp.now(tz='UTC').isoformat(),setup=freeze,code_sha256=code_hashes),fp,default=str)
    raw_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'data/raw').rglob('*') if p.is_file()}
    save_json(OUT/'raw_data_sha256.json',raw_hashes)
    bundle=pickle.loads((OUT/'model.pkl').read_bytes());mdl=bundle['model']
    # Market uses the same raw/adjusted loader and execution rules as development.
    original=w.adjusted_0050;original_load=w.load
    w.adjusted_0050=lambda: (raw,adj)
    w.load=lambda name:f.load(name,end=END)
    mkt=w.Market();w.adjusted_0050=original;w.load=original_load
    all_days=bundle['validation'].append(days)
    pred=mdl.predict(panel,all_days);pred.to_parquet(OUT/'predictions.parquet')
    panel.to_parquet(ROOT/'data/processed/final_panel.parquet')
    pd.DataFrame({'factor':adj.open/raw.open}).to_csv(OUT/'adjustment_factors.csv')
    outputs=[];events=[]
    base=bundle['baseline']
    for period,pdays in [('validation',bundle['validation']),('holdout',days)]:
        for name,signal,B,Q in [('5a',pred.s,bundle['B'],bundle['Q']),('non_ml_basis',-panel.tx_basis,base['B'],base['Q'])]:
            log=[];r,info=w.backtest(mkt,signal.loc[pdays],B,Q,log=log)
            outputs.append(pd.DataFrame({'date':pdays,'period':period,'strategy':name,'net_return':r.to_numpy()}))
            for e in log:events.append(dict(period=period,strategy=name,date=pdays[e[0]],action=e[1]))
            save_json(OUT/f'{period}_{name}_info.json',info)
        r=w.buy_and_hold(mkt,pdays)
        outputs.append(pd.DataFrame({'date':pdays,'period':period,'strategy':'buy_hold','net_return':r.to_numpy()}))
    pd.concat(outputs).to_csv(OUT/'daily_returns.csv',index=False)
    pd.DataFrame(events).to_csv(OUT/'trades.csv',index=False)
    # Diagnostics use saved predictions and fixed parameters, never selection.
    from final_diagnostics import diagnose
    diagnose(panel,mkt,bundle,pred,days)
    save_json(OUT/'COMPLETED.json',dict(completed_at=pd.Timestamp.now(tz='UTC').isoformat(),model_sha256=freeze['model_sha256'],holdout_runs=1))
    print('Final holdout completed exactly once',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','fetch','evaluate']);a=p.parse_args()
    {'prepare':prepare,'fetch':fetch,'evaluate':evaluate}[a.phase]()
