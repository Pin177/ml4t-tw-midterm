"""Predeclared fixed-parameter inference and costs. No model/strategy selection."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis
from scipy.optimize import brentq
import s04_windows as w

OUT=Path(__file__).resolve().parents[1]/'reports/final'


def metrics(r):
    r=np.asarray(r);eq=np.cumprod(1+r)
    peaks=np.maximum.accumulate(np.r_[1.,eq])[1:]
    sd=np.std(r,ddof=1)
    return dict(total=eq[-1]-1,annual=eq[-1]**(252/len(r))-1,sharpe=np.mean(r)/sd*np.sqrt(252) if sd>0 else 0.,mdd=np.min(eq/peaks-1),n=len(r))


def ic_ci(signal,target,horizon):
    z=pd.concat([signal,target],axis=1).dropna()
    x=z.iloc[:,0].rank().to_numpy();y=z.iloc[:,1].rank().to_numpy()
    x=(x-x.mean())/x.std();y=(y-y.mean())/y.std()
    rho=np.mean(x*y);psi=x*y-rho*(x*x+y*y)/2;psi-=psi.mean()
    n=len(psi);lag=max(horizon-1,int(np.floor(4*(n/100)**(2/9))))
    lrv=np.dot(psi,psi)/n
    for k in range(1,lag+1):lrv+=2*(1-k/(lag+1))*np.dot(psi[k:],psi[:-k])/n
    se=np.sqrt(max(lrv,0)/n)
    return dict(ic=rho,ic_lo=max(-1,rho-1.96*se),ic_hi=min(1,rho+1.96*se),ic_n=n,nw_lag=lag)


def sharpe_ci(r):
    r=np.asarray(r);n=len(r);rng=np.random.default_rng(20261213)
    starts=rng.integers(0,n,size=(2000,int(np.ceil(n/20))))
    idx=(starts[:,:,None]+np.arange(20))%n
    a=r[idx.reshape(2000,-1)[:,:n]]
    sd=a.std(axis=1,ddof=1)
    s=np.divide(a.mean(axis=1),sd,out=np.zeros(len(a)),where=sd>0)*np.sqrt(252)
    return np.percentile(s,[2.5,97.5])


def diagnose(panel,market,bundle,pred,days):
    daily=pd.read_csv(OUT/'daily_returns.csv',parse_dates=['date'])
    events=pd.read_csv(OUT/'trades.csv',parse_dates=['date'])
    cfg=json.loads((OUT/'frozen.json').read_text())
    mdl=bundle['model'];rows=[];sweep=[];cost_cache={}
    orig=(w.COMMISSION,w.SELL_TAX,w.SLIP_TICKS)
    # Rebuild execution prices for each predeclared cost multiple, keeping signals.
    def ret_cost(pdays,name,multiple=1,extra=0):
        w.COMMISSION=orig[0]*multiple+extra;w.SELL_TAX=orig[1]*multiple;w.SLIP_TICKS=orig[2]*multiple
        # Market loaders are temporarily bound to the prepared full data.
        if multiple not in cost_cache:cost_cache[multiple]=w.Market()
        m=cost_cache[multiple]
        if name=='buy_hold':return w.buy_and_hold(m,pdays)
        if name=='5a':return w.backtest(m,pred.s.loc[pdays],bundle['B'],bundle['Q'])[0]
        b=bundle['baseline'];return w.backtest(m,-panel.tx_basis.loc[pdays],b['B'],b['Q'])[0]
    # Market here reads explicit final local raw data, without changing development defaults.
    import s01_features as f
    old_adj,old_load=w.adjusted_0050,w.load
    w.adjusted_0050=lambda:f.adjusted_0050(end='2026-11-30')
    w.load=lambda name:f.load(name,end='2026-11-30')
    try:
        for period,pdays in [('validation',bundle['validation']),('holdout',days)]:
            for name in ['5a','non_ml_basis','buy_hold']:
                r=daily[(daily.period==period)&(daily.strategy==name)].net_return.to_numpy()
                st=metrics(r);lo,hi=sharpe_ci(r)
                es=events[(events.period==period)&(events.strategy==name)]
                count=es.action.isin(['buy','sell','sell_close']).sum() if name!='buy_hold' else 1
                info=json.loads((OUT/f'{period}_{name}_info.json').read_text()) if name!='buy_hold' else dict(exposure=1,buys=1,blocked=0)
                row=dict(period=period,strategy=name,**st,sharpe_lo=lo,sharpe_hi=hi,turnover=count*252/len(r),**info)
                if name!='buy_hold':
                    sig=pred.s if name=='5a' else -panel.tx_basis
                    target=(panel[f'ret_{mdl.y}']-panel.ret_1).loc[pdays].copy()
                    target.iloc[-(mdl.y-1):]=np.nan  # labels cannot cross period boundary
                    row.update(ic_ci(sig.loc[pdays],target,mdl.y))
                for mult in [0,.5,1,1.5,2,3]:
                    rr=ret_cost(pdays,name,mult);sweep.append(dict(period=period,strategy=name,cost_multiple=mult,**metrics(rr)))
                    if mult==0:row['gross_sharpe']=metrics(rr)['sharpe']
                def terminal(extra):return np.prod(1+ret_cost(pdays,name,1,extra).to_numpy())-1
                if terminal(0)<=0:row['break_even_extra_bps']=0
                else:
                    row['break_even_extra_bps']=brentq(terminal,0,.99)*10000 if terminal(.99)<0 else np.nan
                rows.append(row)
    finally:
        w.COMMISSION,w.SELL_TAX,w.SLIP_TICKS=orig;w.adjusted_0050,w.load=old_adj,old_load
    pd.DataFrame(rows).to_csv(OUT/'headline.csv',index=False)
    pd.DataFrame(sweep).to_csv(OUT/'cost_sweep.csv',index=False)
    # Historical portfolio search dispersion, excluding diagnostic test-only copies.
    root=OUT.parent/'windows'
    files=[root/'trial_log.csv']+sorted(root.glob('round*/trial_log.csv'))
    trials=pd.concat([pd.read_csv(p).assign(source=str(p.relative_to(root))) for p in files],ignore_index=True)
    historical=len(trials)
    final=pd.read_csv(OUT/'final_selection_trials.csv');baseline=pd.read_csv(OUT/'baseline_selection_trials.csv')
    sharpes=pd.concat([trials.test_sharpe,final.test_sharpe,baseline.test_sharpe]).dropna().to_numpy()/np.sqrt(252)
    n_trials=len(sharpes);sd=sharpes.std(ddof=1);gamma=0.5772156649015329
    hurdle=sd*((1-gamma)*norm.ppf(1-1/n_trials)+gamma*norm.ppf(1-1/(n_trials*np.e)))
    ds=[]
    for period in ['validation','holdout']:
        r=daily[(daily.period==period)&(daily.strategy=='5a')].net_return.to_numpy()
        sr=r.mean()/r.std(ddof=1);sk=skew(r,bias=False);ku=kurtosis(r,fisher=False,bias=False)
        denom=np.sqrt(max(1-sk*sr+(ku-1)*sr*sr/4,1e-12))
        ds.append(dict(period=period,portfolio_trials=n_trials,historical_trials=historical,trial_sharpe_sd_annual=sd*np.sqrt(252),expected_max_sharpe_annual=hurdle*np.sqrt(252),dsr=norm.cdf((sr-hurdle)*np.sqrt(len(r)-1)/denom),skew=sk,kurtosis=ku))
    pd.DataFrame(ds).to_csv(OUT/'dsr.csv',index=False)
    trials.to_csv(OUT/'historical_trial_ledger.csv',index=False)
    co=[]
    for h,values in mdl.coefficients().items():
        for feature,value in values.items():co.append(dict(horizon=h,feature=feature,coefficient=value,lambda_=mdl.lams[f'C{h}']))
    pd.DataFrame(co).to_csv(OUT/'final_coefficients.csv',index=False)
    q=[]
    for c in sorted(set(w.R5_X_COLS+w.R5_Y_COLS)):
        s=panel.loc[days,c];q.append(dict(feature=c,n=len(s),missing=int(s.isna().sum()),nonfinite=int((~np.isfinite(s)).sum()),min=s.min(),max=s.max()))
    pd.DataFrame(q).to_csv(OUT/'data_quality.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
