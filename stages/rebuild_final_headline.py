"""Rebuild headline from the saved single-run evidence; no model execution."""
import argparse,json,pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from final_diagnostics import metrics,ic_ci,sharpe_ci
from report_data import load_report_panel

ROOT=Path(__file__).resolve().parents[1];R=ROOT/'reports/final'


def main(output):
    cfg=json.loads((R/'frozen.json').read_text());daily=pd.read_csv(R/'daily_returns.csv',parse_dates=['date'])
    pred=pd.read_parquet(R/'predictions.parquet');panel=load_report_panel()
    trades=pd.read_csv(R/'trades.csv',parse_dates=['date']);cost=pd.read_csv(R/'cost_sweep.csv')
    rows=[];y=int(cfg['selected']['y'])
    for (period,name),d in daily.groupby(['period','strategy']):
        d=d.sort_values('date').set_index('date');r=d.net_return;days=r.index
        es=trades[(trades.period==period)&(trades.strategy==name)]
        info=json.loads((R/f'{period}_{name}_info.json').read_text()) if name!='buy_hold' else dict(exposure=1,buys=1,blocked=0)
        count=es.action.isin(['buy','sell','sell_close']).sum() if name!='buy_hold' else 1
        lo,hi=sharpe_ci(r)
        row=dict(period=period,strategy=name,**metrics(r),sharpe_lo=lo,sharpe_hi=hi,turnover=count*252/len(r),**info)
        if name!='buy_hold':
            signal=pred.s if name=='5a' else -panel.tx_basis
            target=(panel[f'ret_{y}']-panel.ret_1).loc[days].copy();target.iloc[-(y-1):]=np.nan
            row.update(ic_ci(signal.loc[days],target,y))
        row['gross_sharpe']=cost[(cost.period==period)&(cost.strategy==name)&(cost.cost_multiple==0)].sharpe.iloc[0]
        fees=[]
        if name=='buy_hold':fees=[cfg['cost']['commission']]
        else:
            for action in es.action:
                if action=='buy':fees.append(cfg['cost']['commission'])
                if action in ['sell','sell_close']:fees.append(cfg['cost']['commission']+cfg['cost']['sell_tax'])
        def terminal(extra):return np.prod(1+r.to_numpy())*np.prod([(1-fee-extra)/(1-fee) for fee in fees])-1
        row['break_even_extra_bps']=brentq(terminal,0,.99)*10000 if terminal(0)>0 and terminal(.99)<0 else (0 if terminal(0)<=0 else np.nan)
        rows.append(row)
    output.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(output,index=False);print(output)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=R/'headline_rebuilt.csv');a=p.parse_args();main(a.output)
