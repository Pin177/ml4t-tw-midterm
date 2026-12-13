"""Read-only checks of the completed single evaluation; never reruns a model."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];R=ROOT/'reports/final'
cfg=json.loads((R/'frozen.json').read_text());done=json.loads((R/'COMPLETED.json').read_text())
h=pd.read_csv(R/'headline.csv');daily=pd.read_csv(R/'daily_returns.csv');cost=pd.read_csv(R/'cost_sweep.csv')
assert done['holdout_runs']==1
v=h[(h.period=='validation')&(h.strategy=='5a')].iloc[0]
np.testing.assert_allclose(v.sharpe,cfg['selected']['test_sharpe'],rtol=1e-10)
np.testing.assert_allclose(v.total,cfg['selected']['test_total'],rtol=1e-10)
b=h[(h.period=='validation')&(h.strategy=='non_ml_basis')].iloc[0]
np.testing.assert_allclose(b.sharpe,cfg['baseline']['test_sharpe'],rtol=1e-10)
for _,r in h.iterrows():
 d=daily[(daily.period==r.period)&(daily.strategy==r.strategy)]
 assert len(d)==r.n
 np.testing.assert_allclose(np.prod(1+d.net_return)-1,r.total,rtol=1e-10)
 c=cost[(cost.period==r.period)&(cost.strategy==r.strategy)].sort_values('cost_multiple')
 assert (np.diff(c.total)<=1e-10).all(), 'Costs cannot improve fixed trades total return'
 np.testing.assert_allclose(c[c.cost_multiple==1].sharpe.iloc[0],r.sharpe,rtol=1e-10)
 assert 0<=r.exposure<=1
 assert np.isfinite(d.net_return).all()
 if r.strategy!='buy_hold':
  assert r.ic_n==r.n-(int(cfg['selected']['y'])-1)
q=pd.read_csv(R/'data_quality.csv');assert q.missing.sum()==q.nonfinite.sum()==0
assert pd.read_csv(R/'dsr.csv').portfolio_trials.eq(6576).all()
print('Validation replay, saved returns, cost monotonicity, IC boundaries, quality and trial counts passed')
