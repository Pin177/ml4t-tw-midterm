import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'stages'))
from final_diagnostics import metrics,ic_ci,sharpe_ci


class InferenceTests(unittest.TestCase):
    def test_zero_activity_has_zero_defined_sharpe(self):
        self.assertEqual(metrics(np.zeros(100))["sharpe"],0)
        np.testing.assert_array_equal(sharpe_ci(np.zeros(100)),[0,0])

    def test_drawdown_includes_initial_capital(self):
        # First-day losses must not vanish because the first observed NAV is a peak.
        out=metrics([-.1,-.1,.3])
        self.assertAlmostEqual(out['mdd'],-.19)

    def test_ic_and_interval_use_only_available_pairs(self):
        x=pd.Series(np.arange(80,dtype=float))
        y=-x.copy();y.iloc[-9:]=np.nan
        out=ic_ci(x,y,10)
        self.assertEqual(out['ic_n'],71)
        self.assertAlmostEqual(out['ic'],-1)
        self.assertEqual(out['nw_lag'],9)
        self.assertLessEqual(out['ic_hi'],-.99999)

    def test_bootstrap_is_reproducible_and_not_point_estimate(self):
        r=np.random.default_rng(21).normal(.0004,.012,400)
        a=sharpe_ci(r);b=sharpe_ci(r)
        np.testing.assert_array_equal(a,b)
        self.assertLess(a[0],a[1])


if __name__=='__main__':unittest.main()
