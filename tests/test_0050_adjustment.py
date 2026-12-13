import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'stages'))
from s01_features import adjustment_factors_0050, reference_prices_0050


class AdjustmentTests(unittest.TestCase):
    def test_split_and_dividend_compound_without_fake_loss(self):
        days = pd.to_datetime(['2025-06-10', '2025-06-18', '2025-07-21'])
        div = pd.DataFrame({'date': [days[2]], 'before_price': [50.0], 'after_price': [49.0]})
        f = adjustment_factors_0050(days, div)
        np.testing.assert_allclose(f, [0.245, 0.98, 1])
        raw = pd.Series([188.65, 47.1625, 46.21925], index=days)
        np.testing.assert_allclose((raw * f).pct_change().dropna(), [0, 0], atol=1e-12)
        ref = reference_prices_0050(pd.DataFrame({'close': raw}), div)
        self.assertAlmostEqual(ref.iloc[1], 47.16)
        self.assertEqual(ref.iloc[2], 49)

    def test_future_events_do_not_change_development_sample(self):
        days = pd.to_datetime(['2021-01-01', '2021-01-04'])
        div = pd.DataFrame({'date': ['2025-07-21'], 'before_price': [50], 'after_price': [49]})
        np.testing.assert_array_equal(adjustment_factors_0050(days, div), [1, 1])

    def test_double_split_is_rejected(self):
        div = pd.DataFrame({'date': ['2025-06-18'], 'before_price': [188.65], 'after_price': [47.16]})
        with self.assertRaises(ValueError):
            adjustment_factors_0050(pd.to_datetime(['2025-06-10', '2025-06-18']), div)


if __name__ == '__main__':
    unittest.main()
