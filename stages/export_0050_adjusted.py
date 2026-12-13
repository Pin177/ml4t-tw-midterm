"""Export local raw/adjusted OHLC; never downloads data or runs models."""
import argparse
from pathlib import Path
import pandas as pd
from s01_features import adjustment_factors_0050, SCREEN_END


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-dir', type=Path, required=True)
    p.add_argument('--end', default=str(SCREEN_END.date()))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    raw = pd.read_parquet(a.raw_dir / 'px_0050.parquet')
    raw['date'] = pd.to_datetime(raw['date'])
    raw = raw[raw.date <= pd.Timestamp(a.end)].set_index('date').sort_index()
    raw = raw.rename(columns={'max': 'high', 'min': 'low'})
    div = pd.read_parquet(a.raw_dir / 'div_0050.parquet')
    factor = adjustment_factors_0050(raw.index, div)
    out = raw[['open', 'high', 'low', 'close']].add_prefix('raw_')
    out['adjustment_factor'] = factor
    out = out.join(raw[['open', 'high', 'low', 'close']].mul(factor, axis=0).add_prefix('adj_'))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.output)
    print(f'{len(out)} rows: {out.index.min().date()} ~ {out.index.max().date()} -> {a.output}')


if __name__ == '__main__':
    main()
