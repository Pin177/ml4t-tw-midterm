"""Load the versioned feature/label snapshot for report replay, without raw data."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_report_panel():
    """Prefer the published snapshot over a possibly changed local working file."""
    published = ROOT / 'reports/final/input_panel.parquet'
    if published.exists():
        return pd.read_parquet(published)
    return pd.read_parquet(ROOT / 'data/processed/final_panel.parquet')
