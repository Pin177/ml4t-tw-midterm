"""Package final deliverables, all historical result tables and reproducible code.

Excludes raw data and private QA files. Includes final processed feature data for
rebuilding the figures without rerunning the final model.
"""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output';R=ROOT/'reports/final'
assert (R/'COMPLETED.json').exists(), 'Do not package an unfinished holdout'
files=[]
for directory in ['output/pdf','output/slides','reports','docs','stages','tests']:
    for p in (ROOT/directory).rglob('*'):
        if p.is_file() and p.name!='deliverable_sha256.json' and 'midterm_source' not in p.parts and '__pycache__' not in p.parts and p.suffix not in {'.pyc','.zip'}:
            files.append(p)
for name in ['README.md','requirements.txt','requirements-final.lock.txt','setup.yaml','data/fetch_features.py','data/fetch_intraday.py','data/processed/final_panel.parquet','data/processed/0050_adjusted.parquet']:
    files.append(ROOT/name)
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}
(R/'deliverable_sha256.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
files.append(R/'deliverable_sha256.json')
with zipfile.ZipFile(OUT/'0050_final_report_bundle_v1.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(set(files)):z.write(p,str(p.relative_to(ROOT)))
print(OUT/'0050_final_report_bundle_v1.zip')
