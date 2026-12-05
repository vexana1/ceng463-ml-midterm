"""Copy results/tables and results/figures into report/ so the report folder is self-contained
(e.g. for uploading to Overleaf). Run: python tools/collect_report_assets.py"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("tables", "figures"):
    src, dst = ROOT / "results" / sub, ROOT / "report" / sub
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    print(f"copied {len(list(dst.iterdir()))} files -> {dst.relative_to(ROOT)}")
