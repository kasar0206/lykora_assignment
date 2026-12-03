"""Predictive-maintenance pipeline for EDFA and SFP telemetry: Parts A-D, top to bottom.

    python run.py                      # raw files in data/raw/ (mapping JSON + telemetry *.csv)
    python run.py --data-dir PATH      # raw files elsewhere
    python run.py --fresh              # ignore the ingest cache and re-read the CSVs

The only slow step is reading the raw CSVs; its result is cached in cache/ (see README).
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pm import config as C  # noqa: E402
from pm import load, part_a, part_b, part_c, part_d  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=C.RAW_DIR)
    ap.add_argument("--fresh", action="store_true", help="rebuild the ingest cache")
    ap.add_argument("--only", choices=["A", "B", "C", "D"], nargs="*", help="run only these parts")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    parts = set(args.only or ["A", "B", "C", "D"])

    t0 = time.time()
    for d in (C.TABLES, C.PLOTS, C.MODEL):
        d.mkdir(parents=True, exist_ok=True)
    mapping_path, csvs = load.find_inputs(args.data_dir)
    print(f"inputs: {mapping_path.name} + {', '.join(p.name for p in csvs)}")
    if args.fresh and (C.CACHE_DIR / "long").exists():
        import shutil
        shutil.rmtree(C.CACHE_DIR / "long")
    mapping = load.load_mapping(mapping_path)
    types = load.asset_types(mapping)
    ing = load.ingest(csvs)
    print(f"[ingest] {time.time() - t0:.0f}s")

    if "A" in parts:
        part_a.run(ing, mapping, types)
        print(f"[A] {time.time() - t0:.0f}s")
    if "B" in parts:
        part_b.run(ing, mapping, types)
        print(f"[B] {time.time() - t0:.0f}s")
    if "C" in parts:
        part_c.run()
        print(f"[C] {time.time() - t0:.0f}s")
    if "D" in parts:
        part_d.run()
        print(f"[D] {time.time() - t0:.0f}s")
    print(f"done in {time.time() - t0:.0f}s - outputs in {C.OUT_DIR}")


if __name__ == "__main__":
    main()
