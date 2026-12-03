"""Entry point: python evaluate.py  (regenerates results.jsonl; see src/ragdoc/evaluate.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ragdoc.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main()
