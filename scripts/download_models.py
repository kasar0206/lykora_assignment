"""Download the embedding model once (needs internet), then save it locally.

After this, the system never touches the network again.
Run from the project root:  python scripts/download_models.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sentence_transformers import SentenceTransformer  # noqa: E402

from ragdoc.config import ROOT, load_config  # noqa: E402


def main() -> None:
    cfg = load_config().embeddings
    target = ROOT / cfg.local_dir
    target.parent.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(cfg.model, device=cfg.device)
    model.save(str(target))
    print(f"Saved {cfg.model} to {target}")


if __name__ == "__main__":
    main()
