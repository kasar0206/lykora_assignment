"""Write the compiled graph as Mermaid to docs/graph.mmd and docs/graph.md (renders on GitHub).

No LLM call is made. Run from the project root:  python scripts/export_graph.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragdoc.config import ROOT, load_config  # noqa: E402
from ragdoc.graph import build_workflow  # noqa: E402


def main() -> None:
    cfg = load_config()
    mermaid = build_workflow(cfg).mermaid()
    target = ROOT / cfg.paths.graph_mermaid
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(mermaid, encoding="utf-8")
    target.with_suffix(".md").write_text(f"# Compiled LangGraph workflow\n\n```mermaid\n{mermaid}```\n",
                                         encoding="utf-8")
    print(mermaid)
    print(f"written to {target} and {target.with_suffix('.md')}")


if __name__ == "__main__":
    main()
