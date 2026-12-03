"""Entry point: python serve.py  (host and port from config.yaml)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import uvicorn  # noqa: E402

from ragdoc.config import load_config  # noqa: E402

if __name__ == "__main__":
    api = load_config().api
    uvicorn.run("ragdoc.api:app", host=api.host, port=api.port, log_level="info")
