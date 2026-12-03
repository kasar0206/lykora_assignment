"""Environment check and CPU benchmark. Run from the project root:

    python scripts/check_env.py

It verifies Python, imports, Ollama, the LLM and the embedding model, then measures
tokens/second with the thread and GPU settings from config.yaml. The numbers tell us
whether the 20 s median latency budget is realistic before we build anything.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx  # noqa: E402

from ragdoc.config import ROOT, load_config  # noqa: E402

BENCH_CONTEXT = (
    "The datetime module supplies classes for manipulating dates and times. "
    "While date and time arithmetic is supported, the focus of the implementation "
    "is on efficient attribute extraction for output formatting and manipulation. "
) * 6


def ok(msg: str) -> None:
    print(f"[ OK ] {msg}")


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}")


def check_python() -> bool:
    v = sys.version_info
    good = v >= (3, 10)
    (ok if good else fail)(f"Python {v.major}.{v.minor}.{v.micro} (need >= 3.10)")
    return good


def check_memory() -> None:
    try:
        import psutil

        mem = psutil.virtual_memory()
        print(f"[INFO] RAM total {mem.total / 2**30:.1f} GB, available {mem.available / 2**30:.1f} GB")
        if mem.available < 3.5 * 2**30:
            print("[WARN] Under 3.5 GB free. Close browsers and other heavy apps before benchmarking.")
    except ImportError:
        print("[INFO] psutil not installed, skipping RAM report (pip install psutil)")


def check_ollama() -> bool:
    cfg = load_config().llm
    try:
        resp = httpx.get(f"{cfg.base_url}/api/tags", timeout=5)
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        fail(f"Ollama not reachable at {cfg.base_url}: {exc}")
        return False
    names = [m.get("name", "") for m in resp.json().get("models", [])]
    if not any(n == cfg.model or n.startswith(cfg.model) for n in names):
        fail(f"Model {cfg.model} not pulled. Run: ollama pull {cfg.model}. Found: {names}")
        return False
    ok(f"Ollama reachable, model {cfg.model} present")
    return True


def bench_llm() -> None:
    cfg = load_config().llm
    prompt = (
        "Answer using only the context.\n\nContext:\n" + BENCH_CONTEXT +
        "\n\nQuestion: What does the datetime module supply?\nAnswer:"
    )
    payload = {
        "model": cfg.model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_thread": cfg.num_thread,
            "num_gpu": cfg.num_gpu,
            "num_ctx": cfg.num_ctx,
            "num_predict": cfg.max_tokens.answer,
            "temperature": cfg.temperature,
        },
    }
    for label in ("cold (includes model load)", "warm"):
        start = time.perf_counter()
        try:
            resp = httpx.post(f"{cfg.base_url}/api/generate", json=payload, timeout=cfg.request_timeout_s * 3)
            resp.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            fail(f"LLM benchmark failed: {exc}")
            return
        wall = time.perf_counter() - start
        data = resp.json()
        gen_tokens = data.get("eval_count", 0)
        gen_s = data.get("eval_duration", 1) / 1e9
        prompt_tokens = data.get("prompt_eval_count", 0)
        prompt_s = data.get("prompt_eval_duration", 1) / 1e9
        print(
            f"[BENCH] {label}: wall {wall:.1f}s | prompt {prompt_tokens} tok "
            f"({prompt_tokens / max(prompt_s, 1e-9):.1f} tok/s) | "
            f"generation {gen_tokens} tok ({gen_tokens / max(gen_s, 1e-9):.1f} tok/s)"
        )


def check_embeddings() -> bool:
    cfg = load_config().embeddings
    path = ROOT / cfg.local_dir
    if not path.exists():
        fail(f"Embedding model missing at {path}. Run: python scripts/download_models.py")
        return False
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(str(path), device=cfg.device)
        start = time.perf_counter()
        vecs = model.encode(["How do I parse a date string?"] * 8, normalize_embeddings=True)
        ok(f"Embedding model loaded from disk, dim {vecs.shape[1]}, 8 encodes in {time.perf_counter() - start:.2f}s")
        return True
    except Exception as exc:  # noqa: BLE001
        fail(f"Embedding model failed to load: {exc}")
        return False


def main() -> int:
    results = [check_python()]
    check_memory()
    results.append(check_embeddings())
    ollama_ok = check_ollama()
    results.append(ollama_ok)
    if ollama_ok:
        bench_llm()
    print("\nAll checks passed." if all(results) else "\nSome checks failed, fix them before moving on.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
