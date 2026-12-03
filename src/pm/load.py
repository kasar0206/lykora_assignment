"""Raw CSV -> per-asset parquet cache, streamed so the large SFP file never sits in memory whole.

The raw files are `id, asset_id, value, timestamp` long-format exports. Reading them takes most of
the runtime, so the result is cached in `cache/long/<asset_id>/*.parquet` and reused while the raw
files are unchanged (same name, size and modification time).
"""
from __future__ import annotations

import io
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from . import config as C

CSV_TYPES = {
    "id": pa.dictionary(pa.int32(), pa.string()),
    "asset_id": pa.dictionary(pa.int32(), pa.string()),
    "value": pa.float64(),
    "timestamp": pa.timestamp("ns", tz="UTC"),
}


class _Limited(io.RawIOBase):
    """Expose only the first `n` bytes of a file (drops a truncated last line)."""

    def __init__(self, f, n: int):
        self.f, self.left = f, n

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        if self.left <= 0:
            return 0
        data = self.f.read(min(len(b), self.left))
        b[: len(data)] = data
        self.left -= len(data)
        return len(data)


def complete_bytes(path: Path) -> tuple[int, bool]:
    """Byte length up to and including the last newline, and whether a partial line was dropped."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        f.seek(max(0, size - 1))
        if f.read(1) == b"\n":
            return size, False
        pos = size
        while pos > 0:
            start = max(0, pos - (1 << 16))
            f.seek(start)
            i = f.read(pos - start).rfind(b"\n")
            if i >= 0:
                return start + i + 1, True
            pos = start
    return 0, True


def find_inputs(data_dir: Path) -> tuple[Path, list[Path]]:
    """The mapping JSON and the telemetry CSVs in `data_dir` (falls back to the project root)."""
    for d in (data_dir, C.ROOT):
        m = d / C.MAPPING_NAME
        if m.exists():
            mapping = m
            break
    else:
        raise SystemExit(f"{C.MAPPING_NAME} not found in {data_dir} or {C.ROOT}")
    csvs = sorted(p for p in data_dir.glob("*.csv"))
    if not csvs:
        raise SystemExit(f"no *.csv telemetry files in {data_dir} (see README: Data)")
    return mapping, csvs


def load_mapping(path: Path) -> pd.DataFrame:
    m = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    m = m.rename(columns={"assetId": "map_asset", "sensorName": "sensor_name"})
    return m[["id", "map_asset", "sensor_name"]]


def asset_types(mapping: pd.DataFrame) -> dict[str, str]:
    """EDFA if the asset's mapped sensors include a pump; SFP otherwise."""
    edfa = set(mapping.loc[mapping.sensor_name.str.startswith("Pump1"), "map_asset"])
    return {a: ("edfa" if a in edfa else "sfp") for a in mapping.map_asset.unique()}


@dataclass
class Ingest:
    root: Path
    files: list[dict] = field(default_factory=list)

    def assets(self) -> list[str]:
        return sorted(p.name for p in (self.root).iterdir() if p.is_dir())

    def read_asset(self, asset_id: str) -> pd.DataFrame:
        """All raw readings of one asset: id (category), value, ts (UTC), sorted by ts."""
        t = pq.read_table(self.root / asset_id)
        df = t.to_pandas()
        df["id"] = df["id"].astype("category")
        return df.sort_values(["ts"], kind="stable").reset_index(drop=True)


def _fingerprint(paths: list[Path]) -> list[dict]:
    return [{"name": p.name, "size": p.stat().st_size, "mtime": int(p.stat().st_mtime)} for p in paths]


def ingest(csvs: list[Path], log=print) -> Ingest:
    root = C.CACHE_DIR / "long"
    manifest = root / "manifest.json"
    fp = _fingerprint(csvs)
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved.get("inputs") == fp:
            log(f"  ingest: cache hit ({root})")
            return Ingest(root, saved["files"])
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    files = []
    for p in csvs:
        t0 = time.time()
        n, truncated = complete_bytes(p)
        rows, parts = 0, 0
        with open(p, "rb") as f:
            reader = pacsv.open_csv(
                _Limited(f, n),
                read_options=pacsv.ReadOptions(block_size=1 << 26),
                convert_options=pacsv.ConvertOptions(column_types=CSV_TYPES),
            )
            for batch in reader:
                tb = pa.Table.from_batches([batch]).rename_columns(["id", "asset_id", "value", "ts"])
                df = tb.to_pandas()
                for asset, g in df.groupby("asset_id", observed=True, sort=False):
                    d = root / str(asset)
                    d.mkdir(exist_ok=True)
                    g = g.drop(columns="asset_id")
                    g["id"] = g["id"].astype(str)
                    pq.write_table(pa.Table.from_pandas(g, preserve_index=False),
                                   d / f"{p.stem}-{parts:05d}.parquet")
                    parts += 1
                rows += len(df)
        files.append({"name": p.name, "rows": rows, "bytes_read": n, "bytes_total": p.stat().st_size,
                      "truncated_last_line": truncated, "seconds": round(time.time() - t0, 1)})
        log(f"  ingest: {p.name}: {rows:,} rows in {time.time() - t0:.0f}s"
            + ("  (WARNING: last line incomplete, dropped - file may be truncated)" if truncated else ""))
    manifest.write_text(json.dumps({"inputs": fp, "files": files}, indent=1))
    return Ingest(root, files)
