"""Small helpers shared by the parts."""
from __future__ import annotations

import numpy as np
import pandas as pd


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3g}", index: bool = False) -> str:
    """Render a DataFrame as a GitHub markdown table (no tabulate dependency)."""
    if index:
        df = df.reset_index()

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return ""
            return floatfmt.format(v)
        if isinstance(v, pd.Timestamp):
            return v.strftime("%Y-%m-%d %H:%M")
        return str(v).replace("|", "\\|").replace("\n", " ")

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def short(asset_id: str) -> str:
    return str(asset_id)[:8]


def robust_sigma(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def runs(mask: pd.Series) -> pd.DataFrame:
    """Contiguous True runs of a boolean series on a regular index -> start, end, length."""
    m = mask.fillna(False).astype(bool).to_numpy()
    if not m.any():
        return pd.DataFrame(columns=["start", "end", "n"])
    d = np.diff(np.r_[0, m.astype(int), 0])
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    idx = mask.index
    return pd.DataFrame({"start": idx[s], "end": idx[e], "n": e - s + 1})
