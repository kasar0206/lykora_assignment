"""Part A - wrangling: counts, name join, SFP name parsing, 1-minute wide tables, sensor inventory.

Alignment (A5): one asset's sensors are polled in the same ~60 s cycle but each reading carries its own
sub-minute offset (e.g. :19, :33, :53 s, plus a few hundred ms of jitter). Every reading is snapped to
the minute it falls in (floor), so all sensors of one poll cycle share a row. If one sensor has two
readings in the same minute (a re-poll), the later one is kept; the number of such collisions is
reported so the choice is visible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .load import Ingest
from .sensors import classify, generic_key, parse_sfp
from .util import md_table, short


def name_readings(df: pd.DataFrame, asset: str, mapping: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Join sensor names onto one asset's readings. Unmapped ids are kept as `UNMAPPED:<id8>`."""
    ids = pd.DataFrame({"id": df["id"].cat.categories})
    ids = ids.merge(mapping, on="id", how="left")
    ids["mismatch"] = ids.map_asset.notna() & (ids.map_asset != asset)
    unm = ids.sensor_name.isna()
    ids.loc[unm, "sensor_name"] = "UNMAPPED:" + ids.loc[unm, "id"].str[:8]
    name_of = dict(zip(ids.id, ids.sensor_name))
    names = np.asarray(df["id"].cat.categories.map(name_of), dtype=object)[df["id"].cat.codes.to_numpy()]
    out = df.assign(name=pd.Categorical(names))
    info = {
        "unmapped_ids": ids.loc[unm, "id"].tolist(),
        "asset_mismatch_ids": ids.loc[ids.mismatch, "id"].tolist(),
    }
    return out, info


def wide_1min(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    t = df["ts"].dt.floor(C.ALIGN)
    d = pd.DataFrame({"t": t, "name": df["name"].astype(str), "value": df["value"]})
    dup = d.duplicated(["t", "name"], keep="last")
    w = d[~dup].pivot(index="t", columns="name", values="value")
    w.columns.name = None
    w.index.name = "timestamp"
    return w, int(dup.sum())


def run(ing: Ingest, mapping: pd.DataFrame, types: dict[str, str], log=print) -> dict:
    C.TABLES.mkdir(parents=True, exist_ok=True)
    wide_dir = C.TABLES / "wide_1min"
    summary, unmapped_rows, inv_rows, parse_rows = [], [], [], []
    for asset in ing.assets():
        atype = types.get(asset, "unknown")
        raw = ing.read_asset(asset)
        df, info = name_readings(raw, asset, mapping)
        w, collisions = wide_1min(df)
        (wide_dir / atype).mkdir(parents=True, exist_ok=True)
        w.reset_index().assign(asset_id=asset).to_parquet(wide_dir / atype / f"{asset}.parquet", index=False)

        unm = df["name"].astype(str).str.startswith("UNMAPPED")
        days = df["ts"].dt.floor("D").nunique()
        summary.append({
            "asset_id": asset, "type": atype, "rows": len(df), "sensor_ids": df["id"].nunique(),
            "mapped_ids": df["id"].nunique() - len(info["unmapped_ids"]),
            "ids_in_mapping": int((mapping.map_asset == asset).sum()),
            "unmapped_ids": len(info["unmapped_ids"]), "unmapped_rows": int(unm.sum()),
            "asset_mismatch_ids": len(info["asset_mismatch_ids"]),
            "first_utc": df["ts"].min(), "last_utc": df["ts"].max(),
            "span_days": round((df["ts"].max() - df["ts"].min()) / pd.Timedelta("1D"), 1),
            "days_with_data": days, "minutes_with_data": len(w), "same_minute_collisions": collisions,
        })
        for uid in info["unmapped_ids"]:
            v = df.loc[df["id"] == uid, "value"]
            unmapped_rows.append({"asset_id": asset, "id": uid, "rows": len(v), "distinct": v.nunique(),
                                  "min": v.min(), "median": v.median(), "max": v.max()})

        # per-asset sensor stats (inventory instances)
        g = df.groupby("name", observed=True)["value"]
        st = pd.DataFrame({"count": g.size(), "min": g.min(), "max": g.max(), "nunique": g.nunique(),
                           "median": g.median()})
        st["nonnull_frac"] = w.notna().sum().reindex(st.index) / len(w)
        p2 = st.index.str.startswith("Pump2")
        single_pump = bool(p2.any()) and (st.loc[st.index == "Pump2 Itec", "max"].abs().max() == 0
                                          if "Pump2 Itec" in st.index else True)
        for name, s in st.iterrows():
            key = generic_key(name, atype) if not name.startswith("UNMAPPED") else "UNMAPPED (all)"
            cls, why = classify(key, s, single_pump=single_pump)
            inv_rows.append({"type": atype, "asset_id": asset, "sensor": name, "key": key, **s.to_dict(),
                             "class": cls, "class_reason": why})
        if atype == "sfp":
            for sid, name in df[["id", "name"]].drop_duplicates().itertuples(index=False):
                parse_rows.append({"asset_id": asset, "sensor_id": sid, "sensor_name": name, **parse_sfp(name)})
        log(f"  A: {short(asset)} {atype:4s} rows={len(df):>9,} ids={df['id'].nunique():>3} "
            f"unmapped={len(info['unmapped_ids']):>3} minutes={len(w):>7,}")
        del raw, df, w

    summary = pd.DataFrame(summary)
    unmapped = pd.DataFrame(unmapped_rows)
    inst = pd.DataFrame(inv_rows)
    parsed = pd.DataFrame(parse_rows)
    summary.to_csv(C.TABLES / "a_asset_summary.csv", index=False)
    unmapped.to_csv(C.TABLES / "a_unmapped_ids.csv", index=False)
    inst.to_csv(C.TABLES / "a_sensor_instances.csv", index=False)
    parsed.to_csv(C.TABLES / "a_sfp_sensor_names_parsed.csv", index=False)
    inventory = type_inventory(inst)
    inventory.to_csv(C.TABLES / "a_sensor_inventory.csv", index=False)

    by_type = summary.groupby("type").agg(assets=("asset_id", "size"), rows=("rows", "sum"),
                                          sensor_ids=("sensor_ids", "sum"),
                                          unmapped_ids=("unmapped_ids", "sum"),
                                          unmapped_rows=("unmapped_rows", "sum"))
    write_report(summary, by_type, unmapped, inventory, parsed)
    return {"summary": summary, "inventory": inventory, "instances": inst, "parsed": parsed}


def type_inventory(inst: pd.DataFrame) -> pd.DataFrame:
    """Sensor inventory per asset type: one row per generic sensor (SFP interfaces pooled)."""
    def mode_class(s):
        vc = s.value_counts()
        return vc.index[0] if len(vc) == 1 else "; ".join(f"{k} x{v}" for k, v in vc.items())

    g = inst.groupby(["type", "key"])
    inv = pd.DataFrame({
        "instances": g.size(),
        "readings": g["count"].sum(),
        "nonnull_frac_median": g["nonnull_frac"].median(),
        "min": g["min"].min(),
        "max": g["max"].max(),
        "distinct_median": g["nunique"].median(),
        "distinct_max": g["nunique"].max(),
        "class": g["class"].agg(mode_class),
        "class_reason": g["class_reason"].agg(lambda s: s.value_counts().index[0]),
    }).reset_index()
    order = {"telemetry": 0, "status": 1, "network": 2, "config": 3, "junk": 4}
    inv["_o"] = inv["class"].map(lambda c: order.get(c.split(" x")[0], 5))
    return inv.sort_values(["type", "_o", "key"]).drop(columns="_o").reset_index(drop=True)


def write_report(summary, by_type, unmapped, inventory, parsed) -> None:
    s = summary.copy()
    s["asset_id"] = s.asset_id.map(short)
    cols = ["asset_id", "type", "rows", "sensor_ids", "ids_in_mapping", "unmapped_ids", "unmapped_rows",
            "first_utc", "last_utc", "span_days", "days_with_data", "same_minute_collisions"]
    lines = ["# Part A - data wrangling report (generated by `run.py`)", "", "Authors: Ketaki and Claude (Claude Code, Anthropic).", "",
             "## Counts per asset type", "", md_table(by_type, index=True), "",
             "## Per asset (time span in UTC)", "", md_table(s[cols]), "",
             "## Timestamp alignment for the wide tables", "",
             "Each asset's sensors are polled in the same ~60 s cycle, but every reading has its own second "
             "offset (e.g. :19, :33, :53) plus sub-second jitter, and the cycle drifts by +-1 s. Readings are "
             "snapped to the minute they fall in (floor), so one poll cycle becomes one row. When the drift "
             "puts two readings of the same sensor in one minute, the later is kept "
             f"(`same_minute_collisions`, {int(summary.same_minute_collisions.sum()):,} readings = "
             f"{100 * summary.same_minute_collisions.sum() / summary.rows.sum():.1f} % of all); the minute next to "
             "it is then empty for that sensor. This is harmless at the 15-min analysis interval (Part B).", ""]
    if len(unmapped):
        u = unmapped.groupby("asset_id").agg(ids=("id", "size"), rows=("rows", "sum"),
                                             constant_ids=("distinct", lambda d: int((d == 1).sum())))
        u.index = u.index.map(short)
        lines += ["## Unmapped sensor ids", "",
                  "Ids present in the telemetry but absent from the mapping. They are kept in the 1-minute "
                  "wide tables as `UNMAPPED:<id8>` columns (nothing is silently dropped), classified `junk` "
                  "in the inventory and excluded from features: without a name there is no unit or "
                  "meaning to model. Full list with value ranges: `outputs/tables/a_unmapped_ids.csv`.", "",
                  md_table(u, index=True), ""]
    if len(parsed):
        p = parsed.dropna(subset=["interface"])
        lines += ["## SFP sensor names parsed", "",
                  f"{p.sensor_name.nunique()} interface-level names parsed into card, shelf, slot, port, "
                  f"interface id, reporting window and metric (`a_sfp_sensor_names_parsed.csv`). Card types: "
                  + ", ".join(f"{k} ({v})" for k, v in p.card.value_counts().items()) + ".", ""]
    inv = inventory.copy()
    lines += ["## Sensor inventory per asset type", "",
              "`nonnull_frac` is the share of the asset's observed minutes in which the sensor has a value "
              "(median over instances); `distinct` is per instance.", "",
              md_table(inv[["type", "key", "instances", "readings", "nonnull_frac_median", "min", "max",
                            "distinct_median", "distinct_max", "class", "class_reason"]]), ""]
    (C.OUT_DIR / "part_a_report.md").write_text("\n".join(lines), encoding="utf-8")
