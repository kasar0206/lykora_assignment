"""Part B - preprocessing: 15-minute bins, gap taxonomy, junk removal, window choice, feature selection,
train/test split and per-asset robust scaling. Every decision is logged with the rows/columns it touched
and written to preprocessing_log.md.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from . import config as C
from .load import Ingest
from .part_a import name_readings
from .sensors import OPTICAL, WINDOWS, metric_of, parse_sfp
from .util import md_table, short

EDFA_FEATURES = ["Pump1 Current", "Pump1 Power", "Pump1 Temperature", "Pump1 Itec",
                 "EDFA Case Temperature", "Output Power (POUT)", "Input Power (PIN)"]
EDFA_COLS = {"Pump1 Current": "pump_current_ma", "Pump1 Power": "pump_power_mw",
             "Pump1 Temperature": "pump_temp_c", "Pump1 Itec": "pump_itec_ma",
             "EDFA Case Temperature": "case_temp_c", "Output Power (POUT)": "pout_dbm",
             "Input Power (PIN)": "pin_dbm", "ICMP response time": "icmp_rtt_s"}
SFP_COLS = {"Laser Bias": "bias_ma", "Laser Temperature": "laser_temp_c", "Laser Voltage": "voltage_v",
            "Transmit Power": "tx_dbm", "Received Power": "rx_dbm"}


def pct(a, b) -> str:
    return f"{100 * a / b:.1f} %" if b else "n/a"


class DecisionLog:
    def __init__(self):
        self.rows = []
        self.counts = defaultdict(int)
        self.uptime = []

    def add(self, step: str, what: str, why: str, affected: str = "") -> None:
        self.rows.append({"#": f"B{len(self.rows) + 1}", "step": step, "what": what, "why": why,
                          "rows / columns affected": affected})


# ---------------------------------------------------------------------------------------------------
def snap_icmp(v: pd.Series) -> pd.Series:
    """Snap ICMP loss to the 4 possible levels (0, 33, 67, 100 %); anything else is junk -> NaN."""
    lv = np.array(C.ICMP_LOSS_LEVELS)
    d = np.abs(v.to_numpy()[:, None] - lv[None, :])
    i = d.argmin(1)
    ok = d[np.arange(len(v)), i] <= C.ICMP_LEVEL_TOL
    return pd.Series(np.where(ok, lv[i], np.nan), index=v.index)


def bin_states(df: pd.DataFrame, grid: pd.DatetimeIndex, log: DecisionLog) -> pd.DataFrame:
    """Per-bin collection state of one asset: ok / degraded / outage / snmp_silent / no_data."""
    icmp = df[df.name == "ICMP loss"]
    snapped = snap_icmp(icmp.value)
    log.counts["icmp_junk"] += int(snapped.isna().sum())
    log.counts["icmp_total"] += len(snapped)
    b = icmp.bin
    loss = snapped.groupby(b).mean().reindex(grid)
    n_any = df.groupby("bin").size().reindex(grid, fill_value=0)
    n_tel = df[~df.name.isin(["ICMP loss", "ICMP ping", "ICMP response time"])].groupby("bin").size() \
        .reindex(grid, fill_value=0)
    st = pd.Series("ok", index=grid)
    st[loss > 0] = "degraded"
    st[loss >= 99] = "outage"
    st[st.isin(["ok", "degraded"]) & (n_tel == 0)] = "snmp_silent"
    st[n_any == 0] = "no_data"
    return pd.DataFrame({"state": st, "icmp_loss_pct": loss, "n_readings": n_any, "n_snmp_readings": n_tel})


def redundancy_checks(df: pd.DataFrame, log: DecisionLog) -> None:
    """Per-minute agreement of ICMP ping / SNMP availability with ICMP loss (justifies dropping them)."""
    sub = df[df.name.isin(["ICMP loss", "ICMP ping", "SNMP agent availability"])]
    if sub.empty:
        return
    w = sub.assign(t=sub.ts.dt.floor("1min")).pivot_table(index="t", columns="name", values="value",
                                                         aggfunc="last", observed=True)
    if "ICMP loss" not in w:
        return
    up = snap_icmp(w["ICMP loss"].dropna()) < 99
    for col, key in (("ICMP ping", "ping"), ("SNMP agent availability", "snmp")):
        if col in w:
            j = pd.concat([up.rename("up"), w[col]], axis=1).dropna()
            j = j[j[col].isin([0, 1])]
            log.counts[f"{key}_n"] += len(j)
            log.counts[f"{key}_agree"] += int((j["up"] == (j[col] == 1)).sum())


def clean_values(df: pd.DataFrame, log: DecisionLog, tag: str) -> pd.DataFrame:
    """Range rule then within-bin spike rule. Returns only the good readings."""
    met = df.name.map(metric_of).astype(str)
    lo = met.map(lambda m: C.PHYS_RANGE.get(m, (-np.inf, np.inf))[0]).astype(float)
    hi = met.map(lambda m: C.PHYS_RANGE.get(m, (-np.inf, np.inf))[1]).astype(float)
    bad_range = (df.value < lo) | (df.value > hi)
    log.counts[f"{tag}_range"] += int(bad_range.sum())
    d = df[~bad_range].copy()
    # global per-sensor scale (floor for the within-bin spread, which is often exactly 0 for quantised values)
    g = d.groupby("name", observed=True).value
    q1, q3, med = g.transform(lambda x: x.quantile(0.25)), g.transform(lambda x: x.quantile(0.75)), g.transform("median")
    gscale = np.maximum((q3 - q1) / 1.349, 1e-3 * np.maximum(1.0, med.abs()))
    gb = d.groupby(["name", "bin"], observed=True).value
    bmed = gb.transform("median")
    bmad = (d.value - bmed).abs().groupby([d.name, d.bin], observed=True).transform("median") * 1.4826
    scale = np.maximum(bmad, gscale)
    spike = (d.value - bmed).abs() > C.SPIKE_K * scale
    log.counts[f"{tag}_spike"] += int(spike.sum())
    log.counts[f"{tag}_readings"] += len(df)
    good = d[~spike]
    for freq in ("5min", "15min"):
        n = good.groupby([good.name, good.ts.dt.floor(freq)], observed=True).size()
        log.counts[f"bins_{freq}"] += len(n)
        log.counts[f"bins_{freq}_thin"] += int((n < C.BIN_MIN_READINGS).sum())
    return good


def aggregate(d: pd.DataFrame, grid: pd.DatetimeIndex, cols: dict) -> pd.DataFrame:
    g = d.groupby(["bin", "name"], observed=True).value
    med, n = g.median().unstack("name"), g.size().unstack("name")
    med = med.where(n >= C.BIN_MIN_READINGS)
    med = med.reindex(index=grid, columns=list(cols)).rename(columns=cols)
    return med


def fill_short_gaps(x: pd.DataFrame, ok: pd.Series, limit: int = 2) -> tuple[pd.DataFrame, int]:
    """Interpolate polling misses of <= `limit` bins inside reachable stretches. Outages never filled."""
    seg = (ok != ok.shift()).cumsum()
    before = x.isna().sum().sum()
    filled = x.copy()
    for _, idx in x[ok].groupby(seg[ok]).groups.items():
        filled.loc[idx] = x.loc[idx].interpolate(limit=limit, limit_area="inside")
    return filled, int(before - filled.isna().sum().sum())


def ist_hour(ts: pd.Series | pd.DatetimeIndex):
    return (pd.DatetimeIndex(ts) + pd.Timedelta(C.IST_OFFSET)).hour


# ---------------------------------------------------------------------------------------------------
def process_edfa(df, asset, log: DecisionLog, pump2_assets: list):
    grid = pd.date_range(df.ts.min().floor(C.BIN), df.ts.max().floor(C.BIN), freq=C.BIN, tz="UTC")
    df = df.assign(bin=df.ts.dt.floor(C.BIN))
    states = bin_states(df, grid, log)
    redundancy_checks(df, log)
    names = set(df.name.astype(str).unique())
    feats = [f for f in EDFA_FEATURES if f in names]
    dual = "Pump2 Itec" in names and df.loc[df.name == "Pump2 Itec", "value"].abs().max() > 0
    cols = {k: EDFA_COLS[k] for k in feats + ["ICMP response time"]}
    if dual:  # keep the second pump only where it physically exists
        pump2_assets.append(asset)
        for k in ["Pump2 Current", "Pump2 Power", "Pump2 Temperature", "Pump2 Itec"]:
            cols[k] = k.lower().replace(" ", "_")
    d = df[df.name.isin(list(cols))]
    out_bins = states.index[states.state == "outage"]
    stale = d.bin.isin(out_bins)
    log.counts["edfa_stale_in_outage"] += int((stale & (d.name != "ICMP response time")).sum())
    d = d[~stale]
    d = clean_values(d, log, "edfa")
    x = aggregate(d, grid, cols)
    x, nfill = fill_short_gaps(x, states.state.isin(["ok", "degraded"]))
    log.counts["edfa_filled"] += nfill
    out = pd.concat([states, x], axis=1)
    # reboots: Uptime (network) going backwards
    up = df[df.name == "Uptime (network)"].sort_values("ts")
    out["reboot"] = False
    log.uptime.append(up[["ts", "value"]].assign(asset_id=asset))
    if len(up):
        r = up[up.value.diff() < 0].bin
        out.loc[out.index.isin(r), "reboot"] = True
        log.counts["reboots"] += int(len(r))
    out.insert(0, "asset_id", asset)
    out.index.name = "ts"
    return out.reset_index()


def process_sfp(df, asset, log: DecisionLog):
    grid = pd.date_range(df.ts.min().floor(C.BIN), df.ts.max().floor(C.BIN), freq=C.BIN, tz="UTC")
    df = df.assign(bin=df.ts.dt.floor(C.BIN))
    states = bin_states(df, grid, log)
    redundancy_checks(df, log)
    parsed = pd.DataFrame([parse_sfp(n) | {"name": n} for n in df.name.astype(str).unique()])
    opt = parsed[parsed.metric.isin(OPTICAL) & parsed.window.notna()]
    out_bins = states.index[states.state == "outage"]
    frames, wins = [], []
    rtt = df[df.name == "ICMP response time"]
    rtt = rtt[(rtt.value >= 0) & (rtt.value <= 5)].groupby("bin").value.median().reindex(grid)
    for iface, p in opt.groupby("interface"):
        d = df[df.name.isin(p.name)]
        stale = d.bin.isin(out_bins)
        log.counts["sfp_stale_in_outage"] += int(stale.sum())
        d = clean_values(d[~stale], log, "sfp")
        meta = p.set_index("name")[["window", "metric"]]
        d = d.join(meta, on="name")
        # all four windows, for the cross-window consistency check (Part C/D)
        w = d.groupby(["bin", "window", "metric"], observed=True).value.median().rename("value").reset_index()
        w.insert(0, "interface", iface)
        w.insert(0, "asset_id", asset)
        wins.append(w)
        cur = d[d.window == C.SFP_WINDOW]
        cols = {n: SFP_COLS[m] for n, m in meta[meta.window == C.SFP_WINDOW].metric.items()}
        x = aggregate(cur, grid, cols)
        x, nfill = fill_short_gaps(x, states.state.isin(["ok", "degraded"]))
        log.counts["sfp_filled"] += nfill
        x = pd.concat([states, x], axis=1)
        x["icmp_rtt_s"] = rtt
        x.insert(0, "interface", iface)
        x.insert(0, "asset_id", asset)
        frames.append(x)
    status = df[df.name.astype(str).str.endswith(("Operational Status", "Present Status"))]
    log.counts["sfp_status_nonconstant"] += int((status.groupby("name", observed=True).value.nunique() > 1).sum())
    if not frames:
        return None, None
    out = pd.concat(frames)
    out.index.name = "ts"
    return out.reset_index(), pd.concat(wins, ignore_index=True)


# ---------------------------------------------------------------------------------------------------
def split_and_scale(t: pd.DataFrame, keys: list[str], feats: list[str], log: DecisionLog, tag: str):
    """Training split = first TRAIN_BINS clean bins of each series; robust scaling fitted there."""
    t = t.sort_values(keys + ["ts"]).reset_index(drop=True)
    t["split"] = "test"
    params = []
    for k, g in t.groupby(keys):
        clean = g[(g.state == "ok") & g[feats].notna().all(axis=1)]
        if len(clean) < C.TRAIN_MIN_BINS + 96:  # baseline plus at least one day to score
            t.loc[g.index, "split"] = "insufficient"
            continue
        cut = clean.ts.iloc[min(C.TRAIN_BINS, len(clean) // 2)]
        tr = clean[clean.ts < cut]
        t.loc[tr.index, "split"] = "train"
        t.loc[g.index[(g.ts < cut).to_numpy() & ~g.index.isin(tr.index)], "split"] = "excluded"
        for f in feats:
            med = tr[f].median()
            iqr = tr[f].quantile(0.75) - tr[f].quantile(0.25)
            params.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), "feature": f,
                           "median": med, "iqr": iqr, "train_end": cut})
    p = pd.DataFrame(params)
    for f in feats:
        m = t[keys].merge(p[p.feature == f], on=keys, how="left")
        scale = m["iqr"].where(m["iqr"] > 0, np.nan)
        # quantised, near-constant features (IQR 0): fall back to 1 % of the median or 1 unit
        scale = scale.fillna(np.maximum(0.01 * m["median"].abs(), 1e-3)).to_numpy()
        t[f + "_z"] = (t[f].to_numpy() - m["median"].to_numpy()) / scale
    return t, p


def run(ing: Ingest, mapping: pd.DataFrame, types: dict[str, str], log_fn=print) -> dict:
    log = DecisionLog()
    edfa, sfp, wins, pump2 = [], [], [], []
    inst = pd.read_csv(C.TABLES / "a_sensor_instances.csv")
    for asset in ing.assets():
        df, _ = name_readings(ing.read_asset(asset), asset, mapping)
        df["name"] = df["name"].astype(str)
        if types.get(asset) == "edfa":
            edfa.append(process_edfa(df, asset, log, pump2))
        else:
            s, w = process_sfp(df, asset, log)
            if s is not None:
                sfp.append(s)
                wins.append(w)
        log_fn(f"  B: {short(asset)} done")
        del df
    E = pd.concat(edfa, ignore_index=True) if edfa else pd.DataFrame()
    S = pd.concat(sfp, ignore_index=True) if sfp else pd.DataFrame()
    W = pd.concat(wins, ignore_index=True) if wins else pd.DataFrame()

    efeat = [c for c in ["pump_current_ma", "pump_power_mw", "pump_temp_c", "pump_itec_ma", "case_temp_c",
                         "pout_dbm", "pin_dbm"] if c in E]
    sfeat = ["bias_ma", "laser_temp_c", "tx_dbm", "rx_dbm", "voltage_v"]
    # assets without a case-temperature sensor still train on what they have
    E, ep = split_and_scale(E, ["asset_id"], [c for c in efeat if E[c].notna().any()], log, "edfa") if len(E) else (E, None)
    S, sp = split_and_scale(S, ["asset_id", "interface"], sfeat, log, "sfp") if len(S) else (S, None)
    for c in ("ts",):
        if len(E):
            E["ts_ist"] = E[c].dt.tz_convert("Asia/Kolkata")
        if len(S):
            S["ts_ist"] = S[c].dt.tz_convert("Asia/Kolkata")
    E.to_parquet(C.TABLES / "edfa_15min.parquet", index=False)
    S.to_parquet(C.TABLES / "sfp_15min.parquet", index=False)
    W.to_parquet(C.TABLES / "sfp_windows_15min.parquet", index=False)
    if log.uptime:
        pd.concat(log.uptime, ignore_index=True).to_parquet(C.TABLES / "b_edfa_uptime.parquet", index=False)
    pd.concat([x for x in (ep, sp) if x is not None]).to_csv(C.TABLES / "b_scaling_params.csv", index=False)

    write_log(log, E, S, W, inst, pump2)
    return {"edfa": E, "sfp": S, "windows": W}


# ---------------------------------------------------------------------------------------------------
def write_log(log: DecisionLog, E, S, W, inst: pd.DataFrame, pump2: list) -> None:
    c = log.counts
    eb = E.drop_duplicates(["asset_id", "ts"]) if len(E) else E
    sb = S.drop_duplicates(["asset_id", "ts"]) if len(S) else S
    allb = pd.concat([eb[["asset_id", "state"]], sb[["asset_id", "state"]]]) if len(sb) else eb
    st = allb.state.value_counts()
    n_e_assets, n_s_assets = E.asset_id.nunique() if len(E) else 0, S.asset_id.nunique() if len(S) else 0
    n_ifaces = S.groupby(["asset_id", "interface"]).ngroups if len(S) else 0
    pout_spread = (E[E.state == "ok"].groupby("asset_id").pout_dbm
                   .agg(lambda x: x.quantile(0.99) - x.quantile(0.01)).max()) if len(E) else float("nan")

    log.add("resample", f"Aggregate to {C.BIN} bins (bin = [t, t+15 min), UTC); value = median of the good "
            f"readings in the bin, NaN if fewer than {C.BIN_MIN_READINGS}.",
            "Polling is ~60 s but each sensor is missed ~25 % of the time and phases drift, so 1-min rows are "
            "ragged. 15 min is the device's own PM interval (SFP 'Previous 15min'), holds ~15 polls so a median "
            "removes isolated glitches, and is still 100x finer than the ageing trends (days-weeks) Part D "
            f"looks for. At 5 min, {pct(c['bins_5min_thin'], c['bins_5min'])} of sensor-bins would have fewer "
            f"than {C.BIN_MIN_READINGS} good readings, against {pct(c['bins_15min_thin'], c['bins_15min'])} at 15 min.",
            f"{len(allb):,} asset-bins ({n_e_assets} EDFA, {n_s_assets} SFP assets; {n_ifaces} SFP interfaces)")
    log.add("gaps", "Classify every asset-bin: `outage` (ICMP loss >= 99 %: all probes lost), `degraded` "
            "(0 < loss < 99 %), `snmp_silent` (device answers ping but no SNMP sensor was stored), "
            "`no_data` (no row of any sensor, ICMP included: collector/export gap), `ok`.",
            "These are different events: an outage is the device/site being unreachable (SNMP sensors fall "
            "silent at the same time); `snmp_silent` and `no_data` are the monitoring system not collecting "
            "from a device that may be fine; a polling miss is one sensor skipped while others report. Only "
            "`ok` bins train models; outage/no_data/snmp_silent bins are never filled or scored.",
            ", ".join(f"{k}: {v:,}" for k, v in st.items()))
    log.add("gaps", "Readings that arrive inside an `outage` bin are dropped.",
            "SNMP values seen while ICMP reports 100 % loss are stragglers or cached values at the edges of "
            "the outage, not live measurements.",
            f"{c['edfa_stale_in_outage'] + c['sfp_stale_in_outage']:,} readings")
    log.add("gaps", "Polling misses (feature NaN in an ok/degraded bin) of <= 2 bins (30 min) are linearly "
            "interpolated inside a reachable stretch; longer gaps, outages and no-data bins stay NaN.",
            "A 30-min hole in a slowly varying optical signal is safely bridged; anything longer could hide "
            "a real event, and filling an outage would invent data for a device nobody could see.",
            f"{c['edfa_filled'] + c['sfp_filled']:,} feature-cells filled")
    log.add("junk", "ICMP loss snapped to the four possible levels 0 / 33.3 / 66.7 / 100 % (3 probes); "
            f"values more than {C.ICMP_LEVEL_TOL} from a level are junk.",
            "Loss is a count of lost probes out of 3, so it is effectively binary (0 or 100) with rare partial "
            "levels; values like -309 or 366 are corrupted readings.",
            f"{c['icmp_junk']:,} of {c['icmp_total']:,} ICMP-loss readings")
    log.add("junk", "Physical range rule per metric (outside = NaN): " + "; ".join(
            f"{k} {lo:g}..{hi:g}" for k, (lo, hi) in C.PHYS_RANGE.items()) + ".",
            "Ranges are the device's physical/datasheet envelope (SFF-8472 DDM, 3.3 V supply, TEC set-point "
            "25 °C). This catches sentinels (Laser Voltage = 0, pump current = 1 mA with POUT at set-point) "
            "and corrupted values (laser temperature 128 °C, negative bias).",
            f"EDFA {c['edfa_range']:,} / SFP {c['sfp_range']:,} readings")
    log.add("junk", f"Within-bin spike rule: a reading more than {C.SPIKE_K:g} robust sigmas from its bin median "
            "is dropped (sigma = max(within-bin MAD, the sensor's global IQR/1.35)).",
            "Isolated one-poll glitches survive the range rule if they are physically possible; the global "
            "floor stops quantised sensors (bin MAD = 0) from flagging every legitimate step.",
            f"EDFA {c['edfa_spike']:,} of {c['edfa_readings']:,} / SFP {c['sfp_spike']:,} of {c['sfp_readings']:,} readings")
    log.add("junk", "Pump2 columns are dropped on single-pump amplifiers (Pump2 Itec always 0)."
            + (f" Dual-pump assets kept: {', '.join(map(short, pump2))}." if pump2 else " No dual-pump EDFA found."),
            "On a single-pump EDFA the Pump2 registers are unpopulated; their non-zero values (e.g. -18.8 to "
            "7.4) are noise, not a second pump.",
            f"4 columns x {int((inst['class_reason'].str.startswith('single-pump')).sum() / 4)} assets")
    log.add("junk", "SFP `Current: Timestamp` (always 0) dropped; the other Timestamp sensors are window "
            "metadata (epoch of the window start), not features.",
            "The Current window has no interval start; Current Day / Previous Day carry 18:30 UTC = midnight "
            "IST, which is how the IST day boundary was confirmed.",
            "4 Timestamp columns per SFP interface")
    log.add("window", f"One window per metric: `{C.SFP_WINDOW}` for all five optical metrics. The other three "
            "windows are kept only in `sfp_windows_15min.parquet` for the consistency check.",
            "`Current` is the only instantaneous gauge (polled every minute, aggregated by us to 15 min). "
            "`Current Day` is a running accumulator that restarts at IST midnight (its Rx reads about half "
            "the dBm of the other windows), `Previous Day` is one value per day, and `Previous 15min` does not "
            "track `Current` (see Part C insight on window disagreement). Using two windows of one metric "
            "would double-count the same quantity and inject their disagreement as fake anomalies.",
            f"{len(W):,} window-bins kept for checking; 15 of 20 optical columns per interface dropped")
    log.add("selection", "Features kept - EDFA: pump current, pump power, pump temperature, pump TEC current, "
            "case temperature, POUT, PIN (+ ICMP RTT as context). SFP per interface: bias, laser temperature, "
            "Tx, Rx, voltage. Every dropped sensor is listed below with its reason.",
            "Kept = physical telemetry that describes device health; dropped = config/identity, constant "
            "status, management-plane counters, junk, or redundant with a kept sensor.",
            "see the dropped-sensor list")
    log.add("scaling", f"Per-asset (EDFA) and per-interface (SFP) robust z-scores: (x - median) / IQR fitted on "
            f"the training split (first {C.TRAIN_BINS // 96} days of each series' clean `ok` bins = beginning-of-record "
            "baseline, see decision_log.md). Columns `*_z`.",
            "Operating points differ by design (POUT 7 vs 15 dBm, pump 66 vs 167 mA, Rx set by span loss), so "
            "global scaling would make 'which asset' the dominant signal. Median/IQR is not moved by the "
            "spikes that survive cleaning.",
            f"{len(E):,} EDFA rows, {len(S):,} SFP rows")
    log.add("scaling", "EDFA readings are NOT divided by the POUT set-point.",
            f"POUT is held constant by the amplifier's output-power control (1-99 % spread <= {pout_spread:.2f} dB "
            "on every asset), so "
            "within an asset the ratio is a constant and adds nothing. Across assets the comparison is done "
            "on per-asset residuals instead (Part D), which handles the set-point implicitly.",
            "0")
    log.add("time", "All processing in UTC; an `ts_ist` column (UTC+5:30) is added for diurnal analysis.",
            "The devices' day windows roll over at 18:30 UTC; diurnal temperature effects follow local time.",
            "all rows")

    # dropped sensor list (one line per sensor, at inventory-key level)
    keep_e = set(EDFA_FEATURES) | {"ICMP response time", "ICMP loss"}
    reasons = {
        "ICMP loss": "kept as the bin state (outage/degraded/ok), not as a feature",
        "ICMP ping": f"redundant with ICMP loss (ping = 1 iff loss < 100 % in {pct(c['ping_agree'], c['ping_n'])} of minutes)",
        "SNMP agent availability": f"redundant with ICMP loss (agrees in {pct(c['snmp_agree'], c['snmp_n'])} of minutes); management-plane",
        "Uptime (network)": f"monotonic counter (s); used only to detect reboots ({c['reboots']} found)",
        "Uptime (hardware)": "always 0",
        "EDFA Address": "identity; flips between 2 and 255 (non-constant config: logged, not modelled)",
        "EDFA Index": "identity, always 0",
        "Input Power Threshold (PIN)": "operator alarm threshold, constant",
        "Output Power Threshold (PIN)": "operator alarm threshold, constant per asset",
        "Valid Status": "constant status flag",
        "<port>: Operational Status": "status flag" + (", constant on every port" if not c["sfp_status_nonconstant"] else f", varies on {c['sfp_status_nonconstant']} ports (kept in wide tables)"),
        "<port>: Present Status": "status flag" + (", constant on every port" if not c["sfp_status_nonconstant"] else ""),
        "<port>: Interface Number": "ifIndex identity; changes over time (non-constant config) - re-indexing, not physics",
        "UNMAPPED (all)": "id not in the mapping: unknown quantity and unit",
    }
    inv = pd.read_csv(C.TABLES / "a_sensor_inventory.csv")
    drop_lines = []
    for _, r in inv.iterrows():
        k = r.key
        if r.type == "edfa" and k in keep_e:
            continue
        if r.type == "sfp" and k.startswith(f"{C.SFP_WINDOW}: ") and k.split(": ")[1] in OPTICAL:
            continue
        if r.type == "sfp" and k == "ICMP loss":
            continue
        if k in reasons:
            why = reasons[k]
        elif k.startswith("Pump2"):
            why = "single-pump amplifier: unpopulated register (noise around 0)"
        elif k.endswith("Timestamp"):
            why = "window metadata" if "Current:" not in k else "always 0"
        elif k.endswith("Interval Valid"):
            why = "always 1 (valid) in this data; would gate the window's values if it ever dropped"
        elif any(k.startswith(w + ":") for w in WINDOWS):
            why = f"same metric as the `{C.SFP_WINDOW}` window (one window per metric)"
        elif k == "ICMP response time":
            why = "kept as context column `icmp_rtt_s`, not a model feature"
        else:
            why = r.class_reason
        drop_lines.append(f"- **{r.type.upper()} `{k}`** ({r['class']}) - {why}")

    lines = ["# Preprocessing log", "", "Authors: Ketaki and Claude (Claude Code, Anthropic).", "",
             "Generated by `run.py` (Part B) from the data it processed; one row per decision. Counts refer to "
             "this run. Processed tables: `outputs/tables/edfa_15min.parquet`, `sfp_15min.parquet` "
             "(features in physical units plus `*_z` scaled columns, `state`, `split`), "
             "`sfp_windows_15min.parquet`, scaling parameters in `b_scaling_params.csv`.", "",
             md_table(pd.DataFrame(log.rows)), "",
             "## Dropped sensors (one line each)", "", *drop_lines, ""]
    (C.ROOT / "preprocessing_log.md").write_text("\n".join(lines), encoding="utf-8")
