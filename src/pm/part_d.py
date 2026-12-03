"""Part D - anomaly detection.

Method: physics-informed residual models, one set per EDFA and per SFP interface. Each health signal is
predicted from the conditions that legitimately drive it (pump power from pump current, laser bias from
laser temperature, Tx from bias and temperature, ...) by a robust (Huber) linear regression fitted on the
asset's own normal period. The anomaly score is the residual in robust sigmas, smoothed over 1 h; each
model's threshold is the 99.9th percentile of its smoothed training score (never below 4 sigma); an alert
is >= 2 consecutive bins (30 min) over threshold. Signals without a physical driver (pump temperature,
PIN, Rx, laser temperature) are scored as deviations from their training level.

Evaluation without labels: synthetic fault injection, agreement with a second method (Isolation Forest),
and comparison with expert threshold rules.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.linear_model import HuberRegressor  # noqa: E402

from . import config as C  # noqa: E402
from .part_c import SERIES, save, style  # noqa: E402
from .util import md_table, runs, short  # noqa: E402

# (name, target, drivers, what a positive / negative residual means)
EDFA_MODELS = [
    ("pump_power|current", "pump_power_mw", ["pump_current_ma", "pump_temp_c"],
     "pump power above what its current explains", "pump power below what its current explains (pump ageing)"),
    ("pump_current|conditions", "pump_current_ma", ["case_temp_c", "pout_dbm", "pin_dbm"],
     "more pump current than POUT/PIN/temperature need (ageing or extra loss)", "less pump current than expected"),
    ("pump_temp|setpoint", "pump_temp_c", [], "pump laser above its TEC set-point (TEC losing control)",
     "pump laser below its TEC set-point"),
    ("pin|level", "pin_dbm", [], "input power above normal", "input power drop (upstream fibre / span loss)"),
]
SFP_MODELS = [
    ("bias|temperature", "bias_ma", ["laser_temp_c"], "more bias than temperature explains (laser degradation)",
     "less bias than temperature explains"),
    ("tx|bias,temperature", "tx_dbm", ["bias_ma", "laser_temp_c"], "Tx above what bias explains",
     "Tx below what bias explains (laser efficiency loss)"),
    ("rx|level", "rx_dbm", [], "Rx above normal", "Rx drop (fibre / connector / far-end)"),
    ("laser_temp|level", "laser_temp_c", [], "module hotter than normal", "module colder than normal"),
]
IF_FEATS = {"edfa": ["pump_current_ma", "pump_power_mw", "pump_temp_c", "case_temp_c", "pout_dbm", "pin_dbm"],
            "sfp": ["bias_ma", "laser_temp_c", "tx_dbm", "rx_dbm"]}
# Engineering floor for the residual sigma: a quarter of the smallest change an engineer would act on, so
# that a 4-sigma alert is never smaller than that change. ("rel", x) = fraction of the training median.
# This matters because many registers are quantised (pump power in 6.5 mW steps, PIN in 0.1 dB steps):
# without a floor their training MAD is 0 and every quantisation flip would be "infinite sigma".
RES_FLOOR = {"pump_power_mw": ("rel", 0.015),   # alert >= 6 % pump-power change
             "pump_current_ma": ("rel", 0.01),  # >= 4 % drive-current change
             "pump_temp_c": ("abs", 0.25),      # >= 1 °C off the TEC set-point
             "pin_dbm": ("abs", 0.25),          # >= 1 dB input-power change
             "bias_ma": ("rel", 0.015),         # >= 6 % bias change
             "tx_dbm": ("abs", 0.1),            # >= 0.4 dB Tx change
             "rx_dbm": ("abs", 0.15),           # >= 0.6 dB Rx change
             "laser_temp_c": ("abs", 1.0)}      # >= 4 °C module-temperature change


def floor_for(target: str, median: float) -> float:
    kind, x = RES_FLOOR[target]
    return x * abs(median) if kind == "rel" else x


# ---------------------------------------------------------------------------------------------------
class Residual:
    """target ~ drivers, robust linear, fitted on training bins of one series."""

    def __init__(self, name, target, drivers, pos, neg):
        self.name, self.target, self.drivers, self.pos, self.neg = name, target, drivers, pos, neg

    def fit(self, tr: pd.DataFrame) -> bool:
        d = tr[[self.target] + self.drivers].dropna()
        if len(d) < C.TRAIN_MIN_BINS // 2:  # >= 1.5 days of complete rows
            return False
        self.used = [c for c in self.drivers if d[c].std() > 1e-9]
        self.mu = d[self.used].mean()
        self.sd = d[self.used].std()
        if self.used:
            X = ((d[self.used] - self.mu) / self.sd).to_numpy()
            self.reg = HuberRegressor(max_iter=500).fit(X, d[self.target].to_numpy())
        else:
            self.reg = None
            self.level = float(d[self.target].median())
        r = d[self.target].to_numpy() - self.predict(d)
        self.mad_sigma = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        self.sigma = max(self.mad_sigma, floor_for(self.target, float(d[self.target].median())))
        return True

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        if self.reg is None:
            return np.full(len(d), self.level)
        X = ((d[self.used] - self.mu) / self.sd).to_numpy()
        out = np.full(len(d), np.nan)
        ok = np.isfinite(X).all(axis=1)
        if ok.any():
            out[ok] = self.reg.predict(X[ok])
        return out

    def zscore(self, d: pd.DataFrame) -> pd.Series:
        return pd.Series((d[self.target].to_numpy() - self.predict(d)) / self.sigma, index=d.index)


def smooth(s: pd.Series) -> pd.Series:
    return s.abs().rolling(C.SCORE_SMOOTH, min_periods=2).median()


def score_series(g: pd.DataFrame, specs, fitted=None):
    """Fit (if `fitted` is None) and score one series. Returns (scores frame, fitted models, thresholds)."""
    g = g.sort_values("ts").set_index("ts")
    live = g.state.isin(["ok", "degraded"])
    tr = g[g.split == "train"]
    if fitted is None:
        fitted = {}
        for spec in specs:
            m = Residual(*spec)
            if m.fit(tr):
                z = m.zscore(g).where(live)
                s_tr = smooth(z)[g.split == "train"].dropna()
                m.threshold = max(C.THRESHOLD_FLOOR, float(s_tr.quantile(C.THRESHOLD_Q))) if len(s_tr) else C.THRESHOLD_FLOOR
                fitted[m.name] = m
    out = pd.DataFrame(index=g.index)
    sev = []
    for name, m in fitted.items():
        z = m.zscore(g).where(live)
        out[f"z::{name}"] = z
        sv = smooth(z) / m.threshold
        out[f"sev::{name}"] = sv
        sev.append(sv.rename(f"sev::{name}"))
    if sev:
        S = pd.concat(sev, axis=1)
        out["severity"] = S.max(axis=1, skipna=True)
        has = S.notna().any(axis=1)
        drv = pd.Series(None, index=S.index, dtype=object)
        if has.any():
            drv[has] = S[has].fillna(-np.inf).idxmax(axis=1).str.replace("sev::", "", regex=False)
        out["driver"] = drv
    else:
        out["severity"], out["driver"] = np.nan, None
    over = out.severity > 1  # strict: quantised scores tie exactly at the training quantile
    alert = pd.Series(False, index=out.index)
    for r in runs(over).itertuples():
        if r.n >= C.ALERT_MIN_RUN:
            alert.loc[r.start:r.end] = True
    out["alert"] = alert
    return out, fitted


def iso_forest(g: pd.DataFrame, feats):
    g = g.sort_values("ts").set_index("ts")
    f = [c for c in feats if c in g and g[c].notna().any()]
    zc = [c + "_z" for c in f if c + "_z" in g]
    tr = g[(g.split == "train")][zc].dropna()
    res = pd.Series(np.nan, index=g.index)
    if len(tr) < C.TRAIN_MIN_BINS // 2:
        return res, np.nan, None
    model = IsolationForest(n_estimators=200, random_state=C.RANDOM_SEED).fit(tr.to_numpy())
    live = g[g.state.isin(["ok", "degraded"])][zc].dropna()
    if len(live):
        res.loc[live.index] = -model.score_samples(live.to_numpy())
    thr = float(np.quantile(-model.score_samples(tr.to_numpy()), C.THRESHOLD_Q))
    return res, thr, (model, zc)


def alert_runs(flag: pd.Series) -> pd.Series:
    a = pd.Series(False, index=flag.index)
    for r in runs(flag).itertuples():
        if r.n >= C.ALERT_MIN_RUN:
            a.loc[r.start:r.end] = True
    return a


# ---------------------------------------------------------------------------------------------------
def expert_rules(g: pd.DataFrame, kind: str) -> pd.Series:
    """Independent threshold rules an operator would write; baseline = training medians."""
    g = g.sort_values("ts").set_index("ts")
    tr = g[g.split == "train"]
    med = tr.median(numeric_only=True)
    live = g.state.isin(["ok", "degraded"])
    if kind == "edfa":
        eff = g.pump_power_mw / g.pump_current_ma
        eff0 = (tr.pump_power_mw / tr.pump_current_ma).median()
        f = ((g.pump_current_ma > 1.05 * med.pump_current_ma) & ((g.pout_dbm - med.pout_dbm).abs() < 0.3)) \
            | (eff < 0.9 * eff0) | ((g.pump_temp_c - 25).abs() > 2) | (g.pin_dbm < med.pin_dbm - 3)
    else:
        f = (g.bias_ma > 1.2 * med.bias_ma) | (g.tx_dbm < med.tx_dbm - 1) | (g.rx_dbm < med.rx_dbm - 3) \
            | (g.rx_dbm < -28) | (g.laser_temp_c > 70)
    return alert_runs(f.fillna(False) & live)


# ---------------------------------------------------------------------------------------------------
INJECT = {
    "edfa": [("pump power -10 % at same current (ageing step)", "pump_power_mw", "mul_step", 0.90),
             ("pump power -5 % ramp over 3 days", "pump_power_mw", "mul_ramp", 0.95),
             ("pump current +5 % ramp over 3 days", "pump_current_ma", "mul_ramp", 1.05),
             ("pump temperature +3 °C (TEC fault)", "pump_temp_c", "add_step", 3.0),
             ("PIN -3 dB (upstream loss)", "pin_dbm", "add_step", -3.0)],
    "sfp": [("bias +10 % ramp over 3 days at same Tx", "bias_ma", "mul_ramp", 1.10),
            ("bias +5 % ramp over 3 days at same Tx", "bias_ma", "mul_ramp", 1.05),
            ("Tx -1 dB step", "tx_dbm", "add_step", -1.0),
            ("Rx -2 dB step", "rx_dbm", "add_step", -2.0),
            ("Rx -0.5 dB step", "rx_dbm", "add_step", -0.5)],
}
INJ_BINS = 96 * 3  # 3 days


def inject(g: pd.DataFrame, col, mode, mag, start_pos):
    g = g.copy().sort_values("ts").reset_index(drop=True)
    idx = np.arange(start_pos, min(start_pos + INJ_BINS, len(g)))
    ramp = np.linspace(0, 1, len(idx))
    if mode == "mul_step":
        g.loc[idx, col] *= mag
    elif mode == "mul_ramp":
        g.loc[idx, col] *= 1 + (mag - 1) * ramp
    elif mode == "add_step":
        g.loc[idx, col] += mag
    return g, g.ts.iloc[idx[0]], g.ts.iloc[idx[-1]]


def run_injection(series: dict, kind: str, rng) -> pd.DataFrame:
    rows = []
    for key, (g, fitted, ifm, thr_if, scale) in series.items():
        g = g.sort_values("ts").reset_index(drop=True)
        if not fitted:
            continue
        clean, _ = score_series(g, None, fitted)
        # place faults only where the clean series is quiet for the whole window, so a detection can only
        # come from the injected fault; prefer the test period, fall back to any reachable stretch
        live = g.state.isin(["ok", "degraded"]).to_numpy()
        quiet = ~clean.alert.to_numpy()
        n = len(g)
        win_ok = np.zeros(n, dtype=bool)
        if n >= INJ_BINS:
            cq = np.r_[0, np.cumsum(~quiet)]
            cl = np.r_[0, np.cumsum(live)]
            i = np.arange(n - INJ_BINS + 1)
            win_ok[i] = ((cq[i + INJ_BINS] - cq[i]) == 0) & ((cl[i + INJ_BINS] - cl[i]) > 0.8 * INJ_BINS)
        is_test = (g.split == "test").to_numpy()
        test_pos = np.flatnonzero(win_ok & is_test)
        placement = "test"
        if len(test_pos) == 0:
            test_pos, placement = np.flatnonzero(win_ok), "any"
        if len(test_pos) == 0:
            continue
        for name, col, mode, mag in INJECT[kind]:
            if col not in g or g[col].isna().all():
                continue
            for _ in range(3):
                start = int(rng.choice(test_pos))
                gi, t0, t1 = inject(g, col, mode, mag, start)
                for c, (m, s) in scale.items():  # refresh scaled columns for the IF
                    gi[c + "_z"] = (gi[c] - m) / s
                sc, _ = score_series(gi, None, fitted)
                win = (sc.index >= t0) & (sc.index <= t1)
                pre = bool(clean.alert[win].any())
                hit = bool(sc.alert[win].any())
                delay = (sc.index[win][sc.alert[win].to_numpy()][0] - t0).total_seconds() / 3600 if hit else np.nan
                if_hit = np.nan
                if ifm is not None:
                    model, zc = ifm
                    X = gi.set_index("ts").loc[t0:t1, zc].dropna()
                    if len(X):
                        f = pd.Series(-model.score_samples(X.to_numpy()) > thr_if, index=X.index)
                        if_hit = bool(alert_runs(f).any())
                rows.append({"kind": kind, "series": key, "fault": name, "start": t0, "placement": placement,
                             "pre_existing_alert": pre,
                             "detected": hit, "delay_h": delay, "iforest_detected": if_hit})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------
def events(scores: pd.DataFrame, kind: str, data: pd.DataFrame, fitted_all: dict) -> pd.DataFrame:
    rows = []
    for key, sc in scores.groupby("series"):
        sc = sc.set_index("ts").sort_index()
        a = sc.alert.copy()
        # one event = one ticket: alert runs on the same series less than EVENT_MERGE apart are merged
        # (a degradation with a daily cycle dips under threshold every night but is one open condition)
        r = runs(a)
        if r.empty:
            continue
        merged = []
        for x in r.itertuples():
            if merged and (x.start - merged[-1][1]) <= pd.Timedelta(C.EVENT_MERGE):
                merged[-1][1] = x.end
            else:
                merged.append([x.start, x.end])
        for s0, s1 in merged:
            w = sc.loc[s0:s1]
            peak = w.severity.idxmax()
            drv = w.loc[peak, "driver"]
            m = fitted_all[key][drv]
            zval = w.loc[peak, f"z::{drv}"]
            sev_cols = [c for c in w if c.startswith("sev::")]
            share = (w[sev_cols] > 1).mean().sort_values(ascending=False)
            involved = "; ".join(f"{c[5:]} {100 * v:.0f} %" for c, v in share.items() if v > 0)
            rows.append({"kind": kind, "series": key, "start_utc": s0, "end_utc": s1,
                         "hours": (s1 - s0).total_seconds() / 3600 + 0.25,
                         "peak_severity": float(w.severity.max()), "driver": drv,
                         "models_over_threshold": involved,
                         "rule_overlap": float(w.rule_alert.mean()) if "rule_alert" in w else np.nan,
                         "iforest_overlap": float(w.iforest_alert.mean()) if "iforest_alert" in w else np.nan,
                         "residual_sigma_at_peak": float(zval),
                         "reading": m.pos if zval > 0 else m.neg,
                         "target_at_peak": float(data.loc[(data.series == key) & (data.ts == peak), m.target].iloc[0]),
                         "target_train_median": float(data.loc[(data.series == key) & (data.split == "train"),
                                                               m.target].median())})
    return pd.DataFrame(rows)


def plot_series(key, g, sc, fitted, kind, rules, fname):
    g = g.sort_values("ts").set_index("ts")
    sig = [m.target for m in fitted.values()]
    sig = list(dict.fromkeys(sig + (["case_temp_c"] if kind == "edfa" else [])))
    units = {"pump_power_mw": "mW", "pump_current_ma": "mA", "pump_temp_c": "°C", "pin_dbm": "dBm",
             "case_temp_c": "°C", "bias_ma": "mA", "tx_dbm": "dBm", "rx_dbm": "dBm", "laser_temp_c": "°C"}
    fig, axs = plt.subplots(len(sig) + 1, 1, figsize=(12, 1.55 * (len(sig) + 1) + 0.8), sharex=True)
    train_end = g.index[g.split == "train"].max()
    bad = g.state.isin(["outage", "no_data", "snmp_silent"])
    for ax, c in zip(axs, sig + ["severity"]):
        for r in runs(bad).itertuples():
            ax.axvspan(r.start, r.end + pd.Timedelta(C.BIN), color="#e2e2e2", lw=0)
        for r in runs(sc.alert).itertuples():
            ax.axvspan(r.start, r.end + pd.Timedelta(C.BIN), color="#dc3c3d", alpha=0.18, lw=0)
        if c == "severity":
            ax.plot(sc.index, sc.severity, color=SERIES[0], lw=1)
            ax.axhline(1, color="#dc3c3d", ls="--", lw=1)
            ax.set_ylabel("severity\n(score / threshold)")
            ax.set_ylim(0, max(2, min(float(np.nanmax(sc.severity.to_numpy())) if sc.severity.notna().any() else 2, 15)))
        else:
            ax.plot(g.index, g[c], color=SERIES[0], lw=0.9)
            ax.set_ylabel(f"{c.rsplit('_', 1)[0]}\n({units.get(c, '')})", fontsize=8)
        if pd.notna(train_end):
            ax.axvline(train_end, color="#666666", ls=":", lw=1)
    axs[0].set_title(f"{kind.upper()} {key}: raw sensors and anomaly severity "
                     "(red = alert, grey = outage/no data, dotted = end of training)")
    axs[-1].tick_params(axis="x", rotation=0)
    return save(fig, fname)


# ---------------------------------------------------------------------------------------------------
def run(log=print) -> dict:
    style()
    rng = np.random.default_rng(C.RANDOM_SEED)
    E = pd.read_parquet(C.TABLES / "edfa_15min.parquet")
    S = pd.read_parquet(C.TABLES / "sfp_15min.parquet")
    E["series"] = E.asset_id.map(short)
    S["series"] = S.asset_id.map(short) + " " + S.interface
    params = pd.read_csv(C.TABLES / "b_scaling_params.csv")
    summary = {}
    all_events, all_inj, all_scores, agree_rows = [], [], [], []
    fitted_all = {}
    for kind, D, specs in (("edfa", E, EDFA_MODELS), ("sfp", S, SFP_MODELS)):
        series = {}
        frames = []
        for key, g in D.groupby("series"):
            sc, fitted = score_series(g, specs)
            if not fitted:
                continue
            fitted_all[key] = fitted
            if_score, if_thr, ifm = iso_forest(g, IF_FEATS[kind])
            sc["iforest"] = if_score
            sc["iforest_alert"] = alert_runs(if_score > if_thr) if np.isfinite(if_thr) else False
            sc["rule_alert"] = expert_rules(g, kind)
            gs = g.sort_values("ts").set_index("ts")
            sc["split"] = gs.split
            sc["state"] = gs.state
            sc["series"] = key
            frames.append(sc.reset_index())
            # scaling used by the IF, so injected copies can be re-scaled consistently
            keycols = ["asset_id"] + (["interface"] if kind == "sfp" else [])
            p = params.merge(g[keycols].drop_duplicates(), on=keycols)
            scale = {r.feature: (r.median, r.iqr if r.iqr > 0 else max(0.01 * abs(r.median), 1e-3))
                     for r in p.itertuples()}
            series[key] = (g, fitted, ifm, if_thr, scale)
        if not frames:
            continue
        SC = pd.concat(frames, ignore_index=True)
        all_scores.append(SC.assign(kind=kind))
        test = SC[(SC.split == "test") & SC.state.isin(["ok", "degraded"])]
        train = SC[SC.split == "train"]
        # agreement with the second method and with the rules
        for key, t in test.groupby("series"):
            both = t[["severity", "iforest"]].dropna()
            agree_rows.append({"kind": kind, "series": key, "test_bins": len(t),
                               "alert_bins_residual": int(t.alert.sum()),
                               "alert_bins_iforest": int(t.iforest_alert.sum()),
                               "alert_bins_rules": int(t.rule_alert.sum()),
                               "spearman_residual_vs_iforest": spearmanr(both.severity, both.iforest)[0] if len(both) > 10 else np.nan,
                               "jaccard_residual_iforest": jacc(t.alert, t.iforest_alert),
                               "jaccard_residual_rules": jacc(t.alert, t.rule_alert)})
        inj = run_injection(series, kind, rng)
        all_inj.append(inj)
        ev = events(SC, kind, D.assign(), fitted_all)
        all_events.append(ev)
        days_test = len(test) / 96
        summary[kind] = {
            "series": int(SC.series.nunique()),
            "train_bins": int(len(train)), "test_bins": int(len(test)),
            "train_alert_rate": float(train.alert.mean()) if len(train) else np.nan,
            "test_alert_rate": float(test.alert.mean()) if len(test) else np.nan,
            "events": int(len(ev)),
            "events_per_series_per_30d": float(len(ev) / max(days_test, 1e-9) * 30),
            "thresholds": {k: {n: round(m.threshold, 2) for n, m in f.items()} for k, f in fitted_all.items()
                           if k in set(SC.series)},
        }
        # plots: every EDFA, and the SFP interfaces with the highest severity
        if kind == "edfa":
            keys = sorted(SC.series.unique())
        else:
            keys = SC.groupby("series").severity.max().sort_values(ascending=False).head(4).index.tolist()
        summary[kind]["plots"] = []
        for key in keys:
            g = D[D.series == key]
            sc = SC[SC.series == key].set_index("ts")
            fname = f"d_{kind}_{key.replace(' ', '_')}.png"
            summary[kind]["plots"].append(plot_series(key, g, sc, fitted_all[key], kind, None, fname))
        log(f"  D: {kind} series={summary[kind]['series']} events={len(ev)} "
            f"test alert rate={summary[kind]['test_alert_rate']:.4f}")

    SCORES = pd.concat(all_scores, ignore_index=True)
    SCORES.drop(columns=[c for c in SCORES if c.startswith("z::")]).to_parquet(C.MODEL / "scores.parquet", index=False)
    EV = pd.concat(all_events, ignore_index=True).sort_values("peak_severity", ascending=False)
    EV.to_csv(C.MODEL / "events.csv", index=False)
    INJ = pd.concat(all_inj, ignore_index=True)
    INJ.to_csv(C.MODEL / "fault_injection.csv", index=False)
    AG = pd.DataFrame(agree_rows)
    AG.to_csv(C.MODEL / "method_agreement.csv", index=False)
    thr = [{"series": k, "model": n, "target": m.target, "drivers": ", ".join(m.used) or "(level)",
            "sigma": m.sigma, "threshold_sigma": m.threshold} for k, f in fitted_all.items() for n, m in f.items()]
    pd.DataFrame(thr).to_csv(C.MODEL / "models.csv", index=False)
    (C.MODEL / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    write_summary(summary, EV, INJ, AG)
    return summary


def jacc(a: pd.Series, b: pd.Series) -> float:
    a, b = a.fillna(False).astype(bool), b.fillna(False).astype(bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else np.nan


def write_summary(summary, EV, INJ, AG) -> None:
    """anomaly_detection.md: the Part D write-up, numbers from this run."""
    def pc(x):
        return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.1f} %"

    valid = INJ[~INJ.pre_existing_alert] if len(INJ) else INJ
    t = valid.groupby(["kind", "fault"]).agg(trials=("detected", "size"), recall_residual=("detected", "mean"),
                                             median_delay_h=("delay_h", "median"),
                                             recall_iforest=("iforest_detected", "mean")).reset_index() if len(valid) else None
    rec_res = valid.detected.mean() if len(valid) else np.nan
    rec_if = valid.iforest_detected.astype(float).mean() if len(valid) else np.nan
    e, s_ = summary.get("edfa", {}), summary.get("sfp", {})
    n_ev = len(EV)
    rule_backed = (EV.rule_overlap > 0).mean() if n_ev else np.nan

    L = ["# Anomaly detection (Part D)", "", "Authors: Ketaki and Claude (Claude Code, Anthropic).", "",
         "Generated by `run.py` from this run's data; tables in `outputs/model/`, plots `outputs/plots/d_*.png`.", "",
         "## Summary", "",
         f"Each EDFA and each SFP port gets a small set of **physics-informed residual models**: a health signal is "
         f"predicted from what legitimately drives it (pump power from pump current, laser bias from laser "
         f"temperature, Tx from bias and temperature), using a robust linear fit on the device's own first "
         f"{C.TRAIN_BINS // 96} clean days. The score is the residual in robust sigmas, smoothed over 1 h; an alert "
         f"is >= {C.ALERT_MIN_RUN} consecutive 15-min bins above the model's threshold. "
         f"On this data the method raises {e.get('events', 0)} EDFA events ({e.get('events_per_series_per_30d', 0):.1f} "
         f"per amplifier per 30 days) and {s_.get('events', 0)} SFP events ({s_.get('events_per_series_per_30d', 0):.1f} "
         f"per port per 30 days). On synthetic faults it detects {pc(rec_res)} of injected trials "
         f"(Isolation Forest, same data and threshold rule: {pc(rec_if)}). "
         f"{pc(rule_backed)} of its events coincide with an independent expert threshold rule. Persistent "
         "degradations stay in alert until they are fixed, so alert-bin rates on the test period are high for "
         "assets that are genuinely degraded; the operational rate is the number of events.", "",
         "## 1. Framing", "",
         "The faults that matter for predictive maintenance are **slow, persistent degradations** (pump and "
         "laser ageing) and **step changes** (TEC failure, connector or fibre loss), not single-sample spikes, "
         "which Part B already treats as junk. Each degradation is defined relative to the conditions that drive "
         "the signal: a pump current that is high *for its POUT and temperature*, a bias that is high *for its "
         "laser temperature*. So the problem is framed as **contextual** (residual against drivers) plus "
         "**trend / level shift** (persistence over >= 30 min, smoothed over 1 h), scored per device. Point "
         "anomalies are deliberately not targeted: a one-poll excursion is a monitoring glitch.", "",
         "## 2. Method and why", "",
         "| criterion | residual models (chosen) |",
         "|---|---|",
         "| fit to the problem | encodes the known physics (ageing = more drive for the same output), so a "
         "warm afternoon or a set-point change is not an anomaly but a pump losing efficiency is |",
         f"| data volume | a 2-6 coefficient Huber regression per signal is well-posed on {C.TRAIN_BINS // 96} days "
         f"({C.TRAIN_BINS} bins); deep or sequence models would need months of verified-normal history we do not have |",
         "| interpretability | every alert names the signal, its expected value, the measured value and the "
         "direction (e.g. 'pump power 18.6 mW, expected 26.0 mW for 66.8 mA') - the event table is the ticket |",
         "| CPU cost | fitting and scoring all series takes seconds on a laptop; scoring one new bin is a dot product |",
         "",
         "Signals with no physical driver in the data (pump temperature vs its 25 °C set-point, PIN, Rx, module "
         "temperature) are scored as deviations from their training level. Each model's sigma has an "
         "engineering floor (a quarter of the smallest change an engineer would act on: 6 % pump power, 4 % "
         "pump current, 1 °C, 1 dB PIN, 0.4 dB Tx, 0.6 dB Rx, 6 % bias) because many registers are quantised "
         "and their training spread is literally zero.", "",
         "**Training period.** The first clean `ok` days of each series (outages, collector gaps, `snmp_silent` "
         "bins and junk removed in Part B). Degradation is cumulative, so the earliest stretch is the closest "
         "to healthy, as with beginning-of-life limits; a longer window (first 40 % of the record, tried first) "
         "absorbed one pump's 28 % power loss into 'normal' and missed it.", "",
         "## 3. Threshold and expected alert rate", "",
         f"Per model: threshold = max({C.THRESHOLD_FLOOR:g} sigma, {100 * C.THRESHOLD_Q:g}th percentile of its "
         "smoothed training score); severity = score / threshold; an alert is severity > 1 for >= 2 consecutive "
         "bins. By construction this alerts on <= ~0.1 % of training bins per model, i.e. at most a few false "
         "events per device-year from noise alone if the future resembles the baseline.", ""]
    for kind, d in summary.items():
        L.append(f"- **{kind.upper()}**: {d['series']} series; alert bins {pc(d['train_alert_rate'])} of training, "
                 f"{pc(d['test_alert_rate'])} of scored test bins; {d['events']} events = "
                 f"{d['events_per_series_per_30d']:.1f} per series per 30 days.")
    L += ["", "## 4. Evaluation without labels", ""]
    if t is not None:
        L += ["**Synthetic fault injection.** Faults with known shape and size are written into copies of the "
              "data at random times where the clean series has no alert (3 placements per fault and series, "
              "3-day windows), and scored with the already-trained models.", "",
              md_table(t, floatfmt="{:.2f}"), "",
              "Detection delays match the design: a ramp is caught when it crosses its engineering floor "
              "(e.g. +5 % current over 3 days crosses 4 % after ~2.4 days); changes smaller than the floor "
              "(5 % pump-power ramp, 5 % bias ramp) are intentionally below the alerting line and are caught by "
              "the slower trend statistics in `insights.md` instead.", ""]
    if len(AG):
        L += ["**Second method (Isolation Forest on the same scaled features, same training bins and threshold "
              "rule) and expert rules (pump current > +5 % at constant POUT, slope efficiency < -10 %, pump "
              "temperature > 2 °C off 25 °C, PIN -3 dB; SFP bias > +20 %, Tx -1 dB, Rx -3 dB or < -28 dBm, "
              "module > 70 °C).**", "", md_table(AG, floatfmt="{:.2f}"), "",
              "Isolation Forest misses single-signal faults on the EDFA: a feature that was constant in "
              "training (pump temperature held by the TEC) can never be split on, and its score saturates, so "
              "a point far outside the training range scores no higher than the most extreme training point. "
              "Where the rules fire, the residual models usually fire too; the residual models additionally "
              "catch faults the rules cannot express (bias high *for its temperature*).", ""]
    L += ["**What this evaluation cannot tell us.** Injected faults have the shapes we imagined; a real fault "
          "with another signature (intermittent, multi-signal, slower than the record) is untested. Agreement "
          "between methods is not correctness - they share the same training data and features. The expert "
          "rules are our own thresholds, not the operator's. And without field labels (tickets, replacements) "
          "precision is unknown: an alert on a degrading pump may be right and still not worth a truck roll.", ""]
    if n_ev:
        top = EV.head(10).copy()
        top["start_utc"] = pd.to_datetime(top.start_utc).dt.strftime("%Y-%m-%d %H:%M")
        L += ["## 5. Top flagged periods", "",
              md_table(top[["kind", "series", "start_utc", "hours", "peak_severity", "reading", "target_at_peak",
                            "target_train_median", "models_over_threshold", "rule_overlap"]], floatfmt="{:.2f}"),
              "", "`target_at_peak` vs `target_train_median`: the driving signal at the event's peak and its "
              "baseline; `models_over_threshold`: share of the event's bins in which each model was over its "
              "threshold; `rule_overlap`: share of the event's bins also flagged by an expert rule. The `reading` "
              "column is the characterisation: which physical relation broke, and in which direction. `hours` "
              f"is the event's span (alert runs less than {C.EVENT_MERGE} apart are one event).", ""]
    plots = [p for d in summary.values() for p in d.get("plots", [])]
    L += ["## 6. Scores next to the raw sensors", ""] + [f"![{p}]({p})" for p in plots] + [""]
    (C.ROOT / "anomaly_detection.md").write_text("\n".join(L), encoding="utf-8")
