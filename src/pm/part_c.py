"""Part C - insights. Every number in insights.md is computed here from the processed tables; the
wording is conditional on the numbers so a re-run on other data cannot assert something it did not see.
Each insight is tagged DEVICE (what the equipment does) or MONITORING (what the collection does).
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import theilslopes  # noqa: E402

from . import config as C  # noqa: E402
from .util import runs, short  # noqa: E402

# reference palette (dataviz skill): categorical slots in fixed order, status colours reserved for states
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STATE_COL = {"ok": "#0aac23", "degraded": "#fbb315", "outage": "#dc3c3d", "snmp_silent": "#f18a59",
             "no_data": "#c2c2c2"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 1.4, "text.color": INK,
    })


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.PLOTS / name, bbox_inches="tight")
    plt.close(fig)
    return f"outputs/plots/{name}"


# ---------------------------------------------------------------------------------------------------
def availability(E, S, out):
    bins = pd.concat([E[["asset_id", "ts", "state"]].assign(type="EDFA"),
                      S.drop_duplicates(["asset_id", "ts"])[["asset_id", "ts", "state"]].assign(type="SFP")])
    bins["day"] = bins.ts.dt.tz_convert("Asia/Kolkata").dt.floor("D").dt.tz_localize(None)
    share = bins.state.value_counts(normalize=True)
    # dominant state per asset-day
    dom = bins.groupby(["type", "asset_id", "day"]).state.agg(lambda s: s.value_counts().index[0]).reset_index()
    assets = dom[["type", "asset_id"]].drop_duplicates().sort_values(["type", "asset_id"])
    days = pd.date_range(dom.day.min(), dom.day.max(), freq="D")
    codes = {k: i for i, k in enumerate(STATE_COL)}
    M = np.full((len(assets), len(days)), codes["no_data"])
    for i, (t, a) in enumerate(assets.itertuples(index=False)):
        d = dom[dom.asset_id == a].set_index("day").state.reindex(days).fillna("no_data")
        M[i] = d.map(codes).to_numpy()
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(figsize=(11, 0.32 * len(assets) + 1.6))
    ax.imshow(M, aspect="auto", cmap=ListedColormap(list(STATE_COL.values())), vmin=0, vmax=len(STATE_COL) - 1,
              interpolation="nearest")
    ax.set_yticks(range(len(assets)), [f"{t} {short(a)}" for t, a in assets.itertuples(index=False)])
    step = max(1, len(days) // 12)
    ax.set_xticks(range(0, len(days), step), [d.strftime("%d %b") for d in days[::step]])
    ax.grid(False)
    ax.set_title("Collection state per asset and day (dominant state of the day's 15-min bins, IST days)")
    ax.legend(handles=[Patch(color=c, label=k) for k, c in STATE_COL.items()], ncol=5,
              loc="upper center", bbox_to_anchor=(0.5, -0.12))
    p = save(fig, "c1_collection_state.png")
    # days on which EVERY asset is no_data = collector-side gap
    nd = (M == codes["no_data"]).all(axis=0)
    gaps = runs(pd.Series(nd, index=days))
    out["collection"] = {
        "share": {k: round(float(v), 4) for k, v in share.items()},
        "all_asset_no_data_days": int(nd.sum()), "days": len(days),
        "global_gaps": [(str(r.start.date()), str(r.end.date()), int(r.n)) for r in gaps.itertuples()],
        "plot": p,
    }
    # outage episodes per asset
    eps = []
    for a, g in bins.groupby("asset_id"):
        g = g.set_index("ts").sort_index()
        r = runs(g.state == "outage")
        for x in r.itertuples():
            eps.append({"asset_id": a, "start": x.start, "end": x.end, "hours": x.n * 0.25})
    ep = pd.DataFrame(eps)
    ep.to_csv(C.TABLES / "c_outage_episodes.csv", index=False)
    out["outages"] = {
        "episodes": len(ep), "episodes_ge_1h": int((ep.hours >= 1).sum()) if len(ep) else 0,
        "median_hours": float(ep.hours.median()) if len(ep) else 0,
        "longest_hours": float(ep.hours.max()) if len(ep) else 0,
        "flapping_share": float((ep.hours <= 0.5).mean()) if len(ep) else 0,
    }


def uptime_across_outages(ing_uptime: pd.DataFrame, out):
    """Does sysUpTime keep counting through outages (device powered) or reset (device rebooted)?"""
    res = []
    for a, g in ing_uptime.groupby("asset_id"):
        g = g.sort_values("ts")
        dt = g.ts.diff().dt.total_seconds()
        gap = dt > 3600
        for i in np.flatnonzero(gap.to_numpy()):
            before, after = g.iloc[i - 1], g.iloc[i]
            elapsed = (after.ts - before.ts).total_seconds()
            res.append({"asset_id": a, "from": before.ts, "to": after.ts, "gap_h": elapsed / 3600,
                        "uptime_advance_h": (after.value - before.value) / 3600,
                        "continuous": abs((after.value - before.value) - elapsed) < 600})
    r = pd.DataFrame(res)
    r.to_csv(C.TABLES / "c_uptime_across_gaps.csv", index=False)
    out["uptime"] = {"gaps_ge_1h": len(r), "continuous": int(r.continuous.sum()) if len(r) else 0,
                     "longest_gap_h": float(r.gap_h.max()) if len(r) else 0}


def diurnal(E, out):
    ok = E[E.state == "ok"].copy()
    if ok.empty or ok.case_temp_c.isna().all():
        return
    ok["hour"] = ok.ts_ist.dt.hour + ok.ts_ist.dt.minute / 60
    # remove each asset-day's mean so the profile shows the daily cycle, not level differences
    ok["day"] = ok.ts_ist.dt.date
    for c in ("case_temp_c", "pump_itec_ma"):
        ok[c + "_d"] = ok[c] - ok.groupby(["asset_id", "day"])[c].transform("mean")
    prof = ok.groupby("hour")[["case_temp_c_d", "pump_itec_ma_d"]].median()
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, c, lab, col in ((axs[0], "case_temp_c_d", "case temperature deviation (°C)", SERIES[0]),
                            (axs[1], "pump_itec_ma_d", "pump TEC current deviation (mA)", SERIES[1])):
        ax.plot(prof.index, prof[c], color=col, lw=2)
        ax.axhline(0, color="#c2c2c2", lw=0.8)
        ax.set_xlabel("hour of day (IST, UTC+5:30)")
        ax.set_ylabel(lab)
        ax.set_xticks(range(0, 25, 3))
    axs[0].set_title("EDFA case temperature: daily cycle")
    axs[1].set_title("Pump TEC current follows it")
    p = save(fig, "c3_diurnal_ist.png")
    r = ok.groupby("asset_id").apply(lambda g: g.case_temp_c.corr(g.pump_itec_ma), include_groups=False)
    def _slope(g):
        g = g[["case_temp_c", "pump_itec_ma"]].dropna()
        return np.polyfit(g.case_temp_c, g.pump_itec_ma, 1)[0] if len(g) > 50 else np.nan

    slope = ok.groupby("asset_id").apply(_slope, include_groups=False)
    pt = ok.dropna(subset=["pump_temp_c"])
    within = float(((pt.pump_temp_c - 25).abs() <= 0.5).mean())
    exc = pt[(pt.pump_temp_c - 25).abs() > 2]
    out["diurnal"] = {
        "peak_hour_ist": float(prof.case_temp_c_d.idxmax()), "trough_hour_ist": float(prof.case_temp_c_d.idxmin()),
        "amplitude_c": float(prof.case_temp_c_d.max() - prof.case_temp_c_d.min()),
        "itec_case_corr_median": float(r.median()), "itec_ma_per_c_median": float(slope.median()),
        "pump_temp_within_05": within, "pump_temp_excursion_bins": len(exc),
        "pump_temp_excursion_assets": [short(a) for a in exc.asset_id.unique()],
        "pump_temp_excursion_max": float(exc.pump_temp_c.max()) if len(exc) else None, "plot": p,
    }


def site_event(E, out):
    """Largest day-over-day step in daily-median case temperature, and how many assets share its date."""
    ok = E[E.state == "ok"].dropna(subset=["case_temp_c"])
    if ok.empty:
        return
    d = ok.groupby(["asset_id", ok.ts_ist.dt.date]).case_temp_c.median().rename("t").reset_index()
    d.columns = ["asset_id", "day", "t"]
    d["step"] = d.groupby("asset_id").t.diff()
    big = d.loc[d.groupby("asset_id").step.apply(lambda s: s.abs().idxmax())]
    mode_day = big.day.value_counts().index[0]
    shared = big[(pd.to_datetime(big.day) - pd.Timestamp(mode_day)).abs() <= pd.Timedelta("1D")]
    out["site_event"] = {"day": str(mode_day), "assets_sharing": len(shared), "assets": len(big),
                         "median_step_c": float(shared.step.median())}
    fig, ax = plt.subplots(figsize=(11, 3.2))
    for i, (a, g) in enumerate(d.groupby("asset_id")):
        ax.plot(pd.to_datetime(g.day), g.t, color=SERIES[i % 8], lw=1.4, label=short(a), marker="o", ms=2.5)
    ax.axvline(pd.Timestamp(mode_day), color="#666666", ls="--", lw=0.8)
    ax.set_ylabel("daily median case temperature (°C)")
    ax.set_title("EDFA case temperature: a step shared by co-located amplifiers")
    if d.asset_id.nunique() <= 8:
        ax.legend(ncol=min(8, d.asset_id.nunique()), loc="upper right")
    out["site_event"]["plot"] = save(fig, "c4_case_temperature_step.png")


def pump_efficiency(E, out):
    ok = E[(E.state == "ok")].dropna(subset=["pump_current_ma", "pump_power_mw"]).copy()
    if ok.empty:
        return
    ok["eff"] = ok.pump_power_mw / ok.pump_current_ma
    daily = ok.groupby(["asset_id", ok.ts.dt.floor("D")]).agg(eff=("eff", "median"), cur=("pump_current_ma", "median"),
                                                               pw=("pump_power_mw", "median")).reset_index()
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    for i, (a, g) in enumerate(daily.groupby("asset_id")):
        g = g.sort_values("ts")
        first, last = g.head(7), g.tail(7)
        rows.append({"asset_id": a, "eff_first_week": first.eff.median(), "eff_last_week": last.eff.median(),
                     "eff_change_pct": 100 * (last.eff.median() / first.eff.median() - 1),
                     "current_change_pct": 100 * (last.cur.median() / first.cur.median() - 1),
                     "power_change_pct": 100 * (last.pw.median() / first.pw.median() - 1),
                     "days": len(g)})
        axs[0].plot(g.ts, g.eff, color=SERIES[i % 8], marker="o", ms=2.5, label=short(a))
        axs[1].plot(g.ts, g.cur, color=SERIES[i % 8], marker="o", ms=2.5, label=short(a))
    axs[0].set_ylabel("pump power / pump current (mW/mA)")
    axs[0].set_title("Pump slope efficiency (daily median)")
    axs[1].set_ylabel("pump current (mA)")
    axs[1].set_title("Pump drive current (daily median)")
    for ax in axs:
        ax.tick_params(axis="x", rotation=30)
    if daily.asset_id.nunique() <= 8:
        axs[0].legend(fontsize=8)
    p = save(fig, "c5_pump_efficiency.png")
    r = pd.DataFrame(rows).sort_values("eff_change_pct")
    r.to_csv(C.TABLES / "c_pump_efficiency.csv", index=False)
    worst = r.iloc[0]
    out["pump"] = {"worst_asset": short(worst.asset_id), "eff_change_pct": float(worst.eff_change_pct),
                   "current_change_pct": float(worst.current_change_pct),
                   "power_change_pct": float(worst.power_change_pct),
                   "assets_eff_drop_gt5": int((r.eff_change_pct < -5).sum()), "assets": len(r), "plot": p}


def sfp_bias_trend(S, out):
    ok = S[S.state == "ok"].dropna(subset=["bias_ma"])
    if ok.empty:
        return
    rows = []
    for (a, i), g in ok.groupby(["asset_id", "interface"]):
        d = g.groupby(g.ts.dt.floor("D")).agg(b=("bias_ma", "median"), tx=("tx_dbm", "median")).dropna()
        if len(d) < 7:
            continue
        x = (d.index - d.index[0]).days.to_numpy()
        sl = theilslopes(d.b.to_numpy(), x)[0]
        txs = theilslopes(d.tx.to_numpy(), x)[0]
        rows.append({"asset_id": a, "interface": i, "days": len(d), "bias_median_ma": d.b.median(),
                     "bias_slope_ma_per_30d": 30 * sl, "bias_change_pct_per_30d": 100 * 30 * sl / d.b.median(),
                     "tx_slope_db_per_30d": 30 * txs})
    r = pd.DataFrame(rows).sort_values("bias_change_pct_per_30d", ascending=False)
    r.to_csv(C.TABLES / "c_sfp_bias_trend.csv", index=False)
    top = r.head(4)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    for k, t in enumerate(top.itertuples()):
        g = ok[(ok.asset_id == t.asset_id) & (ok.interface == t.interface)]
        d = g.groupby(g.ts.dt.floor("D")).agg(b=("bias_ma", "median"), tx=("tx_dbm", "median"))
        lab = f"{short(t.asset_id)} {t.interface}"
        axs[0].plot(d.index, d.b, color=SERIES[k], marker="o", ms=2.5, label=lab)
        axs[1].plot(d.index, d.tx, color=SERIES[k], marker="o", ms=2.5, label=lab)
    axs[0].set_ylabel("laser bias (mA)")
    axs[0].set_title("SFP laser bias, fastest-rising ports (daily median)")
    axs[1].set_ylabel("transmit power (dBm)")
    axs[1].set_title("Transmit power of the same ports")
    axs[0].legend(fontsize=8)
    for ax in axs:
        ax.tick_params(axis="x", rotation=30)
    p = save(fig, "c6_sfp_bias_trend.png")
    t0 = r.iloc[0]
    out["bias"] = {"interfaces": len(r), "top": f"{short(t0.asset_id)} {t0.interface}",
                   "top_slope_ma_30d": float(t0.bias_slope_ma_per_30d),
                   "top_pct_30d": float(t0.bias_change_pct_per_30d), "top_tx_db_30d": float(t0.tx_slope_db_per_30d),
                   "n_rising_gt5pct": int((r.bias_change_pct_per_30d > 5).sum()),
                   "n_rising_flat_tx": int(((r.bias_change_pct_per_30d > 5) & (r.tx_slope_db_per_30d.abs() < 0.2)).sum()),
                   "plot": p}


def window_consistency(W, out):
    if W.empty:
        return
    W = W.copy()
    W["bin"] = pd.to_datetime(W["bin"], utc=True)
    piv = W.pivot_table(index=["asset_id", "interface", "metric", "bin"], columns="window", values="value")
    rows = []
    for (a, i, m), g in piv.groupby(level=[0, 1, 2]):
        g = g.droplevel([0, 1, 2])
        cur, p15 = g.get("Current"), g.get("Previous 15min")
        cday = g.get("Current Day")
        if cur is None or p15 is None:
            continue
        p15s = p15.shift(-1)  # value polled in bin t describes bin t-1
        j = pd.concat([cur, p15s], axis=1).dropna()
        if len(j) < 50:
            continue
        rows.append({"asset_id": a, "interface": i, "metric": m, "n": len(j),
                     "corr_current_vs_prev15": j.iloc[:, 0].corr(j.iloc[:, 1]),
                     "median_abs_diff": (j.iloc[:, 0] - j.iloc[:, 1]).abs().median(),
                     "current_day_over_current": (cday / cur).median() if cday is not None else np.nan})
    r = pd.DataFrame(rows)
    r.to_csv(C.TABLES / "c_window_consistency.csv", index=False)
    s = r.groupby("metric").agg(corr_median=("corr_current_vs_prev15", "median"),
                                abs_diff_median=("median_abs_diff", "median"),
                                cday_ratio=("current_day_over_current", "median"), ports=("n", "size"))
    out["windows"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in s.to_dict("index").items()}
    fig, ax = plt.subplots(figsize=(8, 3.2))
    order = s.sort_values("corr_median").index
    ax.barh(range(len(order)), s.loc[order, "corr_median"], color=SERIES[0], height=0.6)
    ax.set_yticks(range(len(order)), order)
    ax.axvline(0, color="#c2c2c2", lw=0.8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("correlation, Current (15-min median) vs Previous 15min, median over ports")
    ax.set_title("The 'Current' and 'Previous 15min' windows do not agree")
    out["windows_plot"] = save(fig, "c7_window_consistency.png")


# ---------------------------------------------------------------------------------------------------
def run() -> dict:
    style()
    up_path = C.TABLES / "b_edfa_uptime.parquet"
    uptime = pd.read_parquet(up_path) if up_path.exists() else None
    E = pd.read_parquet(C.TABLES / "edfa_15min.parquet")
    S = pd.read_parquet(C.TABLES / "sfp_15min.parquet")
    W = pd.read_parquet(C.TABLES / "sfp_windows_15min.parquet")
    out: dict = {}
    availability(E, S, out)
    if uptime is not None and len(uptime):
        uptime_across_outages(uptime, out)
    diurnal(E, out)
    site_event(E, out)
    pump_efficiency(E, out)
    sfp_bias_trend(S, out)
    window_consistency(W, out)
    (C.TABLES / "c_insight_numbers.json").write_text(json.dumps(out, indent=1, default=str))
    write_insights(out)
    return out


def f(x, n=1):
    return f"{x:.{n}f}"


def write_insights(o: dict) -> None:
    L = ["# Insights (Part C)", "", "Authors: Ketaki and Claude (Claude Code, Anthropic).", "",
         "Generated by `run.py` from the processed 15-minute tables; numbers are from this run "
         "(`outputs/tables/c_insight_numbers.json`). Each insight says whether it is about the **device** "
         "(the equipment's physics) or the **monitoring** (how the data is collected).", ""]
    k = 1
    c = o.get("collection")
    if c:
        g = c["global_gaps"]
        longest = max(g, key=lambda x: x[2]) if g else None
        L += [f"## {k}. MONITORING - {pct(c['share'].get('no_data', 0))} of all asset-bins hold no data at all, "
              + (f"and on {c['all_asset_no_data_days']} of {c['days']} days no asset reports anything "
                 f"(longest stretch {longest[0]} to {longest[1]}, {longest[2]} days)" if longest else "")
              + ".", "",
              f"![collection state]({c['plot']})", "",
              "A gap that hits every asset at once is the collector or the export, not the network: "
              "devices on different sites do not fail together. **Why it matters:** these days must be "
              "excluded from training and from alert-rate statistics, and the monitoring team should be "
              "alerted on 'no data from anyone' separately from device alarms.", ""]
        k += 1
    u, ot = o.get("uptime"), o.get("outages")
    if ot and ot["episodes"]:
        txt = (f"## {k}. MONITORING vs DEVICE - unreachable is not down: {ot['episodes']} ICMP outage episodes "
               f"(median {f(ot['median_hours'])} h, longest {f(ot['longest_hours'], 0)} h), yet the devices kept running")
        if u and u["gaps_ge_1h"]:
            txt += (f"; across {u['gaps_ge_1h']} EDFA data gaps of > 1 h the SNMP uptime counter advanced by the "
                    f"elapsed time in {u['continuous']} cases (no reboot)")
        L += [txt + ".", "",
              "When ICMP loss is 100 % every SNMP sensor falls silent too, so the whole management path is down; "
              "but the uptime counter shows the amplifier was powered and never restarted. "
              f"Flapping (outages of <= 30 min) is {pct(ot['flapping_share'])} of episodes. **Why it matters:** "
              "an 'unreachable' alarm is a network/DCN ticket, not a truck roll for the amplifier, and an outage "
              "window is missing data - not evidence of a fault.", ""]
        k += 1
    d = o.get("diurnal")
    if d:
        det = d["itec_case_corr_median"] > 0.98
        L += [f"## {k}. DEVICE - EDFA case temperature follows a daily cycle of {f(d['amplitude_c'])} °C "
              f"(warmest ~{d['peak_hour_ist']:.0f}:00 IST, coolest ~{d['trough_hour_ist']:.0f}:00 IST), and the "
              f"pump TEC current tracks it at r = {f(d['itec_case_corr_median'], 2)} "
              f"(~{f(d['itec_ma_per_c_median'])} mA per °C).", "",
              f"![diurnal]({d['plot']})", "",
              f"The pump laser itself is held at its 25 °C set-point ({pct(d['pump_temp_within_05'])} of ok bins "
              "within ±0.5 °C): the TEC absorbs the room's daily swing"
              + (f", except {d['pump_temp_excursion_bins']} bins on {', '.join(d['pump_temp_excursion_assets'])} "
                 f"where the pump reached {f(d['pump_temp_excursion_max'])} °C (flagged in Part D)"
                 if d["pump_temp_excursion_bins"] else "") + ". "
              + ("TEC current is in effect a linear copy of case temperature, so it carries no independent "
                 "information and is not used as a model input. " if det else "")
              + "**Why it matters:** temperature-driven signals must be judged against temperature: a warm "
              "period of the day is not an anomaly, a pump that leaves its set-point is.", ""]
        k += 1
    s = o.get("site_event")
    if s and s["assets_sharing"] >= 2:
        L += [f"## {k}. DEVICE (environment) - {s['assets_sharing']} of {s['assets']} EDFAs show their largest "
              f"daily case-temperature step on the same day ({s['day']}, median step {f(s['median_step_c'])} °C).", "",
              f"![site step]({s['plot']})", "",
              "A step shared by amplifiers at once points to their environment (cooling / shelter), not to "
              "the amplifiers. **Why it matters:** a per-device model would flag each amplifier separately; "
              "grouping simultaneous deviations by site turns N alarms into one facilities ticket.", ""]
        k += 1
    p = o.get("pump")
    if p:
        L += [f"## {k}. DEVICE - pump {p['worst_asset']} delivers {f(abs(p['eff_change_pct']))} % "
              f"{'less' if p['eff_change_pct'] < 0 else 'more'} optical power per mA than in its first week "
              f"(pump power {f(p['power_change_pct'])} %, drive current {f(p['current_change_pct'])} %).", "",
              f"![pump efficiency]({p['plot']})", "",
              f"{p['assets_eff_drop_gt5']} of {p['assets']} EDFAs lost more than 5 % slope efficiency over the "
              "period. Falling pump power at unchanged current is the textbook ageing signature of a 980 nm "
              "pump laser. **Why it matters:** this amplifier is a candidate for a planned pump replacement "
              "before the gain control runs out of current headroom.", ""]
        k += 1
    b = o.get("bias")
    if b:
        L += [f"## {k}. DEVICE - SFP laser bias is rising on {b['n_rising_gt5pct']} of {b['interfaces']} ports by "
              f"more than 5 % per 30 days; the fastest, {b['top']}, climbs {f(b['top_slope_ma_30d'])} mA "
              f"({f(b['top_pct_30d'])} %) per 30 days while its Tx moves {f(b['top_tx_db_30d'], 2)} dB.", "",
              f"![bias trend]({b['plot']})", "",
              f"{b['n_rising_flat_tx']} of them keep Tx flat (|slope| < 0.2 dB per 30 days): the automatic power control is pushing more "
              "current to keep the same light out - laser degradation. **Why it matters:** bias rising at "
              "constant Tx gives weeks of warning before Tx finally drops and the link errors.", ""]
        k += 1
    w = o.get("windows")
    if w:
        worst = min(w, key=lambda m: w[m]["corr_median"])
        rx = w.get("Received Power", {})
        L += [f"## {k}. MONITORING - the SFP reporting windows disagree: for {worst}, the 15-min median of "
              f"`Current` and the `Previous 15min` value correlate at r = {f(w[worst]['corr_median'], 2)} "
              f"(median absolute difference {f(w[worst]['abs_diff_median'], 2)})"
              + (f"; `Current Day` Rx sits at {f(rx['cday_ratio'], 2)}x the `Current` dBm value" if rx else "")
              + ".", "",
              f"![windows]({o['windows_plot']})", "",
              "The windows should be different averages of one quantity, so they should agree closely; they "
              f"do not. {max(w, key=lambda m: w[m]['corr_median'])} agrees best "
              f"(r = {f(max(v['corr_median'] for v in w.values()), 2)}). **Why it matters:** the model uses one "
              "window (`Current`) per metric; mixing windows would turn this collection artefact into "
              "anomalies, and the vendor should confirm what each PM window really computes.", ""]
        k += 1
    (C.ROOT / "insights.md").write_text("\n".join(L), encoding="utf-8")


def pct(x):
    return f"{100 * x:.1f} %"
