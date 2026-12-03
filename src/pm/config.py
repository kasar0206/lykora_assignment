"""Paths and every tunable constant in one place, so each decision has a single home."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "cache"
OUT_DIR = ROOT / "outputs"
TABLES = OUT_DIR / "tables"
PLOTS = OUT_DIR / "plots"
MODEL = OUT_DIR / "model"

MAPPING_NAME = "Sensor_mapping_edfa_sfp.json"

# ---- Part A -------------------------------------------------------------------------------------
ALIGN = "1min"            # polling cycle: readings of one asset are snapped to the minute they fall in

# ---- Part B -------------------------------------------------------------------------------------
BIN = "15min"             # analysis interval (see preprocessing_log.md, decision B1)
BIN_MIN_READINGS = 3      # a bin value needs >= 3 good readings (of ~15 possible) or it is NaN
SPIKE_K = 8.0             # a reading > K robust sigmas from its bin median is a spike
IST_OFFSET = "5h30min"    # device day windows roll over at 18:30 UTC = 00:00 IST

# ICMP loss is a percentage over 3 probes: only these levels are physically possible
ICMP_LOSS_LEVELS = (0.0, 100 / 3, 200 / 3, 100.0)
ICMP_LEVEL_TOL = 0.5

# Physically plausible ranges. Outside = junk (sensor glitch / sentinel), set to NaN.
# Sources: SFF-8472 DDM ranges, ITU-T G.957 S/L-4.x budgets, 980 nm pump datasheets, TEC set-point 25 C.
PHYS_RANGE = {
    # SFP (metric name after the window prefix)
    "Laser Bias": (0.5, 150.0),          # mA; 0 = laser off / sentinel
    "Laser Temperature": (-10.0, 90.0),  # C, module case temperature
    "Laser Voltage": (3.0, 3.6),         # V, 3.3 V +-9 %; 0 = sentinel
    "Transmit Power": (-15.0, 8.0),      # dBm
    "Received Power": (-40.0, 3.0),      # dBm
    "ICMP response time": (0.0, 5.0),    # s
    # EDFA
    "EDFA Case Temperature": (-10.0, 85.0),
    "Pump1 Temperature": (10.0, 45.0),   # TEC-controlled around 25 C
    "Pump1 Current": (5.0, 1500.0),      # mA; a lit pump with POUT at set-point is far above 5 mA (1 mA = sentinel)
    "Pump1 Power": (5.0, 1500.0),        # mW; same reasoning
    "Pump1 Itec": (-3000.0, 3000.0),     # mA, TEC drive current (signed)
    "Output Power (POUT)": (-10.0, 30.0),  # dBm
    "Input Power (PIN)": (-40.0, 20.0),    # dBm
}

# Which SFP reporting window feeds the features (preprocessing_log.md, decision B10)
SFP_WINDOW = "Current"

# ---- Part D -------------------------------------------------------------------------------------
TRAIN_BINS = 96 * 4       # baseline = first 4 days of each series' clean `ok` bins (beginning of record)
TRAIN_MIN_BINS = 96 * 3   # a series needs >= 3 clean days to get a model
SCORE_SMOOTH = 4          # rolling median over 4 bins (1 h) before thresholding
ALERT_MIN_RUN = 2         # an alert needs >= 2 consecutive bins over threshold (30 min)
EVENT_MERGE = "24h"       # alert runs on one series closer than this are one event (one ticket)
THRESHOLD_Q = 0.999       # threshold = 99.9th pct of smoothed training scores ...
THRESHOLD_FLOOR = 4.0     # ... but never below 4 robust sigmas
RANDOM_SEED = 7
