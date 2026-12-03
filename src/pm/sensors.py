"""Sensor-name parsing and the sensor taxonomy (telemetry / config / status / network / junk)."""
from __future__ import annotations

import re

import pandas as pd

# <card>-<shelf>-<slot>-<port>[ <window>]: <metric>   e.g. "STM4-1-4-3 Previous 15min: Laser Bias"
SFP_RE = re.compile(
    r"^(?P<card>[A-Za-z]+\d*)-(?P<shelf>\d+)-(?P<slot>\d+)-(?P<port>\d+)"
    r"(?: (?P<window>Current Day|Current|Previous 15min|Previous Day))?: (?P<metric>.+)$"
)
WINDOWS = ["Current", "Previous 15min", "Current Day", "Previous Day"]
OPTICAL = ["Laser Bias", "Laser Temperature", "Laser Voltage", "Transmit Power", "Received Power"]

NETWORK = {"ICMP loss", "ICMP ping", "ICMP response time", "SNMP agent availability", "Uptime (network)"}
STATUS = {"Operational Status", "Present Status", "Valid Status", "Interval Valid"}
CONFIG = {"Interface Number", "Timestamp", "EDFA Address", "EDFA Index",
          "Input Power Threshold (PIN)", "Output Power Threshold (PIN)"}

UNITS = {
    "Laser Bias": "mA", "Laser Temperature": "°C", "Laser Voltage": "V", "Transmit Power": "dBm",
    "Received Power": "dBm", "EDFA Case Temperature": "°C", "Pump1 Temperature": "°C",
    "Pump2 Temperature": "°C", "Pump1 Current": "mA", "Pump2 Current": "mA", "Pump1 Power": "mW",
    "Pump2 Power": "mW", "Pump1 Itec": "mA", "Pump2 Itec": "mA", "Output Power (POUT)": "dBm",
    "Input Power (PIN)": "dBm", "ICMP loss": "%", "ICMP response time": "s",
    "Uptime (network)": "s", "Uptime (hardware)": "s",
}


def parse_sfp(name: str) -> dict:
    """Split an SFP sensor name. Asset-level sensors (ICMP, Valid Status) get empty interface fields."""
    m = SFP_RE.match(name) if isinstance(name, str) else None
    if not m:
        return {"card": None, "shelf": None, "slot": None, "port": None, "interface": None,
                "window": None, "metric": name}
    d = m.groupdict()
    d["interface"] = f"{d['card']}-{d['shelf']}-{d['slot']}-{d['port']}"
    for k in ("shelf", "slot", "port"):
        d[k] = int(d[k])
    return d


def metric_of(name: str) -> str:
    """The physical quantity a sensor measures, independent of interface and window."""
    return parse_sfp(name)["metric"]


def generic_key(name: str, asset_type: str) -> str:
    """Inventory key: EDFA names are already generic; SFP names lose the interface."""
    if asset_type == "edfa" or not isinstance(name, str):
        return name
    d = parse_sfp(name)
    if d["interface"] is None:
        return name
    return f"{d['window']}: {d['metric']}" if d["window"] else f"<port>: {d['metric']}"


def classify(key: str, stats: pd.Series, single_pump: bool = False) -> tuple[str, str]:
    """(class, reason) for one sensor from its name and observed values.

    Rules are name-first (what the sensor is), then value-based demotion to junk (what it does):
    a telemetry sensor whose every reading is 0, or a Pump2 sensor on a single-pump amplifier,
    carries no information about the device.
    """
    metric = key.split(": ")[-1] if ": " in key else key
    if key.startswith("UNMAPPED"):
        return "junk", "id not in the sensor mapping: unknown quantity and unit"
    if metric == "Timestamp":
        if stats["max"] == 0:
            return "junk", "always 0 (the Current window has no interval start)"
        return "config", "epoch start of the reporting window (metadata, not a measurement)"
    if metric == "Uptime (hardware)" and stats["max"] == 0:
        return "junk", "always 0"
    if key.startswith("Pump2") and single_pump:
        return "junk", "single-pump amplifier: Pump2 Itec is always 0 and the other Pump2 values are noise around 0"
    if metric in NETWORK:
        return "network", "reachability / management-plane"
    if metric in STATUS:
        return "status", "enumerated state flag"
    if metric in CONFIG:
        return "config", "identity, index or alarm threshold set by the operator"
    if stats.get("nunique", 2) <= 1 and stats["max"] == 0:
        return "junk", "always 0"
    return "telemetry", "physical measurement"
