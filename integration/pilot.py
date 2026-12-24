"""Translate kinglet-training calibration into OpenDive's existing settings object."""
from dataclasses import replace
import json
import math


def use_pilot_thresholds(settings, path):
    with open(path, encoding="utf-8") as handle:
        row = json.load(handle)["options"][str(settings.options)]
    theta = float(row["theta"][str(settings.gate)])
    tau = float(row["tau"][str(settings.gate)][settings.eagerness])
    floor = float(row["floor"])
    if not all(math.isfinite(v) for v in (theta, tau, floor)):
        raise ValueError("Need finite fitted thresholds. Check dev size and calibration results.")
    return replace(settings, theta=theta, tau=tau, floor=floor)
