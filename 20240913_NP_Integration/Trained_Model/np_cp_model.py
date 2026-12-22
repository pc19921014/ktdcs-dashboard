"""NP condenser-pump power from the pump's own frequency.

    P(kW) = (Hz / 50)^3 * rated_kW

Ratings are the median of kW / (Hz/50)^3 on hourly samples from
2026-01-01 through 2026-11-02 where Hz > 25 and kW > 5. Apply the
formula to each 3-minute sample and then average. Cubing the hourly
mean frequency understates a pump that starts and stops inside the hour.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RATED_PATH = Path(__file__).resolve().parent / "np_cp_rated.json"


def load_rated() -> dict[str, float]:
    raw = json.loads(RATED_PATH.read_text(encoding="utf-8"))["rated_kw"]
    return {str(k): float(v) for k, v in raw.items()}


def cp_power_kw(hz, rated_kw: float) -> np.ndarray:
    h = np.asarray(hz, dtype=float)
    p = float(rated_kw) * np.clip(h, 0.0, None) ** 3 / 50.0 ** 3
    return np.where(np.isfinite(h) & (h > 1.0), p, 0.0)
