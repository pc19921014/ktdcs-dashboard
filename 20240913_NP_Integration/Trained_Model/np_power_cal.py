"""Causal per-chiller residual calibration for NP power grids.

scale[uid] multiplies p(q, tci). Updated from meter/model using only hours
strictly before the next pick. Cleaning dates reset to 1.0. Too few samples
-> 1.0. Clip keeps a broken meter from flipping the picker.

Online: call MPCPicker.update_meter_feedback after the hour's meters exist.
If nobody calls it, scale stays 1.0 (the grid itself must still be honest).
Persist with save/load so a restart does not forget the last EWMA.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLEAN_PATH = HERE / "np_clean_dates.json"
DEFAULT_STATE = HERE / "np_power_cal_state.json"

ALPHA = float(os.getenv("NP_POWER_CAL_ALPHA", "0.05"))
MIN_N = int(os.getenv("NP_POWER_CAL_MIN_N", "24"))
CLIP_LO = float(os.getenv("NP_POWER_CAL_CLIP_LO", "0.85"))
CLIP_HI = float(os.getenv("NP_POWER_CAL_CLIP_HI", "1.15"))
UNIT_CLIP = {
    # 2026-07 meter/model ~= 1.27 across all observed load bands.
    "2-2": (CLIP_LO, float(os.getenv("NP_POWER_CAL_2_2_CLIP_HI", "1.35"))),
}
ON_P = float(os.getenv("NP_POWER_CAL_ON_P", "80"))
ON_Q = float(os.getenv("NP_POWER_CAL_ON_Q", "200"))


def load_clean_dates(path: Path | None = None) -> dict[str, list[np.datetime64]]:
    p = path or CLEAN_PATH
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, list[np.datetime64]] = {}
    for uid, days in (raw.get("dates") or {}).items():
        out[str(uid)] = [np.datetime64(str(d)[:10]) for d in days]
    return out


class PowerCalibrator:
    """One EWMA of meter/model per unit, reset on a clean date."""

    def __init__(self, alpha: float = ALPHA, min_n: int = MIN_N,
                 clip: tuple[float, float] = (CLIP_LO, CLIP_HI)):
        self.alpha = float(alpha)
        self.min_n = int(min_n)
        self.clip = (float(clip[0]), float(clip[1]))
        self.clean = load_clean_dates()
        self.ewma: dict[str, float] = {}
        self.n: dict[str, int] = {}
        self.last_reset: dict[str, np.datetime64] = {}
        self.last_update: dict[str, np.datetime64] = {}

    def scale(self, uid: str) -> float:
        if self.n.get(uid, 0) < self.min_n:
            return 1.0
        s = self.ewma.get(uid, 1.0)
        if not np.isfinite(s):
            return 1.0
        return float(np.clip(s, *UNIT_CLIP.get(uid, self.clip)))

    def _maybe_reset(self, uid: str, ts) -> None:
        t = np.datetime64(np.datetime64(ts, "s"), "D")
        cuts = self.clean.get(uid) or []
        last = self.last_reset.get(uid, np.datetime64("1970-01-01"))
        hit = [c for c in cuts if last < c <= t]
        if not hit:
            return
        self.ewma[uid] = 1.0
        self.n[uid] = 0
        self.last_reset[uid] = max(hit)

    def update(self, uid: str, ts, p_meter: float, p_model: float) -> float:
        """Consume one past hour. Returns the scale that will apply NEXT hour."""
        t = np.datetime64(ts, "s")
        if uid in self.last_update and t <= self.last_update[uid]:
            return self.scale(uid)
        self._maybe_reset(uid, ts)
        if not (np.isfinite(p_meter) and np.isfinite(p_model)):
            return self.scale(uid)
        if p_meter < ON_P or p_model <= 1.0:
            return self.scale(uid)
        r = float(p_meter / p_model)
        if not np.isfinite(r) or r <= 0:
            return self.scale(uid)
        bounds = UNIT_CLIP.get(uid, self.clip)
        r = float(np.clip(r, *bounds))
        n = self.n.get(uid, 0) + 1
        prev = self.ewma.get(uid, 1.0)
        val = r if n == 1 else (self.alpha * r + (1.0 - self.alpha) * prev)
        self.ewma[uid] = float(np.clip(val, *bounds))
        self.n[uid] = n
        self.last_update[uid] = t
        return self.scale(uid)

    def snapshot(self) -> dict:
        return {
            "alpha": self.alpha,
            "min_n": self.min_n,
            "clip": list(self.clip),
            "units": {
                u: {
                    "ewma": round(float(self.ewma.get(u, 1.0)), 4),
                    "n": int(self.n.get(u, 0)),
                    "scale": round(self.scale(u), 4),
                    "last_reset": str(self.last_reset.get(u, ""))[:10],
                    "last_update": str(self.last_update.get(u, ""))[:19],
                }
                for u in sorted(set(self.ewma) | set(self.n))
            },
        }

    def save(self, path: Path | None = None) -> Path:
        dest = Path(path) if path else Path(
            os.getenv("NP_POWER_CAL_STATE", str(DEFAULT_STATE)))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.snapshot(), indent=2), encoding="utf-8")
        return dest

    def load(self, path: Path | None = None) -> bool:
        src = Path(path) if path else Path(
            os.getenv("NP_POWER_CAL_STATE", str(DEFAULT_STATE)))
        if not src.is_file():
            return False
        raw = json.loads(src.read_text(encoding="utf-8"))
        self.alpha = float(raw.get("alpha", self.alpha))
        self.min_n = int(raw.get("min_n", self.min_n))
        cl = raw.get("clip") or list(self.clip)
        self.clip = (float(cl[0]), float(cl[1]))
        for uid, row in (raw.get("units") or {}).items():
            self.ewma[uid] = float(row.get("ewma", 1.0))
            self.n[uid] = int(row.get("n", 0))
            rs = str(row.get("last_reset") or "").strip()
            if rs and rs not in ("NaT", "None"):
                try:
                    self.last_reset[uid] = np.datetime64(rs[:10])
                except Exception:
                    pass
            lu = str(row.get("last_update") or "").strip()
            if lu and lu not in ("NaT", "None"):
                try:
                    self.last_update[uid] = np.datetime64(lu[:19])
                except Exception:
                    pass
        return True
