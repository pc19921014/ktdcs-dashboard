"""NP CHPP (chilled-water pump) dispatch from measured power curves.

The plant's CHPP pumps sit on a common header (measured pump ON hours show no
1:1 binding to chillers). Count follows the operator's n(flow) habit
(year 2025-08..2026-08 medians). Which units stay free: cheapest cover at
that n, no pinned IDs. Staging is ±1; a short hour adds the largest
available pump, never a 42 L/s helper then a five-pump jump.

  feasible subset S at speed hz  <=>  flow = hz * sum(maxflow_u)/50,
                                      hz in [hz_min, hz_max]
  target n = max(operator_n(predicted_flow), physics minimum)
  cost(S | n) = sum P_u(hz) + count_pen*|S| + pref_pen
  switch_pen is unused; the path is the stickiness.

P_u(hz) comes from ``np_chpp_curves.json`` (built by NP/_tmp_chpp_curves_v4.py):
  * 2-3..2-8  measured in np_chpp_dpre_history.csv (KW + VSD_01_SPD)
  * 1-1,1-2,1-4,2-1,2-2  Evaluation kW + DPRE VSD_01_SPD (train year)
  * 1-3       same pair on 2024-01..2025-08-03 (off after 2025-08-03)

The previous production model used the FreToPow curve evaluated at 42 Hz as a
constant per pump, which understated low-speed power and made every pump look
equally efficient per L/s; min-kW then stacked small pumps at the 30 Hz floor.

Fallback: if the curve file is missing, or NP_MPC_PUMP_MODEL=legacy, callers
keep the old phase-parity dispatch in np_mpc_gso.dispatch_chpp_for_flow.
"""
from __future__ import annotations

import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np

CURVES_PATH = Path(__file__).resolve().parent / "np_chpp_curves.json"

HZ_MIN_DEFAULT = 30.0
HZ_MAX_DEFAULT = 50.0
MAX_PUMPS = 8

# Operator duty order (2025-08-16..2026-08-16, merged tags), most-used first.
# Among near-identical machines the min-kW cost is a coin flip; this keeps the
# recommendation on the pumps the plant actually runs. Override with
# NP_MPC_PUMP_PREF="1-4,2-7,..." or NP_MPC_PUMP_PREF_KW=0 to disable.
PREF_DEFAULT = ["1-4", "2-7", "2-3", "2-5", "2-2", "2-1",
                "1-2", "1-1", "2-4", "2-8", "2-6", "1-3"]


def _flag(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off")


class ChppDispatch:
    """State-free curve table + a small candidate cache; the caller owns state."""

    def __init__(self, path: Path | None = None, ids: list[str] | None = None):
        p = Path(path) if path else CURVES_PATH
        payload = json.loads(p.read_text(encoding="utf-8"))
        curves = payload.get("curves", payload)
        self.hz_min = float(payload.get("hz_min", HZ_MIN_DEFAULT))
        self.hz_max = float(payload.get("hz_max", HZ_MAX_DEFAULT))
        self.curves = {u: c for u, c in curves.items() if "hz" in c and "kw" in c}
        self.maxflow = {u: float(c.get("maxflow", 0.0)) for u, c in self.curves.items()}
        not_disp = {u for u, c in self.curves.items()
                    if c.get("dispatchable") is False or c.get("src") == "rated_never_run"}
        env_extra = os.getenv("NP_MPC_PUMP_SKIP", "").strip()
        if env_extra:
            not_disp |= {t.strip() for t in env_extra.split(",") if t.strip()}
        pool = ids if ids is not None else sorted(self.curves)
        self.ids = [u for u in pool if u in self.curves and u not in not_disp]
        self.skipped = sorted(u for u in pool if u in self.curves and u in not_disp)
        # tunables (defaults from the year-long switch/count sweep)
        self.switch_pen = float(os.getenv("NP_MPC_PUMP_SWPEN", "150"))
        self.start_pen = float(os.getenv("NP_MPC_PUMP_STARTPEN", "0"))
        self.count_pen = float(os.getenv("NP_MPC_PUMP_CNTPEN", "10"))
        self.min_run = int(os.getenv("NP_MPC_PUMP_MINRUN", "3"))
        # Flow vs speed exponent. 1.0 = Q proportional to n (no static head),
        # which biases the dispatch toward many pumps at low speed. A system
        # with static head delivers less flow per Hz at low speed, so a value
        # above 1 matches the plant's own "fewer pumps, higher speed" habit.
        self.flow_alpha = float(os.getenv("NP_MPC_PUMP_ALPHA", "1.2"))
        raw_pref = os.getenv("NP_MPC_PUMP_PREF", "").strip()
        pref = [t.strip() for t in raw_pref.split(",") if t.strip()] if raw_pref else PREF_DEFAULT
        self.pref_kw = float(os.getenv("NP_MPC_PUMP_PREF_KW", "0.3"))
        self.pref_pen = {u: float(i) for i, u in enumerate(pref)}
        self.use_op_n = _flag("NP_MPC_PUMP_OPN", "1")
        self._cache: dict[int, list[tuple[float, int, frozenset, float]]] = {}
        self._kw_of_flow: dict[int, float] = {}

    # ------------------------------------------------------------------ curves
    def p_at(self, uid: str, hz: float) -> float:
        c = self.curves[uid]
        return float(np.interp(hz, c["hz"], c["kw"]))

    def _sets_for(self, flow: float) -> list[tuple[float, int, frozenset, float]]:
        key = int(round(flow))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        out: list[tuple[float, int, frozenset, float]] = []
        alpha = self.flow_alpha
        for n in range(1, min(MAX_PUMPS, len(self.ids)) + 1):
            for combo in combinations(self.ids, n):
                ksum = sum(self.maxflow[u] / 50.0 for u in combo)
                if ksum <= 0:
                    continue
                if alpha == 1.0:
                    hz = flow / ksum
                else:
                    # Q = 50*ksum*(hz/50)^alpha  ->  hz = 50*(Q/(50*ksum))^(1/alpha)
                    hz = 50.0 * (flow / (50.0 * ksum)) ** (1.0 / alpha)
                if hz > self.hz_max + 1e-9:
                    continue
                hz_run = max(float(hz), self.hz_min)
                kw = sum(self.p_at(u, hz_run) for u in combo)
                out.append((kw, n, frozenset(combo), hz_run))
        out.sort(key=lambda r: (r[0], r[1]))
        self._cache[key] = out
        return out

    # ------------------------------------------------------------------ dispatch
    def _pref_pen(self, s: frozenset) -> float:
        if self.pref_kw <= 0:
            return 0.0
        n = len(self.pref_pen)
        return self.pref_kw * sum(self.pref_pen.get(u, n) for u in s)

    def _duty_order(self) -> list[str]:
        seen: list[str] = []
        for u in sorted(self.pref_pen, key=lambda x: self.pref_pen[x]):
            if u in self.ids and u not in seen:
                seen.append(u)
        for u in self.ids:
            if u not in seen:
                seen.append(u)
        return seen

    def operator_n(self, flow: float) -> int:
        """Operator median CHPP count vs predicted CHW flow. IDs are not pinned."""
        if not self.use_op_n:
            return 0
        q = float(flow)
        if not np.isfinite(q) or q <= 0:
            return 0
        if q < 400.0:
            return 2
        if q < 800.0:
            return 3
        if q < 1100.0:
            return 4
        if q < 1500.0:
            return 5
        return 6

    def operator_cap(self, n: int) -> float:
        """Typical operator combo max-flow at count n. Not a pinned ID list.

        Year habit is one small helper + (n-1) large pumps (~566 L/s at n=2).
        """
        if n <= 0:
            return 0.0
        flows = [v for v in self.maxflow.values() if v > 0]
        large = max(flows) if flows else 524.0
        small = min(flows) if flows else 42.0
        if n == 1:
            return large
        return small + large * (n - 1)

    def _combo_cap(self, units) -> float:
        return float(sum(self.maxflow.get(u, 0.0) for u in units))

    def _size_order(self, units) -> list[str]:
        return sorted(
            units,
            key=lambda u: (-self.maxflow.get(u, 0.0), self.pref_pen.get(u, 99), u),
        )

    def _raw_hz(self, s, flow: float) -> float:
        ksum = sum(self.maxflow.get(u, 0.0) / 50.0 for u in s)
        if ksum <= 0:
            return float("inf")
        if self.flow_alpha == 1.0:
            return float(flow) / ksum
        return 50.0 * (float(flow) / (50.0 * ksum)) ** (1.0 / self.flow_alpha)

    def _hz_for(self, s, flow: float) -> float | None:
        hz = self._raw_hz(s, flow)
        if not np.isfinite(hz) or hz > self.hz_max + 1e-9:
            return None
        return float(max(hz, self.hz_min))

    def _rec(self, s, flow: float) -> dict | None:
        pick = frozenset(s)
        if not pick:
            return None
        if float(flow) <= 0:
            return {"set": pick, "kw": 0.0, "hz": 0.0, "n": len(pick)}
        hz = self._hz_for(pick, flow)
        if hz is None:
            return None
        kw = sum(self.p_at(u, hz) for u in pick)
        return {"set": pick, "kw": float(kw), "hz": float(hz), "n": len(pick)}

    def _cover(
        self,
        flow: float,
        locked_on: frozenset = frozenset(),
        locked_off: frozenset = frozenset(),
    ) -> dict | None:
        """Cheapest set at the operator count for this predicted flow."""
        cands = self._sets_for(float(flow))
        if not cands:
            return None
        ok = []
        for kw, n, s, hz in cands:
            if locked_on and not locked_on <= s:
                continue
            if s & locked_off:
                continue
            ok.append((kw, n, s, hz))
        if not ok:
            if locked_on or locked_off:
                return self._cover(flow)
            return None
        phys_n = min(n for _, n, _, _ in ok)
        want_n = max(self.operator_n(flow), phys_n)
        at = [r for r in ok if r[1] == want_n] or [r for r in ok if r[1] >= want_n]
        pool = at if at else ok
        ref = self.operator_cap(want_n)
        kw, n, s, hz = min(
            pool,
            key=lambda r: (abs(self._combo_cap(r[2]) - ref),
                           r[0] + self.count_pen * r[1] + self._pref_pen(r[2])),
        )
        return {"set": s, "kw": float(kw), "hz": float(hz), "n": int(n)}

    def _path_step(
        self,
        prev: frozenset,
        want: frozenset,
        flow: float,
        locked_on: frozenset,
        locked_off: frozenset,
    ) -> dict | None:
        """±1 toward operator count / combo flow. Short hours add the largest."""
        off = locked_off
        must = locked_on - off
        pick = frozenset(u for u in prev if u not in off) | must
        want_n = len(want) if want else self.operator_n(flow)
        ref = self.operator_cap(want_n)
        free = [u for u in self.ids if u not in pick and u not in off]
        extras = [u for u in pick if u not in want and u not in must]
        hz = None if float(flow) <= 0 else self._hz_for(pick, flow)
        raw = self._raw_hz(pick, flow) if pick and float(flow) > 0 else 0.0
        short = float(flow) > 0 and (not pick or hz is None)
        if short:
            to_add = self._size_order(free)
            for u in to_add:
                got = self._rec(pick | {u}, flow)
                if got:
                    return got
            extra = set(pick)
            for u in to_add:
                extra.add(u)
                got = self._rec(extra, flow)
                if got:
                    return got
            return self._rec(want | must, flow) or self._rec(want, flow) or self._rec(pick, flow)
        if hz is not None and len(pick) == want_n:
            return self._rec(pick, flow)
        if len(pick) < want_n and free:
            best = None
            best_key = None
            for u in free:
                got = self._rec(pick | {u}, flow)
                if not got:
                    continue
                key = (abs(self._combo_cap(got["set"]) - ref),
                       self.pref_pen.get(u, 99), u)
                if best is None or key < best_key:
                    best, best_key = got, key
            if best:
                return best
        if len(pick) > want_n or float(flow) <= 0:
            cands = extras or [u for u in pick if u not in must]
            best = None
            best_key = None
            for u in cands:
                trial = pick - {u}
                if float(flow) <= 0:
                    got = {"set": trial, "kw": 0.0, "hz": 0.0, "n": len(trial)} if trial else None
                else:
                    got = self._rec(trial, flow)
                if not got:
                    continue
                key = (abs(self._combo_cap(got["set"]) - ref),
                       -self.maxflow.get(u, 0.0), u)
                if best is None or key < best_key:
                    best, best_key = got, key
            if best:
                return best
        return self._rec(pick, flow)

    def dispatch(
        self,
        flow: float,
        prev: frozenset | list[str] | None = None,
        locked_on: frozenset | None = None,
        locked_off: frozenset | None = None,
    ) -> dict | None:
        """Operator-count cover, approached ±1 per hour from ``prev``.

        Flow is the predicted CHW flow. Staging walks one step.
        ``locked_on`` / ``locked_off`` are minimum run.
        """
        if not self.ids or not np.isfinite(flow):
            return None
        on_lock = frozenset(locked_on or ())
        off_lock = frozenset(locked_off or ())
        prev_set = frozenset(prev or ())
        if float(flow) <= 0:
            if not prev_set:
                return None
            return self._path_step(prev_set, frozenset(), 0.0, on_lock, off_lock)
        want_rec = self._cover(float(flow), on_lock, off_lock)
        if want_rec is None:
            return None
        if not prev_set:
            return want_rec
        return self._path_step(
            prev_set, want_rec["set"], float(flow), on_lock, off_lock,
        ) or want_rec

    def min_kw_for_flow(self, flow: float) -> float:
        """Pump kW at the pure min-kW set (no switch/count bias), cached.

        Used by the picker's window cost, where the pump term must depend on
        the slot's flow only (the pumps are on a common header).
        """
        key = int(round(float(flow)))
        hit = self._kw_of_flow.get(key)
        if hit is not None:
            return hit
        rec = self._cover(float(flow))
        kw = float(rec["kw"]) if rec else float("nan")
        self._kw_of_flow[key] = kw
        return kw


_ENGINE: ChppDispatch | None = None
_ENGINE_FAILED = False


def get_engine(path: Path | None = None) -> ChppDispatch | None:
    """Lazy singleton; returns None (caller falls back to legacy) on any error."""
    global _ENGINE, _ENGINE_FAILED
    if not _flag("NP_MPC_PUMP_MODEL", "v4"):
        return None
    if _ENGINE is not None or _ENGINE_FAILED:
        return _ENGINE
    try:
        _ENGINE = ChppDispatch(path)
        print(f"[CHPP] measured curves loaded: units={len(_ENGINE.ids)} "
              f"skip={_ENGINE.skipped} opn={int(_ENGINE.use_op_n)} "
              f"cntpen={_ENGINE.count_pen} minrun={_ENGINE.min_run}")
    except Exception as e:  # missing file, bad json, ...
        _ENGINE_FAILED = True
        print(f"[CHPP] measured curves unavailable ({e}); legacy phase-parity dispatch")
        _ENGINE = None
    return _ENGINE
