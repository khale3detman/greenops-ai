"""Synthetic test harness: a scripted stand-in for backend/db_tools.py.

No real dataset is involved. Each scenario states exactly what every tool returns,
which tools fail and how often, and the harness counts every call so tests can assert
what the agent did (and did not) investigate.
"""
from collections import Counter
from typing import Dict, List, Optional, Tuple

from backend import db_tools
from shared.schemas import MLAnomalyOutput

TS = "2020-07-01 14:00:00"
BUILDING, SITE = "B1_lab", "S1"


def hour(h: int) -> str:
    return f"2020-07-01 {h:02d}:00:00"


def make_ml(**overrides) -> MLAnomalyOutput:
    data = dict(building_id=BUILDING, site_id=SITE, sub_primaryspaceusage="Laboratory", sqm=1000.0,
                timestamp=TS, actual_kwh=150.0, expected_kwh=100.0, excess_kwh=50.0,
                deviation_percentage=50.0, severity="High")
    data.update(overrides)
    return MLAnomalyOutput(**data)


def history_rows(hours=range(13, 1, -1), kwh=100.0) -> List[dict]:
    """Hourly rows ending with the anomaly row itself (like the real tool)."""
    rows = [{"timestamp": hour(h), "actual_kwh": kwh, "expected_kwh": kwh, "excess_kwh": 0.0}
            for h in sorted(hours)]
    rows.append({"timestamp": TS, "actual_kwh": 150.0, "expected_kwh": 100.0, "excess_kwh": 50.0})
    return rows


def peer_result(target: float, peers_avg: float, count: int = 3) -> dict:
    gap = target - peers_avg
    strength = "HIGH" if count >= 2 and gap >= 25 else "MODERATE" if count >= 1 and gap >= 15 else "LOW"
    return {"site_id": SITE, "building_type": "Laboratory", "compared_buildings_count": count,
            "target_deviation_pct": target, "peers_avg_deviation_pct": peers_avg, "evidence_strength": strength}


class MockWorld:
    def __init__(
        self,
        monkeypatch,
        *,
        weather: Optional[Dict[str, Optional[float]]] = None,   # timestamp -> temperature
        peers: Optional[Dict[str, Tuple[float, float, int]]] = None,  # timestamp -> (target, avg, count)
        history: Optional[List[dict]] = None,
        profile: Optional[dict] = None,
        fail: Optional[Dict[str, int]] = None,                  # tool -> number of leading exceptions
    ):
        self.calls: Counter = Counter()
        self.args: Dict[str, list] = {}
        self.weather = weather if weather is not None else {TS: 21.0}
        self.peers = peers if peers is not None else {TS: (50.0, 5.0, 3)}
        self.history = history if history is not None else history_rows()
        self.profile = profile or {"building_id": BUILDING, "site_id": SITE,
                                   "sub_primaryspaceusage": "Laboratory", "sqm": 1000.0}
        self.fail = Counter(fail or {})
        for name in ("get_building_profile", "get_meter_history", "get_weather_context", "compare_peer_buildings"):
            monkeypatch.setattr(db_tools, name, self._wrap(name))

    def _wrap(self, name):
        def tool(*args, **kwargs):
            self.calls[name] += 1
            self.args.setdefault(name, []).append((args, kwargs))
            if self.fail[name] > 0:
                self.fail[name] -= 1
                raise RuntimeError(f"{name} unavailable")
            return getattr(self, "_" + name)(*args, **kwargs)
        return tool

    def _get_building_profile(self, building_id):
        return self.profile

    def _get_meter_history(self, building_id, timestamp, limit=12):
        rows = [r for r in self.history if r["timestamp"] <= timestamp]
        return rows[-limit:]

    def _get_weather_context(self, site_id, timestamp):
        temp = self.weather.get(timestamp)
        return {"site_id": site_id, "timestamp": timestamp, "air_temperature": temp}

    def _compare_peer_buildings(self, building_id, timestamp):
        if timestamp not in self.peers:
            return {"error": "Target reading not found for timestamp"}
        return peer_result(*self.peers[timestamp][:2], count=self.peers[timestamp][2])
