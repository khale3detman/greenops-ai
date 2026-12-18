"""Deterministic quality checks for collected investigation evidence."""
from typing import Any, Dict
from . import config

def validate_evidence(evidence: Dict[str, Any]) -> Dict[str, Any]:
    missing = []
    warnings = []
    retryable = []

    profile = evidence.get("get_building_profile")
    if not isinstance(profile, dict) or profile.get("error"):
        missing.append("building_profile")
        if isinstance(profile, dict) and profile.get("tool_error"):
            retryable.append("get_building_profile")

    history = evidence.get("get_meter_history")
    if not isinstance(history, list) or not history:
        missing.append("meter_history")
        if isinstance(history, dict) and history.get("tool_error"):
            retryable.append("get_meter_history")

    weather = evidence.get("get_weather_context")
    if not isinstance(weather, dict) or weather.get("air_temperature") is None:
        missing.append("weather")
        if isinstance(weather, dict) and weather.get("tool_error"):
            retryable.append("get_weather_context")

    peers = evidence.get("compare_peer_buildings")
    peer_count = peers.get("compared_buildings_count", 0) if isinstance(peers, dict) else 0
    peer_strength = peers.get("evidence_strength", "LOW") if isinstance(peers, dict) else "LOW"
    if (not isinstance(peers, dict) or peers.get("error") or
        peer_count < config.MIN_RELIABLE_PEERS or
        peer_strength not in ("MODERATE", "HIGH") or
        peers.get("peers_avg_deviation_pct") is None):
        missing.append("peers")
        if isinstance(peers, dict) and peers.get("tool_error"):
            retryable.append("compare_peer_buildings")

    completeness = "HIGH" if not missing else ("MODERATE" if len(missing) == 1 else "LOW")
    reliability = "LOW" if retryable else ("MODERATE" if missing else "HIGH")

    consistency = "CONSISTENT"
    if isinstance(weather, dict) and weather.get("air_temperature") is not None and isinstance(peers, dict) and peer_count >= config.MIN_RELIABLE_PEERS:
        temp = float(weather["air_temperature"])
        gap = peers.get("target_deviation_pct", 0) - peers.get("peers_avg_deviation_pct", 0)
        extreme = temp >= config.EXTREME_HEAT_C or temp <= config.EXTREME_COLD_C
        if extreme and gap > config.PEER_TOLERANCE_PCT:
            consistency = "MIXED_SIGNALS"
            warnings.append("Extreme weather and a large peer gap point to different possible interpretations.")

    can_classify = "weather" not in missing and "peers" not in missing and consistency == "CONSISTENT"
    if "meter_history" in missing:
        warnings.append("Historical meter readings are unavailable; temporal change could not be assessed.")
    if missing:
        warnings.append("One or more evidence sources are incomplete.")

    return {
        "completeness": completeness,
        "reliability": reliability,
        "consistency": consistency,
        "missing_evidence": sorted(set(missing)),
        "validation_warnings": warnings,
        "can_classify": can_classify,
        "retryable_tools": sorted(set(retryable)),
    }
