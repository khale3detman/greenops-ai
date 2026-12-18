"""LangChain tool wrappers around backend/db_tools.py.
These only forward calls to the existing functions: no SQL and no logic lives here.
"""
from typing import Any, Dict, List
from langchain_core.tools import tool
from backend import db_tools

@tool
def get_building_profile(building_id: str) -> Dict[str, Any]:
    """Get building metadata: site, space type, area (sqm)."""
    return db_tools.get_building_profile(building_id)

@tool
def get_meter_history(building_id: str, timestamp: str, limit: int = 12) -> List[Dict[str, Any]]:
    """Get recent hourly actual/expected kWh readings up to and including the anomaly time."""
    return db_tools.get_meter_history(building_id, timestamp, limit=limit)

@tool
def get_weather_context(site_id: str, timestamp: str) -> Dict[str, Any]:
    """Get the outdoor air temperature at the site at the anomaly time."""
    return db_tools.get_weather_context(site_id, timestamp)

@tool
def compare_peer_buildings(building_id: str, timestamp: str) -> Dict[str, Any]:
    """Compare the building's deviation with same-site, same-type peer buildings."""
    return db_tools.compare_peer_buildings(building_id, timestamp)

ALL_TOOLS = [get_building_profile, get_meter_history, get_weather_context, compare_peer_buildings]
