"""Walking route candidates from OSRM, with an offline approximate fallback."""
from __future__ import annotations

import math
from typing import List

import httpx

from . import config
from .geo import haversine_m, route_length_m

WALK_SPEED_MPS = 1.35


def _osrm(points: List[tuple], alternatives: bool) -> List[dict]:
    """points are (lat, lng). Returns list of {coords:[[lng,lat]..], distance_m, duration_s}."""
    path = ";".join(f"{lng},{lat}" for lat, lng in points)
    url = f"{config.OSRM_URL}/route/v1/{config.OSRM_PROFILE}/{path}"
    params = {"overview": "full", "geometries": "geojson", "alternatives": "3" if alternatives else "false", "steps": "false"}
    r = httpx.get(url, params=params, timeout=config.OSRM_TIMEOUT)
    r.raise_for_status()
    data = r.json()
    if data.get("code") != "Ok":
        raise RuntimeError(data.get("message", "OSRM error"))
    out = []
    for rt in data["routes"]:
        coords = rt["geometry"]["coordinates"]
        dist = rt.get("distance") or route_length_m(coords)
        # OSRM's foot duration is reliable only on a foot profile; recompute from distance for consistency.
        out.append({"coords": coords, "distance_m": dist, "duration_s": dist / WALK_SPEED_MPS})
    return out


def _detour_point(start, end, side: int, frac: float = 0.18):
    """A waypoint offset perpendicular to the straight line, used to force alternative paths."""
    mlat, mlng = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
    dlat, dlng = end[0] - start[0], end[1] - start[1]
    # perpendicular in lat/lng space, scaled for longitude compression
    k = math.cos(math.radians(mlat))
    plat, plng = -dlng * k, dlat / max(k, 1e-6)
    norm = math.hypot(plat, plng) or 1.0
    return mlat + side * frac * plat / norm * math.hypot(dlat, dlng * k), mlng + side * frac * plng / norm * math.hypot(dlat, dlng * k)


def _dedupe(routes: List[dict]) -> List[dict]:
    uniq: List[dict] = []
    for r in routes:
        if any(abs(r["distance_m"] - u["distance_m"]) < 15 and abs(len(r["coords"]) - len(u["coords"])) < 3 for u in uniq):
            continue
        uniq.append(r)
    return uniq


def _fallback(start, end) -> List[dict]:
    """Approximate straight / curved paths when no router is reachable."""
    routes = []
    for side in (0, 1, -1):
        pts = [start] if side == 0 else [start, _detour_point(start, end, side, 0.12), end]
        if side == 0:
            pts = [start, end]
        coords = []
        # sample each leg for smoother polylines
        for a, b in zip(pts, pts[1:]):
            for i in range(0, 11):
                t = i / 10
                coords.append([a[1] + (b[1] - a[1]) * t, a[0] + (b[0] - a[0]) * t])
        dist = route_length_m(coords)
        routes.append({"coords": coords, "distance_m": dist, "duration_s": dist / WALK_SPEED_MPS})
    return routes


def get_candidates(start: tuple, end: tuple) -> dict:
    """Returns {"routes": [...], "approximate": bool, "note": str|None}."""
    if haversine_m(start[0], start[1], end[0], end[1]) < 20:
        raise ValueError("Start and destination are too close together")
    try:
        routes = _osrm([start, end], alternatives=True)
        if len(routes) < 3:
            for side in (1, -1):
                try:
                    routes += _osrm([start, _detour_point(start, end, side), end], alternatives=False)
                except Exception:
                    continue
        routes = _dedupe(routes)[:4]
        return {"routes": routes, "approximate": False, "note": None}
    except Exception as exc:
        return {
            "routes": _fallback(start, end),
            "approximate": True,
            "note": f"Walking router unreachable ({type(exc).__name__}); showing approximate straight-line options. "
                    f"Set OSRM_URL to a reachable OSRM server for real street routes.",
        }
