"""Geometry helpers and the pedestrian risk model."""
import math
from typing import Iterable, Sequence

EARTH_R = 6371000.0

# Base danger weight per hazard type (per unit of severity).
BASE_WEIGHT = {
    "open_drain": 4.0,
    "pothole": 3.0,
    "broken_footpath": 3.0,
    "obstruction": 3.0,
    "streetlight_issue": 2.0,
}

# Multipliers per accessibility profile.
PROFILES = {
    "default": {},
    "wheelchair": {"pothole": 2.0, "broken_footpath": 2.5, "obstruction": 2.5, "open_drain": 1.5, "streetlight_issue": 1.0},
    "elderly": {"pothole": 1.5, "broken_footpath": 2.0, "obstruction": 1.5, "open_drain": 1.5, "streetlight_issue": 1.5},
    "night": {"streetlight_issue": 3.0, "open_drain": 1.5, "pothole": 1.2},
}


def haversine_m(lat1, lng1, lat2, lng2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dl = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(a))


def route_length_m(coords: Sequence[Sequence[float]]) -> float:
    """coords are [lng, lat] pairs (GeoJSON order)."""
    return sum(haversine_m(a[1], a[0], b[1], b[0]) for a, b in zip(coords, coords[1:]))


def _to_xy(lat, lng, lat0):
    """Local equirectangular projection to metres around lat0."""
    x = math.radians(lng) * EARTH_R * math.cos(math.radians(lat0))
    y = math.radians(lat) * EARTH_R
    return x, y


def point_to_polyline_m(lat: float, lng: float, coords: Sequence[Sequence[float]]) -> float:
    """Shortest distance in metres from a point to a [lng, lat] polyline."""
    if not coords:
        return float("inf")
    px, py = _to_xy(lat, lng, lat)
    best = float("inf")
    prev = _to_xy(coords[0][1], coords[0][0], lat)
    if len(coords) == 1:
        return math.hypot(px - prev[0], py - prev[1])
    for c in coords[1:]:
        cur = _to_xy(c[1], c[0], lat)
        dx, dy = cur[0] - prev[0], cur[1] - prev[1]
        seg2 = dx * dx + dy * dy
        t = 0.0 if seg2 == 0 else max(0.0, min(1.0, ((px - prev[0]) * dx + (py - prev[1]) * dy) / seg2))
        d = math.hypot(px - (prev[0] + t * dx), py - (prev[1] + t * dy))
        best = min(best, d)
        prev = cur
    return best


def bbox(coords: Iterable[Sequence[float]], pad_m: float = 60.0):
    lngs = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    dlat = pad_m / 111_320.0
    mid = (min(lats) + max(lats)) / 2
    dlng = pad_m / (111_320.0 * max(0.1, math.cos(math.radians(mid))))
    return min(lats) - dlat, max(lats) + dlat, min(lngs) - dlng, max(lngs) + dlng


def score_route(coords, hazards, profile="default", radius_m=30.0):
    """Return (risk, safety_score 0-100, hazards_near) for a route.

    Each hazard counts once, weighted by type, severity, accessibility profile and how
    close it is to the path (linear fall-off to zero at ``radius_m``). Resolved reports
    are ignored.
    """
    mult = PROFILES.get(profile, PROFILES["default"])
    risk = 0.0
    near = []
    for h in hazards:
        if getattr(h, "status", "open") == "resolved":
            continue
        d = point_to_polyline_m(h.lat, h.lng, coords)
        if d > radius_m:
            continue
        w = BASE_WEIGHT.get(h.hazard_type, 2.0) * mult.get(h.hazard_type, 1.0) * h.severity / 2.0
        contribution = w * (1.0 - d / radius_m)
        risk += contribution
        near.append({"id": h.id, "hazard_type": h.hazard_type, "severity": h.severity,
                     "lat": h.lat, "lng": h.lng, "distance_m": round(d, 1)})
    safety = round(100.0 * math.exp(-risk / 12.0))
    near.sort(key=lambda n: n["distance_m"])
    return round(risk, 2), safety, near
