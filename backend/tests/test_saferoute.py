import io
import os
import tempfile

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["UPLOAD_DIR"] = f"{_tmp}/uploads"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from app import detector, geo, routing  # noqa: E402
from app.main import app  # noqa: E402


def road_image(pothole=True, size=(640, 480)):
    rng = np.random.default_rng(1)
    base = (rng.normal(135, 6, (size[1], size[0], 3))).clip(0, 255).astype("uint8")
    img = Image.fromarray(base)
    if pothole:
        d = ImageDraw.Draw(img)
        d.ellipse([240, 260, 400, 360], fill=(25, 25, 25))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# ------------------------------------------------------------ geo / scoring
def test_point_to_polyline_distance():
    line = [[78.0, 17.0], [78.001, 17.0]]  # ~106 m east-west
    assert geo.point_to_polyline_m(17.0, 78.0005, line) < 1
    d = geo.point_to_polyline_m(17.0003, 78.0005, line)  # ~33 m north
    assert 30 < d < 36


class H:
    def __init__(self, i, lat, lng, t="pothole", sev=2, status="open"):
        self.id, self.lat, self.lng, self.hazard_type, self.severity, self.status = i, lat, lng, t, sev, status


def test_score_prefers_clean_route_and_ignores_resolved():
    route = [[78.0, 17.0], [78.001, 17.0]]
    on_path = [H(1, 17.0, 78.0005)]
    far = [H(2, 17.01, 78.0005)]
    resolved = [H(3, 17.0, 78.0005, status="resolved")]
    r1, s1, near1 = geo.score_route(route, on_path)
    r2, s2, _ = geo.score_route(route, far)
    r3, _, _ = geo.score_route(route, resolved)
    assert r1 > 0 and len(near1) == 1 and s1 < 100
    assert r2 == 0 and s2 == 100
    assert r3 == 0


def test_wheelchair_profile_penalises_broken_footpath_more():
    route = [[78.0, 17.0], [78.001, 17.0]]
    hz = [H(1, 17.0, 78.0005, "broken_footpath", 3)]
    d, _, _ = geo.score_route(route, hz, "default")
    w, _, _ = geo.score_route(route, hz, "wheelchair")
    assert w > d


# ------------------------------------------------------------ detector
def test_detector_finds_dark_pothole_blob():
    res = detector.detect(road_image(pothole=True))
    assert res["detections"], res
    assert res["detections"][0]["label"] == "pothole"


def test_detector_clean_road_needs_review():
    res = detector.detect(road_image(pothole=False))
    assert res["needs_review"] is True


# ------------------------------------------------------------ API
def test_seed_and_reports(client):
    r = client.get("/api/reports")
    assert r.status_code == 200 and len(r.json()) >= 30


def test_upload_report_auto_classifies(client):
    files = {"image": ("road.jpg", road_image(), "image/jpeg")}
    r = client.post("/api/reports", data={"lat": 17.45, "lng": 78.38}, files=files)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["report"]["hazard_type"] == "pothole"
    assert body["report"]["image_url"].startswith("/uploads/")
    assert client.get(body["report"]["image_url"]).status_code == 200


def test_report_validation(client):
    assert client.post("/api/reports", data={"lat": 17.45, "lng": 78.38}).status_code == 422
    assert client.post("/api/reports", data={"lat": 17.45, "lng": 78.38, "hazard_type": "alien"}).status_code == 422
    bad = {"image": ("x.jpg", b"not an image", "image/jpeg")}
    assert client.post("/api/reports", data={"lat": 1, "lng": 1, "hazard_type": "pothole"}, files=bad).status_code == 400
    assert client.post("/api/reports", data={"lat": 999, "lng": 1, "hazard_type": "pothole"}).status_code == 422


def test_manual_report_and_status_update(client):
    r = client.post("/api/reports", data={"lat": 17.4, "lng": 78.3, "hazard_type": "open_drain", "severity": 3})
    assert r.status_code == 201
    rid = r.json()["report"]["id"]
    u = client.patch(f"/api/reports/{rid}", json={"status": "resolved"})
    assert u.status_code == 200 and u.json()["status"] == "resolved"
    assert client.patch(f"/api/reports/{rid}", json={"status": "nope"}).status_code == 422
    assert client.patch("/api/reports/999999", json={"status": "open"}).status_code == 404


def test_route_picks_safer_alternative(client, monkeypatch):
    start, end = (17.0, 78.0), (17.0, 78.01)
    direct = [[78.0 + i * 0.001, 17.0] for i in range(11)]
    detour = [[78.0, 17.0]] + [[78.0 + i * 0.001, 17.003] for i in range(11)] + [[78.01, 17.0]]

    def fake(s, e):
        return {"routes": [
            {"coords": direct, "distance_m": geo.route_length_m(direct), "duration_s": geo.route_length_m(direct) / 1.35},
            {"coords": detour, "distance_m": geo.route_length_m(detour), "duration_s": geo.route_length_m(detour) / 1.35},
        ], "approximate": False, "note": None}

    monkeypatch.setattr(routing, "get_candidates", fake)
    for lat, lng in [(17.0, 78.004), (17.00005, 78.005), (17.0, 78.006)]:
        client.post("/api/reports", data={"lat": lat, "lng": lng, "hazard_type": "open_drain", "severity": 3})
    res = client.post("/api/route", json={"start": {"lat": 17.0, "lng": 78.0}, "end": {"lat": 17.0, "lng": 78.01}}).json()
    best = res["routes"][0]
    assert best["recommended"] and best["hazard_count"] == 0
    assert res["summary"]["hazards_avoided"] >= 3
    assert res["summary"]["extra_minutes"] > 0


def test_route_fallback_when_router_down(client, monkeypatch):
    monkeypatch.setattr(routing.config, "OSRM_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(routing.config, "OSRM_TIMEOUT", 1)
    res = client.post("/api/route", json={"start": {"lat": 17.44, "lng": 78.37}, "end": {"lat": 17.45, "lng": 78.39}})
    assert res.status_code == 200
    j = res.json()
    assert j["approximate"] is True and len(j["routes"]) >= 2


def test_route_rejects_bad_input(client):
    same = {"start": {"lat": 17.0, "lng": 78.0}, "end": {"lat": 17.0, "lng": 78.0}}
    assert client.post("/api/route", json=same).status_code == 422
    bad = {"start": {"lat": 17.0, "lng": 78.0}, "end": {"lat": 17.1, "lng": 78.1}, "profile": "x"}
    assert client.post("/api/route", json=bad).status_code == 422


def test_dashboard_and_heatmap(client):
    d = client.get("/api/dashboard").json()
    assert d["total"] > 0 and d["by_type"] and isinstance(d["hotspots"], list)
    assert d["hotspots"] == sorted(d["hotspots"], key=lambda h: -h["priority_score"])
    hm = client.get("/api/heatmap").json()
    assert hm and all(len(p) == 3 and 0 <= p[2] <= 1 for p in hm)
