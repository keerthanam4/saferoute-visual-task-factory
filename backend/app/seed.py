"""Synthetic demo reports so the map, heatmap and dashboard are not empty.

All data is fabricated for demonstration (source="seed") and can be removed with
``python -m app.seed --reset``.
"""
import argparse
import random
from datetime import datetime, timedelta, timezone

from . import config
from .db import Report, SessionLocal, init_db

CLUSTERS = [
    # (dlat, dlng, spread_m, types) offsets from the demo centre
    (0.004, 0.003, 120, ["pothole", "broken_footpath"]),
    (-0.003, 0.005, 90, ["open_drain", "obstruction"]),
    (0.001, -0.006, 150, ["streetlight_issue", "pothole"]),
    (-0.006, -0.002, 110, ["broken_footpath", "open_drain"]),
]


def seed(n_per_cluster: int = 9, reset: bool = False):
    init_db()
    db = SessionLocal()
    try:
        if reset:
            db.query(Report).filter(Report.source == "seed").delete()
            db.commit()
            return 0
        if db.query(Report).filter(Report.source == "seed").count():
            return 0
        rnd = random.Random(7)
        lat0, lng0 = config.DEFAULT_CENTER
        count = 0
        for dlat, dlng, spread, types in CLUSTERS:
            for _ in range(n_per_cluster):
                jl = rnd.uniform(-1, 1) * spread / 111_320
                jg = rnd.uniform(-1, 1) * spread / 111_320
                db.add(Report(
                    lat=lat0 + dlat + jl, lng=lng0 + dlng + jg,
                    hazard_type=rnd.choice(types), severity=rnd.choice([1, 2, 2, 3]),
                    confidence=round(rnd.uniform(0.6, 0.95), 2), source="seed",
                    status=rnd.choice(["open", "open", "open", "in_review", "resolved"]),
                    description="Demo report (synthetic)",
                    created_at=datetime.now(timezone.utc) - timedelta(days=rnd.randint(0, 40)),
                ))
                count += 1
        db.commit()
        return count
    finally:
        db.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="delete seeded demo reports")
    args = ap.parse_args()
    print("seeded" if not args.reset else "removed", seed(reset=args.reset))
