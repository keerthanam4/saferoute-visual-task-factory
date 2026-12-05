"""Runtime configuration, all overridable through environment variables."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent

# SQLite by default so the project runs with zero setup.
# For PostgreSQL/PostGIS use e.g. postgresql+psycopg2://saferoute:saferoute@localhost:5432/saferoute
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'saferoute.db'}")

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", BASE_DIR / "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DATASETS_DIR = Path(os.getenv("DATASETS_DIR", PROJECT_ROOT / "datasets"))
EVIDENCE_DIR = Path(os.getenv("EVIDENCE_DIR", PROJECT_ROOT / "evidence"))
DEFAULT_DATASET_ID = os.getenv("DEFAULT_DATASET_ID", "sample_road_hazards")

# Optional YOLO weights trained on road-damage classes (pothole, broken_footpath, ...).
YOLO_WEIGHTS = os.getenv("YOLO_WEIGHTS", "")

# Walking router. The public openstreetmap.de foot instance is labelled "driving" in its URL
# (a quirk of that server). For a self-hosted OSRM foot profile set OSRM_PROFILE=foot.
OSRM_URL = os.getenv("OSRM_URL", "https://routing.openstreetmap.de/routed-foot")
OSRM_PROFILE = os.getenv("OSRM_PROFILE", "driving")
OSRM_TIMEOUT = float(os.getenv("OSRM_TIMEOUT", "8"))

# Only hazards within this many metres of a route affect its risk score.
HAZARD_RADIUS_M = float(os.getenv("HAZARD_RADIUS_M", "30"))

# Demo map centre (lat, lng) used by the frontend and seed data.
DEFAULT_CENTER = (
    float(os.getenv("DEFAULT_LAT", "17.4435")),
    float(os.getenv("DEFAULT_LNG", "78.3772")),
)

HAZARD_TYPES = ["pothole", "broken_footpath", "open_drain", "streetlight_issue", "obstruction"]

STATUSES = ["open", "in_review", "resolved"]
