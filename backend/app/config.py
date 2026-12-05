"""Runtime configuration, all overridable through environment variables."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent
IS_VERCEL = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))
if IS_VERCEL:
    import shutil
    import tempfile

    _tmp_root = Path(tempfile.gettempdir())
else:
    _tmp_root = None

# SQLite by default so the project runs with zero setup.
# On Vercel's read-only serverless filesystem, default writable state to the OS temp dir (/tmp on Linux).
# For PostgreSQL/PostGIS use e.g. postgresql+psycopg2://saferoute:saferoute@localhost:5432/saferoute
_default_db = f"sqlite:///{_tmp_root / 'saferoute.db'}" if _tmp_root else f"sqlite:///{BASE_DIR / 'saferoute.db'}"
DATABASE_URL = os.getenv("DATABASE_URL", _default_db)

_default_upload = (_tmp_root / "saferoute_uploads") if _tmp_root else (BASE_DIR / "uploads")
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", _default_upload))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DATASETS_DIR = Path(os.getenv("DATASETS_DIR", PROJECT_ROOT / "datasets"))
_src_evidence = PROJECT_ROOT / "evidence"
if _tmp_root and not os.getenv("EVIDENCE_DIR"):
    _tmp_evidence = _tmp_root / "saferoute_evidence"
    for _sub in ("runs", "comparisons", "vqa_runs", "reports"):
        (_tmp_evidence / _sub).mkdir(parents=True, exist_ok=True)
        _src_sub = _src_evidence / _sub
        if _src_sub.exists() and not any((_tmp_evidence / _sub).iterdir()):
            shutil.copytree(_src_sub, _tmp_evidence / _sub, dirs_exist_ok=True)
    EVIDENCE_DIR = _tmp_evidence
else:
    EVIDENCE_DIR = Path(os.getenv("EVIDENCE_DIR", _src_evidence))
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
