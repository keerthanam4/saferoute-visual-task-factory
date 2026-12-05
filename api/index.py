"""Vercel Serverless entrypoint wrapping the SafeRoute FastAPI application."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db import init_db  # noqa: E402
from app.main import app  # noqa: E402
from app.seed import seed  # noqa: E402

# Ensure SQLite schema and initial demo hazards exist on cold start even if
# serverless ASGI lifespan hooks are skipped.
init_db()
seed()

__all__ = ["app"]
