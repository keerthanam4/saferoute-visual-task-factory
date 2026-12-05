"""Database setup and the Report model (SQLAlchemy 2.x)."""
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, Index, Integer, String, create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

from .config import DATABASE_URL

is_sqlite = DATABASE_URL.startswith("sqlite")
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if is_sqlite else {},
    pool_pre_ping=not is_sqlite,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class Report(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, index=True)
    lat = Column(Float, nullable=False)
    lng = Column(Float, nullable=False)
    hazard_type = Column(String(32), nullable=False, index=True)
    severity = Column(Integer, nullable=False, default=1)  # 1 low .. 3 high
    confidence = Column(Float, nullable=True)  # detector confidence 0..1, null for manual
    source = Column(String(16), nullable=False, default="manual")  # yolo | heuristic | manual | seed
    model_name = Column(String(64), nullable=True)
    model_version = Column(String(32), nullable=True)
    review_status = Column(String(24), nullable=False, default="manual")  # manual | verified | needs_review
    ai_detected = Column(Integer, nullable=False, default=0)  # 0/1 flag separating AI vs manual origin
    status = Column(String(16), nullable=False, default="open", index=True)
    description = Column(String(500), nullable=True)
    image_path = Column(String(255), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    __table_args__ = (Index("ix_reports_lat_lng", "lat", "lng"),)

    def to_dict(self):
        return {
            "id": self.id,
            "lat": self.lat,
            "lng": self.lng,
            "hazard_type": self.hazard_type,
            "severity": self.severity,
            "confidence": self.confidence,
            "source": self.source,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "review_status": self.review_status,
            "ai_detected": bool(self.ai_detected),
            "status": self.status,
            "description": self.description,
            "image_url": f"/uploads/{self.image_path}" if self.image_path else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


def init_db():
    if not is_sqlite:
        # PostGIS is available in the bundled docker-compose; enabling it is best-effort.
        try:
            with engine.begin() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
        except Exception:
            pass
    Base.metadata.create_all(bind=engine)
    # Lightweight additive migration for existing SQLite databases created before upgrade.
    if is_sqlite:
        with engine.begin() as conn:
            cols = {row[1] for row in conn.execute(text("PRAGMA table_info(reports)")).fetchall()}
            migrations = {
                "model_name": "ALTER TABLE reports ADD COLUMN model_name VARCHAR(64)",
                "model_version": "ALTER TABLE reports ADD COLUMN model_version VARCHAR(32)",
                "review_status": "ALTER TABLE reports ADD COLUMN review_status VARCHAR(24) NOT NULL DEFAULT 'manual'",
                "ai_detected": "ALTER TABLE reports ADD COLUMN ai_detected INTEGER NOT NULL DEFAULT 0",
            }
            for col_name, ddl in migrations.items():
                if col_name not in cols:
                    conn.execute(text(ddl))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
