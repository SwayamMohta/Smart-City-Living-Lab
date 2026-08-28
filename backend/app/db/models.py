"""
SQLAlchemy ORM Database Models
"""

import uuid
from datetime import datetime
from sqlalchemy import Column, String, Integer, DateTime, Text, JSON
from backend.app.db.database import Base


class AnalysisResult(Base):
    """Stores visual quality assessment records."""
    __tablename__ = "analysis_results"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    original_filename = Column(String(255), nullable=False)
    image_url = Column(String(512), nullable=False)
    heatmap_url = Column(String(512), nullable=True)
    quality_score = Column(Integer, nullable=False)
    quality_label = Column(String(50), nullable=False) # ACCEPTABLE, DEGRADED, DEFECTIVE
    issues = Column(JSON, nullable=False) # List of issue dicts [{"type": ..., "severity": ..., "confidence": ...}]
    metrics = Column(JSON, nullable=False) # Dictionary of extracted CV stats
    width = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
