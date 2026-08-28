"""
Pydantic Schemas for Request & Response Validation
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
from pydantic import BaseModel, Field


class IssueSchema(BaseModel):
    type: str = Field(..., description="Issue type, e.g., blur, noise, underexposure")
    severity: str = Field(..., description="Severity level: low, medium, high")
    confidence: float = Field(..., description="Calibrated confidence score between 0.0 and 1.0")


class AnalysisResponseSchema(BaseModel):
    id: str
    original_filename: str
    quality_score: int = Field(..., ge=0, le=100, description="Overall image quality score 0-100")
    quality_label: str = Field(..., description="Quality status: ACCEPTABLE, DEGRADED, DEFECTIVE")
    issues: List[IssueSchema]
    metrics: Dict[str, Any]
    width: int
    height: int
    image_url: str
    heatmap_url: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class BatchAnalysisResponseSchema(BaseModel):
    total_processed: int
    summary: Dict[str, int]
    results: List[AnalysisResponseSchema]


class HealthResponseSchema(BaseModel):
    status: str
    database: str
    ml_model_loaded: bool
    version: str
