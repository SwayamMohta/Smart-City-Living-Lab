"""
REST API Routes for Image Analysis and Historical Inspection
"""

import os
import uuid
import cv2
import numpy as np
from datetime import datetime
from typing import List, Optional
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.config import UPLOADS_DIR, HEATMAPS_DIR, ALLOWED_MIME_TYPES, MAX_FILE_SIZE_BYTES
from backend.app.db.database import get_db
from backend.app.db.models import AnalysisResult
from backend.app.schemas.analysis import AnalysisResponseSchema, HealthResponseSchema
from backend.app.cv.pipeline import ImageQualityPipeline

router = APIRouter()
pipeline = ImageQualityPipeline()


@router.post("/analyze", response_model=AnalysisResponseSchema, status_code=status.HTTP_201_CREATED)
async def analyze_image(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload and evaluate visual quality of a single image.
    Performs feature extraction, ML/heuristic quality scoring, issue detection, and spatial heatmap generation.
    """
    # 1. Validation: Mime Type & File Contents
    if file.content_type and file.content_type.lower() not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file.content_type}'. Allowed: JPEG, PNG, WEBP, BMP."
        )

    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File size exceeds maximum allowed limit of {MAX_FILE_SIZE_BYTES // (1024*1024)} MB."
        )

    # Decode bytes to OpenCV numpy BGR array
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_bgr is None or img_bgr.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is corrupted or unreadable as a valid image."
        )

    h, w = img_bgr.shape[:2]
    analysis_id = str(uuid.uuid4())

    # Save original image
    ext = Path(file.filename).suffix or ".jpg"
    orig_filename = f"{analysis_id}_orig{ext}"
    orig_path = UPLOADS_DIR / orig_filename
    with open(orig_path, "wb") as f:
        f.write(contents)

    # 2. Execute Image Quality CV & ML Pipeline
    try:
        pipeline_output, heatmap_bgr = pipeline.process_image(img_bgr)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error executing computer vision pipeline: {str(e)}"
        )

    # Save heatmap overlay image
    heatmap_filename = f"{analysis_id}_heatmap.jpg"
    heatmap_path = HEATMAPS_DIR / heatmap_filename
    cv2.imwrite(str(heatmap_path), heatmap_bgr)

    # 3. DB Persistence
    image_url = f"/api/v1/files/uploads/{orig_filename}"
    heatmap_url = f"/api/v1/files/heatmaps/{heatmap_filename}"

    record = AnalysisResult(
        id=analysis_id,
        original_filename=file.filename or "uploaded_image.jpg",
        image_url=image_url,
        heatmap_url=heatmap_url,
        quality_score=pipeline_output["quality_score"],
        quality_label=pipeline_output["quality_label"],
        issues=pipeline_output["issues"],
        metrics=pipeline_output["metrics"],
        width=w,
        height=h,
        created_at=datetime.utcnow()
    )

    db.add(record)
    db.commit()
    db.refresh(record)

    return record


@router.get("/analyses", response_model=List[AnalysisResponseSchema])
def list_analyses(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    label: Optional[str] = Query(None, description="Filter by quality label (ACCEPTABLE, DEGRADED, DEFECTIVE)"),
    db: Session = Depends(get_db)
):
    """Retrieve historical analysis records with optional pagination and filtering."""
    query = db.query(AnalysisResult)
    if label:
        query = query.filter(AnalysisResult.quality_label == label.upper())

    records = query.order_by(AnalysisResult.created_at.desc()).offset(skip).limit(limit).all()
    return records


@router.get("/analyses/{analysis_id}", response_model=AnalysisResponseSchema)
def get_analysis(
    analysis_id: str,
    db: Session = Depends(get_db)
):
    """Retrieve details for a specific analysis record by ID."""
    record = db.query(AnalysisResult).filter(AnalysisResult.id == analysis_id).first()
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis record with ID '{analysis_id}' not found."
        )
    return record


@router.get("/health", response_model=HealthResponseSchema)
def health_check(db: Session = Depends(get_db)):
    """Expose service status, DB connectivity check, and ML model loading state."""
    db_status = "healthy"
    try:
        db.execute("SELECT 1")
    except Exception as e:
        db_status = f"unhealthy: {str(e)}"

    ml_loaded = pipeline.classifier.model_bundle is not None

    return {
        "status": "online" if db_status == "healthy" else "degraded",
        "database": db_status,
        "ml_model_loaded": ml_loaded,
        "version": "1.0.0"
    }
