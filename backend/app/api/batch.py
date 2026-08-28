"""
Batch Image Analysis API Route (Bonus Feature)
"""

import uuid
import cv2
import numpy as np
from datetime import datetime
from typing import List
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.config import UPLOADS_DIR, HEATMAPS_DIR, ALLOWED_MIME_TYPES, MAX_FILE_SIZE_BYTES
from backend.app.db.database import get_db
from backend.app.db.models import AnalysisResult
from backend.app.schemas.analysis import BatchAnalysisResponseSchema, AnalysisResponseSchema
from backend.app.cv.pipeline import ImageQualityPipeline

batch_router = APIRouter()
pipeline = ImageQualityPipeline()


@batch_router.post("/analyze/batch", response_model=BatchAnalysisResponseSchema, status_code=status.HTTP_201_CREATED)
async def analyze_batch(
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db)
):
    """
    Process multiple images simultaneously in batch mode.
    Returns array of individual analysis results and aggregate quality summary stats.
    """
    if not files or len(files) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files provided in batch upload request."
        )

    if len(files) > 20:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Batch size limit exceeded. Maximum 20 images allowed per batch."
        )

    processed_results = []
    summary_counts = {"ACCEPTABLE": 0, "DEGRADED": 0, "DEFECTIVE": 0}

    for file in files:
        # Validate format
        if file.content_type and file.content_type.lower() not in ALLOWED_MIME_TYPES:
            continue

        contents = await file.read()
        if len(contents) > MAX_FILE_SIZE_BYTES:
            continue

        nparr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_bgr is None or img_bgr.size == 0:
            continue

        h, w = img_bgr.shape[:2]
        analysis_id = str(uuid.uuid4())

        ext = Path(file.filename).suffix or ".jpg"
        orig_filename = f"{analysis_id}_orig{ext}"
        orig_path = UPLOADS_DIR / orig_filename
        with open(orig_path, "wb") as f:
            f.write(contents)

        pipeline_output, heatmap_bgr = pipeline.process_image(img_bgr)

        heatmap_filename = f"{analysis_id}_heatmap.jpg"
        heatmap_path = HEATMAPS_DIR / heatmap_filename
        cv2.imwrite(str(heatmap_path), heatmap_bgr)

        image_url = f"/api/v1/files/uploads/{orig_filename}"
        heatmap_url = f"/api/v1/files/heatmaps/{heatmap_filename}"

        record = AnalysisResult(
            id=analysis_id,
            original_filename=file.filename or "batch_image.jpg",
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
        summary_counts[pipeline_output["quality_label"]] = summary_counts.get(pipeline_output["quality_label"], 0) + 1
        processed_results.append(record)

    db.commit()

    for rec in processed_results:
        db.refresh(rec)

    return {
        "total_processed": len(processed_results),
        "summary": summary_counts,
        "results": processed_results
    }
