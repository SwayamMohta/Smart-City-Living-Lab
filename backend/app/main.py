"""
FastAPI Main Application Entrypoint
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.config import UPLOADS_DIR, HEATMAPS_DIR
from backend.app.db.database import init_db
from backend.app.api.routes import router
from backend.app.api.batch import batch_router

app = FastAPI(
    title="AI-Powered Image Quality & Defect Detection API",
    description="Full-stack Computer Vision and Machine Learning API for evaluating visual quality, blur, exposure, noise, corruption, and defects.",
    version="1.0.0"
)

# Enable CORS for Frontend Development & Deployment
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize SQLite Database Tables
@app.on_event("startup")
def on_startup():
    init_db()

# Serve Uploaded and Generated Images statically
app.mount("/api/v1/files/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/api/v1/files/heatmaps", StaticFiles(directory=str(HEATMAPS_DIR)), name="heatmaps")

# Include Routers
app.include_router(router, prefix="/api/v1", tags=["Analysis"])
app.include_router(batch_router, prefix="/api/v1", tags=["Batch Analysis"])


@app.get("/")
def root():
    return {
        "title": "AI-Powered Image Quality & Defect Detection API",
        "docs_url": "/docs",
        "health_check": "/api/v1/health"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
