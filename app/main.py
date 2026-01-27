"""
FastAPI application for Celebrity Lookalike finder.
"""

import os
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.embedding import extract_embedding_from_bytes, get_face_analyzer
from app.couchbase_client import search_similar_faces, health_check

# Paths
BASE_DIR = Path(__file__).parent.parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"


class MatchResult(BaseModel):
    celebrity_id: int
    celebrity_name: str
    filename: str
    gender: str = "unknown"
    similarity_score: float
    similarity_percent: float


class LookalikeResponse(BaseModel):
    success: bool
    face_info: Optional[dict] = None
    matches: list[MatchResult] = []
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    embedding_model: str
    couchbase: dict


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup."""
    print("🌟 Starting Celebrity Lookalike App...")
    
    # Pre-load the embedding model
    try:
        get_face_analyzer()
    except Exception as e:
        print(f"⚠️  Could not pre-load embedding model: {e}")
    
    yield
    
    print("👋 Shutting down Celebrity Lookalike App...")


# Create FastAPI app
app = FastAPI(
    title="Celebrity Lookalike API",
    description="Find out which celebrity you look like!",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main HTML page."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return HTMLResponse(content="""
        <html>
            <head><title>Celebrity Lookalike</title></head>
            <body>
                <h1>🌟 Celebrity Lookalike API</h1>
                <p>Upload a photo to find your celebrity match!</p>
                <p>API docs: <a href="/docs">/docs</a></p>
            </body>
        </html>
    """)


@app.get("/health", response_model=HealthResponse)
async def get_health():
    """Health check endpoint."""
    cb_health = health_check()
    
    return HealthResponse(
        status="ok" if cb_health["status"] == "healthy" else "degraded",
        embedding_model="InsightFace (buffalo_l)",
        couchbase=cb_health
    )


@app.post("/api/find-lookalike", response_model=LookalikeResponse)
async def find_lookalike(
    file: UploadFile = File(...),
    top_k: int = 5,
    gender: Optional[str] = None
):
    """
    Upload a photo and find celebrity lookalikes.
    
    Args:
        file: Image file (JPG, PNG, etc.)
        top_k: Number of matches to return (default: 5)
        gender: Filter by gender - "male", "female", or None for all
    """
    # Validate gender filter
    if gender and gender not in ["male", "female"]:
        gender = None
    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Read file
    try:
        image_bytes = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read file: {e}")
    
    # Extract embedding
    embedding, face_info = extract_embedding_from_bytes(image_bytes)
    
    if embedding is None:
        return LookalikeResponse(
            success=False,
            error=face_info.get("error", "Could not process image")
        )
    
    # Search for similar faces
    try:
        matches = search_similar_faces(embedding, top_k=top_k, gender_filter=gender)
    except Exception as e:
        return LookalikeResponse(
            success=False,
            face_info=face_info,
            error=f"Search error: {str(e)}"
        )
    
    # Convert matches to response model
    match_results = [
        MatchResult(**match) for match in matches
    ]
    
    return LookalikeResponse(
        success=True,
        face_info=face_info,
        matches=match_results
    )


@app.get("/api/celebrity-image/{filename}")
async def get_celebrity_image(filename: str):
    """
    Get a celebrity image by filename.
    """
    # Try Bollywood full processed folder first, then others
    image_path = DATA_DIR / "bollywood_full_processed" / filename
    
    if not image_path.exists():
        image_path = DATA_DIR / "bollywood_processed" / filename
    
    if not image_path.exists():
        image_path = DATA_DIR / "processed" / filename
    
    if not image_path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    
    # Determine media type
    media_type = "image/jpeg"
    if filename.lower().endswith(".png"):
        media_type = "image/png"
    
    return FileResponse(
        image_path,
        media_type=media_type,
        filename=filename
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

