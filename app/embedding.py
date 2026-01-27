"""
Face embedding service using InsightFace.
Optimized for Apple Silicon (M4) with Metal acceleration.
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Optional
import io

from insightface.app import FaceAnalysis

# Singleton for the face analyzer
_face_analyzer: Optional[FaceAnalysis] = None


def get_face_analyzer() -> FaceAnalysis:
    """Get or initialize the face analyzer singleton."""
    global _face_analyzer
    
    if _face_analyzer is None:
        print("🧠 Loading InsightFace model (this may take a moment)...")
        _face_analyzer = FaceAnalysis(
            name="buffalo_l",
            providers=['CoreMLExecutionProvider', 'CPUExecutionProvider']
        )
        _face_analyzer.prepare(ctx_id=0, det_size=(640, 640))
        print("✓ InsightFace model loaded")
    
    return _face_analyzer


def extract_embedding_from_bytes(image_bytes: bytes) -> tuple[Optional[np.ndarray], dict]:
    """
    Extract face embedding from image bytes.
    
    Returns:
        Tuple of (embedding, info_dict)
        embedding: 512-dim normalized vector or None if no face found
        info_dict: Contains face detection info (bbox, confidence, etc.)
    """
    app = get_face_analyzer()
    
    # Decode image from bytes
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return None, {"error": "Could not decode image"}
    
    # Detect faces
    faces = app.get(img)
    
    if len(faces) == 0:
        return None, {"error": "No face detected in the image"}
    
    # Get the largest/most prominent face
    largest_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    
    # Extract embedding
    embedding = largest_face.embedding
    
    # Normalize
    embedding = embedding / np.linalg.norm(embedding)
    
    # Get face info
    bbox = largest_face.bbox.tolist()
    info = {
        "faces_detected": len(faces),
        "bbox": bbox,
        "det_score": float(largest_face.det_score),
        "age": int(largest_face.age) if hasattr(largest_face, 'age') and largest_face.age else None,
        "gender": "M" if hasattr(largest_face, 'gender') and largest_face.gender == 1 else "F" if hasattr(largest_face, 'gender') else None
    }
    
    return embedding, info


def extract_embedding_from_path(image_path: Path) -> tuple[Optional[np.ndarray], dict]:
    """Extract face embedding from an image file path."""
    if not image_path.exists():
        return None, {"error": f"Image not found: {image_path}"}
    
    with open(image_path, 'rb') as f:
        image_bytes = f.read()
    
    return extract_embedding_from_bytes(image_bytes)


def compute_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """
    Compute cosine similarity between two embeddings.
    Both embeddings should be normalized.
    """
    return float(np.dot(embedding1, embedding2))

