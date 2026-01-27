#!/usr/bin/env python3
"""
Generate face embeddings for celebrity images using InsightFace.
Optimized for Apple Silicon (M4) with Metal acceleration.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2
import json
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# InsightFace imports
import insightface
from insightface.app import FaceAnalysis

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"

# Model configuration
MODEL_NAME = "buffalo_l"  # High accuracy model
EMBEDDING_DIM = 512


def setup_face_analyzer() -> FaceAnalysis:
    """Initialize InsightFace with optimal settings for M4 Mac."""
    print("🧠 Initializing InsightFace model...")
    print(f"   Model: {MODEL_NAME}")
    
    # Initialize face analysis
    app = FaceAnalysis(
        name=MODEL_NAME,
        providers=['CoreMLExecutionProvider', 'CPUExecutionProvider']
    )
    
    # Prepare with detection size
    # Larger size = better accuracy but slower
    app.prepare(ctx_id=0, det_size=(640, 640))
    
    print("✓ Model loaded successfully")
    return app


def extract_embedding(app: FaceAnalysis, image_path: Path) -> np.ndarray | None:
    """Extract face embedding from an image."""
    try:
        # Read image
        img = cv2.imread(str(image_path))
        if img is None:
            return None
        
        # Detect faces and get embeddings
        faces = app.get(img)
        
        if len(faces) == 0:
            return None
        
        # Use the largest face (most prominent)
        largest_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        
        # Get the embedding (512-dimensional vector)
        embedding = largest_face.embedding
        
        # Normalize the embedding
        embedding = embedding / np.linalg.norm(embedding)
        
        return embedding
        
    except Exception as e:
        print(f"Error processing {image_path.name}: {e}")
        return None


def process_images(app: FaceAnalysis, metadata_path: Path) -> dict:
    """Process all images and generate embeddings."""
    # Load metadata
    metadata_df = pd.read_csv(metadata_path)
    print(f"\n📸 Processing {len(metadata_df)} images...")
    
    results = {
        "embeddings": [],
        "metadata": [],
        "failed": []
    }
    
    for _, row in tqdm(metadata_df.iterrows(), total=len(metadata_df), desc="Generating embeddings"):
        image_path = PROCESSED_DIR / row["filename"]
        
        if not image_path.exists():
            results["failed"].append({"filename": row["filename"], "reason": "File not found"})
            continue
        
        embedding = extract_embedding(app, image_path)
        
        if embedding is not None:
            results["embeddings"].append(embedding)
            results["metadata"].append({
                "filename": row["filename"],
                "celebrity_id": int(row["celebrity_id"]),
                "embedding_idx": len(results["embeddings"]) - 1
            })
        else:
            results["failed"].append({"filename": row["filename"], "reason": "No face detected"})
    
    return results


def save_embeddings(results: dict):
    """Save embeddings and metadata to files."""
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save embeddings as numpy array
    embeddings_array = np.array(results["embeddings"], dtype=np.float32)
    embeddings_path = EMBEDDINGS_DIR / "embeddings.npy"
    np.save(embeddings_path, embeddings_array)
    print(f"✓ Saved embeddings to {embeddings_path}")
    print(f"   Shape: {embeddings_array.shape}")
    
    # Save metadata
    metadata_df = pd.DataFrame(results["metadata"])
    metadata_path = EMBEDDINGS_DIR / "embeddings_metadata.csv"
    metadata_df.to_csv(metadata_path, index=False)
    print(f"✓ Saved metadata to {metadata_path}")
    
    # Save failed images log
    if results["failed"]:
        failed_df = pd.DataFrame(results["failed"])
        failed_path = EMBEDDINGS_DIR / "failed_images.csv"
        failed_df.to_csv(failed_path, index=False)
        print(f"⚠️  {len(results['failed'])} images failed - see {failed_path}")
    
    # Save summary
    summary = {
        "generated_at": datetime.now().isoformat(),
        "model": MODEL_NAME,
        "embedding_dim": EMBEDDING_DIM,
        "total_embeddings": len(results["embeddings"]),
        "failed_count": len(results["failed"]),
        "unique_celebrities": len(set(m["celebrity_id"] for m in results["metadata"]))
    }
    
    summary_path = EMBEDDINGS_DIR / "summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Saved summary to {summary_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate face embeddings for celebrity images")
    parser.add_argument("--batch-size", type=int, default=100,
                        help="Process images in batches (for memory management)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from previous run")
    args = parser.parse_args()
    
    print("🌟 Celebrity Face Embedding Generator")
    print("="*50)
    
    # Check for processed images
    metadata_path = PROCESSED_DIR / "metadata.csv"
    if not metadata_path.exists():
        print(f"❌ Metadata file not found at {metadata_path}")
        print("   Run 'python scripts/download_celeba.py' first")
        return
    
    # Initialize model
    app = setup_face_analyzer()
    
    # Process images
    results = process_images(app, metadata_path)
    
    # Save results
    save_embeddings(results)
    
    print("\n" + "="*50)
    print("✅ Embedding generation complete!")
    print(f"   Total embeddings: {len(results['embeddings'])}")
    print(f"   Embedding dimension: {EMBEDDING_DIM}")
    print(f"   Failed images: {len(results['failed'])}")
    print("\nNext step: Run 'python scripts/setup_couchbase.py'")
    print("="*50)


if __name__ == "__main__":
    main()

