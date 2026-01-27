#!/usr/bin/env python3
"""
Process Bollywood Celebrity Faces dataset.
Selects 30 images per celebrity and generates embeddings.
"""

import os
import sys
import json
import random
from pathlib import Path
from datetime import datetime
import shutil

import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

# InsightFace imports
from insightface.app import FaceAnalysis

# Paths
BASE_DIR = Path(__file__).parent.parent
CELEB2_DIR = BASE_DIR / "celeb2"
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "bollywood_processed"
EMBEDDINGS_DIR = DATA_DIR / "bollywood_embeddings"

# Configuration
IMAGES_PER_CELEBRITY = 30
EMBEDDING_DIM = 512
MODEL_NAME = "buffalo_l"


def setup_face_analyzer() -> FaceAnalysis:
    """Initialize InsightFace with optimal settings for M4 Mac."""
    print("🧠 Initializing InsightFace model...")
    
    app = FaceAnalysis(
        name=MODEL_NAME,
        providers=['CoreMLExecutionProvider', 'CPUExecutionProvider']
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    
    print("✓ Model loaded successfully")
    return app


def collect_celebrity_images() -> dict:
    """Collect all celebrity folders and their images."""
    print("\n📁 Scanning Bollywood dataset...")
    
    celebrities = {}
    
    # Scan all subfolders in celeb2
    for folder in CELEB2_DIR.iterdir():
        if folder.is_dir() and not folder.name.startswith('.'):
            # Each subfolder contains celebrity folders
            for celeb_folder in folder.iterdir():
                if celeb_folder.is_dir() and not celeb_folder.name.startswith('.'):
                    celeb_name = celeb_folder.name.replace('_', ' ')
                    
                    # Get all images for this celebrity
                    images = list(celeb_folder.glob("*.jpg")) + \
                             list(celeb_folder.glob("*.jpeg")) + \
                             list(celeb_folder.glob("*.png"))
                    
                    if celeb_name in celebrities:
                        celebrities[celeb_name].extend(images)
                    else:
                        celebrities[celeb_name] = images
    
    print(f"✓ Found {len(celebrities)} celebrities")
    
    # Show sample
    total_images = sum(len(imgs) for imgs in celebrities.values())
    print(f"✓ Total images available: {total_images}")
    
    return celebrities


def select_images(celebrities: dict, images_per_celeb: int) -> list:
    """Select a subset of images per celebrity."""
    print(f"\n🎯 Selecting {images_per_celeb} images per celebrity...")
    
    selected = []
    random.seed(42)  # For reproducibility
    
    for celeb_name, images in celebrities.items():
        # Select up to images_per_celeb images
        n_select = min(len(images), images_per_celeb)
        chosen = random.sample(images, n_select)
        
        for img_path in chosen:
            selected.append({
                "celebrity_name": celeb_name,
                "image_path": img_path
            })
    
    print(f"✓ Selected {len(selected)} images from {len(celebrities)} celebrities")
    return selected


def extract_embedding(app: FaceAnalysis, image_path: Path) -> np.ndarray:
    """Extract face embedding from an image."""
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            return None
        
        faces = app.get(img)
        
        if len(faces) == 0:
            return None
        
        # Use the largest face
        largest_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        
        # Get and normalize embedding
        embedding = largest_face.embedding
        embedding = embedding / np.linalg.norm(embedding)
        
        return embedding
        
    except Exception as e:
        return None


def process_and_generate_embeddings(app: FaceAnalysis, selected_images: list) -> dict:
    """Process images and generate embeddings."""
    print(f"\n🔄 Processing {len(selected_images)} images...")
    
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    
    results = {
        "embeddings": [],
        "metadata": [],
        "failed": []
    }
    
    celebrity_ids = {}
    current_id = 1
    
    for item in tqdm(selected_images, desc="Generating embeddings"):
        celeb_name = item["celebrity_name"]
        image_path = item["image_path"]
        
        # Assign celebrity ID
        if celeb_name not in celebrity_ids:
            celebrity_ids[celeb_name] = current_id
            current_id += 1
        
        celeb_id = celebrity_ids[celeb_name]
        
        # Extract embedding
        embedding = extract_embedding(app, image_path)
        
        if embedding is not None:
            # Copy image to processed folder with unique name
            new_filename = f"{celeb_id:04d}_{image_path.name}"
            dest_path = PROCESSED_DIR / new_filename
            shutil.copy2(image_path, dest_path)
            
            results["embeddings"].append(embedding)
            results["metadata"].append({
                "filename": new_filename,
                "celebrity_id": celeb_id,
                "celebrity_name": celeb_name,
                "embedding_idx": len(results["embeddings"]) - 1
            })
        else:
            results["failed"].append({
                "celebrity_name": celeb_name,
                "image_path": str(image_path),
                "reason": "No face detected"
            })
    
    # Save celebrity name mapping
    celeb_names_df = pd.DataFrame([
        {"celebrity_id": cid, "name": name} 
        for name, cid in celebrity_ids.items()
    ])
    celeb_names_df.to_csv(DATA_DIR / "bollywood_celebrity_names.csv", index=False)
    
    return results


def save_embeddings(results: dict):
    """Save embeddings and metadata."""
    # Save embeddings
    embeddings_array = np.array(results["embeddings"], dtype=np.float32)
    embeddings_path = EMBEDDINGS_DIR / "embeddings.npy"
    np.save(embeddings_path, embeddings_array)
    print(f"\n✓ Saved embeddings to {embeddings_path}")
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
    unique_celebs = len(set(m["celebrity_name"] for m in results["metadata"]))
    summary = {
        "generated_at": datetime.now().isoformat(),
        "dataset": "Bollywood Celebrity Faces",
        "model": MODEL_NAME,
        "embedding_dim": EMBEDDING_DIM,
        "total_embeddings": len(results["embeddings"]),
        "unique_celebrities": unique_celebs,
        "failed_count": len(results["failed"])
    }
    
    summary_path = EMBEDDINGS_DIR / "summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Saved summary to {summary_path}")


def main():
    print("🌟 Bollywood Celebrity Dataset Processor")
    print("=" * 50)
    print(f"   Images per celebrity: {IMAGES_PER_CELEBRITY}")
    print("=" * 50)
    
    # Collect celebrity images
    celebrities = collect_celebrity_images()
    
    # Select subset
    selected = select_images(celebrities, IMAGES_PER_CELEBRITY)
    
    # Initialize model
    app = setup_face_analyzer()
    
    # Process and generate embeddings
    results = process_and_generate_embeddings(app, selected)
    
    # Save results
    save_embeddings(results)
    
    print("\n" + "=" * 50)
    print("✅ Bollywood dataset processing complete!")
    print(f"   Total embeddings: {len(results['embeddings'])}")
    print(f"   Failed images: {len(results['failed'])}")
    print("\nNext: Run upload script to update Couchbase")
    print("=" * 50)


if __name__ == "__main__":
    main()

