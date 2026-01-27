#!/usr/bin/env python3
"""
Process ALL Bollywood Celebrity Faces (~12K images).
Generates embeddings with gender labels.
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime
import shutil

import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

from insightface.app import FaceAnalysis

# Paths
BASE_DIR = Path(__file__).parent.parent
CELEB2_DIR = BASE_DIR / "celeb2"
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "bollywood_full_processed"
EMBEDDINGS_DIR = DATA_DIR / "bollywood_full_embeddings"

# Configuration
EMBEDDING_DIM = 512
MODEL_NAME = "buffalo_l"

# Gender mapping for Bollywood celebrities
MALE_CELEBRITIES = {
    "Vivek Oberoi", "Tusshar Kapoor", "Shah Rukh Khan", "Uday Chopra", 
    "Ranveer Singh", "Varun Dhawan", "Saif Ali Khan", "Sushant Singh Rajput",
    "Sanjay Dutt", "Riteish Deshmukh", "Randeep Hooda", "Shahid Kapoor",
    "Vicky Kaushal", "Sidharth Malhotra", "Shreyas Talpade", "Sunny Deol",
    "Tiger Shroff", "Suniel Shetty", "Salman Khan", "Aftab Shivdasani",
    "Arjun Kapoor", "Arshad Warsi", "Abhay Deol", "Ayushmann Khurrana",
    "Ajay Devgn", "Hrithik Roshan", "Govinda", "Bobby Deol",
    "Abhishek Bachchan", "Amitabh Bachchan", "Akshay Kumar", "Akshaye Khanna",
    "Farhan Akhtar", "Anil Kapoor", "Arjun Rampal", "Aamir Khan",
    "Emraan Hashmi", "Kunal Khemu", "Ranbir Kapoor", "Nana Patekar",
    "Kartik Aaryan", "Naseeruddin Shah", "Prabhas", "Paresh Rawal",
    "John Abraham", "Irrfan Khan", "Manoj Bajpayee", "R Madhavan",
    "Rajkummar Rao"
}

FEMALE_CELEBRITIES = {
    "Tabu", "Sonam Kapoor", "Shilpa Shetty", "Vidya Balan", "Richa Chadda",
    "Sonakshi Sinha", "Zareen Khan", "Rani Mukerji", "Sara Ali Khan",
    "Shruti Haasan", "Tamannaah Bhatia", "Taapsee Pannu", "Yami Gautam",
    "Vaani Kapoor", "Shraddha Kapoor", "Alia Bhatt", "Disha Patani",
    "Amy Jackson", "Bipasha Basu", "Amrita Rao", "Anushka Shetty",
    "Aishwarya Rai", "Deepika Padukone", "Asin", "Esha Gupta",
    "Huma Qureshi", "Ameesha Patel", "Ileana D'Cruz", "Bhumi Pednekar",
    "Anushka Sharma", "Kajal Aggarwal", "Karisma Kapoor", "Mrunal Thakur",
    "Katrina Kaif", "Parineeti Chopra", "Jacqueline Fernandez", "Kriti Sanon",
    "Madhuri Dixit", "Lara Dutta", "Juhi Chawla", "Preity Zinta",
    "Priyanka Chopra", "Kareena Kapoor", "Kangana Ranaut", "Nargis Fakhri",
    "Pooja Hegde", "Kajol", "Nushrat Bharucha", "Kiara Advani",
    "Kriti Kharbanda", "Prachi Desai"
}


def get_gender(celebrity_name: str) -> str:
    if celebrity_name in MALE_CELEBRITIES:
        return "male"
    elif celebrity_name in FEMALE_CELEBRITIES:
        return "female"
    return "unknown"


def setup_face_analyzer() -> FaceAnalysis:
    print("🧠 Initializing InsightFace model...")
    app = FaceAnalysis(
        name=MODEL_NAME,
        providers=['CoreMLExecutionProvider', 'CPUExecutionProvider']
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("✓ Model loaded successfully")
    return app


def collect_all_images() -> list:
    """Collect ALL images from the Bollywood dataset."""
    print("\n📁 Scanning Bollywood dataset for ALL images...")
    
    all_images = []
    celebrity_ids = {}
    current_id = 1
    
    for folder in sorted(CELEB2_DIR.iterdir()):
        if folder.is_dir() and not folder.name.startswith('.'):
            for celeb_folder in sorted(folder.iterdir()):
                if celeb_folder.is_dir() and not celeb_folder.name.startswith('.'):
                    celeb_name = celeb_folder.name.replace('_', ' ')
                    
                    if celeb_name not in celebrity_ids:
                        celebrity_ids[celeb_name] = current_id
                        current_id += 1
                    
                    images = list(celeb_folder.glob("*.jpg")) + \
                             list(celeb_folder.glob("*.jpeg")) + \
                             list(celeb_folder.glob("*.png"))
                    
                    for img_path in images:
                        all_images.append({
                            "celebrity_name": celeb_name,
                            "celebrity_id": celebrity_ids[celeb_name],
                            "gender": get_gender(celeb_name),
                            "image_path": img_path
                        })
    
    print(f"✓ Found {len(all_images)} total images")
    print(f"✓ From {len(celebrity_ids)} celebrities")
    
    # Save celebrity names
    celeb_df = pd.DataFrame([
        {"celebrity_id": cid, "name": name, "gender": get_gender(name)} 
        for name, cid in celebrity_ids.items()
    ])
    celeb_df.to_csv(DATA_DIR / "bollywood_full_celebrity_names.csv", index=False)
    
    return all_images


def extract_embedding(app: FaceAnalysis, image_path: Path) -> np.ndarray:
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            return None
        
        faces = app.get(img)
        if len(faces) == 0:
            return None
        
        largest_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        embedding = largest_face.embedding
        embedding = embedding / np.linalg.norm(embedding)
        return embedding
    except:
        return None


def process_and_generate_embeddings(app: FaceAnalysis, all_images: list) -> dict:
    print(f"\n🔄 Processing {len(all_images)} images...")
    
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    
    results = {
        "embeddings": [],
        "metadata": [],
        "failed": []
    }
    
    for item in tqdm(all_images, desc="Generating embeddings"):
        image_path = item["image_path"]
        
        embedding = extract_embedding(app, image_path)
        
        if embedding is not None:
            new_filename = f"{item['celebrity_id']:04d}_{image_path.stem}_{len(results['embeddings'])}.jpg"
            dest_path = PROCESSED_DIR / new_filename
            shutil.copy2(image_path, dest_path)
            
            results["embeddings"].append(embedding)
            results["metadata"].append({
                "filename": new_filename,
                "celebrity_id": item["celebrity_id"],
                "celebrity_name": item["celebrity_name"],
                "gender": item["gender"],
                "embedding_idx": len(results["embeddings"]) - 1
            })
        else:
            results["failed"].append({
                "celebrity_name": item["celebrity_name"],
                "image_path": str(image_path)
            })
    
    return results


def save_embeddings(results: dict):
    embeddings_array = np.array(results["embeddings"], dtype=np.float32)
    np.save(EMBEDDINGS_DIR / "embeddings.npy", embeddings_array)
    print(f"\n✓ Saved embeddings: {embeddings_array.shape}")
    
    metadata_df = pd.DataFrame(results["metadata"])
    metadata_df.to_csv(EMBEDDINGS_DIR / "embeddings_metadata.csv", index=False)
    print(f"✓ Saved metadata: {len(metadata_df)} records")
    
    # Gender distribution
    male_count = sum(1 for m in results["metadata"] if m["gender"] == "male")
    female_count = sum(1 for m in results["metadata"] if m["gender"] == "female")
    
    summary = {
        "generated_at": datetime.now().isoformat(),
        "dataset": "Bollywood Celebrity Faces (Full)",
        "model": MODEL_NAME,
        "embedding_dim": EMBEDDING_DIM,
        "total_embeddings": len(results["embeddings"]),
        "unique_celebrities": len(set(m["celebrity_name"] for m in results["metadata"])),
        "male_count": male_count,
        "female_count": female_count,
        "failed_count": len(results["failed"])
    }
    
    with open(EMBEDDINGS_DIR / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📊 Gender distribution:")
    print(f"   👨 Male: {male_count}")
    print(f"   👩 Female: {female_count}")


def main():
    print("🌟 Bollywood Full Dataset Processor")
    print("=" * 50)
    print("   Processing ALL ~12,000 images!")
    print("=" * 50)
    
    all_images = collect_all_images()
    app = setup_face_analyzer()
    results = process_and_generate_embeddings(app, all_images)
    save_embeddings(results)
    
    print("\n" + "=" * 50)
    print("✅ Processing complete!")
    print(f"   Total embeddings: {len(results['embeddings'])}")
    print(f"   Failed: {len(results['failed'])}")
    print("\nNext: Upload to Couchbase")
    print("=" * 50)


if __name__ == "__main__":
    main()

