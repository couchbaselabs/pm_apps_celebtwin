#!/usr/bin/env python3
"""
Download and prepare CelebA dataset for the celebrity lookalike app.
Downloads ~50K images covering all 10,177 identities (~5 images per celebrity).
"""

import os
import zipfile
import requests
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import shutil
import random

# CelebA Google Drive links (official mirrors)
CELEBA_URLS = {
    "img_align_celeba": "https://drive.google.com/uc?id=0B7EVK8r0v71pZjFTYXZWM3FlRnM&export=download",
    "identity": "https://drive.google.com/uc?id=1_ee_0u7vcNLOfNLegJRHmolfH5ICW-XS&export=download",
    "list_attr": "https://drive.google.com/uc?id=0B7EVK8r0v71pblRyaVFSWGxPY0U&export=download",
}

# Alternative: Kaggle dataset (requires kaggle API)
KAGGLE_DATASET = "jessicali9530/celeba-dataset"

DATA_DIR = Path(__file__).parent.parent / "data"
IMAGES_DIR = DATA_DIR / "celeba_images"
PROCESSED_DIR = DATA_DIR / "processed"

TARGET_IMAGES = 50885  # ~5 images per identity
IMAGES_PER_IDENTITY = 5


def download_file(url: str, dest: Path, chunk_size: int = 8192) -> bool:
    """Download a file with progress bar."""
    try:
        response = requests.get(url, stream=True, allow_redirects=True)
        response.raise_for_status()
        total_size = int(response.headers.get('content-length', 0))
        
        with open(dest, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc=dest.name) as pbar:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return False


def download_from_kaggle():
    """Download CelebA from Kaggle (recommended method)."""
    print("\n📥 Downloading CelebA from Kaggle...")
    print("This requires the Kaggle API to be set up.")
    print("If not set up, run: pip install kaggle")
    print("Then place your kaggle.json in ~/.kaggle/")
    
    try:
        import kaggle
        kaggle.api.dataset_download_files(
            KAGGLE_DATASET,
            path=str(DATA_DIR),
            unzip=True
        )
        return True
    except Exception as e:
        print(f"Kaggle download failed: {e}")
        return False


def download_identity_file():
    """Download the identity annotations file."""
    identity_file = DATA_DIR / "identity_CelebA.txt"
    
    if identity_file.exists():
        print("✓ Identity file already exists")
        return identity_file
    
    print("\n📥 Downloading identity annotations...")
    # Try direct download first
    urls_to_try = [
        "https://raw.githubusercontent.com/tkarras/progressive_growing_of_gans/master/dataset_tool.py",
        # Add backup URLs here
    ]
    
    # For now, we'll create a parser that works with the Kaggle download
    return identity_file


def parse_identity_file(identity_path: Path) -> dict:
    """Parse identity_CelebA.txt to get image -> celebrity_id mapping."""
    identity_map = {}
    
    if not identity_path.exists():
        print(f"⚠️  Identity file not found at {identity_path}")
        return identity_map
    
    with open(identity_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                img_name = parts[0]
                celebrity_id = int(parts[1])
                identity_map[img_name] = celebrity_id
    
    return identity_map


def select_images_per_identity(identity_map: dict, images_per_id: int = 5) -> list:
    """Select a subset of images ensuring all identities are covered."""
    # Group images by identity
    identity_to_images = {}
    for img_name, celeb_id in identity_map.items():
        if celeb_id not in identity_to_images:
            identity_to_images[celeb_id] = []
        identity_to_images[celeb_id].append(img_name)
    
    # Select images
    selected_images = []
    for celeb_id, images in identity_to_images.items():
        # Randomly select up to images_per_id images
        n_select = min(len(images), images_per_id)
        selected = random.sample(images, n_select)
        selected_images.extend([(img, celeb_id) for img in selected])
    
    print(f"✓ Selected {len(selected_images)} images from {len(identity_to_images)} identities")
    return selected_images


def copy_selected_images(selected_images: list, source_dir: Path, dest_dir: Path):
    """Copy selected images to processed directory."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📁 Copying {len(selected_images)} images to {dest_dir}...")
    
    # Create a metadata file
    metadata = []
    
    for img_name, celeb_id in tqdm(selected_images, desc="Copying images"):
        source_path = source_dir / img_name
        if source_path.exists():
            dest_path = dest_dir / img_name
            shutil.copy2(source_path, dest_path)
            metadata.append({
                "filename": img_name,
                "celebrity_id": celeb_id
            })
    
    # Save metadata
    metadata_df = pd.DataFrame(metadata)
    metadata_df.to_csv(dest_dir / "metadata.csv", index=False)
    print(f"✓ Saved metadata to {dest_dir / 'metadata.csv'}")
    
    return len(metadata)


def create_celebrity_names(identity_map: dict) -> dict:
    """Create placeholder celebrity names (CelebA doesn't include names)."""
    unique_ids = sorted(set(identity_map.values()))
    # For demo purposes, we'll use "Celebrity_XXXX" format
    # In production, you'd map these to actual names
    return {cid: f"Celebrity_{cid:05d}" for cid in unique_ids}


def setup_manual_download_instructions():
    """Print instructions for manual download."""
    print("\n" + "="*60)
    print("📋 MANUAL DOWNLOAD INSTRUCTIONS")
    print("="*60)
    print("""
Since automated download may fail due to Google Drive limits,
here's how to download manually:

OPTION 1: Kaggle (Recommended)
------------------------------
1. Go to: https://www.kaggle.com/datasets/jessicali9530/celeba-dataset
2. Click "Download" (requires Kaggle account)
3. Extract to: data/celeba_images/

OPTION 2: Google Drive (Official)
---------------------------------
1. Go to: https://drive.google.com/drive/folders/0B7EVK8r0v71pWEZsZE9oNnFzTm8
2. Download "img_align_celeba.zip"
3. Download "identity_CelebA.txt"
4. Extract images to: data/celeba_images/
5. Place identity file in: data/identity_CelebA.txt

After downloading, run this script again with --process-only flag.
""")
    print("="*60)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Download and prepare CelebA dataset")
    parser.add_argument("--process-only", action="store_true", 
                        help="Skip download, only process existing files")
    parser.add_argument("--kaggle", action="store_true",
                        help="Use Kaggle API to download")
    parser.add_argument("--images-per-id", type=int, default=5,
                        help="Number of images per celebrity identity")
    args = parser.parse_args()
    
    # Create directories
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    print("🌟 CelebA Dataset Preparation")
    print(f"   Target: ~{TARGET_IMAGES} images covering all identities")
    print(f"   Images per identity: {args.images_per_id}")
    
    # Check if images already exist
    existing_images = list(IMAGES_DIR.glob("*.jpg"))
    
    if len(existing_images) < 1000 and not args.process_only:
        print(f"\n⚠️  Found only {len(existing_images)} images in {IMAGES_DIR}")
        
        if args.kaggle:
            success = download_from_kaggle()
            if not success:
                setup_manual_download_instructions()
                return
        else:
            setup_manual_download_instructions()
            print("\nTip: Run with --kaggle flag to auto-download via Kaggle API")
            return
    
    # Re-check after potential download
    existing_images = list(IMAGES_DIR.glob("*.jpg"))
    print(f"\n✓ Found {len(existing_images)} images in {IMAGES_DIR}")
    
    # Look for identity file
    identity_paths = [
        DATA_DIR / "identity_CelebA.txt",
        DATA_DIR / "Anno" / "identity_CelebA.txt",
        IMAGES_DIR.parent / "identity_CelebA.txt",
    ]
    
    identity_file = None
    for path in identity_paths:
        if path.exists():
            identity_file = path
            break
    
    if identity_file is None:
        print("\n⚠️  Identity file not found!")
        print("Please download identity_CelebA.txt and place it in the data/ folder")
        return
    
    print(f"✓ Using identity file: {identity_file}")
    
    # Parse identities
    identity_map = parse_identity_file(identity_file)
    print(f"✓ Loaded {len(identity_map)} image-identity mappings")
    
    if len(identity_map) == 0:
        print("⚠️  No identity mappings found. Check the identity file format.")
        return
    
    # Select subset of images
    selected_images = select_images_per_identity(identity_map, args.images_per_id)
    
    # Copy selected images
    n_copied = copy_selected_images(selected_images, IMAGES_DIR, PROCESSED_DIR)
    
    # Create celebrity names mapping
    celeb_names = create_celebrity_names(identity_map)
    names_df = pd.DataFrame([
        {"celebrity_id": k, "name": v} for k, v in celeb_names.items()
    ])
    names_df.to_csv(DATA_DIR / "celebrity_names.csv", index=False)
    
    print("\n" + "="*60)
    print("✅ Dataset preparation complete!")
    print(f"   Processed images: {n_copied}")
    print(f"   Location: {PROCESSED_DIR}")
    print(f"   Metadata: {PROCESSED_DIR / 'metadata.csv'}")
    print("\nNext step: Run 'python scripts/generate_embeddings.py'")
    print("="*60)


if __name__ == "__main__":
    main()

