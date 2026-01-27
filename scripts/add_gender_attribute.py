#!/usr/bin/env python3
"""
Add gender attribute to existing celebrity documents in Couchbase.
Reads from list_attr_celeba.csv and updates documents with gender info.
"""

import os
import sys
from pathlib import Path
from datetime import timedelta
from dotenv import load_dotenv
import pandas as pd
from tqdm import tqdm

from couchbase.cluster import Cluster
from couchbase.options import ClusterOptions
from couchbase.auth import PasswordAuthenticator
from couchbase.exceptions import DocumentNotFoundException

# Load environment variables
load_dotenv()

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"

# Couchbase configuration
CB_HOST = os.getenv("COUCHBASE_HOST", "localhost").replace("couchbases://", "").replace("couchbase://", "")
CB_USERNAME = os.getenv("COUCHBASE_USERNAME", "Administrator")
CB_PASSWORD = os.getenv("COUCHBASE_PASSWORD", "password")
CB_BUCKET = os.getenv("COUCHBASE_BUCKET", "celebrities")
CB_SCOPE = os.getenv("COUCHBASE_SCOPE", "face_data")
CB_COLLECTION = os.getenv("COUCHBASE_COLLECTION", "embeddings")


def connect_to_couchbase() -> Cluster:
    """Connect to Couchbase Capella cluster."""
    print(f"🔗 Connecting to Couchbase Capella at {CB_HOST}...")
    
    auth = PasswordAuthenticator(CB_USERNAME, CB_PASSWORD)
    options = ClusterOptions(auth)
    options.apply_profile('wan_development')
    
    connection_string = f"couchbases://{CB_HOST}"
    cluster = Cluster(connection_string, options)
    cluster.wait_until_ready(timedelta(seconds=30))
    
    print("✓ Connected to Couchbase Capella")
    return cluster


def load_gender_data() -> dict:
    """Load gender info from list_attr_celeba.csv."""
    attr_path = DATA_DIR / "list_attr_celeba.csv"
    
    if not attr_path.exists():
        print(f"❌ Attributes file not found: {attr_path}")
        sys.exit(1)
    
    print(f"📊 Loading attributes from {attr_path}...")
    
    # Read the CSV - CelebA uses space-separated values with image_id as first column
    df = pd.read_csv(attr_path)
    
    # Create a mapping: filename -> gender
    # Male column: 1 = Male, -1 = Female
    gender_map = {}
    for _, row in df.iterrows():
        filename = row['image_id']
        is_male = row['Male'] == 1
        gender_map[filename] = "male" if is_male else "female"
    
    print(f"✓ Loaded gender data for {len(gender_map)} images")
    
    # Show distribution
    male_count = sum(1 for g in gender_map.values() if g == "male")
    female_count = len(gender_map) - male_count
    print(f"   Male: {male_count} ({male_count/len(gender_map)*100:.1f}%)")
    print(f"   Female: {female_count} ({female_count/len(gender_map)*100:.1f}%)")
    
    return gender_map


def update_documents_with_gender(cluster: Cluster, gender_map: dict):
    """Update all documents with gender attribute."""
    
    # Load embeddings metadata to get document IDs
    metadata_path = EMBEDDINGS_DIR / "embeddings_metadata.csv"
    if not metadata_path.exists():
        print(f"❌ Metadata not found: {metadata_path}")
        return
    
    metadata_df = pd.read_csv(metadata_path)
    print(f"\n📤 Updating {len(metadata_df)} documents with gender info...")
    
    bucket = cluster.bucket(CB_BUCKET)
    scope = bucket.scope(CB_SCOPE)
    collection = scope.collection(CB_COLLECTION)
    
    success_count = 0
    error_count = 0
    
    for _, row in tqdm(metadata_df.iterrows(), total=len(metadata_df), desc="Updating"):
        try:
            filename = row["filename"]
            celebrity_id = int(row["celebrity_id"])
            doc_id = f"celeb_{celebrity_id}_{filename.replace('.jpg', '')}"
            
            # Get gender for this image
            gender = gender_map.get(filename, "unknown")
            
            # Update the document using mutate_in for efficiency
            from couchbase.subdocument import upsert
            collection.mutate_in(doc_id, [upsert("gender", gender)])
            
            success_count += 1
            
        except DocumentNotFoundException:
            error_count += 1
        except Exception as e:
            error_count += 1
            if error_count <= 5:
                print(f"\nError updating {row['filename']}: {e}")
    
    print(f"\n✓ Updated {success_count} documents")
    if error_count > 0:
        print(f"⚠️  {error_count} documents failed")


def main():
    print("🌟 Adding Gender Attribute to Celebrity Documents")
    print("=" * 50)
    
    # Connect to Couchbase
    cluster = connect_to_couchbase()
    
    # Load gender data
    gender_map = load_gender_data()
    
    # Update documents
    update_documents_with_gender(cluster, gender_map)
    
    print("\n" + "=" * 50)
    print("✅ Gender attribute update complete!")
    print("=" * 50)


if __name__ == "__main__":
    main()

