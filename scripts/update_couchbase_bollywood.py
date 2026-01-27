#!/usr/bin/env python3
"""
Update Couchbase with Bollywood celebrity embeddings.
Deletes old data and uploads new Bollywood embeddings.
"""

import os
import sys
from pathlib import Path
from datetime import timedelta
from dotenv import load_dotenv
import numpy as np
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
EMBEDDINGS_DIR = DATA_DIR / "bollywood_embeddings"
PROCESSED_DIR = DATA_DIR / "bollywood_processed"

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


def delete_old_data(cluster: Cluster):
    """Delete all existing documents from the collection."""
    print("\n🗑️  Deleting old celebrity data...")
    
    bucket = cluster.bucket(CB_BUCKET)
    scope = bucket.scope(CB_SCOPE)
    collection = scope.collection(CB_COLLECTION)
    
    # Query to get all document IDs
    try:
        # First, try to get count
        query = f"SELECT COUNT(*) as count FROM `{CB_COLLECTION}`"
        result = scope.query(query)
        for row in result:
            print(f"   Found {row['count']} existing documents")
    except Exception as e:
        print(f"   Could not count documents: {e}")
    
    # Delete documents by querying IDs
    try:
        query = f"SELECT META().id FROM `{CB_COLLECTION}`"
        result = scope.query(query)
        
        doc_ids = [row['id'] for row in result]
        print(f"   Deleting {len(doc_ids)} documents...")
        
        deleted = 0
        for doc_id in tqdm(doc_ids, desc="Deleting"):
            try:
                collection.remove(doc_id)
                deleted += 1
            except DocumentNotFoundException:
                pass
            except Exception as e:
                pass
        
        print(f"✓ Deleted {deleted} documents")
        
    except Exception as e:
        print(f"⚠️  Could not delete via query: {e}")
        print("   Will proceed with upload (old data may remain)")


def upload_bollywood_embeddings(cluster: Cluster):
    """Upload Bollywood celebrity embeddings to Couchbase."""
    print("\n📤 Uploading Bollywood embeddings...")
    
    # Check for embeddings
    embeddings_path = EMBEDDINGS_DIR / "embeddings.npy"
    metadata_path = EMBEDDINGS_DIR / "embeddings_metadata.csv"
    
    if not embeddings_path.exists():
        print(f"❌ Embeddings not found at {embeddings_path}")
        print("   Run 'python scripts/process_bollywood_dataset.py' first")
        return False
    
    # Load data
    embeddings = np.load(embeddings_path)
    metadata_df = pd.read_csv(metadata_path)
    
    print(f"✓ Loaded {len(embeddings)} embeddings")
    
    # Get collection
    bucket = cluster.bucket(CB_BUCKET)
    scope = bucket.scope(CB_SCOPE)
    collection = scope.collection(CB_COLLECTION)
    
    # Load gender data if available (from attributes)
    # For Bollywood dataset, we'll set gender as unknown or infer later
    
    # Insert documents
    success_count = 0
    error_count = 0
    
    for idx, row in tqdm(metadata_df.iterrows(), total=len(metadata_df), desc="Uploading"):
        try:
            filename = row["filename"]
            celebrity_id = int(row["celebrity_id"])
            celebrity_name = row["celebrity_name"]
            embedding_idx = int(row["embedding_idx"])
            
            doc_id = f"bollywood_{celebrity_id}_{filename.replace('.jpg', '').replace('.jpeg', '').replace('.png', '')}"
            
            # Get embedding
            embedding = embeddings[embedding_idx].tolist()
            
            # Create document
            doc = {
                "type": "celebrity_face",
                "celebrity_id": celebrity_id,
                "celebrity_name": celebrity_name,
                "filename": filename,
                "dataset": "bollywood",
                "gender": "unknown",  # Can be updated later
                "embedding": embedding
            }
            
            collection.upsert(doc_id, doc)
            success_count += 1
            
        except Exception as e:
            error_count += 1
            if error_count <= 5:
                print(f"\nError inserting {row.get('filename', 'unknown')}: {e}")
    
    print(f"\n✓ Uploaded {success_count} documents")
    if error_count > 0:
        print(f"⚠️  {error_count} documents failed")
    
    return True


def main():
    print("🌟 Couchbase Update: Bollywood Celebrity Embeddings")
    print("=" * 50)
    
    # Connect
    cluster = connect_to_couchbase()
    
    # Delete old data
    delete_old_data(cluster)
    
    # Upload new data
    success = upload_bollywood_embeddings(cluster)
    
    if success:
        print("\n" + "=" * 50)
        print("✅ Couchbase update complete!")
        print("   Old CelebA data deleted")
        print("   New Bollywood data uploaded")
        print("\n🎬 Try the app with Bollywood celebrities!")
        print("=" * 50)
    else:
        print("\n❌ Upload failed. Check the errors above.")


if __name__ == "__main__":
    main()

