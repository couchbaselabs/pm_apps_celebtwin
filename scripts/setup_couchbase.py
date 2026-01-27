#!/usr/bin/env python3
"""
Setup Couchbase bucket and vector search index for celebrity embeddings.
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import timedelta
from dotenv import load_dotenv
import numpy as np
import pandas as pd
from tqdm import tqdm

# Couchbase imports
from couchbase.cluster import Cluster
from couchbase.options import ClusterOptions
from couchbase.auth import PasswordAuthenticator
from couchbase.management.buckets import BucketSettings, BucketType
from couchbase.exceptions import BucketAlreadyExistsException, ScopeAlreadyExistsException, CollectionAlreadyExistsException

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

EMBEDDING_DIM = 512


def connect_to_couchbase() -> Cluster:
    """Connect to Couchbase Capella cluster."""
    print(f"🔗 Connecting to Couchbase Capella at {CB_HOST}...")
    
    auth = PasswordAuthenticator(CB_USERNAME, CB_PASSWORD)
    options = ClusterOptions(auth)
    options.apply_profile('wan_development')
    
    # Use couchbases:// for Capella (SSL required)
    connection_string = f"couchbases://{CB_HOST}"
    cluster = Cluster(connection_string, options)
    
    # Wait for cluster to be ready (longer timeout for cloud)
    cluster.wait_until_ready(timedelta(seconds=30))
    
    print("✓ Connected to Couchbase Capella")
    return cluster


def create_bucket(cluster: Cluster):
    """Verify the bucket exists (must be created in Capella UI first)."""
    print(f"\n📦 Checking bucket: {CB_BUCKET}")
    
    try:
        # For Capella, bucket must be created via UI
        # Just verify it exists by trying to access it
        bucket = cluster.bucket(CB_BUCKET)
        bucket.default_collection().exists("test_connection")
        print(f"✓ Bucket exists: {CB_BUCKET}")
    except Exception as e:
        print(f"⚠️  Could not access bucket '{CB_BUCKET}'")
        print(f"   Please create it in Capella UI first!")
        print(f"   Error: {e}")
        raise


def create_scope_and_collection(cluster: Cluster):
    """Create scope and collection for celebrity data."""
    bucket = cluster.bucket(CB_BUCKET)
    collection_manager = bucket.collections()
    
    scope_name = CB_SCOPE
    collection_name = CB_COLLECTION
    
    print(f"\n📁 Setting up scope: {scope_name}, collection: {collection_name}")
    
    try:
        collection_manager.create_scope(scope_name)
        print(f"✓ Created scope: {scope_name}")
        time.sleep(1)
    except ScopeAlreadyExistsException:
        print(f"✓ Scope already exists: {scope_name}")
    
    try:
        from couchbase.management.collections import CollectionSpec
        collection_manager.create_collection(CollectionSpec(collection_name, scope_name))
        print(f"✓ Created collection: {collection_name}")
        time.sleep(1)
    except CollectionAlreadyExistsException:
        print(f"✓ Collection already exists: {collection_name}")
    
    return scope_name, collection_name


def create_vector_index(cluster: Cluster, scope_name: str, collection_name: str):
    """Create vector search index for face embeddings."""
    print(f"\n🔍 Creating vector search index...")
    
    # Vector index definition for Couchbase 7.6+
    index_name = "celebrity_face_index"
    
    # The index definition for FTS with vector search
    index_definition = {
        "type": "fulltext-index",
        "name": index_name,
        "sourceType": "gocbcore",
        "sourceName": CB_BUCKET,
        "planParams": {
            "maxPartitionsPerPIndex": 1024,
            "indexPartitions": 1
        },
        "params": {
            "doc_config": {
                "docid_prefix_delim": "",
                "docid_regexp": "",
                "mode": "scope.collection.type_field",
                "type_field": "type"
            },
            "mapping": {
                "analysis": {},
                "default_analyzer": "standard",
                "default_datetime_parser": "dateTimeOptional",
                "default_field": "_all",
                "default_mapping": {
                    "dynamic": False,
                    "enabled": False
                },
                "default_type": "_default",
                "docvalues_dynamic": False,
                "index_dynamic": False,
                "store_dynamic": False,
                "type_field": "_type",
                "types": {
                    f"{scope_name}.{collection_name}": {
                        "dynamic": False,
                        "enabled": True,
                        "properties": {
                            "embedding": {
                                "enabled": True,
                                "dynamic": False,
                                "fields": [
                                    {
                                        "dims": EMBEDDING_DIM,
                                        "index": True,
                                        "name": "embedding",
                                        "similarity": "dot_product",
                                        "type": "vector",
                                        "vector_index_optimized_for": "recall"
                                    }
                                ]
                            },
                            "celebrity_id": {
                                "enabled": True,
                                "dynamic": False,
                                "fields": [
                                    {
                                        "index": True,
                                        "name": "celebrity_id",
                                        "type": "number"
                                    }
                                ]
                            },
                            "celebrity_name": {
                                "enabled": True,
                                "dynamic": False,
                                "fields": [
                                    {
                                        "index": True,
                                        "name": "celebrity_name",
                                        "type": "text"
                                    }
                                ]
                            }
                        }
                    }
                }
            },
            "store": {
                "indexType": "scorch",
                "segmentVersion": 16
            }
        },
        "sourceParams": {}
    }
    
    # Save index definition for manual creation if needed
    index_path = DATA_DIR / "vector_index_definition.json"
    with open(index_path, 'w') as f:
        json.dump(index_definition, f, indent=2)
    print(f"✓ Saved index definition to {index_path}")
    
    print("""
⚠️  IMPORTANT: Vector Index Creation
=====================================
Couchbase vector indexes need to be created via the Couchbase UI or REST API.

Option 1: Using Couchbase UI
---------------------------
1. Go to Couchbase UI → Search → Add Index
2. Import the index definition from: data/vector_index_definition.json

Option 2: Using curl (REST API)
------------------------------
curl -XPUT -H "Content-Type: application/json" \\
  -u {username}:{password} \\
  http://{host}:8094/api/bucket/{bucket}/scope/{scope}/index/{index_name} \\
  -d @data/vector_index_definition.json

Replace placeholders with your values.
""")


def load_embeddings_to_couchbase(cluster: Cluster, scope_name: str, collection_name: str):
    """Load celebrity embeddings into Couchbase."""
    print(f"\n📤 Loading embeddings to Couchbase...")
    
    # Check for embeddings
    embeddings_path = EMBEDDINGS_DIR / "embeddings.npy"
    metadata_path = EMBEDDINGS_DIR / "embeddings_metadata.csv"
    names_path = DATA_DIR / "celebrity_names.csv"
    
    if not embeddings_path.exists():
        print(f"❌ Embeddings not found at {embeddings_path}")
        print("   Run 'python scripts/generate_embeddings.py' first")
        return
    
    # Load data
    embeddings = np.load(embeddings_path)
    metadata_df = pd.read_csv(metadata_path)
    
    # Load celebrity names if available
    celeb_names = {}
    if names_path.exists():
        names_df = pd.read_csv(names_path)
        celeb_names = dict(zip(names_df["celebrity_id"], names_df["name"]))
    
    print(f"✓ Loaded {len(embeddings)} embeddings")
    
    # Get collection
    bucket = cluster.bucket(CB_BUCKET)
    scope = bucket.scope(scope_name)
    collection = scope.collection(collection_name)
    
    # Insert documents
    success_count = 0
    error_count = 0
    
    for idx, row in tqdm(metadata_df.iterrows(), total=len(metadata_df), desc="Uploading"):
        try:
            doc_id = f"celeb_{row['celebrity_id']}_{row['filename'].replace('.jpg', '')}"
            
            # Get embedding and convert to list
            embedding_idx = row["embedding_idx"]
            embedding = embeddings[embedding_idx].tolist()
            
            # Create document
            doc = {
                "type": "celebrity_face",
                "celebrity_id": int(row["celebrity_id"]),
                "celebrity_name": celeb_names.get(int(row["celebrity_id"]), f"Celebrity_{row['celebrity_id']:05d}"),
                "filename": row["filename"],
                "embedding": embedding
            }
            
            collection.upsert(doc_id, doc)
            success_count += 1
            
        except Exception as e:
            error_count += 1
            if error_count <= 5:  # Only print first 5 errors
                print(f"Error inserting {row['filename']}: {e}")
    
    print(f"\n✓ Uploaded {success_count} documents")
    if error_count > 0:
        print(f"⚠️  {error_count} documents failed")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Setup Couchbase for celebrity embeddings")
    parser.add_argument("--skip-upload", action="store_true",
                        help="Skip uploading embeddings")
    parser.add_argument("--upload-only", action="store_true",
                        help="Only upload embeddings (skip bucket/index creation)")
    args = parser.parse_args()
    
    print("🌟 Couchbase Setup for Celebrity Lookalike App")
    print("="*50)
    print(f"Host: {CB_HOST}")
    print(f"Bucket: {CB_BUCKET}")
    print("="*50)
    
    # Connect
    cluster = connect_to_couchbase()
    
    if not args.upload_only:
        # Create bucket
        create_bucket(cluster)
        
        # Create scope and collection
        scope_name, collection_name = create_scope_and_collection(cluster)
        
        # Create vector index definition
        create_vector_index(cluster, scope_name, collection_name)
    else:
        scope_name = CB_SCOPE
        collection_name = CB_COLLECTION
    
    # Load embeddings
    if not args.skip_upload:
        load_embeddings_to_couchbase(cluster, scope_name, collection_name)
    
    print("\n" + "="*50)
    print("✅ Couchbase setup complete!")
    print("\nNext step: Run 'uvicorn app.main:app --reload'")
    print("="*50)


if __name__ == "__main__":
    main()

