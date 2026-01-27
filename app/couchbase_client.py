"""
Couchbase client for vector search operations.
"""

import os
from typing import Optional
from datetime import timedelta
from dotenv import load_dotenv
import numpy as np

from couchbase.cluster import Cluster
from couchbase.options import ClusterOptions, SearchOptions
from couchbase.auth import PasswordAuthenticator
from couchbase.search import SearchRequest
from couchbase.vector_search import VectorQuery, VectorSearch

# Load environment variables
load_dotenv()

# Configuration
CB_HOST = os.getenv("COUCHBASE_HOST", "localhost").replace("couchbases://", "").replace("couchbase://", "")
CB_USERNAME = os.getenv("COUCHBASE_USERNAME", "Administrator")
CB_PASSWORD = os.getenv("COUCHBASE_PASSWORD", "password")
CB_BUCKET = os.getenv("COUCHBASE_BUCKET", "celebrities")
CB_SCOPE = os.getenv("COUCHBASE_SCOPE", "face_data")
CB_COLLECTION = os.getenv("COUCHBASE_COLLECTION", "embeddings")
CB_INDEX = os.getenv("COUCHBASE_INDEX", "celebrity_face_index")

# Singleton cluster connection
_cluster: Optional[Cluster] = None


def get_cluster() -> Cluster:
    """Get or create Couchbase cluster connection."""
    global _cluster
    
    if _cluster is None:
        print(f"🔗 Connecting to Couchbase Capella at {CB_HOST}...")
        auth = PasswordAuthenticator(CB_USERNAME, CB_PASSWORD)
        options = ClusterOptions(auth)
        options.apply_profile('wan_development')
        
        # Use couchbases:// for Capella (SSL required)
        connection_string = f"couchbases://{CB_HOST}"
        _cluster = Cluster(connection_string, options)
        _cluster.wait_until_ready(timedelta(seconds=30))
        print("✓ Connected to Couchbase Capella")
    
    return _cluster


def search_similar_faces(embedding: np.ndarray, top_k: int = 5, gender_filter: str = None) -> list[dict]:
    """
    Search for similar celebrity faces using vector search.
    
    Args:
        embedding: 512-dim normalized face embedding
        top_k: Number of results to return
        gender_filter: Optional filter - "male", "female", or None for all
        
    Returns:
        List of matches with celebrity info and similarity scores
    """
    cluster = get_cluster()
    
    # Convert numpy array to list for the query
    embedding_list = embedding.tolist()
    
    # Create vector search query
    vector_query = VectorQuery(
        "embedding",
        embedding_list,
        num_candidates=top_k * 4  # Get more candidates when filtering
    )
    
    # Create search request with vector search (SDK 4.x API)
    search_request = SearchRequest.create(VectorSearch.from_vector_query(vector_query))
    
    scope = cluster.bucket(CB_BUCKET).scope(CB_SCOPE)
    
    # Execute search with SearchOptions
    result = scope.search(
        CB_INDEX,
        search_request,
        SearchOptions(limit=top_k * 4 if gender_filter else top_k)
    )
    
    # Process results
    matches = []
    collection = scope.collection(CB_COLLECTION)
    
    for row in result.rows():
        # Get the full document
        doc_id = row.id
        
        # Fetch document to get celebrity details
        try:
            doc = collection.get(doc_id)
            content = doc.content_as[dict]
            
            # Get gender from document
            doc_gender = content.get("gender", "unknown")
            
            # Apply gender filter if specified
            if gender_filter and doc_gender != gender_filter:
                continue
            
            match = {
                "celebrity_id": content.get("celebrity_id"),
                "celebrity_name": content.get("celebrity_name", f"Celebrity_{content.get('celebrity_id', 'Unknown')}"),
                "filename": content.get("filename"),
                "gender": doc_gender,
                "similarity_score": float(row.score),
                "similarity_percent": round(float(row.score) * 100, 1)
            }
            matches.append(match)
            
            # Stop if we have enough matches after filtering
            if len(matches) >= top_k:
                break
                
        except Exception as e:
            print(f"Error fetching doc {doc_id}: {e}")
            continue
    
    # Sort by similarity score (descending)
    matches.sort(key=lambda x: x["similarity_score"], reverse=True)
    
    return matches[:top_k]


def get_celebrity_by_id(celebrity_id: int) -> Optional[dict]:
    """Get celebrity info by ID."""
    cluster = get_cluster()
    
    scope = cluster.bucket(CB_BUCKET).scope(CB_SCOPE)
    
    query = f"""
        SELECT celebrity_id, celebrity_name, filename
        FROM `{CB_COLLECTION}`
        WHERE celebrity_id = $celeb_id
        LIMIT 1
    """
    
    result = scope.query(query, celeb_id=celebrity_id)
    
    for row in result:
        return row
    
    return None


def health_check() -> dict:
    """Check Couchbase connection health."""
    try:
        cluster = get_cluster()
        bucket = cluster.bucket(CB_BUCKET)
        
        # Try a simple operation
        ping_result = bucket.ping()
        
        return {
            "status": "healthy",
            "bucket": CB_BUCKET,
            "scope": CB_SCOPE,
            "collection": CB_COLLECTION
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e)
        }

