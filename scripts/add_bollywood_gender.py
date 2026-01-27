#!/usr/bin/env python3
"""
Add gender to Bollywood celebrity documents in Couchbase.
"""

import os
from pathlib import Path
from datetime import timedelta
from dotenv import load_dotenv
import pandas as pd
from tqdm import tqdm

from couchbase.cluster import Cluster
from couchbase.options import ClusterOptions
from couchbase.auth import PasswordAuthenticator
from couchbase.subdocument import upsert

load_dotenv()

# Bollywood celebrity gender mapping (manually curated)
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

# Couchbase config
CB_HOST = os.getenv("COUCHBASE_HOST", "localhost").replace("couchbases://", "").replace("couchbase://", "")
CB_USERNAME = os.getenv("COUCHBASE_USERNAME")
CB_PASSWORD = os.getenv("COUCHBASE_PASSWORD")
CB_BUCKET = os.getenv("COUCHBASE_BUCKET", "celebrities")
CB_SCOPE = os.getenv("COUCHBASE_SCOPE", "scope")
CB_COLLECTION = os.getenv("COUCHBASE_COLLECTION", "celeb")

DATA_DIR = Path(__file__).parent.parent / "data"


def get_gender(celebrity_name: str) -> str:
    """Determine gender from celebrity name."""
    if celebrity_name in MALE_CELEBRITIES:
        return "male"
    elif celebrity_name in FEMALE_CELEBRITIES:
        return "female"
    else:
        return "unknown"


def main():
    print("🎬 Adding gender to Bollywood celebrities")
    print("=" * 50)
    
    # Connect to Couchbase
    print(f"🔗 Connecting to Couchbase...")
    auth = PasswordAuthenticator(CB_USERNAME, CB_PASSWORD)
    options = ClusterOptions(auth)
    options.apply_profile('wan_development')
    cluster = Cluster(f"couchbases://{CB_HOST}", options)
    cluster.wait_until_ready(timedelta(seconds=30))
    print("✓ Connected!")
    
    # Load metadata
    metadata_path = DATA_DIR / "bollywood_embeddings" / "embeddings_metadata.csv"
    metadata_df = pd.read_csv(metadata_path)
    
    collection = cluster.bucket(CB_BUCKET).scope(CB_SCOPE).collection(CB_COLLECTION)
    
    # Update documents
    print(f"\n📤 Updating {len(metadata_df)} documents with gender...")
    
    success = 0
    male_count = 0
    female_count = 0
    
    for _, row in tqdm(metadata_df.iterrows(), total=len(metadata_df)):
        try:
            doc_id = f"bollywood_{row['celebrity_id']}_{row['filename'].split('.')[0]}"
            gender = get_gender(row['celebrity_name'])
            
            collection.mutate_in(doc_id, [upsert("gender", gender)])
            success += 1
            
            if gender == "male":
                male_count += 1
            elif gender == "female":
                female_count += 1
                
        except Exception as e:
            pass
    
    print(f"\n✅ Updated {success} documents")
    print(f"   👨 Male: {male_count}")
    print(f"   👩 Female: {female_count}")
    print("=" * 50)


if __name__ == "__main__":
    main()

