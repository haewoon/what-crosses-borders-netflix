import pandas as pd
import requests
import time
import os
import json
import shutil
import sys

INPUT_FILE = 'data/external/steam_raw_quarterly.csv'
METADATA_FILE = 'data/external/steam_app_metadata.csv'
API_URL = "https://store.steampowered.com/api/appdetails?appids={}"

def get_app_details(app_id):
    """
    Fetch app details from Steam Store API.
    Returns a dictionary with Developers and Publishers.
    """
    try:
        response = requests.get(API_URL.format(app_id), timeout=10)
        
        # Handle Rate Limiting
        if response.status_code == 429:
            print(f"Rate limit hit for {app_id}. Sleeping 60s...")
            time.sleep(60)
            return get_app_details(app_id) # Retry
            
        if response.status_code != 200:
            print(f"Failed to fetch {app_id}: Status {response.status_code}")
            return None

        try:
            data = response.json()
        except json.JSONDecodeError:
            print(f"Invalid JSON for {app_id}")
            return None

        if data and str(app_id) in data and data[str(app_id)]['success']:
            app_data = data[str(app_id)]['data']
            developers = app_data.get('developers', [])
            publishers = app_data.get('publishers', [])
            return {
                'AppID': app_id,
                'Developers': '|'.join(developers) if developers else '',
                'Publishers': '|'.join(publishers) if publishers else '',
                'Success': True
            }
        else:
            # App might be removed or invalid
             return {'AppID': app_id, 'Developers': '', 'Publishers': '', 'Success': False}

    except Exception as e:
        print(f"Error fetching {app_id}: {e}")
        return None

def main():
    print("Starting Steam Metadata Fetcher...")
    
    # 1. Load existing metadata to avoid refetching
    if os.path.exists(METADATA_FILE):
        try:
            meta_df = pd.read_csv(METADATA_FILE, dtype={'AppID': str})
            existing_ids = set(meta_df['AppID'])
            print(f"Loaded {len(existing_ids)} existing metadata records.")
        except Exception as e:
            print(f"Error reading existing metadata: {e}")
            existing_ids = set()
    else:
        print("No existing metadata file found. Creating new.")
        # Create file with header
        pd.DataFrame(columns=['AppID', 'Developers', 'Publishers', 'Success']).to_csv(METADATA_FILE, index=False)
        existing_ids = set()

    # 2. Load raw data safely
    if not os.path.exists(INPUT_FILE):
        print(f"Input file {INPUT_FILE} not found.")
        return

    # Copy input file to temp to avoid conflict with running scraper
    temp_input = INPUT_FILE + '.fetching.tmp'
    try:
        shutil.copy(INPUT_FILE, temp_input)
        # Read with dtype str for AppID to handle 'N/A' or mixed types
        df = pd.read_csv(temp_input, dtype={'AppID': str})
    except Exception as e:
        print(f"Error loading input file: {e}")
        if os.path.exists(temp_input):
            os.remove(temp_input)
        return
    finally:
        if os.path.exists(temp_input):
            os.remove(temp_input)

    # 3. Identify missing AppIDs
    # Filter out invalid AppIDs (NaN, 'N/A')
    valid_ids_mask = df['AppID'].notna() & (df['AppID'] != 'N/A')
    current_ids = set(df.loc[valid_ids_mask, 'AppID'])
    
    missing_ids = list(current_ids - existing_ids)
    print(f"Found {len(missing_ids)} new AppIDs to fetch.")
    
    if not missing_ids:
        print("No new metadata to fetch.")
        return

    # 4. Fetch loop
    new_data = []
    save_interval = 10
    
    for i, app_id in enumerate(missing_ids):
        print(f"[{i+1}/{len(missing_ids)}] Fetching {app_id}...", end=" ", flush=True)
        
        details = get_app_details(app_id)
        
        if details:
            print("OK")
            new_data.append(details)
        else:
            print("Failed")
        
        # Rate limit (Polite: 1.5s delay)
        time.sleep(1.5)
        
        # Save periodically
        if len(new_data) >= save_interval:
            print("Saving chunk...")
            chunk_df = pd.DataFrame(new_data)
            chunk_df.to_csv(METADATA_FILE, mode='a', header=False, index=False)
            new_data = []

    # Final save
    if new_data:
        print("Saving final chunk...")
        chunk_df = pd.DataFrame(new_data)
        chunk_df.to_csv(METADATA_FILE, mode='a', header=False, index=False)

    print("Metadata fetch complete for current batch.")

if __name__ == "__main__":
    main()
