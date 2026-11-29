"""Join the Netflix country Top-10 file with the global file's language labels.

Run from the repository root:
    python src/data/process_netflix_data.py [--end-week YYYY-MM-DD]

The paper uses weeks up to 2026-01-04 (the default). Netflix keeps appending weeks to the
downloadable files, so a fresh download is cut at this week to match the paper's panel.
"""
import argparse
import os

import pandas as pd

# Paths
RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
GLOBAL_FILE = os.path.join(RAW_DIR, "all-weeks-global.xlsx")
COUNTRY_FILE = os.path.join(RAW_DIR, "all-weeks-countries.xlsx")
OUTPUT_FILE = os.path.join(PROCESSED_DIR, "netflix_top10_consolidated.csv")

os.makedirs(PROCESSED_DIR, exist_ok=True)

END_WEEK = "2026-01-04"


def load_data(end_week=END_WEEK):
    print("Loading datasets...")
    df_global = pd.read_excel(GLOBAL_FILE)
    df_country = pd.read_excel(COUNTRY_FILE)

    # Standardize column names (strip whitespace just in case)
    df_global.columns = df_global.columns.str.strip()
    df_country.columns = df_country.columns.str.strip()

    cutoff = pd.Timestamp(end_week)
    df_global = df_global[pd.to_datetime(df_global["week"]) <= cutoff].copy()
    df_country = df_country[pd.to_datetime(df_country["week"]) <= cutoff].copy()
    print(f"Keeping weeks up to {cutoff.date()}")

    return df_global, df_country

def create_metadata_map(df_global):
    """
    Creates a mapping from Title -> Language Category (English/Non-English)
    Using 'category' column which contains: 'Films (English)', 'Films (Non-English)', etc.
    """
    # Create a simplified language flag: 'English' or 'Non-English'
    # We map (Title, Type) -> Language
    # Type is 'Films' or 'TV'
    
    # Extract base type and language
    # Global categories: 'Films (English)', 'Films (Non-English)', 'TV (English)', 'TV (Non-English)'
    
    meta_map = {}
    
    for _, row in df_global.iterrows():
        cat = row['category']
        title = row['show_title'] # Main identifier
        
        if 'English' in cat and 'Non-English' not in cat:
            lang = 'English'
        elif 'Non-English' in cat:
            lang = 'Non-English'
        else:
            continue # Should not happen based on inspection
            
        # Determine type
        if 'Films' in cat:
            ctype = 'Films'
        else:
            ctype = 'TV'
            
        key = (title, ctype)
        # Prioritize keeping it if we have it. 
        # Note: A title *could* theoretically be in both if it was misclassified or changed? Unlikely.
        meta_map[key] = lang
        
    print(f"Created metadata map with {len(meta_map)} unique titles.")
    return meta_map

def process_country_data(df_country, meta_map):
    print("Enriching country data...")
    
    def get_language(row):
        # Category in country is 'Films' or 'TV'
        ctype = row['category'] 
        if ctype not in ['Films', 'TV']:
            # Handle potential 'Films (English)' if the file changes format?
            # But we saw it is just 'Films'/'TV'
            if 'Films' in ctype: ctype = 'Films'
            elif 'TV' in ctype: ctype = 'TV'
        
        title = row['show_title']
        key = (title, ctype)
        
        return meta_map.get(key, 'Unknown')

    df_country['language_type'] = df_country.apply(get_language, axis=1)
    
    # Calculate coverage stats
    total = len(df_country)
    unknown = len(df_country[df_country['language_type'] == 'Unknown'])
    print(f"Total Rows: {total}")
    print(f"Matched Language: {total - unknown} ({((total-unknown)/total)*100:.1f}%)")
    print(f"Unknown Language: {unknown} ({(unknown/total)*100:.1f}%)")
    
    return df_country

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--end-week", default=END_WEEK, help="last week to keep (default: %(default)s)")
    args = parser.parse_args()
    if not os.path.exists(GLOBAL_FILE) or not os.path.exists(COUNTRY_FILE):
        print("Data files not found.")
        return

    df_global, df_country = load_data(args.end_week)
    meta_map = create_metadata_map(df_global)
    df_final = process_country_data(df_country, meta_map)
    
    print(f"Saving to {OUTPUT_FILE}...")
    df_final.to_csv(OUTPUT_FILE, index=False)
    print("Done.")

if __name__ == "__main__":
    main()
