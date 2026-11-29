import pandas as pd

CONSOLIDATED_FILE = "data/processed/netflix_top10_consolidated.csv"
ENRICHED_FILE = "data/processed/netflix_top10_with_countries.csv"

def verify_matching():
    print("Loading data...")
    df_all = pd.read_csv(CONSOLIDATED_FILE)
    df_enriched = pd.read_csv(ENRICHED_FILE)
    
    # 1. Total Unique Titles in Raw/Consolidated
    # Unique is defined by (show_title, category) usually, or just show_title if we are loose.
    # The previous stats script used 'show_title'.unique(), let's stay consistent but also check (show_title, category).
    
    unique_titles_raw = df_all['show_title'].nunique()
    print(f"Total Unique Titles (Raw): {unique_titles_raw}")
    
    # 2. Total Matched
    # In enriched file, check rows where origin_country is not NaN/empty
    # Note: enriched file might be 'netflix_top10_with_countries.csv'
    
    # Let's see how many unique titles in enriched file have an origin.
    # The enrichment script merges back to the full dataset? Or does it just save the cache?
    # Actually fetch_tmdb_data.py saves 'netflix_top10_with_countries.csv' which should correspond to the consolidated one.
    
    if 'origin_country' not in df_enriched.columns:
        print("Error: 'origin_country' column not found in enriched file.")
        return

    # Filter for valid origin
    # Some might be empty strings or 'Unknown'
    valid_enriched = df_enriched[df_enriched['origin_country'].notna() & (df_enriched['origin_country'] != '')]
    
    matched_titles = valid_enriched['show_title'].nunique()
    
    print(f"Total Matched Titles: {matched_titles}")
    print(f"Matching Rate: {matched_titles / unique_titles_raw * 100:.2f}%")
    
    # Let's see what is missing
    missing_titles = set(df_all['show_title'].unique()) - set(valid_enriched['show_title'].unique())
    print(f"Missing Titles Count: {len(missing_titles)}")
    print(f"Sample Missing: {list(missing_titles)[:10]}")

if __name__ == "__main__":
    verify_matching()
