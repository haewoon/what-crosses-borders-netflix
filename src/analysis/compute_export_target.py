import pandas as pd
import os
import sys

INPUT_DATA = "data/processed/netflix_top10_with_countries.csv"
OUTPUT_FILE = "results/export_rates.csv"
MIN_WEEKS_FOR_HIT = 1 # Minimal threshold to be considered a "Hit" in local market

def log(msg):
    print(msg)
    sys.stdout.flush()

def compute_export_rates():
    log("Loading data...")
    df = pd.read_csv(INPUT_DATA)
    
    # Clean Origins
    # 'origin_country' column is comma separated ISO codes (e.g. "US, GB")
    # We need to map Titles to Origins.
    # Note: A title can have multiple origins. We count it for ALL origins.
    
    log("Identifying Local Hits...")
    
    # 1. Map Title -> Set of Origins
    # We do this by aggregating the 'origin_country' column for each title
    # (The column should be static per title, but safe to group)
    title_origins = df.groupby('show_title')['origin_country'].first()
    
    # 2. Identify "Local Hit" (Appeared in Origin's Top 10)
    # We explicitly check consumption rows.
    # Store: Origin -> Set(Titles that were hits in Origin)
    origin_local_hits = {} 
    
    # Helper: Pre-process origin list per title
    title_origin_list = {}
    for title, origin_str in title_origins.items():
        if pd.isna(origin_str): continue
        origins = [x.strip() for x in str(origin_str).split(',')]
        title_origin_list[title] = origins
        for o in origins:
            if o not in origin_local_hits:
                origin_local_hits[o] = set()

    # Iterate consumption to find hits
    # Assuming filtered df matches "Top 10" (it is Top 10 data)
    # Filter for min weeks? No, let's trust appearance.
    
    # Group by (Country, Title) -> Count Weeks?
    # Doing it simpler: Iterate all rows? No, GROUPBY.
    
    # Valid Top 10 Appearances
    # df is already Weekly Top 10.
    # Get distinct (Country, Title) pairs.
    country_title_pairs = df[['country_iso2', 'show_title']].drop_duplicates()
    
    # Build Lookups
    # Country -> Set of Titles appeared
    country_consumption = country_title_pairs.groupby('country_iso2')['show_title'].apply(set).to_dict()
    
    # 3. Populate Local Hits Sets
    for o in origin_local_hits.keys():
        # Check if title appeared in O (Domestic Hit)
        if o not in country_consumption: continue
        
        consumed_titles = country_consumption[o]
        
        # Determine which of 'consumed_titles' were PRODUCED by 'o'
        for title in consumed_titles:
            # Check if o is in title's origin list
            if title in title_origin_list and o in title_origin_list[title]:
                origin_local_hits[o].add(title)
                
    log(f"Identified Local Hits for {len(origin_local_hits)} origins.")
    # Example: US -> 500 hits. KR -> 200 hits.
    
    # 4. Compute Export Rates
    log("Computing Export Rates...")
    results = []
    
    # Only iterate Origins with meaningful output (> 10 hits?)
    sorted_origins = sorted([o for o in origin_local_hits.keys() if len(origin_local_hits[o]) >= 10])
    
    # Targets: All available countries
    targets = sorted(country_consumption.keys())
    
    for origin in sorted_origins:
        local_hit_set = origin_local_hits[origin]
        denom = len(local_hit_set)
        
        for target in targets:
            if origin == target: continue
            
            target_hits = country_consumption[target]
            
            # Intersection: Local Hits of Origin that appeared in Target
            intersection = local_hit_set.intersection(target_hits)
            count = len(intersection)
            
            rate = count / denom if denom > 0 else 0
            
            results.append({
                'Origin': origin,
                'Target': target,
                'Export_Success_Rate': rate,
                'Exported_Count': count,
                'Local_Hit_Count': denom
            })
            
    # Save
    out_df = pd.DataFrame(results)
    out_df.to_csv(OUTPUT_FILE, index=False)
    log(f"Saved {len(out_df)} pairs to {OUTPUT_FILE}")
    print(out_df.sort_values('Export_Success_Rate', ascending=False).head())

if __name__ == "__main__":
    compute_export_rates()
