import pandas as pd
import numpy as np
import os
import sys

# Constants
INPUT_DATA = "data/processed/netflix_top10_with_countries.csv"
INPUT_TRENDS = "results/trend_metrics.csv"
OUTPUT_FILE = "results/domestic_impact.csv"
SWEEP_FILE = "results/revision_appendix/domestic_share_threshold_sweep.csv"
SWEEP_THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]

def log(msg):
    print(msg)
    sys.stdout.flush()

def compute_domestic_impact():
    log("Loading data...")
    df = pd.read_csv(INPUT_DATA)
    
    # Check for Domestic Content
    # True if country_iso2 is in origin_country list
    def is_domestic(row):
        origin_str = str(row['origin_country'])
        current_iso = row['country_iso2']
        if pd.isna(origin_str) or pd.isna(current_iso):
            return False
        
        origins = [x.strip() for x in origin_str.split(',')]
        return current_iso in origins

    log("Calculating Domestic Self-Sufficiency...")
    df['is_domestic'] = df.apply(is_domestic, axis=1)
    
    # Aggregating by Country
    # domestic_share = sum(is_domestic) / count(*)
    domestic_stats = df.groupby('country_name').agg(
        Total_Slots=('show_title', 'count'),
        Domestic_Slots=('is_domestic', 'sum')
    ).reset_index()
    
    domestic_stats['Domestic_Share'] = domestic_stats['Domestic_Slots'] / domestic_stats['Total_Slots']
    
    # Merge with Lag Data
    log("Merging with Trend Metrics...")
    try:
        trends_df = pd.read_csv(INPUT_TRENDS)
        # trends_df has Columns: Country, Similarity, Lag, Hit_Coverage
    except FileNotFoundError:
        log("Trend metrics not found. Run compute_trend_correlations.py first.")
        return

    merged_df = pd.merge(domestic_stats, trends_df, left_on='country_name', right_on='Country', how='inner')
    
    # Save
    merged_df.to_csv(OUTPUT_FILE, index=False)
    log(f"Saved domestic impact metrics to {OUTPUT_FILE}")

    # Markets at or above each domestic-share cutoff (appendix threshold table)
    ranked = merged_df.sort_values('Domestic_Share', ascending=False)
    sweep = []
    for t in SWEEP_THRESHOLDS:
        markets = ranked.loc[ranked['Domestic_Share'] >= t, 'country_name'].tolist()
        sweep.append({'threshold': t, 'n_markets': len(markets), 'markets': ", ".join(markets)})
    os.makedirs(os.path.dirname(SWEEP_FILE), exist_ok=True)
    pd.DataFrame(sweep).to_csv(SWEEP_FILE, index=False)
    log(f"Saved domestic-share threshold sweep to {SWEEP_FILE}")
    
    # Quick Look at Top Domestic Producers
    print("\nTop 5 Domestic Producers:")
    print(merged_df.sort_values('Domestic_Share', ascending=False)[['country_name', 'Domestic_Share', 'Lag']].head(5))

if __name__ == "__main__":
    compute_domestic_impact()
