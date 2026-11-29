import pandas as pd
import numpy as np
import os
import sys

# Constants
INPUT_DATA = "data/processed/netflix_top10_with_countries.csv"
OUTPUT_METRICS = "results/trend_metrics.csv"
GLOBAL_HIT_MIN_WEEKS = 2  # A title must be in Global Top 10 for at least 2 weeks to be a "Hit"

def log(msg):
    print(msg)
    sys.stdout.flush()

def compute_trends():
    os.makedirs("results", exist_ok=True)
    
    log("Loading data...")
    df = pd.read_csv(INPUT_DATA)
    
    # 1. Construct Proxy Global Top 10
    # Score = 11 - rank. Sum scores by week/title.
    log("Constructing Global Top 10 Proxy...")
    df['score'] = 11 - df['weekly_rank']
    
    # Aggregate scores
    global_scores = df.groupby(['week', 'show_title'])['score'].sum().reset_index()
    
    # Get Global Top 10 per week
    # Sort by week, score (desc)
    global_scores = global_scores.sort_values(['week', 'score'], ascending=[True, False])
    
    # Rank within week
    global_scores['global_rank'] = global_scores.groupby('week').cumcount() + 1
    
    # Filter to Top 10
    global_top10 = global_scores[global_scores['global_rank'] <= 10].copy()
    
    # Create Sets for Similarity
    # week -> set(titles)
    global_sets = global_top10.groupby('week')['show_title'].apply(set).to_dict()
    
    # Create First Appearance Map for Global Hits
    # Identify titles that are "Global Hits" (appear often enough)
    title_counts = global_top10['show_title'].value_counts()
    global_hits = set(title_counts[title_counts >= GLOBAL_HIT_MIN_WEEKS].index)
    
    # Map: Title -> First Week Index (to handle date math, we convert weeks to sorting index)
    unique_weeks = sorted(df['week'].unique())
    week_map = {w: i for i, w in enumerate(unique_weeks)}
    
    # Get first global week index for hits
    global_first_appearance = {}
    for title in global_hits:
        rows = global_top10[global_top10['show_title'] == title]
        min_week = rows['week'].min()
        global_first_appearance[title] = week_map[min_week]
        
    log(f"Identified {len(global_hits)} Global Hits (min {GLOBAL_HIT_MIN_WEEKS} weeks).")

    # Origin set per title (union of the comma-separated origin codes over its rows).
    # Reception signals use foreign global hits only: for each market, global hits
    # whose origins include that market are excluded from coverage and lag.
    def parse_origins(s):
        if pd.isna(s):
            return set()
        return {x.strip() for x in str(s).split(',') if x.strip()}

    title_origins = (
        df.groupby('show_title')['origin_country']
        .apply(lambda s: set().union(*[parse_origins(x) for x in s]))
        .to_dict()
    )
    country_iso = df.groupby('country_name')['country_iso2'].first().to_dict()

    # 2. Analyze Each Country
    countries = df['country_name'].unique()
    results = []

    log("Analyzing countries...")
    for country in countries:
        c_df = df[df['country_name'] == country]
        iso = country_iso.get(country)
        foreign_first_appearance = {
            t: idx for t, idx in global_first_appearance.items()
            if iso not in title_origins.get(t, set())
        }
        
        # A. Similarity (Jaccard)
        # c_sets: week -> set(titles)
        c_sets = c_df.groupby('week')['show_title'].apply(set).to_dict()
        
        jaccard_scores = []
        for week, g_set in global_sets.items():
            if week in c_sets:
                c_set = c_sets[week]
                # Jaccard
                intersection = len(g_set.intersection(c_set))
                union = len(g_set.union(c_set))
                score = intersection / union if union > 0 else 0
                jaccard_scores.append(score)
            else:
                # If country missing data for this week, skip or 0? 
                # Assuming complete data for now based on README
                pass
                
        avg_similarity = np.mean(jaccard_scores) if jaccard_scores else 0
        
        # B. Lag Analysis (Days to Global)
        # Find first appearance of Global Hits in this country
        c_first_appearance = c_df[c_df['show_title'].isin(global_hits)].groupby('show_title')['week'].min()
        
        lags = []
        for title, first_g_idx in foreign_first_appearance.items():
            if title in c_first_appearance:
                c_week = c_first_appearance[title]
                c_idx = week_map[c_week]
                
                # Lag = Country - Global
                # Negative = Early, Positive = Late
                lag = c_idx - first_g_idx
                lags.append(lag)
                
        avg_lag = np.mean(lags) if lags else 0
        n_foreign = len(foreign_first_appearance)
        hit_coverage = len(lags) / n_foreign if n_foreign else 0

        results.append({
            'Country': country,
            'Similarity': avg_similarity,
            'Lag': avg_lag,
            'Hit_Coverage': hit_coverage,
            'N_Foreign_Global_Hits': n_foreign
        })
        
    # Save Results
    res_df = pd.DataFrame(results)
    res_df.to_csv(OUTPUT_METRICS, index=False)
    log(f"Saved trend metrics to {OUTPUT_METRICS}")
    print(res_df.sort_values('Similarity', ascending=False).head())
    print(res_df.sort_values('Lag', ascending=True).head())

if __name__ == "__main__":
    compute_trends()
