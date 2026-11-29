import pandas as pd
import requests
import json
import os
import sys
import time
import re
from datetime import datetime

sys.path.insert(0, os.path.abspath("."))

from src.data.tmdb_matching import (
    extract_year,
    is_plausible_match,
    score_candidate,
    title_variations,
)

# Config
API_KEY = os.environ["TMDB_API_KEY"]
CONSOLIDATED_FILE = "data/processed/netflix_top10_consolidated.csv"
CACHE_FILE = "data/cache/tmdb_cache.json"
OUTPUT_FILE = "data/processed/netflix_top10_with_countries.csv"
REPORT_FILE = "results/matching_verification_report.csv"

# Top missing titles manual map
MANUAL_MAP = {
    "The Great British Baking Show": "The Great British Bake Off",
    "The Roast of Tom Brady": "The Roast of Tom Brady", 
    "CoComelon Lane": "CoComelon Lane",
    "Kevin Hart: The Kennedy Center Mark Twain Prize for American Humor": "Kevin Hart: The Kennedy Center Mark Twain Prize for American Humor",
    "Spider-Man: No Way Home (Extended Version)": "Spider-Man: No Way Home",
}

def load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r') as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_cache(cache):
    with open(CACHE_FILE, 'w') as f:
        json.dump(cache, f, indent=2)

def search_tmdb(query, category, year=None):
    is_movie = 'Films' in category
    types_to_try = ['movie', 'tv'] if is_movie else ['tv', 'movie']

    best_match = None

    for t_type in types_to_try:
        url = f"https://api.themoviedb.org/3/search/{t_type}"
        params = {'api_key': API_KEY, 'query': query}
                
        try:
            resp = requests.get(url, params=params)
            if resp.status_code == 200:
                results = resp.json().get('results', [])[:8]
                for res in results:
                    candidate_title = res.get('title') or res.get('name') or ''
                    candidate_year = extract_year(res.get('release_date') or res.get('first_air_date'))
                    score = score_candidate(query, candidate_title, year, candidate_year, t_type == types_to_try[0])
                    if not is_plausible_match(query, candidate_title, year, candidate_year, score):
                        continue
                    candidate = {
                        'found': True,
                        'id': res['id'],
                        'title': candidate_title,
                        'countries': res.get('origin_country', []) if t_type == 'tv' else None,
                        'release_date': res.get('release_date') or res.get('first_air_date'),
                        'match_type': f"{t_type} (scored)",
                        'match_score': round(score, 2),
                    }
                    if best_match is None or candidate['match_score'] > best_match['match_score']:
                        best_match = candidate
            elif resp.status_code == 429:
                time.sleep(2)
        except Exception as e:
            print(f"Error: {e}")

    if best_match and best_match['match_type'].startswith('movie'):
        det_url = f"https://api.themoviedb.org/3/movie/{best_match['id']}?api_key={API_KEY}"
        d_resp = requests.get(det_url)
        if d_resp.status_code == 200:
            best_match['countries'] = [c['iso_3166_1'] for c in d_resp.json().get('production_countries', [])]
        else:
            return {'found': False}

    return best_match or {'found': False}

def main():
    print("Loading data...")
    df = pd.read_csv(CONSOLIDATED_FILE)
    cache = load_cache()
    
    # 1. Identify Missing
    print("Identifying missing data...")
    # Get all unique title/cat
    unique_items = df[['show_title', 'category']].drop_duplicates()
    
    # Find ones not in cache OR in cache but not found
    missing = []
    
    for _, row in unique_items.iterrows():
        key = f"{row['show_title']}|{row['category']}"
        if key not in cache or not cache[key].get('found'):
            # Calculate First Seen Year
            # Filter df for this title (slow? optimized via group maybe better but this is okay for verification)
            # Optimization: Pre-calculate first seen years map
            missing.append(row)
            
    print(f"Total Missing: {len(missing)}")
    
    # Pre-calc years for missing
    print("Calculating First Seen Years...")
    # This is heavy. Let's group by show_title first.
    df['week'] = pd.to_datetime(df['week'])
    first_seen_map = df.groupby('show_title')['week'].min().dt.year.to_dict()
    
    verification_log = []
    
    updated_count = 0
    
    for _, row in pd.DataFrame(missing).iterrows():
        title = row['show_title']
        category = row['category']
        cache_key = f"{title}|{category}"
        
        # Determine year
        year = first_seen_map.get(title)
        
        # Strategy 1: Manual Map
        query_title = MANUAL_MAP.get(title, title)
        
        # Strategy 2: Clean Smart
        variations = title_variations(query_title)
            
        found_res = None
        
        for v in variations:
            if not v: continue
            res = search_tmdb(v, category, year)
            if res['found']:
                found_res = res
                found_res['search_query'] = v
                break
                
        if found_res:
            cache[cache_key] = found_res
            updated_count += 1
            
            # Log
            verification_log.append({
                'Original Title': title,
                'Matched Title': found_res['title'],
                'Netflix Year': year,
                'TMDB Date': found_res.get('release_date'),
                'Match Type': found_res['match_type'],
                'Match Score': found_res.get('match_score'),
                'Countries': ",".join(found_res.get('countries', []))
            })
            
            print(f"[FIXED] {title} -> {found_res['title']} ({year})")
        else:
            print(f"[FAILED] {title} ({year})")
            # Mark as not found (again) to avoid re-fetch if we wanted, 
            # but for now we leave it so we can re-try later.
            
        time.sleep(0.25)
        
        if updated_count % 10 == 0:
            save_cache(cache)
            
    save_cache(cache)
    print(f"Fixed {updated_count} items.")
    
    # Save Report
    pd.DataFrame(verification_log).to_csv(REPORT_FILE, index=False)
    print(f"Report saved to {REPORT_FILE}")

    # Re-generate enriched CSV
    print("Regenerating enriched CSV...")
    def get_countries(row):
        key = f"{row['show_title']}|{row['category']}"
        if key in cache:
            item = cache[key]
            if item.get('found') and item.get('countries'):
                return ",".join(item['countries'])
        return None

    df['origin_country'] = df.apply(get_countries, axis=1)
    df.to_csv(OUTPUT_FILE, index=False)

if __name__ == "__main__":
    main()
