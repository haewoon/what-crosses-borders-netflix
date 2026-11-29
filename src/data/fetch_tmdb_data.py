import pandas as pd
import requests
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath("."))

from src.data.tmdb_matching import (
    extract_year,
    is_plausible_match,
    score_candidate,
    title_variations,
)

# Config
API_KEY = os.environ["TMDB_API_KEY"]
INPUT_FILE = "data/processed/netflix_top10_consolidated.csv"
CACHE_FILE = "data/cache/tmdb_cache.json"
OUTPUT_FILE = "data/processed/netflix_top10_with_countries.csv"

os.makedirs("data/cache", exist_ok=True)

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

def fetch_tmdb_data(titles_to_fetch, cache, first_seen_map):
    
    count = 0
    total = len(titles_to_fetch)
    
    for title, category in titles_to_fetch:
        cache_key = f"{title}|{category}"
        
        if cache_key in cache:
            continue
            
        is_movie = 'Films' in category
        primary_media = 'movie' if is_movie else 'tv'
        query_year = first_seen_map.get(title)
        
        try:
            best_candidate = None
            for query in title_variations(title):
                for media_type in ([primary_media, 'tv' if primary_media == 'movie' else 'movie']):
                    url = f"https://api.themoviedb.org/3/search/{media_type}"
                    resp = requests.get(url, params={'api_key': API_KEY, 'query': query})

                    if resp.status_code == 429:
                        print("Rate limit hit. Sleeping...")
                        time.sleep(5)
                        continue

                    if resp.status_code != 200:
                        continue

                    results = resp.json().get('results', [])[:8]
                    for res in results:
                        candidate_title = res.get('title') or res.get('name') or ''
                        candidate_year = extract_year(res.get('release_date') or res.get('first_air_date'))
                        score = score_candidate(
                            query,
                            candidate_title,
                            query_year,
                            candidate_year,
                            media_type == primary_media,
                        )
                        if not is_plausible_match(query, candidate_title, query_year, candidate_year, score):
                            continue
                        candidate = {
                            'media_type': media_type,
                            'id': res['id'],
                            'title': candidate_title,
                            'score': round(score, 2),
                            'query': query,
                            'release_date': res.get('release_date') or res.get('first_air_date'),
                            'countries': res.get('origin_country', []) if media_type == 'tv' else None,
                        }
                        if best_candidate is None or candidate['score'] > best_candidate['score']:
                            best_candidate = candidate

            if best_candidate:
                countries = best_candidate['countries']
                if best_candidate['media_type'] == 'movie':
                    det_url = f"https://api.themoviedb.org/3/movie/{best_candidate['id']}?api_key={API_KEY}"
                    det_resp = requests.get(det_url)
                    if det_resp.status_code == 200:
                        det_data = det_resp.json()
                        countries = [c['iso_3166_1'] for c in det_data.get('production_countries', [])]
                    else:
                        cache[cache_key] = {'found': False, 'error': 'detail_fetch_fail'}
                        count += 1
                        continue

                cache_entry = {
                    'found': True,
                    'countries': countries or [],
                    'id': best_candidate['id'],
                    'match_type': f"{best_candidate['media_type']} (scored)",
                    'match_score': best_candidate['score'],
                    'search_query': best_candidate['query'],
                }
                if best_candidate['media_type'] == 'movie':
                    cache_entry['title'] = best_candidate['title']
                else:
                    cache_entry['name'] = best_candidate['title']
                cache[cache_key] = cache_entry
            else:
                cache[cache_key] = {'found': False, 'reason': 'no_plausible_results'}
                
        except Exception as e:
            print(f"Error fetching {title}: {e}")
            
        count += 1
        if count % 10 == 0:
            print(f"Processed {count}/{total}")
            save_cache(cache)
        
        # Rate limit
        time.sleep(0.25) # 4 req/sec max usually

    save_cache(cache)
    return cache

def main():
    print("Loading data...")
    df = pd.read_csv(INPUT_FILE)
    
    df['week'] = pd.to_datetime(df['week'])
    first_seen_map = df.groupby('show_title')['week'].min().dt.year.to_dict()

    # Unique pairs of Title + Category
    unique_items = df[['show_title', 'category']].drop_duplicates()
    
    tasks = []
    for _, row in unique_items.iterrows():
        tasks.append((row['show_title'], row['category']))
        
    print(f"Total unique items to process: {len(tasks)}")
    
    cache = load_cache()
    print(f"Loaded {len(cache)} items from cache.")
    
    # Filter out already done
    to_do = [t for t in tasks if f"{t[0]}|{t[1]}" not in cache]
    print(f"Items remaining to fetch: {len(to_do)}")
    
    # Fetch every title not yet in the cache (rate-limited inside fetch_tmdb_data).
    to_do_slice = to_do
    
    if to_do_slice:
        print(f"Fetching {len(to_do_slice)} items...")
        cache = fetch_tmdb_data(to_do_slice, cache, first_seen_map)
    
    print("Enriching and saving csv...")
    
    def get_countries(row):
        key = f"{row['show_title']}|{row['category']}"
        if key in cache:
            item = cache[key]
            if item.get('found') and item.get('countries'):
                return ",".join(item['countries'])
        return None

    df['origin_country'] = df.apply(get_countries, axis=1)
    
    # Save
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
