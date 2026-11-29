import requests
import json
import os
import time

API_KEY = os.environ["TMDB_API_KEY"]
CACHE_FILE = "data/cache/tmdb_cache.json"
OUTPUT_FILE = "data/processed/tmdb_full_metadata.jsonl" # JSON Lines format
PROGRESS_FILE = "data/cache/metadata_progress.json"

def media_type_of(cache_key, entry):
    """TMDB record type of a cache entry: an override's media_type, else the type the matcher
    recorded (match_type "movie (scored)" / "tv (scored)"), else the chart category.
    Netflix lists stand-up specials and live events as TV while TMDB keeps them as movies,
    and TMDB numbers movies and TV shows separately, so the chart category alone can point
    at a missing record or at a different work with the same number."""
    if entry.get('media_type') in ('movie', 'tv'):
        return entry['media_type']
    match_type = str(entry.get('match_type') or '')
    for kind in ('movie', 'tv'):
        if match_type.startswith(kind):
            return kind
    return 'movie' if 'Films' in cache_key.split('|')[-1] else 'tv'


def load_ids_from_cache():
    """{(media_type, tmdb_id)} for every matched cache entry."""
    if not os.path.exists(CACHE_FILE):
        print("Cache file not found.")
        return set()
    with open(CACHE_FILE, 'r') as f:
        cache = json.load(f)
    return {(media_type_of(key, val), int(val['id']))
            for key, val in cache.items() if val.get('found') and val.get('id')}


def load_done():
    """(media_type, tmdb_id) pairs already in the output file, which is the record of progress."""
    done = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r') as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get('id') is not None and obj.get('_media_type'):
                    done.add((obj['_media_type'], int(obj['id'])))
    return done


def save_progress(done):
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(sorted(f"{m}:{i}" for m, i in done), f)

def fetch_details(tmdb_id, media_type):
    url = f"https://api.themoviedb.org/3/{media_type}/{tmdb_id}"
    
    append_opts = []
    if media_type == 'movie':
        append_opts = ['credits', 'keywords', 'release_dates']
    else:
        append_opts = ['credits', 'keywords', 'content_ratings']
        
    params = {
        'api_key': API_KEY,
        'append_to_response': ",".join(append_opts)
    }
    
    try:
        resp = requests.get(url, params=params)
        if resp.status_code == 200:
            return resp.json()
        elif resp.status_code == 429:
            return 'rate_limit'
        else:
            print(f"Error {resp.status_code} for {media_type} {tmdb_id}")
            return None
    except Exception as e:
        print(f"Exception for {tmdb_id}: {e}")
        return None

def main():
    print("Loading target IDs...")
    targets = load_ids_from_cache()
    print(f"Found {len(targets)} unique (type, id) records to fetch.")
    done = load_done()
    print(f"Already fetched {len(done)} records.")
    to_do = sorted(targets - done)
    print(f"Remaining: {len(to_do)}")

    with open(OUTPUT_FILE, 'a') as f_out:
        count = 0
        for media_type, tmdb_id in to_do:
            data = fetch_details(tmdb_id, media_type)
            if data == 'rate_limit':
                print("Rate limit reached. Sleeping 5s...")
                time.sleep(5)
                data = fetch_details(tmdb_id, media_type)
            if data and data != 'rate_limit':
                data['_media_type'] = media_type
                data['_fetched_at'] = time.time()
                f_out.write(json.dumps(data) + "\n")
                done.add((media_type, tmdb_id))
                count += 1
                if count % 50 == 0:
                    print(f"Fetched {count} items...")
                    save_progress(done)
            time.sleep(0.25)  # 4 req/sec
    print("Batch complete.")
    save_progress(done)


if __name__ == "__main__":
    main()
