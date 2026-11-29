import json
import pandas as pd
import re
import os

CACHE_FILE = "data/cache/tmdb_cache.json"
OUTPUT_FILE = "data/processed/netflix_top10_with_countries.csv"
CONSOLIDATED_FILE = "data/processed/netflix_top10_consolidated.csv"
REPORT_FILE = "results/inferred_origin_report.csv"

# Regex Rules for Inference
# Format: (Regex Pattern, ISO Country Code, Description)
RULES = [
    (r'\(Hindi\)', 'IN', 'Hindi Language'),
    (r'\(Tamil\)', 'IN', 'Tamil Language'),
    (r'\(Telugu\)', 'IN', 'Telugu Language'),
    (r'\(Malayalam\)', 'IN', 'Malayalam Language'),
    (r'\(Kannada\)', 'IN', 'Kannada Language'),
    (r'\(Punjabi\)', 'IN', 'Punjabi Language'),
    (r'\(Marathi\)', 'IN', 'Marathi Language'),
    (r'\(Bengali\)', 'IN', 'Bengali Language'),
    (r'Christmas Gameday', 'US', 'NFL Sports'),
    (r'NFL', 'US', 'NFL Sports'),
    (r'Super Bowl', 'US', 'NFL Sports'),
    (r'NBA', 'US', 'NBA Sports'),
    (r'College Football', 'US', 'US Sports'),
    (r'Stand-up', 'US', 'Generic Standup (Heuristic - Low Conf, maybe skip?)'), # Skipped for now
]

def infer_origin():
    print("Loading cache...")
    with open(CACHE_FILE, 'r') as f:
        cache = json.load(f)
        
    # 1. Revert "Smart" matches
    print("Reverting risky 'smart' matches...")
    reverted_count = 0
    keys_to_delete = []
    
    for k, v in cache.items():
        if isinstance(v, dict) and 'match_type' in v:
            if '(smart)' in v['match_type']:
                keys_to_delete.append(k)
                
    for k in keys_to_delete:
        del cache[k]
        reverted_count += 1
        
    print(f"Reverted {reverted_count} smart matches.")
    
    # 2. Apply Inference Rules
    print("Applying language inference rules...")
    
    df = pd.read_csv(CONSOLIDATED_FILE)
    unique_items = df[['show_title', 'category']].drop_duplicates()
    
    inferred_log = []
    inferred_count = 0
    
    updated_cache = cache.copy()
    
    for _, row in unique_items.iterrows():
        title = row['show_title']
        category = row['category']
        key = f"{title}|{category}"
        
        # Only process if NOT in cache (or we just deleted it)
        # Also check if it was explicitly "not found"
        is_missing = False
        if key not in updated_cache:
            is_missing = True
        elif not updated_cache[key].get('found'):
            is_missing = True
            
        if is_missing:
            # Try rules
            for pattern, country, reason in RULES:
                if re.search(pattern, title, re.IGNORECASE):
                    # Found a match
                    updated_cache[key] = {
                        'found': True,
                        'countries': [country],
                        'id': None, # No TMDB ID
                        'title': title,
                        'match_type': 'inferred_rule',
                        'rule': reason
                    }
                    inferred_log.append({
                        'Title': title,
                        'Inferred Country': country,
                        'Reason': reason
                    })
                    inferred_count += 1
                    break # Stop after first match
    
    print(f"Inferred {inferred_count} origins.")
    
    # Save Cache
    with open(CACHE_FILE, 'w') as f:
        json.dump(updated_cache, f, indent=2)
        
    # Save Log
    if inferred_log:
        pd.DataFrame(inferred_log).to_csv(REPORT_FILE, index=False)
        print(f"Report saved to {REPORT_FILE}")

    # Regenerate CSV
    print("Regenerating dataset...")
    
    def get_countries(row):
        k = f"{row['show_title']}|{row['category']}"
        if k in updated_cache:
            item = updated_cache[k]
            if item.get('found') and item.get('countries'):
                # Ensure it's a list
                return ",".join(item['countries'])
        return None

    df['origin_country'] = df.apply(get_countries, axis=1)
    df.to_csv(OUTPUT_FILE, index=False)
    print("Dataset updated.")

if __name__ == "__main__":
    infer_origin()
