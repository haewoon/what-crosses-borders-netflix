import pandas as pd
import json
import collections

# Config
INPUT_RANKINGS = "data/processed/netflix_top10_with_countries.csv"
INPUT_CLUSTERS = "results/country_cluster_assignments.csv"
CACHE_FILE = "data/cache/tmdb_cache.json"
METADATA_FILE = "data/processed/tmdb_full_metadata.jsonl"

def load_metadata_map():
    """Returns a dict: tmdb_id -> [list of genre names]"""
    print("Loading metadata...")
    genre_map = {}
    try:
        with open(METADATA_FILE, 'r') as f:
            for line in f:
                data = json.loads(line)
                tid = data.get('id')
                genres = [g['name'] for g in data.get('genres', [])]
                if tid:
                    genre_map[tid] = genres
    except FileNotFoundError:
        print(f"Warning: {METADATA_FILE} not found.")
    return genre_map

def load_cache_map():
    """Returns a dict: Title|Category -> tmdb_id"""
    print("Loading cache...")
    try:
        with open(CACHE_FILE, 'r') as f:
            cache = json.load(f)
    except:
        return {}
    
    id_map = {}
    for key, val in cache.items():
        if val.get('found') and val.get('id'):
            id_map[key] = val['id']
    return id_map

def main():
    # 1. Load Data
    print("Loading rankings and clusters...")
    df_rank = pd.read_csv(INPUT_RANKINGS)
    df_cluster = pd.read_csv(INPUT_CLUSTERS)
    
    # 2. Merge Clusters
    # df_cluster has Country, Cluster
    # df_rank has country_name (or we use country_iso2?)
    # Let's check keys. df_cluster uses "Country" (name). df_rank has "country_name".
    
    # Simple merge on name
    df = pd.merge(df_rank, df_cluster, left_on='country_name', right_on='Country', how='inner')
    print(f"Merged Data Rows: {len(df)}")
    
    # 3. Map Genres
    title_to_id = load_cache_map()
    id_to_genres = load_metadata_map()
    
    def get_genres(row):
        key = f"{row['show_title']}|{row['category']}"
        tid = title_to_id.get(key)
        if tid:
            return id_to_genres.get(tid, [])
        return []
        
    print("Mapping genres to rows...")
    # This might be slow for 400k rows if done naively. 
    # Optimization: Map unique titles first.
    unique_titles = df[['show_title', 'category']].drop_duplicates()
    unique_titles['genres'] = unique_titles.apply(get_genres, axis=1)
    
    # Merge genres back
    df = pd.merge(df, unique_titles, on=['show_title', 'category'], how='left')
    
def main():
    # 1. Load Data
    print("Loading rankings and clusters...")
    df_rank = pd.read_csv(INPUT_RANKINGS)
    df_cluster = pd.read_csv(INPUT_CLUSTERS)
    
    # 2. Merge Clusters
    df = pd.merge(df_rank, df_cluster, left_on='country_name', right_on='Country', how='inner')
    print(f"Merged Data Rows: {len(df)}")
    
    # 3. Map Genres
    title_to_id = load_cache_map()
    id_to_genres = load_metadata_map()
    
    def get_genres(row):
        key = f"{row['show_title']}|{row['category']}"
        tid = title_to_id.get(key)
        if tid:
            return id_to_genres.get(tid, [])
        return []
        
    print("Mapping genres to rows...")
    unique_titles = df[['show_title', 'category', 'origin_country']].drop_duplicates()
    unique_titles['genres'] = unique_titles.apply(get_genres, axis=1)
    
    # Merge genres back
    df = pd.merge(df, unique_titles, on=['show_title', 'category', 'origin_country'], how='left')
    
    # 4. Aggregation Logic
    # We need:
    # A. Global Genre Counts (for denominator)
    # B. Cluster Total Counts (Domestic / Imported)
    # C. Cluster Genre Counts (Domestic / Imported)
    
    print("Aggregating statistics...")
    
    stats = collections.defaultdict(lambda: {
        'total_weeks': 0,
        'imported_weeks': 0,
        'genre_counts': collections.defaultdict(int),
        'imported_genre_counts': collections.defaultdict(int),
        'production_counts': collections.defaultdict(int), # Unique titles produced by cluster
        'total_produced_titles': 0
    })
    
    global_genre_counts = collections.defaultdict(int)
    global_total_weeks = 0
    
    # Pre-calculate Cluster Countries Set for fast lookup
    cluster_countries = collections.defaultdict(set)
    for _, row in df_cluster.iterrows():
        cluster_countries[row['Cluster']].add(row['Country']) # ISO codes? No, file has Names.
        # But origin_country in DF is ISO code (e.g. US, KR).
        # We need mapping Country Name -> ISO Code.
    
    # Let's create a ISO mapping from df_rank if possible, or use pycountry?
    # df_rank has country_iso2.
    name_to_iso = df_rank[['country_name', 'country_iso2']].drop_duplicates().set_index('country_name')['country_iso2'].to_dict()
    
    cluster_isos = collections.defaultdict(set)
    for c, country_set in cluster_countries.items():
        for name in country_set:
            if name in name_to_iso:
                cluster_isos[c].add(name_to_iso[name])
                
    # Loop for Consumption
    for _, row in df.iterrows():
        cluster = row['Cluster']
        genres = row['genres']
        iso = row['country_iso2']
        origins = str(row['origin_country']).split(',') if pd.notna(row['origin_country']) else []
        origins = [x.strip() for x in origins]
        
        if not isinstance(genres, list): continue
        
        # Check if Domestic (Consumer Country is in Origin List)
        # Actually more strict: "Is it produced by ANY country in the cluster?" 
        # or "Is it produced by the SPECIFIC consumer country?"
        # User asked for "Supply-Induced Demand" of the cluster. 
        # So "Domestic" = Produced by the Cultural Cluster itself.
        # "Imported" = Produced OUTSIDE the cluster.
        
        is_cluster_production = any(o in cluster_isos[cluster] for o in origins)
        
        stats[cluster]['total_weeks'] += 1
        global_total_weeks += 1
        
        if not is_cluster_production:
            stats[cluster]['imported_weeks'] += 1
            
        for g in genres:
            global_genre_counts[g] += 1
            stats[cluster]['genre_counts'][g] += 1
            if not is_cluster_production:
                stats[cluster]['imported_genre_counts'][g] += 1

    # Loop for Production (Supply) - distinct titles
    # Iterate unique titles produced
    # We need to know which cluster produced which title.
    # unique_titles DF has 'origin_country' and 'genres'.
    
    print("Calculating supply statistics...")
    for _, row in unique_titles.iterrows():
        origins = str(row['origin_country']).split(',') if pd.notna(row['origin_country']) else []
        origins = [x.strip() for x in origins]
        genres = row['genres']
        if not isinstance(genres, list): continue
        
        # A title can belong to multiple clusters (co-production).
        # We count it for each producing cluster.
        seen_clusters = set()
        for o in origins:
            # excessive search, but okay for 10k titles
            for c, isos in cluster_isos.items():
                if o in isos and c not in seen_clusters:
                    stats[c]['total_produced_titles'] += 1
                    for g in genres:
                        stats[c]['production_counts'][g] += 1
                    seen_clusters.add(c)

    # 5. Report
    total_genre_global = sum(global_genre_counts.values())
    
    print("\n=== GENRE PREFERENCES: IMPORTED vs TOTAL (RCA) ===\n")
    
    clusters = sorted(stats.keys())
    
    for c in clusters:
        data = stats[c]
        
        # Prepare Rows
        rows = []
        all_genres = set(data['genre_counts'].keys()) | set(data['imported_genre_counts'].keys())
        
        for g in all_genres:
            if global_genre_counts[g] < 100: continue
            
            # Global Share
            p_global = global_genre_counts[g] / total_genre_global
            
            # Total Cluster Share
            p_cluster_total = data['genre_counts'][g] / sum(data['genre_counts'].values())
            rca_total = p_cluster_total / p_global
            
            # Imported Share
            denom_imported = sum(data['imported_genre_counts'].values())
            if denom_imported > 0:
                p_cluster_imported = data['imported_genre_counts'][g] / denom_imported
                rca_imported = p_cluster_imported / p_global
            else:
                rca_imported = 0.0
                
            # Supply Share
            denom_supply = sum(data['production_counts'].values())
            if denom_supply > 0:
                p_supply = data['production_counts'][g] / denom_supply
            else:
                p_supply = 0.0
                
            # Gap (Demand - Supply)
            # Normalized Gap? Simple difference of percentages.
            gap = p_cluster_total - p_supply
            
            rows.append({
                'Genre': g,
                'RCA_All': rca_total,
                'RCA_Import': rca_imported,
                'Gap': gap,
                'Vol': data['genre_counts'][g]
            })
            
        # Sort by Imported RCA (True Preference)
        rows.sort(key=lambda x: x['RCA_Import'], reverse=True)
        
        # Also prepare Production Ranks
        prod_rows = []
        for g in all_genres:
            denom_supply = sum(data['production_counts'].values())
            if denom_supply > 0:
                share = data['production_counts'][g] / denom_supply
                prod_rows.append((g, share))
        prod_rows.sort(key=lambda x: x[1], reverse=True)
        
        print(f"--- Cluster {c} ---")
        print(f"Top Produced: {', '.join([f'{x[0]} ({x[1]:.1%})' for x in prod_rows[:5]])}")
        print(f"{'Genre':<20} | {'Imp. RCA':<10} | {'All RCA':<10} | {'Sup-Dem Gap':<10}")
        print("-" * 60)
        
        for r in rows[:7]:
            # Highlight if RCA_Import is High but Gap is low?
            # Gap > 0 means Demand > Supply (Net Importer of genre)
            gap_str = f"{r['Gap']:+.1%}"
            print(f"{r['Genre']:<20} | {r['RCA_Import']:<10.2f} | {r['RCA_All']:<10.2f} | {gap_str:<10}")
        print("")

if __name__ == "__main__":
    main()
