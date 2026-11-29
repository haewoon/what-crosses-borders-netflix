
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.country_normalization import normalize_country_to_iso2

MAP_FILE = 'data/external/steam_developer_country_map.csv'

def main():
    if not os.path.exists(MAP_FILE):
        print("Map file not found.")
        return

    df = pd.read_csv(MAP_FILE)
    print(f"Original entries: {len(df)}")
    
    # Priority: Manual > Wikidata > Heuristic
    # We can assign a score
    def get_priority(source):
        if 'Manual' in str(source): return 3
        if 'Wikidata' in str(source): return 2
        return 1
        
    df['Priority'] = df['Source'].apply(get_priority)
    
    # Sort by Name and Priority (desc)
    df = df.sort_values(by=['Name', 'Priority'], ascending=[True, False])
    
    # Drop duplicates keeping first (highest priority)
    df_clean = df.drop_duplicates(subset=['Name'], keep='first')
    df_clean['Country'] = df_clean['Country'].apply(normalize_country_to_iso2)
    df_clean = df_clean.dropna(subset=['Country'])
    
    # Remove Priority col
    df_clean = df_clean.drop(columns=['Priority'])
    
    print(f"Cleaned entries: {len(df_clean)}")
    
    df_clean.to_csv(MAP_FILE, index=False)
    print("Saved cleaned map.")

if __name__ == "__main__":
    main()
