
import pandas as pd
import requests
import time
import os
from tqdm import tqdm

METADATA_FILE = 'data/external/steam_app_metadata.csv'
MAP_FILE = 'data/external/steam_developer_country_map.csv'
WIKIDATA_URL = "https://query.wikidata.org/sparql"

def get_wikidata_country(company_name):
    query = f"""
    SELECT ?countryLabel WHERE {{
      ?company rdfs:label "{company_name}"@en.
      ?company wdt:P31/wdt:P279* wd:Q4830453. # Instance of Business/Enterprise
      OPTIONAL {{ ?company wdt:P17 ?country. }} # Country
      OPTIONAL {{ ?company wdt:P159/wdt:P17 ?hqCountry. }} # HQ location -> Country
      BIND(COALESCE(?country, ?hqCountry) AS ?finalCountry)
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}
    LIMIT 1
    """
    try:
        response = requests.get(WIKIDATA_URL, params={'format': 'json', 'query': query}, headers={'User-Agent': 'what-crosses-borders-netflix/1.0 (https://github.com/haewoon/what-crosses-borders-netflix)'}, timeout=10)
        data = response.json()
        results = data.get('results', {}).get('bindings', [])
        if results:
            return results[0].get('countryLabel', {}).get('value')
    except Exception as e:
        # print(f"Error fetching {company_name}: {e}")
        pass
    return None

def main():
    if not os.path.exists(METADATA_FILE):
        print(f"Metadata file {METADATA_FILE} not found.")
        return

    print("Loading metadata...")
    df = pd.read_csv(METADATA_FILE, dtype=str)
    
    # Extract unique developers
    all_devs = set()
    for col in ['Developers', 'Publishers']:
        if col in df.columns:
            for item in df[col].dropna():
                if isinstance(item, str):
                    names = item.split('|')
                    for n in names:
                        n = n.strip()
                        if n:
                            all_devs.add(n)
    
    print(f"Total unique entities: {len(all_devs)}")
    
    # Load existing map
    if os.path.exists(MAP_FILE):
        existing_map = pd.read_csv(MAP_FILE)
        mapped_devs = set(existing_map['Name'])
        print(f"Already mapped: {len(mapped_devs)}")
    else:
        mapped_devs = set()
        pd.DataFrame(columns=['Name', 'Country', 'Source']).to_csv(MAP_FILE, index=False)
        
    to_map = list(all_devs - mapped_devs)
    print(f"To map: {len(to_map)}")
    
    new_mappings = []
    
    # Batch processing? No, manual for now as it's small (500).
    # But Wikidata has rate limits, be careful.
    
    for i, dev in enumerate(tqdm(to_map)):
        country = get_wikidata_country(dev)
        if country:
            new_mappings.append({'Name': dev, 'Country': country, 'Source': 'Wikidata'})
        else:
            # Fallback or mark as unknown to avoid re-querying?
            # For now just skip.
            pass
            
        time.sleep(1) # Polite delay
        
        # Periodic save
        if len(new_mappings) >= 10:
            pd.DataFrame(new_mappings).to_csv(MAP_FILE, mode='a', header=False, index=False)
            new_mappings = []
            
    # Final save
    if new_mappings:
        pd.DataFrame(new_mappings).to_csv(MAP_FILE, mode='a', header=False, index=False)
        
    print("Mapping complete.")

if __name__ == "__main__":
    main()
