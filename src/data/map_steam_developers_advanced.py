
import pandas as pd
import os
import re

METADATA_FILE = 'data/external/steam_app_metadata.csv'
MAP_FILE = 'data/external/steam_developer_country_map.csv'

# Heuristic Dictionaries
CITY_COUNTRY_MAP = {
    'Montreal': 'CA',
    'Montréal': 'CA',
    'Quebec': 'CA',
    'Toronto': 'CA',
    'Vancouver': 'CA',
    'Edmonton': 'CA',
    'Shanghai': 'CN',
    'Beijing': 'CN',
    'Shenzhen': 'CN',
    'Guangzhou': 'CN',
    'Hangzhou': 'CN',
    'Kiev': 'UA',
    'Kyiv': 'UA',
    'Bucharest': 'RO',
    'Warsaw': 'PL',
    'Krakow': 'PL',
    'Wroclaw': 'PL',
    'Paris': 'FR',
    'Lyon': 'FR',
    'Montpellier': 'FR',
    'Bordeaux': 'FR',
    'Guildford': 'GB',
    'London': 'GB',
    'Edinburgh': 'GB',
    'Cambridge': 'GB',
    'Stockholm': 'SE',
    'Malmö': 'SE',
    'Gothenburg': 'SE',
    'Helsinki': 'FI',
    'Espoo': 'FI',
    'Tokyo': 'JP',
    'Kyoto': 'JP',
    'Osaka': 'JP',
    'Seoul': 'KR',
    'Busan': 'KR',
    'San Francisco': 'US',
    'Los Angeles': 'US',
    'Seattle': 'US',
    'Austin': 'US',
    'New York': 'US',
    'Boston': 'US',
    'Irvine': 'US',
    'Santa Monica': 'US',
    'Redwood City': 'US',
    'Bellevue': 'US'
}

KEYWORD_MAP = {
    'NEXON': 'KR',
    'NCSoft': 'KR',
    'Smilegate': 'KR',
    'Pearl Abyss': 'KR',
    'Kakao Games': 'KR',
    'NetEase': 'CN',
    'Tencent': 'CN',
    'miHoYo': 'CN',
    'HoYoverse': 'CN',
    'Ubisoft': 'FR', # Default HQ, though studios vary (City map handles studios)
    'Nintendo': 'JP',
    'Sony': 'JP',
    'Capcom': 'JP',
    'Sega': 'JP',
    'Konami': 'JP',
    'Bandai Namco': 'JP',
    'Square Enix': 'JP',
    'CD Projekt': 'PL',
    'Techland': 'PL',
    '11 bit studios': 'PL',
    'Paradox': 'SE',
    'Embracer': 'SE',
    'Remedy': 'FI',
    'Supercell': 'FI',
    'Rovio': 'FI',
    'GSC Game World': 'UA',
    '4A Games': 'UA', # HQ moved to Malta but culturally UA? Let's use UA for origin.
    'Frogwares': 'UA',
    'Larian': 'BE',
    'Guerrilla': 'NL'
}

def apply_heuristics(name):
    # 1. Check City Suffix (e.g., "Ubisoft Montreal")
    for city, country in CITY_COUNTRY_MAP.items():
        if city.lower() in name.lower():
            return country, f"City: {city}"
            
    # 2. Check Keyword (e.g., "NEXON Games")
    for key, country in KEYWORD_MAP.items():
        if key.lower() in name.lower():
            return country, f"Keyword: {key}"
            
    # 3. Explicit Country Name in Developer name
    # e.g. "EA Romania"
    if 'Romania' in name: return 'RO', 'CountryName'
    if 'Canada' in name: return 'CA', 'CountryName'
    if 'France' in name: return 'FR', 'CountryName'
    if 'Germany' in name: return 'DE', 'CountryName'
    if 'Sweden' in name: return 'SE', 'CountryName'
    if 'Japan' in name: return 'JP', 'CountryName'
    if 'Korea' in name: return 'KR', 'CountryName'
    if 'China' in name: return 'CN', 'CountryName'
    if 'Russia' in name: return 'RU', 'CountryName'
    if 'Ukraine' in name: return 'UA', 'CountryName'
    
    return None, None

def main():
    print("Loading Data...")
    if os.path.exists(MAP_FILE):
        df_map = pd.read_csv(MAP_FILE)
        existing_map = dict(zip(df_map['Name'], df_map['Country']))
        mapped_count = len(existing_map)
    else:
        df_map = pd.DataFrame(columns=['Name', 'Country', 'Source'])
        existing_map = {}
        mapped_count = 0
        
    # Get all unmapped names from Metadata
    df_meta = pd.read_csv(METADATA_FILE)
    all_devs = set()
    for col in ['Developers', 'Publishers']:
        if col in df_meta.columns:
            for item in df_meta[col].dropna():
                if isinstance(item, str):
                    names = item.split('|')
                    for n in names:
                        n = n.strip()
                        if n:
                            all_devs.add(n)
                            
    unmapped = [d for d in all_devs if d not in existing_map]
    print(f"Unmapped entities: {len(unmapped)}")
    
    new_entries = []
    
    for dev in unmapped:
        country, reason = apply_heuristics(dev)
        if country:
            # Check if likely false positive?
            # e.g. "Electronic Arts" -> has "Arts" -> no keyword check takes care.
            
            # Special case: "Ubisoft" without city -> FR
            # But "Ubisoft Montreal" -> CA (City heuristic runs first? Yes because CITY_COUNTRY_MAP is checked first in function)
            # Actually Dictionary order matters if strict.
            # My logic: 1. City, 2. Keyword.
            # So "Ubisoft Montreal" matches "Montreal" -> CA. Correct.
            # "Ubisoft" matches "Ubisoft" -> FR. Correct.
            
            new_entries.append({'Name': dev, 'Country': country, 'Source': f'Heuristic ({reason})'})
            
    print(f"Found {len(new_entries)} new mappings via heuristics.")
    
    if new_entries:
        # Append
        pd.DataFrame(new_entries).to_csv(MAP_FILE, mode='a', header=False, index=False)
        print("Updated map file.")
        
    # Final stats
    total_devs = len(all_devs)
    final_mapped = mapped_count + len(new_entries)
    print(f"Final Developer Coverage: {final_mapped/total_devs:.1%} ({final_mapped}/{total_devs})")

if __name__ == "__main__":
    main()
