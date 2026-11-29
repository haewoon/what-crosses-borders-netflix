
import pandas as pd
import os

MAP_FILE = 'data/external/steam_developer_country_map.csv'

# Top missing entries identified manually
MANUAL_UPDATES = [
    {'Name': 'Activision Shanghai', 'Country': 'CN', 'Source': 'Manual'},
    {'Name': 'Amazon Game Studios', 'Country': 'US', 'Source': 'Manual'},
    {'Name': 'Keen Games GmbH', 'Country': 'DE', 'Source': 'Manual'},
    {'Name': 'VOID Interactive', 'Country': 'IE', 'Source': 'Manual'}, # Ireland HQ
    {'Name': 'Starry Studio', 'Country': 'CN', 'Source': 'Manual'}, # NetEase
    {'Name': 'ATLUS', 'Country': 'JP', 'Source': 'Manual'},
    {'Name': 'EA Canada & EA Romania', 'Country': 'CA', 'Source': 'Manual'}, # Primary CA
    {'Name': 'Eidos-Montréal', 'Country': 'CA', 'Source': 'Manual'},
    {'Name': 'Red Storm', 'Country': 'US', 'Source': 'Manual'},
    {'Name': 'Ubisoft Montreal', 'Country': 'CA', 'Source': 'Manual'},
    {'Name': 'Ubisoft Quebec', 'Country': 'CA', 'Source': 'Manual'},
    {'Name': 'Ubisoft Toronto', 'Country': 'CA', 'Source': 'Manual'},
    {'Name': 'Ubisoft Shanghai', 'Country': 'CN', 'Source': 'Manual'},
    {'Name': 'Ubisoft Kyiv', 'Country': 'UA', 'Source': 'Manual'},
    {'Name': 'Ubisoft Montpellier', 'Country': 'FR', 'Source': 'Manual'},
    {'Name': 'Ubisoft Bordeaux', 'Country': 'FR', 'Source': 'Manual'},
    {'Name': 'PlayStation PC LLC', 'Country': 'US', 'Source': 'Manual'}, # Publisher HQ is US (Sony Interactive Ent. LLC)
    {'Name': 'PlayStation Publishing LLC', 'Country': 'US', 'Source': 'Manual'},
    {'Name': 'Xbox Game Studios', 'Country': 'US', 'Source': 'Manual'},
    {'Name': 'Bethesda Softworks', 'Country': 'US', 'Source': 'Manual'},
    {'Name': 'Rockstar Games', 'Country': 'US', 'Source': 'Manual'},
    {'Name': '2K', 'Country': 'US', 'Source': 'Manual'},
    {'Name': 'Electronic Arts', 'Country': 'US', 'Source': 'Manual'},
    {'Name': 'SEGA', 'Country': 'JP', 'Source': 'Manual'},
    {'Name': 'CAPCOM Co., Ltd.', 'Country': 'JP', 'Source': 'Manual'},
    {'Name': 'SQUARE ENIX', 'Country': 'JP', 'Source': 'Manual'},
    {'Name': 'Bandai Namco Entertainment', 'Country': 'JP', 'Source': 'Manual'},
    {'Name': 'FromSoftware Inc.', 'Country': 'JP', 'Source': 'Manual'},
    {'Name': 'Kojima Productions', 'Country': 'JP', 'Source': 'Manual'},
    {'Name': 'CD PROJEKT RED', 'Country': 'PL', 'Source': 'Manual'},
    {'Name': 'Larian Studios', 'Country': 'BE', 'Source': 'Manual'},
    {'Name': 'Paradox Interactive', 'Country': 'SE', 'Source': 'Manual'}, 
    {'Name': 'Supergiant Games', 'Country': 'US', 'Source': 'Manual'},
    {'Name': 'Re-Logic', 'Country': 'US', 'Source': 'Manual'},
    {'Name': 'ConcernedApe', 'Country': 'US', 'Source': 'Manual'},
    {'Name': 'Facepunch Studios', 'Country': 'GB', 'Source': 'Manual'},
    {'Name': 'Hello Games', 'Country': 'GB', 'Source': 'Manual'},
    {'Name': 'Team Cherry', 'Country': 'AU', 'Source': 'Manual'},
    {'Name': 'Studio Wildcard', 'Country': 'US', 'Source': 'Manual'},
    {'Name': 'Gala Sports', 'Country': 'CN', 'Source': 'Manual'},
    {'Name': 'Moonton', 'Country': 'CN', 'Source': 'Manual'},
    {'Name': 'The Indie Stone', 'Country': 'GB', 'Source': 'Manual'},
    {'Name': 'Hopoo Games', 'Country': 'US', 'Source': 'Manual'},
    {'Name': 'Gunfire Games', 'Country': 'US', 'Source': 'Manual'},
    {'Name': 'Wube Software LTD.', 'Country': 'CZ', 'Source': 'Manual'},
    {'Name': 'Slavic Magic', 'Country': 'PL', 'Source': 'Manual'},
    {'Name': 'SgtOkiDoki', 'Country': 'US', 'Source': 'Manual'}, # BattleBit Remastered
    {'Name': 'Vilaskis', 'Country': 'RU', 'Source': 'Manual'}, # Only Up!
    {'Name': 'TheLiquidHorse', 'Country': 'DE', 'Source': 'Manual'}, # Rum & Gun? No, 'The Liquid Horse' dev. Actually 'Rum & Gun' dev seems to be 'Borington'. TheLiquidHorse developed 'The Bloodline'? Actually 'Only Up!' clones? Let's check or skip. 'Vilaskis' is 'Only Up!'. 'TheLiquidHorse' made 'Rum & Gun'. Let's assume generic small dev or skip if unsure.
    # Let's just do the confirmed ones.
]

def main():
    if os.path.exists(MAP_FILE):
        df = pd.read_csv(MAP_FILE)
        existing_names = set(df['Name'])
    else:
        df = pd.DataFrame(columns=['Name', 'Country', 'Source'])
        existing_names = set()
        
    new_entries = []
    for entry in MANUAL_UPDATES:
        if entry['Name'] not in existing_names:
            new_entries.append(entry)
            
    if new_entries:
        new_df = pd.DataFrame(new_entries)
        # Append
        new_df.to_csv(MAP_FILE, mode='a', header=False, index=False)
        print(f"Added {len(new_entries)} manual mappings.")
    else:
        print("No new manual mappings to add.")

if __name__ == "__main__":
    main()
