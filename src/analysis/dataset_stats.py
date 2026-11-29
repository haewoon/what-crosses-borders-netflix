import pandas as pd
import os

PROCESSED_FILE = "data/processed/netflix_top10_consolidated.csv"
RAW_COUNTRY_FILE = "data/raw/all-weeks-countries.xlsx"

def analyze_dataset():
    print("Loading processed data...")
    df = pd.read_csv(PROCESSED_FILE)
    
    print("-" * 30)
    print(f"Total Rows: {len(df)}")
    
    # Countries
    countries = df['country_name'].unique()
    print(f"Total Countries: {len(countries)}")
    # print(f"Countries: {sorted(countries)}")

    # Time period
    df['week'] = pd.to_datetime(df['week'])
    min_date = df['week'].min()
    max_date = df['week'].max()
    print(f"Date Range: {min_date.date()} to {max_date.date()}")
    
    total_weeks = df['week'].nunique()
    print(f"Total Weeks: {total_weeks}")
    
    # Consistency check
    print("\nConsistency Check:")
    country_week_counts = df.groupby('country_name')['week'].nunique()
    if country_week_counts.nunique() == 1:
        print(f"All {len(countries)} countries have exactly {total_weeks} weeks of data.")
    else:
        print("Mismatch in weeks per country:")
        print(country_week_counts.value_counts())
        
    # Titles
    unique_titles = df['show_title'].nunique()
    print(f"\nUnique Titles (Show Title): {unique_titles}")
    
    # Seasonality
    # Check if 'season_title' is populated or if 'show_title' contains "Season"
    season_col_populated = df['season_title'].notna().sum()
    print(f"Rows with 'season_title' populated: {season_col_populated} ({season_col_populated/len(df)*100:.1f}%)")
    
    # Check Raw Data for Views/Hours
    print("\nChecking Raw Country Data Columns...")
    if not os.path.exists(RAW_COUNTRY_FILE):
        print(f"{RAW_COUNTRY_FILE} not found (raw Netflix download); skipping the column check.")
        return
    df_raw = pd.read_excel(RAW_COUNTRY_FILE, nrows=5)
    print(f"Raw Columns: {list(df_raw.columns)}")
    
    has_views = any('view' in col.lower() for col in df_raw.columns)
    has_hours = any('hour' in col.lower() for col in df_raw.columns)
    
    print(f"Has Views? {has_views}")
    print(f"Has Hours Viewed? {has_hours}")

if __name__ == "__main__":
    analyze_dataset()
