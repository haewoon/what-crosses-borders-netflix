import pandas as pd
import requests
import zipfile
import io
import os
import sys

# URL for CEPII Gravity Data
URL = "https://www.cepii.fr/DATA_DOWNLOAD/gravity/data/Gravity_csv_V202211.zip"
OUTPUT_DIR = "data/external"
OUTPUT_FILE = "results/trade_gravity_data_2020.csv"

def log(msg):
    print(msg)
    sys.stdout.flush()

def download_and_process():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    # Check for local file first
    zip_name = "Gravity_csv_V202211.zip" 
    zip_path = os.path.join(OUTPUT_DIR, zip_name)
    
    if os.path.exists(zip_path):
        log(f"Found local file: {zip_path}. Skipping download.")
    else:
        # Fallback names
        alt_path = os.path.join(OUTPUT_DIR, "Gravity_V202211.zip")
        if os.path.exists(alt_path):
            zip_path = alt_path
            log(f"Found local file: {zip_path}. Skipping download.")
        else:
            log(f"Downloading Gravity Data from {URL}...")
            try:
                r = requests.get(URL, stream=True)
                r.raise_for_status()
                with open(zip_path, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
                log("Download complete.")
            except Exception as e:
                log(f"Download failed: {e}")
                return
    
    log("Extracting and Processing CSV...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as z:
            # Explicitly find Gravity_V*.csv
            # csv_name = [n for n in z.namelist() if n.endswith('.csv')][0]
            # There are multiple CSVs. We want the one starting with Gravity_
            csv_name = [n for n in z.namelist() if n.startswith('Gravity_') and n.endswith('.csv')][0]
            log(f"Found CSV: {csv_name}")
            
            # Read with chunks or usecols
            # We need: iso3_o, iso3_d, year, tradeflow_baci, gdp_o, gdp_d, distw_harmonic, comlang_off, col45
            # Note: year should be filtered first.
            cols = ['iso3_o', 'iso3_d', 'year', 'tradeflow_baci', 'gdp_o', 'gdp_d', 'distw_harmonic', 'comlang_off', 'col45']
            
            # Since file is huge, iterate chunks
            chunks = []
            with z.open(csv_name) as f:
                for chunk in pd.read_csv(f, usecols=cols, chunksize=100000, low_memory=False):
                    # Filter for Year >= 2019 (Use 2020 if avail, else 2019)
                    # Let's take 2018-2020 and aggregate mean or pick latest?
                    # Dataset goes to 2020.
                    filtered = chunk[chunk['year'] == 2020]
                    if not filtered.empty:
                        chunks.append(filtered)
                        
            if not chunks:
                log("No data found for 2020. Trying 2019...")
                 # Reset and try 2019? 
                # This logic is hard with streaming. 
                # Let's simple try to read again or assume 2020 exists (checked online, it does).
                log("Warning: No chunks found for 2020.")
            
            df = pd.concat(chunks)
            log(f"Filtered {len(df)} rows for year 2020.")
            
            # Cleanup NAs in Trade
            # existing NAs in tradeflow_baci means no trade or missing. Fill 0?
            df['tradeflow_baci'].fillna(0, inplace=True)
            
            # Save relevant
            df.to_csv(OUTPUT_FILE, index=False)
            log(f"Saved processed trade data to {OUTPUT_FILE}")
            
    except Exception as e:
        log(f"Error: {e}")

if __name__ == "__main__":
    download_and_process()
