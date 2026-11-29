import asyncio
import argparse
import pandas as pd
import time
import random
import os
from datetime import datetime, timedelta
import sys

# Try to import playwright
try:
    from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError
except ImportError:
    print("Error: Playwright is not installed. Please install it using:")
    print("pip install playwright")
    print("playwright install chromium")
    sys.exit(1)

# Configuration
OUTPUT_FILE = 'data/external/steam_raw_quarterly.csv'
BASE_URL = 'https://store.steampowered.com/charts/topsellers/{country}/{date}'

# Expanded Target Countries (Top ~90 markets)
COUNTRIES = [
    # North America
    'US', 'CA', 'MX',
    # South America
    'BR', 'AR', 'CL', 'CO', 'PE', 'UY',
    # Europe (Western)
    'GB', 'FR', 'DE', 'IT', 'ES', 'NL', 'BE', 'CH', 'AT', 'PT', 'IE',
    # Europe (Nordic)
    'SE', 'NO', 'DK', 'FI',
    # Europe (Eastern/Central)
    'PL', 'CZ', 'HU', 'RO', 'GR', 'TR', 'UA', 'RU', 'BG', 'HR', 'RS', 'SK', 'SI',
    # Asia (East)
    'KR', 'JP', 'TW', 'HK', 'CN',
    # Asia (SE)
    'SG', 'ID', 'PH', 'VN', 'TH', 'MY',
    # Asia (South/West)
    'IN', 'IL', 'SA', 'AE', 'KW', 'QA',
    # Oceania
    'AU', 'NZ',
    # Africa
    'ZA', 'EG', 'NG', 'MA', 'KE'
]

# Generate quarterly chart dates. We align the default end date with the
# Netflix panel as closely as the quarterly Steam sampling scheme permits.
DEFAULT_START_DATE = datetime(2021, 1, 1)
DEFAULT_END_DATE = datetime(2026, 1, 1)

def get_tuesdays_quarterly(start, end):
    dates = []
    curr = start
    while curr < end:
        mid_month = curr.month + 1
        year = curr.year
        if mid_month > 12:
            mid_month = 1
            year += 1
            
        target_month = datetime(year, mid_month, 1)
        while target_month.weekday() != 1: # 0=Mon, 1=Tue
            target_month += timedelta(days=1)
        
        dates.append(target_month.strftime('%Y-%m-%d'))
        
        next_q = curr.month + 3
        if next_q > 12:
            curr = datetime(curr.year + 1, next_q - 12, 1)
        else:
            curr = datetime(curr.year, next_q, 1)
    return dates

def parse_args():
    parser = argparse.ArgumentParser(description="Scrape Steam quarterly top seller charts.")
    parser.add_argument(
        "--start-date",
        default=DEFAULT_START_DATE.strftime("%Y-%m-%d"),
        help="Inclusive lower bound for quarterly date generation (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end-date",
        default=DEFAULT_END_DATE.strftime("%Y-%m-%d"),
        help="Exclusive upper bound for quarterly date generation (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--delay-min",
        type=float,
        default=50.0,
        help="Minimum sleep between requests in seconds.",
    )
    parser.add_argument(
        "--delay-max",
        type=float,
        default=80.0,
        help="Maximum sleep between requests in seconds.",
    )
    return parser.parse_args()

async def scrape_chart(page, country, date):
    url = BASE_URL.format(country=country, date=date)
    try:
        # Navigate
        await page.goto(url, wait_until='domcontentloaded', timeout=40000)
        
        # Wait for the table to load.
        try:
            # Looking for a row class or rank. Steam charts often use 'tr' inside a table.
            # We wait for at least one 'tr' that is not in the header (usually header is in thead)
            await page.wait_for_selector('tr', timeout=15000)
        except PlaywrightTimeoutError:
            print(f"  > Timeout or No/Empty Data for {country} {date}")
            return []

        # Extract data using evaluate for speed
        rows_data = await page.evaluate(r'''() => {
            const rows = document.querySelectorAll('tr');
            const results = [];
            
            rows.forEach(row => {
                const cells = row.querySelectorAll('td');
                if (cells.length < 3) return;

                const rankText = cells[1].innerText.trim();
                if (!rankText || isNaN(parseInt(rankText))) return;
                
                const rank = parseInt(rankText);
                
                // Title
                let title = "Unknown";
                const titleDiv = cells[2].querySelector('div');
                if (titleDiv) {
                    title = titleDiv.innerText.trim();
                } else {
                    const titleA = cells[2].querySelector('a');
                    if (titleA) title = titleA.innerText.trim();
                }
                
                // App ID
                let appId = "N/A";
                const link = cells[2].querySelector('a');
                if (link && link.href) {
                    const match = link.href.match(/\/app\/(\d+)/);
                    if (match) appId = match[1];
                }
                
                results.push({
                    rank: rank,
                    title: title,
                    app_id: appId
                });
            });
            return results;
        }''')
        
        # Format
        formatted_data = []
        for item in rows_data:
            formatted_data.append({
                'Country': country,
                'Date': date,
                'Rank': item['rank'],
                'Title': item['title'],
                'AppID': item['app_id']
            })
            
        return formatted_data

    except Exception as e:
        print(f"Error {country} {date}: {e}")
        return []

async def main():
    args = parse_args()
    start_date = datetime.strptime(args.start_date, "%Y-%m-%d")
    end_date = datetime.strptime(args.end_date, "%Y-%m-%d")
    if end_date <= start_date:
        raise ValueError("--end-date must be later than --start-date")
    if args.delay_max < args.delay_min:
        raise ValueError("--delay-max must be >= --delay-min")

    dates = get_tuesdays_quarterly(start_date, end_date)
    all_data = []
    total_tasks = len(COUNTRIES) * len(dates)
    completed = 0
    
    print(f"Targeting {len(COUNTRIES)} countries x {len(dates)} dates = {total_tasks} requests.")
    print(f"Date window: {args.start_date} to {args.end_date} (exclusive upper bound)")
    print(f"Request delay: {args.delay_min:.1f}s to {args.delay_max:.1f}s")
    print("Initializing Playwright...")

    # Load existing
    if os.path.exists(OUTPUT_FILE):
        try:
            existing_df = pd.read_csv(OUTPUT_FILE)
            done_set = set(zip(existing_df['Country'], existing_df['Date']))
            all_data = existing_df.to_dict('records')
            print(f"Resuming... {len(done_set)} already collected.")
        except Exception as e:
            print(f"Could not read existing file: {e}. Starting fresh.")
            done_set = set()
    else:
        done_set = set()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        # Randomize UA slightly
        context = await browser.new_context(
            user_agent='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            viewport={'width': 1280, 'height': 720}
        )
        page = await context.new_page()

        for date in dates:
            for country in COUNTRIES:
                if (country, date) in done_set:
                    completed += 1
                    continue
                    
                print(f"[{completed+1}/{total_tasks}] Scraping {country} on {date}...", end=" ", flush=True)
                
                rows = await scrape_chart(page, country, date)
                
                if rows:
                    all_data.extend(rows)
                    print(f"Found {len(rows)} items.")
                else:
                    print("-")
                
                completed += 1
                
                # Save periodically
                if completed % 5 == 0:
                    pd.DataFrame(all_data).to_csv(OUTPUT_FILE, index=False)
                
                delay = random.uniform(args.delay_min, args.delay_max)
                await asyncio.sleep(delay)

        await browser.close()

    # Final Save
    pd.DataFrame(all_data).to_csv(OUTPUT_FILE, index=False)
    print("Scraping Complete!")

if __name__ == "__main__":
    asyncio.run(main())
