import argparse
import os
import sys
import requests
import pandas as pd
import pycountry


WB_INDICATOR = "SM.POP.TOTL.ZS"  # International migrant stock (% of population)
DEFAULT_YEAR = 2020
DEFAULT_OUTPUT = "results/official_immigrant_share_2020.csv"


def log(msg: str) -> None:
    print(msg)
    sys.stdout.flush()


VALID_ISO2 = {c.alpha_2 for c in pycountry.countries}


def fetch_worldbank_immigrant_share(year: int) -> pd.DataFrame:
    url = f"https://api.worldbank.org/v2/country/all/indicator/{WB_INDICATOR}"
    params = {
        "format": "json",
        "per_page": 20000,
        "date": f"{year}:{year}",
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    payload = r.json()
    if not isinstance(payload, list) or len(payload) < 2:
        raise RuntimeError("Unexpected World Bank API response format.")
    rows = payload[1]

    out = []
    for x in rows:
        val = x.get("value", None)
        iso2 = (x.get("countryiso3code", "") or "").strip()
        # API gives iso3 in countryiso3code; also include iso2 from nested country id if present
        country = x.get("country", {}) or {}
        wb_code = country.get("id", None)  # usually ISO2 for countries
        if val is None:
            continue
        if wb_code and len(wb_code) == 2 and wb_code.upper() in VALID_ISO2:
            iso2_final = wb_code.upper()
        else:
            # skip aggregates/non-country rows
            iso2_final = None
        if iso2_final is None:
            continue
        out.append(
            {
                "Country_ISO2": iso2_final,
                "Immigrant_Share": float(val),
                "Year": int(x.get("date", year)),
                "Indicator": WB_INDICATOR,
                "Source": "World Bank WDI (UN migrant stock)",
            }
        )
    df = pd.DataFrame(out).drop_duplicates(subset=["Country_ISO2"], keep="first")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    log(f"Fetching official immigrant share from World Bank API for {args.year}...")
    df = fetch_worldbank_immigrant_share(args.year)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, index=False)
    log(f"Saved {len(df)} rows to {args.output}")
    log(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
