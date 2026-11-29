"""Build country-level Netflix access/penetration proxies for the 94-market panel.

Economic and infrastructural access to Netflix is a confound distinct from
catalog licensing availability, and should be operationalized.

Outputs data/external/access_proxies.csv with one row per consumer market:
  - broadband_per100   : fixed broadband subscriptions per 100 people (World Bank
                         IT.NET.BBND.P2, latest non-null 2021-2024)
  - internet_users_pct : internet users, % of population (World Bank IT.NET.USER.ZS)
  - gdp_pc_usd         : GDP per capita, current USD (World Bank NY.GDP.PCAP.CD)
  - price_std_usd_2023 : Netflix Standard plan monthly price in USD, 2023-01-07
                         snapshot (tompec/netflix-prices, CC-BY-4.0)
  - price_std_usd_latest : same, latest snapshot
  - affordability_2023 : annual Standard price / GDP per capita (2023 price)
  - ad_tier_2022       : 1 if in the Nov 2022 ad-supported tier launch markets
  - source_flag        : 'wb' for direct World Bank values; 'fr_proxy' for French
                         overseas departments mapped to metropolitan France;
                         'manual' for Taiwan (national statistics, see below)

Taiwan is absent from World Bank data. Manual values (flagged 'manual'):
  broadband_per100=25.4 (NCC, ~5.9M subscriptions / 23.2M pop, 2023),
  internet_users_pct=90.7 (TWNIC 2023), gdp_pc_usd=32404 (IMF WEO 2023).
Guadeloupe (GP), Martinique (MQ), and Reunion (RE) are French overseas
departments priced on the France Netflix storefront; World Bank fields are
mapped from FR and flagged 'fr_proxy'.
"""

import csv
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "external" / "access_proxies.csv"

PANEL_ISO2 = [
    "AE", "AR", "AT", "AU", "BD", "BE", "BG", "BH", "BO", "BR", "BS", "CA",
    "CH", "CL", "CO", "CR", "CY", "CZ", "DE", "DK", "DO", "EC", "EE", "EG",
    "ES", "FI", "FR", "GB", "GP", "GR", "GT", "HK", "HN", "HR", "HU", "ID",
    "IE", "IL", "IN", "IS", "IT", "JM", "JO", "JP", "KE", "KR", "KW", "LB",
    "LK", "LT", "LU", "LV", "MA", "MQ", "MT", "MU", "MV", "MX", "MY", "NC",
    "NG", "NI", "NL", "NO", "NZ", "OM", "PA", "PE", "PH", "PK", "PL", "PT",
    "PY", "QA", "RE", "RO", "RS", "RU", "SA", "SE", "SG", "SI", "SK", "SV",
    "TH", "TR", "TT", "TW", "UA", "US", "UY", "VE", "VN", "ZA",
]

WB_INDICATORS = {
    "broadband_per100": "IT.NET.BBND.P2",
    "internet_users_pct": "IT.NET.USER.ZS",
    "gdp_pc_usd": "NY.GDP.PCAP.CD",
}

# French overseas departments on the France storefront; WB reports them under FR
FR_PROXY = {"GP", "MQ", "RE"}

# Not in World Bank data; national statistics (see module docstring)
MANUAL = {
    "TW": {"broadband_per100": 25.4, "internet_users_pct": 90.7, "gdp_pc_usd": 32404.0},
}

# Nov 3, 2022 ad-supported tier launch markets
AD_TIER_2022 = {"AU", "BR", "CA", "FR", "DE", "IT", "JP", "KR", "MX", "ES", "GB", "US"}

PRICES_REPO = "https://raw.githubusercontent.com/tompec/netflix-prices/main/data"
PRICE_SNAPSHOTS = {"price_std_usd_2023": "2023-01-07.json",
                   "price_std_usd_latest": "latest.json"}


def fetch_wb(indicator):
    url = (f"https://api.worldbank.org/v2/country/all/indicator/{indicator}"
           f"?date=2021:2024&format=json&per_page=4000")
    with urllib.request.urlopen(url) as r:
        payload = json.load(r)
    best = {}
    for d in payload[1]:
        c = d["country"]["id"]
        if d["value"] is not None and (c not in best or d["date"] > best[c][0]):
            best[c] = (d["date"], d["value"])
    return {c: v for c, (_, v) in best.items()}


def fetch_prices(filename):
    with urllib.request.urlopen(f"{PRICES_REPO}/{filename}") as r:
        data = json.load(r)
    out = {}
    for c in data:
        std = next((p["price_usd"] for p in c["plans"] if p["name"] == "standard"), None)
        out[c["country_code"]] = std
    return out


def main():
    wb = {col: fetch_wb(ind) for col, ind in WB_INDICATORS.items()}
    prices = {col: fetch_prices(fn) for col, fn in PRICE_SNAPSHOTS.items()}

    rows = []
    for iso in PANEL_ISO2:
        row = {"country_iso2": iso}
        if iso in MANUAL:
            row.update(MANUAL[iso])
            row["source_flag"] = "manual"
        elif iso in FR_PROXY:
            for col in WB_INDICATORS:
                row[col] = wb[col].get("FR")
            row["source_flag"] = "fr_proxy"
        else:
            for col in WB_INDICATORS:
                row[col] = wb[col].get(iso)
            row["source_flag"] = "wb"

        for col in PRICE_SNAPSHOTS:
            # French territories use the France storefront price
            row[col] = prices[col].get(iso) or (
                prices[col].get("FR") if iso in FR_PROXY else None)

        p, g = row.get("price_std_usd_2023"), row.get("gdp_pc_usd")
        row["affordability_2023"] = round(12 * p / g, 6) if p and g else None
        row["ad_tier_2022"] = int(iso in AD_TIER_2022)
        rows.append(row)

    cols = ["country_iso2", "broadband_per100", "internet_users_pct", "gdp_pc_usd",
            "price_std_usd_2023", "price_std_usd_latest", "affordability_2023",
            "ad_tier_2022", "source_flag"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    for col in cols[1:7]:
        filled = sum(1 for r in rows if r.get(col) is not None)
        print(f"{col:24s} {filled}/{n}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
