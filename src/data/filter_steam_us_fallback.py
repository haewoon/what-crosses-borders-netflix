"""Drop Steam markets whose regional chart is a copy of the US chart.

Steam publishes regional top-seller charts for only some countries. For any other country code,
the chart URL returns the US chart. A market whose chart matches the US chart at every
(date, rank) is therefore not a real regional chart and is removed. The US itself is kept.

Input:  the scraper output for all requested markets
        (default data/external/steam_raw_quarterly_all61_with_us_fallback.csv)
Output: data/external/steam_raw_quarterly.csv (the 29 markets used in the paper)

Run from the repository root: python src/data/filter_steam_us_fallback.py [input] [output]
"""
import sys

import pandas as pd

INPUT = sys.argv[1] if len(sys.argv) > 1 else "data/external/steam_raw_quarterly_all61_with_us_fallback.csv"
OUTPUT = sys.argv[2] if len(sys.argv) > 2 else "data/external/steam_raw_quarterly.csv"

df = pd.read_csv(INPUT)
us = df[df["Country"] == "US"].set_index(["Date", "Rank"])["AppID"]
copies = []
for country, g in df.groupby("Country"):
    if country == "US":
        continue
    s = g.set_index(["Date", "Rank"])["AppID"]
    if s.index.isin(us.index).all() and (s == us.reindex(s.index)).all():
        copies.append(country)

out = df[~df["Country"].isin(copies)]
out.to_csv(OUTPUT, index=False)
print(f"dropped {len(copies)} US-copy markets: {', '.join(sorted(copies))}")
print(f"kept {out['Country'].nunique()} markets, {len(out)} rows -> {OUTPUT}")
