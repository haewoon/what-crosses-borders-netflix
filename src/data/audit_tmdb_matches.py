import json
import os
import re
import sys

import pandas as pd
import pycountry

sys.path.insert(0, os.path.abspath("."))

from src.data.tmdb_matching import extract_year, normalize_title, score_candidate


CACHE_FILE = "data/cache/tmdb_cache.json"
CONSOLIDATED_FILE = "data/processed/netflix_top10_consolidated.csv"
OUTPUT_FILE = "results/tmdb_match_audit.csv"


def is_standard_iso2(code: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{2}", str(code) or "")) and pycountry.countries.get(alpha_2=code) is not None


def main():
    with open(CACHE_FILE, "r") as f:
        cache = json.load(f)

    df = pd.read_csv(CONSOLIDATED_FILE)
    df["week"] = pd.to_datetime(df["week"])
    first_seen_year = df.groupby("show_title")["week"].min().dt.year.to_dict()

    rows = []
    for key, value in cache.items():
        if not isinstance(value, dict) or not value.get("found"):
            continue

        show_title, _, category = key.partition("|")
        matched_title = value.get("title") or value.get("name") or ""
        tmdb_year = extract_year(value.get("release_date"))
        netflix_year = first_seen_year.get(show_title)
        match_type = value.get("match_type")
        score = score_candidate(
            show_title,
            matched_title,
            netflix_year,
            tmdb_year,
            True,
        )
        countries = value.get("countries") or []
        bad_countries = [c for c in countries if not is_standard_iso2(c)]

        flags = []
        trusted_manual = match_type in {"manual_override", "manual_override_country"}
        if not trusted_manual and normalize_title(show_title) != normalize_title(matched_title) and score < 70:
            flags.append("weak_title_match")
        if netflix_year and tmdb_year and abs(netflix_year - tmdb_year) > 5:
            flags.append("large_year_gap")
        if bad_countries:
            flags.append("nonstandard_country_code")
        if match_type == "inferred_rule":
            flags.append("inferred_rule")

        if flags:
            rows.append(
                {
                    "cache_key": key,
                    "show_title": show_title,
                    "category": category,
                    "matched_title": matched_title,
                    "match_type": value.get("match_type"),
                    "stored_score": value.get("match_score"),
                    "audit_score": round(score, 2),
                    "netflix_year": netflix_year,
                    "tmdb_year": tmdb_year,
                    "countries": ",".join(countries),
                    "flags": ",".join(flags),
                }
            )

    audit_df = pd.DataFrame(rows).sort_values(
        ["flags", "audit_score", "netflix_year"],
        ascending=[True, True, False],
    )
    audit_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(audit_df)} suspicious matches to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
