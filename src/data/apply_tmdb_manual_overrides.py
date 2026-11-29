import json
import os

import pandas as pd


CACHE_FILE = "data/cache/tmdb_cache.json"
CONSOLIDATED_FILE = "data/processed/netflix_top10_consolidated.csv"
OUTPUT_FILE = "data/processed/netflix_top10_with_countries.csv"
OVERRIDES_FILE = "data/manual/tmdb_manual_overrides.csv"
REPORT_FILE = "results/tmdb_manual_override_report.csv"


def load_cache():
    if not os.path.exists(CACHE_FILE):
        return {}
    with open(CACHE_FILE, "r") as f:
        return json.load(f)


def save_cache(cache):
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)


def parse_countries(value):
    if pd.isna(value) or str(value).strip() == "":
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def build_entry(row):
    action = row["action"]
    title = row["show_title"]
    category = row["category"]
    media_type = str(row.get("media_type", "")).strip().lower()
    tmdb_id = row.get("tmdb_id")
    tmdb_title = row.get("tmdb_title")
    countries = parse_countries(row.get("countries"))
    notes = str(row.get("notes", "")).strip()

    if action == "set_unmatched":
        return {
            "found": False,
            "reason": "manual_override_unmatched",
            "override_note": notes,
        }

    resolved_id = None
    if not pd.isna(tmdb_id) and str(tmdb_id).strip() != "":
        resolved_id = int(float(tmdb_id))

    entry = {
        "found": True,
        "countries": countries,
        "id": resolved_id,
        "match_type": "manual_override",
        "override_note": notes,
    }

    resolved_title = tmdb_title if isinstance(tmdb_title, str) and tmdb_title.strip() else title
    if action == "set_country":
        entry["match_type"] = "manual_override_country"
    if media_type in ("movie", "tv"):
        entry["media_type"] = media_type

    if media_type == "tv" or "TV" in category:
        entry["name"] = resolved_title
    else:
        entry["title"] = resolved_title

    return entry


def regenerate_dataset(cache):
    df = pd.read_csv(CONSOLIDATED_FILE)

    def get_countries(row):
        key = f"{row['show_title']}|{row['category']}"
        item = cache.get(key)
        if item and item.get("found") and item.get("countries"):
            return ",".join(item["countries"])
        return None

    df["origin_country"] = df.apply(get_countries, axis=1)
    df.to_csv(OUTPUT_FILE, index=False)


def main():
    if not os.path.exists(OVERRIDES_FILE):
        print(f"No overrides file found at {OVERRIDES_FILE}")
        return

    overrides = pd.read_csv(OVERRIDES_FILE).fillna("")
    overrides = overrides[overrides["action"].astype(str).str.strip() != ""].copy()

    cache = load_cache()
    report_rows = []

    for _, row in overrides.iterrows():
        key = f"{row['show_title']}|{row['category']}"
        cache[key] = build_entry(row)
        report_rows.append(
            {
                "cache_key": key,
                "action": row["action"],
                "media_type": row.get("media_type", ""),
                "tmdb_id": row.get("tmdb_id", ""),
                "countries": row.get("countries", ""),
                "notes": row.get("notes", ""),
            }
        )

    save_cache(cache)
    regenerate_dataset(cache)
    pd.DataFrame(report_rows).to_csv(REPORT_FILE, index=False)
    print(f"Applied {len(report_rows)} manual overrides.")
    print(f"Saved report to {REPORT_FILE}")


if __name__ == "__main__":
    main()
