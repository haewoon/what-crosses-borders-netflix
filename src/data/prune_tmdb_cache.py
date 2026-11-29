import json
import os
import sys

import pandas as pd


CACHE_FILE = "data/cache/tmdb_cache.json"
AUDIT_FILE = "results/tmdb_match_audit.csv"
BACKUP_FILE = "results/tmdb_pruned_cache_entries.json"


def main():
    if not os.path.exists(AUDIT_FILE):
        raise FileNotFoundError(f"Missing audit file: {AUDIT_FILE}")

    with open(CACHE_FILE, "r") as f:
        cache = json.load(f)

    audit_df = pd.read_csv(AUDIT_FILE)
    # Keep inferred-rule rows; prune everything else the audit flagged.
    prune_df = audit_df[audit_df["flags"] != "inferred_rule"].copy()
    keys_to_prune = prune_df["cache_key"].dropna().unique().tolist()

    removed = {}
    for key in keys_to_prune:
        if key in cache:
            removed[key] = cache.pop(key)

    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)

    with open(BACKUP_FILE, "w") as f:
        json.dump(removed, f, indent=2)

    print(f"Pruned {len(removed)} cache entries from {CACHE_FILE}")
    print(f"Backed up removed entries to {BACKUP_FILE}")


if __name__ == "__main__":
    main()
