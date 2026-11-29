"""Relabel the split and dropped chart rows of the origin corrections list.

Reads data/manual/origin_ledger_<commit>/split_rows.csv and
sets show_title to new_show_title on every row of data/processed/netflix_top10_consolidated.csv whose
(show_title, category, week, country_iso2) matches. A key can hold two rows (two seasons in one week); both move.
Run before src/data/apply_tmdb_manual_overrides.py, which rebuilds netflix_top10_with_countries.csv from this file.
Refuses to run twice: it stops if a new title is already in the file.
Run from the repo root: .venv/bin/python scripts/apply_origin_ledger_splits_2026_10_14.py data/manual/origin_ledger_<commit>
"""
import sys
from pathlib import Path

import pandas as pd

CONSOLIDATED = Path("data/processed/netflix_top10_consolidated.csv")
KEY = ["show_title", "category", "week", "country_iso2"]


def main():
    ledger = Path(sys.argv[1])
    sp = pd.read_csv(ledger / "split_rows.csv", keep_default_na=False, dtype=str)
    sp = sp.drop_duplicates(KEY + ["new_show_title"])
    if sp.duplicated(KEY).any():
        sys.exit("split_rows.csv gives one key two new titles")
    df = pd.read_csv(CONSOLIDATED, keep_default_na=False, dtype=str)
    if df.show_title.isin(sp.new_show_title).any():
        sys.exit("new titles are already in the consolidated file; the split was applied before")

    m = df.reset_index().merge(sp[KEY + ["new_show_title"]], on=KEY)
    missing = len(sp) - m[KEY].drop_duplicates().shape[0]
    if missing:
        sys.exit(f"{missing} split keys have no chart row")
    df.loc[m["index"].values, "show_title"] = m.new_show_title.values
    df.to_csv(CONSOLIDATED, index=False)
    print(f"relabelled {len(m)} chart rows ({len(sp)} keys) into {sp.new_show_title.nunique()} titles; "
          f"{m.new_show_title.str.endswith('[unresolved]').sum()} rows without an origin")


if __name__ == "__main__":
    main()
