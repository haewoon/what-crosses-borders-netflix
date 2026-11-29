"""Yearly origin-to-market export panel built from the weekly Netflix Top 10 records.

Shared by run_yearly_proximity_decomposition.py (and the older run_revision_upgrade.py).
Run scripts that import it from the repository root.
"""
import numpy as np
import pandas as pd


def load_netflix_raw():
    path = "data/processed/netflix_top10_with_countries.csv"
    df = pd.read_csv(path, usecols=[
        "country_iso2", "week", "category", "weekly_rank", "show_title", "origin_country"
    ])
    df = df.dropna(subset=["country_iso2", "week", "weekly_rank"])
    df["week"] = pd.to_datetime(df["week"])
    df["year"] = df["week"].dt.year
    df["score"] = 11 - pd.to_numeric(df["weekly_rank"], errors="coerce")
    df = df.dropna(subset=["score"])
    df["score"] = df["score"].clip(lower=1)

    # explode origin multi-tags with fractional allocation
    def parse_origins(x):
        if pd.isna(x):
            return []
        toks = [t.strip().upper() for t in str(x).split(",") if t and t.strip()]
        return [t for t in toks if len(t) == 2]

    df["origins"] = df["origin_country"].map(parse_origins)
    df = df[df["origins"].map(len) > 0].copy()
    df = df.explode("origins").rename(columns={"origins": "origin"})
    n_parts = df.groupby(df.index)["origin"].transform("count")
    n_parts = n_parts.replace(0, 1)
    df["score_frac"] = df["score"] / n_parts
    return df


def build_yearly_export_panel(netflix_df):
    # Yearly target-origin shares
    pair_score = netflix_df.groupby(["year", "origin", "country_iso2"], as_index=False)["score_frac"].sum()
    pair_score = pair_score.rename(columns={"country_iso2": "Target", "score_frac": "FlowScore"})

    origin_total = pair_score.groupby(["year", "origin"], as_index=False)["FlowScore"].sum().rename(columns={"FlowScore": "OriginTotal"})
    out = pair_score.merge(origin_total, on=["year", "origin"], how="left")
    out["ExportRate"] = out["FlowScore"] / out["OriginTotal"].replace(0, np.nan)
    out = out.rename(columns={"origin": "Origin", "year": "Year"})
    out = out.dropna(subset=["ExportRate"])
    return out
