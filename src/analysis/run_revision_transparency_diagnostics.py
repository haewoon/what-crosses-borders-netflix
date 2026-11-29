#!/usr/bin/env python3
"""
Transparency diagnostics for chart matching and Steam attrition.

Outputs:
  results/revision_diagnostics/
    - netflix_matching_summary.csv
    - netflix_matching_by_category.csv
    - netflix_matching_by_country.csv
    - netflix_matching_country_extremes.csv
    - netflix_matching_by_region.csv
    - netflix_matching_by_language_type.csv
    - netflix_unmatched_top_titles.csv
    - steam_attrition_summary.csv
    - compute_details.txt
"""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pycountry


OUT_DIR = Path("results/revision_diagnostics")
OUT_DIR.mkdir(parents=True, exist_ok=True)


REGION_MAP = {
    "AE": "MENA",
    "AR": "Latin America / Caribbean",
    "AT": "Europe",
    "AU": "Oceania",
    "BD": "South Asia",
    "BE": "Europe",
    "BG": "Europe",
    "BH": "MENA",
    "BO": "Latin America / Caribbean",
    "BR": "Latin America / Caribbean",
    "BS": "Latin America / Caribbean",
    "CA": "North America",
    "CH": "Europe",
    "CL": "Latin America / Caribbean",
    "CN": "East / Southeast Asia",  # origin only: Netflix does not operate in China
    "CO": "Latin America / Caribbean",
    "CR": "Latin America / Caribbean",
    "CY": "Europe",
    "CZ": "Europe",
    "DE": "Europe",
    "DK": "Europe",
    "DO": "Latin America / Caribbean",
    "EC": "Latin America / Caribbean",
    "EE": "Europe",
    "EG": "MENA",
    "ES": "Europe",
    "FI": "Europe",
    "FR": "Europe",
    "GB": "Europe",
    "GP": "Latin America / Caribbean",
    "GR": "Europe",
    "GT": "Latin America / Caribbean",
    "HK": "East / Southeast Asia",
    "HN": "Latin America / Caribbean",
    "HR": "Europe",
    "HU": "Europe",
    "ID": "East / Southeast Asia",
    "IE": "Europe",
    "IL": "MENA",
    "IN": "South Asia",
    "IS": "Europe",
    "IT": "Europe",
    "JM": "Latin America / Caribbean",
    "JO": "MENA",
    "JP": "East / Southeast Asia",
    "KE": "Sub-Saharan Africa",
    "KR": "East / Southeast Asia",
    "KW": "MENA",
    "LB": "MENA",
    "LK": "South Asia",
    "LT": "Europe",
    "LU": "Europe",
    "LV": "Europe",
    "MA": "MENA",
    "MQ": "Latin America / Caribbean",
    "MT": "Europe",
    "MU": "Sub-Saharan Africa",
    "MV": "South Asia",
    "MX": "Latin America / Caribbean",
    "MY": "East / Southeast Asia",
    "NC": "Oceania",
    "NG": "Sub-Saharan Africa",
    "NI": "Latin America / Caribbean",
    "NL": "Europe",
    "NO": "Europe",
    "NZ": "Oceania",
    "OM": "MENA",
    "PA": "Latin America / Caribbean",
    "PE": "Latin America / Caribbean",
    "PH": "East / Southeast Asia",
    "PK": "South Asia",
    "PL": "Europe",
    "PT": "Europe",
    "PY": "Latin America / Caribbean",
    "QA": "MENA",
    "RE": "Sub-Saharan Africa",
    "RO": "Europe",
    "RS": "Europe",
    "RU": "Europe",
    "SA": "MENA",
    "SE": "Europe",
    "SG": "East / Southeast Asia",
    "SI": "Europe",
    "SK": "Europe",
    "SV": "Latin America / Caribbean",
    "TH": "East / Southeast Asia",
    "TR": "MENA",
    "TT": "Latin America / Caribbean",
    "TW": "East / Southeast Asia",
    "UA": "Europe",
    "US": "North America",
    "UY": "Latin America / Caribbean",
    "VE": "Latin America / Caribbean",
    "VN": "East / Southeast Asia",
    "ZA": "Sub-Saharan Africa",
}


def to_iso2(iso3: str):
    try:
        c = pycountry.countries.get(alpha_3=str(iso3))
        return c.alpha_2 if c else None
    except Exception:
        return None


def run_netflix_matching_diagnostics() -> None:
    consolidated = pd.read_csv("data/processed/netflix_top10_consolidated.csv")
    enriched = pd.read_csv("data/processed/netflix_top10_with_countries.csv")

    resolved_titles = set(
        enriched.loc[
            enriched["origin_country"].notna() & (enriched["origin_country"].astype(str).str.strip() != ""),
            "show_title",
        ]
    )

    title_category_stats = (
        consolidated.groupby(["show_title", "category"], as_index=False)
        .agg(
            weekly_rows=("week", "size"),
            n_countries=("country_iso2", "nunique"),
        )
    )
    title_category_stats["matched_origin"] = title_category_stats["show_title"].isin(resolved_titles)

    dominant_category = (
        title_category_stats.sort_values(
            ["show_title", "weekly_rows", "category"], ascending=[True, False, True]
        )
        .drop_duplicates("show_title")
        .rename(columns={"category": "dominant_category"})[["show_title", "dominant_category"]]
    )

    title_stats = (
        title_category_stats.groupby("show_title", as_index=False)
        .agg(
            weekly_rows=("weekly_rows", "sum"),
            n_countries=("n_countries", "max"),
            matched_origin=("matched_origin", "max"),
            n_categories=("category", "nunique"),
        )
        .merge(dominant_category, on="show_title", how="left")
    )

    overall = pd.DataFrame(
        [
            {
                "n_titles_total": int(title_stats["show_title"].nunique()),
                "n_titles_matched": int(title_stats.loc[title_stats["matched_origin"], "show_title"].nunique()),
                "n_titles_unmatched": int(title_stats.loc[~title_stats["matched_origin"], "show_title"].nunique()),
                "title_match_rate": float(title_stats["matched_origin"].mean()),
                "weekly_rows_total": int(len(consolidated)),
                "weekly_rows_matched_titles": int(
                    title_stats.loc[title_stats["matched_origin"], "weekly_rows"].sum()
                ),
                "weekly_rows_unmatched_titles": int(
                    title_stats.loc[~title_stats["matched_origin"], "weekly_rows"].sum()
                ),
                "weekly_row_match_rate": float(
                    title_stats.loc[title_stats["matched_origin"], "weekly_rows"].sum() / len(consolidated)
                ),
                # Row-level resolution: weekly rows whose own origin_country field is
                # non-empty (the paper's "resolves X of Y weekly rows" figure). This can
                # differ slightly from weekly_rows_matched_titles, which attributes ALL
                # rows of a title string once any of its rows resolves.
                "weekly_rows_origin_resolved": int(
                    (
                        enriched["origin_country"].notna()
                        & (enriched["origin_country"].astype(str).str.strip() != "")
                    ).sum()
                ),
                "weekly_row_origin_resolved_rate": float(
                    (
                        enriched["origin_country"].notna()
                        & (enriched["origin_country"].astype(str).str.strip() != "")
                    ).sum()
                    / len(enriched)
                ),
                "n_cross_category_title_strings": int((title_stats["n_categories"] > 1).sum()),
            }
        ]
    )

    by_category = (
        title_stats.groupby(["dominant_category", "matched_origin"], as_index=False)
        .agg(
            n_titles=("show_title", "nunique"),
            weekly_rows=("weekly_rows", "sum"),
            mean_rows_per_title=("weekly_rows", "mean"),
            mean_country_spread=("n_countries", "mean"),
            median_country_spread=("n_countries", "median"),
        )
        .rename(columns={"dominant_category": "category"})
        .sort_values(["category", "matched_origin"])
    )

    title_match_map = title_stats.set_index("show_title")["matched_origin"].to_dict()
    country_rows = consolidated.copy()
    country_rows["matched_origin"] = country_rows["show_title"].map(title_match_map).fillna(False)
    by_country = (
        country_rows.groupby(["country_iso2", "matched_origin"], as_index=False)
        .size()
        .rename(columns={"size": "weekly_rows"})
    )
    country_totals = by_country.groupby("country_iso2")["weekly_rows"].sum().rename("country_total_rows")
    by_country = by_country.merge(country_totals, on="country_iso2", how="left")
    by_country["row_share_within_country"] = by_country["weekly_rows"] / by_country["country_total_rows"]
    country_extremes = (
        by_country.loc[~by_country["matched_origin"]]
        .sort_values(["row_share_within_country", "weekly_rows"], ascending=[False, False])
        .head(10)
    )

    region_rows = country_rows.copy()
    region_rows["region"] = region_rows["country_iso2"].map(REGION_MAP).fillna("Other / Unmapped")
    by_region = (
        region_rows.groupby(["region", "matched_origin"], as_index=False)
        .size()
        .rename(columns={"size": "weekly_rows"})
    )
    region_totals = by_region.groupby("region")["weekly_rows"].sum().rename("region_total_rows")
    by_region = by_region.merge(region_totals, on="region", how="left")
    by_region["row_share_within_region"] = by_region["weekly_rows"] / by_region["region_total_rows"]

    language_mode = (
        consolidated.groupby(["show_title", "language_type"], as_index=False)
        .size()
        .sort_values(["show_title", "size", "language_type"], ascending=[True, False, True])
        .drop_duplicates("show_title")
        .rename(columns={"language_type": "dominant_language_type"})[["show_title", "dominant_language_type"]]
    )
    title_stats = title_stats.merge(language_mode, on="show_title", how="left")
    by_language_type = (
        title_stats.groupby(["dominant_language_type", "matched_origin"], as_index=False)
        .agg(
            n_titles=("show_title", "nunique"),
            weekly_rows=("weekly_rows", "sum"),
            mean_country_spread=("n_countries", "mean"),
        )
        .sort_values(["dominant_language_type", "matched_origin"])
    )

    unmatched_top = (
        title_stats.loc[~title_stats["matched_origin"]]
        .sort_values(["weekly_rows", "n_countries"], ascending=[False, False])
        .head(100)
    )

    overall.to_csv(OUT_DIR / "netflix_matching_summary.csv", index=False)
    by_category.to_csv(OUT_DIR / "netflix_matching_by_category.csv", index=False)
    by_country.to_csv(OUT_DIR / "netflix_matching_by_country.csv", index=False)
    country_extremes.to_csv(OUT_DIR / "netflix_matching_country_extremes.csv", index=False)
    by_region.to_csv(OUT_DIR / "netflix_matching_by_region.csv", index=False)
    by_language_type.to_csv(OUT_DIR / "netflix_matching_by_language_type.csv", index=False)
    unmatched_top.to_csv(OUT_DIR / "netflix_unmatched_top_titles.csv", index=False)


def run_steam_attrition() -> None:
    raw = pd.read_csv("data/external/steam_raw_quarterly.csv", dtype={"AppID": str})
    meta = pd.read_csv("data/external/steam_app_metadata.csv", dtype={"AppID": str})
    mapping = pd.read_csv("data/external/steam_developer_country_map.csv")
    gravity = pd.read_csv("results/gravity_features.csv").rename(columns={"Origin": "origin", "Target": "consumer"})
    trade = pd.read_csv("results/trade_gravity_data_2020.csv")
    trade["origin"] = trade["iso3_o"].map(to_iso2)
    trade["consumer"] = trade["iso3_d"].map(to_iso2)
    trade = trade.dropna(subset=["origin", "consumer"]).copy()
    trade["tradeflow_baci"] = pd.to_numeric(trade["tradeflow_baci"], errors="coerce").fillna(0.0)
    trade = trade.groupby(["origin", "consumer"], as_index=False)["tradeflow_baci"].sum()
    feats = gravity.merge(trade[["origin", "consumer"]], on=["origin", "consumer"], how="left")

    rows = []
    rows.append(
        {
            "stage": "raw_chart_apps",
            "n_apps": int(raw["AppID"].nunique()),
            "n_chart_rows": int(len(raw)),
            "n_consumers": int(raw["Country"].nunique()),
            "n_origins": np.nan,
            "n_panel_rows": np.nan,
        }
    )

    meta_nonnull = meta[meta["Developers"].notna() & (meta["Developers"].astype(str).str.strip() != "")].copy()
    rows.append(
        {
            "stage": "apps_with_metadata_developers",
            "n_apps": int(meta_nonnull["AppID"].nunique()),
            "n_chart_rows": np.nan,
            "n_consumers": np.nan,
            "n_origins": np.nan,
            "n_panel_rows": np.nan,
        }
    )

    dev_to_country = dict(zip(mapping["Name"].astype(str).str.strip(), mapping["Country"]))
    merged = raw.merge(meta_nonnull[["AppID", "Developers"]], on="AppID", how="left")

    def parse_origins(dev_str):
        if pd.isna(dev_str):
            return []
        devs = [d.strip() for d in str(dev_str).split("|") if d and d.strip()]
        return sorted({dev_to_country[d] for d in devs if d in dev_to_country})

    merged["origins"] = merged["Developers"].apply(parse_origins)
    mapped = merged[merged["origins"].map(len) > 0].copy()
    rows.append(
        {
            "stage": "apps_with_mapped_origin",
            "n_apps": int(mapped["AppID"].nunique()),
            "n_chart_rows": int(len(mapped)),
            "n_consumers": int(mapped["Country"].nunique()),
            "n_origins": int(mapped.explode("origins")["origins"].nunique()),
            "n_panel_rows": np.nan,
        }
    )

    app_origins = mapped[["AppID", "origins"]].drop_duplicates("AppID")
    app_to_origins = dict(zip(app_origins["AppID"], app_origins["origins"]))
    consumers = sorted(mapped["Country"].dropna().unique())
    panel_records = []
    for app, origins in app_to_origins.items():
        for origin in origins:
            for consumer in consumers:
                if consumer == origin:
                    continue
                panel_records.append({"AppID": app, "origin": origin, "consumer": consumer})
    panel = pd.DataFrame(panel_records)
    rows.append(
        {
            "stage": "origin_consumer_panel_pre_merge",
            "n_apps": int(panel["AppID"].nunique()),
            "n_chart_rows": np.nan,
            "n_consumers": int(panel["consumer"].nunique()),
            "n_origins": int(panel["origin"].nunique()),
            "n_panel_rows": int(len(panel)),
        }
    )

    merged_panel = panel.merge(feats[["origin", "consumer"]].drop_duplicates(), on=["origin", "consumer"], how="inner")
    rows.append(
        {
            "stage": "origin_consumer_panel_post_feature_merge",
            "n_apps": int(merged_panel["AppID"].nunique()),
            "n_chart_rows": np.nan,
            "n_consumers": int(merged_panel["consumer"].nunique()),
            "n_origins": int(merged_panel["origin"].nunique()),
            "n_panel_rows": int(len(merged_panel)),
        }
    )

    attrition = pd.DataFrame(rows)
    raw_apps = float(attrition.loc[attrition["stage"] == "raw_chart_apps", "n_apps"].iloc[0])
    attrition["share_of_raw_apps"] = attrition["n_apps"] / raw_apps
    attrition["share_of_prev_stage_apps"] = attrition["n_apps"] / attrition["n_apps"].shift(1)
    attrition.loc[attrition.index[0], "share_of_prev_stage_apps"] = 1.0
    attrition.to_csv(OUT_DIR / "steam_attrition_summary.csv", index=False)


def write_compute_details() -> None:
    lines = [
        f"Platform: {platform.platform()}",
        f"Machine: {platform.machine()}",
        f"Processor: {platform.processor() or 'unavailable_in_sandbox'}",
        f"Python: {sys.version.split()[0]}",
        f"CPU count (os.cpu_count): {os.cpu_count()}",
        "Execution context: local single-machine workflow; no external cluster or GPU dependency used for the reported analyses.",
    ]
    (OUT_DIR / "compute_details.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    run_netflix_matching_diagnostics()
    run_steam_attrition()
    write_compute_details()
    print(f"Saved revision transparency diagnostics to {OUT_DIR}")


if __name__ == "__main__":
    main()
