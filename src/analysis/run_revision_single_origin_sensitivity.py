#!/usr/bin/env python3
"""
Single-origin sensitivity for Netflix hit incidence.

This script reruns the grouped-title dyad-receptivity ladder after restricting
the raw Netflix panel to titles with exactly one resolved origin country.

Outputs:
  results/revision_hit_model/
    - single_origin_summary.csv
    - single_origin_coefficients.csv
    - single_origin_fold_aucs.csv
    - single_origin_delta_summary.csv
    - single_origin_calibration.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from run_hit_model_revision import (
    ROBUSTNESS_SPECS,
    assemble_analysis_df,
    assign_balanced_title_folds,
    evaluate_models,
    load_full_features,
    load_raw_netflix,
    log,
    make_encoders,
)


OUT_DIR = Path("results/revision_hit_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def filter_single_origin(raw: pd.DataFrame) -> pd.DataFrame:
    return raw.loc[raw["origins"].map(len) == 1].copy()


def build_single_origin_panel(raw: pd.DataFrame) -> pd.DataFrame:
    title_meta = (
        raw.groupby("show_title")
        .agg(
            first_week=("week", "min"),
            category=("category", lambda s: s.dropna().iloc[0] if s.notna().any() else "Unknown"),
            consumer_hits=("country_iso2", lambda s: sorted(set(s.dropna()))),
            origin=("origins", lambda s: list(s.iloc[0])[0]),
        )
        .reset_index()
        .rename(columns={"show_title": "title"})
    )
    title_meta["cache_key"] = title_meta["title"] + "|" + title_meta["category"]
    consumers = sorted(raw["country_iso2"].dropna().unique())

    records: list[dict[str, object]] = []
    for row in title_meta.itertuples(index=False):
        hit_consumers = set(row.consumer_hits)
        for consumer in consumers:
            if consumer == row.origin:
                continue
            records.append(
                {
                    "title": row.title,
                    "origin": row.origin,
                    "consumer": consumer,
                    "hit": int(consumer in hit_consumers),
                    "first_week": row.first_week,
                    "category": row.category,
                    "cache_key": row.cache_key,
                }
            )
    panel = pd.DataFrame(records)
    panel["first_week"] = pd.to_datetime(panel["first_week"])
    return panel


def main() -> None:
    log("Loading Netflix data for single-origin sensitivity...")
    raw = load_raw_netflix()
    feats = load_full_features()

    single = filter_single_origin(raw)
    log(
        "Single-origin subset: "
        f"{single['show_title'].nunique():,} titles, "
        f"{len(single):,} weekly rows."
    )

    panel = build_single_origin_panel(single)
    df = assemble_analysis_df(panel, feats)
    encoders = make_encoders(df)
    fold_map, _ = assign_balanced_title_folds(df, n_folds=5, seed=42)

    summary, coefs, folds, calibration = evaluate_models(
        df,
        ROBUSTNESS_SPECS,
        fold_assign=fold_map,
        fold_label="single_origin_grouped_title_cv",
        encoders=encoders,
    )

    summary.to_csv(OUT_DIR / "single_origin_summary.csv", index=False)
    coefs.to_csv(OUT_DIR / "single_origin_coefficients.csv", index=False)
    folds.to_csv(OUT_DIR / "single_origin_fold_aucs.csv", index=False)
    calibration.to_csv(OUT_DIR / "single_origin_calibration.csv", index=False)

    from run_hit_model_revision import summarize_fold_deltas

    summarize_fold_deltas(folds).to_csv(OUT_DIR / "single_origin_delta_summary.csv", index=False)
    log(f"Saved single-origin sensitivity outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
