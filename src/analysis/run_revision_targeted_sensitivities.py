#!/usr/bin/env python3
"""
Sensitivities for hit-definition thresholds and LLS exclusion.

Outputs:
  results/revision_hit_model/
    - hit_threshold_summary.csv
    - hit_threshold_coefficients.csv
    - hit_threshold_fold_aucs.csv
    - hit_threshold_delta_summary.csv
    - lls_exclusion_summary.csv
    - lls_exclusion_coefficients.csv
    - lls_exclusion_fold_aucs.csv
    - lls_exclusion_delta_summary.csv
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import pandas as pd

from run_hit_model_revision import (
    FEATURE_COLS,
    assemble_analysis_df,
    assign_balanced_title_folds,
    build_title_hit_panel,
    evaluate_models,
    load_full_features,
    load_raw_netflix,
    log,
    make_encoders,
    make_model_spec,
    summarize_fold_deltas,
)


OUT_DIR = Path("results/revision_hit_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)


THRESHOLD_SPECS = OrderedDict(
    [
        ("FE_only", make_model_spec([], include_origin_fe=True, include_consumer_fe=True)),
        ("FE_plus_geography", make_model_spec(["Log_Dist_Geo", "Dist_Hofstede"], include_origin_fe=True, include_consumer_fe=True)),
        ("full_block", make_model_spec(FEATURE_COLS.copy(), include_origin_fe=True, include_consumer_fe=True)),
    ]
)

LLS_EXCLUSION_SPECS = OrderedDict(
    [
        ("FE_only", make_model_spec([], include_origin_fe=True, include_consumer_fe=True)),
        ("FE_plus_geography", make_model_spec(["Log_Dist_Geo", "Dist_Hofstede"], include_origin_fe=True, include_consumer_fe=True)),
        (
            "FE_plus_non_geographic_no_lls",
            make_model_spec(
                ["Lang_Match", "Log_SCI", "Log_Trade", "Colonial_Tie", "Religion_Match"],
                include_origin_fe=True,
                include_consumer_fe=True,
            ),
        ),
        (
            "full_block_no_lls",
            make_model_spec(
                ["Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Log_SCI", "Log_Trade", "Colonial_Tie", "Religion_Match"],
                include_origin_fe=True,
                include_consumer_fe=True,
            ),
        ),
    ]
)


def run_hit_threshold_sensitivity(raw: pd.DataFrame, feats: pd.DataFrame) -> None:
    summary_frames = []
    coef_frames = []
    fold_frames = []
    delta_frames = []

    for rank_threshold in [5, 3]:
        log(f"Running grouped-title hit-threshold sensitivity for Top-{rank_threshold}...")
        panel = build_title_hit_panel(raw, rank_threshold=rank_threshold)
        df = assemble_analysis_df(panel, feats)
        encoders = make_encoders(df)
        fold_map, _ = assign_balanced_title_folds(df, n_folds=5, seed=42)
        fold_label = f"top_{rank_threshold}_grouped_title_cv"
        summary, coefs, folds, _ = evaluate_models(
            df,
            THRESHOLD_SPECS,
            fold_assign=fold_map,
            fold_label=fold_label,
            encoders=encoders,
        )
        summary["rank_threshold"] = rank_threshold
        coefs["rank_threshold"] = rank_threshold
        folds["rank_threshold"] = rank_threshold
        delta = summarize_fold_deltas(folds)
        if not delta.empty:
            delta["rank_threshold"] = rank_threshold

        summary_frames.append(summary)
        coef_frames.append(coefs)
        fold_frames.append(folds)
        delta_frames.append(delta)

    pd.concat(summary_frames, ignore_index=True).to_csv(OUT_DIR / "hit_threshold_summary.csv", index=False)
    pd.concat(coef_frames, ignore_index=True).to_csv(OUT_DIR / "hit_threshold_coefficients.csv", index=False)
    pd.concat(fold_frames, ignore_index=True).to_csv(OUT_DIR / "hit_threshold_fold_aucs.csv", index=False)
    pd.concat(delta_frames, ignore_index=True).to_csv(OUT_DIR / "hit_threshold_delta_summary.csv", index=False)


def run_lls_exclusion_sensitivity(raw: pd.DataFrame, feats: pd.DataFrame) -> None:
    log("Running grouped-title LLS-exclusion sensitivity...")
    panel = build_title_hit_panel(raw)
    df = assemble_analysis_df(panel, feats)
    encoders = make_encoders(df)
    fold_map, _ = assign_balanced_title_folds(df, n_folds=5, seed=42)
    summary, coefs, folds, _ = evaluate_models(
        df,
        LLS_EXCLUSION_SPECS,
        fold_assign=fold_map,
        fold_label="lls_exclusion_grouped_title_cv",
        encoders=encoders,
    )

    summary.to_csv(OUT_DIR / "lls_exclusion_summary.csv", index=False)
    coefs.to_csv(OUT_DIR / "lls_exclusion_coefficients.csv", index=False)
    folds.to_csv(OUT_DIR / "lls_exclusion_fold_aucs.csv", index=False)
    summarize_fold_deltas(folds).to_csv(OUT_DIR / "lls_exclusion_delta_summary.csv", index=False)


def main() -> None:
    raw = load_raw_netflix()
    feats = load_full_features()
    run_hit_threshold_sensitivity(raw, feats)
    run_lls_exclusion_sensitivity(raw, feats)


if __name__ == "__main__":
    main()
