#!/usr/bin/env python3
"""
Grouped-by-game Steam scope check aligned to the Netflix grouped-title ladder.

Outputs:
  results/cross_platform_block_decomposition/steam_grouped_scope_summary.csv
  results/cross_platform_block_decomposition/steam_grouped_scope_coefficients.csv
  results/cross_platform_block_decomposition/steam_grouped_scope_fold_aucs.csv
  results/cross_platform_block_decomposition/steam_grouped_scope_delta_summary.csv
  results/cross_platform_block_decomposition/steam_grouped_scope_fold_summary.csv
"""

from __future__ import annotations

import sys
from collections import OrderedDict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path("src/analysis").resolve()))

from run_cross_platform_block_decomposition import build_steam_panel
from run_hit_model_revision import (
    MODEL_SPECS,
    ROBUSTNESS_SPECS,
    assemble_analysis_df,
    assign_balanced_title_folds,
    evaluate_models,
    load_full_features,
    log,
    make_encoders,
    summarize_fold_deltas,
)


OUT_DIR = Path("results/cross_platform_block_decomposition")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    log("Building grouped-by-game Steam panel...")
    panel = build_steam_panel(strict=False, min_origin_titles=0).rename(columns={"title_id": "title"})
    panel["first_week"] = pd.Timestamp("2021-01-01")
    panel["category"] = "Steam"
    panel["cache_key"] = panel["title"].astype(str)

    feats = load_full_features()
    df = assemble_analysis_df(panel, feats)
    encoders = make_encoders(df)
    fold_map, fold_summary = assign_balanced_title_folds(df, n_folds=5, seed=42)

    log(
        "Steam grouped sample: "
        f"{len(df):,} rows, {df['title'].nunique():,} games, "
        f"{df['origin'].nunique():,} origins, {df['consumer'].nunique():,} consumers."
    )

    # One-sided FE models test the origin-over-consumer hierarchy; the rest is the
    # FE -> geography -> full dyadic sequence used for the Netflix robustness checks.
    specs = OrderedDict(
        [
            ("origin_FE_only", MODEL_SPECS["origin_FE_only"]),
            ("consumer_FE_only", MODEL_SPECS["consumer_FE_only"]),
        ]
    )
    specs.update(ROBUSTNESS_SPECS)

    summary, coefs, folds, _ = evaluate_models(
        df,
        specs,
        fold_assign=fold_map,
        fold_label="steam_grouped_game_cv",
        encoders=encoders,
    )

    summary.to_csv(OUT_DIR / "steam_grouped_scope_summary.csv", index=False)
    coefs.to_csv(OUT_DIR / "steam_grouped_scope_coefficients.csv", index=False)
    folds.to_csv(OUT_DIR / "steam_grouped_scope_fold_aucs.csv", index=False)
    fold_summary.to_csv(OUT_DIR / "steam_grouped_scope_fold_summary.csv", index=False)
    summarize_fold_deltas(folds).to_csv(OUT_DIR / "steam_grouped_scope_delta_summary.csv", index=False)
    log(f"Saved grouped Steam scope-check outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
