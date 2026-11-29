#!/usr/bin/env python3
"""
Appendix diagnostics for co-production prevalence and dyadic feature coverage.

Outputs:
  results/revision_appendix/
    - co_production_prevalence.csv
    - dyadic_feature_coverage.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from run_hit_model_revision import FEATURE_COLS, build_title_hit_panel, load_full_features, load_raw_netflix


OUT_DIR = Path("results/revision_appendix")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    raw = load_raw_netflix()
    raw = raw.copy()
    raw["n_origins"] = raw["origins"].map(len)
    title_origin_counts = raw[["show_title", "n_origins"]].drop_duplicates("show_title")

    panel = build_title_hit_panel(raw, window_weeks=None, burn_in_weeks=0)
    dyads = panel[["origin", "consumer"]].drop_duplicates()

    co_prod = pd.DataFrame(
        [
            {
                "scope": "resolved_unique_titles",
                "n_units": int(len(title_origin_counts)),
                "n_multi_origin_units": int((title_origin_counts["n_origins"] > 1).sum()),
                "share_multi_origin_units": float((title_origin_counts["n_origins"] > 1).mean()),
            },
            {
                "scope": "resolved_weekly_rows",
                "n_units": int(len(raw)),
                "n_multi_origin_units": int((raw["n_origins"] > 1).sum()),
                "share_multi_origin_units": float((raw["n_origins"] > 1).mean()),
            },
            {
                "scope": "primary_hit_panel_titles",
                "n_units": int(panel["title"].nunique()),
                "n_multi_origin_units": int(
                    title_origin_counts.loc[
                        title_origin_counts["show_title"].isin(panel["title"].unique()),
                        "n_origins",
                    ].gt(1).sum()
                ),
                "share_multi_origin_units": float(
                    title_origin_counts.loc[
                        title_origin_counts["show_title"].isin(panel["title"].unique()),
                        "n_origins",
                    ].gt(1).mean()
                ),
            },
        ]
    )
    co_prod.to_csv(OUT_DIR / "co_production_prevalence.csv", index=False)

    feats = load_full_features()
    feats = feats.merge(dyads, on=["origin", "consumer"], how="inner")
    rows = []
    for col in FEATURE_COLS:
        rows.append(
            {
                "variable": col,
                "n_pairs": int(len(feats)),
                "n_nonmissing": int(feats[col].notna().sum()),
                "coverage_rate": float(feats[col].notna().mean()),
            }
        )
    pd.DataFrame(rows).to_csv(OUT_DIR / "dyadic_feature_coverage.csv", index=False)
    print(f"Saved appendix diagnostics to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
