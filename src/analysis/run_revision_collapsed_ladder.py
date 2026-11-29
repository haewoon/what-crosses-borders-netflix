#!/usr/bin/env python3
"""
Collapsed dyad model ladder for deviance-explained reporting.

Outputs:
  results/revision_hit_model/
    - dyad_model_ladder_summary.csv
    - hit_variance_by_pair.csv (between-pair share of hit variance)
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from run_hit_model_revision import assemble_analysis_df, build_title_hit_panel, load_full_features, load_raw_netflix


OUT_DIR = Path("results/revision_hit_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    raw = load_raw_netflix()
    feats = load_full_features()
    panel = build_title_hit_panel(raw, window_weeks=None, burn_in_weeks=0)
    df = assemble_analysis_df(panel, feats)

    cells = (
        df.groupby(["origin", "consumer"], as_index=False)
        .agg(
            n_obs=("hit", "size"),
            n_hits=("hit", "sum"),
            Log_Dist_Geo=("Log_Dist_Geo", "first"),
            Dist_Hofstede=("Dist_Hofstede", "first"),
            Lang_Match=("Lang_Match", "first"),
            Log_LLS_Max=("Log_LLS_Max", "first"),
            Log_SCI=("Log_SCI", "first"),
            Log_Trade=("Log_Trade", "first"),
            Colonial_Tie=("Colonial_Tie", "first"),
            Religion_Match=("Religion_Match", "first"),
        )
    )
    cells["hit_rate"] = cells["n_hits"] / cells["n_obs"]

    formulas = OrderedDict(
        [
            ("collapsed_intercept_only", "hit_rate ~ 1"),
            ("collapsed_origin_FE_only", "hit_rate ~ C(origin)"),
            ("collapsed_consumer_FE_only", "hit_rate ~ C(consumer)"),
            ("collapsed_FE_only", "hit_rate ~ C(origin) + C(consumer)"),
            ("collapsed_FE_plus_geography", "hit_rate ~ Log_Dist_Geo + Dist_Hofstede + C(origin) + C(consumer)"),
            (
                "collapsed_full_block",
                "hit_rate ~ Log_Dist_Geo + Dist_Hofstede + Lang_Match + Log_LLS_Max + "
                "Log_SCI + Log_Trade + Colonial_Tie + Religion_Match + C(origin) + C(consumer)",
            ),
        ]
    )

    rows = []
    for model_name, formula in formulas.items():
        result = smf.glm(
            formula=formula,
            data=cells,
            family=sm.families.Binomial(),
            freq_weights=cells["n_obs"],
        ).fit(scale="X2", maxiter=200)
        if not result.converged:
            raise RuntimeError(f"collapsed GLM {model_name} did not converge")
        rows.append(
            {
                "model": model_name,
                "n_cells": len(cells),
                "n_obs_weighted": int(cells["n_obs"].sum()),
                "deviance": float(result.deviance),
                "null_deviance": float(result.null_deviance),
                "deviance_explained_vs_null": float(1 - result.deviance / result.null_deviance),
                "mcfadden_pseudo_r2": float(1 - result.llf / result.llnull),
                "aic": float(result.aic),
            }
        )

    out = pd.DataFrame(rows)
    dev_map = dict(zip(out["model"], out["deviance"]))
    base_map = {
        "collapsed_origin_FE_only": "collapsed_intercept_only",
        "collapsed_consumer_FE_only": "collapsed_intercept_only",
        "collapsed_FE_only": "collapsed_origin_FE_only",
        "collapsed_FE_plus_geography": "collapsed_FE_only",
        "collapsed_full_block": "collapsed_FE_plus_geography",
    }
    out["base_model"] = out["model"].map(base_map)
    out["delta_deviance_vs_base"] = out.apply(
        lambda row: None if pd.isna(row["base_model"]) else float(dev_map[row["base_model"]] - row["deviance"]),
        axis=1,
    )
    out.to_csv(OUT_DIR / "dyad_model_ladder_summary.csv", index=False)
    print(out.to_string(index=False), flush=True)

    # Variance of the row-level hit indicator between country pairs versus within them
    # (across titles of the same pair). A pair-level covariate can only explain the
    # between-pair share.
    grand = df["hit"].mean()
    total_ss = float(((df["hit"] - grand) ** 2).sum())
    shares = []
    for label, keys in [("pair", ["origin", "consumer"]), ("origin", ["origin"]), ("consumer", ["consumer"])]:
        group_mean = df.groupby(keys)["hit"].transform("mean")
        shares.append({
            "grouping": label,
            "n_groups": int(df.groupby(keys).ngroups),
            "between_share": float(((group_mean - grand) ** 2).sum() / total_ss),
        })
    var_split = pd.DataFrame(shares)
    var_split["n_rows"] = len(df)
    var_split.to_csv(OUT_DIR / "hit_variance_by_pair.csv", index=False)
    print(var_split.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
