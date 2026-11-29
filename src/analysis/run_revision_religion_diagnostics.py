#!/usr/bin/env python3
"""
Religion match leave-one-out + origin region stratification.

Two diagnostics for the religion-match coefficient, which is the largest
dyadic term in the collapsed dyad GLM:

(i) Religion drop-only ladder: refit the FE -> FE+geography -> full block
    ladder with religion match removed. Quantifies how much of the residual
    dyadic AUC lift is carried by religion.

(ii) Origin-region stratified collapsed-dyad GLM: estimate religion match
    coefficient by origin region (East/SE Asia, Europe, LatAm, MENA, North
    America, etc.). Tests whether religion effect is concentrated in
    specific origin clusters (e.g., Muslim-majority origins, India).

Outputs:
  results/revision_anchor/religion_drop_summary.csv
  results/revision_anchor/religion_origin_strat.csv
"""

from __future__ import annotations

import pickle
import sys
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_hit_model_revision import (  # type: ignore
    FEATURE_COLS,
    MODEL_SPECS,
    assign_balanced_title_folds,
    build_design,
    make_encoders,
)
from run_revision_transparency_diagnostics import REGION_MAP  # type: ignore

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore")

OUT_DIR = Path("results/revision_anchor")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(msg)
    sys.stdout.flush()


def fast_model() -> LogisticRegression:
    return ConvergedLR()


def make_no_religion_specs():
    """Replicate MODEL_SPECS but without Religion_Match."""
    feats_no_rel = [c for c in FEATURE_COLS if c != "Religion_Match"]
    specs = OrderedDict(
        [
            ("FE_only", MODEL_SPECS["FE_only"]),
            (
                "FE_plus_geography",
                {
                    "numeric_cols": ["Log_Dist_Geo", "Dist_Hofstede"],
                    "include_origin_fe": True,
                    "include_consumer_fe": True,
                },
            ),
            (
                "full_block_no_religion",
                {
                    "numeric_cols": feats_no_rel,
                    "include_origin_fe": True,
                    "include_consumer_fe": True,
                },
            ),
            ("full_block_with_religion", MODEL_SPECS["full_block"]),
        ]
    )
    return specs


def fit_and_cv(df: pd.DataFrame, spec: dict, encoders, fold_map: dict[str, int]):
    x, y = build_design(df, encoders, spec)
    fold_ids = df["title"].map(fold_map).to_numpy(dtype=int)
    fold_aucs = []
    for fold in sorted(np.unique(fold_ids)):
        train_idx = np.where(fold_ids != fold)[0]
        test_idx = np.where(fold_ids == fold)[0]
        if len(test_idx) == 0:
            continue
        m = fast_model()
        m.fit(x[train_idx], y[train_idx])
        pred = m.predict_proba(x[test_idx])[:, 1]
        fold_aucs.append(float(roc_auc_score(y[test_idx], pred)))
    return fold_aucs


def part_one_religion_drop_ladder(df: pd.DataFrame) -> pd.DataFrame:
    log("[A5.i] Religion-drop ladder...")
    encoders = make_encoders(df)
    fold_map, _ = assign_balanced_title_folds(df, n_folds=5, seed=42)
    specs = make_no_religion_specs()
    rows = []
    for name, spec in specs.items():
        aucs = fit_and_cv(df, spec, encoders, fold_map)
        rows.append(
            {
                "model": name,
                "n_obs": len(df),
                "cv_auc_mean": float(np.mean(aucs)),
                "cv_auc_std": float(np.std(aucs)),
                "cv_auc_min": float(np.min(aucs)),
                "cv_auc_max": float(np.max(aucs)),
            }
        )
        log(f"  -> {name}: cv_auc={np.mean(aucs):.4f} (range {min(aucs):.4f}-{max(aucs):.4f})")
    return pd.DataFrame(rows)


def part_two_origin_region_strat(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate religion-match coefficient stratified by origin region.

    Strategy: collapse to (origin, consumer) dyad cells; fit grouped-binomial
    GLM with FE + dyadic terms within each origin region.
    """
    log("[A5.ii] Origin-region stratified collapsed dyad GLM...")
    df = df.copy()
    df["origin_region"] = df["origin"].map(REGION_MAP).fillna("Other / Unmapped")

    rows = []
    for region, sub in df.groupby("origin_region"):
        if sub["origin"].nunique() < 2:
            continue
        agg = sub.groupby(["origin", "consumer"], as_index=False).agg(
            n_obs=("hit", "size"),
            n_hits=("hit", "sum"),
            **{c: (c, "first") for c in FEATURE_COLS},
        )
        agg["hit_rate"] = agg["n_hits"] / agg["n_obs"]
        # Need both consumer-FE freedom and at least some variation in religion match.
        if agg["Religion_Match"].nunique() < 2:
            continue

        model = smf.glm(
            formula=(
                "hit_rate ~ Log_Dist_Geo + Dist_Hofstede + Lang_Match + "
                "Log_LLS_Max + Log_SCI + Log_Trade + Colonial_Tie + "
                "Religion_Match + C(origin) + C(consumer)"
            ),
            data=agg,
            family=sm.families.Binomial(),
            freq_weights=agg["n_obs"],
        )
        try:
            res = model.fit(scale="X2", maxiter=100, disp=False)
            fit_note = "converged"
            if not res.converged:
                # IRLS can oscillate around the optimum without meeting its deviance criterion; accept the fit when
                # ten times more iterations leave the religion coefficient unchanged
                res_long = model.fit(scale="X2", maxiter=1000, disp=False)
                shift = abs(res_long.params["Religion_Match"] - res.params["Religion_Match"])
                if not (res_long.converged or shift < 1e-4):
                    raise RuntimeError(f"GLM did not converge (religion coefficient moves {shift:.2g} from 100 to 1,000 iterations)")
                res, fit_note = res_long, "converged" if res_long.converged else "stable, deviance criterion not met"
        except Exception as e:
            log(f"  -> region={region!r}: GLM failed ({e}); skip")
            continue
        if res.params.abs().max() > 20:
            # cells where every title is a hit (or none is) push their fixed effects toward infinity: not identified
            log(f"  -> region={region!r}: not identified (max |coef| = {res.params.abs().max():.1f}, separation); skip")
            continue

        coef = float(res.params.get("Religion_Match", np.nan))
        se = float(res.bse.get("Religion_Match", np.nan))
        rows.append(
            {
                "origin_region": region,
                "n_origins": int(sub["origin"].nunique()),
                "n_dyad_cells": int(len(agg)),
                "n_obs_weighted": int(agg["n_obs"].sum()),
                "religion_match_coef": coef,
                "religion_match_se": se,
                "religion_match_or": float(np.exp(coef)) if np.isfinite(coef) else np.nan,
                "religion_match_z": coef / se if np.isfinite(coef) and np.isfinite(se) and se > 0 else np.nan,
                "religion_share_in_region": float(agg["Religion_Match"].mean()),
                "fit_note": fit_note,
            }
        )
        log(
            f"  -> region={region!r}: n_origins={sub['origin'].nunique()}, "
            f"religion_coef={coef:.4f} (SE={se:.4f}, OR={np.exp(coef):.3f})"
        )

    return pd.DataFrame(rows)


def main() -> None:
    cache = Path("data/cache/matched_panel.pkl")
    log(f"[A5] Loading cached matched panel from {cache}...")
    with cache.open("rb") as f:
        df = pickle.load(f)
    log(f"  panel: n={len(df):,}, titles={df['title'].nunique():,}")

    drop_summary = part_one_religion_drop_ladder(df)
    drop_summary.to_csv(OUT_DIR / "religion_drop_summary.csv", index=False)

    strat_summary = part_two_origin_region_strat(df)
    strat_summary.to_csv(OUT_DIR / "religion_origin_strat.csv", index=False)

    log("[A5] DONE.")
    log("\n--- Religion-drop ladder ---")
    log(drop_summary.to_string(index=False))
    log("\n--- Origin-region stratified religion coefficient ---")
    log(strat_summary.to_string(index=False))


if __name__ == "__main__":
    main()
