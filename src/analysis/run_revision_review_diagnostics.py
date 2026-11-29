#!/usr/bin/env python3
"""
Three independent appendix diagnostics, single shot:

  (1) Russia-removal grouped-title CV ladder
       (drops consumer == 'RU' from the matched panel,
        reruns FE_only, FE+geography, full_block).

  (2) Origin selection diagnostic.
       Characterizes the origins in the full panel that the matched
       panel leaves out (median title count, hit rate, share of broader rows).

  (3) Steam vs Netflix-downsampled origin distribution sharpness.
       Concentration metrics (top-1, top-3, Gini) and per-origin
       hit-rate variance for Steam, Netflix-matched, and the
       Netflix-downsampled bootstrap distribution.

Outputs:
  results/revision_review/russia_removal_summary.csv
  results/revision_review/origin_selection_diagnostic.csv
  results/revision_review/steam_vs_netflix_concentration.csv
"""

from __future__ import annotations

import pickle
import sys
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src/analysis")
from run_hit_model_revision import (  # type: ignore
    MODEL_SPECS,
    assign_balanced_title_folds,
    build_design,
    build_title_hit_panel,
    load_raw_netflix,
    make_encoders,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

OUT_DIR = Path("results/revision_review")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fast_model() -> LogisticRegression:
    return ConvergedLR()


def gini(arr) -> float:
    arr = np.array(sorted(arr), dtype=float)
    n = len(arr)
    if n == 0 or arr.sum() == 0:
        return 0.0
    cum = np.cumsum(arr)
    return float((n + 1 - 2 * (cum.sum() / arr.sum())) / n)


def log(msg: str) -> None:
    print(msg)
    sys.stdout.flush()


# ---------------------------------------------------------------- Russia removal
def run_russia_removal() -> None:
    log("\n=== Russia removal ===")
    with open("data/cache/matched_panel.pkl", "rb") as f:
        matched = pickle.load(f)
    log(
        f"Matched panel: {len(matched):,} rows; "
        f"{matched['consumer'].nunique()} consumers; "
        f"{matched['origin'].nunique()} origins; "
        f"{matched['title'].nunique()} titles"
    )

    df = matched[matched["consumer"] != "RU"].reset_index(drop=True)
    log(
        f"After dropping RU: {len(df):,} rows; "
        f"{df['consumer'].nunique()} consumers; "
        f"hit rate {df['hit'].mean():.4f}"
    )

    rungs = OrderedDict(
        [
            ("FE_only", MODEL_SPECS["FE_only"]),
            ("FE_plus_geography", MODEL_SPECS["FE_plus_geography"]),
            ("full_block", MODEL_SPECS["full_block"]),
        ]
    )

    encoders = make_encoders(df)
    title_fold_map, _ = assign_balanced_title_folds(df, n_folds=5, seed=42)
    fold_ids = df["title"].map(title_fold_map).to_numpy(dtype=int)

    rows: list[dict] = []
    for rung_name, spec in rungs.items():
        x, y = build_design(df, encoders, spec)
        fold_aucs = []
        for fold in sorted(np.unique(fold_ids)):
            train = np.where(fold_ids != fold)[0]
            test = np.where(fold_ids == fold)[0]
            m = fast_model()
            m.fit(x[train], y[train])
            pred = m.predict_proba(x[test])[:, 1]
            fold_aucs.append(float(roc_auc_score(y[test], pred)))
        rows.append(
            {
                "model": rung_name,
                "n_obs": int(len(df)),
                "n_titles": int(df["title"].nunique()),
                "n_consumers": int(df["consumer"].nunique()),
                "n_origins": int(df["origin"].nunique()),
                "hit_rate": float(df["hit"].mean()),
                "cv_auc_mean": float(np.mean(fold_aucs)),
                "cv_auc_std": float(np.std(fold_aucs)),
                "cv_auc_min": float(np.min(fold_aucs)),
                "cv_auc_max": float(np.max(fold_aucs)),
            }
        )
        log(
            f"  {rung_name}: AUC = {np.mean(fold_aucs):.4f} "
            f"(SD {np.std(fold_aucs):.4f}, "
            f"range [{min(fold_aucs):.4f}, {max(fold_aucs):.4f}])"
        )
    pd.DataFrame(rows).to_csv(OUT_DIR / "russia_removal_summary.csv", index=False)
    log(f"  -> saved {OUT_DIR / 'russia_removal_summary.csv'}")


# ---------------------------------------------------------------- origin selection
def run_origin_selection_diagnostic() -> None:
    log("\n=== Origin selection diagnostic ===")
    with open("data/cache/matched_panel.pkl", "rb") as f:
        matched = pickle.load(f)
    raw = load_raw_netflix()
    broader = build_title_hit_panel(raw, window_weeks=None, burn_in_weeks=0)
    broader = broader.dropna(
        subset=["hit", "title", "origin", "consumer"]
    ).reset_index(drop=True)

    matched_origins = set(matched["origin"].unique())
    log(
        f"Matched origins: {len(matched_origins)}; "
        f"broader origins: {broader['origin'].nunique()}; "
        f"dropped: {broader['origin'].nunique() - len(matched_origins)}"
    )

    diag = (
        broader.groupby("origin")
        .agg(
            n_titles=("title", "nunique"),
            n_rows=("hit", "size"),
            hit_rate=("hit", "mean"),
        )
        .reset_index()
    )
    diag["in_matched"] = diag["origin"].isin(matched_origins)
    diag.to_csv(OUT_DIR / "origin_selection_diagnostic.csv", index=False)

    dropped = diag[~diag["in_matched"]]
    retained = diag[diag["in_matched"]]
    log(f"Dropped origins (n={len(dropped)}):")
    log(
        f"  median titles per origin: {dropped['n_titles'].median():.1f} "
        f"(retained: {retained['n_titles'].median():.1f})"
    )
    log(
        f"  median hit rate: {dropped['hit_rate'].median():.4f} "
        f"(retained: {retained['hit_rate'].median():.4f})"
    )
    share_of_rows = dropped["n_rows"].sum() / diag["n_rows"].sum()
    share_of_titles = dropped["n_titles"].sum() / diag["n_titles"].sum()
    log(f"  share of broader rows from dropped origins: {share_of_rows*100:.1f}%")
    log(f"  share of broader titles from dropped origins: {share_of_titles*100:.1f}%")
    log(f"  -> saved {OUT_DIR / 'origin_selection_diagnostic.csv'}")


# ---------------------------------------------------------------- concentration
def run_concentration_diagnostic() -> None:
    log("\n=== Steam vs Netflix concentration diagnostic ===")
    with open("data/cache/matched_panel.pkl", "rb") as f:
        matched = pickle.load(f)
    nf = (
        matched.groupby("origin")
        .agg(
            n_titles=("title", "nunique"),
            n_rows=("hit", "size"),
            n_hits=("hit", "sum"),
            hit_rate=("hit", "mean"),
        )
        .reset_index()
        .sort_values("n_rows", ascending=False)
    )

    nf_total_rows = nf["n_rows"].sum()
    nf_top1 = nf["n_rows"].iloc[0] / nf_total_rows
    nf_top3 = nf["n_rows"].head(3).sum() / nf_total_rows
    nf_gini_rows = gini(nf["n_rows"].values)
    nf_hr_var = float(nf["hit_rate"].var())

    # ---- Netflix-downsampled bootstrap stats
    ds_path = Path("results/revision_anchor/netflix_downsampled_bootstrap.csv")
    if ds_path.exists():
        ds = pd.read_csv(ds_path)
        ds_fe_only = ds[ds["model"] == "FE_only"]
        log(
            f"Netflix downsampled bootstrap: {len(ds_fe_only)} reps, "
            f"FE-only AUC mean={ds_fe_only['cv_auc_mean'].mean():.4f}, "
            f"hit rate range [{ds_fe_only['hit_rate'].min():.3f}, "
            f"{ds_fe_only['hit_rate'].max():.3f}]"
        )
    else:
        ds_fe_only = None

    # ---- Steam: load consumption matrix and compute origin concentration
    # Consumption matrix is consumer x origin. Convert to per-origin row counts.
    steam_path = Path("results/steam/steam_consumption_matrix.csv")
    if steam_path.exists():
        steam_mat = pd.read_csv(steam_path, index_col=0)
        # Each cell is (likely) an exposure count; compute per-origin column sums
        if steam_mat.shape[0] > 0:
            steam_origin_totals = steam_mat.sum(axis=0)  # sum over consumers
            steam_origin_totals = steam_origin_totals.sort_values(ascending=False)
            steam_top1 = steam_origin_totals.iloc[0] / steam_origin_totals.sum()
            steam_top3 = steam_origin_totals.head(3).sum() / steam_origin_totals.sum()
            steam_gini = gini(steam_origin_totals.values)
            log(
                f"Steam consumption matrix: {steam_mat.shape[0]} consumers x "
                f"{steam_mat.shape[1]} origins"
            )
            log(
                f"  Top-1 origin share: {steam_top1*100:.1f}%, "
                f"Top-3: {steam_top3*100:.1f}%, Gini: {steam_gini:.3f}"
            )
        else:
            steam_top1 = steam_top3 = steam_gini = None
    else:
        steam_top1 = steam_top3 = steam_gini = None
        log("[warn] Steam consumption matrix not found")

    log(f"\nNetflix matched (49 origins, full panel):")
    log(
        f"  Top-1 origin share: {nf_top1*100:.1f}%, "
        f"Top-3: {nf_top3*100:.1f}%, Gini: {nf_gini_rows:.3f}"
    )
    log(f"  Per-origin hit rate variance: {nf_hr_var:.6f}")

    rows = [
        {
            "panel": "netflix_matched_full",
            "n_origins": int(len(nf)),
            "top1_share": float(nf_top1),
            "top3_share": float(nf_top3),
            "gini_rows": float(nf_gini_rows),
            "hit_rate_var_across_origins": float(nf_hr_var),
        }
    ]
    if steam_top1 is not None:
        rows.append(
            {
                "panel": "steam",
                "n_origins": int(len(steam_origin_totals)),
                "top1_share": float(steam_top1),
                "top3_share": float(steam_top3),
                "gini_rows": float(steam_gini),
                "hit_rate_var_across_origins": np.nan,
            }
        )

    # ---- Bootstrap-equivalent measure: simulate per-rep origin concentration
    # by drawing 29 origins uniformly from the matched panel and recomputing
    # concentration. This is the closest fair comparison.
    rng = np.random.default_rng(42)
    n_reps = 200
    metrics = []
    origins = nf["origin"].values
    for _ in range(n_reps):
        sample = rng.choice(origins, size=29, replace=False)
        sub = nf[nf["origin"].isin(sample)]
        sub_total = sub["n_rows"].sum()
        if sub_total == 0:
            continue
        s_sorted = sub.sort_values("n_rows", ascending=False)
        metrics.append(
            {
                "top1_share": float(s_sorted["n_rows"].iloc[0] / sub_total),
                "top3_share": float(s_sorted["n_rows"].head(3).sum() / sub_total),
                "gini_rows": float(gini(sub["n_rows"].values)),
                "hit_rate_var_across_origins": float(sub["hit_rate"].var()),
            }
        )
    if metrics:
        m_df = pd.DataFrame(metrics)
        log(
            f"\nNetflix bootstrapped to 29 origins (n_reps={len(metrics)}):"
        )
        log(
            f"  Top-1 share: mean={m_df['top1_share'].mean()*100:.1f}%, "
            f"Top-3: mean={m_df['top3_share'].mean()*100:.1f}%, "
            f"Gini: mean={m_df['gini_rows'].mean():.3f}"
        )
        log(
            f"  Per-origin hit rate variance: mean={m_df['hit_rate_var_across_origins'].mean():.6f}"
        )
        rows.append(
            {
                "panel": "netflix_bootstrap_to_29_origins",
                "n_origins": 29,
                "top1_share": float(m_df["top1_share"].mean()),
                "top3_share": float(m_df["top3_share"].mean()),
                "gini_rows": float(m_df["gini_rows"].mean()),
                "hit_rate_var_across_origins": float(
                    m_df["hit_rate_var_across_origins"].mean()
                ),
            }
        )

    pd.DataFrame(rows).to_csv(
        OUT_DIR / "steam_vs_netflix_concentration.csv", index=False
    )
    log(f"  -> saved {OUT_DIR / 'steam_vs_netflix_concentration.csv'}")


def main() -> None:
    run_russia_removal()
    run_origin_selection_diagnostic()
    run_concentration_diagnostic()
    log("\n[done]")


if __name__ == "__main__":
    main()
