"""Fit one Phase 1 spec across all 5 folds. Append result to summary CSV.

Usage:
  python _phase1_fit_one_spec.py <spec_name>

Specs:
  fe_only / fe_minimal / fe_rich / fe_rich_dyadic
"""
import pickle
import sys
import time
from pathlib import Path
import argparse

sys.path.insert(0, "src/analysis")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR

from run_hit_model_revision import (
    FEATURE_COLS,
    assign_balanced_title_folds,
    build_design,
    make_encoders,
)


def make_model():
    """L2 logistic fit to convergence (_lr_fit.ConvergedLR)."""
    return ConvergedLR()

PANEL_CACHE = Path("data/cache/matched_panel.pkl")
RICH_CSV = Path("data/cache/phase1_rich_content.csv")
SUMMARY_CSV = Path("results/revision_hit_model/phase1_content_comparison_summary.csv")
FOLD_CSV = Path("results/revision_hit_model/phase1_content_comparison_fold_aucs.csv")
SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)


# Fixed: 12 top-prevalence genres from paper text
TOP_12_GENRES_NAMES = [
    "drama", "comedy", "thriller", "crime", "action", "romance",
    "mystery", "adventure", "family", "animation", "horror", "documentary",
]


def get_genre_cols(rich_df, top_n=12):
    g_cols = [c for c in rich_df.columns if c.startswith("Genre_")]
    counts = rich_df[g_cols].sum().sort_values(ascending=False)
    return counts.head(top_n).index.tolist()


def make_specs(rich_df):
    keep_genres = get_genre_cols(rich_df, 12)
    minimal_admin = ["Content_Is_TV", "Content_Age_Years", "Content_Release_Date_Missing"]
    rich_only = [
        "Content_Has_Budget", "Content_Log_Budget",
        "Content_Has_Revenue", "Content_Log_Revenue",
        "Content_Has_Runtime", "Content_Runtime",
        "Content_Log_Popularity", "Content_Vote_Average", "Content_Log_Vote_Count",
        "Content_Is_Franchise",
        "Content_N_Spoken_Langs", "Content_Log_N_Prod_Companies",
        "Content_N_Prod_Countries", "Content_Has_US_Prod_Company",
        "Content_Log_N_Cast", "Content_Log_N_Crew",
        "Content_Lang_Missing",
        "Content_Lang_en", "Content_Lang_ja", "Content_Lang_ko", "Content_Lang_es",
        "Content_Lang_zh", "Content_Lang_fr", "Content_Lang_id", "Content_Lang_hi",
        "Content_Lang_it", "Content_Lang_Other",
    ]
    minimal_cols = minimal_admin + keep_genres
    rich_cols = minimal_cols + rich_only

    return {
        "fe_only": {"numeric_cols": [], "include_origin_fe": True, "include_consumer_fe": True},
        "fe_minimal": {"numeric_cols": minimal_cols, "include_origin_fe": True, "include_consumer_fe": True},
        "fe_rich": {"numeric_cols": rich_cols, "include_origin_fe": True, "include_consumer_fe": True},
        "fe_rich_dyadic": {"numeric_cols": rich_cols + FEATURE_COLS, "include_origin_fe": True, "include_consumer_fe": True},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("spec_name", choices=["fe_only", "fe_minimal", "fe_rich", "fe_rich_dyadic"])
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--folds", type=str, default=None,
                        help="Comma-separated fold ids to fit (default: all)")
    args = parser.parse_args()

    t0 = time.time()
    print(f"=== {args.spec_name} (folds={args.folds or 'all'}) ===")

    with PANEL_CACHE.open("rb") as f:
        df = pickle.load(f)
    print(f"Loaded panel: {len(df):,} rows in {time.time()-t0:.1f}s")

    rich_df = pd.read_csv(RICH_CSV)
    # Drop columns from df that are also in rich_df (they came from old cache; we're replacing)
    rich_cols_in_df = [c for c in rich_df.columns if c in df.columns and c != "cache_key"]
    if rich_cols_in_df:
        df = df.drop(columns=rich_cols_in_df)
    df = df.merge(rich_df, on="cache_key", how="left")
    # Fill NaNs from missing rich content (titles without TMDB metadata) with sensible defaults
    rich_numeric = [c for c in rich_df.columns if c != "cache_key"]
    for c in rich_numeric:
        df[c] = df[c].fillna(0)
    print(f"Merged rich content: {len(df):,} rows in {time.time()-t0:.1f}s")

    encoders = make_encoders(df)
    fold_assign, _ = assign_balanced_title_folds(df, n_folds=args.n_folds, seed=42)
    fold_id = df["title"].map(fold_assign).to_numpy()
    y = df["hit"].astype(int).to_numpy()

    spec = make_specs(rich_df)[args.spec_name]
    missing = [c for c in spec["numeric_cols"] if c not in df.columns]
    if missing:
        sys.exit(f"Spec {args.spec_name} needs per-title TMDB fields that the public content block does not include (popularity, votes, budget, revenue, production-scale counts). Refetch the metadata with src/data/fetch_full_metadata.py and rebuild the block with src/analysis/_phase1_build_rich_content.py. Missing: {missing}")
    x, _ = build_design(df, encoders, spec)
    print(f"Design ({x.shape}) ready in {time.time()-t0:.1f}s")

    if args.folds:
        folds_to_run = [int(f) for f in args.folds.split(",")]
    else:
        folds_to_run = list(range(args.n_folds))

    rows = []
    for f in folds_to_run:
        t1 = time.time()
        is_test = (fold_id == f)
        is_train = ~is_test
        model = make_model()
        model.fit(x[is_train], y[is_train])
        pred = model.predict_proba(x[is_test])[:, 1]
        auc = roc_auc_score(y[is_test], pred)
        dt = time.time() - t1
        rows.append({"spec": args.spec_name, "fold": f, "auc": auc, "n_test": int(is_test.sum()), "fit_time_s": dt})
        print(f"  fold {f}: auc={auc:.4f}, n_test={is_test.sum():,}, time={dt:.1f}s")

    new = pd.DataFrame(rows)
    if FOLD_CSV.exists():
        existing = pd.read_csv(FOLD_CSV)
        # remove any rows for this spec+fold combo
        mask = ~((existing["spec"] == args.spec_name) & (existing["fold"].isin(new["fold"])))
        out = pd.concat([existing[mask], new], ignore_index=True)
    else:
        out = new
    out.to_csv(FOLD_CSV, index=False)
    print(f"Wrote {FOLD_CSV} ({len(out)} rows total)")
    print(f"Total: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
