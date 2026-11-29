"""TMDB metadata missingness audit (appendix sensitivity).

Checks a possible leak: even after stripping post-hoc activity scores
and revenue, the production-scale TMDB features (budget, cast/crew counts,
production company/country counts) may still carry an outcome-adjacent signal
because TMDB cataloging completeness varies with title fame. A title that
became a hit is more likely to have its budget filled in, full credited cast
listed, and so on.

This script quantifies missingness for each TMDB feature group, correlates
each missingness flag with the hit outcome, and reports the incremental AUC
contribution of the missingness-indicator block alone (FE + missingness flags
only, no values).

If missingness flags by themselves carry meaningful AUC lift, that is direct
evidence that even the stripped intrinsic-content layer's tail features (e.g.,
budget) inherit some fame-driven signal through their *presence*, separate
from their value.

Run: python src/analysis/_intrinsic_missingness_audit.py

Output:
  results/revision_hit_model/missingness_audit_summary.csv
  results/revision_hit_model/missingness_audit_auc.csv
"""
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sys
sys.path.insert(0, "src/analysis")

from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR
from sklearn.metrics import roc_auc_score

from run_hit_model_revision import (
    assign_balanced_title_folds,
    build_design,
    make_encoders,
)

PANEL_CACHE = Path("data/cache/matched_panel.pkl")
RICH_CSV = Path("data/cache/phase1_rich_content.csv")
OUT_DIR = Path("results/revision_hit_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# Each TMDB feature group has a "Has_X" indicator (or, for fields that don't
# have one, we derive a presence flag from the value being > 0). Cast/crew
# counts have no Has_ flag — we treat 0 as "missing/uncatalogued" since real
# productions always have non-zero cast and crew, so n_cast == 0 is a TMDB
# completeness signal rather than a real production property.
MISSINGNESS_FIELDS = [
    # (display name, indicator column, value column [optional, for hit-rate split])
    ("Budget reported",            "Content_Has_Budget",         "Content_Log_Budget"),
    ("Revenue reported",           "Content_Has_Revenue",        "Content_Log_Revenue"),
    ("Runtime reported",           "Content_Has_Runtime",        "Content_Runtime"),
    ("Cast catalogued (>0)",       "_Has_Cast",                  "Content_Log_N_Cast"),
    ("Crew catalogued (>0)",       "_Has_Crew",                  "Content_Log_N_Crew"),
    ("Prod company listed (>0)",   "_Has_Prod_Company",          "Content_Log_N_Prod_Companies"),
    ("Prod country listed (>0)",   "_Has_Prod_Country",          "Content_N_Prod_Countries"),
    ("Original-language present",  "_Has_Lang",                  None),
    ("Release date present",       "_Has_Release_Date",          None),
]


def make_lr():
    return ConvergedLR()


def main():
    t0 = time.time()
    with PANEL_CACHE.open("rb") as f:
        df = pickle.load(f)
    rich = pd.read_csv(RICH_CSV)
    needed = ["Content_Has_Budget", "Content_Log_N_Cast", "Content_Log_N_Crew", "Content_Log_N_Prod_Companies",
              "Content_N_Prod_Countries"]
    if any(c not in rich.columns for c in needed):
        sys.exit("The missingness audit needs per-title TMDB fields that the public content block does not include "
                 "(budget, cast, crew, production companies and countries). Refetch the metadata with "
                 "src/data/fetch_full_metadata.py and rebuild the block with src/analysis/_phase1_build_rich_content.py.")
    in_df = [c for c in rich.columns if c in df.columns and c != "cache_key"]
    if in_df:
        df = df.drop(columns=in_df)
    df = df.merge(rich, on="cache_key", how="left")
    rich_cols = [c for c in rich.columns if c != "cache_key"]
    for c in rich_cols:
        df[c] = df[c].fillna(0)

    # Derive presence flags for fields that don't have a Has_ column
    df["_Has_Cast"] = (df["Content_Log_N_Cast"].astype(float) > 0).astype(int)
    df["_Has_Crew"] = (df["Content_Log_N_Crew"].astype(float) > 0).astype(int)
    df["_Has_Prod_Company"] = (df["Content_Log_N_Prod_Companies"].astype(float) > 0).astype(int)
    df["_Has_Prod_Country"] = (df["Content_N_Prod_Countries"].astype(float) > 0).astype(int)
    df["_Has_Lang"] = (1 - df["Content_Lang_Missing"].astype(int)).astype(int)
    df["_Has_Release_Date"] = (1 - df["Content_Release_Date_Missing"].astype(int)).astype(int)

    print(f"Panel ready: {len(df):,} rows ({time.time()-t0:.1f}s)", flush=True)

    # ----- Title-level coverage report -----
    title_df = df.drop_duplicates(subset=["title"]).copy()
    overall_hit_rate = float(df["hit"].mean())

    rows = []
    for label, has_col, _ in MISSINGNESS_FIELDS:
        n_titles = int(len(title_df))
        n_present_titles = int(title_df[has_col].sum())
        title_present_share = n_present_titles / max(n_titles, 1)

        # Row-level hit-rate split (more meaningful than title-level for outcome)
        present_rows = df[df[has_col] == 1]
        absent_rows = df[df[has_col] == 0]
        hit_rate_present = float(present_rows["hit"].mean()) if len(present_rows) else float("nan")
        hit_rate_absent = float(absent_rows["hit"].mean()) if len(absent_rows) else float("nan")
        hit_rate_ratio = (hit_rate_present / hit_rate_absent) if hit_rate_absent > 0 else float("inf")

        rows.append({
            "feature": label,
            "indicator_col": has_col,
            "n_titles_total": n_titles,
            "n_titles_present": n_present_titles,
            "title_present_share": title_present_share,
            "hit_rate_present": hit_rate_present,
            "hit_rate_absent": hit_rate_absent,
            "hit_rate_ratio_present_over_absent": hit_rate_ratio,
            "n_rows_present": int(len(present_rows)),
            "n_rows_absent": int(len(absent_rows)),
        })
    summary = pd.DataFrame(rows)
    out_summary = OUT_DIR / "missingness_audit_summary.csv"
    summary.to_csv(out_summary, index=False)
    print(f"\nMissingness coverage and hit-rate split (overall hit rate {overall_hit_rate:.3f}):",
          flush=True)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)
    print(summary[["feature", "title_present_share",
                   "hit_rate_present", "hit_rate_absent",
                   "hit_rate_ratio_present_over_absent"]].round(3).to_string(index=False))
    print(f"\nWrote {out_summary}", flush=True)

    # ----- Held-out AUC: FE only vs FE + missingness indicators only -----
    print("\nFitting FE-only and FE+missingness-only ladder (5-fold grouped-by-title CV)...",
          flush=True)
    encoders = make_encoders(df)
    fold_assign, _ = assign_balanced_title_folds(df, n_folds=5, seed=42)
    fold_id = df["title"].map(fold_assign).to_numpy()
    y = df["hit"].astype(int).to_numpy()

    missingness_cols = [has_col for _, has_col, _ in MISSINGNESS_FIELDS]
    specs = {
        "FE_only": [],
        "FE+missingness_only": missingness_cols,
    }

    auc_rows = []
    for label, numeric_cols in specs.items():
        spec = {"numeric_cols": numeric_cols, "include_origin_fe": True, "include_consumer_fe": True}
        x, _ = build_design(df, encoders, spec)
        aucs = []
        for f in range(5):
            is_test = (fold_id == f)
            is_train = ~is_test
            m = make_lr().fit(x[is_train], y[is_train])
            p = m.predict_proba(x[is_test])[:, 1]
            aucs.append(roc_auc_score(y[is_test], p))
        auc_rows.append({
            "spec": label,
            "aucs": aucs,
            "mean_auc": float(np.mean(aucs)),
            "std_auc": float(np.std(aucs)),
        })
        print(f"  {label}: AUC = {np.mean(aucs):.4f} ± {np.std(aucs):.4f}", flush=True)

    auc_df = pd.DataFrame(auc_rows)
    delta = auc_rows[1]["mean_auc"] - auc_rows[0]["mean_auc"]
    print(f"\nMissingness-block incremental AUC over FE-only: {delta:+.4f}", flush=True)
    print(f"  (interpretation: AUC lift purely from cataloging-completeness flags,",
          flush=True)
    print(f"   indicating fame-driven TMDB completeness even after stripping values)",
          flush=True)
    out_auc = OUT_DIR / "missingness_audit_auc.csv"
    auc_df.to_csv(out_auc, index=False)
    print(f"\nWrote {out_auc}", flush=True)


if __name__ == "__main__":
    main()
