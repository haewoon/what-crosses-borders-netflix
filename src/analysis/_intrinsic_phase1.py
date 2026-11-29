"""Strict-intrinsic content layer: the grouped-title content ladder (specs 0-5).

This script reruns the held-out grouped-title ladder with a new content-layer
specification that is strictly intrinsic to each title (runtime, franchise,
spoken languages, genre, admin). Production-scale features (budget, cast/crew
counts, production company/country counts) are demoted to an appendix
sensitivity rather than being part of the body's Layer 2.

Motivation: the previous "pure rich" spec mixed strictly intrinsic features
with production-scale signals whose ex-ante interpretation is contestable
(budget reported for only 27.6% of resolved titles; TMDB cast/crew completeness
correlates with title fame). This redefinition strips the layer back to features that are
properties of the title itself rather than its industrial scale or post-hoc
cataloging completeness.

Run: python src/analysis/_intrinsic_phase1.py <spec_idx>
  spec_idx 0 = FE_only
  spec_idx 1 = FE+minimal (genres + admin only)
  spec_idx 2 = FE+intrinsic (minimal + runtime + franchise + spoken_lang)        [NEW Layer 2]
  spec_idx 3 = FE+intrinsic+dyadic                                                [NEW full body]
  spec_idx 4 = FE+intrinsic+prodscale (sensitivity: adds budget/cast/crew/etc)    [appendix]
  spec_idx 5 = FE+intrinsic+prodscale+dyadic (appendix)
"""
import pickle
import time
import sys
from pathlib import Path

sys.path.insert(0, "src/analysis")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR
from sklearn.metrics import roc_auc_score

from run_hit_model_revision import (
    FEATURE_COLS,
    assign_balanced_title_folds,
    build_design,
    make_encoders,
)

PANEL_CACHE = Path("data/cache/matched_panel.pkl")
RICH_CSV = Path("data/cache/phase1_rich_content.csv")
OUT_DIR = Path("results/revision_hit_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_lr():
    return ConvergedLR()


def main():
    spec_idx = int(sys.argv[1])
    t0 = time.time()
    with PANEL_CACHE.open("rb") as f:
        df = pickle.load(f)
    rich = pd.read_csv(RICH_CSV)
    in_df = [c for c in rich.columns if c in df.columns and c != "cache_key"]
    if in_df:
        df = df.drop(columns=in_df)
    df = df.merge(rich, on="cache_key", how="left")
    rich_cols = [c for c in rich.columns if c != "cache_key"]
    for c in rich_cols:
        df[c] = df[c].fillna(0)
    print(f"Panel ready: {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)

    g_cols = [c for c in rich.columns if c.startswith("Genre_")]
    keep_genres = (
        rich[g_cols].sum().sort_values(ascending=False).head(12).index.tolist()
    )
    minimal_admin = ["Content_Is_TV", "Content_Age_Years", "Content_Release_Date_Missing"]

    # A-group: strictly intrinsic content (properties of the title itself).
    # Runtime is a definitional title attribute; Is_Franchise is an IP-identity flag;
    # N_Spoken_Langs is the title's own language profile (not a fame proxy).
    intrinsic_rich = [
        "Content_Has_Runtime", "Content_Runtime",
        "Content_Is_Franchise",
        "Content_N_Spoken_Langs",
    ]

    # B+C group: production-scale signals demoted to appendix sensitivity.
    # Budget has 27.6% reporting (informative missingness); cast/crew counts
    # correlate with TMDB cataloging completeness (which is fame-driven);
    # production-company/country counts index industrial scale rather than content.
    production_scale = [
        "Content_Has_Budget", "Content_Log_Budget",
        "Content_Log_N_Prod_Companies",
        "Content_N_Prod_Countries",
        "Content_Log_N_Cast", "Content_Log_N_Crew",
    ]

    minimal_cols = minimal_admin + keep_genres
    intrinsic_cols = minimal_cols + intrinsic_rich
    intrinsic_plus_prodscale_cols = intrinsic_cols + production_scale

    specs = {
        0: ("FE_only", []),
        1: ("FE+minimal", minimal_cols),
        2: ("FE+intrinsic", intrinsic_cols),
        3: ("FE+intrinsic+dyadic", intrinsic_cols + list(FEATURE_COLS)),
        4: ("FE+intrinsic+prodscale", intrinsic_plus_prodscale_cols),
        5: ("FE+intrinsic+prodscale+dyadic", intrinsic_plus_prodscale_cols + list(FEATURE_COLS)),
    }
    label, numeric_cols = specs[spec_idx]
    missing = [c for c in numeric_cols if c not in df.columns]
    if missing:
        sys.exit(f"Spec {spec_idx} ({label}) needs per-title TMDB fields that the public content block does not include (popularity, votes, budget, revenue, production-scale counts). Refetch the metadata with src/data/fetch_full_metadata.py and rebuild the block with src/analysis/_phase1_build_rich_content.py. Missing: {missing}")
    print(f"Spec[{spec_idx}]: {label} (n_numeric={len(numeric_cols)})", flush=True)

    encoders = make_encoders(df)
    fold_assign, _ = assign_balanced_title_folds(df, n_folds=5, seed=42)
    fold_id = df["title"].map(fold_assign).to_numpy()
    y = df["hit"].astype(int).to_numpy()

    spec = {"numeric_cols": numeric_cols, "include_origin_fe": True, "include_consumer_fe": True}
    x, _ = build_design(df, encoders, spec)
    print(f"Design: {x.shape} ({time.time()-t0:.1f}s)", flush=True)

    aucs = []
    for f in range(5):
        is_test = (fold_id == f)
        is_train = ~is_test
        m = make_lr().fit(x[is_train], y[is_train])
        p = m.predict_proba(x[is_test])[:, 1]
        a = roc_auc_score(y[is_test], p)
        aucs.append(a)
        print(f"  fold {f}: AUC={a:.4f} ({time.time()-t0:.1f}s)", flush=True)

    row = {"spec": label, "aucs": aucs,
           "mean_auc": float(np.mean(aucs)), "std_auc": float(np.std(aucs))}
    out_path = OUT_DIR / f"phase1_intrinsic_spec{spec_idx}.csv"
    pd.DataFrame([row]).to_csv(out_path, index=False)
    print(f"Wrote {out_path}: mean={row['mean_auc']:.4f} std={row['std_auc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
