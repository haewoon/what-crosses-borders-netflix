"""Repeated 5-fold franchise-grouped CV for the dyadic-stability claim.

A single franchise-grouped fold assignment mixes the effect of the dyadic
block with the noise of one greedy assignment (a franchise can land in any
fold). This script repeats 5-fold franchise-grouped CV across N random seeds.
With N=5 there are 25 paired (seed, fold) AUC comparisons per spec, which
tightens the SE of the mean dyadic delta, gives a fold-level positivity rate
across seeds, and checks that the result does not depend on one seed.

Specs evaluated (only the ones needed for the dyadic comparison):
  spec 2 = FE+intrinsic
  spec 3 = FE+intrinsic+dyadic
  spec 4 = FE+intrinsic+prodscale  (appendix sensitivity baseline)
  spec 5 = FE+intrinsic+prodscale+dyadic

Run: python src/analysis/_intrinsic_phase1_franchise_cv_repeated.py [n_seeds]
  default n_seeds = 5  (i.e., 25 paired observations per spec)

Output:
  results/revision_hit_model/phase1_intrinsic_franchise_repeated_aucs.csv
    one row per (spec, seed, fold) triple
  results/revision_hit_model/phase1_intrinsic_franchise_repeated_paired.csv
    paired delta summary for the two key dyadic comparisons
  Without the per-title TMDB fields, specs 4 and 5 are skipped and the two
  files are written with a _subset suffix instead.
"""
import pickle
import time
import sys
from pathlib import Path

sys.path.insert(0, "src/analysis")

import numpy as np
import pandas as pd
from _lr_fit import ConvergedLR
from sklearn.metrics import roc_auc_score

from run_hit_model_revision import (
    FEATURE_COLS,
    build_design,
    make_encoders,
)
from _intrinsic_phase1_franchise_cv import (
    assign_balanced_group_folds,
    build_franchise_group_map,
)

PANEL_CACHE = Path("data/cache/matched_panel.pkl")
RICH_CSV = Path("data/cache/phase1_rich_content.csv")
OUT_DIR = Path("results/revision_hit_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)

AUCS_OUT = OUT_DIR / "phase1_intrinsic_franchise_repeated_aucs.csv"
PAIRED_OUT = OUT_DIR / "phase1_intrinsic_franchise_repeated_paired.csv"


def make_lr():
    return ConvergedLR()


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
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

    group_map = build_franchise_group_map()
    print(f"Franchise group map: {len(group_map):,} titles, "
          f"group kinds: {group_map['group_kind'].value_counts().to_dict()}", flush=True)

    g_cols = [c for c in rich.columns if c.startswith("Genre_")]
    keep_genres = (
        rich[g_cols].sum().sort_values(ascending=False).head(12).index.tolist()
    )
    minimal_admin = ["Content_Is_TV", "Content_Age_Years", "Content_Release_Date_Missing"]
    intrinsic_rich = [
        "Content_Has_Runtime", "Content_Runtime",
        "Content_Is_Franchise",
        "Content_N_Spoken_Langs",
    ]
    production_scale = [
        "Content_Has_Budget", "Content_Log_Budget",
        "Content_Log_N_Prod_Companies",
        "Content_N_Prod_Countries",
        "Content_Log_N_Cast", "Content_Log_N_Crew",
    ]
    minimal_cols = minimal_admin + keep_genres
    intrinsic_cols = minimal_cols + intrinsic_rich
    intrinsic_plus_prodscale_cols = intrinsic_cols + production_scale

    # Only the 4 specs needed for the dyadic stability comparison
    specs = {
        2: ("FE+intrinsic", intrinsic_cols),
        3: ("FE+intrinsic+dyadic", intrinsic_cols + list(FEATURE_COLS)),
        4: ("FE+intrinsic+prodscale", intrinsic_plus_prodscale_cols),
        5: ("FE+intrinsic+prodscale+dyadic",
             intrinsic_plus_prodscale_cols + list(FEATURE_COLS)),
    }

    for spec_idx in [k for k, (_, cols) in specs.items() if any(c not in df.columns for c in cols)]:
        print(f"[skip] spec {spec_idx} ({specs[spec_idx][0]}) needs per-title TMDB fields that the public content block does not include (popularity, votes, budget, revenue, production-scale counts). Refetch the metadata with src/data/fetch_full_metadata.py and rebuild the block with src/analysis/_phase1_build_rich_content.py.", flush=True)
        del specs[spec_idx]
    # Keep the full output files intact when some specs cannot run.
    aucs_out, paired_out = AUCS_OUT, PAIRED_OUT
    if len(specs) < 4:
        aucs_out = AUCS_OUT.with_name(AUCS_OUT.stem + "_subset.csv")
        paired_out = PAIRED_OUT.with_name(PAIRED_OUT.stem + "_subset.csv")
        print(f"[subset] writing {aucs_out.name} and {paired_out.name}", flush=True)

    encoders = make_encoders(df)
    y = df["hit"].astype(int).to_numpy()

    # Pre-build design matrices for each spec (avoid rebuilding per seed)
    print("Building design matrices...", flush=True)
    designs = {}
    for spec_idx, (label, numeric_cols) in specs.items():
        spec = {"numeric_cols": numeric_cols,
                "include_origin_fe": True, "include_consumer_fe": True}
        x, _ = build_design(df, encoders, spec)
        designs[spec_idx] = x
        print(f"  spec {spec_idx} ({label}): {x.shape} ({time.time()-t0:.1f}s)", flush=True)

    # Per-seed franchise-grouped fold assignment, then fit each spec on every fold
    auc_rows = []
    for seed in range(n_seeds):
        print(f"\n=== seed {seed} ({time.time()-t0:.1f}s) ===", flush=True)
        # Re-assign folds with this seed (greedy assignment depends on seed)
        title_to_fold, _, _ = assign_balanced_group_folds(
            df, group_map, n_folds=5, seed=42 + seed
        )
        fold_id = df["title"].map(title_to_fold).to_numpy()
        if pd.isna(fold_id).any():
            n_missing = int(pd.isna(fold_id).sum())
            print(f"  WARN seed {seed}: {n_missing} rows with no fold; assigning to fold 0",
                  flush=True)
            fold_id = pd.Series(fold_id).fillna(0).astype(int).to_numpy()

        for spec_idx, (label, _) in specs.items():
            x = designs[spec_idx]
            for f in range(5):
                is_test = (fold_id == f)
                is_train = ~is_test
                m = make_lr().fit(x[is_train], y[is_train])
                p = m.predict_proba(x[is_test])[:, 1]
                a = float(roc_auc_score(y[is_test], p))
                auc_rows.append({
                    "spec_idx": spec_idx,
                    "spec": label,
                    "seed": seed,
                    "fold": f,
                    "auc": a,
                    "n_test": int(is_test.sum()),
                    "hit_rate_test": float(y[is_test].mean()),
                })
            print(f"  seed {seed} spec {spec_idx} ({label}): "
                  f"folds done ({time.time()-t0:.1f}s)", flush=True)

    aucs_df = pd.DataFrame(auc_rows)
    aucs_df.to_csv(aucs_out, index=False)
    print(f"\nWrote {aucs_out} ({len(aucs_df)} rows)", flush=True)

    # ----- Paired delta analysis for the two dyadic comparisons -----
    pivot = aucs_df.pivot_table(
        index=["seed", "fold"], columns="spec_idx", values="auc"
    ).reset_index()

    paired_rows = []
    for better_idx, base_idx, label in [
        (3, 2, "FE+intrinsic+dyadic over FE+intrinsic"),
        (5, 4, "FE+intrinsic+prodscale+dyadic over FE+intrinsic+prodscale"),
    ]:
        if better_idx not in pivot or base_idx not in pivot:
            continue
        deltas = pivot[better_idx] - pivot[base_idx]
        n = int(deltas.size)
        n_pos = int((deltas > 0).sum())
        mean_delta = float(deltas.mean())
        std_delta = float(deltas.std(ddof=1))
        se_mean = std_delta / np.sqrt(n)
        ci_lo = mean_delta - 1.96 * se_mean
        ci_hi = mean_delta + 1.96 * se_mean
        paired_rows.append({
            "comparison": label,
            "n_observations": n,
            "n_seeds": n_seeds,
            "mean_delta": mean_delta,
            "sd_delta": std_delta,
            "se_mean": se_mean,
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "n_positive": n_pos,
            "share_positive": n_pos / max(n, 1),
            "min_delta": float(deltas.min()),
            "max_delta": float(deltas.max()),
        })

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(paired_out, index=False)
    print(f"\n=== Paired Delta Summary (Repeated Franchise CV, n_seeds={n_seeds}) ===\n",
          flush=True)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(paired_df.round(4).to_string(index=False))
    print(f"\nWrote {paired_out}", flush=True)


if __name__ == "__main__":
    main()
