"""Intrinsic-layer ladder under franchise/collection-grouped CV.

Companion to `_intrinsic_phase1.py`. The
default title-grouped CV can split TV seasons (Stranger Things S1 in train,
S2 in test) and movie franchises (e.g., Marvel) across folds, plausibly
inflating the content-layer AUC because franchise indicators and series-level
content patterns leak across the train/test boundary.

This script builds a stricter group key:
  1. Movies with a TMDB `belongs_to_collection.id`  -> use collection_id
  2. Otherwise (movies without collection, all TV shows) -> use TMDB id
     (TV-show TMDB ids are shared across seasons that map to the same show)
  3. Unmatched titles (no TMDB id) -> use show_title itself

The resulting fold assignment ensures that all observations sharing a
franchise/series/movie collection land in a single fold, so franchise and
series-level signal cannot leak between train and test.

Run: python src/analysis/_intrinsic_phase1_franchise_cv.py <spec_idx>
  spec_idx 0 = FE_only
  spec_idx 1 = FE+minimal
  spec_idx 2 = FE+intrinsic
  spec_idx 3 = FE+intrinsic+dyadic
  spec_idx 4 = FE+intrinsic+prodscale (sensitivity)
  spec_idx 5 = FE+intrinsic+prodscale+dyadic (sensitivity)

Output: results/revision_hit_model/phase1_intrinsic_franchise_spec{idx}.csv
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
    build_design,
    load_raw_netflix,
    load_tmdb_lookup,
    make_encoders,
)

PANEL_CACHE = Path("data/cache/matched_panel.pkl")
RICH_CSV = Path("data/cache/phase1_rich_content.csv")
GROUP_CACHE = Path("data/cache/franchise_group_map.csv")
OUT_DIR = Path("results/revision_hit_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_franchise_group_map() -> pd.DataFrame:
    """Build a (title -> group_id) map using TMDB collection / show id."""
    if GROUP_CACHE.exists():
        return pd.read_csv(GROUP_CACHE)

    raw = load_raw_netflix()
    cache_to_id, meta_by_id = load_tmdb_lookup()

    # show_title -> cache_key (use the same logic as build_title_metadata)
    show_to_cache = (
        raw.groupby("show_title")["cache_key"].first().reset_index()
        if "cache_key" in raw.columns
        else None
    )
    # If raw doesn't carry cache_key, derive via the same canonical path the
    # main pipeline uses: build_title_metadata picks the first cache_key per
    # show_title. Either way, we want one cache_key per title.
    if show_to_cache is None:
        from run_hit_model_revision import build_title_metadata
        title_meta = build_title_metadata(raw)
        show_to_cache = title_meta[["show_title", "cache_key"]] if "show_title" in title_meta.columns else (
            title_meta.reset_index().rename(columns={"index": "show_title"})[["show_title", "cache_key"]]
        )

    rows = []
    for r in show_to_cache.itertuples(index=False):
        title = r.show_title
        cache_key = r.cache_key
        tmdb_id = cache_to_id.get(cache_key)
        meta = meta_by_id.get(tmdb_id) if tmdb_id is not None else None

        group_id = None
        group_kind = "title_fallback"
        if meta is not None:
            collection = meta.get("belongs_to_collection")
            if isinstance(collection, dict) and collection.get("id"):
                group_id = f"coll_{collection.get('id')}"
                group_kind = "collection"
            elif tmdb_id is not None:
                group_id = f"tmdb_{tmdb_id[0]}_{tmdb_id[1]}"
                group_kind = "tmdb_id"
        if group_id is None:
            group_id = f"title_{title}"
            group_kind = "title_fallback"
        rows.append({"title": title, "group_id": group_id, "group_kind": group_kind})
    out = pd.DataFrame(rows)
    out.to_csv(GROUP_CACHE, index=False)
    return out


def assign_balanced_group_folds(df: pd.DataFrame, group_map: pd.DataFrame,
                                 n_folds: int = 5, seed: int = 42) -> dict[str, int]:
    """Greedy balanced fold assignment by group (collection / show / title)."""
    df_g = df.merge(group_map[["title", "group_id"]], on="title", how="left")
    df_g["group_id"] = df_g["group_id"].fillna(df_g["title"].apply(lambda t: f"title_{t}"))
    group_stats = (
        df_g.groupby("group_id")
        .agg(n_rows=("hit", "size"), n_pos=("hit", "sum"))
        .reset_index()
    )
    rng = np.random.default_rng(seed)
    group_stats["tie_break"] = rng.random(len(group_stats))
    group_stats = group_stats.sort_values(
        ["n_pos", "n_rows", "tie_break"], ascending=[False, False, True]
    ).reset_index(drop=True)

    fold_pos = np.zeros(n_folds, dtype=float)
    fold_rows = np.zeros(n_folds, dtype=float)
    fold_counts = np.zeros(n_folds, dtype=int)
    group_to_fold = {}
    for row in group_stats.itertuples(index=False):
        # titles (groups) with hits go to the fold with the fewest hits so far; those without hits do not change that
        # count, so they go to the fold with the fewest rows (otherwise all of them land in one fold)
        order = np.lexsort((fold_rows, fold_counts, fold_pos)) if row.n_pos > 0 else np.lexsort((fold_counts, fold_pos, fold_rows))
        f = int(order[0])
        group_to_fold[row.group_id] = f
        fold_pos[f] += row.n_pos
        fold_rows[f] += row.n_rows
        fold_counts[f] += 1
    title_to_fold = (
        df_g.groupby("title")["group_id"].first().map(group_to_fold).to_dict()
    )
    return title_to_fold, group_stats, group_to_fold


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
    print(f"Spec[{spec_idx}]: {label} (n_numeric={len(numeric_cols)}) "
          f"[franchise-grouped CV]", flush=True)

    encoders = make_encoders(df)
    title_to_fold, group_stats, group_to_fold = assign_balanced_group_folds(
        df, group_map, n_folds=5, seed=42
    )
    fold_id = df["title"].map(title_to_fold).to_numpy()
    if pd.isna(fold_id).any():
        n_missing = int(pd.isna(fold_id).sum())
        print(f"  WARN: {n_missing} rows with no fold assignment; assigning to fold 0", flush=True)
        fold_id = pd.Series(fold_id).fillna(0).astype(int).to_numpy()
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
        print(f"  fold {f}: AUC={a:.4f} (n_test={int(is_test.sum()):,}, "
              f"hit_rate={float(y[is_test].mean()):.3f}) ({time.time()-t0:.1f}s)", flush=True)

    row = {"spec": label, "aucs": aucs,
           "mean_auc": float(np.mean(aucs)), "std_auc": float(np.std(aucs)),
           "cv_kind": "franchise_grouped"}
    out_path = OUT_DIR / f"phase1_intrinsic_franchise_spec{spec_idx}.csv"
    pd.DataFrame([row]).to_csv(out_path, index=False)
    print(f"Wrote {out_path}: mean={row['mean_auc']:.4f} std={row['std_auc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
