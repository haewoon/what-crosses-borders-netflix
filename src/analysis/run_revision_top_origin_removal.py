#!/usr/bin/env python3
"""
Top-origin removal sensitivity.

Tests whether the FE-only AUC (origin+consumer FE) is driven solely
by the dominance of US/GB/KR exporters. We remove these origins from the
matched panel and refit the FE ladder. If the ordering survives, the
hierarchy-first claim is not just a prevalence-of-blockbuster-exporters story.

We also report a "top-1 (US) removed" version for finer attribution.

NOTE: Every fit uses _lr_fit.ConvergedLR (lbfgs, L2, C=4.0, fit to convergence), as the main
ladder in run_hit_model_revision.py does.

Outputs:
  results/revision_anchor/top_origin_removal_summary.csv
  results/revision_anchor/top_origin_removal_fold_aucs.csv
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_hit_model_revision import (  # type: ignore
    MODEL_SPECS,
    assign_balanced_title_folds,
    build_design,
    make_encoders,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

OUT_DIR = Path("results/revision_anchor")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Focus on two rungs: is FE_only AUC robust
# to dropping the top exporters? Origin_FE_only also reported for context.
RUNGS = OrderedDict(
    [
        ("origin_FE_only", MODEL_SPECS["origin_FE_only"]),
        ("FE_only", MODEL_SPECS["FE_only"]),
    ]
)


REMOVE_SETS: "OrderedDict[str, set[str]]" = OrderedDict(
    [
        ("baseline_full", set()),
        ("drop_US", {"US"}),
        ("drop_top3", {"US", "GB", "KR"}),
        ("drop_top5", {"US", "GB", "KR", "JP", "ES"}),
    ]
)


def log(msg: str) -> None:
    print(msg)
    sys.stdout.flush()


def fast_model() -> LogisticRegression:
    return ConvergedLR()


def fit_and_cv(df: pd.DataFrame, spec: dict, encoders, fold_map: dict[str, int]):
    x, y = build_design(df, encoders, spec)
    fold_ids = df["title"].map(fold_map).to_numpy(dtype=int)
    fold_aucs = []
    fold_records = []
    for fold in sorted(np.unique(fold_ids)):
        train_idx = np.where(fold_ids != fold)[0]
        test_idx = np.where(fold_ids == fold)[0]
        if len(test_idx) == 0:
            continue
        m = fast_model()
        m.fit(x[train_idx], y[train_idx])
        pred = m.predict_proba(x[test_idx])[:, 1]
        auc = roc_auc_score(y[test_idx], pred)
        fold_aucs.append(float(auc))
        fold_records.append(
            {
                "fold": int(fold),
                "fold_auc": float(auc),
                "n_test_rows": int(len(test_idx)),
            }
        )
    return fold_aucs, fold_records


def main() -> None:
    cache = Path("data/cache/matched_panel.pkl")
    if not cache.exists():
        raise SystemExit("Run _cache_matched_panel.py first.")
    log(f"[A2] Loading cached matched panel from {cache}...")
    with cache.open("rb") as f:
        df_full = pickle.load(f)

    summary_path = OUT_DIR / "top_origin_removal_summary.csv"
    fold_path = OUT_DIR / "top_origin_removal_fold_aucs.csv"
    if summary_path.exists():
        existing = pd.read_csv(summary_path)
        done_keys = set(zip(existing["removal_set"], existing["model"]))
        summary_rows = existing.to_dict("records")
    else:
        done_keys = set()
        summary_rows = []
    if fold_path.exists():
        fold_rows = pd.read_csv(fold_path).to_dict("records")
    else:
        fold_rows = []

    for label, drop_origins in REMOVE_SETS.items():
        df = df_full[~df_full["origin"].isin(drop_origins)].copy().reset_index(drop=True)
        log(
            f"[A2] {label}: dropped={sorted(drop_origins) or 'none'}, "
            f"n_obs={len(df):,}, n_titles={df['title'].nunique():,}, "
            f"n_origins={df['origin'].nunique()}, hit_rate={df['hit'].mean():.4f}"
        )
        encoders = make_encoders(df)
        title_fold_map, _ = assign_balanced_title_folds(df, n_folds=5, seed=42)

        for rung_name, spec in RUNGS.items():
            if (label, rung_name) in done_keys:
                log(f"  -> skip {rung_name} (cached)")
                continue
            fold_aucs, fold_records = fit_and_cv(df, spec, encoders, title_fold_map)
            summary_rows.append(
                {
                    "removal_set": label,
                    "removed_origins": ",".join(sorted(drop_origins)) if drop_origins else "",
                    "model": rung_name,
                    "n_obs": int(len(df)),
                    "n_titles": int(df["title"].nunique()),
                    "n_origins": int(df["origin"].nunique()),
                    "hit_rate": float(df["hit"].mean()),
                    "cv_auc_mean": float(np.mean(fold_aucs)),
                    "cv_auc_std": float(np.std(fold_aucs)),
                    "cv_auc_min": float(np.min(fold_aucs)),
                    "cv_auc_max": float(np.max(fold_aucs)),
                }
            )
            for r in fold_records:
                fold_rows.append({"removal_set": label, "model": rung_name, **r})
            log(
                f"  -> {rung_name}: cv_auc={np.mean(fold_aucs):.4f} "
                f"(min={min(fold_aucs):.4f}, max={max(fold_aucs):.4f})"
            )
            # Incremental save after each rung so progress survives bash timeouts.
            pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
            pd.DataFrame(fold_rows).to_csv(fold_path, index=False)

    log("[A2] DONE.")
    summary = pd.DataFrame(summary_rows)
    log(summary[["removal_set", "removed_origins", "model", "cv_auc_mean", "cv_auc_std"]].to_string(index=False))


if __name__ == "__main__":
    main()
