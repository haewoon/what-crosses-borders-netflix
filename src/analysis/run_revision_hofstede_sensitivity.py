#!/usr/bin/env python3
"""
Hofstede sensitivity.

The collapsed-dyad GLM in the paper estimates a Hofstede distance coefficient
near zero, and Hofstede has well-known measurement-validity
critiques. This sensitivity refits the FE -> FE+geography -> full-block
ladder with Hofstede dropped from the geography block. If the ladder ordering
is unchanged, Hofstede is doing no work in the main story.

Outputs:
  results/revision_anchor/hofstede_drop_summary.csv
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
    FEATURE_COLS,
    MODEL_SPECS,
    assign_balanced_title_folds,
    build_design,
    make_encoders,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

OUT_DIR = Path("results/revision_anchor")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(msg)
    sys.stdout.flush()


def fast_model() -> LogisticRegression:
    return ConvergedLR()


def cv_auc(df, spec, encoders, fold_map):
    x, y = build_design(df, encoders, spec)
    fold_ids = df["title"].map(fold_map).to_numpy(dtype=int)
    aucs = []
    for fold in sorted(np.unique(fold_ids)):
        train_idx = np.where(fold_ids != fold)[0]
        test_idx = np.where(fold_ids == fold)[0]
        if len(test_idx) == 0:
            continue
        m = fast_model()
        m.fit(x[train_idx], y[train_idx])
        pred = m.predict_proba(x[test_idx])[:, 1]
        aucs.append(float(roc_auc_score(y[test_idx], pred)))
    return aucs


def main() -> None:
    cache = Path("data/cache/matched_panel.pkl")
    log("[A7] Loading cached matched panel...")
    with cache.open("rb") as f:
        df = pickle.load(f)

    encoders = make_encoders(df)
    fold_map, _ = assign_balanced_title_folds(df, n_folds=5, seed=42)

    feats_no_hofstede = [c for c in FEATURE_COLS if c != "Dist_Hofstede"]
    specs = OrderedDict(
        [
            ("FE_only", MODEL_SPECS["FE_only"]),
            (
                "FE_plus_geography_with_hofstede",
                {"numeric_cols": ["Log_Dist_Geo", "Dist_Hofstede"], "include_origin_fe": True, "include_consumer_fe": True},
            ),
            (
                "FE_plus_geography_no_hofstede",
                {"numeric_cols": ["Log_Dist_Geo"], "include_origin_fe": True, "include_consumer_fe": True},
            ),
            (
                "full_block_with_hofstede",
                MODEL_SPECS["full_block"],
            ),
            (
                "full_block_no_hofstede",
                {"numeric_cols": feats_no_hofstede, "include_origin_fe": True, "include_consumer_fe": True},
            ),
        ]
    )

    rows = []
    for name, spec in specs.items():
        aucs = cv_auc(df, spec, encoders, fold_map)
        rows.append(
            {
                "model": name,
                "n_obs": int(len(df)),
                "cv_auc_mean": float(np.mean(aucs)),
                "cv_auc_std": float(np.std(aucs)),
                "cv_auc_min": float(np.min(aucs)),
                "cv_auc_max": float(np.max(aucs)),
            }
        )
        log(f"  -> {name}: cv_auc={np.mean(aucs):.4f} (range {min(aucs):.4f}-{max(aucs):.4f})")

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "hofstede_drop_summary.csv", index=False)
    log("[A7] DONE.")
    log(summary.to_string(index=False))


if __name__ == "__main__":
    main()
