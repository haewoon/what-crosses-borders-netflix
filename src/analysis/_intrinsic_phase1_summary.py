"""Aggregate the 6 spec outputs from _intrinsic_phase1.py into a single ladder summary.

Run after all 6 specs (0..5) have been executed:
    python src/analysis/_intrinsic_phase1_summary.py

Outputs:
    results/revision_hit_model/phase1_intrinsic_ladder_summary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("results/revision_hit_model")
SUMMARY_PATH = OUT_DIR / "phase1_intrinsic_ladder_summary.csv"


def main():
    rows = []
    for spec_idx in range(6):
        path = OUT_DIR / f"phase1_intrinsic_spec{spec_idx}.csv"
        if not path.exists():
            print(f"  [skip] {path} not found")
            continue
        df = pd.read_csv(path)
        rows.append({
            "spec_idx": spec_idx,
            "spec": df["spec"].iloc[0],
            "mean_auc": float(df["mean_auc"].iloc[0]),
            "std_auc": float(df["std_auc"].iloc[0]),
            "aucs": df["aucs"].iloc[0],
        })
    if not rows:
        print("\nNo spec output files found in results/revision_hit_model/.")
        print("Did the per-spec runs succeed? Check the per-spec logs in logs/intrinsic_spec*.log")
        return
    summary = pd.DataFrame(rows).sort_values("spec_idx").reset_index(drop=True)
    summary.to_csv(SUMMARY_PATH, index=False)

    # Pretty-print the ladder with deltas to anchor the body discussion.
    print(f"\n=== Intrinsic-Layer Ladder ({len(summary)} specs) ===\n")
    if len(summary) == 0:
        print("(no spec outputs found)")
        return
    fe_only = summary.loc[summary["spec"] == "FE_only", "mean_auc"]
    fe_only_auc = float(fe_only.iloc[0]) if len(fe_only) else float("nan")
    intrinsic = summary.loc[summary["spec"] == "FE+intrinsic", "mean_auc"]
    intrinsic_auc = float(intrinsic.iloc[0]) if len(intrinsic) else float("nan")

    for _, r in summary.iterrows():
        delta_fe = r["mean_auc"] - fe_only_auc if not np.isnan(fe_only_auc) else float("nan")
        delta_intrinsic = r["mean_auc"] - intrinsic_auc if not np.isnan(intrinsic_auc) else float("nan")
        print(
            f"  [{r['spec_idx']}] {r['spec']:<38} "
            f"AUC={r['mean_auc']:.4f} ± {r['std_auc']:.4f}  "
            f"Δ_vs_FE={delta_fe:+.4f}  "
            f"Δ_vs_intrinsic={delta_intrinsic:+.4f}"
        )

    print(f"\nWrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
