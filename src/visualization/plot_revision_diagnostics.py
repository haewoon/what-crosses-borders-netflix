#!/usr/bin/env python3
"""
Plot the appendix calibration figure and the collapsed-dyad coefficient plot.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style  # noqa: E402


REV_DIR = Path("results/revision_hit_model")
FIG_DIR = Path("figures")
paper_style.apply()

CALIB_LABELS = ["FE only", "FE + geography", "Full dyadic block"]
CALIB_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
# Distinct markers and line styles keep the three models apart in grayscale print.
CALIB_MARKERS = ["o", "s", "^"]
CALIB_LINESTYLES = ["-", "--", ":"]


def plot_calibration_pair(out_path: Path) -> None:
    """Both calibration panels in one PDF at print width (appendix figure)."""
    panels = [
        (REV_DIR / "main_block_calibration.csv", ["FE_only", "FE_plus_geography", "full_block"],
         "(a) FE and dyadic blocks"),
        (REV_DIR / "content_control_calibration.csv",
         ["FE_plus_content_controls", "FE_plus_geography_plus_content_controls", "full_block_plus_content_controls"],
         "(b) Adding expanded metadata"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(paper_style.TEXTWIDTH, 2.9))
    for ax, (path, models, title) in zip(axes, panels):
        df = pd.read_csv(path)
        df = df[df["model"].isin(models)]
        for model, label, color, marker, ls in zip(models, CALIB_LABELS, CALIB_COLORS, CALIB_MARKERS, CALIB_LINESTYLES):
            sub = df[df["model"] == model].sort_values("predicted_rate")
            ax.plot(sub["predicted_rate"], sub["observed_rate"], marker=marker, markersize=3.5,
                    markerfacecolor="white", markeredgewidth=0.8, linestyle=ls,
                    linewidth=1.0, label=label, color=color)
        lims = [0, max(0.35, float(df["predicted_rate"].max()) * 1.05)]
        ax.plot(lims, lims, linestyle="-", color="#999999", linewidth=0.6, zorder=0)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("Mean predicted hit probability")
        ax.set_title(title, loc="left", pad=4)
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.5)
    axes[0].set_ylabel("Observed hit rate")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_coefficients(input_path: Path, out_path: Path) -> None:
    if not input_path.exists():
        return
    df = pd.read_csv(input_path)
    if "ci_low" not in df.columns and {"coef", "se"}.issubset(df.columns):
        df["ci_low"] = np.exp(df["coef"] - 1.96 * df["se"])
        df["ci_high"] = np.exp(df["coef"] + 1.96 * df["se"])
    keep_model = "collapsed_full_block"
    keep_terms = [
        "Log_Dist_Geo",
        "Dist_Hofstede",
        "Lang_Match",
        "Log_LLS_Max",
        "Log_SCI",
        "Log_Trade",
        "Colonial_Tie",
        "Religion_Match",
    ]
    labels = {
        "Log_Dist_Geo": "Log geographic distance",
        "Dist_Hofstede": "Hofstede distance",
        "Lang_Match": "Common language",
        "Log_LLS_Max": "Lexicon similarity",
        "Log_SCI": "Social connectedness",
        "Log_Trade": "Trade linkage",
        "Colonial_Tie": "Colonial tie",
        "Religion_Match": "Religion match",
    }
    df = df[(df["model"] == keep_model) & df["term"].isin(keep_terms)].copy()
    if df.empty:
        return

    term_order = keep_terms[::-1]
    y_pos = np.arange(len(term_order))

    fig, ax = plt.subplots(figsize=(paper_style.COLUMNWIDTH, 2.6))
    sub = df.set_index("term").reindex(term_order).reset_index()
    x = sub["odds_ratio"].to_numpy(dtype=float)
    xerr = np.vstack(
        [
            x - sub["ci_low"].to_numpy(dtype=float),
            sub["ci_high"].to_numpy(dtype=float) - x,
        ]
    )
    ax.errorbar(
        x,
        y_pos,
        xerr=xerr,
        fmt="o",
        color="#1f77b4",
        ecolor="#1f77b4",
        elinewidth=0.9,
        capsize=2,
        markersize=3.5,
    )
    ax.axvline(1.0, color="black", linestyle="--", linewidth=0.7, alpha=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([labels[t] for t in term_order])
    ax.set_xlabel("Odds ratio (collapsed dyad GLM)")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    # Paper figures: drawn at print width, written straight to figures.
    plot_calibration_pair(FIG_DIR / "appendix_calibration.pdf")
    plot_coefficients(REV_DIR / "dyad_collapsed_coefficients.csv", FIG_DIR / "dyad_coefficient_plot.pdf")


if __name__ == "__main__":
    main()
