#!/usr/bin/env python3
"""
Profile the matched-sample Netflix FE-only baseline for appendix diagnostics.

To keep estimation fast, the title-level panel is collapsed to origin-consumer
cells and fit as a grouped-binomial GLM:

    hit_rate_ib ~ alpha_i + gamma_b

with frequency weights equal to the number of title observations in each cell.

Outputs:
  results/hit_prediction/fe_baseline_profile/
    - all_origins_*.{csv,png,pdf}
    - major_origins_*.{csv,png,pdf}
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycountry
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.abspath("."))
from src.analysis.run_hit_prediction_model import build_title_hit_panel, load_netflix

plt.rcParams["font.family"] = "DejaVu Sans"


OUT_DIR = Path("results/hit_prediction/fe_baseline_profile")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def iso_label(code: str) -> str:
    code = str(code).upper()
    special = {
        "RE": "Reunion",
        "MQ": "Martinique",
        "GP": "Guadeloupe",
        "NC": "New Caledonia",
        "TT": "Trinidad and Tobago",
        "BS": "Bahamas",
        "SV": "El Salvador",
    }
    try:
        c = pycountry.countries.get(alpha_2=code)
        if c is not None:
            return c.name
    except Exception:
        pass
    return special.get(code, code)


def load_matched_panel() -> pd.DataFrame:
    raw = load_netflix()
    panel = build_title_hit_panel(raw, strict=False)
    gravity = pd.read_csv("results/gravity_features.csv").rename(
        columns={"Origin": "origin", "Target": "consumer"}
    )
    keys = gravity[["origin", "consumer"]].drop_duplicates()
    return panel.merge(keys, on=["origin", "consumer"], how="inner")


def filter_major_origins(panel: pd.DataFrame, min_titles: int = 100) -> pd.DataFrame:
    counts = panel.groupby("origin")["title"].nunique().reset_index(name="n_titles")
    keep = set(counts.loc[counts["n_titles"] >= min_titles, "origin"])
    return panel[panel["origin"].isin(keep)].copy()


def collapse_panel(panel: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        panel.groupby(["origin", "consumer"])
        .agg(
            n_obs=("hit", "size"),
            n_hits=("hit", "sum"),
            n_titles=("title", "nunique"),
        )
        .reset_index()
    )
    grouped["hit_rate"] = grouped["n_hits"] / grouped["n_obs"]
    return grouped


def fit_grouped_binomial(cells: pd.DataFrame):
    formula = "hit_rate ~ C(origin) + C(consumer)"
    model = smf.glm(
        formula=formula,
        data=cells,
        family=sm.families.Binomial(),
        freq_weights=cells["n_obs"],
    )
    result = model.fit(maxiter=200)
    if not result.converged:
        raise RuntimeError("grouped-binomial GLM did not converge")
    return result


def build_effect_df(result, cells: pd.DataFrame, group_name: str) -> pd.DataFrame:
    intercept = float(result.params.get("Intercept", 0.0))
    levels = sorted(cells[group_name].unique())
    effects = pd.DataFrame({group_name: levels})
    effects["coef_raw"] = 0.0

    prefix = f"C({group_name})[T."
    for idx, value in effects[group_name].items():
        term = f"{prefix}{value}]"
        effects.at[idx, "coef_raw"] = float(result.params.get(term, 0.0))

    effects["logit_effect"] = intercept + effects["coef_raw"]

    stats = (
        cells.groupby(group_name)
        .agg(
            n_obs=("n_obs", "sum"),
            n_hits=("n_hits", "sum"),
            n_titles=("n_titles", "sum"),
        )
        .reset_index()
    )
    stats["hit_rate"] = stats["n_hits"] / stats["n_obs"]
    effects = effects.merge(stats, on=group_name, how="left")

    weighted_mean = np.average(effects["logit_effect"], weights=effects["n_obs"])
    effects["logit_effect_centered"] = effects["logit_effect"] - weighted_mean
    effects["odds_ratio_vs_avg"] = np.exp(effects["logit_effect_centered"])
    effects["label"] = effects[group_name].map(iso_label)
    return effects.sort_values("logit_effect_centered", ascending=False)


def build_scatter(origin_df: pd.DataFrame, consumer_df: pd.DataFrame) -> pd.DataFrame:
    scatter = origin_df.merge(
        consumer_df,
        left_on="origin",
        right_on="consumer",
        how="outer",
        suffixes=("_origin", "_consumer"),
    )
    scatter["country"] = scatter["origin"].fillna(scatter["consumer"])
    scatter["origin_effect"] = scatter["logit_effect_centered_origin"]
    scatter["consumer_effect"] = scatter["logit_effect_centered_consumer"]
    scatter["origin_n_titles"] = scatter["n_titles_origin"].fillna(0)
    scatter["consumer_n_obs"] = scatter["n_obs_consumer"].fillna(0)
    scatter["label"] = scatter["country"].map(iso_label)
    scatter["quadrant"] = "low-low"
    scatter.loc[
        (scatter["origin_effect"] >= 0) & (scatter["consumer_effect"] >= 0), "quadrant"
    ] = "high-high"
    scatter.loc[
        (scatter["origin_effect"] >= 0) & (scatter["consumer_effect"] < 0), "quadrant"
    ] = "high-origin-low-consumer"
    scatter.loc[
        (scatter["origin_effect"] < 0) & (scatter["consumer_effect"] >= 0), "quadrant"
    ] = "low-origin-high-consumer"
    return scatter


def save_bar_plot(df: pd.DataFrame, code_col: str, effect_col: str, title: str, out_path: Path) -> None:
    top = df.nlargest(10, effect_col)
    bottom = df.nsmallest(10, effect_col)
    plot_df = pd.concat([top, bottom]).drop_duplicates(subset=[code_col]).sort_values(effect_col)
    colors = ["#1f77b4" if x >= 0 else "#d62728" for x in plot_df[effect_col]]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(plot_df[code_col], plot_df[effect_col], color=colors, alpha=0.85)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Centered log-odds contribution")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def save_scatter(scatter: pd.DataFrame, out_path: Path, title: str) -> None:
    palette = {
        "high-high": "#1f77b4",
        "high-origin-low-consumer": "#ff7f0e",
        "low-origin-high-consumer": "#2ca02c",
        "low-low": "#d62728",
    }

    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    for quadrant, sub in scatter.groupby("quadrant"):
        ax.scatter(
            sub["consumer_effect"],
            sub["origin_effect"],
            s=35 + np.sqrt(sub["origin_n_titles"].clip(lower=0)) * 4,
            alpha=0.74,
            c=palette[quadrant],
            label=quadrant,
            edgecolors="white",
            linewidths=0.4,
        )

    ax.axhline(0, color="black", linewidth=1, alpha=0.75)
    ax.axvline(0, color="black", linewidth=1, alpha=0.75)
    ax.set_xlabel("Consumer FE (centered log-odds)")
    ax.set_ylabel("Origin FE (centered log-odds)")
    ax.set_title(title)

    label_mask = (
        (scatter["origin_effect"].abs() >= 0.45)
        | (scatter["consumer_effect"].abs() >= 0.18)
        | scatter["country"].isin(["US", "GB", "KR", "JP", "IN", "CA", "AU", "NZ", "SG", "PH", "TH"])
    )
    for _, row in scatter.loc[label_mask].iterrows():
        ax.text(
            row["consumer_effect"],
            row["origin_effect"],
            row["country"],
            fontsize=8,
            ha="left",
            va="bottom",
        )

    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def run_profile(panel: pd.DataFrame, prefix: str, title_prefix: str) -> None:
    cells = collapse_panel(panel)
    result = fit_grouped_binomial(cells)

    origin_df = build_effect_df(result, cells, "origin")
    consumer_df = build_effect_df(result, cells, "consumer")
    scatter = build_scatter(origin_df, consumer_df)

    origin_df.to_csv(OUT_DIR / f"{prefix}_origin_effects.csv", index=False)
    consumer_df.to_csv(OUT_DIR / f"{prefix}_consumer_effects.csv", index=False)
    scatter.to_csv(OUT_DIR / f"{prefix}_quadrants.csv", index=False)

    save_bar_plot(
        origin_df,
        "origin",
        "logit_effect_centered",
        f"{title_prefix}: origin FE extremes",
        OUT_DIR / f"{prefix}_origin_bars.png",
    )
    save_bar_plot(
        consumer_df,
        "consumer",
        "logit_effect_centered",
        f"{title_prefix}: consumer FE extremes",
        OUT_DIR / f"{prefix}_consumer_bars.png",
    )
    save_scatter(
        scatter,
        OUT_DIR / f"{prefix}_scatter.png",
        f"{title_prefix}: origin vs consumer effects",
    )


def main() -> None:
    panel = load_matched_panel()
    run_profile(panel, "all_origins", "All origins FE-only baseline")
    run_profile(filter_major_origins(panel, min_titles=100), "major_origins", "Major-origins FE-only baseline")
    print(f"Saved FE baseline profile outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
