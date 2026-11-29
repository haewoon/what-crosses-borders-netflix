"""Two-panel main figure for the Beyond Blocs paper.

Panel (a): origin FE × consumer FE scatter from the FE-only matched benchmark.
           Reuses the same data as the prior Figure 1 (major_origins_scatter.pdf).
           Visualizes Layer 1 — the two-sided baseline hierarchy.

Panel (b): hit coverage × mean lag scatter for the 93 full-coverage consumer
           markets, with point size encoding domestic-content share.
           Visualizes the consumer-side reception heterogeneity that a single
           consumer-FE coefficient compresses (Section 5 Galapagos pattern).

The two panels share a small set of narrative anchor countries (KR, JP, US,
IN, MX, BR, PT, BE) highlighted in matching colors, so the reader can trace
the same country across the model-derived view (a) and the descriptive
unfolding (b).

Output: figures/main_two_panel.{pdf,png}

Run: python src/visualization/plot_main_two_panel.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy import stats

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FE_SCATTER_CSV = ROOT / "results/broader_panel/dmain_fe_scatter.csv"
DOMESTIC_CSV = ROOT / "results/domestic_impact.csv"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Narrative anchor countries that get highlighted in both panels for cross-panel
# tracing. These are the countries the body discusses by name in Sections 4-5.
ANCHORS = {
    "KR": ("South Korea", "#d62728"),     # Section 4 carve-out + Section 5 buffer
    "JP": ("Japan",       "#ff7f0e"),     # Section 4 carve-out + Section 5 exclusion
    "IN": ("India",       "#9467bd"),     # Section 4 carve-out
    "US": ("United States", "#1f77b4"),   # Reference dominant origin
    "MX": ("Mexico",      "#2ca02c"),     # Section 4 attenuation example
    "BR": ("Brazil",      "#8c564b"),     # Diverse consumer
    "PT": ("Portugal",    "#17becf"),     # Section 5 early-adopter tail
    "BE": ("Belgium",     "#7f7f7f"),     # Section 5 early-adopter tail
}


def _load_panel_a():
    fe = pd.read_csv(FE_SCATTER_CSV)
    origin = fe[fe["side"] == "origin"].rename(columns={"fe_centered": "origin_fe"})[["code", "origin_fe"]]
    consumer = fe[fe["side"] == "consumer"].rename(columns={"fe_centered": "consumer_fe"})[["code", "consumer_fe"]]
    df = origin.merge(consumer, on="code", how="inner")
    return df


def _load_panel_b():
    df = pd.read_csv(DOMESTIC_CSV)
    # Filter to countries with full data (drop Russia and any incomplete coverage).
    df = df[df["Total_Slots"] > 4000].copy()
    # Rebuild a 2-letter ISO-ish code from the country_name for anchor matching.
    name_to_code = {
        "South Korea": "KR", "Japan": "JP", "India": "IN", "United States": "US",
        "Mexico": "MX", "Brazil": "BR", "Portugal": "PT", "Belgium": "BE",
        "Argentina": "AR", "United Kingdom": "GB", "France": "FR", "Germany": "DE",
        "Spain": "ES", "Italy": "IT", "Canada": "CA",
    }
    df["code"] = df["country_name"].map(name_to_code).fillna("")
    return df


# Label offsets (points) that keep anchor labels apart at print size.
LABEL_OFFSETS = {
    "a": {"IN": (-12, -11), "BR": (-14, 5), "BE": (3, -10), "MX": (4, 3)},
    "b": {"BE": (-17, -3), "PT": (-6, 5)},
}


def _scatter_with_anchors(ax, df, x_col, y_col, *, size_col=None, default_size=40,
                          xlabel="", ylabel="", title=None, panel="a", vline=True):
    """Draw gray dots for all countries; overlay colored markers + labels for anchors."""
    # Background: all non-anchor countries
    base = df[~df["code"].isin(ANCHORS)]
    if size_col is not None:
        s_base = 12 + 110 * (base[size_col] - df[size_col].min()) / max(
            df[size_col].max() - df[size_col].min(), 1e-9
        )
    else:
        s_base = default_size
    ax.scatter(base[x_col], base[y_col], s=s_base, c="#cccccc",
               edgecolors="#888888", linewidths=0.5, alpha=0.75, zorder=1)

    # Foreground: anchor countries
    for code, (label, color) in ANCHORS.items():
        sub = df[df["code"] == code]
        if sub.empty:
            continue
        if size_col is not None:
            s_anchor = 12 + 110 * (sub[size_col] - df[size_col].min()) / max(
                df[size_col].max() - df[size_col].min(), 1e-9
            )
        else:
            s_anchor = default_size + 14
        ax.scatter(sub[x_col], sub[y_col], s=s_anchor, c=color,
                   edgecolors="black", linewidths=0.7, alpha=0.95, zorder=3)
        x = float(sub[x_col].iloc[0])
        y = float(sub[y_col].iloc[0])
        ax.annotate(code, (x, y), xytext=LABEL_OFFSETS[panel].get(code, (4, 3)), textcoords="offset points",
                    fontsize=paper_style.MIN_PT, fontweight="bold", color=color, zorder=4)

    ax.axhline(0, color="#888888", linestyle=":", linewidth=0.7, zorder=0)
    if vline:
        ax.axvline(0, color="#888888", linestyle=":", linewidth=0.7, zorder=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=4)
    ax.grid(alpha=0.25, linewidth=0.4)


def main():
    pa = _load_panel_a()
    pb = _load_panel_b()

    # Side-by-side panels — fits ICWSM two-column page width when set as columnwidth*0.95.
    paper_style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(paper_style.TEXTWIDTH, 2.7))

    # Panel (a): Origin FE × Consumer FE — model-derived view
    _scatter_with_anchors(
        axes[0], pa,
        x_col="origin_fe", y_col="consumer_fe",
        default_size=22,
        xlabel="Origin FE (centered)",
        ylabel="Consumer FE (centered)",
        title="(a) Origin and consumer FE",
    )

    # Panel (b): Hit coverage × mean lag — descriptive consumer-side unfolding
    _scatter_with_anchors(
        axes[1], pb,
        x_col="Hit_Coverage", y_col="Lag",
        size_col="Domestic_Share",
        xlabel="Hit coverage",
        ylabel="Lag (weeks)",
        title="(b) Reception signals",
        panel="b",
        vline=False,
    )

    # Quadrant interpretation hint on panel (b): the buffer/exclusion/early-adopter
    # narrative is set up in body text, not in the figure caption.
    pb_clean = pb.dropna(subset=["Hit_Coverage", "Lag"])
    r, p = stats.pearsonr(pb_clean["Hit_Coverage"], pb_clean["Domestic_Share"])
    axes[1].set_xlim(0.38, 1.01)
    axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    axes[1].text(0.02, 0.03,
                 f"r(coverage, dom.share) = {r:.2f}",
                 transform=axes[1].transAxes,
                 va="bottom", ha="left",
                 bbox=dict(facecolor="white", alpha=0.7, edgecolor="#cccccc",
                           linewidth=0.5, pad=2))

    # Size legend for panel (b) — three reference sizes for domestic share
    handles = []
    for ds_pct, label in [(0.05, "5%"), (0.25, "25%"), (0.50, "50%")]:
        size = 12 + 110 * (ds_pct - pb["Domestic_Share"].min()) / max(
            pb["Domestic_Share"].max() - pb["Domestic_Share"].min(), 1e-9
        )
        handles.append(axes[1].scatter([], [], s=size, c="#cccccc",
                                        edgecolors="#888888", linewidths=0.5,
                                        label=f"{label}"))
    axes[1].legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.86), frameon=True, title="Domestic share",
                   title_fontsize=paper_style.MIN_PT, handletextpad=0.3, borderpad=0.3,
                   labelspacing=0.5, ncol=1)

    plt.tight_layout()
    pdf_path = FIG_DIR / "main_two_panel.pdf"
    png_path = FIG_DIR / "main_two_panel.png"
    plt.savefig(pdf_path)
    plt.savefig(png_path, dpi=200)
    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")
    print(f"Panel (a): {len(pa)} countries (origin∩consumer)")
    print(f"Panel (b): {len(pb)} countries (consumer markets, full coverage)")
    print(f"Panel (b) Pearson r(coverage, dom.share) = {r:.3f}, p={p:.2e}")


if __name__ == "__main__":
    main()
