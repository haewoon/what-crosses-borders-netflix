"""Shared matplotlib settings for paper figures (AAAI-27 camera-ready rules).

The kit requires no Type 3 fonts and at least 9-point text inside figures, measured
at printed size. Figures are therefore drawn at their final width (TEXTWIDTH for
figure*, COLUMNWIDTH for single-column figures) and included without scaling.
"""
from __future__ import annotations

import matplotlib.pyplot as plt

TEXTWIDTH = 7.0  # inches, aaai2027.sty \textwidth
COLUMNWIDTH = 3.3  # inches, aaai2027.sty \columnwidth
MIN_PT = 9


def apply() -> None:
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": MIN_PT,
        "axes.titlesize": MIN_PT,
        "axes.labelsize": MIN_PT,
        "xtick.labelsize": MIN_PT,
        "ytick.labelsize": MIN_PT,
        "legend.fontsize": MIN_PT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    })
