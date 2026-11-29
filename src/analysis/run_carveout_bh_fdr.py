"""Benjamini-Hochberg correction for the 36 origin x genre interactions.

Reads results/broader_panel/carveout_ge10.csv (run_carveout_ge10.py) and writes
results/broader_panel/carveout_ge10_bh_fdr.csv with adjusted p-values and the
q = 0.05 / 0.01 survival flags cited in the paper. Run from the repo root.
"""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

SRC = "results/broader_panel/carveout_ge10.csv"
OUT = "results/broader_panel/carveout_ge10_bh_fdr.csv"


def main():
    c = pd.read_csv(SRC).sort_values("p").reset_index(drop=True)
    c["rank"] = np.arange(1, len(c) + 1)
    r5 = multipletests(c["p"], alpha=0.05, method="fdr_bh")
    r1 = multipletests(c["p"], alpha=0.01, method="fdr_bh")
    c["p_bh_adj"], c["survives_bh_q05"], c["survives_bh_q01"] = r5[1], r5[0], r1[0]
    c.to_csv(OUT, index=False)
    pos = c[c["survives_bh_q05"] & (c["OR"] > 1)]
    print(f"{int(c['survives_bh_q05'].sum())} of {len(c)} survive BH q=0.05; positive: {pos['term'].tolist()}")


if __name__ == "__main__":
    main()
