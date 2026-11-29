"""
W7 — Sustained-hit sensitivity.

Define sustained_hit = (title appeared in market's Top-10 for ≥4 weeks).
Refit FE / FE+intrinsic / FE+intrinsic+dyadic ladder under this binary outcome
and check whether the layered ordering is preserved.
"""

import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

OUT_DIR = Path("results/revision_hit_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_PATH = Path("data/processed/netflix_top10_with_countries.csv")
PANEL_CACHE = Path("data/cache/matched_panel.pkl")
RICH_CSV = Path("data/cache/phase1_rich_content.csv")

TOP12_GENRES = [
    "Genre_drama", "Genre_comedy", "Genre_thriller", "Genre_crime", "Genre_action",
    "Genre_romance", "Genre_mystery", "Genre_adventure", "Genre_family",
    "Genre_animation", "Genre_horror", "Genre_documentary",
]
ADMIN = ["Content_Is_TV", "Content_Age_Years", "Content_Release_Date_Missing"]
INTRINSIC_EXTRA = [
    "Content_Has_Runtime", "Content_Runtime",
    "Content_Is_Franchise", "Content_N_Spoken_Langs",
]
DYADIC = [
    "Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Log_LLS_Max",
    "Log_SCI", "Log_Trade", "Colonial_Tie", "Religion_Match",
]


def main():
    t0 = time.time()
    print("Loading raw weekly + matched panel...")
    raw = pd.read_csv(RAW_PATH, parse_dates=["week"])
    # Weeks on the list per (title, market). A title is one show name (the panel's "title" column), so a name that
    # charts as both a film and a series counts the weeks of both.
    weeks_in = raw.groupby(["show_title", "country_iso2"])["week"].nunique().reset_index()
    weeks_in.rename(columns={"show_title": "title", "week": "weeks_in_top10", "country_iso2": "consumer"}, inplace=True)
    print(f"  Total (title, market) pairs: {len(weeks_in):,}")
    desc = weeks_in["weeks_in_top10"].describe(percentiles=[.5, .66, .75, .9, .95, .99])
    print(f"\nDistribution of weeks-on-list:\n{desc}")

    # Load matched panel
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
    df = df.dropna(subset=DYADIC).reset_index(drop=True)

    # Merge weeks_in onto df
    df = df.merge(weeks_in, on=["title", "consumer"], how="left")
    df["weeks_in_top10"] = df["weeks_in_top10"].fillna(0)

    # Define sustained-hit
    threshold = 4
    df["sustained_hit"] = (df["weeks_in_top10"] >= threshold).astype(int)
    print(f"\nBinary hit rate: {df['hit'].mean():.4f}")
    print(f"Sustained-hit (≥{threshold} weeks) rate: {df['sustained_hit'].mean():.4f}")

    # Sanity: among rows where binary hit=1, what fraction have weeks ≥4?
    hit_rows = df[df["hit"] == 1]
    print(f"  Among binary hit=1 rows: median weeks={hit_rows['weeks_in_top10'].median():.1f}, ≥4 weeks: {(hit_rows['weeks_in_top10']>=4).mean():.3f}")

    # Refit ladder with grouped CV
    def build_X(df, include_intrinsic=False, include_dyadic=False):
        n = len(df)
        parts = []
        origin_levels = sorted(df["origin"].unique())
        levels = [o for o in origin_levels if o != "US"]
        idx = {o: i for i, o in enumerate(levels)}
        cols = df["origin"].map(idx).fillna(-1).to_numpy().astype(int)
        rows = np.arange(n); mask = cols >= 0
        O = sparse.csr_matrix((np.ones(mask.sum()), (rows[mask], cols[mask])), shape=(n, len(levels)))
        parts.append(O)
        consumer_levels = sorted(df["consumer"].unique())
        cons_levels = [c for c in consumer_levels if c != "US"]
        cidx = {c: i for i, c in enumerate(cons_levels)}
        cols_c = df["consumer"].map(cidx).fillna(-1).to_numpy().astype(int); mask_c = cols_c >= 0
        C = sparse.csr_matrix((np.ones(mask_c.sum()), (rows[mask_c], cols_c[mask_c])), shape=(n, len(cons_levels)))
        parts.append(C)
        if include_intrinsic:
            cont_cols = TOP12_GENRES + ADMIN + INTRINSIC_EXTRA
            parts.append(sparse.csr_matrix(df[cont_cols].astype(float).to_numpy()))
        if include_dyadic:
            parts.append(sparse.csr_matrix(df[DYADIC].astype(float).to_numpy()))
        return sparse.hstack(parts, format="csr")

    print("\nFitting ladder with grouped-by-title 5-fold CV...")
    groups = df["cache_key"].values
    gkf = GroupKFold(n_splits=5)
    fold_idx = list(gkf.split(np.zeros(len(df)), df["hit"].values, groups=groups))

    rungs = []
    for label, intr, dy in [("FE_only", False, False), ("FE_intrinsic", True, False), ("FE_intrinsic_dyadic", True, True)]:
        X = build_X(df, include_intrinsic=intr, include_dyadic=dy)
        for outcome in ["hit", "sustained_hit"]:
            y = df[outcome].astype(int).to_numpy()
            aucs = []
            for tr, te in fold_idx:
                lr = ConvergedLR()
                lr.fit(X[tr], y[tr])
                p = lr.predict_proba(X[te])[:, 1]
                aucs.append(roc_auc_score(y[te], p))
            rungs.append({"spec": label, "outcome": outcome, "auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs))})
            print(f"  {label} on {outcome}: AUC = {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

    res = pd.DataFrame(rungs)
    res.to_csv(OUT_DIR / "sustained_hit_ladder.csv", index=False)

    # Compute deltas for both outcomes
    print("\n--- Layered ordering comparison ---")
    for outcome in ["hit", "sustained_hit"]:
        sub = res[res["outcome"] == outcome].set_index("spec")
        l1 = sub.loc["FE_only", "auc_mean"]
        l2 = sub.loc["FE_intrinsic", "auc_mean"]
        l3 = sub.loc["FE_intrinsic_dyadic", "auc_mean"]
        print(f"\n  {outcome}:")
        print(f"    Layer 1 (FE only):           {l1:.4f}")
        print(f"    Layer 2 (FE + intrinsic):    {l2:.4f}  Δ={l2-l1:+.4f}")
        print(f"    Layer 3 (+ dyadic):          {l3:.4f}  Δ={l3-l2:+.4f}")

    print(f"\nTotal time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
