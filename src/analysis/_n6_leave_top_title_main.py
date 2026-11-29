"""Leave-top-title robustness on the MAIN analysis panel (origins with >= 10 titles, no dyadic).

Parallel to _n6_leave_top_title.py but matches the body's primary (origin × genre)
interaction results. Each focal cell is refit after removing top-1 / top-3
cross-bordering pure-origin titles. The titles are read from
results/revision_appendix/representative_titles_per_cell.csv (run_representative_titles.py),
so the removals always match the paper's representative-titles table.

Outputs: results/broader_panel/leave_top_title_main_panel.csv
"""
from __future__ import annotations

import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR

warnings.filterwarnings("ignore")

TOP12 = ["Genre_drama","Genre_comedy","Genre_thriller","Genre_crime","Genre_action",
         "Genre_romance","Genre_mystery","Genre_adventure","Genre_family",
         "Genre_animation","Genre_horror","Genre_documentary"]
ADMIN = ["Content_Is_TV","Content_Age_Years","Content_Release_Date_Missing"]
INTR = ["Content_Has_Runtime","Content_Runtime","Content_Is_Franchise","Content_N_Spoken_Langs"]
TARGET = ["KR","JP","IN"]
MIN_TITLES = 10

REPRESENTATIVE = Path("results/revision_appendix/representative_titles_per_cell.csv")
FOCAL_CELLS = [("KR", "Genre_drama"), ("JP", "Genre_action"), ("JP", "Genre_thriller"),
               ("JP", "Genre_family"), ("IN", "Genre_thriller")]


def focal_titles():
    """(origin, genre, top-1 titles, top-3 titles) from the representative-titles table."""
    rep = pd.read_csv(REPRESENTATIVE)
    out = []
    for origin, genre in FOCAL_CELLS:
        titles = rep[(rep["origin"] == origin) & (rep["genre"] == genre.replace("Genre_", ""))]
        titles = titles.sort_values("cb_appearances", ascending=False, kind="stable")["title"].tolist()[:3]
        if len(titles) < 3:
            sys.exit(f"fewer than three representative titles for {origin} x {genre}")
        out.append((origin, genre, titles[:1], titles))
    return out


def load_panel():
    with open("data/cache/broader_panel.pkl","rb") as f:
        df = pickle.load(f)
    rich = pd.read_csv("data/cache/phase1_rich_content.csv")
    df = df.merge(rich, on="cache_key", how="left")
    for c in [x for x in rich.columns if x != "cache_key"]:
        df[c] = df[c].fillna(0)
    title_counts = df.groupby("origin")["cache_key"].nunique()
    keep = title_counts[title_counts >= MIN_TITLES].index.tolist()
    df = df[df["origin"].isin(keep)].reset_index(drop=True)
    return df


def fit_focal(df, focal_origin, focal_genre):
    n = len(df)
    olv = sorted(df["origin"].unique())
    oi = {o:i for i,o in enumerate(olv)}
    co = df["origin"].map(oi).to_numpy().astype(int)
    clv = sorted(df["consumer"].unique())
    ci = {c:i for i,c in enumerate(clv)}
    cc = df["consumer"].map(ci).to_numpy().astype(int)
    y = df["hit"].astype(int).to_numpy()

    parts = []
    parts.append(sparse.csr_matrix((np.ones(n),(np.arange(n),co)), shape=(n,len(olv))))
    parts.append(sparse.csr_matrix((np.ones(n),(np.arange(n),cc)), shape=(n,len(clv))))
    parts.append(sparse.csr_matrix(df[TOP12+ADMIN+INTR].astype(float).to_numpy()))
    interaction_names = []
    for o in TARGET:
        if o in olv:
            ind = (df["origin"]==o).astype(float).to_numpy().reshape(-1,1)
            for g in TOP12:
                gv = df[g].astype(float).to_numpy().reshape(-1,1)
                parts.append(sparse.csr_matrix(ind*gv))
                interaction_names.append(f"{o}_{g}")
    X = sparse.hstack(parts, format="csr")

    lr = ConvergedLR()
    lr.fit(X, y)
    beta = lr.coef_.ravel()
    p = 1.0/(1.0+np.exp(-(X@beta+lr.intercept_[0])))
    w = p*(1-p)
    XtWX = (X.multiply(w[:,None])).T @ X
    XtWX = XtWX.toarray()
    np.fill_diagonal(XtWX, XtWX.diagonal()+1.0/4.0)
    cov = np.linalg.inv(XtWX)
    se = np.sqrt(np.diag(cov))

    n_main = X.shape[1] - len(interaction_names)
    target_name = f"{focal_origin}_{focal_genre}"
    if target_name not in interaction_names:
        return None
    i = interaction_names.index(target_name)
    idx = n_main + i
    b, s = beta[idx], se[idx]
    z = b/s if s>0 else float("nan")
    pval = 2*(1-norm.cdf(abs(z))) if not np.isnan(z) else float("nan")
    return {
        "or": float(np.exp(b)),
        "ci_low": float(np.exp(b-1.96*s)),
        "ci_high": float(np.exp(b+1.96*s)),
        "p": float(pval),
        "N": int(n),
    }


def find_title_rows(df, title_names):
    norm = df["title"].astype(str).str.strip().str.lower()
    targets = set(t.strip().lower() for t in title_names)
    return norm.isin(targets)


def main():
    t0 = time.time()
    df = load_panel()
    print(f"Loaded main panel: {df.shape}", flush=True)

    rows = []
    for origin, genre, top1, top3 in focal_titles():
        print(f"--- {origin} × {genre} ---", flush=True)
        base = fit_focal(df, origin, genre)
        print(f"  baseline:  OR={base['or']:.2f} CI=[{base['ci_low']:.2f}, {base['ci_high']:.2f}] N={base['N']:,}", flush=True)

        mask1 = find_title_rows(df, top1)
        df1 = df[~mask1].reset_index(drop=True)
        m1 = fit_focal(df1, origin, genre)
        print(f"  drop top-1 ({top1[0][:40]}): OR={m1['or']:.2f} CI=[{m1['ci_low']:.2f}, {m1['ci_high']:.2f}] (removed {mask1.sum():,} rows)", flush=True)

        mask3 = find_title_rows(df, top3)
        df3 = df[~mask3].reset_index(drop=True)
        m3 = fit_focal(df3, origin, genre)
        print(f"  drop top-3: OR={m3['or']:.2f} CI=[{m3['ci_low']:.2f}, {m3['ci_high']:.2f}] (removed {mask3.sum():,} rows)", flush=True)

        rows.append({"origin":origin, "genre":genre.replace("Genre_",""), "spec":"baseline",
                     "or":base["or"], "ci_low":base["ci_low"], "ci_high":base["ci_high"],
                     "p":base["p"], "n_trials":base["N"], "removed_title":""})
        rows.append({"origin":origin, "genre":genre.replace("Genre_",""), "spec":"drop_top1",
                     "or":m1["or"], "ci_low":m1["ci_low"], "ci_high":m1["ci_high"],
                     "p":m1["p"], "n_trials":m1["N"], "removed_title":top1[0]})
        rows.append({"origin":origin, "genre":genre.replace("Genre_",""), "spec":"drop_top3",
                     "or":m3["or"], "ci_low":m3["ci_low"], "ci_high":m3["ci_high"],
                     "p":m3["p"], "n_trials":m3["N"], "removed_title":" ; ".join(top3)})

    out = pd.DataFrame(rows)
    Path("results/broader_panel").mkdir(parents=True, exist_ok=True)
    out_path = "results/broader_panel/leave_top_title_main_panel.csv"
    out.to_csv(out_path, index=False)
    print(f"\nWrote {out_path} ({time.time()-t0:.0f}s)")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
