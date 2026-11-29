"""Film/TV-stratified origin x genre signatures on D_main (broader panel).

Stratifies the paper's headline signature specification by format: broader panel, origins with >=10 titles, FE + content
interactions, no dyadic block (mirrors run_carveout_ge10.py).

Note on genre taxonomy: TMDB assigns format-specific genre vocabularies. TV
titles carry `Action & Adventure` / `Sci-Fi & Fantasy` instead of the film
tags Action, Adventure, Thriller, Romance, Horror. Cells like JP-Action and
IN-Thriller are therefore structurally film-side; the cell-count output makes
this explicit.

Outputs:
  results/broader_panel/signature_film_tv_dmain.csv
  results/broader_panel/signature_film_tv_dmain_counts.csv
  results/broader_panel/signature_film_tv_dmain_summary.txt
"""

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, "src/analysis")

from run_genre_origin_consumer_interactions import fit_with_se

TOP12 = ["Genre_drama", "Genre_comedy", "Genre_thriller", "Genre_crime",
         "Genre_action", "Genre_romance", "Genre_mystery", "Genre_adventure",
         "Genre_family", "Genre_animation", "Genre_horror", "Genre_documentary"]
ADMIN_WO_TV = ["Content_Age_Years", "Content_Release_Date_Missing"]
INTR = ["Content_Has_Runtime", "Content_Runtime", "Content_Is_Franchise",
        "Content_N_Spoken_Langs"]
TARGET = ["KR", "JP", "IN"]
KEY_CELLS = [("KR", "Genre_drama"), ("JP", "Genre_action"),
             ("JP", "Genre_thriller"), ("JP", "Genre_family"),
             ("IN", "Genre_thriller")]

OUT_DIR = Path("results/broader_panel")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_design(df):
    """Mirror run_carveout_ge10.py: full FE dummies (no reference drop)."""
    n = len(df)
    parts, names = [], []
    for side in ("origin", "consumer"):
        levels = sorted(df[side].unique())
        idx = {v: i for i, v in enumerate(levels)}
        cols = df[side].map(idx).to_numpy().astype(int)
        parts.append(sparse.csr_matrix(
            (np.ones(n), (np.arange(n), cols)), shape=(n, len(levels))))
        names.extend([f"{side}_{v}" for v in levels])
    content = TOP12 + ADMIN_WO_TV + INTR
    parts.append(sparse.csr_matrix(df[content].astype(float).to_numpy()))
    names.extend(content)
    for o in TARGET:
        if o in set(df["origin"]):
            ind = (df["origin"] == o).astype(float).to_numpy().reshape(-1, 1)
            for g in TOP12:
                gv = df[g].astype(float).to_numpy().reshape(-1, 1)
                parts.append(sparse.csr_matrix(ind * gv))
                names.append(f"origin_{o}_X_{g}")
    X = sparse.hstack(parts, format="csr")
    y = df["hit"].astype(int).to_numpy()
    return X, y, names


def main():
    t0 = time.time()
    with open("data/cache/broader_panel.pkl", "rb") as f:
        df = pickle.load(f)
    rich = pd.read_csv("data/cache/phase1_rich_content.csv")
    dup = [c for c in rich.columns if c in df.columns and c != "cache_key"]
    if dup:
        df = df.drop(columns=dup)
    df = df.merge(rich, on="cache_key", how="left")
    for c in [x for x in rich.columns if x != "cache_key"]:
        df[c] = df[c].fillna(0)
    title_counts = df.groupby("origin")["cache_key"].nunique()
    keep = title_counts[title_counts >= 10].index.tolist()
    df = df[df["origin"].isin(keep)].reset_index(drop=True)
    print(f"D_main: n_origins={len(keep)}, N={len(df):,}; "
          f"category: {df['category'].value_counts().to_dict()}")

    strata = {
        "Film": df[df["category"].str.contains("Film", case=False, na=False)],
        "TV": df[df["category"].str.contains("TV", case=False, na=False)],
    }
    assert len(strata["Film"]) + len(strata["TV"]) == len(df)

    target_terms = [f"origin_{o}_X_{g}" for o in TARGET for g in TOP12]
    all_res, counts = [], []
    for label, sub in strata.items():
        sub = sub.reset_index(drop=True)
        print(f"\n=== {label}: N={len(sub):,}, hit rate={sub['hit'].mean():.4f}, "
              f"titles={sub['cache_key'].nunique():,} ===")
        X, y, names = build_design(sub)
        t = time.time()
        res = fit_with_se(X, y, names, target_terms)
        print(f"  fit in {time.time()-t:.1f}s (X {X.shape})")
        # an origin-genre combination with no titles in this stratum has an all-zero column: its coefficient is the
        # prior (0, SE 2), not an estimate, so it is written as missing
        empty = {f"origin_{o}_X_{g}" for o in TARGET for g in TOP12
                 if not ((sub["origin"] == o) & (sub[g] == 1)).any()}
        est = ["coef", "se", "z", "p", "ci_low", "ci_high", "OR", "OR_low", "OR_high"]
        res.loc[res["term"].isin(empty), est] = np.nan
        res["stratum"] = label
        res["origin"] = res["term"].str.extract(r"origin_([A-Z]{2})_X_")
        res["genre"] = res["term"].str.extract(r"_X_(Genre_\w+)")
        all_res.append(res)
        for o in TARGET:
            for g in TOP12:
                cell = sub[(sub["origin"] == o) & (sub[g] == 1)]
                counts.append({"stratum": label, "origin": o, "genre": g,
                               "n_rows": len(cell), "n_hits": int(cell["hit"].sum()),
                               "n_titles": cell["cache_key"].nunique()})

    res = pd.concat(all_res, ignore_index=True)
    res.to_csv(OUT_DIR / "signature_film_tv_dmain.csv", index=False)
    cnt = pd.DataFrame(counts)
    cnt.to_csv(OUT_DIR / "signature_film_tv_dmain_counts.csv", index=False)

    lines = ["Film/TV-stratified signatures on D_main (headline spec)", "=" * 60]
    for o, g in KEY_CELLS:
        lines.append(f"\n--- {o} x {g} ---")
        for label in strata:
            r = res[(res["stratum"] == label) & (res["origin"] == o) & (res["genre"] == g)]
            c = cnt[(cnt["stratum"] == label) & (cnt["origin"] == o) & (cnt["genre"] == g)].iloc[0]
            if r.empty or c["n_titles"] == 0:
                lines.append(f"  {label:4s}  structurally empty "
                             f"(titles={c['n_titles']}, rows={c['n_rows']})")
                continue
            r = r.iloc[0]
            s = "*" if r["p"] < 0.05 else " "
            lines.append(f"  {label:4s}{s} OR={r['OR']:.2f} "
                         f"[{r['OR_low']:.2f}, {r['OR_high']:.2f}] p={r['p']:.3g} "
                         f"| titles={c['n_titles']}, rows={c['n_rows']}, hits={c['n_hits']}")
    lines.append("\nAll significant (p<0.05) cells per stratum (titles>=5):")
    for label in strata:
        lines.append(f"\n--- {label} ---")
        sig = res[(res["stratum"] == label) & (res["p"] < 0.05)].sort_values("coef", ascending=False)
        for _, r in sig.iterrows():
            c = cnt[(cnt["stratum"] == label) & (cnt["origin"] == r["origin"])
                    & (cnt["genre"] == r["genre"])].iloc[0]
            if c["n_titles"] < 5:
                continue
            lines.append(f"  {r['origin']}-{r['genre']:22s} OR={r['OR']:.2f} "
                         f"[{r['OR_low']:.2f}, {r['OR_high']:.2f}] p={r['p']:.4f} "
                         f"(titles={c['n_titles']})")
    txt = "\n".join(lines)
    (OUT_DIR / "signature_film_tv_dmain_summary.txt").write_text(txt + "\n")
    print("\n" + txt)
    print(f"\nTotal: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
