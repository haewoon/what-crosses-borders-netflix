"""Access-stratified robustness: AUC channel decomposition and signatures.

Economic and
infrastructural access to Netflix is a confound distinct from catalog
licensing. This script stratifies consumer markets into terciles of an
access proxy (fixed-broadband subscriptions per 100; affordability as an
alternative) and checks that the paper's core results hold within strata:

  1. AUC ladder: fe_only vs fe_content (the main content block) gain within each tercile
     (5-fold grouped-by-title CV, same fold assignment as the main ladder).
  2. Origin x genre signature ORs within each tercile.

Consumer FE are re-estimated within each stratum, so a stratum-specific
access baseline cannot drive the within-stratum estimates.

Outputs:
  results/revision_hit_model/access_stratified_auc.csv
  results/revision_hit_model/access_stratified_signatures.csv
  results/revision_hit_model/access_stratified_summary.txt
"""

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src/analysis")

from run_hit_model_revision import assign_balanced_title_folds
from run_genre_origin_consumer_interactions import (
    ORIGIN_TARGETS,
    TOP12_GENRES,
    build_design,
    fit_with_se,
    load_panel,
)
from _phase1_fit_one_spec import make_model, make_specs

PROXY_CSV = Path("data/external/access_proxies.csv")
RICH_CSV = Path("data/cache/phase1_rich_content.csv")
OUT_DIR = Path("results/revision_hit_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)

STRAT_VARS = ["broadband_per100", "affordability_2023"]
AUC_SPECS = ["fe_only", "fe_content"]
# the main content block of _intrinsic_phase1.py (spec 2, FE+intrinsic): admin controls, top-12 genres, and
# intrinsic title attributes; no popularity, revenue, or production-scale fields
INTRINSIC_RICH = ["Content_Has_Runtime", "Content_Runtime", "Content_Is_Franchise", "Content_N_Spoken_Langs"]
KEY_CELLS = [
    ("KR", "Genre_drama"), ("JP", "Genre_action"),
    ("JP", "Genre_family"), ("IN", "Genre_thriller"),
]


def build_fe_content_design(df, numeric_cols):
    """FE dummies + numeric block, matching the interaction script's encoding
    (reference US dropped on both sides) but without interactions."""
    from scipy import sparse
    n = len(df)
    parts, names = [], []
    rows = np.arange(n)
    for side, ref in (("origin", "US"), ("consumer", "US")):
        levels = [v for v in sorted(df[side].unique()) if v != ref]
        idx = {v: i for i, v in enumerate(levels)}
        cols = df[side].map(idx).fillna(-1).to_numpy().astype(int)
        mask = cols >= 0
        parts.append(sparse.csr_matrix(
            (np.ones(mask.sum()), (rows[mask], cols[mask])), shape=(n, len(levels))))
        names.extend([f"{side}_{v}" for v in levels])
    if numeric_cols:
        parts.append(sparse.csr_matrix(df[numeric_cols].astype(float).to_numpy()))
        names.extend(numeric_cols)
    from scipy import sparse as sp
    return sp.hstack(parts, format="csr"), df["hit"].astype(int).to_numpy(), names


def main():
    t0 = time.time()
    df = load_panel()
    rich_df = pd.read_csv(RICH_CSV)
    px = pd.read_csv(PROXY_CSV)
    print(f"Panel: N={len(df):,}, consumers={df['consumer'].nunique()}")

    fold_assign, _ = assign_balanced_title_folds(df, n_folds=5, seed=42)
    df["fold"] = df["title"].map(fold_assign)

    specs = make_specs(rich_df)
    specs["fe_content"] = {**specs["fe_minimal"], "numeric_cols": specs["fe_minimal"]["numeric_cols"] + INTRINSIC_RICH}
    target_terms = [f"origin_{o}_X_{g}" for o in ORIGIN_TARGETS for g in TOP12_GENRES]

    auc_rows, sig_rows, tercile_info = [], [], []
    for var in STRAT_VARS:
        vals = px.dropna(subset=[var]).set_index("country_iso2")[var]
        consumers = df["consumer"].unique()
        vals = vals[vals.index.isin(consumers)]
        q1, q2 = vals.quantile([1 / 3, 2 / 3])
        tercile = pd.Series(
            np.where(vals <= q1, "low", np.where(vals <= q2, "mid", "high")),
            index=vals.index)
        dropped = sorted(set(consumers) - set(vals.index))
        if dropped:
            print(f"[{var}] consumers without proxy dropped: {dropped}")

        for label in ["low", "mid", "high"]:
            markets = tercile[tercile == label].index
            sub = df[df["consumer"].isin(markets)].reset_index(drop=True)
            tercile_info.append({
                "strat_var": var, "tercile": label, "n_markets": len(markets),
                "markets": " ".join(sorted(markets)),
                "n_rows": len(sub), "hit_rate": sub["hit"].mean(),
            })
            print(f"\n=== {var} / {label}: {len(markets)} markets, "
                  f"N={len(sub):,}, hit rate={sub['hit'].mean():.4f} ===")

            # --- 1. AUC ladder within stratum ---
            for spec_name in AUC_SPECS:
                numeric = specs[spec_name]["numeric_cols"]
                X, y, _ = build_fe_content_design(sub, numeric)
                fold_id = sub["fold"].to_numpy()
                aucs = []
                for f in range(5):
                    is_test = fold_id == f
                    model = make_model()
                    model.fit(X[~is_test], y[~is_test])
                    pred = model.predict_proba(X[is_test])[:, 1]
                    aucs.append(roc_auc_score(y[is_test], pred))
                auc_rows.append({
                    "strat_var": var, "tercile": label, "spec": spec_name,
                    "cv_auc_mean": float(np.mean(aucs)),
                    "cv_auc_std": float(np.std(aucs)),
                    "n_rows": len(sub),
                })
                print(f"  {spec_name:8s} AUC={np.mean(aucs):.4f} (+/-{np.std(aucs):.4f})")

            # --- 2. Signature ORs within stratum ---
            Xi, yi, names, _, _ = build_design(sub, interaction_origins=ORIGIN_TARGETS)
            t = time.time()
            res = fit_with_se(Xi, yi, names, target_terms)
            print(f"  signature fit in {time.time()-t:.1f}s")
            res["strat_var"], res["tercile"] = var, label
            res["origin"] = res["term"].str.extract(r"origin_([A-Z]{2})_X_")
            res["genre"] = res["term"].str.extract(r"_X_(Genre_\w+)")
            sig_rows.append(res)

    auc = pd.DataFrame(auc_rows)
    auc.to_csv(OUT_DIR / "access_stratified_auc.csv", index=False)
    sig = pd.concat(sig_rows, ignore_index=True)
    sig.to_csv(OUT_DIR / "access_stratified_signatures.csv", index=False)
    info = pd.DataFrame(tercile_info)

    lines = ["Access-stratified robustness", "=" * 60, ""]
    for var in STRAT_VARS:
        lines.append(f"\n##### Stratification: {var} #####")
        for label in ["low", "mid", "high"]:
            i = info[(info["strat_var"] == var) & (info["tercile"] == label)].iloc[0]
            lines.append(f"\n[{label}] {i['n_markets']} markets: {i['markets']}")
            a = auc[(auc["strat_var"] == var) & (auc["tercile"] == label)]
            fe = a[a["spec"] == "fe_only"]["cv_auc_mean"].iloc[0]
            rich = a[a["spec"] == "fe_content"]["cv_auc_mean"].iloc[0]
            lines.append(f"  AUC fe_only={fe:.4f}  fe_content={rich:.4f}  content gain={rich-fe:+.4f}")
            for o, g in KEY_CELLS:
                r = sig[(sig["strat_var"] == var) & (sig["tercile"] == label)
                        & (sig["origin"] == o) & (sig["genre"] == g)]
                if r.empty:
                    continue
                r = r.iloc[0]
                s = "*" if r["p"] < 0.05 else " "
                lines.append(f"  {s} {o}-{g:18s} OR={r['OR']:.2f} "
                             f"[{r['OR_low']:.2f}, {r['OR_high']:.2f}] p={r['p']:.3g}")
    txt = "\n".join(lines)
    (OUT_DIR / "access_stratified_summary.txt").write_text(txt + "\n")
    print("\n" + txt)
    print(f"\nTotal time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
