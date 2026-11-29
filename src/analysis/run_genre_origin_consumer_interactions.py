"""
Genre × origin and genre × consumer interaction analysis.

Question 1 (origin): Which genre cells carry the KR/JP/IN amplification observed
in the body's FE-attenuation analysis? E.g., does K-content's residual cross-border
signal live in Drama+Romance, or is it spread across many genres?

Question 2 (consumer): Which genres do anchor consumer markets disproportionately
over- or under-consume from foreign origins? E.g., does Korea (buffer Galapagos)
underweight Comedy and overweight Drama on the import side?

Design:
- Logistic regression with origin FE, consumer FE, top-12 genres, admin controls,
  intrinsic content, dyadic features, plus interaction terms.
- For Q1: (origin_KR × top12genres) + (origin_JP × top12genres) + (origin_IN × top12genres)
  - Interaction coefficient β_kr_drama tells us: holding origin FE and genre main effect
    fixed, how much extra hit propensity does a Korean drama have compared to baseline?
- For Q2: (consumer_KR × top12genres) + ... for anchor consumer markets
- Use statsmodels Logit with sandwich (HC0) SEs and report 95% CIs

Outputs:
  results/revision_hit_model/genre_origin_interactions.csv
  results/revision_hit_model/genre_consumer_interactions.csv
  results/revision_hit_model/genre_interaction_summary.txt
"""

import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

PANEL_CACHE = Path("data/cache/matched_panel.pkl")
RICH_CSV = Path("data/cache/phase1_rich_content.csv")
OUT_DIR = Path("results/revision_hit_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Top 12 genres by prevalence in 9,641 resolved titles
TOP12_GENRES = [
    "Genre_drama", "Genre_comedy", "Genre_thriller", "Genre_crime", "Genre_action",
    "Genre_romance", "Genre_mystery", "Genre_adventure", "Genre_family",
    "Genre_animation", "Genre_horror", "Genre_documentary",
]

ORIGIN_TARGETS = ["KR", "JP", "IN"]
CONSUMER_TARGETS = ["KR", "JP", "IN", "US", "MX", "BR", "PT", "BE"]

ADMIN = ["Content_Is_TV", "Content_Age_Years", "Content_Release_Date_Missing"]
INTRINSIC_EXTRA = [
    "Content_Has_Runtime", "Content_Runtime",
    "Content_Is_Franchise", "Content_N_Spoken_Langs",
]
DYADIC = [
    "Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Log_LLS_Max",
    "Log_SCI", "Log_Trade", "Colonial_Tie", "Religion_Match",
]


def load_panel():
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
    return df


def build_design(df, interaction_origins=None, interaction_consumers=None):
    """Build sparse design matrix.

    Returns:
        X (sparse csr), y (np.ndarray), feature_names (list), n_fe_origin, n_fe_consumer
    """
    n = len(df)
    parts = []
    names = []

    # Origin FE (drop reference = US)
    origins_sorted = sorted(df["origin"].unique())
    ref_origin = "US"
    origin_levels = [o for o in origins_sorted if o != ref_origin]
    origin_idx = {o: i for i, o in enumerate(origin_levels)}
    rows = np.arange(n)
    cols = df["origin"].map(origin_idx).fillna(-1).to_numpy().astype(int)
    mask = cols >= 0
    O = sparse.csr_matrix(
        (np.ones(mask.sum()), (rows[mask], cols[mask])),
        shape=(n, len(origin_levels)),
    )
    parts.append(O)
    names.extend([f"origin_{o}" for o in origin_levels])
    n_fe_origin = len(origin_levels)

    # Consumer FE (drop reference = US)
    consumers_sorted = sorted(df["consumer"].unique())
    ref_consumer = "US"
    consumer_levels = [c for c in consumers_sorted if c != ref_consumer]
    consumer_idx = {c: i for i, c in enumerate(consumer_levels)}
    cols_c = df["consumer"].map(consumer_idx).fillna(-1).to_numpy().astype(int)
    mask_c = cols_c >= 0
    C = sparse.csr_matrix(
        (np.ones(mask_c.sum()), (rows[mask_c], cols_c[mask_c])),
        shape=(n, len(consumer_levels)),
    )
    parts.append(C)
    names.extend([f"consumer_{c}" for c in consumer_levels])
    n_fe_consumer = len(consumer_levels)

    # Top-12 genres + admin + intrinsic_extra + dyadic
    content_cols = TOP12_GENRES + ADMIN + INTRINSIC_EXTRA + DYADIC
    M = df[content_cols].astype(float).to_numpy()
    parts.append(sparse.csr_matrix(M))
    names.extend(content_cols)

    # Origin × Genre interactions (for specified origins only)
    if interaction_origins:
        for o in interaction_origins:
            ind = (df["origin"] == o).astype(float).to_numpy().reshape(-1, 1)
            for g in TOP12_GENRES:
                gv = df[g].astype(float).to_numpy().reshape(-1, 1)
                parts.append(sparse.csr_matrix(ind * gv))
                names.append(f"origin_{o}_X_{g}")

    # Consumer × Genre interactions (for specified consumers only)
    if interaction_consumers:
        for c in interaction_consumers:
            ind = (df["consumer"] == c).astype(float).to_numpy().reshape(-1, 1)
            for g in TOP12_GENRES:
                gv = df[g].astype(float).to_numpy().reshape(-1, 1)
                parts.append(sparse.csr_matrix(ind * gv))
                names.append(f"consumer_{c}_X_{g}")

    X = sparse.hstack(parts, format="csr")
    y = df["hit"].astype(int).to_numpy()
    return X, y, names, n_fe_origin, n_fe_consumer


def fit_with_se(X, y, names, target_terms):
    """Fit L2 logistic and approximate SEs using diagonal of inverse Hessian.

    Returns DataFrame with name, coef, se, z, p, ci_low, ci_high.
    """
    lr = ConvergedLR()
    lr.fit(X, y)
    beta = lr.coef_.ravel()

    # Approx SE from observed information matrix
    p = 1.0 / (1.0 + np.exp(-(X @ beta + lr.intercept_[0])))
    w = p * (1 - p)
    # Information matrix: X^T diag(w) X + (1/C) I
    # We only need the diagonal of (information)^-1 for SE — but inverting the full
    # matrix with ~250 features is fine.
    XtWX = (X.multiply(w[:, None])).T @ X
    XtWX = XtWX.toarray()
    np.fill_diagonal(XtWX, XtWX.diagonal() + 1.0 / 4.0)  # ridge prior
    cov = np.linalg.inv(XtWX)
    se = np.sqrt(np.diag(cov))

    rows = []
    for term in target_terms:
        if term in names:
            i = names.index(term)
            b = beta[i]
            s = se[i]
            z = b / s if s > 0 else np.nan
            from scipy.stats import norm
            pval = 2 * (1 - norm.cdf(abs(z))) if not np.isnan(z) else np.nan
            rows.append({
                "term": term,
                "coef": b,
                "se": s,
                "z": z,
                "p": pval,
                "ci_low": b - 1.96 * s,
                "ci_high": b + 1.96 * s,
                "OR": np.exp(b),
                "OR_low": np.exp(b - 1.96 * s),
                "OR_high": np.exp(b + 1.96 * s),
            })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    print("Loading panel...")
    df = load_panel()
    print(f"  N={len(df):,}, origins={df['origin'].nunique()}, consumers={df['consumer'].nunique()}")
    print(f"  hit rate: {df['hit'].mean():.4f}")

    # ===== Q1: Origin × Genre =====
    print("\n=== Q1: Origin × Genre interactions (KR, JP, IN) ===")
    print("Building design with interactions...")
    X, y, names, _, _ = build_design(df, interaction_origins=ORIGIN_TARGETS)
    print(f"  X shape: {X.shape}, n_features={len(names)}")
    target_terms = []
    for o in ORIGIN_TARGETS:
        for g in TOP12_GENRES:
            target_terms.append(f"origin_{o}_X_{g}")

    print("Fitting logistic with origin × genre interactions...")
    t = time.time()
    res_origin = fit_with_se(X, y, names, target_terms)
    print(f"  done in {time.time()-t:.1f}s")
    res_origin["origin"] = res_origin["term"].str.extract(r"origin_([A-Z]{2})_X_")
    res_origin["genre"] = res_origin["term"].str.extract(r"_X_(Genre_\w+)")
    res_origin = res_origin.sort_values(["origin", "coef"], ascending=[True, False])
    res_origin.to_csv(OUT_DIR / "genre_origin_interactions.csv", index=False)
    print(f"  saved {OUT_DIR / 'genre_origin_interactions.csv'}")

    print("\nTop interactions by |z| within each origin:")
    for o in ORIGIN_TARGETS:
        sub = res_origin[res_origin["origin"] == o].copy()
        sub["abs_z"] = sub["z"].abs()
        sub = sub.sort_values("abs_z", ascending=False)
        print(f"\n--- {o} ---")
        for _, r in sub.head(8).iterrows():
            sig = "*" if r["p"] < 0.05 else " "
            print(f"  {sig} {r['genre']:25s} OR={r['OR']:.2f} [95% CI {r['OR_low']:.2f}, {r['OR_high']:.2f}] z={r['z']:+.2f} p={r['p']:.3g}")

    # ===== Q2: Consumer × Genre =====
    print("\n=== Q2: Consumer × Genre interactions (anchor markets) ===")
    print("Building design with consumer × genre interactions...")
    X2, y2, names2, _, _ = build_design(df, interaction_consumers=CONSUMER_TARGETS)
    print(f"  X shape: {X2.shape}, n_features={len(names2)}")
    target_terms2 = []
    for c in CONSUMER_TARGETS:
        for g in TOP12_GENRES:
            target_terms2.append(f"consumer_{c}_X_{g}")

    print("Fitting logistic with consumer × genre interactions...")
    t = time.time()
    res_consumer = fit_with_se(X2, y2, names2, target_terms2)
    print(f"  done in {time.time()-t:.1f}s")
    res_consumer["consumer"] = res_consumer["term"].str.extract(r"consumer_([A-Z]{2})_X_")
    res_consumer["genre"] = res_consumer["term"].str.extract(r"_X_(Genre_\w+)")
    res_consumer = res_consumer.sort_values(["consumer", "coef"], ascending=[True, False])
    res_consumer.to_csv(OUT_DIR / "genre_consumer_interactions.csv", index=False)
    print(f"  saved {OUT_DIR / 'genre_consumer_interactions.csv'}")

    print("\nTop interactions by |z| within each consumer:")
    for c in CONSUMER_TARGETS:
        sub = res_consumer[res_consumer["consumer"] == c].copy()
        sub["abs_z"] = sub["z"].abs()
        sub = sub.sort_values("abs_z", ascending=False)
        print(f"\n--- {c} ---")
        for _, r in sub.head(6).iterrows():
            sig = "*" if r["p"] < 0.05 else " "
            print(f"  {sig} {r['genre']:25s} OR={r['OR']:.2f} [95% CI {r['OR_low']:.2f}, {r['OR_high']:.2f}] z={r['z']:+.2f} p={r['p']:.3g}")

    # Summary file
    summary_path = OUT_DIR / "genre_interaction_summary.txt"
    with summary_path.open("w") as f:
        f.write("Genre × Origin and Genre × Consumer Interaction Analysis\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Panel: N={len(df):,}, origins={df['origin'].nunique()}, consumers={df['consumer'].nunique()}\n")
        f.write(f"Hit rate: {df['hit'].mean():.4f}\n\n")
        f.write("Q1: Origin × Genre interactions (KR, JP, IN)\n")
        f.write("Spec: FE_origin + FE_consumer + top12genres + admin + intrinsic_extra + dyadic + (origin × genre)\n")
        f.write("Reference origin: US; positive interaction OR means: holding origin FE and genre main effect fixed,\n")
        f.write("the (origin, genre) cell has higher hit propensity than baseline.\n\n")
        for o in ORIGIN_TARGETS:
            sub = res_origin[res_origin["origin"] == o].copy().sort_values("coef", ascending=False)
            f.write(f"\n--- {o} (significant interactions p<0.05) ---\n")
            for _, r in sub.iterrows():
                if r["p"] < 0.05:
                    f.write(f"  {r['genre']:25s} OR={r['OR']:.2f} [95% CI {r['OR_low']:.2f}, {r['OR_high']:.2f}] p={r['p']:.4f}\n")
        f.write("\n\nQ2: Consumer × Genre interactions (anchor markets)\n")
        f.write("Reference consumer: US; positive interaction OR means: market consumes genre disproportionately\n")
        f.write("from foreign origins compared to baseline market consumption pattern.\n\n")
        for c in CONSUMER_TARGETS:
            sub = res_consumer[res_consumer["consumer"] == c].copy().sort_values("coef", ascending=False)
            f.write(f"\n--- {c} (significant interactions p<0.05) ---\n")
            for _, r in sub.iterrows():
                if r["p"] < 0.05:
                    f.write(f"  {r['genre']:25s} OR={r['OR']:.2f} [95% CI {r['OR_low']:.2f}, {r['OR_high']:.2f}] p={r['p']:.4f}\n")
    print(f"\nSummary saved: {summary_path}")
    print(f"\nTotal time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
