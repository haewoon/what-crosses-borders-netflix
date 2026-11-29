"""Threshold-sensitivity sweep for FE-attenuation analysis.

For each percentile cutoff X in {10, 20, ..., 90, 100}, restrict the broader panel
to the top X% of origins by title count and refit FE-attenuation analysis.
Report:
- Variance reduction
- Spearman/Pearson rho on centered FE coefs
- Per-origin attenuation for KR, JP, IN, NZ, BR, MX, US, GB, FR, DE, CA, ES, TR, AU, CN, SG, HU, FI

Output: results/broader_panel/threshold_sweep_summary.csv
        results/broader_panel/threshold_sweep_per_origin.csv
"""
import sys, pickle, time, warnings
from pathlib import Path
sys.path.insert(0, "src/analysis")
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR
from run_hit_model_revision import build_design, make_encoders

warnings.filterwarnings("ignore")
OUT = Path("results/broader_panel")
OUT.mkdir(parents=True, exist_ok=True)

PERCENTILES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
TARGET_ORIGINS = ["US","GB","JP","KR","IN","FR","CA","DE","CN","ID","BR","MX","ES","TR","AU","NZ","SG","HU","FI","NL","SE","NO","TH","TW","VN","PH"]


def make_lr():
    return ConvergedLR()


def main():
    t0 = time.time()
    print("Loading broader panel + content...")
    with open("data/cache/broader_panel.pkl","rb") as f: dfb = pickle.load(f)
    rich = pd.read_csv("data/cache/phase1_rich_content.csv")
    in_df = [c for c in rich.columns if c in dfb.columns and c != "cache_key"]
    if in_df: dfb = dfb.drop(columns=in_df)
    dfb = dfb.merge(rich, on="cache_key", how="left")
    for c in [x for x in rich.columns if x != "cache_key"]: dfb[c] = dfb[c].fillna(0)
    g_cols = [c for c in rich.columns if c.startswith("Genre_")]
    keep_genres = (rich[g_cols].sum().sort_values(ascending=False).head(12).index.tolist())
    minimal_admin = ["Content_Is_TV","Content_Age_Years","Content_Release_Date_Missing"]
    intrinsic_rich = ["Content_Has_Runtime","Content_Runtime","Content_Is_Franchise","Content_N_Spoken_Langs"]
    intrinsic_cols = minimal_admin + keep_genres + intrinsic_rich
    print(f"  loaded {time.time()-t0:.0f}s")

    # Origin title counts
    title_counts = dfb.groupby("origin")["cache_key"].nunique().sort_values(ascending=False)
    n_total = len(title_counts)
    print(f"  total origins: {n_total}")

    summary_rows = []
    per_origin_rows = []

    for pct in PERCENTILES:
        n_keep = max(1, round(n_total * pct / 100))
        keep = title_counts.head(n_keep).index.tolist()
        df = dfb[dfb["origin"].isin(keep)].reset_index(drop=True)
        n_origins_kept = len(keep)
        n_trials = len(df)
        coverage = n_trials / len(dfb) * 100

        # Build encoders fresh on this subset
        encoders = make_encoders(df)
        y = df["hit"].astype(int).to_numpy()
        n_origins = len(encoders["origin"].categories_[0])

        # Spec A: FE only
        spec_a = {"numeric_cols": [], "include_origin_fe": True, "include_consumer_fe": True}
        x_a, _ = build_design(df, encoders, spec_a)
        m_a = make_lr().fit(x_a, y)
        coefs_a = m_a.coef_[0][0:n_origins]

        # Spec B: FE + intrinsic
        spec_b = {"numeric_cols": intrinsic_cols, "include_origin_fe": True, "include_consumer_fe": True}
        x_b, _ = build_design(df, encoders, spec_b)
        m_b = make_lr().fit(x_b, y)
        coefs_b = m_b.coef_[0][len(intrinsic_cols): len(intrinsic_cols)+n_origins]

        a_centered = coefs_a - coefs_a.mean()
        b_centered = coefs_b - coefs_b.mean()
        var_a = float(np.var(a_centered, ddof=1))
        var_b = float(np.var(b_centered, ddof=1))
        var_red = 1 - var_b / var_a
        rho_p = pearsonr(a_centered, b_centered)[0]
        rho_s = spearmanr(a_centered, b_centered)[0]

        summary_rows.append({
            "pct": pct,
            "n_origins": n_origins_kept,
            "n_trials": n_trials,
            "coverage_pct": coverage,
            "var_FE_only": var_a,
            "var_FE_intrinsic": var_b,
            "variance_reduction_pct": var_red * 100,
            "pearson_rho": rho_p,
            "spearman_rho": rho_s,
        })

        # Per-origin entries
        labels = list(encoders["origin"].categories_[0])
        for o in TARGET_ORIGINS:
            if o in labels:
                i = labels.index(o)
                a, b = a_centered[i], b_centered[i]
                atten = abs(b)/abs(a) if abs(a) > 1e-9 else float('nan')
                n_o = (df["origin"] == o).sum()
                per_origin_rows.append({
                    "pct": pct,
                    "n_origins_kept": n_origins_kept,
                    "origin": o,
                    "n_trials": n_o,
                    "alpha_FE_only": a,
                    "alpha_FE_intrinsic": b,
                    "attenuation": atten,
                })

        print(f"  pct={pct:3d}%  n_origins={n_origins_kept:3d}  N={n_trials:>9,}  cov={coverage:.1f}%  var_red={var_red*100:+.1f}%  rho_s={rho_s:.3f}  ({time.time()-t0:.0f}s)", flush=True)

    pd.DataFrame(summary_rows).to_csv(OUT / "threshold_sweep_summary.csv", index=False)
    pd.DataFrame(per_origin_rows).to_csv(OUT / "threshold_sweep_per_origin.csv", index=False)

    # Pretty per-origin table: KR, JP, IN, NZ, BR, MX, etc. across percentiles
    perdf = pd.DataFrame(per_origin_rows)
    print("\n=== Per-origin attenuation across percentiles ===")
    pivot_atten = perdf.pivot_table(index="origin", columns="pct", values="attenuation").round(2)
    pivot_atten = pivot_atten.reindex(["JP","IN","KR","MX","BR","TR","NZ","SG","HU","FI","US","GB","CA","DE","FR","ES","CN","AU"])
    print(pivot_atten.to_string())

    print(f"\nTotal time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
