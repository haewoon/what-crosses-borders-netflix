"""D_main (>=10 resolved titles, 59 origins) ladder + FE-mediation refit.

Produces two result sets on the paper's main panel:

1. Grouped-title 5-fold CV AUC ladder (intercept / origin FE / consumer FE /
   two-sided FE / FE+content), with per-fold AUCs, backing Table 2 and the
   content-gain claim.
   -> results/broader_panel/dmain_ladder.csv, dmain_ladder_folds.csv

2. FE-mediation refit (two-sided FE vs two-sided FE + content), centered
   origin coefficients, per-origin shift, variance reduction, rank
   correlations, backing tab:fe_attenuation and the threshold-table
   main-panel row. Mirrors run_threshold_sweep.py exactly, at the >=10-title
   cutoff instead of a percentile cutoff.
   -> results/broader_panel/dmain_fe_mediation_per_origin.csv,
      dmain_fe_mediation_summary.csv

Model spec matches the rest of the paper: L2 logistic (lbfgs, C=4.0) fit to convergence
(_lr_fit.ConvergedLR); GroupKFold(5) by cache_key.

Run: python src/analysis/run_dmain_ladder_mediation.py
"""
import sys, pickle, time, warnings
from pathlib import Path

sys.path.insert(0, "src/analysis")
import numpy as np, pandas as pd
from scipy import sparse
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from run_hit_model_revision import build_design, make_encoders

warnings.filterwarnings("ignore")
OUT = Path("results/broader_panel")
OUT.mkdir(parents=True, exist_ok=True)

MIN_TITLES = 10
TOP12 = ["Genre_drama","Genre_comedy","Genre_thriller","Genre_crime","Genre_action","Genre_romance","Genre_mystery","Genre_adventure","Genre_family","Genre_animation","Genre_horror","Genre_documentary"]
ADMIN = ["Content_Is_TV","Content_Age_Years","Content_Release_Date_Missing"]
INTR = ["Content_Has_Runtime","Content_Runtime","Content_Is_Franchise","Content_N_Spoken_Langs"]


def make_lr():
    return ConvergedLR()


def load_dmain():
    with open("data/cache/broader_panel.pkl", "rb") as f:
        df = pickle.load(f)
    rich = pd.read_csv("data/cache/phase1_rich_content.csv")
    in_df = [c for c in rich.columns if c in df.columns and c != "cache_key"]
    if in_df:
        df = df.drop(columns=in_df)
    df = df.merge(rich, on="cache_key", how="left")
    for c in [x for x in rich.columns if x != "cache_key"]:
        df[c] = df[c].fillna(0)
    title_counts = df.groupby("origin")["cache_key"].nunique()
    keep = title_counts[title_counts >= MIN_TITLES].index.tolist()
    df = df[df["origin"].isin(keep)].reset_index(drop=True)
    return df


def fe_matrix(df, side, ref="US"):
    n = len(df)
    lv = [v for v in sorted(df[side].unique()) if v != ref]
    ix = {v: i for i, v in enumerate(lv)}
    code = df[side].map(ix).fillna(-1).astype(int).to_numpy()
    m = code >= 0
    return sparse.csr_matrix((np.ones(m.sum()), (np.arange(n)[m], code[m])), shape=(n, len(lv)))


def build_spec(df, spec):
    if spec == "intercept":
        return sparse.csr_matrix(np.ones((len(df), 1)))
    parts = []
    if spec in ("origin_FE_only", "FE_only", "FE_intrinsic"):
        parts.append(fe_matrix(df, "origin"))
    if spec in ("consumer_FE_only", "FE_only", "FE_intrinsic"):
        parts.append(fe_matrix(df, "consumer"))
    if spec == "FE_intrinsic":
        parts.append(sparse.csr_matrix(df[TOP12 + ADMIN + INTR].astype(float).to_numpy()))
    return sparse.hstack(parts, format="csr")


def main():
    t0 = time.time()
    df = load_dmain()
    print(f"D_main: N={len(df):,}, origins={df['origin'].nunique()}, consumers={df['consumer'].nunique()}, "
          f"titles={df['cache_key'].nunique():,}, hit_rate={df['hit'].mean():.4f}", flush=True)

    y = df["hit"].astype(int).to_numpy()
    groups = df["cache_key"].values

    # ===== Part 1: grouped-title CV ladder =====
    rows, fold_rows = [], []
    for spec in ["intercept", "origin_FE_only", "consumer_FE_only", "FE_only", "FE_intrinsic"]:
        X = build_spec(df, spec)
        aucs = []
        gkf = GroupKFold(n_splits=5)
        for k, (tr, te) in enumerate(gkf.split(np.zeros(len(y)), y, groups=groups)):
            if spec == "intercept":
                aucs.append(0.5)
                fold_rows.append({"spec": spec, "fold": k, "auc": 0.5})
                continue
            lr = make_lr()
            lr.fit(X[tr], y[tr])
            a = roc_auc_score(y[te], lr.predict_proba(X[te])[:, 1])
            aucs.append(a)
            fold_rows.append({"spec": spec, "fold": k, "auc": a})
        rows.append({"spec": spec, "auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs, ddof=1))})
        print(f"  {spec:18s} auc={np.mean(aucs):.4f} +- {np.std(aucs, ddof=1):.4f}  ({time.time()-t0:.0f}s)", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "dmain_ladder.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT / "dmain_ladder_folds.csv", index=False)

    # ===== Part 2: FE mediation (mirrors run_threshold_sweep.py at the >=10 cutoff) =====
    encoders = make_encoders(df)
    n_origins = len(encoders["origin"].categories_[0])
    intrinsic_cols = ADMIN + TOP12 + INTR

    spec_a = {"numeric_cols": [], "include_origin_fe": True, "include_consumer_fe": True}
    x_a, _ = build_design(df, encoders, spec_a)
    m_a = make_lr().fit(x_a, y)
    coefs_a = m_a.coef_[0][0:n_origins]
    print(f"  mediation spec A done ({time.time()-t0:.0f}s)", flush=True)

    spec_b = {"numeric_cols": intrinsic_cols, "include_origin_fe": True, "include_consumer_fe": True}
    x_b, _ = build_design(df, encoders, spec_b)
    m_b = make_lr().fit(x_b, y)
    coefs_b = m_b.coef_[0][len(intrinsic_cols): len(intrinsic_cols) + n_origins]
    print(f"  mediation spec B done ({time.time()-t0:.0f}s)", flush=True)

    a_c = coefs_a - coefs_a.mean()
    b_c = coefs_b - coefs_b.mean()
    var_a = float(np.var(a_c, ddof=1))
    var_b = float(np.var(b_c, ddof=1))
    summary = {
        "n_origins": n_origins,
        "n_trials": len(df),
        "var_FE_only": var_a,
        "var_FE_intrinsic": var_b,
        "variance_reduction_pct": (1 - var_b / var_a) * 100,
        "pearson_rho": pearsonr(a_c, b_c)[0],
        "spearman_rho": spearmanr(a_c, b_c)[0],
    }
    pd.DataFrame([summary]).to_csv(OUT / "dmain_fe_mediation_summary.csv", index=False)

    labels = list(encoders["origin"].categories_[0])
    n_by_origin = df.groupby("origin")["cache_key"].count()
    per_origin = pd.DataFrame({
        "origin": labels,
        "n_trials": [int(n_by_origin.get(o, 0)) for o in labels],
        "alpha_FE_only": a_c,
        "alpha_FE_intrinsic": b_c,
    })
    per_origin["attenuation"] = np.where(
        np.abs(per_origin["alpha_FE_only"]) > 1e-9,
        np.abs(per_origin["alpha_FE_intrinsic"]) / np.abs(per_origin["alpha_FE_only"]),
        np.nan,
    )
    per_origin.sort_values("n_trials", ascending=False).to_csv(OUT / "dmain_fe_mediation_per_origin.csv", index=False)
    print(f"summary: {summary}", flush=True)
    print(f"Done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
