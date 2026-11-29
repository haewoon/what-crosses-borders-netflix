"""Fit gravity (log GDP_o + log GDP_c + log distance) WITH origin/consumer FE.

FE alone and gravity alone are not a fair comparison (many dummies vs 3 features).
This script fits gravity+FE: does adding GDP/distance to the FE benchmark add anything?
"""
import pickle
import sys
import time
import numpy as np
import pandas as pd
import pycountry
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "analysis"))

from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR
from sklearn.metrics import roc_auc_score

from run_hit_model_revision import (
    assign_balanced_title_folds,
    build_design,
    make_encoders,
)

PANEL_CACHE = ROOT / "data/cache/matched_panel.pkl"
TRADE_PATH = ROOT / "results/trade_gravity_data_2020.csv"
OUT_PATH = ROOT / "results/revision_anchor/gravity_with_fe_summary.csv"


def to_iso2(iso3: str):
    try:
        c = pycountry.countries.get(alpha_3=str(iso3))
        return c.alpha_2 if c else None
    except Exception:
        return None


def make_lr():
    return ConvergedLR()


def main():
    t0 = time.time()
    with PANEL_CACHE.open("rb") as f:
        df = pickle.load(f)

    # Load gravity (gdp + distance)
    gravity_raw = pd.read_csv(TRADE_PATH)
    gravity_raw["origin"] = gravity_raw["iso3_o"].map(to_iso2)
    gravity_raw["consumer"] = gravity_raw["iso3_d"].map(to_iso2)
    gravity_raw = gravity_raw.dropna(subset=["origin", "consumer"]).copy()
    grouped = (
        gravity_raw.groupby(["origin", "consumer"], as_index=False)
        .agg(gdp_o=("gdp_o", "first"), gdp_d=("gdp_d", "first"), distw=("distw_harmonic", "first"))
    )
    grouped["log_gdp_o"] = np.log(grouped["gdp_o"].replace(0, np.nan))
    grouped["log_gdp_d"] = np.log(grouped["gdp_d"].replace(0, np.nan))
    grouped["log_dist"] = np.log(grouped["distw"].replace(0, np.nan))
    grav = grouped[["origin", "consumer", "log_gdp_o", "log_gdp_d", "log_dist"]]
    print(f"Gravity rows: {len(grav)}")

    df_g = df.merge(grav, on=["origin", "consumer"], how="left")
    # Fill missing with median
    for c in ["log_gdp_o", "log_gdp_d", "log_dist"]:
        df_g[c] = df_g[c].fillna(df_g[c].median())
    print(f"Merged: {len(df_g)} rows in {time.time()-t0:.1f}s")

    encoders = make_encoders(df_g)
    fold_assign, _ = assign_balanced_title_folds(df_g, n_folds=5, seed=42)
    fold_id = df_g["title"].map(fold_assign).to_numpy()
    y = df_g["hit"].astype(int).to_numpy()

    specs = {
        "fe_only": {"numeric_cols": [], "include_origin_fe": True, "include_consumer_fe": True},
        "gravity_only_no_fe": {"numeric_cols": ["log_gdp_o", "log_gdp_d", "log_dist"],
                                "include_origin_fe": False, "include_consumer_fe": False},
        "fe_plus_gravity": {"numeric_cols": ["log_gdp_o", "log_gdp_d", "log_dist"],
                             "include_origin_fe": True, "include_consumer_fe": True},
    }

    rows = []
    for name, spec in specs.items():
        x, _ = build_design(df_g, encoders, spec)
        aucs = []
        for f in range(5):
            is_test = (fold_id == f)
            is_train = ~is_test
            m = make_lr().fit(x[is_train], y[is_train])
            p = m.predict_proba(x[is_test])[:, 1]
            aucs.append(roc_auc_score(y[is_test], p))
        rows.append({"spec": name, "mean_auc": np.mean(aucs), "std_auc": np.std(aucs)})
        print(f"{name}: mean AUC = {np.mean(aucs):.4f} ± {np.std(aucs):.4f}, time so far = {time.time()-t0:.1f}s")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_PATH, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
