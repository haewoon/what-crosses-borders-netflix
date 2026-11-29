#!/usr/bin/env python3
"""
Cross-platform explanation-first block decomposition.

This script builds title-level binary hit panels for Netflix and Steam
and fits a common sequence of logit models with origin and consumer fixed
effects. The goal is explanatory decomposition rather than pure prediction:
which blocks of proximity variables add explanatory value within each platform?

Outputs:
  results/cross_platform_block_decomposition/
    - netflix_block_summary.csv
    - steam_block_summary.csv
    - netflix_block_coefficients.csv
    - steam_block_coefficients.csv
    - netflix_feature_coverage.csv
    - steam_feature_coverage.csv
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pycountry
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

OUT_DIR = Path("results/cross_platform_block_decomposition")
OUT_DIR.mkdir(parents=True, exist_ok=True)

GRAVITY_PATH = Path("results/gravity_features.csv")
TRADE_PATH = Path("results/trade_gravity_data_2020.csv")
IMM_PATH = Path("results/official_immigrant_share_2020.csv")


def auc_score(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = pd.Series(y_score).rank(method="average").to_numpy()
    rank_sum_pos = ranks[y_true == 1].sum()
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)
    return float(u_stat / (n_pos * n_neg))


def stratified_cv_auc(df, formula, n_folds=5, seed=42):
    rng = np.random.RandomState(seed)
    pos_idx = df.index[df["hit"] == 1].to_numpy().copy()
    neg_idx = df.index[df["hit"] == 0].to_numpy().copy()
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    pos_folds = np.array_split(pos_idx, n_folds)
    neg_folds = np.array_split(neg_idx, n_folds)

    fold_aucs = []
    for i in range(n_folds):
        test_idx = np.concatenate([pos_folds[i], neg_folds[i]])
        train_idx = np.concatenate(
            [
                np.concatenate([pos_folds[j] for j in range(n_folds) if j != i]),
                np.concatenate([neg_folds[j] for j in range(n_folds) if j != i]),
            ]
        )
        train_df = df.loc[train_idx]
        test_df = df.loc[test_idx]

        try:
            res = smf.logit(formula=formula, data=train_df).fit(
                maxiter=300, disp=0, method="lbfgs"
            )
            pred = res.predict(test_df)
            auc = auc_score(test_df["hit"].values, pred.values)
            if not np.isnan(auc):
                fold_aucs.append(auc)
        except Exception:
            continue

    if not fold_aucs:
        return np.nan, np.nan
    return float(np.mean(fold_aucs)), float(np.std(fold_aucs))


def to_iso2(iso3: str):
    try:
        c = pycountry.countries.get(alpha_3=str(iso3))
        return c.alpha_2 if c else None
    except Exception:
        return None


def load_features():
    feats = pd.read_csv(GRAVITY_PATH).rename(columns={"Origin": "origin", "Target": "consumer"})
    if not TRADE_PATH.exists():
        raise FileNotFoundError(f"Missing trade file: {TRADE_PATH}")
    if not IMM_PATH.exists():
        raise FileNotFoundError(f"Missing immigrant file: {IMM_PATH}")

    imm = pd.read_csv(IMM_PATH)[["Country_ISO2", "Immigrant_Share"]].drop_duplicates()
    imm = imm.rename(columns={"Country_ISO2": "consumer"})
    imm["consumer"] = imm["consumer"].astype(str).str.upper()
    imm["Immigrant_Share"] = pd.to_numeric(imm["Immigrant_Share"], errors="coerce")
    feats = feats.merge(imm, on="consumer", how="left")

    trade = pd.read_csv(TRADE_PATH)
    trade["origin"] = trade["iso3_o"].map(to_iso2)
    trade["consumer"] = trade["iso3_d"].map(to_iso2)
    trade = trade.dropna(subset=["origin", "consumer"]).copy()
    trade["tradeflow_baci"] = pd.to_numeric(trade["tradeflow_baci"], errors="coerce").fillna(0.0)
    trade = trade.groupby(["origin", "consumer"], as_index=False)["tradeflow_baci"].sum()
    trade["Log_Trade"] = np.log1p(trade["tradeflow_baci"])
    feats = feats.merge(trade[["origin", "consumer", "Log_Trade"]], on=["origin", "consumer"], how="left")

    feat_cols = [
        "Log_Dist_Geo",
        "Dist_Hofstede",
        "Lang_Match",
        "Colonial_Tie",
        "Religion_Match",
        "Immigrant_Share",
        "Log_Trade",
        "Log_SCI",
        "Log_LLS_Max",
    ]
    for c in feat_cols:
        feats[c] = pd.to_numeric(feats[c], errors="coerce")
    return feats, feat_cols


def parse_netflix_origins(x):
    if pd.isna(x):
        return []
    toks = [t.strip().upper() for t in str(x).split(",") if t and t.strip()]
    return [t for t in toks if len(t) == 2]


def build_netflix_panel(strict=False, min_origin_titles=0):
    df = pd.read_csv(
        "data/processed/netflix_top10_with_countries.csv",
        usecols=[
            "country_iso2",
            "show_title",
            "origin_country",
            "cumulative_weeks_in_top_10",
        ],
    )
    df["origins"] = df["origin_country"].map(parse_netflix_origins)
    df = df[df["origins"].map(len) > 0].copy()

    if strict:
        weeks_in = (
            df.groupby(["show_title", "country_iso2"])["cumulative_weeks_in_top_10"]
            .max()
            .reset_index()
        )
        weeks_in["cumulative_weeks_in_top_10"] = pd.to_numeric(
            weeks_in["cumulative_weeks_in_top_10"], errors="coerce"
        ).fillna(1)
        hit_pairs = set(
            zip(
                weeks_in.loc[weeks_in["cumulative_weeks_in_top_10"] >= 2, "show_title"],
                weeks_in.loc[weeks_in["cumulative_weeks_in_top_10"] >= 2, "country_iso2"],
            )
        )
    else:
        hit_pairs = set(zip(df["show_title"], df["country_iso2"]))

    title_origins = {}
    for _, row in df[["show_title", "origins"]].drop_duplicates("show_title").iterrows():
        title_origins[row["show_title"]] = row["origins"]

    if min_origin_titles > 0:
        counts = {}
        for title, origins in title_origins.items():
            for o in origins:
                counts.setdefault(o, set()).add(title)
        major = {o for o, titles in counts.items() if len(titles) >= min_origin_titles}
    else:
        major = None

    consumers = sorted(df["country_iso2"].dropna().unique())
    records = []
    for title, origins in title_origins.items():
        for origin in origins:
            if major is not None and origin not in major:
                continue
            for consumer in consumers:
                if consumer == origin:
                    continue
                records.append(
                    {
                        "title_id": title,
                        "origin": origin,
                        "consumer": consumer,
                        "hit": int((title, consumer) in hit_pairs),
                    }
                )
    return pd.DataFrame(records)


def build_steam_panel(strict=False, min_origin_titles=0):
    raw = pd.read_csv("data/external/steam_raw_quarterly.csv", dtype={"AppID": str})
    meta = pd.read_csv("data/external/steam_app_metadata.csv", dtype={"AppID": str})
    mapping = pd.read_csv("data/external/steam_developer_country_map.csv")
    mapping["clean_name"] = mapping["Name"].str.strip()
    dev_to_country = pd.Series(mapping.Country.values, index=mapping.clean_name).to_dict()

    def parse_origins(dev_str):
        if pd.isna(dev_str):
            return []
        devs = [d.strip() for d in str(dev_str).split("|") if d and d.strip()]
        return sorted({dev_to_country[d] for d in devs if d in dev_to_country})

    df = raw.merge(meta[["AppID", "Developers"]], on="AppID", how="left")
    df["origins"] = df["Developers"].apply(parse_origins)
    df = df[df["origins"].map(len) > 0].copy()

    appearances = df.groupby(["AppID", "Country"]).size().reset_index(name="n_appear")
    if strict:
        hit_pairs = set(
            zip(
                appearances.loc[appearances["n_appear"] >= 2, "AppID"],
                appearances.loc[appearances["n_appear"] >= 2, "Country"],
            )
        )
    else:
        hit_pairs = set(zip(appearances["AppID"], appearances["Country"]))

    app_origins = df[["AppID", "origins"]].drop_duplicates("AppID")
    app_to_origins = dict(zip(app_origins["AppID"], app_origins["origins"]))

    if min_origin_titles > 0:
        counts = {}
        for app, origins in app_to_origins.items():
            for o in origins:
                counts.setdefault(o, set()).add(app)
        major = {o for o, apps in counts.items() if len(apps) >= min_origin_titles}
    else:
        major = None

    consumers = sorted(df["Country"].dropna().unique())
    records = []
    for app, origins in app_to_origins.items():
        for origin in origins:
            if major is not None and origin not in major:
                continue
            for consumer in consumers:
                if consumer == origin:
                    continue
                records.append(
                    {
                        "title_id": app,
                        "origin": origin,
                        "consumer": consumer,
                        "hit": int((app, consumer) in hit_pairs),
                    }
                )
    return pd.DataFrame(records)


def run_platform(platform_name, panel_df):
    feats, feat_cols = load_features()
    df = panel_df.merge(feats[["origin", "consumer"] + feat_cols], on=["origin", "consumer"], how="inner")
    coverage_rows = []
    for c in feat_cols:
        n_missing = int(df[c].isna().sum())
        fill_value = 0.0 if c == "Log_Trade" else float(df[c].median()) if df[c].notna().any() else 0.0
        df[c] = df[c].fillna(fill_value)
        coverage_rows.append(
            {
                "platform": platform_name,
                "variable": c,
                "n_missing_before_impute": n_missing,
                "missing_rate_before_impute": n_missing / len(df),
                "impute_value": fill_value,
            }
        )

    block_defs = {
        "geography": ["Log_Dist_Geo", "Dist_Hofstede"],
        "communication": ["Lang_Match", "Log_LLS_Max"],
        "social": ["Log_SCI"],
        "economic": ["Log_Trade"],
        "historical_cultural": ["Colonial_Tie", "Religion_Match"],
    }
    full_block_cols = [col for cols in block_defs.values() for col in cols]

    blocks = {"FE_only": []}
    for block_name, cols in block_defs.items():
        blocks[f"baseline_plus_{block_name}"] = cols
    blocks["full_block"] = full_block_cols
    for block_name, cols in block_defs.items():
        blocks[f"full_minus_{block_name}"] = [c for c in full_block_cols if c not in cols]

    summary_rows = []
    coef_rows = []
    for model_name, cols in blocks.items():
        print(f"[{platform_name}] fitting {model_name}...", flush=True)
        rhs = " + ".join(cols + ["C(origin)", "C(consumer)"]) if cols else "C(origin) + C(consumer)"
        formula = f"hit ~ {rhs}"
        res = smf.logit(formula=formula, data=df).fit(maxiter=300, disp=0, method="lbfgs")
        pred = res.predict(df)
        auc_in = auc_score(df["hit"].values, pred.values)
        cv_mean, cv_std = stratified_cv_auc(df, formula)
        summary_rows.append(
            {
                "platform": platform_name,
                "model": model_name,
                "N": len(df),
                "n_titles": df["title_id"].nunique(),
                "n_origins": df["origin"].nunique(),
                "n_consumers": df["consumer"].nunique(),
                "hit_rate": df["hit"].mean(),
                "k": len(cols),
                "llf": res.llf,
                "llnull": res.llnull,
                "pseudo_r2": float(1 - res.llf / res.llnull) if res.llnull else np.nan,
                "aic": res.aic,
                "auc_in": auc_in,
                "auc_cv_mean": cv_mean,
                "auc_cv_std": cv_std,
            }
        )
        for v in cols:
            coef_rows.append(
                {
                    "platform": platform_name,
                    "model": model_name,
                    "variable": v,
                    "coef": res.params.get(v, np.nan),
                    "se": res.bse.get(v, np.nan),
                    "p": res.pvalues.get(v, np.nan),
                    "or": float(np.exp(res.params.get(v, np.nan)))
                    if pd.notna(res.params.get(v, np.nan))
                    else np.nan,
                }
            )
        pd.DataFrame(summary_rows).to_csv(OUT_DIR / f"{platform_name}_block_summary.csv", index=False)
        pd.DataFrame(coef_rows).to_csv(OUT_DIR / f"{platform_name}_block_coefficients.csv", index=False)
        pd.DataFrame(coverage_rows).to_csv(OUT_DIR / f"{platform_name}_feature_coverage.csv", index=False)
        print(
            f"[{platform_name}] completed {model_name}: "
            f"pseudo_r2={summary_rows[-1]['pseudo_r2']:.4f}, "
            f"auc_in={summary_rows[-1]['auc_in']:.4f}, "
            f"auc_cv={summary_rows[-1]['auc_cv_mean']:.4f}",
            flush=True,
        )

    summary = pd.DataFrame(summary_rows)
    coefs = pd.DataFrame(coef_rows)
    summary.to_csv(OUT_DIR / f"{platform_name}_block_summary.csv", index=False)
    coefs.to_csv(OUT_DIR / f"{platform_name}_block_coefficients.csv", index=False)
    print(f"\n[{platform_name}]")
    print(summary[["model", "pseudo_r2", "aic", "auc_in", "auc_cv_mean", "auc_cv_std"]].to_string(index=False))


def main():
    print("Running Netflix block decomposition...")
    netflix_panel = build_netflix_panel(strict=False, min_origin_titles=0)
    run_platform("netflix", netflix_panel)

    print("\nRunning Steam block decomposition...")
    steam_panel = build_steam_panel(strict=False, min_origin_titles=0)
    run_platform("steam", steam_panel)

    print(f"\nSaved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
