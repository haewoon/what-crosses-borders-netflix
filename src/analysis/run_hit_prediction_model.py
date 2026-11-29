#!/usr/bin/env python3
"""
Binary hit prediction model: Does content from origin i become a Top 10
hit in consumer country b?

Runs multiple specifications:
  - All titles vs. major-origin titles (origins with >= 100 local hits)
  - Loose hit (any Top 10 appearance) vs. strict hit (>= 2 weeks in Top 10)
  - Logistic regression with origin + target fixed effects

Output: results/hit_prediction/
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from collections import defaultdict

warnings.filterwarnings("ignore")

OUT_DIR = "results/hit_prediction"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Helpers ──────────────────────────────────────────────────────────────

def auc_score(y_true, y_score):
    """Simple AUC without sklearn dependency."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    # vectorized comparison
    cmp = 0.0
    for p in pos:
        cmp += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(cmp / (len(pos) * len(neg)))


def pseudo_r2_mcfadden(llf, llnull):
    """McFadden's pseudo-R2."""
    if llnull == 0:
        return np.nan
    return float(1 - llf / llnull)


def stratified_cv_auc(df, formula, feat_cols, n_folds=5, seed=42):
    """
    5-fold stratified cross-validated AUC.

    Splits data into folds stratified by the hit label, fits logistic
    regression on training folds, and computes AUC on the held-out fold.
    Returns mean and std of fold-level AUCs.
    """
    rng = np.random.RandomState(seed)

    # Stratified split: separate positives and negatives, shuffle, assign folds
    pos_idx = df.index[df["hit"] == 1].values.copy()
    neg_idx = df.index[df["hit"] == 0].values.copy()
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    pos_folds = np.array_split(pos_idx, n_folds)
    neg_folds = np.array_split(neg_idx, n_folds)

    fold_aucs = []
    for i in range(n_folds):
        test_idx = np.concatenate([pos_folds[i], neg_folds[i]])
        train_idx = np.concatenate(
            [np.concatenate([pos_folds[j] for j in range(n_folds) if j != i]),
             np.concatenate([neg_folds[j] for j in range(n_folds) if j != i])]
        )
        train_df = df.loc[train_idx]
        test_df = df.loc[test_idx]

        try:
            model = smf.logit(formula=formula, data=train_df)
            result = model.fit(maxiter=300, disp=0, method="lbfgs")
            pred_prob = result.predict(test_df)
            fold_auc = auc_score(test_df["hit"].values, pred_prob.values)
            if not np.isnan(fold_auc):
                fold_aucs.append(fold_auc)
        except Exception:
            continue

    if len(fold_aucs) == 0:
        return np.nan, np.nan
    return float(np.mean(fold_aucs)), float(np.std(fold_aucs))


# ── Data loading ─────────────────────────────────────────────────────────

def load_netflix():
    """Load raw Netflix Top 10 data."""
    path = "data/processed/netflix_top10_with_countries.csv"
    df = pd.read_csv(path, usecols=[
        "country_iso2", "week", "weekly_rank", "show_title",
        "season_title", "origin_country", "cumulative_weeks_in_top_10"
    ])
    df = df.dropna(subset=["country_iso2", "week", "weekly_rank"])
    df["week"] = pd.to_datetime(df["week"])
    df["year"] = df["week"].dt.year
    return df


def parse_origins(x):
    """Parse comma-separated origin codes."""
    if pd.isna(x):
        return []
    toks = [t.strip().upper() for t in str(x).split(",") if t and t.strip()]
    return [t for t in toks if len(t) == 2]


def build_title_hit_panel(df, strict=False):
    """
    Build title-level binary hit panel.

    For each unique title with known origin(s), and each consumer country,
    create a row: hit = 1 if title appeared in that country's Top 10.

    Parameters
    ----------
    strict : bool
        If True, require >= 2 cumulative weeks in Top 10 for a hit.

    Returns
    -------
    hits_df : DataFrame with columns [title, origin, consumer, hit]
    """
    # Parse origins
    df = df.copy()
    df["origins"] = df["origin_country"].map(parse_origins)
    df = df[df["origins"].map(len) > 0].copy()

    # Determine which (title, consumer) pairs are hits
    if strict:
        # Strict: title must have appeared >= 2 weeks in the country
        # Use cumulative_weeks_in_top_10 >= 2 at any point
        weeks_in = df.groupby(
            ["show_title", "country_iso2"]
        )["cumulative_weeks_in_top_10"].max().reset_index()
        weeks_in = weeks_in.rename(columns={"cumulative_weeks_in_top_10": "max_weeks"})
        weeks_in["max_weeks"] = pd.to_numeric(weeks_in["max_weeks"], errors="coerce").fillna(1)
        hit_pairs = set(
            zip(weeks_in.loc[weeks_in["max_weeks"] >= 2, "show_title"],
                weeks_in.loc[weeks_in["max_weeks"] >= 2, "country_iso2"])
        )
    else:
        # Loose: any Top 10 appearance counts
        hit_pairs = set(zip(df["show_title"], df["country_iso2"]))

    # Get unique titles with their origins
    title_origins = {}
    for _, row in df[["show_title", "origins"]].drop_duplicates("show_title").iterrows():
        title_origins[row["show_title"]] = row["origins"]

    # Get all consumer countries
    all_consumers = sorted(df["country_iso2"].unique())

    # Build the panel: for each title, for each origin, for each consumer
    records = []
    for title, origins in title_origins.items():
        for origin in origins:
            for consumer in all_consumers:
                if consumer == origin:
                    continue  # skip domestic
                hit = 1 if (title, consumer) in hit_pairs else 0
                records.append({
                    "title": title,
                    "origin": origin,
                    "consumer": consumer,
                    "hit": hit,
                })

    return pd.DataFrame(records)


def compute_origin_hit_counts(df):
    """Count how many unique titles from each origin hit any Top 10."""
    df = df.copy()
    df["origins"] = df["origin_country"].map(parse_origins)
    df = df[df["origins"].map(len) > 0].copy()
    df = df.explode("origins")

    # Count unique titles per origin that appeared in at least one Top 10
    counts = df.groupby("origins")["show_title"].nunique().reset_index()
    counts.columns = ["origin", "n_titles"]
    return counts


# ── Model fitting ────────────────────────────────────────────────────────

def fit_logit_model(panel, gravity_feats, spec_name, min_origin_titles=0):
    """
    Fit logistic regression: hit ~ dyadic features + origin FE + target FE.

    Parameters
    ----------
    panel : DataFrame with [title, origin, consumer, hit]
    gravity_feats : DataFrame with [Origin, Target, ...features...]
    spec_name : str, label for this specification
    min_origin_titles : int, filter origins with fewer titles

    Returns
    -------
    result_dict : summary statistics and coefficients
    """
    # Optionally filter to major origins
    if min_origin_titles > 0:
        origin_counts = panel.groupby("origin")["title"].nunique().reset_index()
        origin_counts.columns = ["origin", "n_titles"]
        major_origins = set(origin_counts.loc[
            origin_counts["n_titles"] >= min_origin_titles, "origin"
        ])
        panel = panel[panel["origin"].isin(major_origins)].copy()

    # Merge with gravity features
    feats = gravity_feats.rename(columns={"Origin": "origin", "Target": "consumer"})
    feat_cols = [
        "Lang_Match", "Colonial_Tie", "Religion_Match", "Log_SCI", "Log_LLS_Max"
    ]
    for c in feat_cols:
        feats[c] = pd.to_numeric(feats[c], errors="coerce")

    df = panel.merge(feats[["origin", "consumer"] + feat_cols],
                     on=["origin", "consumer"], how="inner")

    # Median-impute missing features
    for c in feat_cols:
        df[c] = df[c].fillna(df[c].median())

    # Drop any remaining NaN
    df = df.dropna(subset=feat_cols + ["hit"])

    n_obs = len(df)
    n_titles = df["title"].nunique()
    n_origins = df["origin"].nunique()
    n_consumers = df["consumer"].nunique()
    hit_rate = df["hit"].mean()

    print(f"\n  [{spec_name}] N={n_obs:,}, titles={n_titles:,}, "
          f"origins={n_origins}, consumers={n_consumers}, "
          f"hit_rate={hit_rate:.4f}")

    if n_obs < 100:
        print(f"  [{spec_name}] Too few observations, skipping.")
        return None

    # Fit logistic regression with origin + target FE
    formula = ("hit ~ Lang_Match + Colonial_Tie + "
               "Religion_Match + Log_SCI + Log_LLS_Max + "
               "C(origin) + C(consumer)")

    try:
        model = smf.logit(formula=formula, data=df)
        result = model.fit(maxiter=300, disp=0, method="lbfgs")
    except Exception as e:
        print(f"  [{spec_name}] Model failed: {e}")
        # Fallback: try without FE
        try:
            formula_nofe = ("hit ~ Lang_Match + Colonial_Tie + "
                            "Religion_Match + Log_SCI + Log_LLS_Max")
            model = smf.logit(formula=formula_nofe, data=df)
            result = model.fit(maxiter=300, disp=0, method="lbfgs")
            print(f"  [{spec_name}] Fitted without FE as fallback.")
        except Exception as e2:
            print(f"  [{spec_name}] Fallback also failed: {e2}")
            return None

    # Extract coefficients for dyadic variables only
    coef_names = []
    coef_vals = []
    pvals = []
    std_errs = []
    odds_ratios = []

    for var in feat_cols:
        if var in result.params.index:
            coef_names.append(var)
            coef_vals.append(float(result.params[var]))
            pvals.append(float(result.pvalues[var]))
            std_errs.append(float(result.bse[var]))
            odds_ratios.append(float(np.exp(result.params[var])))

    coef_df = pd.DataFrame({
        "Variable": coef_names,
        "Coefficient": coef_vals,
        "Std_Error": std_errs,
        "p_value": pvals,
        "Odds_Ratio": odds_ratios,
    })

    # AUC (in-sample)
    pred_prob = result.predict(df)
    model_auc = auc_score(df["hit"].values, pred_prob.values)

    # 5-fold stratified cross-validated AUC
    print(f"  [{spec_name}] Computing 5-fold stratified CV AUC...")
    cv_auc_mean, cv_auc_std = stratified_cv_auc(df, formula, feat_cols)
    print(f"  [{spec_name}] CV AUC = {cv_auc_mean:.4f} +/- {cv_auc_std:.4f}")

    # Pseudo-R2
    pr2 = pseudo_r2_mcfadden(result.llf, result.llnull)

    summary = {
        "spec": spec_name,
        "n_obs": n_obs,
        "n_titles": n_titles,
        "n_origins": n_origins,
        "n_consumers": n_consumers,
        "hit_rate": hit_rate,
        "pseudo_r2": pr2,
        "auc": model_auc,
        "cv_auc_mean": cv_auc_mean,
        "cv_auc_std": cv_auc_std,
        "log_likelihood": float(result.llf),
        "aic": float(result.aic),
        "bic": float(result.bic),
    }

    print(f"  [{spec_name}] AUC={model_auc:.4f}, pseudo-R2={pr2:.4f}")
    print(f"  [{spec_name}] Coefficients:")
    for _, row in coef_df.iterrows():
        sig = "***" if row["p_value"] < 0.001 else "**" if row["p_value"] < 0.01 else "*" if row["p_value"] < 0.05 else ""
        print(f"    {row['Variable']:20s}  coef={row['Coefficient']:+.5f}  "
              f"OR={row['Odds_Ratio']:.4f}  p={row['p_value']:.4f} {sig}")

    return {
        "summary": summary,
        "coefficients": coef_df,
    }


# ── Main pipeline ────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("Binary Hit Prediction Model")
    print("=" * 70)

    # Load data
    print("\nLoading Netflix data...")
    raw = load_netflix()
    print(f"  Loaded {len(raw):,} rows, {raw['show_title'].nunique():,} titles")

    # Load gravity features
    print("Loading gravity features...")
    gravity = pd.read_csv("results/gravity_features.csv")
    print(f"  Loaded {len(gravity):,} dyadic pairs")

    # Origin hit counts for filtering
    origin_counts = compute_origin_hit_counts(raw)
    print(f"\n  Origin countries with titles: {len(origin_counts)}")
    print(f"  Origins with >= 100 titles: "
          f"{len(origin_counts[origin_counts['n_titles'] >= 100])}")

    # ── Build panels ─────────────────────────────────────────────────
    all_results = []

    for strict, hit_label in [(False, "loose"), (True, "strict")]:
        print(f"\n{'─' * 60}")
        print(f"Building panel: hit_def={hit_label}")
        panel = build_title_hit_panel(raw, strict=strict)
        print(f"  Panel size: {len(panel):,} rows, "
              f"hit rate: {panel['hit'].mean():.4f}")

        # Save panel stats
        panel_stats = {
            "hit_definition": hit_label,
            "n_rows": len(panel),
            "n_titles": panel["title"].nunique(),
            "n_origins": panel["origin"].nunique(),
            "n_consumers": panel["consumer"].nunique(),
            "hit_rate": panel["hit"].mean(),
        }

        # ── Specification 1: All titles ──────────────────────────────
        spec_name = f"all_origins_{hit_label}_hit"
        r = fit_logit_model(panel, gravity, spec_name, min_origin_titles=0)
        if r:
            all_results.append(r)
            r["coefficients"].to_csv(
                f"{OUT_DIR}/coeffs_{spec_name}.csv", index=False)

        # ── Specification 2: Major origins (>= 100 titles) ──────────
        spec_name = f"major_origins_{hit_label}_hit"
        r = fit_logit_model(panel, gravity, spec_name, min_origin_titles=100)
        if r:
            all_results.append(r)
            r["coefficients"].to_csv(
                f"{OUT_DIR}/coeffs_{spec_name}.csv", index=False)

    # ── Summary table ────────────────────────────────────────────────
    if all_results:
        summary_rows = [r["summary"] for r in all_results]
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(f"{OUT_DIR}/model_comparison_summary.csv",
                          index=False)
        print(f"\n{'=' * 70}")
        print("Model Comparison Summary:")
        print(summary_df.to_string(index=False))

        # ── Combined coefficient comparison table ────────────────────
        combined = []
        for r in all_results:
            cdf = r["coefficients"].copy()
            cdf["spec"] = r["summary"]["spec"]
            combined.append(cdf)
        combined_df = pd.concat(combined, ignore_index=True)
        combined_df.to_csv(f"{OUT_DIR}/all_coefficients.csv", index=False)

        # ── Sign concordance ─────────────────────────────────────────
        pivot = combined_df.pivot(index="Variable", columns="spec",
                                 values="Coefficient")
        sign_check = (pivot > 0).astype(int)
        sign_check.to_csv(f"{OUT_DIR}/sign_concordance.csv")
        print("\nSign concordance across specifications:")
        print(sign_check.to_string())

    print(f"\nAll outputs saved to {OUT_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()
