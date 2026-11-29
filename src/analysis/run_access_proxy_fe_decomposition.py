"""Decompose consumer fixed effects on Netflix access proxies.

The consumer FE absorb subscriber penetration, catalog depth, localization,
and market receptivity. This script measures how much of the estimated
consumer-FE variation economic and infrastructural access measures explain.

Inputs:
  results/hit_prediction/fe_baseline_profile/all_origins_consumer_effects.csv
    (consumer FE of the FE-only model, from run_fe_baseline_profile.py)
  data/external/access_proxies.csv

Outputs:
  results/revision_hit_model/access_proxy_fe_decomposition.csv
  results/revision_hit_model/access_proxy_fe_decomposition.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

FE_CSV = Path("results/hit_prediction/fe_baseline_profile/all_origins_consumer_effects.csv")
PROXY_CSV = Path("data/external/access_proxies.csv")
OUT_DIR = Path("results/revision_hit_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTORS = {
    "broadband_per100": ("broadband_per100", False),
    "internet_users_pct": ("internet_users_pct", False),
    "log_gdp_pc_usd": ("gdp_pc_usd", True),
    "price_std_usd_2023": ("price_std_usd_2023", False),
    "log_affordability_2023": ("affordability_2023", True),
    "ad_tier_2022": ("ad_tier_2022", False),
}

# Parsimonious multivariate set: one infrastructure, one affordability, one
# rollout measure (internet_users ~ broadband, price ~ GDP are near-duplicates)
MULTI_SET = ["broadband_per100", "log_affordability_2023", "ad_tier_2022"]


def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)


def main():
    fe = pd.read_csv(FE_CSV)
    px = pd.read_csv(PROXY_CSV)
    df = fe.merge(px, left_on="consumer", right_on="country_iso2", how="left")

    for name, (src, use_log) in PREDICTORS.items():
        df[name] = np.log(df[src]) if use_log else df[src]

    y = df["logit_effect_centered"]
    rows = []
    for name in PREDICTORS:
        sub = df.dropna(subset=[name])
        ys, xs = sub["logit_effect_centered"], zscore(sub[name])
        rho, rho_p = spearmanr(ys, sub[name])
        uni = sm.OLS(ys, sm.add_constant(xs)).fit(cov_type="HC1")
        rows.append({
            "predictor": name,
            "n": len(sub),
            "spearman_rho": rho,
            "spearman_p": rho_p,
            "uni_beta_std": uni.params.iloc[1],
            "uni_se": uni.bse.iloc[1],
            "uni_p": uni.pvalues.iloc[1],
            "uni_r2": uni.rsquared,
        })
    res = pd.DataFrame(rows)

    # Multivariate (parsimonious) and full-set models
    def fit_multi(cols):
        sub = df.dropna(subset=cols)
        X = sm.add_constant(pd.DataFrame({c: zscore(sub[c]) for c in cols}))
        m = sm.OLS(sub["logit_effect_centered"], X).fit(cov_type="HC1")
        return sub, m

    sub_m, multi = fit_multi(MULTI_SET)
    sub_f, full = fit_multi(list(PREDICTORS))

    res["multi_beta_std"] = res["predictor"].map(
        lambda p: multi.params.get(p, np.nan))
    res["multi_p"] = res["predictor"].map(lambda p: multi.pvalues.get(p, np.nan))
    res.to_csv(OUT_DIR / "access_proxy_fe_decomposition.csv", index=False)

    lines = []
    lines.append("Consumer-FE decomposition on access proxies")
    lines.append("=" * 60)
    lines.append(f"Outcome: logit_effect_centered (consumer FE, FE-only matched model)")
    lines.append(f"N consumers: {len(df)} (proxy coverage per predictor varies, see CSV)")
    lines.append("")
    lines.append("Univariate (standardized predictors, HC1 SEs):")
    for _, r in res.iterrows():
        lines.append(
            f"  {r['predictor']:24s} beta={r['uni_beta_std']:+.3f} "
            f"R2={r['uni_r2']:.3f} p={r['uni_p']:.3g} "
            f"spearman={r['spearman_rho']:+.3f} (n={r['n']:.0f})")
    lines.append("")
    lines.append(f"Multivariate ({' + '.join(MULTI_SET)}):")
    lines.append(f"  n={int(multi.nobs)}, R2={multi.rsquared:.3f}, "
                 f"adj-R2={multi.rsquared_adj:.3f}")
    for c in MULTI_SET:
        lines.append(f"  {c:24s} beta={multi.params[c]:+.3f} p={multi.pvalues[c]:.3g}")
    lines.append("")
    lines.append(f"Full set ({len(PREDICTORS)} predictors, collinear — reference only):")
    lines.append(f"  n={int(full.nobs)}, R2={full.rsquared:.3f}, "
                 f"adj-R2={full.rsquared_adj:.3f}")
    lines.append("")
    lines.append("Reading: R2 is the share of consumer-FE variance explained by")
    lines.append("access measures; the residual bounds what market receptivity,")
    lines.append("catalog depth, and localization can carry.")
    txt = "\n".join(lines)
    (OUT_DIR / "access_proxy_fe_decomposition.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
