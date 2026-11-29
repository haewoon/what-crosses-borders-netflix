import os
import sys
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycountry
import statsmodels.api as sm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.analysis.yearly_panel import build_yearly_export_panel, load_netflix_raw


TRADE_FILE = "results/trade_gravity_data_2020.csv"
IMM_OFFICIAL_FILE = "results/official_immigrant_share_2020.csv"
OUT_DIR = "results/yearly_proximity"

BASE_FEATURES = [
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


def log(msg: str) -> None:
    print(msg)
    sys.stdout.flush()


def to_iso2(iso3: str):
    try:
        c = pycountry.countries.get(alpha_3=iso3)
        return c.alpha_2 if c else None
    except Exception:
        return None


def load_panel() -> pd.DataFrame:
    netflix_df = load_netflix_raw()
    netflix_df = netflix_df[netflix_df["year"] < 2026].copy()

    panel = build_yearly_export_panel(netflix_df)
    feats = pd.read_csv("results/gravity_features.csv")
    df = panel.merge(feats, on=["Origin", "Target"], how="inner")

    trade = pd.read_csv(TRADE_FILE)
    trade["Origin"] = trade["iso3_o"].map(to_iso2)
    trade["Target"] = trade["iso3_d"].map(to_iso2)
    trade = trade.dropna(subset=["Origin", "Target"]).copy()
    trade = trade.groupby(["Origin", "Target"], as_index=False)["tradeflow_baci"].sum()
    trade["Log_Trade"] = np.log1p(trade["tradeflow_baci"])
    df = df.merge(trade[["Origin", "Target", "Log_Trade"]], on=["Origin", "Target"], how="left")

    imm = pd.read_csv(IMM_OFFICIAL_FILE)
    imm = imm[["Country_ISO2", "Immigrant_Share"]].rename(columns={"Country_ISO2": "Target"})
    imm["Target"] = imm["Target"].astype(str).str.upper()
    df = df.merge(imm, on="Target", how="left")

    for col in BASE_FEATURES:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Use full yearly panel support so all yearly models are on a comparable feature basis.
    for col in BASE_FEATURES:
        df[col] = df[col].fillna(df[col].median())

    df = df.dropna(subset=["ExportRate"]).copy()
    return df, netflix_df


def fit_ols(df: pd.DataFrame, cols: List[str], y_col: str = "ExportRate"):
    X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(df[cols].mean()).fillna(0.0)
    Xc = sm.add_constant(X)
    y = pd.to_numeric(df[y_col], errors="coerce")
    model = sm.OLS(y, Xc).fit(cov_type="cluster", cov_kwds={"groups": df["Origin"]})
    return model


def run_yearly_nested(df: pd.DataFrame):
    specs: Dict[str, List[str]] = {
        "Y0_distance_only": ["Log_Dist_Geo"],
        "Y1_distance_trade": ["Log_Dist_Geo", "Log_Trade"],
        "Y2_plus_language": ["Log_Dist_Geo", "Log_Trade", "Lang_Match", "Log_LLS_Max"],
        "Y3_plus_social": ["Log_Dist_Geo", "Log_Trade", "Lang_Match", "Log_LLS_Max", "Log_SCI"],
        "Y4_full": BASE_FEATURES,
    }

    fit_rows = []
    coef_rows = []
    for year in sorted(df["Year"].unique()):
        dyear = df[df["Year"] == year].copy()
        for name, cols in specs.items():
            model = fit_ols(dyear, cols)
            fit_rows.append(
                {
                    "Year": int(year),
                    "Model": name,
                    "N": int(model.nobs),
                    "R2": float(model.rsquared),
                    "Adj_R2": float(model.rsquared_adj),
                    "AIC": float(model.aic),
                }
            )
            coef_rows.append(
                {
                    "Year": int(year),
                    "Model": name,
                    "Coef_Log_Dist_Geo": float(model.params.get("Log_Dist_Geo", np.nan)),
                    "P_Log_Dist_Geo": float(model.pvalues.get("Log_Dist_Geo", np.nan)),
                    "Coef_Lang_Match": float(model.params.get("Lang_Match", np.nan)),
                    "P_Lang_Match": float(model.pvalues.get("Lang_Match", np.nan)),
                    "Coef_Log_LLS_Max": float(model.params.get("Log_LLS_Max", np.nan)),
                    "P_Log_LLS_Max": float(model.pvalues.get("Log_LLS_Max", np.nan)),
                    "Coef_Log_SCI": float(model.params.get("Log_SCI", np.nan)),
                    "P_Log_SCI": float(model.pvalues.get("Log_SCI", np.nan)),
                }
            )

    fit_df = pd.DataFrame(fit_rows)
    coef_df = pd.DataFrame(coef_rows)
    fit_df.to_csv(os.path.join(OUT_DIR, "yearly_nested_fit.csv"), index=False)
    coef_df.to_csv(os.path.join(OUT_DIR, "yearly_coeff_paths.csv"), index=False)
    return fit_df, coef_df


def run_yearly_residualized(df: pd.DataFrame):
    rows = []
    for year in sorted(df["Year"].unique()):
        dyear = df[df["Year"] == year].copy()
        X = sm.add_constant(dyear[["Log_Trade", "Lang_Match", "Log_SCI", "Log_LLS_Max"]])
        res_dist = sm.OLS(dyear["Log_Dist_Geo"], X).fit().resid
        temp = dyear.copy()
        temp["Distance_Resid"] = res_dist
        model = fit_ols(temp, ["Distance_Resid"])
        rows.append(
            {
                "Year": int(year),
                "Coef_Distance_Resid": float(model.params.get("Distance_Resid", np.nan)),
                "P_Distance_Resid": float(model.pvalues.get("Distance_Resid", np.nan)),
                "R2": float(model.rsquared),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "yearly_residualized_distance.csv"), index=False)
    return out


def build_yearly_composition(netflix_df: pd.DataFrame, panel_df: pd.DataFrame):
    rows = []
    for year in sorted(netflix_df["year"].unique()):
        d_hits = netflix_df[netflix_df["year"] == year].copy()
        d_panel = panel_df[panel_df["Year"] == year].copy()
        origin_share = d_hits.groupby("origin", as_index=False)["score_frac"].sum().sort_values("score_frac", ascending=False)
        total_score = float(origin_share["score_frac"].sum())
        top1_share = float(origin_share["score_frac"].iloc[0] / total_score) if total_score > 0 else np.nan
        top3_share = float(origin_share["score_frac"].head(3).sum() / total_score) if total_score > 0 else np.nan

        weighted = d_panel["ExportRate"].clip(lower=0)
        weight_sum = float(weighted.sum())
        if weight_sum <= 0:
            weight_sum = np.nan

        def wavg(col: str):
            vals = pd.to_numeric(d_panel[col], errors="coerce")
            if np.isnan(weight_sum):
                return np.nan
            return float(np.average(vals, weights=weighted))

        rows.append(
            {
                "Year": int(year),
                "Top1_Exporter_Share": top1_share,
                "Top3_Exporter_Share": top3_share,
                "Weighted_Mean_Distance": wavg("Log_Dist_Geo"),
                "Weighted_Mean_Lang_Match": wavg("Lang_Match"),
                "Weighted_Mean_Log_SCI": wavg("Log_SCI"),
                "Weighted_Mean_Log_LLS": wavg("Log_LLS_Max"),
                "N_Origins": int(d_hits["origin"].nunique()),
                "N_Targets": int(d_hits["country_iso2"].nunique()),
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "yearly_composition_diagnostics.csv"), index=False)
    return out


def plot_summary(coef_df: pd.DataFrame, comp_df: pd.DataFrame, resid_df: pd.DataFrame) -> None:
    plt.figure(figsize=(13, 10))

    ax1 = plt.subplot(3, 1, 1)
    for model in ["Y0_distance_only", "Y2_plus_language", "Y3_plus_social", "Y4_full"]:
        sub = coef_df[coef_df["Model"] == model]
        ax1.plot(sub["Year"], sub["Coef_Log_Dist_Geo"], marker="o", label=model)
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_title("Yearly Distance Coefficient by Specification")
    ax1.set_ylabel("Coef(Log_Dist_Geo)")
    ax1.legend(frameon=False)

    ax2 = plt.subplot(3, 1, 2)
    for metric in ["Coef_Lang_Match", "Coef_Log_SCI", "Coef_Log_LLS_Max"]:
        sub = coef_df[coef_df["Model"] == "Y4_full"]
        ax2.plot(sub["Year"], sub[metric], marker="o", label=metric)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_title("Yearly Full-Spec Coefficients")
    ax2.set_ylabel("Coefficient")
    ax2.legend(frameon=False)

    ax3 = plt.subplot(3, 1, 3)
    ax3.plot(comp_df["Year"], comp_df["Weighted_Mean_Distance"], marker="o", label="Weighted_Mean_Distance")
    ax3.plot(comp_df["Year"], comp_df["Top3_Exporter_Share"], marker="o", label="Top3_Exporter_Share")
    ax3.plot(resid_df["Year"], resid_df["Coef_Distance_Resid"], marker="o", label="Residualized_Distance_Coef")
    ax3.set_title("Yearly Composition and Residual Distance")
    ax3.set_xlabel("Year")
    ax3.legend(frameon=False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "yearly_distance_decomposition.pdf"))
    plt.close()


def write_report(fit_df: pd.DataFrame, coef_df: pd.DataFrame, resid_df: pd.DataFrame, comp_df: pd.DataFrame) -> None:
    report = os.path.join(OUT_DIR, "yearly_proximity_report.md")
    with open(report, "w") as f:
        f.write("# Yearly Proximity Decomposition\n\n")
        f.write("## Yearly Nested Fit\n")
        f.write(fit_df.to_string(index=False))
        f.write("\n\n## Yearly Coefficient Paths\n")
        f.write(coef_df.to_string(index=False))
        f.write("\n\n## Yearly Residualized Distance\n")
        f.write(resid_df.to_string(index=False))
        f.write("\n\n## Yearly Composition Diagnostics\n")
        f.write(comp_df.to_string(index=False))
        f.write("\n")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    df, netflix_df = load_panel()
    log(f"Yearly panel rows: {len(df)}")

    fit_df, coef_df = run_yearly_nested(df)
    resid_df = run_yearly_residualized(df)
    comp_df = build_yearly_composition(netflix_df, df)
    plot_summary(coef_df, comp_df, resid_df)
    write_report(fit_df, coef_df, resid_df, comp_df)

    log(f"Saved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
