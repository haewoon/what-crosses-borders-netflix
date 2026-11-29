import os
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import pycountry


FEATURES_FILE = "results/gravity_features.csv"
TARGET_FILE = "results/export_rates.csv"
IMM_OFFICIAL_FILE = "results/official_immigrant_share_2020.csv"
IMM_LEGACY_FILE = "results/immigration_impact.csv"
TRADE_FILE = "results/trade_gravity_data_2020.csv"
OUT_DIR = "results/supplementary"


def log(msg: str) -> None:
    print(msg)
    sys.stdout.flush()


def to_iso2(iso3: str):
    try:
        c = pycountry.countries.get(alpha_3=iso3)
        return c.alpha_2 if c else None
    except Exception:
        return None


def load_immigrant_panel(df_map):
    if os.path.exists(IMM_OFFICIAL_FILE):
        try:
            df_imm = pd.read_csv(IMM_OFFICIAL_FILE)
            out = df_imm[["Country_ISO2", "Immigrant_Share"]].drop_duplicates().rename(columns={"Country_ISO2": "Target"})
            out["Target"] = out["Target"].astype(str).str.upper()
            out["Immigrant_Share"] = pd.to_numeric(out["Immigrant_Share"], errors="coerce")
            log(f"Loaded official immigrant panel: {IMM_OFFICIAL_FILE} ({len(out)} rows)")
            return out
        except Exception as e:
            log(f"Warning: failed to load official immigrant panel ({e}). Falling back.")

    df_imm = pd.read_csv(IMM_LEGACY_FILE)
    imm_map = pd.merge(df_imm[["Country", "Immigrant_Share"]], df_map, left_on="Country", right_on="country_name", how="left")
    imm_map = imm_map.rename(columns={"country_iso2": "Target"})
    imm_map["Target"] = imm_map["Target"].astype(str).str.upper()
    imm_map["Immigrant_Share"] = pd.to_numeric(imm_map["Immigrant_Share"], errors="coerce")
    log(f"Loaded legacy immigrant panel: {IMM_LEGACY_FILE} ({len(imm_map)} rows)")
    return imm_map[["Target", "Immigrant_Share"]].drop_duplicates()


def load_merged():
    df_feat = pd.read_csv(FEATURES_FILE)
    df_target = pd.read_csv(TARGET_FILE)
    df_trade = pd.read_csv(TRADE_FILE)
    df_map = pd.read_csv("data/processed/netflix_top10_with_countries.csv")[["country_name", "country_iso2"]].drop_duplicates()

    df = pd.merge(df_feat, df_target, on=["Origin", "Target"], how="inner")
    imm_map = load_immigrant_panel(df_map)
    df = pd.merge(df, imm_map[["Target", "Immigrant_Share"]], on="Target", how="left")

    df_trade["Origin_ISO2"] = df_trade["iso3_o"].map(to_iso2)
    df_trade["Target_ISO2"] = df_trade["iso3_d"].map(to_iso2)
    df_trade = df_trade.dropna(subset=["Origin_ISO2", "Target_ISO2"]).copy()
    df_trade = df_trade.rename(
        columns={"Origin_ISO2": "Origin", "Target_ISO2": "Target", "tradeflow_baci": "Trade_Volume"}
    )
    df_trade = df_trade.groupby(["Origin", "Target"], as_index=False)["Trade_Volume"].sum()
    df = pd.merge(df, df_trade, on=["Origin", "Target"], how="left")
    df["Trade_Volume"] = df["Trade_Volume"].fillna(0)
    df["Log_Trade"] = np.log1p(df["Trade_Volume"])

    if "Immigrant_Share" not in df.columns:
        df["Immigrant_Share"] = np.nan
    df["Immigrant_Share"] = df["Immigrant_Share"].fillna(df["Immigrant_Share"].median())
    if df["Immigrant_Share"].isna().all():
        df["Immigrant_Share"] = 10.0

    if "Log_SCI" not in df.columns:
        df["Log_SCI"] = np.nan
    df["Log_SCI"] = pd.to_numeric(df["Log_SCI"], errors="coerce")
    df["Log_SCI"] = df["Log_SCI"].fillna(df["Log_SCI"].median())

    # LLS feature (from language lexicon similarity table)
    lls_col = "Log_LLS_Max" if "Log_LLS_Max" in df.columns else ("Log_LLS_Mean" if "Log_LLS_Mean" in df.columns else None)
    if lls_col is None:
        df["Log_LLS"] = np.nan
    else:
        df["Log_LLS"] = pd.to_numeric(df[lls_col], errors="coerce")
    df["Log_LLS"] = df["Log_LLS"].fillna(df["Log_LLS"].median())
    return df


def fit_models(df, feature_cols, y_col="Export_Success_Rate"):
    X = df[feature_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.mean())
    X = X.fillna(0.0)
    Xc = sm.add_constant(X)
    y = df[y_col]
    groups = df["Origin"]

    ols = sm.OLS(y, Xc).fit(cov_type="cluster", cov_kwds={"groups": groups})
    ppml = sm.GLM(y, Xc, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    return X, ols, ppml


def run_incremental(df):
    specs = [
        ("S0_proximity", ["Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Colonial_Tie", "Religion_Match"]),
        ("S1_plus_immigration", ["Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Colonial_Tie", "Religion_Match", "Immigrant_Share"]),
        ("S2_plus_trade", ["Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Colonial_Tie", "Religion_Match", "Immigrant_Share", "Log_Trade"]),
        ("S3_plus_sci", ["Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Colonial_Tie", "Religion_Match", "Immigrant_Share", "Log_Trade", "Log_SCI"]),
        ("S4_plus_lls", ["Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Colonial_Tie", "Religion_Match", "Immigrant_Share", "Log_Trade", "Log_LLS"]),
        ("S5_plus_both_sci_lls", ["Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Colonial_Tie", "Religion_Match", "Immigrant_Share", "Log_Trade", "Log_SCI", "Log_LLS"]),
    ]

    rows = []
    coef_rows = []
    vif_rows = []
    all_vars = ["Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Colonial_Tie", "Religion_Match",
                "Immigrant_Share", "Log_Trade", "Log_SCI", "Log_LLS"]

    for name, cols in specs:
        X, ols, ppml = fit_models(df, cols)
        rows.append(
            {
                "Model": name,
                "N": len(X),
                "K": len(cols),
                "OLS_R2": ols.rsquared,
                "OLS_Adj_R2": ols.rsquared_adj,
                "OLS_AIC": ols.aic,
                "PPML_AIC": ppml.aic,
                "PPML_Pseudo_R2": ppml.pseudo_rsquared() if hasattr(ppml, "pseudo_rsquared") else np.nan,
            }
        )

        # Save per-variable coefficients for this step
        coef_row = {"Model": name}
        for v in all_vars:
            coef_row[f"{v}_coef"] = ols.params.get(v, np.nan)
            coef_row[f"{v}_se"] = ols.bse.get(v, np.nan)
            coef_row[f"{v}_p"] = ols.pvalues.get(v, np.nan)
        coef_rows.append(coef_row)

        # Compute per-step VIF
        Xv = X.copy().fillna(X.mean())
        vif_row = {"Model": name}
        for i, c in enumerate(cols):
            vif_row[f"{c}_VIF"] = variance_inflation_factor(Xv.values, i)
        vif_rows.append(vif_row)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "sci_incremental_fit.csv"), index=False)

    coef_df = pd.DataFrame(coef_rows)
    coef_df.to_csv(os.path.join(OUT_DIR, "sci_incremental_coefficients.csv"), index=False)
    log(f"Saved incremental coefficients: {len(coef_df)} models x {len(all_vars)} variables")

    vif_df = pd.DataFrame(vif_rows)
    vif_df.to_csv(os.path.join(OUT_DIR, "sci_incremental_vif.csv"), index=False)
    log(f"Saved incremental VIF: {len(vif_df)} models")

    return out


def run_collinearity(df):
    cols = ["Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Colonial_Tie", "Religion_Match", "Immigrant_Share", "Log_Trade", "Log_SCI", "Log_LLS"]
    X = df[cols].copy().fillna(df[cols].mean())

    vifs = []
    for i, c in enumerate(cols):
        vifs.append({"Feature": c, "VIF": variance_inflation_factor(X.values, i)})
    vdf = pd.DataFrame(vifs).sort_values("VIF", ascending=False)
    vdf.to_csv(os.path.join(OUT_DIR, "sci_vif.csv"), index=False)

    Xc = sm.add_constant(X)
    cond_number = np.linalg.cond(Xc.values)
    cdf = pd.DataFrame([{"Condition_Number": cond_number}])
    cdf.to_csv(os.path.join(OUT_DIR, "sci_condition_number.csv"), index=False)
    return vdf, cond_number


def run_orthogonalized(df):
    base_cols = ["Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Colonial_Tie", "Religion_Match", "Immigrant_Share", "Log_Trade"]
    final_cols = base_cols + ["Log_SCI", "Log_LLS"]

    # Raw final model
    _, ols_raw, ppml_raw = fit_models(df, final_cols)

    # Orthogonalize SCI and LLS against existing gravity covariates.
    Xo = sm.add_constant(df[base_cols].fillna(df[base_cols].mean()))
    sci_proj = sm.OLS(df["Log_SCI"].fillna(df["Log_SCI"].median()), Xo).fit()
    lls_proj = sm.OLS(df["Log_LLS"].fillna(df["Log_LLS"].median()), Xo).fit()
    df2 = df.copy()
    df2["SCI_Orth"] = sci_proj.resid
    df2["LLS_Orth"] = lls_proj.resid

    orth_cols = base_cols + ["SCI_Orth", "LLS_Orth"]
    _, ols_orth, ppml_orth = fit_models(df2, orth_cols)

    rows = [
        {
            "Spec": "Raw_Log_SCI_and_Log_LLS",
            "OLS_Coef_SCI": ols_raw.params.get("Log_SCI", np.nan),
            "OLS_p_SCI": ols_raw.pvalues.get("Log_SCI", np.nan),
            "OLS_Coef_LLS": ols_raw.params.get("Log_LLS", np.nan),
            "OLS_p_LLS": ols_raw.pvalues.get("Log_LLS", np.nan),
            "OLS_R2": ols_raw.rsquared,
            "PPML_Coef_SCI": ppml_raw.params.get("Log_SCI", np.nan),
            "PPML_p_SCI": ppml_raw.pvalues.get("Log_SCI", np.nan),
            "PPML_Coef_LLS": ppml_raw.params.get("Log_LLS", np.nan),
            "PPML_p_LLS": ppml_raw.pvalues.get("Log_LLS", np.nan),
            "PPML_AIC": ppml_raw.aic,
            "PPML_Pseudo_R2": ppml_raw.pseudo_rsquared() if hasattr(ppml_raw, "pseudo_rsquared") else np.nan,
        },
        {
            "Spec": "Orthogonalized_SCI_and_LLS",
            "OLS_Coef_SCI": ols_orth.params.get("SCI_Orth", np.nan),
            "OLS_p_SCI": ols_orth.pvalues.get("SCI_Orth", np.nan),
            "OLS_Coef_LLS": ols_orth.params.get("LLS_Orth", np.nan),
            "OLS_p_LLS": ols_orth.pvalues.get("LLS_Orth", np.nan),
            "OLS_R2": ols_orth.rsquared,
            "PPML_Coef_SCI": ppml_orth.params.get("SCI_Orth", np.nan),
            "PPML_p_SCI": ppml_orth.pvalues.get("SCI_Orth", np.nan),
            "PPML_Coef_LLS": ppml_orth.params.get("LLS_Orth", np.nan),
            "PPML_p_LLS": ppml_orth.pvalues.get("LLS_Orth", np.nan),
            "PPML_AIC": ppml_orth.aic,
            "PPML_Pseudo_R2": ppml_orth.pseudo_rsquared() if hasattr(ppml_orth, "pseudo_rsquared") else np.nan,
        },
    ]
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "sci_orthogonalized_robustness.csv"), index=False)
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_merged()
    log(f"Merged rows: {len(df)}")

    inc = run_incremental(df)
    vif, cond = run_collinearity(df)
    orth = run_orthogonalized(df)

    report = os.path.join(OUT_DIR, "sci_supplementary_report.md")
    with open(report, "w") as f:
        f.write("# SCI Supplementary Checks\n\n")
        f.write("## Incremental Fit\n")
        f.write(inc.to_string(index=False))
        f.write("\n\n## Collinearity (VIF)\n")
        f.write(vif.to_string(index=False))
        f.write(f"\n\nCondition Number: {cond:.2f}\n")
        f.write("\n## Orthogonalized SCI Robustness\n")
        f.write(orth.to_string(index=False))
        f.write("\n")
    log(f"Saved report: {report}")


if __name__ == "__main__":
    main()
