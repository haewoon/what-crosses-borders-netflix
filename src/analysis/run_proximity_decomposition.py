import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
import pycountry
import statsmodels.api as sm


FEATURES_FILE = "results/gravity_features.csv"
TARGET_FILE = "results/export_rates.csv"
IMM_OFFICIAL_FILE = "results/official_immigrant_share_2020.csv"
IMM_LEGACY_FILE = "results/immigration_impact.csv"
TRADE_FILE = "results/trade_gravity_data_2020.csv"
OUT_DIR = "results/proximity"

ALL_COLS = [
    "Log_Dist_Geo",
    "Dist_Hofstede",
    "Lang_Match",
    "Colonial_Tie",
    "Religion_Match",
    "Immigrant_Share",
    "Log_Trade",
    "Log_SCI",
    "Log_LLS",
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


def load_immigrant_panel(df_map: pd.DataFrame) -> pd.DataFrame:
    if os.path.exists(IMM_OFFICIAL_FILE):
        try:
            df_imm = pd.read_csv(IMM_OFFICIAL_FILE)
            out = df_imm[["Country_ISO2", "Immigrant_Share"]].drop_duplicates()
            out = out.rename(columns={"Country_ISO2": "Target"})
            out["Target"] = out["Target"].astype(str).str.upper()
            out["Immigrant_Share"] = pd.to_numeric(out["Immigrant_Share"], errors="coerce")
            return out
        except Exception as exc:
            log(f"Warning: failed to load official immigrant panel ({exc}). Falling back.")

    df_imm = pd.read_csv(IMM_LEGACY_FILE)
    imm_map = pd.merge(
        df_imm[["Country", "Immigrant_Share"]],
        df_map,
        left_on="Country",
        right_on="country_name",
        how="left",
    )
    imm_map = imm_map.rename(columns={"country_iso2": "Target"})
    imm_map["Target"] = imm_map["Target"].astype(str).str.upper()
    imm_map["Immigrant_Share"] = pd.to_numeric(imm_map["Immigrant_Share"], errors="coerce")
    return imm_map[["Target", "Immigrant_Share"]].drop_duplicates()


def load_merged() -> pd.DataFrame:
    df_feat = pd.read_csv(FEATURES_FILE)
    df_target = pd.read_csv(TARGET_FILE)
    df_trade = pd.read_csv(TRADE_FILE)
    df_map = pd.read_csv("data/processed/netflix_top10_with_countries.csv")[
        ["country_name", "country_iso2"]
    ].drop_duplicates()

    df = pd.merge(df_feat, df_target, on=["Origin", "Target"], how="inner")

    imm_map = load_immigrant_panel(df_map)
    df = pd.merge(df, imm_map, on="Target", how="left")

    df_trade["Origin"] = df_trade["iso3_o"].map(to_iso2)
    df_trade["Target"] = df_trade["iso3_d"].map(to_iso2)
    df_trade = df_trade.dropna(subset=["Origin", "Target"]).copy()
    df_trade = df_trade.groupby(["Origin", "Target"], as_index=False)["tradeflow_baci"].sum()
    df_trade["Log_Trade"] = np.log1p(df_trade["tradeflow_baci"])
    df = pd.merge(df, df_trade[["Origin", "Target", "Log_Trade"]], on=["Origin", "Target"], how="left")

    if "Log_LLS_Max" in df.columns:
        df["Log_LLS"] = pd.to_numeric(df["Log_LLS_Max"], errors="coerce")
    elif "Log_LLS_Mean" in df.columns:
        df["Log_LLS"] = pd.to_numeric(df["Log_LLS_Mean"], errors="coerce")
    else:
        df["Log_LLS"] = np.nan

    for col in ALL_COLS:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def make_full_case(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ALL_COLS:
        out[col] = out[col].fillna(out[col].median())
    out = out.dropna(subset=["Export_Success_Rate"])
    return out


def fit_ols(df: pd.DataFrame, cols: List[str], y_col: str = "Export_Success_Rate"):
    X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(df[cols].mean()).fillna(0.0)
    Xc = sm.add_constant(X)
    y = pd.to_numeric(df[y_col], errors="coerce")
    model = sm.OLS(y, Xc).fit(cov_type="cluster", cov_kwds={"groups": df["Origin"]})
    return model


def residualize(series: pd.Series, on_df: pd.DataFrame) -> pd.Series:
    X = sm.add_constant(on_df.replace([np.inf, -np.inf], np.nan).fillna(on_df.mean()).fillna(0.0))
    y = pd.to_numeric(series, errors="coerce")
    res = sm.OLS(y, X).fit()
    return pd.Series(res.resid, index=series.index)


def save_predictor_correlations(df: pd.DataFrame) -> None:
    corr = df[ALL_COLS].corr()
    corr.to_csv(os.path.join(OUT_DIR, "proximity_predictor_correlations.csv"))


def save_outcome_correlations(df: pd.DataFrame) -> None:
    rows = []
    y = df["Export_Success_Rate"]
    residual_specs = {
        "distance_given_trade_lang_sci_lls": ("Log_Dist_Geo", ["Log_Trade", "Lang_Match", "Log_SCI", "Log_LLS"]),
        "sci_given_distance_trade_lang_lls": ("Log_SCI", ["Log_Dist_Geo", "Log_Trade", "Lang_Match", "Log_LLS"]),
        "lls_given_distance_trade_lang_sci": ("Log_LLS", ["Log_Dist_Geo", "Log_Trade", "Lang_Match", "Log_SCI"]),
        "trade_given_distance_lang_sci_lls": ("Log_Trade", ["Log_Dist_Geo", "Lang_Match", "Log_SCI", "Log_LLS"]),
    }

    for col in ALL_COLS:
        rows.append(
            {
                "Metric": col,
                "Type": "zero_order",
                "Correlation": float(df[col].corr(y)),
            }
        )

    for name, (focus, others) in residual_specs.items():
        x_resid = residualize(df[focus], df[others])
        y_resid = residualize(y, df[others])
        rows.append(
            {
                "Metric": focus,
                "Type": name,
                "Correlation": float(x_resid.corr(y_resid)),
            }
        )

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "proximity_outcome_correlations.csv"), index=False)


def save_nested_models(df: pd.DataFrame) -> None:
    specs: Dict[str, List[str]] = {
        "M0_distance_only": ["Log_Dist_Geo"],
        "M1_distance_trade": ["Log_Dist_Geo", "Log_Trade"],
        "M2_plus_language": ["Log_Dist_Geo", "Log_Trade", "Lang_Match", "Log_LLS"],
        "M3_plus_social": ["Log_Dist_Geo", "Log_Trade", "Lang_Match", "Log_LLS", "Log_SCI"],
        "M4_full": ALL_COLS,
    }

    fit_rows = []
    coef_rows = []
    for name, cols in specs.items():
        model = fit_ols(df, cols)
        fit_rows.append(
            {
                "Model": name,
                "N": int(model.nobs),
                "K": len(cols),
                "R2": float(model.rsquared),
                "Adj_R2": float(model.rsquared_adj),
                "AIC": float(model.aic),
                "Coef_Log_Dist_Geo": float(model.params.get("Log_Dist_Geo", np.nan)),
                "P_Log_Dist_Geo": float(model.pvalues.get("Log_Dist_Geo", np.nan)),
                "Coef_Log_SCI": float(model.params.get("Log_SCI", np.nan)),
                "P_Log_SCI": float(model.pvalues.get("Log_SCI", np.nan)),
                "Coef_Log_LLS": float(model.params.get("Log_LLS", np.nan)),
                "P_Log_LLS": float(model.pvalues.get("Log_LLS", np.nan)),
                "Coef_Lang_Match": float(model.params.get("Lang_Match", np.nan)),
                "P_Lang_Match": float(model.pvalues.get("Lang_Match", np.nan)),
            }
        )

        row = {"Model": name}
        for col in ALL_COLS:
            row[f"{col}_coef"] = float(model.params.get(col, np.nan))
            row[f"{col}_p"] = float(model.pvalues.get(col, np.nan))
        coef_rows.append(row)

    pd.DataFrame(fit_rows).to_csv(os.path.join(OUT_DIR, "proximity_nested_same_sample_fit.csv"), index=False)
    pd.DataFrame(coef_rows).to_csv(os.path.join(OUT_DIR, "proximity_nested_same_sample_coeffs.csv"), index=False)


def save_residualized_checks(df: pd.DataFrame) -> None:
    checks = [
        ("Log_Dist_Geo", ["Log_Trade", "Lang_Match", "Log_SCI", "Log_LLS"]),
        ("Log_SCI", ["Log_Dist_Geo", "Log_Trade", "Lang_Match", "Log_LLS"]),
        ("Log_LLS", ["Log_Dist_Geo", "Log_Trade", "Lang_Match", "Log_SCI"]),
        ("Log_Trade", ["Log_Dist_Geo", "Lang_Match", "Log_SCI", "Log_LLS"]),
    ]
    rows = []
    for focus, others in checks:
        temp = df.copy()
        temp[f"{focus}_resid"] = residualize(temp[focus], temp[others])
        model = fit_ols(temp, [f"{focus}_resid"])
        rows.append(
            {
                "Focus": focus,
                "Residualized_On": ",".join(others),
                "Coef": float(model.params.get(f"{focus}_resid", np.nan)),
                "SE": float(model.bse.get(f"{focus}_resid", np.nan)),
                "P_Value": float(model.pvalues.get(f"{focus}_resid", np.nan)),
                "R2": float(model.rsquared),
            }
        )
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "proximity_residualized_checks.csv"), index=False)


def save_block_increment(df: pd.DataFrame) -> None:
    blocks = {
        "geography": ["Log_Dist_Geo", "Dist_Hofstede"],
        "historical_economic": ["Colonial_Tie", "Religion_Match", "Immigrant_Share", "Log_Trade"],
        "language": ["Lang_Match", "Log_LLS"],
        "social": ["Log_SCI"],
    }

    sequences = {
        "geo_then_lang_social": ["geography", "historical_economic", "language", "social"],
        "lang_social_then_geo": ["language", "social", "historical_economic", "geography"],
    }

    rows = []
    for seq_name, seq in sequences.items():
        cols: List[str] = []
        prev_r2 = 0.0
        prev_aic = np.nan
        for block_name in seq:
            cols.extend(blocks[block_name])
            model = fit_ols(df, cols)
            rows.append(
                {
                    "Sequence": seq_name,
                    "Added_Block": block_name,
                    "Cols": ",".join(cols),
                    "R2": float(model.rsquared),
                    "Delta_R2": float(model.rsquared - prev_r2),
                    "AIC": float(model.aic),
                    "Delta_AIC": float(model.aic - prev_aic) if not np.isnan(prev_aic) else np.nan,
                }
            )
            prev_r2 = float(model.rsquared)
            prev_aic = float(model.aic)

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "proximity_block_increment.csv"), index=False)


def save_variance_partition(df: pd.DataFrame) -> None:
    geo_cols = ["Log_Dist_Geo", "Dist_Hofstede", "Log_Trade"]
    rel_cols = ["Lang_Match", "Log_LLS", "Log_SCI"]
    full_cols = geo_cols + rel_cols + ["Colonial_Tie", "Religion_Match", "Immigrant_Share"]

    geo = fit_ols(df, geo_cols)
    rel = fit_ols(df, rel_cols)
    both = fit_ols(df, geo_cols + rel_cols)
    full = fit_ols(df, full_cols)

    shared = float(geo.rsquared + rel.rsquared - both.rsquared)
    out = pd.DataFrame(
        [
            {
                "R2_geo_only": float(geo.rsquared),
                "R2_rel_only": float(rel.rsquared),
                "R2_geo_rel": float(both.rsquared),
                "R2_full": float(full.rsquared),
                "Approx_Shared_Geo_Rel": shared,
                "Approx_Unique_Geo": float(both.rsquared - rel.rsquared),
                "Approx_Unique_Rel": float(both.rsquared - geo.rsquared),
            }
        ]
    )
    out.to_csv(os.path.join(OUT_DIR, "proximity_variance_partition.csv"), index=False)


def write_report(df: pd.DataFrame) -> None:
    nested = pd.read_csv(os.path.join(OUT_DIR, "proximity_nested_same_sample_fit.csv"))
    resid = pd.read_csv(os.path.join(OUT_DIR, "proximity_residualized_checks.csv"))
    block = pd.read_csv(os.path.join(OUT_DIR, "proximity_block_increment.csv"))
    partition = pd.read_csv(os.path.join(OUT_DIR, "proximity_variance_partition.csv"))

    report = os.path.join(OUT_DIR, "proximity_report.md")
    with open(report, "w") as f:
        f.write("# Proximity Decomposition\n\n")
        f.write(f"Full-case dyads: {len(df)}\n\n")
        f.write("## Nested Same-Sample Models\n")
        f.write(nested.to_string(index=False))
        f.write("\n\n## Residualized Checks\n")
        f.write(resid.to_string(index=False))
        f.write("\n\n## Block Increment\n")
        f.write(block.to_string(index=False))
        f.write("\n\n## Variance Partition\n")
        f.write(partition.to_string(index=False))
        f.write("\n")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    df = make_full_case(load_merged())
    log(f"Using full-case dyads: {len(df)}")

    save_predictor_correlations(df)
    save_outcome_correlations(df)
    save_nested_models(df)
    save_residualized_checks(df)
    save_block_increment(df)
    save_variance_partition(df)
    write_report(df)

    log(f"Saved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
