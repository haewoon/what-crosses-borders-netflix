import os
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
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
    df["Immigrant_Share"] = pd.to_numeric(df["Immigrant_Share"], errors="coerce")
    df["Immigrant_Share"] = df["Immigrant_Share"].fillna(df["Immigrant_Share"].median())

    df_trade["Origin_ISO2"] = df_trade["iso3_o"].map(to_iso2)
    df_trade["Target_ISO2"] = df_trade["iso3_d"].map(to_iso2)
    df_trade = df_trade.dropna(subset=["Origin_ISO2", "Target_ISO2"]).copy()
    df_trade = df_trade.rename(columns={"Origin_ISO2": "Origin", "Target_ISO2": "Target", "tradeflow_baci": "Trade_Volume"})
    df_trade = df_trade.groupby(["Origin", "Target"], as_index=False)["Trade_Volume"].sum()
    df = pd.merge(df, df_trade, on=["Origin", "Target"], how="left")
    df["Trade_Volume"] = df["Trade_Volume"].fillna(0)
    df["Log_Trade"] = np.log1p(df["Trade_Volume"])

    for c in ["Log_SCI", "Log_LLS_Max"]:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["LLS_missing"] = df["Log_LLS_Max"].isna().astype(int)
    df["Log_LLS_Max_imp"] = df["Log_LLS_Max"].fillna(df["Log_LLS_Max"].median())
    df["Log_SCI"] = df["Log_SCI"].fillna(df["Log_SCI"].median())
    return df


def ols_stats(df, cols):
    X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(df[cols].mean()).fillna(0.0)
    Xc = sm.add_constant(X)
    y = df["Export_Success_Rate"]
    model = sm.OLS(y, Xc).fit(cov_type="cluster", cov_kwds={"groups": df["Origin"]})
    return model


def same_sample_check(df):
    base = ["Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Colonial_Tie", "Religion_Match", "Immigrant_Share", "Log_Trade"]
    lls_non_missing = df[df["Log_LLS_Max"].notna()].copy()

    specs = {
        "Base_on_LLS_sample": base,
        "Plus_SCI_on_LLS_sample": base + ["Log_SCI"],
        "Plus_LLS_on_LLS_sample": base + ["Log_LLS_Max"],
        "Plus_SCI_LLS_on_LLS_sample": base + ["Log_SCI", "Log_LLS_Max"],
    }
    rows = []
    for name, cols in specs.items():
        m = ols_stats(lls_non_missing, cols)
        rows.append({"Spec": name, "N": len(lls_non_missing), "OLS_R2": m.rsquared, "OLS_AIC": m.aic})
    return pd.DataFrame(rows)


def missing_dummy_check(df):
    base = ["Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Colonial_Tie", "Religion_Match", "Immigrant_Share", "Log_Trade", "Log_SCI"]
    cols = base + ["Log_LLS_Max_imp", "LLS_missing"]
    m = ols_stats(df, cols)
    out = pd.DataFrame(
        [
            {
                "Coef_Log_LLS_Max_imp": m.params.get("Log_LLS_Max_imp", np.nan),
                "p_Log_LLS_Max_imp": m.pvalues.get("Log_LLS_Max_imp", np.nan),
                "Coef_LLS_missing": m.params.get("LLS_missing", np.nan),
                "p_LLS_missing": m.pvalues.get("LLS_missing", np.nan),
                "OLS_R2": m.rsquared,
                "OLS_AIC": m.aic,
                "N": int(m.nobs),
            }
        ]
    )
    return out


def cv_check(df):
    y = df["Export_Success_Rate"].values
    base = ["Log_Dist_Geo", "Dist_Hofstede", "Lang_Match", "Colonial_Tie", "Religion_Match", "Immigrant_Share", "Log_Trade"]
    specs = {
        "M1_SCI": base + ["Log_SCI"],
        "M2_LLS_imp": base + ["Log_LLS_Max_imp"],
        "M3_SCI_LLS_imp": base + ["Log_SCI", "Log_LLS_Max_imp"],
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, cols in specs.items():
        X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(df[cols].mean()).fillna(0.0).values
        r2s, rmses = [], []
        for tr, te in kf.split(X):
            model = RandomForestRegressor(n_estimators=300, random_state=42)
            model.fit(X[tr], y[tr])
            pred = model.predict(X[te])
            r2s.append(r2_score(y[te], pred))
            rmses.append(np.sqrt(mean_squared_error(y[te], pred)))
        rows.append(
            {
                "Spec": name,
                "CV_R2_mean": float(np.mean(r2s)),
                "CV_R2_std": float(np.std(r2s)),
                "CV_RMSE_mean": float(np.mean(rmses)),
                "CV_RMSE_std": float(np.std(rmses)),
            }
        )
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_merged()
    log(f"Merged rows: {len(df)}")

    same = same_sample_check(df)
    miss = missing_dummy_check(df)
    cv = cv_check(df)

    same_path = os.path.join(OUT_DIR, "lls_same_sample_check.csv")
    miss_path = os.path.join(OUT_DIR, "lls_missing_dummy_check.csv")
    cv_path = os.path.join(OUT_DIR, "lls_cv_check.csv")
    same.to_csv(same_path, index=False)
    miss.to_csv(miss_path, index=False)
    cv.to_csv(cv_path, index=False)

    report = os.path.join(OUT_DIR, "lls_additional_validation_report.md")
    with open(report, "w") as f:
        f.write("# Additional LLS Validations\n\n")
        f.write("## Same Sample Check (LLS-observed subset)\n")
        f.write(same.to_string(index=False))
        f.write("\n\n## Missing Dummy Check\n")
        f.write(miss.to_string(index=False))
        f.write("\n\n## 5-Fold CV Check (Random Forest)\n")
        f.write(cv.to_string(index=False))
        f.write("\n")

    log(f"Saved: {same_path}")
    log(f"Saved: {miss_path}")
    log(f"Saved: {cv_path}")
    log(f"Saved: {report}")


if __name__ == "__main__":
    main()
