import pandas as pd
import numpy as np
import os
import sys
import json
import pycountry
from math import radians, cos, sin, asin, sqrt

# Config
INPUT_DATA = "data/processed/netflix_top10_with_countries.csv"
INPUT_CLUSTERS = "results/country_cluster_assignments.csv"
OUTPUT_FILE = "results/gravity_features.csv"
SCI_FEATURE_FILE = "results/social_connectedness_pairs.csv"
LLS_FEATURE_FILE = "results/language_lexicon_pairs.csv"
TRADE_PANEL_FILE = "results/trade_gravity_data_2020.csv"
RELIGION_PANEL_FILE = "results/official_religion_majority_2020.csv"
COUNTRIES_FILE = "data/external/countries_rest.json"
HOFSTEDE_FILE = "data/external/hofstede_official_2015.csv"
BROADER_PANEL_FILE = "data/cache/broader_panel.pkl"
MIN_ORIGIN_TITLES = 10  # D_main cutoff, as in run_dmain_ladder_mediation.py

def log(msg):
    print(msg)
    sys.stdout.flush()

def haversine(coord1, coord2):
    """Calculate distance in km between two lat/lon tuples."""
    lat1, lon1 = coord1
    lat2, lon2 = coord2
    R = 6371  # Earth radius in km
    
    phi1, phi2 = radians(lat1), radians(lat2)
    dphi = radians(lat2 - lat1)
    dlambda = radians(lon2 - lon1)
    
    a = sin(dphi/2)**2 + cos(phi1)*cos(phi2)*sin(dlambda/2)**2
    c = 2 * asin(sqrt(a))
    return R * c

def require(path, what):
    """Stop before writing the output when an input is missing, so a partial rebuild cannot overwrite it."""
    if not os.path.exists(path):
        sys.exit(f"{path} not found ({what}); see README.md, 'Dyadic and access inputs'.")


def iso3_to_iso2(iso3_code):
    try:
        country = pycountry.countries.get(alpha_3=str(iso3_code).upper())
        return country.alpha_2 if country else None
    except Exception:
        return None


def load_country_coordinates():
    require(COUNTRIES_FILE, "REST Countries coordinates")
    with open(COUNTRIES_FILE, "r") as f:
        countries = json.load(f)

    coords = {}
    for rec in countries:
        iso2 = str(rec.get("cca2", "")).upper()
        latlng = rec.get("latlng")
        if iso2 and isinstance(latlng, list) and len(latlng) == 2:
            coords[iso2] = (float(latlng[0]), float(latlng[1]))
    return coords


def load_cepii_colonial_ties():
    require(TRADE_PANEL_FILE, "CEPII Gravity panel")
    tdf = pd.read_csv(TRADE_PANEL_FILE, usecols=["iso3_o", "iso3_d", "col45"])

    tdf["Origin"] = tdf["iso3_o"].map(iso3_to_iso2)
    tdf["Target"] = tdf["iso3_d"].map(iso3_to_iso2)
    tdf = tdf.dropna(subset=["Origin", "Target"]).copy()
    tdf["col45"] = pd.to_numeric(tdf["col45"], errors="coerce").fillna(0)
    tdf["Colonial_Tie"] = (tdf["col45"] > 0).astype(int)
    tdf = tdf.groupby(["Origin", "Target"], as_index=False)["Colonial_Tie"].max()
    return {(r["Origin"], r["Target"]): int(r["Colonial_Tie"]) for _, r in tdf.iterrows()}


def load_hofstede_scores():
    require(HOFSTEDE_FILE, "Hofstede 2015 scores")

    score_cols = ["pdi", "idv", "mas", "uai", "ltowvs", "ivr"]
    df = pd.read_csv(HOFSTEDE_FILE, sep=";").replace("#NULL!", np.nan)
    for col in score_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    code_map = {
        "ARG": "AR", "AUL": "AU", "AUT": "AT", "BAN": "BD", "BEL": "BE", "BUL": "BG",
        "BRA": "BR", "CAN": "CA", "SWI": "CH", "CHL": "CL", "COL": "CO", "CYR": "CY",
        "COS": "CR", "CZE": "CZ", "GER": "DE", "DEN": "DK", "DOM": "DO", "ECA": "EC",
        "EST": "EE", "EGY": "EG", "SPA": "ES", "FIN": "FI", "FRA": "FR", "GBR": "GB",
        "GRE": "GR", "GUA": "GT", "HOK": "HK", "HON": "HN", "CRO": "HR", "HUN": "HU",
        "IDO": "ID", "IRE": "IE", "ISR": "IL", "IND": "IN", "ICE": "IS", "ITA": "IT",
        "JAM": "JM", "JOR": "JO", "JPN": "JP", "KEN": "KE", "KOR": "KR", "KUW": "KW",
        "LEB": "LB", "SRI": "LK", "LIT": "LT", "LUX": "LU", "LAT": "LV", "MOR": "MA",
        "MEX": "MX", "MAL": "MY", "NIG": "NG", "NCA": "NI", "NET": "NL", "NOR": "NO",
        "NZL": "NZ", "OMA": "OM", "PAN": "PA", "PER": "PE", "PHI": "PH", "PAK": "PK",
        "POL": "PL", "POR": "PT", "PAR": "PY", "ROM": "RO", "SER": "RS", "RUS": "RU",
        "SAU": "SA", "SWE": "SE", "SIN": "SG", "SLV": "SI", "SLK": "SK", "SAL": "SV",
        "THA": "TH", "TUR": "TR", "TRI": "TT", "TAI": "TW", "UKR": "UA", "USA": "US",
        "URU": "UY", "VEN": "VE", "VIE": "VN", "SAF": "ZA", "UAE": "AE", "BAH": "BH",
        "MUS": "MU", "MDV": "MV",
    }
    df["iso2"] = df["ctr"].map(code_map)
    base = df[df["iso2"].notna()][["iso2"] + score_cols].drop_duplicates("iso2").copy()
    score_map = {r["iso2"]: [float(r[c]) if pd.notna(r[c]) else np.nan for c in score_cols] for _, r in base.iterrows()}

    # Conservative proxies only where the external source itself encodes an obvious aggregate or administrative parent.
    if "FR" in score_map:
        for iso2 in ["GP", "MQ", "NC", "RE"]:
            score_map.setdefault(iso2, score_map["FR"])
    if "ARA" in set(df["ctr"]):
        arab = [float(x) if pd.notna(x) else np.nan for x in df.loc[df["ctr"] == "ARA", score_cols].iloc[0].tolist()]
        for iso2 in ["AE", "BH", "KW", "LB", "OM", "QA"]:
            score_map.setdefault(iso2, arab)
    if "AFE" in set(df["ctr"]):
        afe = [float(x) if pd.notna(x) else np.nan for x in df.loc[df["ctr"] == "AFE", score_cols].iloc[0].tolist()]
        score_map.setdefault("KE", afe)
    if "AFW" in set(df["ctr"]):
        afw = [float(x) if pd.notna(x) else np.nan for x in df.loc[df["ctr"] == "AFW", score_cols].iloc[0].tolist()]
        score_map.setdefault("NG", afw)
    return score_map


def scaled_partial_hofstede_distance(origin_scores, target_scores):
    if len(origin_scores) == 0 or len(target_scores) == 0:
        return np.nan
    o = np.asarray(origin_scores, dtype=float)
    t = np.asarray(target_scores, dtype=float)
    mask = np.isfinite(o) & np.isfinite(t)
    k = int(mask.sum())
    if k < 2:
        return np.nan
    return float(np.linalg.norm(o[mask] - t[mask]) * np.sqrt(len(o) / k))


def load_cepii_lang_match():
    require(TRADE_PANEL_FILE, "CEPII Gravity panel")
    tdf = pd.read_csv(TRADE_PANEL_FILE, usecols=["iso3_o", "iso3_d", "comlang_off"])

    tdf["Origin"] = tdf["iso3_o"].map(iso3_to_iso2)
    tdf["Target"] = tdf["iso3_d"].map(iso3_to_iso2)
    tdf = tdf.dropna(subset=["Origin", "Target"]).copy()
    tdf["comlang_off"] = pd.to_numeric(tdf["comlang_off"], errors="coerce").fillna(0)
    tdf["Lang_Match"] = (tdf["comlang_off"] > 0).astype(int)
    tdf = tdf.groupby(["Origin", "Target"], as_index=False)["Lang_Match"].max()
    return {(r["Origin"], r["Target"]): int(r["Lang_Match"]) for _, r in tdf.iterrows()}


def load_religion_map():
    require(RELIGION_PANEL_FILE, "official religion panel")
    rdf = pd.read_csv(RELIGION_PANEL_FILE)
    rdf["Country_ISO2"] = rdf["Country_ISO2"].astype(str).str.upper()
    out = (
        rdf[["Country_ISO2", "Religion_Group"]]
        .dropna()
        .drop_duplicates(subset=["Country_ISO2"], keep="first")
        .set_index("Country_ISO2")["Religion_Group"]
        .to_dict()
    )
    log(f"Loaded official religion panel: {RELIGION_PANEL_FILE} ({len(out)} rows)")
    return out

def compute_features():
    log("Loading data...")
    df = pd.read_csv(INPUT_DATA)
    clusters_df = pd.read_csv(INPUT_CLUSTERS)

    # Name to ISO map
    name_to_iso = df[['country_name', 'country_iso2']].drop_duplicates().set_index('country_name')['country_iso2'].to_dict()
    
    # Cluster Map
    iso_to_cluster = {}
    for _, row in clusters_df.iterrows():
        iso = name_to_iso.get(row['Country'])
        if iso:
            iso_to_cluster[iso] = row['Cluster']

    # --- Generate Pairs ---
    # Origin Countries: the D_main origins (>= 10 resolved titles in the title-level panel), so the
    # dyadic block covers the whole main panel. Build data/cache/broader_panel.pkl first.
    panel = pd.read_pickle(BROADER_PANEL_FILE)
    title_counts = panel.groupby('origin')['cache_key'].nunique()
    major_origins = sorted(title_counts[title_counts >= MIN_ORIGIN_TITLES].index)
    log(f"D_main origins from {BROADER_PANEL_FILE}: {len(major_origins)}")

    # Filter to valid ISOs
    country_coords = load_country_coordinates()
    hofstede_scores = load_hofstede_scores()
    colonial_ties = load_cepii_colonial_ties()
    valid_origins = [o for o in major_origins if o in country_coords]
    if len(valid_origins) != len(major_origins):
        sys.exit(f"D_main origins without coordinates: {sorted(set(major_origins) - set(valid_origins))}")
    valid_targets = [t for t in df['country_iso2'].unique() if t in country_coords]
    
    pair_data = []
    lang_match_map = load_cepii_lang_match()
    religion_map = load_religion_map()
    log(f"Loaded CEPII language-panel pairs: {len(lang_match_map)} from {TRADE_PANEL_FILE}")

    # SCI pairs (prepared by src/data/prepare_social_connectedness.py)
    sci_map = {}
    require(SCI_FEATURE_FILE, "Social Connectedness pairs")
    sci_df = pd.read_csv(SCI_FEATURE_FILE)
    for _, r in sci_df.iterrows():
        key = (str(r["Origin"]).upper(), str(r["Target"]).upper())
        sci_map[key] = {
            "SCI_Raw": float(r["SCI_Raw"]) if pd.notna(r["SCI_Raw"]) else np.nan,
            "Log_SCI": float(r["Log_SCI"]) if pd.notna(r["Log_SCI"]) else np.nan,
        }
    log(f"Loaded SCI pairs: {len(sci_map)} from {SCI_FEATURE_FILE}")

    # LLS pairs (prepared by src/data/prepare_language_lexicon_pairs.py)
    lls_map = {}
    require(LLS_FEATURE_FILE, "LexSim language pairs")
    lls_df = pd.read_csv(LLS_FEATURE_FILE)
    for _, r in lls_df.iterrows():
        key = (str(r["Origin"]).upper(), str(r["Target"]).upper())
        lls_map[key] = {
            "LLS_Max": float(r["LLS_Max"]) if pd.notna(r["LLS_Max"]) else np.nan,
            "LLS_Mean": float(r["LLS_Mean"]) if pd.notna(r["LLS_Mean"]) else np.nan,
            "Log_LLS_Max": float(r["Log_LLS_Max"]) if pd.notna(r["Log_LLS_Max"]) else np.nan,
            "Log_LLS_Mean": float(r["Log_LLS_Mean"]) if pd.notna(r["Log_LLS_Mean"]) else np.nan,
        }
    log(f"Loaded LLS pairs: {len(lls_map)} from {LLS_FEATURE_FILE}")
    
    log(f"Generating features for {len(valid_origins)} Origins x {len(valid_targets)} Targets...")
    
    for origin in valid_origins:
        for target in valid_targets:
            if origin == target: continue
            
            # Geo Distance
            dist_km = haversine(country_coords[origin], country_coords[target])
            log_dist = np.log(dist_km + 1)
            
            # Cultural Distance (Hofstede) using official country rows plus conservative aggregates.
            h_dist = scaled_partial_hofstede_distance(
                hofstede_scores.get(origin, []),
                hofstede_scores.get(target, []),
            )
                
            # Cluster Match
            c1 = iso_to_cluster.get(origin)
            c2 = iso_to_cluster.get(target)
            cluster_match = 1 if (c1 and c2 and c1 == c2) else 0
            
            # Lang Match from CEPII official common-language indicator (comlang_off)
            lang_match = int(lang_match_map.get((origin, target), 0))
            
            # Colonial/History
            hist_tie = int(colonial_ties.get((origin, target), 0))
            
            # Religion Match
            r1 = religion_map.get(origin, 'A')
            r2 = religion_map.get(target, 'B')
            rel_match = 1 if r1 == r2 and r1 != 'None' else 0
            
            sci_vals = sci_map.get((origin, target), {"SCI_Raw": np.nan, "Log_SCI": np.nan})
            lls_vals = lls_map.get(
                (origin, target),
                {"LLS_Max": np.nan, "LLS_Mean": np.nan, "Log_LLS_Max": np.nan, "Log_LLS_Mean": np.nan},
            )

            pair_data.append({
                'Origin': origin,
                'Target': target,
                'Dist_Geo': dist_km,
                'Log_Dist_Geo': log_dist,
                'Dist_Hofstede': h_dist,
                'Cluster_Match': cluster_match,
                'Lang_Match': lang_match,
                'Colonial_Tie': hist_tie,
                'Religion_Match': rel_match,
                'SCI_Raw': sci_vals["SCI_Raw"],
                'Log_SCI': sci_vals["Log_SCI"],
                'LLS_Max': lls_vals["LLS_Max"],
                'LLS_Mean': lls_vals["LLS_Mean"],
                'Log_LLS_Max': lls_vals["Log_LLS_Max"],
                'Log_LLS_Mean': lls_vals["Log_LLS_Mean"],
            })
            
    # Save
    out_df = pd.DataFrame(pair_data)
    out_df.to_csv(OUTPUT_FILE, index=False)
    log(f"Saved {len(out_df)} pairs to {OUTPUT_FILE}")
    print(out_df.head())
    if "Log_SCI" in out_df.columns:
        cov = out_df["Log_SCI"].notna().mean() * 100
        log(f"SCI coverage over directed pairs: {cov:.1f}%")
    if "Log_LLS_Max" in out_df.columns:
        cov = out_df["Log_LLS_Max"].notna().mean() * 100
        log(f"LLS coverage over directed pairs: {cov:.1f}%")

if __name__ == "__main__":
    compute_features()
