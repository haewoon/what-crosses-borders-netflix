import argparse
import json
import os
import sys
from itertools import product
from typing import Optional

import numpy as np
import pandas as pd
import pycountry


INPUT_LEXICON = "data/external/similarities_1.0.tsv"
COUNTRIES_FILE = "data/external/countries_rest.json"
RAW_COUNTRY_FILE = "data/processed/netflix_top10_with_countries.csv"
OUTPUT_FILE = "results/language_lexicon_pairs.csv"

# Manual overrides preserve a few analysis choices where country-level defaults are too coarse.
COUNTRY_LANG_OVERRIDES = {
    'US': ['en'], 'GB': ['en'], 'CA': ['en', 'fr'], 'AU': ['en'], 'NZ': ['en'], 'IE': ['en'],
    'ES': ['es'], 'MX': ['es'], 'AR': ['es'], 'CO': ['es'], 'CL': ['es'], 'PE': ['es'], 'VE': ['es'],
    'BR': ['pt'], 'PT': ['pt'],
    'FR': ['fr'], 'BE': ['fr', 'nl'], 'CH': ['de', 'fr', 'it'],
    'DE': ['de'], 'AT': ['de'],
    'KR': ['ko'], 'JP': ['ja'], 'CN': ['zh'], 'TW': ['zh'], 'HK': ['zh'], 'SG': ['zh', 'en', 'ms'],
    'IN': ['hi', 'en'], 'PK': ['ur', 'en'],
    'TR': ['tr'], 'ID': ['id'], 'MY': ['ms'],
    'RU': ['ru'], 'UA': ['uk', 'ru'],
    'SA': ['ar'], 'EG': ['ar'], 'AE': ['ar'],
    'IT': ['it'], 'NL': ['nl'], 'SE': ['sv'], 'NO': ['no'], 'DK': ['da'], 'FI': ['fi'], 'PL': ['pl'],
}


def log(msg: str) -> None:
    print(msg)
    sys.stdout.flush()


def normalize_language_code(code: str) -> Optional[str]:
    # Manual aliases for this lexicon dataset.
    aliases = {
        "ar": "arb",
        "ara": "arb",
        "zh": "zho",
        "zho": "zho",
        "ms": "msa",
        "msa": "msa",
        "id": "ind",
        "ind": "ind",
        "no": "nob",
        "nob": "nob",
    }
    code = str(code).strip().lower()
    if code in aliases:
        return aliases[code]
    if len(code) == 3:
        return code
    try:
        obj = pycountry.languages.get(alpha_2=code)
        if obj and hasattr(obj, "alpha_3"):
            return obj.alpha_3
    except Exception:
        return None
    return None


def build_country_language_map(countries_path: str, raw_country_path: str):
    with open(countries_path, "r") as f:
        countries = json.load(f)

    raw = pd.read_csv(raw_country_path, usecols=["country_iso2"])
    keep = sorted(raw["country_iso2"].dropna().astype(str).str.upper().unique())
    by_iso2 = {rec.get("cca2"): rec for rec in countries if rec.get("cca2")}

    out = {}
    for iso2 in keep:
        langs = COUNTRY_LANG_OVERRIDES.get(iso2)
        if langs is None:
            rec = by_iso2.get(iso2, {})
            langs = list((rec.get("languages") or {}).keys())
        mapped = {normalize_language_code(x) for x in langs}
        mapped = {x for x in mapped if x is not None}
        out[iso2] = mapped
    return out


def load_lexicon(path: str):
    df = pd.read_csv(path, sep="\t")
    df["Similarity"] = pd.to_numeric(df["Similarity"], errors="coerce")
    df = df.dropna(subset=["ISO_1", "ISO_2", "Similarity"])

    # Use max similarity if duplicates exist.
    pair_sim = {}
    for _, r in df.iterrows():
        a = str(r["ISO_1"]).strip().lower()
        b = str(r["ISO_2"]).strip().lower()
        if not a or not b:
            continue
        s = float(r["Similarity"])
        pair_sim[(a, b)] = max(s, pair_sim.get((a, b), -np.inf))
        pair_sim[(b, a)] = max(s, pair_sim.get((b, a), -np.inf))
    return pair_sim


def aggregate_country_pair_similarity(pair_sim: dict, c_lang3: dict):
    countries = sorted(c_lang3.keys())
    rows = []
    for o in countries:
        for t in countries:
            if o == t:
                continue
            sims = []
            for lo, lt in product(c_lang3[o], c_lang3[t]):
                s = pair_sim.get((lo, lt))
                if s is not None:
                    sims.append(s)
            if sims:
                lls_max = float(np.max(sims))
                lls_mean = float(np.mean(sims))
            else:
                lls_max = np.nan
                lls_mean = np.nan
            rows.append(
                {
                    "Origin": o,
                    "Target": t,
                    "LLS_Max": lls_max,
                    "LLS_Mean": lls_mean,
                }
            )
    out = pd.DataFrame(rows)
    out["LLS_Max"] = out["LLS_Max"].clip(lower=1e-9)
    out["LLS_Mean"] = out["LLS_Mean"].clip(lower=1e-9)
    out["Log_LLS_Max"] = np.log1p(out["LLS_Max"])
    out["Log_LLS_Mean"] = np.log1p(out["LLS_Mean"])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=INPUT_LEXICON)
    parser.add_argument("--countries", default=COUNTRIES_FILE)
    parser.add_argument("--raw-country-file", default=RAW_COUNTRY_FILE)
    parser.add_argument("--output", default=OUTPUT_FILE)
    args = parser.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"LLS input not found: {args.input}")
    if not os.path.exists(args.countries):
        raise FileNotFoundError(f"Country metadata not found: {args.countries}")
    if not os.path.exists(args.raw_country_file):
        raise FileNotFoundError(f"Raw country file not found: {args.raw_country_file}")

    log(f"Loading lexicon similarity table: {args.input}")
    pair_sim = load_lexicon(args.input)
    log(f"Loaded language-pair similarities: {len(pair_sim)} directional entries")
    c_lang3 = build_country_language_map(args.countries, args.raw_country_file)
    covered = sum(1 for langs in c_lang3.values() if langs)
    log(f"Constructed country-language map for {len(c_lang3)} countries ({covered} with >=1 mapped language)")

    out = aggregate_country_pair_similarity(pair_sim, c_lang3)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out.to_csv(args.output, index=False)
    cov = out["LLS_Max"].notna().mean() * 100
    log(f"Saved country-pair LLS file: {args.output} ({len(out)} rows, coverage {cov:.1f}%)")
    log(out.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
