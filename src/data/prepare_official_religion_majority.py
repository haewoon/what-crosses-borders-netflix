import argparse
import os
import sys
import requests
import pandas as pd
import pycountry


SOURCE_URL = "https://ourworldindata.org/grapher/most-common-religion.csv"
DEFAULT_YEAR = 2020
DEFAULT_OUTPUT = "results/official_religion_majority_2020.csv"


def log(msg: str) -> None:
    print(msg)
    sys.stdout.flush()


def normalize_religion(x: str) -> str:
    s = str(x).strip()
    mapping = {
        "Muslims": "Muslim",
        "Christians": "Christian",
        "Hindus": "Hindu",
        "Buddhists": "Buddhist",
        "Folk Religions": "Folk",
        "Jews": "Jewish",
        "Religiously Unaffiliated": "Unaffiliated",
        "Other Religions": "Other",
    }
    return mapping.get(s, s)


def fetch_df() -> pd.DataFrame:
    r = requests.get(SOURCE_URL, timeout=30)
    r.raise_for_status()
    from io import StringIO
    return pd.read_csv(StringIO(r.text))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    log(f"Fetching majority-religion panel from OWID: {SOURCE_URL}")
    df = fetch_df()

    # Keep country-level rows for selected year only (drop OWID/PEW aggregates).
    df = df[df["Year"] == args.year].copy()
    df = df[df["Code"].astype(str).str.fullmatch(r"[A-Z]{3}", na=False)].copy()

    valid_iso3 = {c.alpha_3 for c in pycountry.countries}
    df = df[df["Code"].isin(valid_iso3)].copy()

    def iso3_to_iso2(x):
        c = pycountry.countries.get(alpha_3=str(x))
        return c.alpha_2 if c else None

    df["Country_ISO2"] = df["Code"].map(iso3_to_iso2)
    df = df.dropna(subset=["Country_ISO2"]).copy()
    df["Religion_Group"] = df["Most popular religion in a country"].map(normalize_religion)
    df["Source"] = "OWID (Pew Research Center based)"
    df["Year"] = int(args.year)
    out = df[["Country_ISO2", "Religion_Group", "Year", "Source"]].drop_duplicates(subset=["Country_ISO2"], keep="first")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out.to_csv(args.output, index=False)
    log(f"Saved {len(out)} rows to {args.output}")
    log(out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
