import argparse
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd
import pycountry


DEFAULT_INPUT = "data/external/social_connectedness_index.csv"
DEFAULT_OUTPUT = "results/social_connectedness_pairs.csv"


def log(msg: str) -> None:
    print(msg)
    sys.stdout.flush()


def to_iso2(code: Optional[str]) -> Optional[str]:
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return None
    code = str(code).strip().upper()
    if not code:
        return None
    if len(code) == 2 and code.isalpha():
        return code
    if len(code) == 3 and code.isalpha():
        try:
            c = pycountry.countries.get(alpha_3=code)
            return c.alpha_2 if c else None
        except Exception:
            return None
    return None


def pick_col(df: pd.DataFrame, candidates: list[str], role: str) -> str:
    cols_l = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_l:
            return cols_l[cand.lower()]
    raise ValueError(f"Could not detect {role} column. Available columns: {list(df.columns)}")


def detect_columns(df: pd.DataFrame) -> tuple[str, str, str]:
    origin_candidates = [
        "user_loc", "user_location", "user_country", "origin", "src", "source",
        "country1", "country_a", "iso2_o", "iso3_o", "from", "i"
    ]
    target_candidates = [
        "fr_loc", "friend_loc", "friend_country", "target", "dst", "destination",
        "country2", "country_b", "iso2_d", "iso3_d", "to", "j"
    ]
    sci_candidates = [
        "scaled_sci", "sci", "social_connectedness", "social_connectedness_index",
        "score", "weight", "value"
    ]
    origin_col = pick_col(df, origin_candidates, "origin")
    target_col = pick_col(df, target_candidates, "target")
    sci_col = pick_col(df, sci_candidates, "SCI")
    return origin_col, target_col, sci_col


def prepare_sci(input_path: str, output_path: str) -> None:
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"SCI input not found: {input_path}")

    log(f"Loading SCI raw file: {input_path}")
    df = pd.read_csv(input_path)
    origin_col, target_col, sci_col = detect_columns(df)
    log(f"Detected columns -> origin: {origin_col}, target: {target_col}, sci: {sci_col}")

    out = pd.DataFrame({
        "Origin": df[origin_col].map(to_iso2),
        "Target": df[target_col].map(to_iso2),
        "SCI_Raw": pd.to_numeric(df[sci_col], errors="coerce"),
    })
    out = out.dropna(subset=["Origin", "Target", "SCI_Raw"])
    out = out[(out["Origin"] != out["Target"]) & (out["SCI_Raw"] > 0)]

    # Keep directional pairs if present; otherwise this is harmless for symmetric data.
    out = out.groupby(["Origin", "Target"], as_index=False)["SCI_Raw"].mean()
    out["Log_SCI"] = np.log1p(out["SCI_Raw"])

    # Fill reverse direction if missing (SCI is typically symmetric).
    rev = out.rename(columns={"Origin": "Target", "Target": "Origin"})
    merged = pd.merge(
        rev[["Origin", "Target", "SCI_Raw", "Log_SCI"]],
        out[["Origin", "Target"]],
        on=["Origin", "Target"],
        how="left",
        indicator=True,
    )
    rev_missing = merged[merged["_merge"] == "left_only"].drop(columns=["_merge"])
    if not rev_missing.empty:
        out = pd.concat([out, rev_missing], ignore_index=True)

    out = out.sort_values(["Origin", "Target"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out.to_csv(output_path, index=False)
    log(f"Saved cleaned SCI pairs: {output_path} ({len(out)} rows)")
    log(out.head(5).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Raw SCI CSV path")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Cleaned pair-level SCI output CSV")
    args = parser.parse_args()
    prepare_sci(args.input, args.output)


if __name__ == "__main__":
    main()
