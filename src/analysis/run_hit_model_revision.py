#!/usr/bin/env python3
"""
Netflix hit-model pipeline.

This script runs the main model checks:

1. Model-ladder decomposition from intercept-only to two-sided FE baselines.
2. Grouped-by-title cross-validation as the main predictive evaluation.
3. Content-control robustness using TMDB genres, Film/TV type, and title age.
4. Time-blocked debut-cohort sensitivity for temporal generalization.
5. Dyad-collapsed grouped-binomial robustness to address pseudo-replication.
6. Global-first-observed debut-window robustness with burn-in.
7. Optional Netflix-originals proxy sensitivity for appendix reporting.

Outputs:
  results/revision_hit_model/
    - main_block_summary.csv
    - main_block_coefficients.csv
    - main_block_fold_aucs.csv
    - main_block_delta_summary.csv
    - main_block_calibration.csv
    - content_control_summary.csv
    - content_control_coefficients.csv
    - content_control_fold_aucs.csv
    - content_control_delta_summary.csv
    - content_control_calibration.csv
    - content_metadata_coverage.csv
    - content_genre_columns.csv
    - grouped_title_fold_summary.csv
    - time_block_fold_summary.csv
    - time_block_summary.csv
    - time_block_fold_aucs.csv
    - time_block_calibration.csv
    - dyad_collapsed_summary.csv
    - dyad_collapsed_coefficients.csv
    - debut_window_summary.csv
    - debut_window_coefficients.csv
    - debut_window_calibration.csv
    - originals_proxy_summary.csv
    - originals_proxy_coefficients.csv
    - originals_proxy_coverage.csv
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pycountry
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


OUT_DIR = Path("results/revision_hit_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_PATH = Path("data/cache/tmdb_cache.json")
METADATA_PATH = Path("data/processed/tmdb_full_metadata.jsonl")
# The content block built from the TMDB snapshot, frozen by _phase1_build_rich_content.py. Used when the raw TMDB
# metadata (not redistributable) is absent, so a checkout without it reproduces the paper's content block exactly.
RICH_CONTENT_PATH = Path("data/cache/phase1_rich_content.csv")
RICH_CONTENT_COLS_PATH = Path("data/cache/phase1_rich_content_cols.txt")
# Frozen Netflix-originals proxy membership. Written whenever TMDB metadata is present and read
# when it is absent, so the appendix sensitivity can be rerun without the raw TMDB records.
ORIGINALS_FROZEN_PATH = Path("data/cache/originals_proxy_keys.json")

FEATURE_COLS = [
    "Log_Dist_Geo",
    "Dist_Hofstede",
    "Lang_Match",
    "Log_LLS_Max",
    "Log_SCI",
    "Log_Trade",
    "Colonial_Tie",
    "Religion_Match",
]

DYAD_BLOCK_DEFS = OrderedDict(
    [
        ("geography", ["Log_Dist_Geo", "Dist_Hofstede"]),
        ("communication_social", ["Lang_Match", "Log_LLS_Max", "Log_SCI"]),
        ("economic_historical", ["Log_Trade", "Colonial_Tie", "Religion_Match"]),
    ]
)


def make_model_spec(
    numeric_cols: list[str],
    *,
    include_origin_fe: bool,
    include_consumer_fe: bool,
) -> dict[str, object]:
    return {
        "numeric_cols": list(numeric_cols),
        "include_origin_fe": bool(include_origin_fe),
        "include_consumer_fe": bool(include_consumer_fe),
    }


MODEL_SPECS = OrderedDict(
    [
        ("intercept_only", make_model_spec([], include_origin_fe=False, include_consumer_fe=False)),
        ("origin_FE_only", make_model_spec([], include_origin_fe=True, include_consumer_fe=False)),
        ("consumer_FE_only", make_model_spec([], include_origin_fe=False, include_consumer_fe=True)),
        ("FE_only", make_model_spec([], include_origin_fe=True, include_consumer_fe=True)),
        ("FE_plus_geography", make_model_spec(["Log_Dist_Geo", "Dist_Hofstede"], include_origin_fe=True, include_consumer_fe=True)),
        (
            "FE_plus_non_geographic_blocks",
            make_model_spec(
                ["Lang_Match", "Log_LLS_Max", "Log_SCI", "Log_Trade", "Colonial_Tie", "Religion_Match"],
                include_origin_fe=True,
                include_consumer_fe=True,
            ),
        ),
        ("full_block", make_model_spec(FEATURE_COLS.copy(), include_origin_fe=True, include_consumer_fe=True)),
    ]
)

ROBUSTNESS_SPECS = OrderedDict(
    [
        ("FE_only", MODEL_SPECS["FE_only"]),
        ("FE_plus_geography", MODEL_SPECS["FE_plus_geography"]),
        ("full_block", MODEL_SPECS["full_block"]),
    ]
)


def log(msg: str) -> None:
    print(msg)
    sys.stdout.flush()


def parse_origins(x) -> list[str]:
    if pd.isna(x):
        return []
    toks = [t.strip().upper() for t in str(x).split(",") if t and t.strip()]
    return [t for t in toks if len(t) == 2]


def to_iso2(iso3: str) -> str | None:
    try:
        c = pycountry.countries.get(alpha_3=str(iso3))
        return c.alpha_2 if c else None
    except Exception:
        return None


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")


def load_raw_netflix() -> pd.DataFrame:
    path = "data/processed/netflix_top10_with_countries.csv"
    df = pd.read_csv(
        path,
        usecols=[
            "country_iso2",
            "week",
            "category",
            "show_title",
            "season_title",
            "weekly_rank",
            "origin_country",
            "cumulative_weeks_in_top_10",
        ],
    )
    df = df.dropna(subset=["country_iso2", "week", "show_title"])
    df["week"] = pd.to_datetime(df["week"])
    df["weekly_rank"] = pd.to_numeric(df["weekly_rank"], errors="coerce")
    df["origins"] = df["origin_country"].map(parse_origins)
    df = df[df["origins"].map(len) > 0].copy()
    return df


def build_title_metadata(raw: pd.DataFrame) -> pd.DataFrame:
    title_meta = (
        raw.groupby("show_title")
        .agg(
            first_week=("week", "min"),
            category=("category", lambda s: s.dropna().iloc[0] if s.notna().any() else "Unknown"),
        )
        .reset_index()
    )
    title_meta["cache_key"] = title_meta["show_title"] + "|" + title_meta["category"]
    return title_meta


def make_hit_pairs(
    raw: pd.DataFrame,
    window_weeks: int | None = None,
    rank_threshold: int | None = None,
) -> set[tuple[str, str]]:
    source = raw
    if rank_threshold is not None:
        source = source.loc[source["weekly_rank"].notna() & (source["weekly_rank"] <= rank_threshold)].copy()

    if window_weeks is None:
        return set(zip(source["show_title"], source["country_iso2"]))

    first_week = raw.groupby("show_title")["week"].min()
    cutoff = first_week + pd.to_timedelta(window_weeks - 1, unit="W")
    cutoff_map = cutoff.to_dict()
    in_window = source["week"] <= source["show_title"].map(cutoff_map)
    return set(zip(source.loc[in_window, "show_title"], source.loc[in_window, "country_iso2"]))


def build_title_hit_panel(
    raw: pd.DataFrame,
    window_weeks: int | None = None,
    burn_in_weeks: int = 0,
    rank_threshold: int | None = None,
) -> pd.DataFrame:
    title_meta = build_title_metadata(raw)
    start_week = raw["week"].min()
    if burn_in_weeks > 0:
        eligible_titles = set(
            title_meta.loc[
                title_meta["first_week"] >= start_week + pd.to_timedelta(burn_in_weeks, unit="W"),
                "show_title",
            ]
        )
        raw = raw[raw["show_title"].isin(eligible_titles)].copy()
        title_meta = title_meta[title_meta["show_title"].isin(eligible_titles)].copy()

    hit_pairs = make_hit_pairs(raw, window_weeks=window_weeks, rank_threshold=rank_threshold)
    unique_title_origins = raw[["show_title", "origins"]].drop_duplicates("show_title")
    title_to_origins = dict(zip(unique_title_origins["show_title"], unique_title_origins["origins"]))
    consumers = sorted(raw["country_iso2"].dropna().unique())
    title_meta = title_meta.set_index("show_title")

    records: list[dict[str, object]] = []
    for title, origins in title_to_origins.items():
        meta = title_meta.loc[title]
        for origin in origins:
            for consumer in consumers:
                if consumer == origin:
                    continue
                records.append(
                    {
                        "title": title,
                        "origin": origin,
                        "consumer": consumer,
                        "hit": int((title, consumer) in hit_pairs),
                        "first_week": meta["first_week"],
                        "category": meta["category"],
                        "cache_key": meta["cache_key"],
                    }
                )
    panel = pd.DataFrame(records)
    panel["first_week"] = pd.to_datetime(panel["first_week"])
    return panel


def tmdb_media_type(cache_key: str, payload: dict[str, object]) -> str:
    """TMDB record type of a cache entry, as in src/data/fetch_full_metadata.py: an override's
    media_type, else the type the matcher recorded (match_type "movie ..." / "tv ..."), else the
    chart category. TMDB numbers movies and TV shows separately, so a record is (type, id)."""
    if payload.get("media_type") in ("movie", "tv"):
        return str(payload["media_type"])
    match_type = str(payload.get("match_type") or "")
    for kind in ("movie", "tv"):
        if match_type.startswith(kind):
            return kind
    return "movie" if "Films" in cache_key.split("|")[-1] else "tv"


def load_tmdb_lookup() -> tuple[dict[str, tuple[str, int]], dict[tuple[str, int], dict[str, object]]]:
    """cache_key -> (media_type, tmdb_id), and (media_type, tmdb_id) -> TMDB record."""
    if not CACHE_PATH.exists() or not METADATA_PATH.exists():
        return {}, {}

    with CACHE_PATH.open() as f:
        cache = json.load(f)

    cache_to_id: dict[str, tuple[str, int]] = {}
    for cache_key, payload in cache.items():
        if isinstance(payload, dict) and payload.get("found") and payload.get("id") is not None:
            cache_to_id[cache_key] = (tmdb_media_type(cache_key, payload), int(payload["id"]))

    meta_by_id: dict[tuple[str, int], dict[str, object]] = {}
    with METADATA_PATH.open() as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            tmdb_id = obj.get("id")
            if tmdb_id is None or obj.get("_media_type") not in ("movie", "tv"):
                continue
            meta_by_id[(str(obj["_media_type"]), int(tmdb_id))] = obj

    return cache_to_id, meta_by_id


def parse_release_timestamp(meta: dict[str, object]) -> pd.Timestamp | pd.NaT:
    for key in ["release_date", "first_air_date"]:
        value = meta.get(key)
        if value:
            ts = pd.to_datetime(value, errors="coerce")
            if pd.notna(ts):
                return ts
    return pd.NaT


def build_originals_proxy(
    cache_to_id: dict[str, int] | None = None,
    meta_by_id: dict[int, dict[str, object]] | None = None,
) -> tuple[set[str], dict[str, int | bool]]:
    if cache_to_id is None or meta_by_id is None:
        cache_to_id, meta_by_id = load_tmdb_lookup()
    if not cache_to_id or not meta_by_id:
        if not ORIGINALS_FROZEN_PATH.exists():
            return set(), {"available": False}
        frozen = json.loads(ORIGINALS_FROZEN_PATH.read_text())
        print(f"[originals] TMDB metadata absent; using the frozen membership {ORIGINALS_FROZEN_PATH}", flush=True)
        return set(frozen["cache_keys"]), dict(frozen["meta"])

    netflix_ids: set[tuple[str, int]] = set()
    for tmdb_id, obj in meta_by_id.items():
        homepage = str(obj.get("homepage") or "").lower()
        companies = obj.get("production_companies") or []
        comp_names = " | ".join((c.get("name") or "") for c in companies).lower()
        if ("netflix.com" in homepage) or ("netflix" in comp_names):
            netflix_ids.add(tmdb_id)

    originals = {cache_key for cache_key, tmdb_id in cache_to_id.items() if tmdb_id in netflix_ids}
    meta = {
        "available": True,
        "n_cache_keys_with_ids": len(cache_to_id),
        "n_netflix_tmdb_ids": len(netflix_ids),
        "n_originals_cache_keys": len(originals),
        "n_tmdb_rows": len(meta_by_id),
    }
    ORIGINALS_FROZEN_PATH.write_text(json.dumps({"meta": meta, "cache_keys": sorted(originals)}, indent=0) + "\n")
    return originals, meta


def build_content_controls(
    raw: pd.DataFrame,
    cache_to_id: dict[str, int] | None = None,
    meta_by_id: dict[int, dict[str, object]] | None = None,
) -> tuple[pd.DataFrame, list[str], pd.DataFrame, pd.DataFrame]:
    title_meta = build_title_metadata(raw).copy()
    if cache_to_id is None or meta_by_id is None:
        cache_to_id, meta_by_id = load_tmdb_lookup()

    if not cache_to_id or not meta_by_id:
        if not RICH_CONTENT_PATH.exists():
            raise FileNotFoundError(
                f"No TMDB metadata ({CACHE_PATH}, {METADATA_PATH}) and no frozen content block ({RICH_CONTENT_PATH}). "
                "Refetch the metadata with src/data/fetch_full_metadata.py (needs TMDB_API_KEY) and run "
                "src/analysis/_phase1_build_rich_content.py."
            )
        content = pd.read_csv(RICH_CONTENT_PATH)
        content_cols = RICH_CONTENT_COLS_PATH.read_text().split()
        absent = [c for c in content_cols if c not in content.columns]
        if absent:
            # the public content block omits per-title TMDB values; main() then skips the content-control block
            print(f"[content] {len(absent)} TMDB value columns not in {RICH_CONTENT_PATH}: {absent}", flush=True)
            content_cols = [c for c in content_cols if c in content.columns]
        if set(content["cache_key"]) != set(title_meta["cache_key"]):
            raise ValueError(f"{RICH_CONTENT_PATH} does not cover the titles of the current panel; rebuild it")
        genre_cols = [c for c in content_cols if c.startswith("Genre_")]
        print(f"[content] TMDB metadata absent; using the frozen content block {RICH_CONTENT_PATH}", flush=True)
        coverage = pd.DataFrame(
            [
                {
                    "n_title_keys": int(len(content)),
                    "n_cache_keys_with_tmdb_id": np.nan,
                    "n_title_keys_with_content_metadata": np.nan,
                    "content_metadata_share_titles": np.nan,
                    "n_selected_genres": int(len(genre_cols)),
                    "mean_age_years_observed": float(
                        content.loc[content["Content_Release_Date_Missing"] == 0, "Content_Age_Years"].mean()
                    ),
                    "source": str(RICH_CONTENT_PATH),
                }
            ]
        )
        genre_map = pd.DataFrame({"genre": [c[len("Genre_"):] for c in genre_cols], "column": genre_cols})
        return content[["cache_key"] + content_cols].copy(), content_cols, coverage, genre_map

    # Top-K original languages to one-hot encode (top-9 + "other"); rest folded into Lang_Other.
    LANG_TOP_K = ["en", "ja", "ko", "es", "zh", "fr", "id", "hi", "it"]

    rows: list[dict[str, object]] = []
    for row in title_meta.itertuples(index=False):
        tmdb_id = cache_to_id.get(row.cache_key)
        meta = meta_by_id.get(tmdb_id) if tmdb_id is not None else None
        release_ts = parse_release_timestamp(meta or {})
        genres = []
        # Rich content fields (None when meta is missing — handled downstream)
        budget = revenue = runtime = popularity = vote_average = vote_count = None
        is_franchise = 0
        original_lang = None
        n_spoken_langs = 0
        n_prod_companies = 0
        n_prod_countries = 0
        has_us_prod_company = 0
        n_cast = 0
        n_crew = 0
        if meta is not None:
            genres = sorted(
                {
                    str(g.get("name")).strip()
                    for g in (meta.get("genres") or [])
                    if isinstance(g, dict) and str(g.get("name") or "").strip()
                }
            )
            try:
                budget = float(meta.get("budget") or 0)
            except Exception:
                budget = 0.0
            try:
                revenue = float(meta.get("revenue") or 0)
            except Exception:
                revenue = 0.0
            try:
                runtime = float(meta.get("runtime") or 0) if meta.get("runtime") is not None else 0.0
            except Exception:
                runtime = 0.0
            try:
                popularity = float(meta.get("popularity") or 0)
            except Exception:
                popularity = 0.0
            try:
                vote_average = float(meta.get("vote_average") or 0)
            except Exception:
                vote_average = 0.0
            try:
                vote_count = float(meta.get("vote_count") or 0)
            except Exception:
                vote_count = 0.0
            is_franchise = int(meta.get("belongs_to_collection") is not None)
            original_lang = meta.get("original_language") or None
            sl = meta.get("spoken_languages") or []
            n_spoken_langs = len(sl) if isinstance(sl, list) else 0
            pc = meta.get("production_companies") or []
            if isinstance(pc, list):
                n_prod_companies = len(pc)
                for c in pc:
                    if isinstance(c, dict) and (c.get("origin_country") == "US"):
                        has_us_prod_company = 1
                        break
            pcty = meta.get("production_countries") or []
            n_prod_countries = len(pcty) if isinstance(pcty, list) else 0
            credits = meta.get("credits") or {}
            if isinstance(credits, dict):
                cast = credits.get("cast") or []
                crew = credits.get("crew") or []
                n_cast = len(cast) if isinstance(cast, list) else 0
                n_crew = len(crew) if isinstance(crew, list) else 0
        rows.append(
            {
                "cache_key": row.cache_key,
                "category": row.category,
                "first_week": pd.Timestamp(row.first_week),
                "has_content_metadata": int(meta is not None),
                "release_ts": release_ts,
                "genres": genres,
                "budget_raw": budget,
                "revenue_raw": revenue,
                "runtime_raw": runtime,
                "popularity_raw": popularity,
                "vote_average_raw": vote_average,
                "vote_count_raw": vote_count,
                "is_franchise": is_franchise,
                "original_lang": original_lang,
                "n_spoken_langs": n_spoken_langs,
                "n_prod_companies": n_prod_companies,
                "n_prod_countries": n_prod_countries,
                "has_us_prod_company": has_us_prod_company,
                "n_cast": n_cast,
                "n_crew": n_crew,
            }
        )

    content = pd.DataFrame(rows)
    content["Content_Is_TV"] = content["category"].astype(str).str.upper().str.contains("TV").astype(int)
    content["Content_Release_Date_Missing"] = content["release_ts"].isna().astype(int)
    content["Content_Age_Years"] = (
        (content["first_week"] - content["release_ts"]).dt.days.astype(float) / 365.25
    )
    content.loc[content["Content_Age_Years"] < 0, "Content_Age_Years"] = 0.0
    age_median = float(content.loc[content["Content_Age_Years"].notna(), "Content_Age_Years"].median()) if content["Content_Age_Years"].notna().any() else 0.0
    content["Content_Age_Years"] = content["Content_Age_Years"].fillna(age_median)

    all_genres = sorted({genre for genres in content["genres"] for genre in genres})
    genre_cols: list[str] = []
    for genre in all_genres:
        col = f"Genre_{slugify(genre)}"
        content[col] = content["genres"].map(lambda lst, g=genre: int(g in lst))
        genre_cols.append(col)

    # ---- Rich numeric / binary content features (Phase 1) ----
    # Numeric: log1p of skewed amounts; presence flags so missing/zero is captured separately.
    content["Content_Has_Budget"] = (content["budget_raw"].fillna(0) > 0).astype(int)
    content["Content_Log_Budget"] = np.log1p(content["budget_raw"].fillna(0).astype(float))
    content["Content_Has_Revenue"] = (content["revenue_raw"].fillna(0) > 0).astype(int)
    content["Content_Log_Revenue"] = np.log1p(content["revenue_raw"].fillna(0).astype(float))
    content["Content_Has_Runtime"] = (content["runtime_raw"].fillna(0) > 0).astype(int)
    runtime_med = float(content.loc[content["runtime_raw"].fillna(0) > 0, "runtime_raw"].median()) if (content["runtime_raw"].fillna(0) > 0).any() else 0.0
    rt = content["runtime_raw"].astype(float).copy()
    rt[~(rt > 0)] = runtime_med
    content["Content_Runtime"] = rt
    content["Content_Log_Popularity"] = np.log1p(content["popularity_raw"].fillna(0).astype(float))
    va_med = float(content.loc[content["vote_count_raw"].fillna(0) > 0, "vote_average_raw"].median()) if (content["vote_count_raw"].fillna(0) > 0).any() else 0.0
    va = content["vote_average_raw"].astype(float).copy()
    va[~(content["vote_count_raw"].fillna(0) > 0)] = va_med
    content["Content_Vote_Average"] = va
    content["Content_Log_Vote_Count"] = np.log1p(content["vote_count_raw"].fillna(0).astype(float))
    content["Content_Is_Franchise"] = content["is_franchise"].astype(int)
    content["Content_N_Spoken_Langs"] = content["n_spoken_langs"].astype(int)
    content["Content_Log_N_Prod_Companies"] = np.log1p(content["n_prod_companies"].astype(float))
    content["Content_N_Prod_Countries"] = content["n_prod_countries"].astype(int)
    content["Content_Has_US_Prod_Company"] = content["has_us_prod_company"].astype(int)
    content["Content_Log_N_Cast"] = np.log1p(content["n_cast"].astype(float))
    content["Content_Log_N_Crew"] = np.log1p(content["n_crew"].astype(float))

    # Original language one-hot (top-K + Other), with explicit "Missing" indicator
    content["Content_Lang_Missing"] = content["original_lang"].isna().astype(int)
    lang_cols: list[str] = []
    for lang in LANG_TOP_K:
        col = f"Content_Lang_{lang}"
        content[col] = (content["original_lang"] == lang).astype(int)
        lang_cols.append(col)
    content["Content_Lang_Other"] = content["original_lang"].apply(
        lambda x: int(isinstance(x, str) and x not in LANG_TOP_K)
    )
    lang_cols.append("Content_Lang_Other")

    rich_numeric_cols = [
        "Content_Has_Budget", "Content_Log_Budget",
        "Content_Has_Revenue", "Content_Log_Revenue",
        "Content_Has_Runtime", "Content_Runtime",
        "Content_Log_Popularity", "Content_Vote_Average", "Content_Log_Vote_Count",
        "Content_Is_Franchise",
        "Content_N_Spoken_Langs", "Content_Log_N_Prod_Companies",
        "Content_N_Prod_Countries", "Content_Has_US_Prod_Company",
        "Content_Log_N_Cast", "Content_Log_N_Crew",
        "Content_Lang_Missing",
    ]

    keep_cols = (
        ["cache_key", "Content_Is_TV", "Content_Age_Years", "Content_Release_Date_Missing"]
        + genre_cols
        + rich_numeric_cols
        + lang_cols
    )
    coverage = pd.DataFrame(
        [
            {
                "n_title_keys": int(len(content)),
                "n_cache_keys_with_tmdb_id": int(content["cache_key"].isin(cache_to_id).sum()),
                "n_title_keys_with_content_metadata": int(content["has_content_metadata"].sum()),
                "content_metadata_share_titles": float(content["has_content_metadata"].mean()),
                "n_selected_genres": int(len(genre_cols)),
                "mean_age_years_observed": float(
                    content.loc[content["Content_Release_Date_Missing"] == 0, "Content_Age_Years"].mean()
                )
                if (content["Content_Release_Date_Missing"] == 0).any()
                else np.nan,
            }
        ]
    )
    genre_map = pd.DataFrame(
        [{"genre": genre, "column": f"Genre_{slugify(genre)}"} for genre in all_genres]
    )
    return content[keep_cols].copy(), keep_cols[1:], coverage, genre_map


def load_full_features() -> pd.DataFrame:
    gravity = pd.read_csv("results/gravity_features.csv").rename(columns={"Origin": "origin", "Target": "consumer"})
    trade = pd.read_csv("results/trade_gravity_data_2020.csv")
    trade["origin"] = trade["iso3_o"].map(to_iso2)
    trade["consumer"] = trade["iso3_d"].map(to_iso2)
    trade = trade.dropna(subset=["origin", "consumer"]).copy()
    trade["tradeflow_baci"] = pd.to_numeric(trade["tradeflow_baci"], errors="coerce").fillna(0.0)
    trade = trade.groupby(["origin", "consumer"], as_index=False)["tradeflow_baci"].sum()
    trade["Log_Trade"] = np.log1p(trade["tradeflow_baci"])
    feats = gravity.merge(trade[["origin", "consumer", "Log_Trade"]], on=["origin", "consumer"], how="left")

    for col in FEATURE_COLS:
        feats[col] = pd.to_numeric(feats[col], errors="coerce")
    return feats


def assemble_analysis_df(
    panel: pd.DataFrame,
    feats: pd.DataFrame,
    content_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    cols = ["origin", "consumer"] + FEATURE_COLS
    df = panel.merge(feats[cols], on=["origin", "consumer"], how="inner")
    for col in FEATURE_COLS:
        fill_value = 0.0 if col == "Log_Trade" else float(df[col].median())
        df[col] = df[col].fillna(fill_value)
    if content_df is not None:
        df = df.merge(content_df, on="cache_key", how="left")
    df = df.dropna(subset=["hit", "title", "origin", "consumer"]).copy()
    df["first_week"] = pd.to_datetime(df["first_week"])
    return df.reset_index(drop=True)


def make_encoders(df: pd.DataFrame) -> dict[str, OneHotEncoder]:
    origin_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    consumer_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    origin_encoder.fit(df[["origin"]])
    consumer_encoder.fit(df[["consumer"]])
    return {"origin": origin_encoder, "consumer": consumer_encoder}


def build_design(df: pd.DataFrame, encoders: dict[str, OneHotEncoder], spec: dict[str, object]):
    parts = []
    numeric_cols = list(spec["numeric_cols"])
    if numeric_cols:
        parts.append(sparse.csr_matrix(df[numeric_cols].to_numpy(dtype=float)))
    if spec["include_origin_fe"]:
        parts.append(encoders["origin"].transform(df[["origin"]]))
    if spec["include_consumer_fe"]:
        parts.append(encoders["consumer"].transform(df[["consumer"]]))
    if parts:
        x = sparse.hstack(parts, format="csr")
    else:
        x = sparse.csr_matrix((len(df), 1), dtype=float)
    y = df["hit"].to_numpy(dtype=int)
    return x, y


def make_model() -> LogisticRegression:
    return ConvergedLR()


def assign_balanced_title_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 42) -> tuple[dict[str, int], pd.DataFrame]:
    title_stats = (
        df.groupby("title")
        .agg(
            n_rows=("hit", "size"),
            n_pos=("hit", "sum"),
            first_week=("first_week", "min"),
        )
        .reset_index()
    )
    rng = np.random.default_rng(seed)
    title_stats["tie_break"] = rng.random(len(title_stats))
    title_stats = title_stats.sort_values(["n_pos", "n_rows", "tie_break"], ascending=[False, False, True]).reset_index(drop=True)

    fold_pos = np.zeros(n_folds, dtype=float)
    fold_rows = np.zeros(n_folds, dtype=float)
    fold_counts = np.zeros(n_folds, dtype=int)
    fold_assign = {}
    out_rows = []

    for row in title_stats.itertuples(index=False):
        # titles (groups) with hits go to the fold with the fewest hits so far; those without hits do not change that
        # count, so they go to the fold with the fewest rows (otherwise all of them land in one fold)
        order = np.lexsort((fold_rows, fold_counts, fold_pos)) if row.n_pos > 0 else np.lexsort((fold_counts, fold_pos, fold_rows))
        fold = int(order[0])
        fold_assign[row.title] = fold
        fold_pos[fold] += row.n_pos
        fold_rows[fold] += row.n_rows
        fold_counts[fold] += 1
        out_rows.append(
            {
                "title": row.title,
                "fold": fold,
                "n_rows": row.n_rows,
                "n_pos": row.n_pos,
                "first_week": row.first_week,
            }
        )

    fold_df = pd.DataFrame(out_rows).sort_values(["fold", "first_week", "title"])
    return fold_assign, fold_df


def assign_time_blocks(df: pd.DataFrame, n_blocks: int = 5) -> tuple[dict[str, int], pd.DataFrame]:
    title_debuts = (
        df.groupby("title")["first_week"]
        .min()
        .reset_index()
        .sort_values(["first_week", "title"])
        .reset_index(drop=True)
    )
    unique_weeks = list(title_debuts["first_week"].drop_duplicates().sort_values())
    week_blocks = np.array_split(unique_weeks, n_blocks)
    week_to_block = {}
    for block_id, weeks in enumerate(week_blocks):
        for week in weeks:
            week_to_block[pd.Timestamp(week)] = block_id

    title_to_block = {
        row.title: week_to_block[pd.Timestamp(row.first_week)] for row in title_debuts.itertuples(index=False)
    }
    block_summary = (
        title_debuts.assign(block=title_debuts["title"].map(title_to_block))
        .groupby("block")
        .agg(
            start_week=("first_week", "min"),
            end_week=("first_week", "max"),
            n_titles=("title", "nunique"),
        )
        .reset_index()
    )
    return title_to_block, block_summary


def summarize_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample: str,
    model: str,
    n_bins: int = 10,
) -> pd.DataFrame:
    calib = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    try:
        calib["bin"] = pd.qcut(calib["y_pred"], q=min(n_bins, calib["y_pred"].nunique()), duplicates="drop")
    except ValueError:
        calib["bin"] = pd.Series(["all"] * len(calib))
    grouped = (
        calib.groupby("bin", observed=False)
        .agg(
            n_obs=("y_true", "size"),
            observed_rate=("y_true", "mean"),
            predicted_rate=("y_pred", "mean"),
            min_pred=("y_pred", "min"),
            max_pred=("y_pred", "max"),
        )
        .reset_index()
    )
    grouped["sample"] = sample
    grouped["model"] = model
    grouped["bin_id"] = np.arange(len(grouped))
    grouped["bin"] = grouped["bin"].astype(str)
    return grouped[
        ["sample", "model", "bin_id", "bin", "n_obs", "observed_rate", "predicted_rate", "min_pred", "max_pred"]
    ]


def evaluate_models(
    df: pd.DataFrame,
    model_specs: OrderedDict[str, dict[str, object]],
    fold_assign: dict[str, int],
    fold_label: str,
    encoders: dict[str, OneHotEncoder] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if encoders is None:
        encoders = make_encoders(df)

    fold_ids = df["title"].map(fold_assign).to_numpy(dtype=int)
    summary_rows = []
    coef_rows = []
    fold_rows = []
    calibration_rows = []

    for model_name, spec in model_specs.items():
        log(f"[{fold_label}] fitting {model_name}...")
        x, y = build_design(df, encoders, spec)
        full_model = make_model()
        full_model.fit(x, y)
        pred = full_model.predict_proba(x)[:, 1]
        auc_in = roc_auc_score(y, pred)
        brier_in = float(np.mean((y - pred) ** 2))

        oof_pred = np.full(len(df), np.nan, dtype=float)
        fold_aucs = []
        fold_briers = []
        for fold in sorted(np.unique(fold_ids)):
            train_idx = np.where(fold_ids != fold)[0]
            test_idx = np.where(fold_ids == fold)[0]
            if len(test_idx) == 0:
                continue
            model = make_model()
            model.fit(x[train_idx], y[train_idx])
            fold_pred = model.predict_proba(x[test_idx])[:, 1]
            oof_pred[test_idx] = fold_pred
            fold_auc = roc_auc_score(y[test_idx], fold_pred)
            fold_brier = float(np.mean((y[test_idx] - fold_pred) ** 2))
            fold_aucs.append(fold_auc)
            fold_briers.append(fold_brier)
            fold_rows.append(
                {
                    "sample": fold_label,
                    "model": model_name,
                    "fold": int(fold),
                    "fold_auc": float(fold_auc),
                    "fold_brier": float(fold_brier),
                    "n_test_rows": int(len(test_idx)),
                    "n_test_titles": int(df.iloc[test_idx]["title"].nunique()),
                    "test_hit_rate": float(y[test_idx].mean()),
                }
            )

        valid_mask = np.isfinite(oof_pred)
        oof_auc = roc_auc_score(y[valid_mask], oof_pred[valid_mask]) if valid_mask.any() else np.nan
        oof_brier = float(np.mean((y[valid_mask] - oof_pred[valid_mask]) ** 2)) if valid_mask.any() else np.nan
        calibration_rows.append(summarize_calibration(y[valid_mask], oof_pred[valid_mask], fold_label, model_name))

        numeric_cols = list(spec["numeric_cols"])
        summary_rows.append(
            {
                "sample": fold_label,
                "model": model_name,
                "n_obs": len(df),
                "n_titles": df["title"].nunique(),
                "n_origins": df["origin"].nunique(),
                "n_consumers": df["consumer"].nunique(),
                "hit_rate": float(df["hit"].mean()),
                "in_sample_auc": float(auc_in),
                "in_sample_brier": brier_in,
                "cv_auc_mean": float(np.mean(fold_aucs)),
                "cv_auc_std": float(np.std(fold_aucs)),
                "cv_brier_mean": float(np.mean(fold_briers)),
                "cv_brier_std": float(np.std(fold_briers)),
                "oof_auc": float(oof_auc),
                "oof_brier": float(oof_brier),
                "cv_n_folds": int(len(fold_aucs)),
                "n_numeric_features": len(numeric_cols),
                "include_origin_fe": int(spec["include_origin_fe"]),
                "include_consumer_fe": int(spec["include_consumer_fe"]),
            }
        )

        for idx, term in enumerate(numeric_cols):
            coef = float(full_model.coef_[0][idx])
            coef_rows.append(
                {
                    "sample": fold_label,
                    "model": model_name,
                    "term": term,
                    "coef": coef,
                    "odds_ratio": float(np.exp(coef)),
                }
            )

    calibration_df = pd.concat(calibration_rows, ignore_index=True) if calibration_rows else pd.DataFrame()
    return pd.DataFrame(summary_rows), pd.DataFrame(coef_rows), pd.DataFrame(fold_rows), calibration_df


def summarize_fold_deltas(fold_df: pd.DataFrame) -> pd.DataFrame:
    if fold_df.empty:
        return pd.DataFrame()

    wide = fold_df.pivot_table(index=["sample", "fold"], columns="model", values="fold_auc").reset_index()
    comparisons = [
        ("origin_FE_only", "intercept_only"),
        ("consumer_FE_only", "intercept_only"),
        ("FE_only", "origin_FE_only"),
        ("FE_only", "consumer_FE_only"),
        ("FE_plus_geography", "FE_only"),
        ("FE_plus_non_geographic_blocks", "FE_only"),
        ("full_block", "FE_plus_geography"),
        ("full_block", "FE_only"),
        ("FE_plus_content_controls", "FE_only"),
        ("FE_plus_geography_plus_content_controls", "FE_plus_content_controls"),
        ("full_block_plus_content_controls", "FE_plus_geography_plus_content_controls"),
    ]

    rows = []
    for better, base in comparisons:
        if better not in wide.columns or base not in wide.columns:
            continue
        delta = wide[better] - wide[base]
        rows.append(
            {
                "sample": str(wide["sample"].iloc[0]),
                "comparison": f"{better} - {base}",
                "n_folds": int(delta.notna().sum()),
                "mean_delta_auc": float(delta.mean()),
                "std_delta_auc": float(delta.std(ddof=0)),
                "min_delta_auc": float(delta.min()),
                "max_delta_auc": float(delta.max()),
                "share_positive_folds": float((delta > 0).mean()),
                "all_folds_positive": bool((delta > 0).all()),
            }
        )
    return pd.DataFrame(rows)


def run_dyad_collapsed_glm(df: pd.DataFrame, content_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    agg_dict = {
        "n_obs": ("hit", "size"),
        "n_hits": ("hit", "sum"),
        "Log_Dist_Geo": ("Log_Dist_Geo", "first"),
        "Dist_Hofstede": ("Dist_Hofstede", "first"),
        "Lang_Match": ("Lang_Match", "first"),
        "Log_LLS_Max": ("Log_LLS_Max", "first"),
        "Log_SCI": ("Log_SCI", "first"),
        "Log_Trade": ("Log_Trade", "first"),
        "Colonial_Tie": ("Colonial_Tie", "first"),
        "Religion_Match": ("Religion_Match", "first"),
    }
    # Title-level content does not collapse to an (origin, consumer) cell: taking the first title's values or the cell
    # means leaves 57 near-collinear columns, and the grouped-binomial GLM does not converge in either form. The
    # content-controlled dyadic check is the row-level model in the content-control ladder.

    cells = df.groupby(["origin", "consumer"], as_index=False).agg(**agg_dict)
    cells["hit_rate"] = cells["n_hits"] / cells["n_obs"]

    formulas = OrderedDict(
        [
            ("collapsed_intercept_only", "hit_rate ~ 1"),
            ("collapsed_origin_FE_only", "hit_rate ~ C(origin)"),
            ("collapsed_consumer_FE_only", "hit_rate ~ C(consumer)"),
            ("collapsed_FE_only", "hit_rate ~ C(origin) + C(consumer)"),
            ("collapsed_FE_plus_geography", "hit_rate ~ Log_Dist_Geo + Dist_Hofstede + C(origin) + C(consumer)"),
            (
                "collapsed_full_block",
                "hit_rate ~ Log_Dist_Geo + Dist_Hofstede + Lang_Match + Log_LLS_Max + "
                "Log_SCI + Log_Trade + Colonial_Tie + Religion_Match + C(origin) + C(consumer)",
            ),
        ]
    )

    summary_rows = []
    coef_rows = []
    for model_name, formula in formulas.items():
        log(f"[collapsed] fitting {model_name}...")
        model = smf.glm(
            formula=formula,
            data=cells,
            family=sm.families.Binomial(),
            freq_weights=cells["n_obs"],
        )
        result = model.fit(scale="X2", maxiter=200)
        if not result.converged:
            raise RuntimeError(f"collapsed GLM {model_name} did not converge")
        summary_rows.append(
            {
                "model": model_name,
                "n_cells": len(cells),
                "n_obs_weighted": int(cells["n_obs"].sum()),
                "n_origins": cells["origin"].nunique(),
                "n_consumers": cells["consumer"].nunique(),
                "aic": float(result.aic),
                "pearson_scale": float(result.scale),
                "deviance": float(result.deviance),
                "null_deviance": float(result.null_deviance),
                "deviance_explained_vs_null": float(1 - result.deviance / result.null_deviance),
                "llf": float(result.llf),
                "llnull": float(result.llnull),
                "mcfadden_pseudo_r2": float(1 - result.llf / result.llnull),
            }
        )
        for term in FEATURE_COLS + content_cols:
            if term in result.params.index:
                coef = float(result.params[term])
                coef_rows.append(
                    {
                        "model": model_name,
                        "term": term,
                        "coef": coef,
                        "se": float(result.bse[term]),
                        "p_value": float(result.pvalues[term]),
                        "odds_ratio": float(np.exp(coef)),
                        "ci_low": float(np.exp(coef - 1.96 * result.bse[term])),
                        "ci_high": float(np.exp(coef + 1.96 * result.bse[term])),
                    }
                )

    summary = pd.DataFrame(summary_rows)
    deviance_map = dict(zip(summary["model"], summary["deviance"]))
    base_map = {
        "collapsed_origin_FE_only": "collapsed_intercept_only",
        "collapsed_consumer_FE_only": "collapsed_intercept_only",
        "collapsed_FE_only": "collapsed_origin_FE_only",
        "collapsed_FE_plus_geography": "collapsed_FE_only",
        "collapsed_full_block": "collapsed_FE_plus_geography",
    }
    summary["base_model"] = summary["model"].map(base_map)
    summary["delta_deviance_vs_base"] = summary.apply(
        lambda row: np.nan if pd.isna(row["base_model"]) else float(deviance_map[row["base_model"]] - row["deviance"]),
        axis=1,
    )
    return summary, pd.DataFrame(coef_rows)



def run_content_control_block(df, content_cols, title_fold_map, encoders) -> None:
    log("Running grouped-by-title content-control robustness...")
    content_specs = OrderedDict(
        [
            (
                "FE_plus_content_controls",
                make_model_spec(content_cols, include_origin_fe=True, include_consumer_fe=True),
            ),
            (
                "FE_plus_geography_plus_content_controls",
                make_model_spec(content_cols + ["Log_Dist_Geo", "Dist_Hofstede"], include_origin_fe=True, include_consumer_fe=True),
            ),
            (
                "full_block_plus_content_controls",
                make_model_spec(content_cols + FEATURE_COLS, include_origin_fe=True, include_consumer_fe=True),
            ),
        ]
    )
    content_summary, content_coefs, content_fold_aucs, content_calibration = evaluate_models(
        df,
        content_specs,
        fold_assign=title_fold_map,
        fold_label="content_control_grouped_title_cv",
        encoders=encoders,
    )
    content_summary.to_csv(OUT_DIR / "content_control_summary.csv", index=False)
    content_coefs.to_csv(OUT_DIR / "content_control_coefficients.csv", index=False)
    content_fold_aucs.to_csv(OUT_DIR / "content_control_fold_aucs.csv", index=False)
    content_calibration.to_csv(OUT_DIR / "content_control_calibration.csv", index=False)
    summarize_fold_deltas(content_fold_aucs).to_csv(OUT_DIR / "content_control_delta_summary.csv", index=False)


def main() -> None:
    log("Loading raw Netflix data...")
    raw = load_raw_netflix()
    feats = load_full_features()
    cache_to_id, meta_by_id = load_tmdb_lookup()
    content_df, content_cols, content_coverage, genre_map = build_content_controls(raw, cache_to_id, meta_by_id)
    originals_set, originals_meta = build_originals_proxy(cache_to_id, meta_by_id)

    log("Building primary title-origin-consumer panel...")
    panel = build_title_hit_panel(raw, window_weeks=None, burn_in_weeks=0)
    df = assemble_analysis_df(panel, feats, content_df=content_df)
    df["is_originals_proxy"] = df["cache_key"].isin(originals_set).astype(int)

    content_coverage = content_coverage.assign(
        n_primary_titles=int(df["title"].nunique()),
        n_primary_rows=int(len(df)),
        n_primary_titles_with_content=int(df.loc[df["cache_key"].isin(content_df["cache_key"]), "title"].nunique()),
        content_metadata_share_rows=float(df["cache_key"].isin(content_df["cache_key"]).mean()),
    )
    content_coverage.to_csv(OUT_DIR / "content_metadata_coverage.csv", index=False)
    genre_map.to_csv(OUT_DIR / "content_genre_columns.csv", index=False)

    encoders = make_encoders(df)
    title_fold_map, title_fold_df = assign_balanced_title_folds(df, n_folds=5, seed=42)
    time_block_map, time_block_df = assign_time_blocks(df, n_blocks=5)
    title_fold_df.to_csv(OUT_DIR / "grouped_title_fold_summary.csv", index=False)
    time_block_df.to_csv(OUT_DIR / "time_block_fold_summary.csv", index=False)

    log("Running grouped-by-title model ladder evaluation...")
    main_summary, main_coefs, main_fold_aucs, main_calibration = evaluate_models(
        df,
        MODEL_SPECS,
        fold_assign=title_fold_map,
        fold_label="main_grouped_title_cv",
        encoders=encoders,
    )
    main_summary.to_csv(OUT_DIR / "main_block_summary.csv", index=False)
    main_coefs.to_csv(OUT_DIR / "main_block_coefficients.csv", index=False)
    main_fold_aucs.to_csv(OUT_DIR / "main_block_fold_aucs.csv", index=False)
    main_calibration.to_csv(OUT_DIR / "main_block_calibration.csv", index=False)
    summarize_fold_deltas(main_fold_aucs).to_csv(OUT_DIR / "main_block_delta_summary.csv", index=False)

    if "Content_Log_Popularity" not in content_cols:
        log("Skipping the content-control block: it needs per-title TMDB values (popularity, votes, budget, revenue, "
            "production-scale counts) that the public content block omits. Refetch the metadata with "
            "src/data/fetch_full_metadata.py to run it.")
    else:
        run_content_control_block(df, content_cols, title_fold_map, encoders)

    log("Running time-blocked debut-cohort sensitivity...")
    time_summary, _, time_fold_aucs, time_calibration = evaluate_models(
        df,
        ROBUSTNESS_SPECS,
        fold_assign=time_block_map,
        fold_label="time_blocked_title_cv",
        encoders=encoders,
    )
    time_summary.to_csv(OUT_DIR / "time_block_summary.csv", index=False)
    time_fold_aucs.to_csv(OUT_DIR / "time_block_fold_aucs.csv", index=False)
    time_calibration.to_csv(OUT_DIR / "time_block_calibration.csv", index=False)

    log("Running dyad-collapsed grouped-binomial robustness...")
    collapsed_summary, collapsed_coefs = run_dyad_collapsed_glm(df, content_cols=content_cols)
    collapsed_summary.to_csv(OUT_DIR / "dyad_collapsed_summary.csv", index=False)
    collapsed_coefs.to_csv(OUT_DIR / "dyad_collapsed_coefficients.csv", index=False)

    log("Running debut-window robustness (global first observed + burn-in)...")
    panel_window = build_title_hit_panel(raw, window_weeks=8, burn_in_weeks=12)
    df_window = assemble_analysis_df(panel_window, feats, content_df=content_df)
    window_encoders = make_encoders(df_window)
    window_folds, window_fold_df = assign_balanced_title_folds(df_window, n_folds=5, seed=42)
    window_fold_df.to_csv(OUT_DIR / "debut_window_fold_summary.csv", index=False)
    window_summary, window_coefs, _, window_calibration = evaluate_models(
        df_window,
        ROBUSTNESS_SPECS,
        fold_assign=window_folds,
        fold_label="debut_window_8w_burnin12",
        encoders=window_encoders,
    )
    window_summary["window_weeks"] = 8
    window_summary["burn_in_weeks"] = 12
    window_summary.to_csv(OUT_DIR / "debut_window_summary.csv", index=False)
    window_coefs.to_csv(OUT_DIR / "debut_window_coefficients.csv", index=False)
    window_calibration.to_csv(OUT_DIR / "debut_window_calibration.csv", index=False)

    log("Running appendix-only originals proxy sensitivity...")
    originals_rows = []
    originals_coef_rows = []
    if originals_meta.get("available") and df["is_originals_proxy"].sum() > 0:
        df_orig = df[df["is_originals_proxy"] == 1].copy()
        if df_orig["title"].nunique() >= 200:
            orig_encoders = make_encoders(df_orig)
            orig_folds, orig_fold_df = assign_balanced_title_folds(df_orig, n_folds=5, seed=42)
            orig_fold_df.to_csv(OUT_DIR / "originals_proxy_fold_summary.csv", index=False)
            orig_summary, orig_coefs, _, _ = evaluate_models(
                df_orig,
                ROBUSTNESS_SPECS,
                fold_assign=orig_folds,
                fold_label="originals_proxy_grouped_title_cv",
                encoders=orig_encoders,
            )
            originals_rows.append(orig_summary)
            originals_coef_rows.append(orig_coefs)

    if originals_rows:
        pd.concat(originals_rows, ignore_index=True).to_csv(OUT_DIR / "originals_proxy_summary.csv", index=False)
        pd.concat(originals_coef_rows, ignore_index=True).to_csv(OUT_DIR / "originals_proxy_coefficients.csv", index=False)
    else:
        pd.DataFrame(
            [
                {
                    "sample": "originals_proxy_grouped_title_cv",
                    "status": "not_run",
                    "reason": "proxy_unavailable_or_insufficient_titles",
                }
            ]
        ).to_csv(OUT_DIR / "originals_proxy_summary.csv", index=False)
        pd.DataFrame(columns=["sample", "model", "term", "coef", "odds_ratio"]).to_csv(
            OUT_DIR / "originals_proxy_coefficients.csv", index=False
        )

    originals_coverage = pd.DataFrame(
        [
            {
                **originals_meta,
                "n_primary_titles": int(df["title"].nunique()),
                "n_primary_rows": int(len(df)),
                "n_proxy_titles_in_primary": int(df.loc[df["is_originals_proxy"] == 1, "title"].nunique()),
                "n_proxy_rows_in_primary": int(df["is_originals_proxy"].sum()),
                "proxy_title_share_primary": float(df.loc[df["is_originals_proxy"] == 1, "title"].nunique() / df["title"].nunique()),
            }
        ]
    )
    originals_coverage.to_csv(OUT_DIR / "originals_proxy_coverage.csv", index=False)

    log("\nSaved revision hit-model outputs:")
    for path in sorted(OUT_DIR.glob("*.csv")):
        log(f"  - {path}")


if __name__ == "__main__":
    main()
