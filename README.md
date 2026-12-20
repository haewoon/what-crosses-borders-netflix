# Reproduction Materials for "What Crosses Borders on Netflix?"

Code, data, and results for the paper **"What Crosses Borders on Netflix? Origins, Markets, and Genre Signatures"** (ICWSM 2027, [arXiv:2612.04986](https://arxiv.org/abs/2612.04986)). The repository holds the analysis scripts behind every reported number, the data we can redistribute, the result files the paper reports, and the scripts that collected and processed the data. [`PROVENANCE.md`](PROVENANCE.md) maps each section, table, and figure of the paper to the script that produces it and the file that holds the result.

## Quick start

Use Python 3.12. The pinned versions in `requirements.txt` are the ones that produced the result files, and some of them (e.g., `numpy==1.26.4`) do not install on Python 3.13 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
gunzip -k data/cache/broader_panel.pkl.gz data/cache/matched_panel.pkl.gz
```

Run every script from the repository root, e.g.:

```bash
python src/analysis/run_dmain_ladder_mediation.py
```

## Layout

| Folder | Contents |
|---|---|
| `src/analysis/` | The experiments: model fits, cross-validation, robustness checks. Each writes to `results/`. |
| `src/visualization/` | Figure scripts. They write to `figures/`. |
| `src/data/` | Data collection and preprocessing (see [Data collection](#data-collection)). |
| `src/utils/` | Shared helpers. |
| `scripts/` | Origin-correction and co-production sensitivity steps (see [Origin corrections](#origin-corrections)). |
| `data/` | Input data (see [What is included](#what-is-included)). |
| `results/` | Every result file the paper reports, plus the intermediate tables scripts read. |
| `figures/` | The paper's figures as produced by `src/visualization/`. |

## What is included

| Included | Notes |
|---|---|
| `data/processed/netflix_top10_with_countries.csv` | Weekly Top-10 rows for 94 countries, 236 weeks (2021-07-04 to 2026-01-04), with the resolved `origin_country`. Source: the official Netflix Top 10 site. |
| `data/processed/netflix_top10_consolidated.csv` | The same rows before origins are attached (input to the matching and correction steps). |
| `data/cache/broader_panel.pkl.gz`, `matched_panel.pkl.gz` | Modeling panels (gunzip before use). `broader_panel` covers all 96 origins; the paper's main panel is its subset of origins with at least 10 resolved titles (59 origins). `matched_panel` is the main panel with the dyadic features attached. |
| `data/cache/phase1_rich_content.csv` | The title-level content block (genre dummies, runtime, franchise, spoken-language count, original language, format, title age), derived from the TMDB snapshot. Scripts use it whenever the raw TMDB metadata is absent, so every body analysis reproduces exactly without TMDB. Per-title TMDB values (popularity, votes, budget, revenue, cast, crew, production-company and production-country counts, and the US production-company indicator) are left out. The appendix analyses that use them (production-scale specs 4 and 5, the missingness audit, and the expanded-metadata block of `run_hit_model_revision.py`) stop or skip with a message; their result files are included, and refetching the metadata (below) lets them run. |
| `data/cache/originals_proxy_keys.json` | The titles in the Netflix Originals proxy (Appendix sensitivity), frozen from the TMDB snapshot. |
| `data/cache/tmdb_cache.json` | The title → TMDB id and origin map behind the panel, with each match's TMDB title and production countries (no other TMDB fields). Needed to refetch the metadata and to rebuild the panel. |
| `data/cache/franchise_group_map.csv` | Franchise/collection groups for the franchise-grouped CV. |
| `data/manual/` | Manual origin overrides from the origin reviews (paper §3.2 and Appendix E.4) and the origin corrections list. |
| `data/external/steam_*.csv` | Steam top-seller charts (all requested markets, and the 29 real regional charts used in the paper), game metadata, and the developer-country map. |
| `data/external/*` (other) | Access proxies (World Bank WDI and a Netflix price snapshot), UN M49 subregions, Natural Earth boundaries. |
| `results/**` | Every result file the paper reports, plus the input tables scripts consume (e.g., `results/gravity_features.csv` for the dyadic block). |

Not included: the raw TMDB metadata (TMDB's terms; see below), the raw Netflix xlsx downloads (the processed files hold the same rows), and the raw inputs of the dyadic block (CEPII Gravity, the Social Connectedness Index, the LexSim lexical similarity database, REST Countries, Hofstede scores), whose derived pair tables are in `results/`.

## Data collection

**Netflix Top 10.** Netflix publishes the weekly country and global charts as xlsx files at [netflix.com/tudum/top10](https://www.netflix.com/tudum/top10). Netflix blocks automated downloads, so the files are downloaded in a browser and saved as `data/raw/all-weeks-countries.xlsx` and `data/raw/all-weeks-global.xlsx`. The files are cumulative, so a new download also contains weeks after 2026-01-04. `process_netflix_data.py` keeps the 236 weeks through that date by default (`--end-week` changes it). The pipeline then runs in this order:

```bash
python src/data/process_netflix_data.py         # xlsx -> data/processed/netflix_top10_consolidated.csv
python scripts/apply_origin_ledger_splits_2026_10_14.py data/manual/origin_ledger_8b135a7
                                                # move rows of shared labels to separate titles
python src/data/audit_tmdb_matches.py           # flag doubtful cached TMDB matches
python src/data/prune_tmdb_cache.py             # drop the flagged matches
export TMDB_API_KEY=<your free TMDB API key>
python src/data/fetch_tmdb_data.py              # match new titles on TMDB (cache-aware)
python src/data/fix_missing_matches.py          # second matching pass
python src/data/infer_origin.py                 # rule-based origins for unmatched titles
python src/data/apply_tmdb_manual_overrides.py  # manual overrides -> netflix_top10_with_countries.csv
python src/data/fetch_full_metadata.py          # TMDB metadata for the content block
python src/analysis/_phase1_build_rich_content.py
python src/analysis/build_broader_panel_cache.py
python src/analysis/_cache_matched_panel.py
```

The first two steps reproduce the included `netflix_top10_consolidated.csv` exactly. Re-running the matching on a fresh download reproduces the procedure. The paper's origins also include the manual reviews and the corrections list below, which the included `tmdb_cache.json` and override files already contain.

**TMDB metadata (not redistributed).** The raw TMDB metadata (`data/processed/tmdb_full_metadata.jsonl`) is not redistributed under TMDB's terms. Every analysis in the paper's body runs without it, because the derived content block is included. The appendix analyses listed in the table above need it. `fetch_full_metadata.py` reads the TMDB ids from `data/cache/tmdb_cache.json`, writes the jsonl file, and can be stopped and resumed (about 10,200 records, roughly an hour at 4 requests/s). TMDB records change over time, so a fresh fetch can differ slightly from the snapshot the paper used (collected 2026-03-09, with re-matched titles fetched in September and October 2026). Rebuilding `phase1_rich_content.csv` from a fresh fetch therefore reproduces the pipeline, not necessarily every digit. The fetcher requests each record under the type the matcher recorded, because Netflix lists some single programs (stand-up specials, live events) as TV while TMDB keeps them as movies, and TMDB numbers movies and TV shows separately. Two ids return 404 because TMDB has deleted those records.

**Steam charts.** `src/data/scrape_steam_charts.py` collects the top-seller charts at 20 quarterly dates (February 2021 to November 2025) with Playwright (`pip install playwright && playwright install chromium`) and writes `data/external/steam_raw_quarterly.csv`. Steam publishes regional charts for only some countries and returns the US chart for the rest. `src/data/filter_steam_us_fallback.py` removes every market whose chart matches the US chart at every date and rank:

```bash
mv data/external/steam_raw_quarterly.csv data/external/steam_raw_quarterly_all61_with_us_fallback.csv
python src/data/filter_steam_us_fallback.py     # -> data/external/steam_raw_quarterly.csv (29 markets)
python src/data/fetch_steam_metadata.py         # developer names per game
python src/data/map_steam_developers.py         # developer countries from Wikidata
python src/data/map_steam_developers_advanced.py
python src/data/clean_steam_map.py
python src/data/update_steam_map_manual.py      # manual entries for the remaining developers
```

Both chart files are included, and the filter reproduces the 29-market file byte for byte.

**Dyadic and access inputs.** `prepare_social_connectedness.py` (Meta Social Connectedness Index, the country-country file from [dataforgood.facebook.com](https://dataforgood.facebook.com/dfg/tools/social-connectedness-index) saved as `data/external/social_connectedness_index.csv`), `prepare_language_lexicon_pairs.py` (LexSim 1.0, saved as `data/external/similarities_1.0.tsv` from [ukc.disi.unitn.it/index.php/lexsim](http://ukc.disi.unitn.it/index.php/lexsim/)), `prepare_official_religion_majority.py` (Our World in Data), `prepare_official_immigrant_share.py` (World Bank), and `download_and_process_trade.py` (CEPII Gravity) build the pair tables in `results/`. `src/analysis/compute_gravity_features.py` combines them into `results/gravity_features.csv` for the 59 main-panel origins. It and `prepare_language_lexicon_pairs.py` also read two raw files that are not included: save the REST Countries list ([restcountries.com/v3.1/all?fields=cca2,latlng,languages](https://restcountries.com/v3.1/all?fields=cca2,latlng,languages); only these three fields are used) as `data/external/countries_rest.json`, and the 2015 Hofstede six-dimension scores ([geerthofstede.com](https://geerthofstede.com/research-and-vsm/dimension-data-matrix/)) as `data/external/hofstede_official_2015.csv`. `build_access_proxies.py` builds `data/external/access_proxies.csv` from World Bank WDI and a Netflix price snapshot.

## Origin corrections

Origins come from TMDB matches plus manual reviews (paper §3.2; procedure in Appendix E.4), all recorded in `data/manual/tmdb_manual_overrides.csv`. A co-production country listed in TMDB is kept only when a production company from that country is credited or the country's participation is documented. The corrections list is in `data/manual/origin_ledger_8b135a7/origin_corrections.csv`, together with the two files derived from it: `overrides.csv` (rows appended to the overrides file) and `split_rows.csv` (chart rows of labels shared by several works, moved to a separate title such as `Mother's Day [US]`). The included processed files already have the corrections applied. To regenerate `netflix_top10_with_countries.csv` from them, run `python src/data/apply_tmdb_manual_overrides.py`. `scripts/apply_origin_ledger_splits_2026_10_14.py data/manual/origin_ledger_8b135a7` applies `split_rows.csv` to a consolidated file that does not have the splits yet (for example, one rebuilt from a new Netflix download); it refuses to run twice.

The appendix co-production sensitivity compares the headline results with a version of the data that keeps TMDB's co-production lists as given. The result files of that version are in `results/coprod_sensitivity/work/results/`, and `python scripts/coprod_sensitivity/table.py` rebuilds `results/revision_appendix/coprod_sensitivity.csv` from them. Only these result files are included. Rebuilding the variant data itself needs the raw TMDB metadata.

## Reproduction map (main results)

[`PROVENANCE.md`](PROVENANCE.md) lists the script and result file behind every section, table, and figure. The main entry points:

| Paper item | Script | Output |
|---|---|---|
| Table 2 (upper block) and the FE-shift appendix table | `src/analysis/run_dmain_ladder_mediation.py` | `results/broader_panel/dmain_ladder*.csv`, `dmain_fe_mediation_*.csv` |
| Table 2 (dyadic sensitivity rows) | `src/analysis/run_hit_model_revision.py` (FE, geography, and dyadic rows); `_intrinsic_phase1.py <spec>` (spec 2, 3) then `_intrinsic_phase1_summary.py` (rows with content; it combines the `phase1_intrinsic_spec*.csv` files present, and all six are included) | `results/revision_hit_model/main_block_summary.csv`, `phase1_intrinsic_ladder_summary.csv` |
| Content ladder, franchise-grouped CV, dyadic CI (§4.4, §4.6) | `src/analysis/_intrinsic_phase1.py <spec>` (spec 0–5; specs 4 and 5 need the refetched TMDB metadata), `_intrinsic_phase1_summary.py`, `_intrinsic_phase1_franchise_cv.py <spec>`, `_intrinsic_phase1_franchise_cv_repeated.py` (without the refetched metadata it runs specs 2 and 3 and writes `*_subset.csv` files, leaving the included full files in place) | `results/revision_hit_model/phase1_intrinsic_*` |
| Sustained-hit analysis (§4.7) | `src/analysis/run_sustained_hit_sensitivity.py` (D_main), `run_sustained_sweep.py <cutoff>` (30, 60, 100; the ratio across origin cutoffs) | `results/revision_hit_model/sustained_hit_ladder.csv`, `results/broader_panel/sustained_sweep_*.csv` |
| Origin-genre signatures (§5.2) | `src/analysis/run_carveout_ge10.py`, `run_carveout_bh_fdr.py` (main panel), `run_genre_origin_consumer_interactions.py` (dyadic-control sensitivity); `run_representative_titles.py` (title counts behind the rule that selects the five signatures) | `results/broader_panel/carveout_ge10*.csv`, `results/revision_hit_model/genre_origin_interactions.csv`, `results/revision_appendix/positive_cell_title_counts.csv` |
| Format stratification (§5.3, Table 3) | `src/analysis/run_signature_film_tv_dmain.py` | `results/broader_panel/signature_film_tv_dmain*.csv` |
| Reception signals (§6, Table 4, Figure 1b) and the domestic-share cutoff table | `src/analysis/compute_trend_correlations.py` (proxy global Top-10; hit coverage and lag on foreign global hits) then `compute_domestic_impact.py`; `src/visualization/plot_main_two_panel.py` | `results/trend_metrics.csv`, `results/domestic_impact.csv`, `results/revision_appendix/domestic_share_threshold_sweep.csv`, `figures/main_two_panel.pdf` |
| Steam cross-platform check (§7; one-sided FE models included) | `src/analysis/run_grouped_steam_scope_check.py` | `results/cross_platform_block_decomposition/steam_grouped_scope_*.csv` |
| Access robustness (Appendix C) | `src/analysis/run_fe_baseline_profile.py`, `run_access_proxy_fe_decomposition.py`, `run_access_stratified_robustness.py` | `results/revision_hit_model/access_*` |
| Threshold and carve-out sweeps (Appendix) | `src/analysis/run_threshold_sweep.py`, `run_carveout_sweep.py <cutoff>` (30, 50, 70, 100) | `results/broader_panel/threshold_sweep_*.csv`, `carveout_sweep_*.csv` |
| Leave-top-title refit (Appendix B.4) | `src/analysis/run_representative_titles.py` then `_n6_leave_top_title_main.py` | `results/revision_appendix/representative_titles_per_cell.csv`, `results/broader_panel/leave_top_title_main_panel.csv` |
| Co-production country sensitivity (Appendix E.6) | `scripts/coprod_sensitivity/table.py` | `results/revision_appendix/coprod_sensitivity.csv` |
| Between-pair share of hit variance (§8) and the dyad-collapsed GLM (Appendix) | `src/analysis/run_revision_collapsed_ladder.py` | `results/revision_hit_model/hit_variance_by_pair.csv`, `dyad_model_ladder_summary.csv` |
| Appendix figures (A1, A2, E1) | `src/visualization/plot_revision_diagnostics.py` (Figures A1–A2), `plot_origin_subregion_diversity_map.py` (Figure E1) | `figures/*.pdf` |

`run_revision_top_origin_removal.py` keeps partial results between runs: it skips models already in its summary file, so delete that file to refit from scratch. `_intrinsic_phase1_franchise_cv.py` reads the franchise groups from `data/cache/franchise_group_map.csv`; keep this file, because rebuilding it needs the raw TMDB metadata and a fresh fetch can group titles differently.

## Conventions

- **Panels.** `D_main` = origins with at least 10 resolved titles (59 origins; 1,134,151 title-market observations; 10,205 titles). Models including the dyadic block (CEPII/SCI/colonial-tie features) also run on `D_main` (missing SCI, Hofstede, and LLS values are filled with the panel median). Files prefixed `dmain_` are D_main runs.
- **Model spec.** All logistic fits: L2 logistic regression (scikit-learn lbfgs, `C=4.0`) fit to convergence by `src/analysis/_lr_fit.py` (tol 1e-8; columns that are not 0/1 are scaled by their standard deviation for the fit and the coefficients mapped back; a fit that does not converge raises an error). The statsmodels GLMs also check convergence. Grouped-by-title folds are assigned deterministically (`assign_balanced_title_folds`: titles with hits balance the hit count across folds, titles without hits balance the row count), so held-out folds reproduce exactly.
- **Figures.** All figures are drawn at their printed width with 9-point text and TrueType fonts (`src/visualization/paper_style.py`), as the AAAI-27 author kit requires.
- **Title unit.** A title is one Netflix `show_title`; TV seasons are aggregated to their parent show. The 99 names that appear in both the Film and the TV charts are one title each, labelled with a single category in `cache_key` (`show_title|category`).

## Code license

The source code is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
It grants MIT-style permissions to independent users and excludes Anthropic and related parties as defined in Section 2. The exclusion also applies to derivative works.

## Data licenses and terms

Netflix Top 10 ([netflix.com/tudum/top10](https://www.netflix.com/tudum/top10)) and Steam charts (Valve) under their platform terms; content metadata derived from [TMDB](https://www.themoviedb.org) (this product uses the TMDB API but is not endorsed or certified by TMDB); CEPII Gravity, Meta Social Connectedness Index, Our World in Data, LexSim, and World Bank WDI under their respective open licenses; Netflix prices from [tompec/netflix-prices](https://github.com/tompec/netflix-prices) by [thomas.io](https://www.thomas.io) under CC BY 4.0; Hofstede dimension scores, REST Countries, and the UN M49 regions under their providers' terms; Natural Earth is public domain.

## Citation

If you use these materials, please cite the paper:

```bibtex
@misc{kwak2026crosses,
  title         = {What Crosses Borders on Netflix? Origins, Markets, and Genre Signatures},
  author        = {Kwak, Haewoon},
  year          = {2026},
  eprint        = {2612.04986},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SI},
  note          = {To appear in ICWSM 2027},
  url           = {https://arxiv.org/abs/2612.04986}
}
```
