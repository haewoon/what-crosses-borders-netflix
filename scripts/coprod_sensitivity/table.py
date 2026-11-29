"""Appendix co-production sensitivity: headline results with audited origins (results/) and with TMDB's co-production
country lists (results/coprod_sensitivity/work/results/, built by rerunning the pipeline on that version of the data).

Both data versions use the same origin corrections list except for co-production country sets: the audited version
drops a listed co-production country that no credited production company supports; the TMDB version keeps TMDB's list.
Reads, in each results folder:
  broader_panel/dmain_ladder.csv, dmain_fe_mediation_summary.csv, dmain_fe_mediation_per_origin.csv  (run_dmain_ladder_mediation.py)
  revision_hit_model/phase1_intrinsic_spec2.csv, phase1_intrinsic_spec3.csv                           (_intrinsic_phase1.py 2, 3)
  broader_panel/carveout_ge10.csv                                                                    (run_carveout_ge10.py; BH as run_carveout_bh_fdr.py)
  broader_panel/signature_film_tv_dmain.csv                                                          (run_signature_film_tv_dmain.py)
  revision_hit_model/sustained_hit_ladder.csv                                                        (run_sustained_hit_sensitivity.py)
Writes results/revision_appendix/coprod_sensitivity.csv. Run from the repo root:
  .venv/bin/python scripts/coprod_sensitivity/table.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

VERSIONS = {"audited": Path("results"), "tmdb_coprod": Path("results/coprod_sensitivity/work/results")}
OUT = Path("results/revision_appendix/coprod_sensitivity.csv")
FOCAL = [("KR", "drama"), ("JP", "action"), ("JP", "thriller"), ("JP", "family"), ("IN", "thriller")]
SHIFT_ORIGINS = ["KR", "JP", "IN", "CN"]


def rows(base: Path):
    out = []
    add = lambda block, item, value, detail="": out.append({"block": block, "item": item, "value": value, "detail": detail})
    lad = pd.read_csv(base / "broader_panel/dmain_ladder.csv").set_index("spec")
    med = pd.read_csv(base / "broader_panel/dmain_fe_mediation_summary.csv").iloc[0]
    add("D_main", "origins", int(med.n_origins))
    add("D_main", "observations", int(med.n_trials))
    for spec in ["origin_FE_only", "consumer_FE_only", "FE_only", "FE_intrinsic"]:
        add("D_main ladder", f"AUC {spec}", lad.loc[spec, "auc_mean"], f"sd {lad.loc[spec, 'auc_sd']:.4f}")
    add("D_main ladder", "content gain", lad.loc["FE_intrinsic", "auc_mean"] - lad.loc["FE_only", "auc_mean"])
    s2 = pd.read_csv(base / "revision_hit_model/phase1_intrinsic_spec2.csv").iloc[0]
    s3 = pd.read_csv(base / "revision_hit_model/phase1_intrinsic_spec3.csv").iloc[0]
    add("Dyadic (D_main)", "AUC FE+content", s2.mean_auc, f"sd {s2.std_auc:.4f}")
    add("Dyadic (D_main)", "AUC FE+content+dyadic", s3.mean_auc, f"sd {s3.std_auc:.4f}")
    add("Dyadic (D_main)", "dyadic lift", s3.mean_auc - s2.mean_auc)
    add("FE shift", "Spearman FE-only vs FE+content", med.spearman_rho)
    per = pd.read_csv(base / "broader_panel/dmain_fe_mediation_per_origin.csv").set_index("origin")
    for o in SHIFT_ORIGINS:
        add("FE shift", f"{o} shift", per.loc[o, "alpha_FE_intrinsic"] - per.loc[o, "alpha_FE_only"],
            f"{per.loc[o, 'alpha_FE_only']:+.3f} -> {per.loc[o, 'alpha_FE_intrinsic']:+.3f}")
    c = pd.read_csv(base / "broader_panel/carveout_ge10.csv")
    c["p_bh"] = multipletests(c["p"], alpha=0.05, method="fdr_bh")[1]
    c = c.set_index("term")
    add("Signatures", "BH q=0.05 survivors / positive", f"{int((c.p_bh < 0.05).sum())} / {int(((c.p_bh < 0.05) & (c.OR > 1)).sum())}")
    for o, g in FOCAL:
        r = c.loc[f"{o}_Genre_{g}"]
        add("Signatures", f"{o} x {g}", r.OR, f"[{r.lo:.3f}, {r.hi:.3f}] BH p {r.p_bh:.2g}")
    ft = pd.read_csv(base / "broader_panel/signature_film_tv_dmain.csv")
    for o, g in FOCAL:
        for stratum in ["Film", "TV"]:
            r = ft[(ft.origin == o) & (ft.genre == f"Genre_{g}") & (ft.stratum == stratum)]
            if len(r) and pd.notna(r.OR.iloc[0]):   # empty strata are written as missing
                r = r.iloc[0]
                add("Format strata", f"{o} x {g} {stratum}", r.OR, f"[{r.OR_low:.3f}, {r.OR_high:.3f}] p {r.p:.2g}")
    ss = pd.read_csv(base / "revision_hit_model/sustained_hit_ladder.csv").set_index(["spec", "outcome"]).auc_mean
    g1 = ss["FE_intrinsic", "hit"] - ss["FE_only", "hit"]
    g4 = ss["FE_intrinsic", "sustained_hit"] - ss["FE_only", "sustained_hit"]
    add("Sustained hits (D_main)", "content gain, binary", g1)
    add("Sustained hits (D_main)", "content gain, >= 4 weeks", g4)
    add("Sustained hits (D_main)", "gain ratio", g4 / g1)
    return pd.DataFrame(out)


def main():
    t = None
    for name, base in VERSIONS.items():
        r = rows(base).rename(columns={"value": name, "detail": f"{name}_detail"})
        t = r if t is None else t.merge(r, on=["block", "item"], how="left")   # keeps the audited row order
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT, index=False)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
    with pd.option_context("display.width", 250, "display.max_colwidth", 40):
        print(t.assign(audited=t.audited.map(fmt), tmdb_coprod=t.tmdb_coprod.map(fmt)).to_string(index=False))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
