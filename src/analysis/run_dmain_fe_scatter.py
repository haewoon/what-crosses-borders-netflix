"""Extract centered origin and consumer FE from the D_main FE-only model.

Feeds paper Figure 1(a) (plot_main_two_panel.py). Mirrors the FE-mediation
spec-A fit in run_dmain_ladder_mediation.py exactly (same panel, encoders,
and LogisticRegression settings), so the origin coefficients match
dmain_fe_mediation_per_origin.csv's alpha_FE_only column. Also writes the
consumer-side coefficients, centered within the consumer set.

-> results/broader_panel/dmain_fe_scatter.csv (code, side, fe_centered)

Run: python src/analysis/run_dmain_fe_scatter.py
"""
import sys, time
from pathlib import Path

sys.path.insert(0, "src/analysis")
import numpy as np, pandas as pd

from run_dmain_ladder_mediation import load_dmain, make_lr
from run_hit_model_revision import build_design, make_encoders

OUT = Path("results/broader_panel")


def main():
    t0 = time.time()
    df = load_dmain()
    y = df["hit"].astype(int).to_numpy()
    print(f"D_main: N={len(df):,}, origins={df['origin'].nunique()}, "
          f"consumers={df['consumer'].nunique()}", flush=True)

    encoders = make_encoders(df)
    origin_labels = list(encoders["origin"].categories_[0])
    consumer_labels = list(encoders["consumer"].categories_[0])
    n_o, n_c = len(origin_labels), len(consumer_labels)

    spec_a = {"numeric_cols": [], "include_origin_fe": True, "include_consumer_fe": True}
    x_a, _ = build_design(df, encoders, spec_a)
    m = make_lr().fit(x_a, y)
    coefs = m.coef_[0]
    origin_fe = coefs[0:n_o]
    consumer_fe = coefs[n_o:n_o + n_c]
    assert len(coefs) == n_o + n_c, (len(coefs), n_o, n_c)

    rows = (
        [{"code": c, "side": "origin", "fe_centered": v}
         for c, v in zip(origin_labels, origin_fe - origin_fe.mean())]
        + [{"code": c, "side": "consumer", "fe_centered": v}
           for c, v in zip(consumer_labels, consumer_fe - consumer_fe.mean())]
    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "dmain_fe_scatter.csv", index=False)

    # Sanity check against the saved mediation coefficients.
    ref = pd.read_csv(OUT / "dmain_fe_mediation_per_origin.csv")[["origin", "alpha_FE_only"]]
    chk = out[out["side"] == "origin"].merge(ref, left_on="code", right_on="origin")
    max_dev = float((chk["fe_centered"] - chk["alpha_FE_only"]).abs().max())
    print(f"max |dev| vs dmain_fe_mediation_per_origin: {max_dev:.6f}", flush=True)
    print(out[out.code.isin(['KR','JP','US','IN','ES'])].to_string(index=False), flush=True)
    print(f"Done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
