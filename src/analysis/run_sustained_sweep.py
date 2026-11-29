"""Sustained-hit ladder sweep across percentile cutoffs."""
import sys, pickle, time, warnings
sys.path.insert(0, "src/analysis")
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
warnings.filterwarnings("ignore")

TOP12 = ["Genre_drama","Genre_comedy","Genre_thriller","Genre_crime","Genre_action","Genre_romance","Genre_mystery","Genre_adventure","Genre_family","Genre_animation","Genre_horror","Genre_documentary"]
ADMIN = ["Content_Is_TV","Content_Age_Years","Content_Release_Date_Missing"]
INTR = ["Content_Has_Runtime","Content_Runtime","Content_Is_Franchise","Content_N_Spoken_Langs"]


def main():
    cutoff_pct = int(sys.argv[1])
    t0 = time.time()
    raw = pd.read_csv("data/processed/netflix_top10_with_countries.csv", parse_dates=["week"])
    # weeks on the list per (title, market); a title is one show name (the panel's "title" column)
    weeks_in = raw.groupby(["show_title","country_iso2"])["week"].nunique().reset_index()
    weeks_in.rename(columns={"show_title":"title","week":"weeks","country_iso2":"consumer"}, inplace=True)

    with open("data/cache/broader_panel.pkl","rb") as f: df = pickle.load(f)
    rich = pd.read_csv("data/cache/phase1_rich_content.csv")
    df = df.merge(rich, on="cache_key", how="left")
    for c in [x for x in rich.columns if x != "cache_key"]: df[c] = df[c].fillna(0)
    df = df.merge(weeks_in, on=["title","consumer"], how="left")
    df["weeks"] = df["weeks"].fillna(0)
    df["s4"] = (df["weeks"]>=4).astype(int)

    title_counts = df.groupby("origin")["cache_key"].nunique().sort_values(ascending=False)
    n_keep = max(1, round(len(title_counts) * cutoff_pct / 100))
    keep = title_counts.head(n_keep).index.tolist()
    df = df[df["origin"].isin(keep)].reset_index(drop=True)
    print(f"cutoff={cutoff_pct}%, n_origins={len(keep)}, N={len(df):,}", flush=True)

    n = len(df)
    olv = sorted(df["origin"].unique())
    oi = {o:i for i,o in enumerate(olv)}
    co = df["origin"].map(oi).to_numpy().astype(int)
    clv = sorted(df["consumer"].unique())
    ci = {c:i for i,c in enumerate(clv)}
    cc = df["consumer"].map(ci).to_numpy().astype(int)

    X1 = sparse.csr_matrix((np.ones(n),(np.arange(n),co)), shape=(n,len(olv)))
    X2 = sparse.csr_matrix((np.ones(n),(np.arange(n),cc)), shape=(n,len(clv)))
    X_fe = sparse.hstack([X1, X2], format="csr")
    X_fc = sparse.hstack([X1, X2, sparse.csr_matrix(df[TOP12+ADMIN+INTR].astype(float).to_numpy())], format="csr")

    groups = df["cache_key"].values
    gkf = GroupKFold(n_splits=3)
    folds = list(gkf.split(np.zeros(len(df)), df["hit"].values, groups=groups))

    results = []
    for spec_label, X in [("FE_only", X_fe), ("FE_content", X_fc)]:
        for outcome_label in ["hit", "s4"]:
            y = df[outcome_label].astype(int).to_numpy()
            aucs = []
            for tr, te in folds:
                lr = ConvergedLR()
                lr.fit(X[tr], y[tr])
                aucs.append(roc_auc_score(y[te], lr.predict_proba(X[te])[:,1]))
            results.append({"cutoff":cutoff_pct, "spec":spec_label, "outcome":outcome_label, "auc": float(np.mean(aucs))})

    res_df = pd.DataFrame(results)
    pivot = res_df.pivot_table(index="spec", columns="outcome", values="auc")
    print(f"\n3-fold AUC (cutoff={cutoff_pct}%):")
    print(pivot.to_string())
    print(f"\nGain (FE+content - FE_only): hit={pivot.loc['FE_content','hit']-pivot.loc['FE_only','hit']:+.4f}, s4={pivot.loc['FE_content','s4']-pivot.loc['FE_only','s4']:+.4f}")
    print(f"Gain ratio (s4 / hit): {(pivot.loc['FE_content','s4']-pivot.loc['FE_only','s4']) / (pivot.loc['FE_content','hit']-pivot.loc['FE_only','hit']):.2f}x")

    res_df.to_csv(f"results/broader_panel/sustained_sweep_{cutoff_pct}.csv", index=False)
    print(f"  total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
