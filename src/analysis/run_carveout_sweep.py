"""Genre × origin interaction sweep across percentile cutoffs.

For each cutoff, fit FE+content+(KR/JP/IN × top12 genres) and report key interaction ORs.
"""
import sys, pickle, time, warnings
sys.path.insert(0, "src/analysis")
import numpy as np, pandas as pd
from scipy import sparse
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from _lr_fit import ConvergedLR
warnings.filterwarnings("ignore")

TOP12 = ["Genre_drama","Genre_comedy","Genre_thriller","Genre_crime","Genre_action","Genre_romance","Genre_mystery","Genre_adventure","Genre_family","Genre_animation","Genre_horror","Genre_documentary"]
ADMIN = ["Content_Is_TV","Content_Age_Years","Content_Release_Date_Missing"]
INTR = ["Content_Has_Runtime","Content_Runtime","Content_Is_Franchise","Content_N_Spoken_Langs"]
TARGET = ["KR","JP","IN"]
KEY_GENRES = ["Genre_drama","Genre_action","Genre_thriller","Genre_family","Genre_animation"]


def main():
    cutoff_pct = int(sys.argv[1])  # 30, 50, 70, 100
    t0 = time.time()
    with open("data/cache/broader_panel.pkl","rb") as f: df = pickle.load(f)
    rich = pd.read_csv("data/cache/phase1_rich_content.csv")
    df = df.merge(rich, on="cache_key", how="left")
    for c in [x for x in rich.columns if x != "cache_key"]: df[c] = df[c].fillna(0)
    title_counts = df.groupby("origin")["cache_key"].nunique().sort_values(ascending=False)
    n_total = len(title_counts)
    n_keep = max(1, round(n_total * cutoff_pct / 100))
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
    y = df["hit"].astype(int).to_numpy()

    parts = []
    parts.append(sparse.csr_matrix((np.ones(n),(np.arange(n),co)), shape=(n,len(olv))))
    parts.append(sparse.csr_matrix((np.ones(n),(np.arange(n),cc)), shape=(n,len(clv))))
    parts.append(sparse.csr_matrix(df[TOP12+ADMIN+INTR].astype(float).to_numpy()))
    interaction_names = []
    interactions_present = []
    for o in TARGET:
        if o in olv:
            ind = (df["origin"]==o).astype(float).to_numpy().reshape(-1,1)
            for g in TOP12:
                gv = df[g].astype(float).to_numpy().reshape(-1,1)
                parts.append(sparse.csr_matrix(ind*gv))
                interaction_names.append(f"{o}_{g}")
                interactions_present.append(o)
    X = sparse.hstack(parts, format="csr")

    lr = ConvergedLR()
    lr.fit(X, y)
    beta = lr.coef_.ravel()
    p = 1.0/(1.0+np.exp(-(X@beta+lr.intercept_[0])))
    w = p*(1-p)
    XtWX = (X.multiply(w[:,None])).T @ X
    XtWX = XtWX.toarray()
    np.fill_diagonal(XtWX, XtWX.diagonal()+1.0/4.0)
    cov = np.linalg.inv(XtWX)
    se = np.sqrt(np.diag(cov))

    n_main = X.shape[1] - len(interaction_names)
    print(f"\n--- cutoff={cutoff_pct}% (n={len(keep)} origins) ---")
    rows = []
    for i, name in enumerate(interaction_names):
        idx = n_main + i
        b, s = beta[idx], se[idx]
        z = b/s if s>0 else float("nan")
        pval = 2*(1-norm.cdf(abs(z))) if not np.isnan(z) else float("nan")
        OR = np.exp(b); lo = np.exp(b-1.96*s); hi = np.exp(b+1.96*s)
        rows.append({"cutoff": cutoff_pct, "term": name, "OR": OR, "lo": lo, "hi": hi, "p": pval})

    res = pd.DataFrame(rows)
    res.to_csv(f"results/broader_panel/carveout_sweep_{cutoff_pct}.csv", index=False)
    for o in TARGET:
        print(f"\n{o}:")
        sub = res[res["term"].str.startswith(f"{o}_")]
        sub_sorted = sub.copy()
        sub_sorted["abs_logOR"] = np.abs(np.log(sub_sorted["OR"]))
        sub_sorted = sub_sorted.sort_values("abs_logOR", ascending=False)
        for _, r in sub_sorted.head(5).iterrows():
            sig = "*" if r["p"]<0.05 else " "
            g = r["term"].split("_",1)[1].replace("Genre_","")
            print(f"  {sig} {g:15s} OR={r['OR']:.2f} [{r['lo']:.2f},{r['hi']:.2f}] p={r['p']:.3g}")

    print(f"\nTotal: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
