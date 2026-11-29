"""Longitudinal carve-out analysis: split panel into 6-month windows,
fit FE+content+(KR/JP/IN × top12 genres) interactions in each window,
and report how the carve-out interaction ORs evolve over time.

Uses the main panel (D_main: origins with >=10 resolved titles).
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
KEY_CELLS = [("KR","Genre_drama"), ("JP","Genre_action"), ("JP","Genre_thriller"), ("JP","Genre_family"), ("IN","Genre_thriller")]


def load_panel():
    with open("data/cache/broader_panel.pkl","rb") as f: df = pickle.load(f)
    rich = pd.read_csv("data/cache/phase1_rich_content.csv")
    df = df.merge(rich, on="cache_key", how="left")
    for c in [x for x in rich.columns if x != "cache_key"]: df[c] = df[c].fillna(0)
    title_counts = df.groupby("origin")["cache_key"].nunique()
    keep = title_counts[title_counts>=10].index.tolist()
    df = df[df["origin"].isin(keep)].reset_index(drop=True)
    df["first_week_dt"] = pd.to_datetime(df["first_week"])
    return df


def fit_interactions(df_window, label):
    n = len(df_window)
    olv = sorted(df_window["origin"].unique())
    oi = {o:i for i,o in enumerate(olv)}
    co = df_window["origin"].map(oi).to_numpy().astype(int)
    clv = sorted(df_window["consumer"].unique())
    ci = {c:i for i,c in enumerate(clv)}
    cc = df_window["consumer"].map(ci).to_numpy().astype(int)
    y = df_window["hit"].astype(int).to_numpy()

    parts = []
    parts.append(sparse.csr_matrix((np.ones(n),(np.arange(n),co)), shape=(n,len(olv))))
    parts.append(sparse.csr_matrix((np.ones(n),(np.arange(n),cc)), shape=(n,len(clv))))
    parts.append(sparse.csr_matrix(df_window[TOP12+ADMIN+INTR].astype(float).to_numpy()))
    interaction_names = []
    for o in TARGET:
        if o in olv:
            ind = (df_window["origin"]==o).astype(float).to_numpy().reshape(-1,1)
            for g in TOP12:
                gv = df_window[g].astype(float).to_numpy().reshape(-1,1)
                parts.append(sparse.csr_matrix(ind*gv))
                interaction_names.append(f"{o}_{g}")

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

    rows = []
    for i, name in enumerate(interaction_names):
        idx = n_main + i
        b, s = beta[idx], se[idx]
        OR = np.exp(b); lo = np.exp(b-1.96*s); hi = np.exp(b+1.96*s)
        z = b/s if s>0 else float("nan")
        pval = 2*(1-norm.cdf(abs(z))) if not np.isnan(z) else float("nan")
        rows.append({"window": label, "term": name, "OR": OR, "lo": lo, "hi": hi, "p": pval})
    return rows


def main():
    t0 = time.time()
    df = load_panel()
    print(f"panel: {len(df):,}, {df['origin'].nunique()} origins", flush=True)
    print(f"  date range: {df['first_week_dt'].min()} to {df['first_week_dt'].max()}", flush=True)

    # Define 1-year windows by title's first observed week (default), or 6-month with arg "6m"
    freq = "12MS"
    if len(sys.argv) > 1 and sys.argv[1] == "6m":
        freq = "6MS"
    boundaries = pd.date_range("2021-07-01", "2026-02-01", freq=freq)
    windows = []
    for i in range(len(boundaries)-1):
        start, end = boundaries[i], boundaries[i+1]
        label = f"{start.strftime('%Y-%m')}~{end.strftime('%Y-%m')}"
        sub = df[(df["first_week_dt"] >= start) & (df["first_week_dt"] < end)]
        if len(sub) < 5000:
            continue
        windows.append((label, start, end, sub))
        print(f"  window {label}: {len(sub):,} trials, {sub['origin'].nunique()} origins, {sub['cache_key'].nunique()} titles, hit_rate={sub['hit'].mean():.4f}")

    print(f"\nFitting interactions in {len(windows)} windows...")
    all_rows = []
    for label, start, end, sub in windows:
        ts = time.time()
        try:
            rows = fit_interactions(sub, label)
            for r in rows:
                r["start"] = start; r["end"] = end
                r["n_trials"] = len(sub)
            all_rows.extend(rows)
            print(f"  {label}: done {time.time()-ts:.0f}s (cum {time.time()-t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"  {label}: ERROR {e}")

    res = pd.DataFrame(all_rows)
    suffix = "6mo" if (len(sys.argv) > 1 and sys.argv[1] == "6m") else "1yr"
    res.to_csv(f"results/broader_panel/longitudinal_carveouts_{suffix}.csv", index=False)

    # Pivot to show carve-out cells over time
    print("\n=== Key carve-out cells over 6-month windows ===")
    cell_rows = res[res.apply(lambda r: (r["term"].split("_",1)[0], "Genre_"+r["term"].split("_",2)[2]) in [(o, g) for o,g in KEY_CELLS], axis=1)]
    pivot = cell_rows.pivot_table(index="term", columns="window", values="OR")
    print(pivot.round(2).to_string())
    print(f"\nTotal: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
