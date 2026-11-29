"""Top pure-origin titles per focal signature cell (Appendix: representative titles).

CB appearances = weekly Top-10 entries across consumer markets excluding the
title's origin. n_titles_in_cell counts every D_main title in the cell, co-productions
included (the unit the interaction model sees); n_pure_titles counts those whose only
listed origin is the focal country.
Writes results/revision_appendix/representative_titles_per_cell.csv and
results/revision_appendix/positive_cell_title_counts.csv (title base of every positive
BH-significant origin x genre interaction, used for the focal-combination rule).
"""
import pickle
import pandas as pd

CELLS = [("KR", "Genre_drama"), ("JP", "Genre_action"), ("JP", "Genre_thriller"), ("JP", "Genre_family"), ("IN", "Genre_thriller"), ("IN", "Genre_drama")]
# Positive interactions that survive BH-FDR in the 36-test grid (Appendix carve-out FDR).
POSITIVE_CELLS = CELLS[:5] + [("JP", "Genre_documentary"), ("KR", "Genre_animation"), ("JP", "Genre_horror"), ("KR", "Genre_adventure"), ("IN", "Genre_horror")]


def main():
    raw = pd.read_csv("data/processed/netflix_top10_with_countries.csv", low_memory=False)
    raw["cache_key"] = raw["show_title"].fillna("") + "|" + raw["category"].fillna("")
    oc = raw["origin_country"].fillna("")
    raw = raw[(oc != "") & (~oc.str.contains(","))]
    rich = pd.read_csv("data/cache/phase1_rich_content.csv").set_index("cache_key")
    with open("data/cache/broader_panel.pkl", "rb") as f:
        panel = pickle.load(f)
    counts = panel.groupby("origin")["cache_key"].nunique()
    dmain_origins = set(counts[counts >= 10].index)
    panel = panel[panel["origin"].isin(dmain_origins)]
    n_origins = panel.groupby("cache_key")["origin"].nunique()
    pure_keys = set(n_origins[n_origins == 1].index)
    rows = []
    for o, g in CELLS:
        keys = rich.index[rich[g] == 1]
        sub = raw[(raw["origin_country"] == o) & raw["cache_key"].isin(keys)]
        cb = sub[sub["country_iso2"] != o].groupby(["cache_key", "category"]).size().sort_values(ascending=False)
        cell_keys = set(panel[(panel["origin"] == o) & panel["cache_key"].isin(keys)]["cache_key"])
        n_cell = len(cell_keys)
        n_pure = len(cell_keys & pure_keys)
        for (k, cat), n in cb.head(3).items():
            also = [c[6:] for c in rich.columns if c.startswith("Genre_") and c != g and rich.loc[k, c] == 1]
            rows.append({"origin": o, "genre": g.replace("Genre_", ""), "title": k.split("|")[0], "category": cat, "cb_appearances": int(n), "n_titles_in_cell": int(n_cell), "n_pure_titles": int(n_pure), "other_genres": ",".join(also)})
    out = pd.DataFrame(rows)
    out.to_csv("results/revision_appendix/representative_titles_per_cell.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))

    base = []
    for o, g in POSITIVE_CELLS:
        keys = set(rich.index[rich[g] == 1])
        d = panel[(panel["origin"] == o) & panel["cache_key"].isin(keys)]
        hits = d[d["hit"] == 1].groupby("cache_key").size().sort_values(ascending=False)
        n_hits = int(hits.sum())
        base.append({
            "origin": o,
            "genre": g.replace("Genre_", ""),
            "focal": (o, g) in CELLS[:5],
            "n_titles": int(d["cache_key"].nunique()),
            "n_pure_titles": len(set(d["cache_key"]) & pure_keys),
            "n_titles_with_hit": int(len(hits)),
            "top3_hit_share": round(hits.head(3).sum() / n_hits, 3) if n_hits else None,
            "coprod_hit_share": round(1 - hits[hits.index.isin(pure_keys)].sum() / n_hits, 3) if n_hits else None,
        })
    base = pd.DataFrame(base)
    base.to_csv("results/revision_appendix/positive_cell_title_counts.csv", index=False)
    print(base.to_string(index=False))


if __name__ == "__main__":
    main()
