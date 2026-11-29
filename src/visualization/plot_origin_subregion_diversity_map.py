"""
World choropleth: each consumer country colored by the number of distinct UN M49-based
origin subregions whose content holds at least 5% of the country's weekly Top-10
slots over the panel period (2021-07-04 to 2026-01-04).

Replaces the link-clustering "overlap-breadth" map (Section 3.3) with a metric
that requires no community-detection machinery while preserving the same
descriptive message: consumer markets receive content from many origin
subregions, not a single regional bloc.

Output: figures/origin_subregion_diversity_world_map.pdf
        results/revision_appendix/origin_subregion_diversity.csv
            (market_subregion = the market's own subregion, for counting markets per subregion)

Subregions (data/external/un_m49_subregion.csv) follow UN M49, except that Latin America
and the Caribbean is split into its three intermediate regions and Australia and New
Zealand and Melanesia are merged into one Oceania subregion.
"""
from pathlib import Path
import zipfile
import tempfile
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style  # noqa: E402

OUT_PDF = Path("figures/origin_subregion_diversity_world_map.pdf")
OUT_CSV = Path("results/revision_appendix/origin_subregion_diversity.csv")
OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

SUBREGION_CSV = "data/external/un_m49_subregion.csv"
RANK_CSV = "data/processed/netflix_top10_with_countries.csv"

SHARE_THRESHOLD = 0.05  # subregion counts as "meaningful" if ≥5% of country's Top-10 slots

# Map a few Netflix-reported names that may differ from Natural Earth
NAME_FIX = {
    "United States": "United States of America",
    "Czech Republic": "Czechia",
    "Réunion": "France",
    "Martinique": "France",
    "Guadeloupe": "France",
    "New Caledonia": "France",
    "Dominican Republic": "Dominican Rep.",
    "Hong Kong": "Hong Kong S.A.R.",
}


def main() -> None:
    print("Loading data...")
    sub_map = pd.read_csv(SUBREGION_CSV).set_index("country_iso2")["un_subregion"].to_dict()
    df = pd.read_csv(RANK_CSV).dropna(subset=["origin_country"])

    # Each Top-10 row: assign origin subregions (set; for co-prod, all listed origins counted)
    def origin_subregions(s):
        out = set()
        for iso in str(s).split(","):
            v = sub_map.get(iso.strip())
            if v is not None:
                out.add(v)
        return out

    df["origin_subregions"] = df["origin_country"].apply(origin_subregions)

    # Per consumer country, build per-subregion slot share
    rows = []
    for consumer, grp in df.groupby("country_name"):
        total_slots = len(grp)
        # For each subregion, count slots where the row's origin set includes that subregion
        sub_counts = {}
        for srs in grp["origin_subregions"]:
            for sr in srs:
                sub_counts[sr] = sub_counts.get(sr, 0) + 1
        n_meaningful = sum(1 for c in sub_counts.values() if c / total_slots >= SHARE_THRESHOLD)
        n_present = len(sub_counts)
        rows.append({
            "country": consumer,
            "market_subregion": sub_map.get(grp["country_iso2"].iloc[0]),
            "n_subregions_present": n_present,
            "n_subregions_meaningful": n_meaningful,
            "total_slots": total_slots,
        })

    diversity = pd.DataFrame(rows).sort_values("n_subregions_meaningful", ascending=False).reset_index(drop=True)
    diversity.to_csv(OUT_CSV, index=False)
    print(f"\nDiversity counts (n_subregions_meaningful, ≥{SHARE_THRESHOLD*100:.0f}%):")
    print(diversity["n_subregions_meaningful"].describe())
    print("\nMarkets per own subregion:")
    print(diversity["market_subregion"].value_counts().to_string())
    print(f"\nTop-5 most diverse:")
    print(diversity.head().to_string(index=False))
    print(f"\nBottom-5:")
    print(diversity.tail().to_string(index=False))

    # Map to NE names
    diversity["country_ne"] = diversity["country"].map(lambda c: NAME_FIX.get(c, c))
    collapsed = (
        diversity.groupby("country_ne")["n_subregions_meaningful"].max().reset_index()
    )

    # Read Natural Earth shapefile
    with tempfile.TemporaryDirectory() as tdir:
        with zipfile.ZipFile("data/external/ne_110m_admin_0_countries.zip") as zf:
            zf.extractall(tdir)
        shp = next(Path(tdir).glob("*.shp"))
        world = gpd.read_file(shp)
    name_field = "NAME" if "NAME" in world.columns else ("name" if "name" in world.columns else "ADMIN")
    merged = world.merge(
        collapsed.rename(columns={"country_ne": name_field}), on=name_field, how="left"
    )
    merged = merged[merged[name_field] != "Antarctica"]

    n_matched = merged["n_subregions_meaningful"].notna().sum()
    print(f"\nMatched {n_matched} of {len(collapsed)} consumer countries to NE shapes")

    # Figure
    paper_style.apply()
    fig, ax = plt.subplots(figsize=(paper_style.COLUMNWIDTH, 1.95))
    cmap = plt.get_cmap("YlGnBu")
    vmin = int(diversity["n_subregions_meaningful"].min())
    vmax = int(diversity["n_subregions_meaningful"].max())
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    unmatched = merged[merged["n_subregions_meaningful"].isna()]
    unmatched.plot(ax=ax, color="#dddddd", edgecolor="white", linewidth=0.2)

    covered = merged[merged["n_subregions_meaningful"].notna()].copy()
    covered["n_subregions_meaningful"] = covered["n_subregions_meaningful"].astype(int)
    covered.plot(
        column="n_subregions_meaningful",
        ax=ax,
        cmap=cmap,
        edgecolor="white",
        linewidth=0.2,
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_xlim(-170, 180)
    ax.set_ylim(-58, 85)
    ax.set_axis_off()

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    ticks = list(range(vmin, vmax + 1))
    cbar = fig.colorbar(
        sm,
        ax=ax,
        orientation="horizontal",
        fraction=0.05,
        pad=0.02,
        shrink=0.8,
        ticks=ticks,
    )
    cbar.set_label(f"Origin subregions with ≥{int(SHARE_THRESHOLD*100)}% of Top-10 slots")

    fig.tight_layout()
    fig.savefig(OUT_PDF, dpi=300)
    print(f"\nSaved: {OUT_PDF}")
    print(f"Saved: {OUT_CSV}")


if __name__ == "__main__":
    main()
