"""Build the rich content_df separately and save as CSV (fast, ~10s)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, "src/analysis")

from run_hit_model_revision import (
    build_content_controls,
    load_raw_netflix,
    load_tmdb_lookup,
)

OUT_CSV = Path("data/cache/phase1_rich_content.csv")
OUT_COLS = Path("data/cache/phase1_rich_content_cols.txt")


def main() -> None:
    t0 = time.time()
    raw = load_raw_netflix()
    print(f"raw loaded ({time.time()-t0:.1f}s)")
    cache_to_id, meta_by_id = load_tmdb_lookup()
    print(f"tmdb loaded ({time.time()-t0:.1f}s)")
    content_df, content_cols, _, _ = build_content_controls(raw, cache_to_id, meta_by_id)
    print(f"content built ({time.time()-t0:.1f}s)")

    content_df.to_csv(OUT_CSV, index=False)
    OUT_COLS.write_text("\n".join(content_cols))
    print(f"Wrote {OUT_CSV} ({len(content_df)} rows, {len(content_cols)} cols) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
