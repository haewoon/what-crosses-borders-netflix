"""One-shot cache builder: pickle the matched panel + features for fast reuse."""
import pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_hit_model_revision import (
    assemble_analysis_df, build_title_hit_panel,
    load_full_features, load_raw_netflix,
)

CACHE_PATH = Path("data/cache/matched_panel.pkl")
CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

t0 = time.time()
raw = load_raw_netflix()
feats = load_full_features()
panel = build_title_hit_panel(raw, window_weeks=None, burn_in_weeks=0)
df = assemble_analysis_df(panel, feats, content_df=None)
with CACHE_PATH.open("wb") as f:
    pickle.dump(df, f, protocol=4)
print(f"Cached matched panel: {len(df):,} rows in {time.time()-t0:.1f}s -> {CACHE_PATH}")
