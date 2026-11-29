"""Build broader panel cache (no dyadic-feature filter) — used as the body's
analysis-grade panel after the dyadic block was demoted to a sensitivity.

Output: data/cache/broader_panel.pkl
"""
import pickle, sys, time
from pathlib import Path
sys.path.insert(0, "src/analysis")
from run_hit_model_revision import build_title_hit_panel, load_raw_netflix

OUT = Path("data/cache/broader_panel.pkl")

t0 = time.time()
print("Loading raw Netflix...")
raw = load_raw_netflix()
print(f"  raw: {raw.shape}; {time.time()-t0:.0f}s")

print("Building broader panel (no dyadic filter)...")
panel = build_title_hit_panel(raw, window_weeks=None, burn_in_weeks=0)
print(f"  panel: {panel.shape}; origins={panel['origin'].nunique()}, consumers={panel['consumer'].nunique()}, hit rate={panel['hit'].mean():.4f}; {time.time()-t0:.0f}s")

with OUT.open("wb") as f:
    pickle.dump(panel, f)
print(f"  saved {OUT}; {time.time()-t0:.0f}s")
