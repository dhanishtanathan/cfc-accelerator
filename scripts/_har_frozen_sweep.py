"""One-off: HAR PTQ sweep on the frozen-seed checkpoint for all 6 design
points (dp5/dp6 fill-in; R5-3). Appends to results/har_frozen_sweep.json."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "algorithm"))
import cfc_common as C
import har_common as HC
import har_benchmark as HB
import fixedpoint as fx

Wf = dict(np.load(os.path.join(C.MODELS_DIR, "har_cfc_weights.npz")))
ds = HC.load_dataset()
row = HB.sweep(Wf, ds)
out = {k: {m: round(float(v2), 4) for m, v2 in v.items()}
       if isinstance(v, dict) else v for k, v in row.items()}
print(json.dumps(out, indent=2))
with open(os.path.join(C.RESULTS_DIR, "har_frozen_sweep.json"), "w") as f:
    json.dump(out, f, indent=2)
print("Wrote results/har_frozen_sweep.json")
