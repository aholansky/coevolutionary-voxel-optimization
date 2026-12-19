import sys, os, time, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stego_variants as sv, vanilla_lib as vl
from run_variants import WORLDS, seed
LIB = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache/vanilla_lib.pkl"), "rb"))
JOBS2 = [("V4c", 0)] if os.environ.get("ONLY_V4C") else [("V3b", 16), ("V3b", 64), ("V3b", 0), ("V4b", 0), ("V4c", 0)]

def shapekeys(a):
    out = []
    for c in sv.buried_blobs(a):
        if len(c) >= 5:
            r = c - c.min(0)
            out.append(hash(tuple(map(tuple, r[np.lexsort(r.T[::-1])]))))
    return sorted(out)

def run_region(args):
    w, size, z0, x0 = args
    full, org = sv.load_world(w)
    a = np.ascontiguousarray(full[:, z0:z0 + size, x0:x0 + size])
    origin = (0, org[1] + z0, org[2] + x0)
    base = dict(world=w, size=size, z=origin[1], x=origin[2])
    rows = []
    for var, bits in JOBS2:
        rng = np.random.default_rng(seed("variants2", w, size, z0, x0, var, bits))
        acts = 0
        if var == "V3b":
            b, acts = vl.v_regen_lib(a, bits, rng, LIB)
        elif var == "V4b":
            b, acts, _ = vl.v_rebuild_lib(a, rng, LIB)
        else:
            b, acts, _ = vl.v_rebuild_matched(a, rng, LIB)
        if b is None:
            rows.append({**base, "variant": var, "payload": bits, "infeasible": True}); continue
        rows.append({**base, "variant": var, "payload": bits, "changed": int((b != a).sum()),
                     "dcoal": int(sv.coal(b).sum() - sv.coal(a).sum()), "acts": acts, **sv.features(b, origin)})
    # decodability check for V2h MAX: the set of buried blob shapes must be invariant
    rng = np.random.default_rng(seed("variants", w, size, z0, x0, "V2h", 0))
    b, acts = sv.v_shift(a, 0, rng, horizontal=True)
    inv = None if b is None else (shapekeys(a) == shapekeys(b))
    rows.append({**base, "variant": "INV_V2h", "payload": 0, "acts": acts, "invariant": inv})
    return rows

if __name__ == "__main__":
    from multiprocessing import Pool
    size = int(sys.argv[1]); out = sys.argv[2]
    U = [(w, size, z, x) for w in WORLDS for z in range(0, 512, size) for x in range(0, 512, size)]
    t = time.perf_counter(); rows = []
    with Pool(4) as p:
        for r in p.imap_unordered(run_region, U, chunksize=1):
            rows += r
    pd.DataFrame(rows).to_csv(out, index=False)
    print(len(rows), round(time.perf_counter() - t))
