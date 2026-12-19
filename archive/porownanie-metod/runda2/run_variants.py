import sys, os, hashlib, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stego_variants as sv

WORLDS = [f"train-{i:03d}" for i in range(1, 9)] + ["validation-001", "validation-002"]
JOBS = [("V0", 16), ("V0", 64), ("V1", 16), ("V1", 64), ("V2", 16), ("V2", 64), ("V2", 0),
        ("V2h", 16), ("V2h", 64), ("V2h", 0), ("V3", 16), ("V3", 64), ("V3", 0), ("V4", 0), ("V5", 0)]

def seed(*p):
    return int.from_bytes(hashlib.sha256(repr(p).encode()).digest()[:8], "big")

def run_region(args):
    w, size, z0, x0 = args
    full, org = sv.load_world(w)
    a = np.ascontiguousarray(full[:, z0:z0 + size, x0:x0 + size])
    origin = (0, org[1] + z0, org[2] + x0)
    rows = []
    base = dict(world=w, size=size, z=origin[1], x=origin[2])
    rows.append({**base, "variant": "cover", "payload": 0, "changed": 0, "dcoal": 0, "acts": 0,
                 **sv.features(a, origin)})
    for var, bits in JOBS:
        rng = np.random.default_rng(seed("variants", w, size, z0, x0, var, bits))
        acts = 0
        if var in ("V0", "V1"):
            b = sv.v_pairs(a, origin, bits, rng, var)
        elif var in ("V2", "V2h"):
            b, acts = sv.v_shift(a, bits, rng, horizontal=(var == "V2h"))
        elif var == "V3":
            b, acts = sv.v_regen(a, bits, rng)
        elif var in ("V4", "V5"):
            b, acts, _ = sv.v_rebuild(a, rng, "ore" if var == "V4" else "eden")
        if b is None:
            rows.append({**base, "variant": var, "payload": bits, "infeasible": True})
            continue
        rows.append({**base, "variant": var, "payload": bits, "changed": int((b != a).sum()),
                     "dcoal": int(sv.coal(b).sum() - sv.coal(a).sum()), "acts": acts,
                     **sv.features(b, origin)})
    return rows

def run_control(args):
    """Natural regions offset by half a region: labelled as a fake 'stego' class."""
    w, size, z0, x0 = args
    full, org = sv.load_world(w)
    a = np.ascontiguousarray(full[:, z0:z0 + size, x0:x0 + size])
    origin = (0, org[1] + z0, org[2] + x0)
    return [dict(world=w, size=size, z=origin[1], x=origin[2], variant="C0", payload=0, changed=0,
                 **sv.features(a, origin))]

if __name__ == "__main__":
    from multiprocessing import Pool
    size = int(sys.argv[1]); out = sys.argv[2]
    U = [(w, size, z, x) for w in WORLDS for z in range(0, 512, size) for x in range(0, 512, size)]
    h = size // 2
    C = [(w, size, z, x) for w in WORLDS for z in range(h, 512 - size + 1, size) for x in range(h, 512 - size + 1, size)]
    t = time.perf_counter(); rows = []
    with Pool(4) as p:
        for r in p.imap_unordered(run_region, U, chunksize=1):
            rows += r
        for r in p.imap_unordered(run_control, C, chunksize=2):
            rows += r
    pd.DataFrame(rows).to_csv(out, index=False)
    print(len(rows), round(time.perf_counter() - t))
