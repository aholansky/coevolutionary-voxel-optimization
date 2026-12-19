import sys, os, time, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stego_variants as sv, methods2 as m2
from run_variants import WORLDS, seed

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = pickle.load(open(os.path.join(HERE, ".cache/vanilla_lib.pkl"), "rb"))
METHODS = ["V2h", "V2h-far", "V2h-cost", "V2h-relax", "V2h-relax-far", "ROT", "ROT+V2h",
           "DEL", "ADD", "GROW", "LSB", "V0", "V3b", "V4c"]
PAYLOADS = [16, 64, 0]
INV = {"V2h": "b5", "V2h-far": "b5", "V2h-cost": "b5", "ROT": "b5", "ROT+V2h": "b5",
       "V2h-relax": "r3", "V2h-relax-far": "r3"}

def region_row(a, b, origin):
    return {**sv.features(b, origin), **m2.global_stats(b), **m2.artefacts(b)}

def run_region(args):
    w, size, z0, x0 = args
    full, org = sv.load_world(w)
    a = np.ascontiguousarray(full[:, z0:z0 + size, x0:x0 + size])
    origin = (0, org[1] + z0, org[2] + x0)
    base = dict(world=w, size=size, z=origin[1], x=origin[2])
    regs = [{**base, "method": "cover", "payload": 0, **region_row(a, a, origin)}]
    rng0 = np.random.default_rng(seed("nat", w, size, z0, x0))
    blobs = [{**base, "method": "natural", "payload": 0, **r} for r in m2.natural_blob_rows(a, rng0)]
    for meth in METHODS:
        for bits in PAYLOADS:
            if meth == "V4c" and bits:
                continue
            if meth == "V0" and not bits:
                continue
            rng = np.random.default_rng(seed("m2", w, size, z0, x0, meth, bits))
            t = time.perf_counter()
            b, done, acts = m2.run_method(meth, a, origin, bits, rng, LIB)
            ms = 1000 * (time.perf_counter() - t)
            row = {**base, "method": meth, "payload": bits, "ms": ms}
            if b is None:
                regs.append({**row, "infeasible": True, "bits_done": done}); continue
            ch, exp_ = m2.exposed_changes(a, b)
            row.update(infeasible=False, bits_done=done, acts=acts, changed=ch, exposed=exp_,
                       dcoal=int(sv.coal(b).sum() - sv.coal(a).sum()))
            if meth in INV and bits == 0:
                row["invariant"] = m2.carrier_keys(a, INV[meth]) == m2.carrier_keys(b, INV[meth])
            regs.append({**row, **region_row(a, b, origin)})
            tb = m2.touched_blobs(a, b)
            if len(tb) > 60:
                tb = [tb[i] for i in rng.permutation(len(tb))[:60]]
            blobs += [{**base, "method": meth, "payload": bits, **m2.blob_feats(b, c)} for c in tb]
    return regs, blobs

if __name__ == "__main__":
    from multiprocessing import Pool
    size = int(sys.argv[1]); out = sys.argv[2]
    U = [(w, size, z, x) for w in WORLDS for z in range(0, 512, size) for x in range(0, 512, size)]
    if len(sys.argv) > 3:
        U = U[:int(sys.argv[3])]
    t = time.perf_counter(); R = []; B = []
    with Pool(4) as p:
        for r, bl in p.imap_unordered(run_region, U, chunksize=1):
            R += r; B += bl
    pd.DataFrame(R).to_csv(out + "_regions.csv", index=False)
    pd.DataFrame(B).to_csv(out + "_blobs.csv", index=False)
    print(len(R), len(B), round(time.perf_counter() - t))
