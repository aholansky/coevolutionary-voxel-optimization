
"""Compare v3.1 coal channel on 64^3 cubes vs 128x64x128 regions, 16 bits each.
In memory only; reads cached code arrays dumped from the worlds (Y=0..63)."""
import sys, os, time, hashlib
import numpy as np
SRC = "/mnt/user-data/uploads/coevolutionary-voxel-optimization/src"
sys.path.insert(0, SRC)
from mcstego import coal_v3 as v3

CACHE = "/mnt/user-data/uploads/coevolutionary-voxel-optimization/runs/v3-size-compare/cache"
KEY = "mcstego-dev-key-1"
BITS = 16
N_MSG = 3
W = v3.Weights()
SIZES = {"S64": (64, 64), "L128": (128, 128)}  # (Z, X) extent; Y = 0..63 always

def phase_keys():
    out = {}; i = 0
    while len(out) < 2:
        k = f"attacker-probe-{i}"; out.setdefault(v3._phase(k), k); i += 1
    return out
PK = phase_keys()

def seed_of(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "big")

def coal_mask(a): return (a == v3.COAL) | (a == v3.DEEP_COAL)

def degree_hist(a):
    c = coal_mask(a); inner = c[1:-1, 1:-1, 1:-1]
    k = np.zeros(inner.shape, np.int8)
    for dy, dz, dx in v3.FACES:
        k += c[1+dy:c.shape[0]-1+dy, 1+dz:c.shape[1]-1+dz, 1+dx:c.shape[2]-1+dx]
    return np.bincount(k[inner], minlength=7)

def pair_features(a, P):
    """Attacker features on the key-free candidate set P (union of both phases)."""
    if not len(P): return np.nan, np.nan
    cells = v3._pair_cells(P)
    c = coal_mask(a)
    ore_first = a[tuple(cells[:, 0].T)] == v3.COAL
    ore = np.where(ore_first[:, None], cells[:, 0], cells[:, 1])
    deg = np.zeros(len(P))
    for dy, dz, dx in v3.FACES:
        deg += c[ore[:, 0]+dy, ore[:, 1]+dz, ore[:, 2]+dx]
    return float(deg.mean()), float(ore_first.mean())

def features(a, P):
    con = v3.axis_contacts(a); h = degree_hist(a); n = int(coal_mask(a).sum())
    deg, low = pair_features(a, P)
    return {"n_coal": n, "c_y": int(con[0]), "c_z": int(con[1]), "c_x": int(con[2]),
            "contacts_per_ore": float(con.sum() / max(n, 1)),
            "x_share": float(con[2] / max(con[1] + con[2], 1)),
            "lonely_frac": float(h[0] / max(h.sum(), 1)),
            "deg1_frac": float(h[1] / max(h.sum(), 1)),
            "mean_deg": float((h * np.arange(7)).sum() / max(h.sum(), 1)),
            "pair_ore_deg": deg, "pair_low_share": low}

def safe_decode(a, origin, length, bits):
    try:
        got = v3.decode(a, origin, KEY, length)
        return float((got != bits).mean())
    except v3.CapacityError:
        return float("nan")

def perturb(a, kind, rng):
    b = a.copy()
    if kind.startswith("mine"):
        k = int(kind[4:])
        idx = np.argwhere(coal_mask(b))
        if len(idx):
            sel = idx[rng.choice(len(idx), size=min(k, len(idx)), replace=False)]
            b[tuple(sel.T)] = v3.AIR_CODE
    elif kind == "tunnel":
        y = int(rng.integers(1, b.shape[0] - 2))
        if rng.integers(2):
            z = int(rng.integers(0, b.shape[1])); b[y:y+2, z, :] = v3.AIR_CODE
        else:
            x = int(rng.integers(0, b.shape[2])); b[y:y+2, :, x] = v3.AIR_CODE
    return b

PERTURB = ["mine1", "mine5", "mine20", "tunnel"]
N_PERT = 4

def run_unit(args):
    world, size, z0, x0 = args
    d = np.load(os.path.join(CACHE, world + ".npz"))
    full = d["codes"]; oy, oz, ox = (int(v) for v in d["origin"])
    dz, dx = SIZES[size]
    cube = np.ascontiguousarray(full[:, z0:z0+dz, x0:x0+dx])
    origin = (oy, oz + z0, ox + x0)
    t = time.perf_counter(); pairs = v3.candidate_pairs(cube, origin, KEY); t_pairs = time.perf_counter() - t
    t = time.perf_counter(); v3.ordered_pairs(cube, origin, KEY); t_order = time.perf_counter() - t
    P = np.vstack([v3.candidate_pairs(cube, origin, PK[0]), v3.candidate_pairs(cube, origin, PK[1])])
    row = {"world": world, "split": world.split("-")[0], "size": size, "z": origin[1], "x": origin[2],
           "voxels": int(cube.size), "pairs": len(pairs), "groups": len(pairs) // v3.GROUP,
           "attacker_pairs": len(P), "t_pairs": t_pairs, "t_order": t_order}
    row.update({"cover_" + k: v for k, v in features(cube, P).items()})
    eps = []
    if row["groups"] >= BITS:
        for m in range(N_MSG):
            s = seed_of("size-compare", world, size, origin, m)
            bits = np.random.default_rng(s).integers(0, 2, size=BITS)
            task = v3.make_task(cube, origin, KEY, bits)
            pol = {}
            t = time.perf_counter(); pol["random"] = v3.random_path(task, s + 1); tr = time.perf_counter() - t
            t = time.perf_counter(); pol["greedy"] = v3.greedy(task, W); tg = time.perf_counter() - t
            t = time.perf_counter(); ex = v3.exact(task, W); te = time.perf_counter() - t
            if ex is not None: pol["exact"] = ex
            times = {"random": tr, "greedy": tg, "exact": te}
            for name, path in pol.items():
                sw = v3.chosen(task, path)
                stego = v3.apply_swaps(cube, sw)
                t = time.perf_counter(); got = v3.decode(stego, origin, KEY, BITS); t_dec = time.perf_counter() - t
                dl = v3.delta(cube, sw)
                e = {"world": world, "split": row["split"], "size": size, "z": origin[1], "x": origin[2],
                     "msg": m, "policy": name, "m_flips": len(task.options),
                     "bit_errors": int((got != bits).sum()),
                     "invariants_ok": bool(v3.same_invariants(cube, stego, origin)),
                     "changed": int((stego != cube).sum()), "J": dl.cost(W), "d8": dl.d8,
                     "hist_l1": int(sum(map(abs, dl.hist))), "dc_y": dl.contacts[0], "dc_z": dl.contacts[1],
                     "dc_x": dl.contacts[2], "t_policy": times[name], "t_decode": t_dec,
                     "t_embed_total": t_pairs + t_order + times[name]}
                e.update({"stego_" + k: v for k, v in features(stego, P).items()})
                if name == "greedy":
                    rng = np.random.default_rng(s + 7)
                    for kind in PERTURB:
                        bers = [safe_decode(perturb(stego, kind, rng), origin, BITS, bits) for _ in range(N_PERT)]
                        arr = np.array(bers, float)
                        e["ber_" + kind] = float(np.where(np.isnan(arr), 0.5, arr).mean())
                        e["ok_" + kind] = float(np.mean(arr == 0))
                        e["lost_" + kind] = float(np.mean(np.isnan(arr)))
                eps.append(e)
    return row, eps

def units(worlds):
    out = []
    for w in worlds:
        for size, (dz, dx) in SIZES.items():
            for z in range(0, 512 - dz + 1, dz):
                for x in range(0, 512 - dx + 1, dx):
                    out.append((w, size, z, x))
    return out
