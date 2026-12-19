
import numpy as np, os
import size_compare as sc
from size_compare import v3
PLAN = {"S64": [("mine", 1), ("mine", 5), ("mine", 20), ("tunnel", 1)],
        "L128": [("mine", 4), ("mine", 20), ("mine", 80), ("tunnel", 2)]}
NDRAW = 8
def tunnels(a, n, rng):
    b = a
    for _ in range(n): b = sc.perturb(b, "tunnel", rng)
    return b
def run(args):
    world, size, z0, x0 = args
    d = np.load(os.path.join(sc.CACHE, world + ".npz")); full = d["codes"]; oy, oz, ox = (int(v) for v in d["origin"])
    dz, dx = sc.SIZES[size]; cube = np.ascontiguousarray(full[:, z0:z0+dz, x0:x0+dx]); origin = (oy, oz+z0, ox+x0)
    if v3.capacity(cube, origin, sc.KEY) < sc.BITS: return []
    s = sc.seed_of("size-compare", world, size, origin, 0)
    bits = np.random.default_rng(s).integers(0, 2, size=sc.BITS)
    task = v3.make_task(cube, origin, sc.KEY, bits)
    stego = v3.apply_swaps(cube, v3.chosen(task, v3.greedy(task, sc.W)))
    rng = np.random.default_rng(s + 99); out = []
    for kind, k in PLAN[size]:
        for r in range(NDRAW):
            b = sc.perturb(stego, f"mine{k}", rng) if kind == "mine" else tunnels(stego, k, rng)
            ber = sc.safe_decode(b, origin, sc.BITS, bits)
            out.append(dict(world=world, size=size, z=origin[1], x=origin[2], kind=kind, k=k, draw=r, ber=ber))
    return out
