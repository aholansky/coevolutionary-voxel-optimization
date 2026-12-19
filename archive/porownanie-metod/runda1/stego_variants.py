"""Steganographic variants for coal in Minecraft Java 1.21.5 worlds (Y=0..63) and a
method-agnostic feature extractor for steganalysis. In memory only.

Variants (all simulate embedding of random bits; decoding is analysed separately):
  V0  pair swaps, current v3.1 greedy (key order, groups of 4)
  V1  pair swaps restricted to 'tie' pairs (wet-paper approximation)
  V2  shift whole buried blobs by a vector in {-1,0,1}^3 (2 bits/blob)
  V2h same, horizontal shifts only
  V3  regenerate selected buried blobs with a copy of OreFeature (4 bits/blob)
  V4  user's rebuild with rules: remove every buried blob, regenerate the same number
      with OreFeature anywhere in free stone, rules forbid touching anything but stone
  V5  control: like V4 but blobs grown by random face-adjacent growth (statistics only)
"""
import os, sys, math
import numpy as np
from scipy import ndimage

SRC = "/mnt/user-data/uploads/coevolutionary-voxel-optimization/src"
sys.path.insert(0, SRC)
from mcstego import coal_v3 as v3  # noqa: E402

CACHE = "/mnt/user-data/uploads/coevolutionary-voxel-optimization/runs/v3-size-compare/cache"
KEY = "mcstego-dev-key-1"
COAL, DEEP, STONE = v3.COAL, v3.DEEP_COAL, v3.STONE
GRANITE, DIORITE, ANDESITE, TUFF = v3.GRANITE, v3.DIORITE, v3.ANDESITE, v3.TUFF
FACE = ndimage.generate_binary_structure(3, 1)
OFF6 = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])
MARGIN = 2

def coal(a):
    return (a == COAL) | (a == DEEP)

def load_world(w):
    d = np.load(os.path.join(CACHE, w + ".npz"))
    return d["codes"], tuple(int(v) for v in d["origin"])

# ------------------------------------------------------------------ blobs

def blobs(a):
    lab, n = ndimage.label(coal(a), FACE)
    objs = ndimage.find_objects(lab)
    return lab, n, objs

def shell_of(cells, shape):
    """Face-neighbours of a cell set (N,3) that are not in it, clipped to the array."""
    s = set(map(tuple, cells))
    out = set()
    for c in cells:
        for o in OFF6:
            q = (c[0] + o[0], c[1] + o[1], c[2] + o[2])
            if q not in s and 0 <= q[0] < shape[0] and 0 <= q[1] < shape[1] and 0 <= q[2] < shape[2]:
                out.add(q)
    return np.array(sorted(out)) if out else np.empty((0, 3), int)

def inside(cells, shape, m=MARGIN):
    return bool(np.all(cells >= m) and np.all(cells < np.array(shape) - m))

def buried_blobs(a):
    """Blobs of coal_ore only, whose whole face shell is stone, away from the region edge."""
    lab, n, objs = blobs(a)
    out = []
    for i, sl in enumerate(objs, 1):
        cells = np.argwhere(lab[sl] == i) + np.array([s.start for s in sl])
        if not inside(cells, a.shape):
            continue
        if np.any(a[tuple(cells.T)] == DEEP):
            continue
        sh = shell_of(cells, a.shape)
        if len(sh) and np.all(a[tuple(sh.T)] == STONE):
            out.append(cells)
    return out

def can_place(a, cells, ignore=None):
    """New blob may occupy only stone (or cells being vacated) and touch only stone."""
    if not inside(cells, a.shape):
        return False
    ign = set(map(tuple, ignore)) if ignore is not None else set()
    tgt = a[tuple(cells.T)]
    for c, t in zip(map(tuple, cells), tgt):
        if t != STONE and c not in ign:
            return False
    sh = shell_of(cells, a.shape)
    for c, t in zip(map(tuple, sh), a[tuple(sh.T)]):
        if t != STONE and c not in ign:
            return False
    return True

# ------------------------------------------------------------------ OreFeature copy

def ore_shape(rng, origin, size=17):
    """Cell set of one vanilla OreFeature attempt (shape only, before target tests).
    Follows net.minecraft.world.level.levelgen.feature.OreFeature (1.18+)."""
    y0, z0, x0 = origin
    f = rng.random() * math.pi
    g = size / 8.0
    d = x0 + math.sin(f) * g
    e = x0 - math.sin(f) * g
    h = z0 + math.cos(f) * g
    j = z0 - math.cos(f) * g
    l = y0 + int(rng.integers(3)) - 2
    m = y0 + int(rng.integers(3)) - 2
    sph = np.zeros((size, 4))
    for q in range(size):
        r = q / size
        xs = d + r * (e - d); ys = l + r * (m - l); zs = h + r * (j - h)
        v = rng.random() * size / 16.0
        w = ((math.sin(math.pi * r) + 1.0) * v + 1.0) / 2.0
        sph[q] = (xs, ys, zs, w)
    for q in range(size - 1):
        if sph[q, 3] <= 0:
            continue
        for x in range(q + 1, size):
            if sph[x, 3] <= 0:
                continue
            dx, dy, dz = sph[q, :3] - sph[x, :3]
            dv = sph[q, 3] - sph[x, 3]
            if dv * dv > dx * dx + dy * dy + dz * dz:
                if dv > 0:
                    sph[x, 3] = -1.0
                else:
                    sph[q, 3] = -1.0
    cells = set()
    for cx, cy, cz, w in sph:
        if w < 0:
            continue
        for ix in range(math.floor(cx - w), math.floor(cx + w) + 1):
            ax = (ix + 0.5 - cx) / w
            if ax * ax >= 1:
                continue
            for iy in range(math.floor(cy - w), math.floor(cy + w) + 1):
                ay = (iy + 0.5 - cy) / w
                if ax * ax + ay * ay >= 1:
                    continue
                for iz in range(math.floor(cz - w), math.floor(cz + w) + 1):
                    az = (iz + 0.5 - cz) / w
                    if ax * ax + ay * ay + az * az < 1:
                        cells.add((iy, iz, ix))
    return np.array(sorted(cells)) if cells else np.empty((0, 3), int)

def draw_origin(rng, shape):
    """Vanilla start distribution restricted to the region: x,z uniform; y = U[0,96]+U[0,96]."""
    while True:
        y = int(rng.integers(0, 97) + rng.integers(0, 97))
        if MARGIN + 2 <= y < shape[0] - MARGIN - 2:
            break
    z = int(rng.integers(MARGIN + 3, shape[1] - MARGIN - 3))
    x = int(rng.integers(MARGIN + 3, shape[2] - MARGIN - 3))
    return y, z, x

def eden(rng, origin, n):
    cells = [tuple(origin)]; s = {tuple(origin)}
    while len(cells) < n:
        c = cells[int(rng.integers(len(cells)))]
        o = OFF6[int(rng.integers(6))]
        q = (c[0] + o[0], c[1] + o[1], c[2] + o[2])
        if q not in s:
            s.add(q); cells.append(q)
    return np.array(cells)

# ------------------------------------------------------------------ variants

def v_pairs(a, origin, bits, rng, mode):
    if mode == "V0":
        msg = rng.integers(0, 2, size=bits)
        pk = v3.candidate_pairs(a, origin, KEY)
        if len(pk) // 4 < bits:
            return None
        task = v3.make_task(a, origin, KEY, msg)
        return v3.apply_swaps(a, v3.chosen(task, v3.greedy(task, v3.Weights())))
    # V1: ties only, ~bits/2 changes (wet paper approximation)
    import stego_audit as sa
    pk = v3.candidate_pairs(a, origin, KEY)
    do, ds, _, _ = sa.pair_context(a, pk)
    tie = np.flatnonzero(do == ds)
    k = bits // 2
    if len(tie) < bits:          # wet paper codes need roughly as many usable pairs as bits
        return None
    pick = rng.choice(tie, size=k, replace=False)
    return v3.apply_swaps(a, pk[pick])

SHIFTS3 = [np.array(s) for s in np.ndindex(3, 3, 3)]
SHIFTS3 = [s - 1 for s in SHIFTS3 if tuple(s - 1) != (0, 0, 0)]
SHIFTSH = [s for s in SHIFTS3 if s[0] == 0]

def v_shift(a, bits, rng, horizontal=False, kbits=2):
    bl = [c for c in buried_blobs(a) if len(c) >= 5]
    need = math.ceil(bits / kbits) if bits else len(bl)
    if len(bl) < need:
        return None, 0
    b = a.copy()
    order = rng.permutation(len(bl))[:need]
    changed = 0
    for i in order:
        cells = bl[i]
        if rng.random() < 1 / 2 ** kbits:       # current position already encodes the bits
            continue
        opts = SHIFTSH if horizontal else SHIFTS3
        valid = [s for s in opts if can_place(b, cells + s, ignore=cells)]
        # keep only shifts whose (keyed) hash would match: on average 1/2^k of them
        valid = [s for s in valid if rng.random() < 1 / 2 ** kbits] or valid[:0]
        if not valid:
            continue                                  # failure: counted by caller via changes
        s = valid[int(rng.integers(len(valid)))]
        b[tuple(cells.T)] = STONE
        b[tuple((cells + s).T)] = COAL
        changed += 1
    return b, changed

def v_regen(a, bits, rng, kbits=4, tries=400):
    bl = [c for c in buried_blobs(a) if len(c) >= 5]
    need = math.ceil(bits / kbits) if bits else len(bl)
    if len(bl) < need:
        return None, 0
    b = a.copy(); changed = 0
    for i in rng.permutation(len(bl))[:need]:
        cells = bl[i]
        if rng.random() < 1 / 2 ** kbits:
            continue
        c0 = np.round(cells.mean(0)).astype(int)
        for _ in range(tries):
            o = c0 + np.array([1, 0, 0]) + rng.integers(-1, 2, size=3)
            new = ore_shape(rng, tuple(o))
            if len(new) and can_place(b, new, ignore=cells):
                b[tuple(cells.T)] = STONE
                b[tuple(new.T)] = COAL
                changed += 1
                break
    return b, changed

def v_rebuild(a, rng, grower="ore", tries=20000):
    bl = buried_blobs(a)
    b = a.copy()
    for cells in bl:
        b[tuple(cells.T)] = STONE
    placed = 0; t = 0
    sizes = [len(c) for c in bl]
    while placed < len(bl) and t < tries:
        t += 1
        o = draw_origin(rng, b.shape)
        new = ore_shape(rng, o) if grower == "ore" else eden(rng, o, sizes[placed])
        if len(new) and can_place(b, new):
            b[tuple(new.T)] = COAL
            placed += 1
    return b, placed, len(bl)

# ------------------------------------------------------------------ features

def _canon_table():
    """Canonical class of each 2x2x2 binary pattern under the 48 cube symmetries."""
    import itertools
    idx = np.arange(8).reshape(2, 2, 2)
    perms = []
    for p in itertools.permutations(range(3)):
        for flips in itertools.product([False, True], repeat=3):
            t = idx.transpose(p)
            for ax, fl in enumerate(flips):
                if fl:
                    t = np.flip(t, ax)
            perms.append(t.ravel())
    canon = np.zeros(256, int)
    for code in range(256):
        bitsv = np.array([(code >> k) & 1 for k in range(8)])
        best = min(int(sum(int(bitsv[pm[k]]) << k for k in range(8))) for pm in perms)
        canon[code] = best
    uniq = sorted(set(canon))
    return np.array([uniq.index(c) for c in canon]), len(uniq)
CANON, NCLS = _canon_table()

def features(a, origin):
    c = coal(a); n = max(int(c.sum()), 1)
    f = {}
    # degree histograms (coal and stone neighbours of coal)
    k = np.zeros(a.shape, np.int8)
    p = np.pad(c, 1)
    for o in OFF6:
        k += p[1 + o[0]:1 + o[0] + a.shape[0], 1 + o[1]:1 + o[1] + a.shape[1], 1 + o[2]:1 + o[2] + a.shape[2]]
    hc = np.bincount(k[c], minlength=7); hs = np.bincount(k[a == STONE], minlength=7)
    for i in range(7):
        f[f"cdeg{i}"] = hc[i] / n
    for i in range(1, 7):
        f[f"sdeg{i}"] = hs[i] / n
    # 2x2x2 patterns
    ci = c.astype(np.int16)
    code = (ci[:-1, :-1, :-1] | ci[:-1, :-1, 1:] << 1 | ci[:-1, 1:, :-1] << 2 | ci[:-1, 1:, 1:] << 3 |
            ci[1:, :-1, :-1] << 4 | ci[1:, :-1, 1:] << 5 | ci[1:, 1:, :-1] << 6 | ci[1:, 1:, 1:] << 7)
    cnt = np.bincount(CANON[code[code > 0]], minlength=NCLS)
    tot = max(cnt.sum(), 1)
    for i in range(1, NCLS):
        f[f"p2_{i}"] = cnt[i] / tot
    # 3-cell line patterns per axis
    for ax, name in enumerate("yzx"):
        s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s2 = [slice(None)] * 3
        s0[ax] = slice(0, -2); s1[ax] = slice(1, -1); s2[ax] = slice(2, None)
        lc = ci[tuple(s0)] | ci[tuple(s1)] << 1 | ci[tuple(s2)] << 2
        lb = np.bincount(lc.ravel(), minlength=8)
        for i in (2, 3, 5, 7):   # isolated middle, ends, gap, full
            f[f"line_{name}{i}"] = lb[i] / n
    # blob shapes
    lab, nb, objs = blobs(a)
    sizes = np.bincount(lab.ravel())[1:]
    f["blobs_per_coal"] = nb / n
    for q in (10, 25, 50, 75, 90):
        f[f"size_q{q}"] = float(np.percentile(sizes, q)) if nb else 0.0
    f["size_max"] = float(sizes.max()) if nb else 0.0
    edges = [1, 2, 5, 10, 15, 20, 25, 30, 38, 61, 10 ** 6]
    hist = np.histogram(sizes, bins=edges)[0] / max(nb, 1)
    for i, h in enumerate(hist):
        f[f"sizebin{i}"] = h
    el, sa_, ext = [], [], []
    cents = []
    for i, sl in enumerate(objs, 1):
        cells = np.argwhere(lab[sl] == i) + np.array([s.start for s in sl])
        cents.append(cells.mean(0))
        if len(cells) >= 5:
            cv = np.cov((cells - cells.mean(0)).T) + 1e-9 * np.eye(3)
            ev = np.sort(np.linalg.eigvalsh(cv))
            el.append(ev[2] / max(ev[0], 1e-6))
            # surface: coal faces next to non-coal
            ext.append(sorted(int(s.stop - s.start) for s in sl))
    f["elong_mean"] = float(np.mean(np.log(el))) if el else 0.0
    f["elong_sd"] = float(np.std(np.log(el))) if el else 0.0
    ext = np.array(ext) if ext else np.zeros((1, 3))
    for j in range(3):
        f[f"ext{j}_mean"] = float(ext[:, j].mean())
    f["surface_per_coal"] = float((6 * c.sum() - k[c].sum()) / n)
    # nearest neighbour spacing of blob centroids and 1-gaps between different blobs
    if len(cents) > 2:
        from scipy.spatial import cKDTree
        cc = np.array(cents); dd, _ = cKDTree(cc).query(cc, k=2)
        f["nn_mean"] = float(dd[:, 1].mean()); f["nn_q10"] = float(np.percentile(dd[:, 1], 10))
    else:
        f["nn_mean"] = f["nn_q10"] = 0.0
    lp = np.pad(lab, 1)
    mx = np.zeros(a.shape, np.int32); mn = np.full(a.shape, 2 ** 30, np.int32)
    for o in OFF6:
        sl = lp[1 + o[0]:1 + o[0] + a.shape[0], 1 + o[1]:1 + o[1] + a.shape[1], 1 + o[2]:1 + o[2] + a.shape[2]]
        mx = np.maximum(mx, sl); mn = np.minimum(mn, np.where(sl > 0, sl, 2 ** 30))
    gap = (~c) & (mx > 0) & (mn < 2 ** 30) & (mx != mn)
    f["gap1_per_coal"] = gap.sum() / n
    # buried population
    bb = buried_blobs(a)
    bs = np.array([len(x) for x in bb]) if bb else np.zeros(1)
    f["buried_frac"] = len(bb) / max(nb, 1)
    f["buried_coal_frac"] = bs.sum() / n
    f["buried_size_med"] = float(np.median(bs)); f["buried_size_mean"] = float(bs.mean())
    f["buried_size_sd"] = float(bs.std())
    # material context
    near = {}
    for name, code_ in (("granite", GRANITE), ("diorite", DIORITE), ("andesite", ANDESITE), ("tuff", TUFF),
                        ("deepslate", v3.DEEPSLATE), ("air", v3.AIR_CODE), ("water", v3.WATER),
                        ("later", v3.LATER_ORE), ("other", v3.OTHER)):
        m = a == code_
        pm = np.pad(m, 1); cnt_ = np.zeros(a.shape, np.int8)
        for o in OFF6:
            cnt_ += pm[1 + o[0]:1 + o[0] + a.shape[0], 1 + o[1]:1 + o[1] + a.shape[1], 1 + o[2]:1 + o[2] + a.shape[2]]
        near[name] = cnt_
        f[f"coal_near_{name}"] = (c & (cnt_ > 0)).sum() / n
    rock = near["granite"] + near["diorite"] + near["andesite"] + near["tuff"]
    f["stone_holes_in_rock"] = ((a == STONE) & (rock >= 4)).sum() / n
    f["stone_holes_in_later_ore"] = ((a == STONE) & (near["later"] >= 3)).sum() / n
    f["stone_near_later_and_coal"] = ((a == STONE) & (near["later"] > 0) & (k > 0)).sum() / n
    # vertical profile and chunk/Y counts
    prof = c.sum((1, 2)).astype(float)
    for i in range(8):
        f[f"yprof{i}"] = prof[8 * i:8 * i + 8].sum() / n
    _, oz, ox = origin
    cz = (oz + np.arange(a.shape[1])) // 16; cx = (ox + np.arange(a.shape[2])) // 16
    ids = (cz[:, None] - cz.min()) * (cx.max() - cx.min() + 1) + (cx[None, :] - cx.min())
    per = np.stack([np.bincount(ids[layer], minlength=ids.max() + 1) for layer in (a == COAL)])
    f["chunkY_disp"] = float(per.var() / max(per.mean(), 1e-9))
    f["chunkY_zero_frac"] = float((per == 0).mean())
    return f
