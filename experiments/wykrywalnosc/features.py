"""Features and evaluator measurements for the detectability test (run.py).

Region features (E1 analyst), absolute frequencies (E4 statistician), artefact counts
(E2 player) and per-blob features (E3 x-ray). The feature names and formulas are those
of the method-comparison rounds, so all result tables are directly comparable.
Requires NumPy and SciPy.
"""
import numpy as np
from scipy import ndimage

from mcstego.blocks import (  # noqa: F401
    AIR_CODE, ANDESITE, COAL, DEEP_COAL, DEEPSLATE, DIORITE, GRANITE, LATER_ORE, OTHER, STONE, TUFF, WATER,
)

DEEP = DEEP_COAL
FACE = ndimage.generate_binary_structure(3, 1)
OFF6 = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])
MARGIN = 2
ROCK = (GRANITE, DIORITE, ANDESITE, TUFF)
ALLOWED_RELAXED = (STONE,) + ROCK


def coal(a):
    return (a == COAL) | (a == DEEP)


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
                        ("deepslate", DEEPSLATE), ("air", AIR_CODE), ("water", WATER),
                        ("later", LATER_ORE), ("other", OTHER)):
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


def nb_count(mask):
    p = np.pad(mask, 1); out = np.zeros(mask.shape, np.int8)
    for o in OFF6:
        out += p[1 + o[0]:1 + o[0] + mask.shape[0], 1 + o[1]:1 + o[1] + mask.shape[1], 1 + o[2]:1 + o[2] + mask.shape[2]]
    return out


def rock_mask(a):
    return np.isin(a, ROCK)


def blob_list(a):
    lab, n, objs = blobs(a)
    out = []
    for i, sl in enumerate(objs, 1):
        out.append(np.argwhere(lab[sl] == i) + np.array([s.start for s in sl]))
    return out


def carriers_buried(a, minsize=5):
    return [c for c in buried_blobs(a) if len(c) >= minsize]


def is_relaxed(a, cells):
    if not inside(cells, a.shape) or np.any(a[tuple(cells.T)] != COAL):
        return False
    sh = shell_of(cells, a.shape)
    return len(sh) > 0 and np.all(np.isin(a[tuple(sh.T)], ALLOWED_RELAXED))


def local_ctx(b, cells, exclude):
    """Chebyshev distance to nearest other coal (cap 6) and count of other coal within distance 4."""
    lo = np.maximum(cells.min(0) - 6, 0); hi = np.minimum(cells.max(0) + 7, b.shape)
    box = coal(b[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).copy()
    ex = exclude - lo
    ok = np.all((ex >= 0) & (ex < box.shape), 1)
    box[tuple(ex[ok].T)] = False
    oth = np.argwhere(box) + lo
    if not len(oth):
        return 6, 0
    d = np.abs(cells[:, None, :] - oth[None, :, :]).max(2)
    return int(min(d.min(), 6)), int((d.min(0) <= 4).sum())


def artefacts(a):
    """Player evaluator: things a person can notice while mining (absolute counts per region)."""
    st = a == STONE; c = coal(a)
    rock = nb_count(rock_mask(a)); later = nb_count(a == LATER_ORE)
    kc = nb_count(c)
    lab, n, _ = blobs(a)
    sizes = np.bincount(lab.ravel())[1:]
    big = np.isin(lab, np.flatnonzero(sizes >= 5) + 1)
    return {"art_hole_rock": int((st & (rock >= 4)).sum()),
            "art_hole_later": int((st & (later >= 3)).sum()),
            "art_tiny_blobs": int((sizes <= 2).sum()),
            "art_spikes": int((big & (kc == 1)).sum()),
            "art_coal_in_rock": int((c & (rock >= 4)).sum())}


def global_stats(a):
    """Statistician evaluator: absolute frequencies."""
    c = coal(a); vol = a.size / 1e4
    lab, n, _ = blobs(a)
    prof = c.sum((1, 2))
    f = {"g_coal_density": c.sum() / vol, "g_blob_density": n / vol,
         "g_buried_density": len(buried_blobs(a)) / vol}
    for i in range(8):
        f[f"g_yprof{i}"] = prof[8 * i:8 * i + 8].sum() / vol
    return f


def exposed_changes(a, b):
    ch = a != b
    open_ = nb_count((a == AIR_CODE) | (a == WATER)) > 0
    return int(ch.sum()), int((ch & open_).sum())


def blob_feats(b, cells):
    """Miner/x-ray evaluator: one blob and its immediate surroundings."""
    s = set(map(tuple, cells)); n = len(cells)
    kin = np.array([sum((c[0] + o[0], c[1] + o[1], c[2] + o[2]) in s for o in OFF6) for c in s])
    ext = np.sort(cells.max(0) - cells.min(0) + 1)
    f = {"size": n, "e0": ext[0], "e1": ext[1], "e2": ext[2], "fill": n / np.prod(ext),
         "surf": (6 * n - kin.sum()) / n, "ycen": cells[:, 0].mean()}
    for i in range(7):
        f[f"kin{i}"] = float((kin == i).mean())
    if n >= 3:
        ev = np.sort(np.linalg.eigvalsh(np.cov((cells - cells.mean(0)).T) + 1e-6 * np.eye(3)))
        f["ev_ratio1"] = ev[1] / ev[2]; f["ev_ratio0"] = ev[0] / ev[2]
    else:
        f["ev_ratio1"] = f["ev_ratio0"] = 0.0
    d, cnt = local_ctx(b, cells, cells)
    f["ctx_dist"] = d; f["ctx_count"] = cnt
    sh = shell_of(cells, b.shape)
    m = b[tuple(sh.T)] if len(sh) else np.array([STONE])
    for name, codes in (("stone", (STONE,)), ("rock", ROCK), ("open", (AIR_CODE, WATER)),
                        ("later", (LATER_ORE,)), ("deep", (DEEPSLATE,))):
        f[f"sh_{name}"] = float(np.isin(m, codes).mean())
    return f


def touched_blobs(a, b):
    ch = (a != b) & coal(b)
    if not ch.any():
        return []
    lab, n, objs = blobs(b)
    ids = np.unique(lab[ch]); ids = ids[ids > 0]
    out = []
    for i in ids:
        sl = objs[i - 1]
        out.append(np.argwhere(lab[sl] == i) + np.array([s.start for s in sl]))
    return out


def natural_blob_rows(a, rng, cap=60):
    """Natural blobs with their eligibility flags; at most `cap` from the 'all' group per region."""
    car5 = {tuple(map(tuple, c)) for c in [x[np.lexsort(x.T[::-1])] for x in carriers_buried(a)]}
    bur = buried_blobs(a)
    burk = {tuple(map(tuple, x[np.lexsort(x.T[::-1])])) for x in bur}
    rows = []
    allb = blob_list(a)
    pick = set(rng.permutation(len(allb))[:cap].tolist())
    for j, cells in enumerate(allb):
        key = tuple(map(tuple, cells[np.lexsort(cells.T[::-1])]))
        fl = {"b5": key in car5, "ball": key in burk, "r3": len(cells) >= 3 and is_relaxed(a, cells),
              "all": j in pick}
        if any(fl.values()):
            rows.append({**fl, **blob_feats(a, cells)})
    return rows
