"""Round 2: refinements of V2h and simple/naive alternatives, plus evaluator-specific measurements.
Experimental only; does not touch project code.

Embedding is simulated: every carrier holds k bits given by a keyed hash of its final state. A carrier
already matching (prob 1/2^k) costs nothing; otherwise each valid alternative matches with prob 1/2^k
and one matching alternative is used; a carrier with no matching alternative is skipped (wet paper).
Payload 0 means MAX (all carriers).
"""
import math
import numpy as np
from scipy import ndimage
import stego_variants as sv
import vanilla_lib as vl

STONE, COAL = sv.STONE, sv.COAL
ROCK = (sv.GRANITE, sv.DIORITE, sv.ANDESITE, sv.TUFF)
ALLOWED_RELAXED = (sv.STONE,) + ROCK
OFF6 = sv.OFF6

# ------------------------------------------------------------------ neighbour counts

def nb_count(mask):
    p = np.pad(mask, 1); out = np.zeros(mask.shape, np.int8)
    for o in OFF6:
        out += p[1 + o[0]:1 + o[0] + mask.shape[0], 1 + o[1]:1 + o[1] + mask.shape[1], 1 + o[2]:1 + o[2] + mask.shape[2]]
    return out

def rock_mask(a):
    return np.isin(a, ROCK)

# ------------------------------------------------------------------ carriers

def blob_list(a):
    lab, n, objs = sv.blobs(a)
    out = []
    for i, sl in enumerate(objs, 1):
        out.append(np.argwhere(lab[sl] == i) + np.array([s.start for s in sl]))
    return out

def carriers_buried(a, minsize=5):
    return [c for c in sv.buried_blobs(a) if len(c) >= minsize]

def is_relaxed(a, cells):
    if not sv.inside(cells, a.shape) or np.any(a[tuple(cells.T)] != COAL):
        return False
    sh = sv.shell_of(cells, a.shape)
    return len(sh) > 0 and np.all(np.isin(a[tuple(sh.T)], ALLOWED_RELAXED))

def carriers_relaxed(a, minsize=3):
    return [c for c in blob_list(a) if len(c) >= minsize and is_relaxed(a, c)]

# ------------------------------------------------------------------ placement rules

def can_place_relaxed(b, new, old):
    """Relaxed rule: new cells only on stone (or vacated cells), new shell only stone/rock (or vacated),
    and no vacated cell may become a stone hole (>=3 rock faces)."""
    if not sv.inside(new, b.shape):
        return False
    olds = set(map(tuple, old)); news = set(map(tuple, new))
    for c in map(tuple, new):
        if c not in olds and b[c] != STONE:
            return False
    sh = sv.shell_of(new, b.shape)
    for c in map(tuple, sh):
        if c not in olds and b[c] not in ALLOWED_RELAXED:
            return False
    for c in olds - news:
        r = 0
        for o in OFF6:
            q = (c[0] + o[0], c[1] + o[1], c[2] + o[2])
            if q in news:
                continue
            if 0 <= q[0] < b.shape[0] and 0 <= q[1] < b.shape[1] and 0 <= q[2] < b.shape[2] and b[q] in ROCK:
                r += 1
        if r >= 3:
            return False
    return True

def strict(b, new, old):
    return sv.can_place(b, new, ignore=old)

# ------------------------------------------------------------------ alternatives

SH1 = [np.array([0, dz, dx]) for dz in (-1, 0, 1) for dx in (-1, 0, 1) if (dz, dx) != (0, 0)]
SH2 = [np.array([0, dz, dx]) for dz in range(-2, 3) for dx in range(-2, 3) if (dz, dx) != (0, 0)]

def alt_shift(shifts):
    def f(b, cells):
        return [cells + s for s in shifts]
    return f

def _xz_transforms(rel):
    y, z, x = rel[:, 0], rel[:, 1], rel[:, 2]
    return [np.stack([y, x, -z], 1), np.stack([y, -z, -x], 1), np.stack([y, -x, z], 1),
            np.stack([y, -z, x], 1), np.stack([y, z, -x], 1),
            np.stack([y, x, z], 1), np.stack([y, -x, -z], 1)]

def alt_rot(b, cells):
    c0 = np.round(cells.mean(0)).astype(int)
    rel = cells - c0
    key0 = set(map(tuple, cells))
    out = []
    for t in _xz_transforms(rel):
        new = t + c0
        if set(map(tuple, new)) != key0:
            out.append(new)
    return out

# ------------------------------------------------------------------ local cost (V2hC)

def local_ctx(b, cells, exclude):
    """Chebyshev distance to nearest other coal (cap 6) and count of other coal within distance 4."""
    lo = np.maximum(cells.min(0) - 6, 0); hi = np.minimum(cells.max(0) + 7, b.shape)
    box = sv.coal(b[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).copy()
    ex = exclude - lo
    ok = np.all((ex >= 0) & (ex < box.shape), 1)
    box[tuple(ex[ok].T)] = False
    oth = np.argwhere(box) + lo
    if not len(oth):
        return 6, 0
    d = np.abs(cells[:, None, :] - oth[None, :, :]).max(2)
    return int(min(d.min(), 6)), int((d.min(0) <= 4).sum())

def cost_ctx(b, old, new):
    d0, n0 = local_ctx(b, old, old)
    d1, n1 = local_ctx(b, new, old)
    return abs(d1 - d0) + 0.25 * abs(n1 - n0)

# ------------------------------------------------------------------ generic carrier embedding

def embed_carriers(a, carriers, alts, rule, k, bits, rng, cost=None):
    b = a.copy(); done = 0; acts = 0
    for i in rng.permutation(len(carriers)):
        if bits and done >= bits:
            break
        cells = carriers[i]
        if rng.random() < 1 / 2 ** k:
            done += k; continue
        valid = [n for n in alts(b, cells) if rule(b, n, cells)]
        match = [n for n in valid if rng.random() < 1 / 2 ** k]
        if not match:
            continue
        if cost is not None:
            n = min(match, key=lambda m: cost(b, cells, m))
        else:
            n = match[int(rng.integers(len(match)))]
        b[tuple(cells.T)] = STONE
        b[tuple(n.T)] = COAL
        done += k; acts += 1
    if bits and done < bits:
        return None, done, acts
    return b, done, acts

# ------------------------------------------------------------------ simple / naive methods

def m_delete(a, bits, rng):
    """DEL: bit = keyed parity of each buried blob, a mismatching blob is deleted (receiver skips it)."""
    car = carriers_buried(a)
    b = a.copy(); done = 0; acts = 0
    for i in rng.permutation(len(car)):
        if bits and done >= bits:
            break
        if rng.random() < 0.5:
            done += 1
        else:
            b[tuple(car[i].T)] = STONE; acts += 1
    if bits and done < bits:
        return None, done, acts
    return b, done, acts

def m_add(a, bits, rng, lib, kbits=4):
    """ADD: insert vanilla-library blobs into free stone (strict buried rule); 4 bits per added blob
    (keyed hash of its position). MAX = as many blobs as there are buried carriers."""
    n = math.ceil(bits / kbits) if bits else len(carriers_buried(a))
    b = a.copy(); placed = 0
    for _ in range(n):
        new = vl.place_from_lib(b, rng, lib, tries=2000)
        if new is None:
            break
        b[tuple(new.T)] = COAL; placed += 1
    if placed < n:
        return None, placed * kbits, placed
    return b, placed * kbits, placed

def m_grow(a, bits, rng):
    """GROW: bit = parity of blob size; mismatch -> add one stone cell next to the blob or remove one
    leaf cell (keeping size >= 5 and the buried rule)."""
    car = carriers_buried(a, 6)
    b = a.copy(); done = 0; acts = 0
    for i in rng.permutation(len(car)):
        if bits and done >= bits:
            break
        cells = car[i]
        if rng.random() < 0.5:
            done += 1; continue
        s = set(map(tuple, cells))
        ok = False
        if rng.random() < 0.5:   # grow
            cand = [q for q in map(tuple, sv.shell_of(cells, b.shape)) if b[q] == STONE]
            rng.shuffle(cand)
            for q in cand:
                new = np.vstack([cells, np.array(q)[None]])
                if sv.can_place(b, new, ignore=cells):
                    b[q] = COAL; ok = True; break
        else:                    # shrink: remove a cell with exactly one in-blob neighbour
            leaves = [c for c in s if sum((c[0] + o[0], c[1] + o[1], c[2] + o[2]) in s for o in OFF6) == 1]
            if leaves:
                q = leaves[int(rng.integers(len(leaves)))]
                # the vacated cell must not create a hole: it sits in stone by the buried rule
                b[q] = STONE; ok = True
        if ok:
            done += 1; acts += 1
    if bits and done < bits:
        return None, done, acts
    return b, done, acts

def m_lsb(a, bits, rng):
    """LSB (naive): per bit, with prob 1/2 turn a random fully stone-enclosed stone cell into coal."""
    n = bits if bits else 256
    st = (a == STONE) & (nb_count(a == STONE) == 6)
    m = 2
    st[:m] = st[-m:] = False; st[:, :m] = st[:, -m:] = False; st[:, :, :m] = st[:, :, -m:] = False
    cand = np.argwhere(st)
    flips = int((rng.random(n) < 0.5).sum())
    b = a.copy()
    pick = cand[rng.choice(len(cand), size=flips, replace=False)]
    b[tuple(pick.T)] = COAL
    return b, n, flips

# ------------------------------------------------------------------ registry

def run_method(name, a, origin, bits, rng, lib):
    if name == "V2h":
        return embed_carriers(a, carriers_buried(a), alt_shift(SH1), strict, 2, bits, rng)
    if name == "V2h-far":
        return embed_carriers(a, carriers_buried(a), alt_shift(SH2), strict, 3, bits, rng)
    if name == "V2h-cost":
        return embed_carriers(a, carriers_buried(a), alt_shift(SH1), strict, 2, bits, rng, cost=cost_ctx)
    if name == "V2h-relax":
        return embed_carriers(a, carriers_relaxed(a), alt_shift(SH1), can_place_relaxed, 2, bits, rng)
    if name == "V2h-relax-far":
        return embed_carriers(a, carriers_relaxed(a), alt_shift(SH2), can_place_relaxed, 3, bits, rng)
    if name == "ROT":
        return embed_carriers(a, carriers_buried(a), alt_rot, strict, 2, bits, rng)
    if name == "ROT+V2h":
        def alts(b, c):
            return alt_shift(SH1)(b, c) + alt_rot(b, c)
        return embed_carriers(a, carriers_buried(a), alts, strict, 3, bits, rng)
    if name == "DEL":
        return m_delete(a, bits, rng)
    if name == "ADD":
        return m_add(a, bits, rng, lib)
    if name == "GROW":
        return m_grow(a, bits, rng)
    if name == "LSB":
        return m_lsb(a, bits, rng)
    if name == "V0":
        if not bits:
            return None, 0, 0
        b = sv.v_pairs(a, origin, bits, rng, "V0")
        return (None, 0, 0) if b is None else (b, bits, int((b != a).sum()) // 2)
    if name == "V3b":
        b, acts = vl.v_regen_lib(a, bits, rng, lib)
        return (None, 0, 0) if b is None else (b, bits if bits else 4 * len(carriers_buried(a)), acts)
    if name == "V4c":
        if bits:
            return None, 0, 0
        b, placed, nb = vl.v_rebuild_matched(a, rng, lib)
        return b, None, placed
    raise KeyError(name)

E3_FILTER = {"V2h": "b5", "V2h-far": "b5", "V2h-cost": "b5", "ROT": "b5", "ROT+V2h": "b5", "GROW": "b5",
             "V2h-relax": "r3", "V2h-relax-far": "r3", "ADD": "ball", "V3b": "ball", "V4c": "ball",
             "V0": "all", "LSB": "all", "DEL": None}

# ------------------------------------------------------------------ evaluator measurements

def artefacts(a):
    """Player evaluator: things a person can notice while mining (absolute counts per region)."""
    st = a == STONE; c = sv.coal(a)
    rock = nb_count(rock_mask(a)); later = nb_count(a == sv.v3.LATER_ORE)
    kc = nb_count(c)
    lab, n, _ = sv.blobs(a)
    sizes = np.bincount(lab.ravel())[1:]
    big = np.isin(lab, np.flatnonzero(sizes >= 5) + 1)
    return {"art_hole_rock": int((st & (rock >= 4)).sum()),
            "art_hole_later": int((st & (later >= 3)).sum()),
            "art_tiny_blobs": int((sizes <= 2).sum()),
            "art_spikes": int((big & (kc == 1)).sum()),
            "art_coal_in_rock": int((c & (rock >= 4)).sum())}

def global_stats(a):
    """Statistician evaluator: absolute frequencies."""
    c = sv.coal(a); vol = a.size / 1e4
    lab, n, _ = sv.blobs(a)
    prof = c.sum((1, 2))
    f = {"g_coal_density": c.sum() / vol, "g_blob_density": n / vol,
         "g_buried_density": len(sv.buried_blobs(a)) / vol}
    for i in range(8):
        f[f"g_yprof{i}"] = prof[8 * i:8 * i + 8].sum() / vol
    return f

def exposed_changes(a, b):
    ch = a != b
    open_ = nb_count((a == sv.v3.AIR_CODE) | (a == sv.v3.WATER)) > 0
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
    sh = sv.shell_of(cells, b.shape)
    m = b[tuple(sh.T)] if len(sh) else np.array([STONE])
    for name, codes in (("stone", (STONE,)), ("rock", ROCK), ("open", (sv.v3.AIR_CODE, sv.v3.WATER)),
                        ("later", (sv.v3.LATER_ORE,)), ("deep", (sv.v3.DEEPSLATE,))):
        f[f"sh_{name}"] = float(np.isin(m, codes).mean())
    return f

def touched_blobs(a, b):
    ch = (a != b) & sv.coal(b)
    if not ch.any():
        return []
    lab, n, objs = sv.blobs(b)
    ids = np.unique(lab[ch]); ids = ids[ids > 0]
    out = []
    for i in ids:
        sl = objs[i - 1]
        out.append(np.argwhere(lab[sl] == i) + np.array([s.start for s in sl]))
    return out

def natural_blob_rows(a, rng, cap=60):
    """Natural blobs with their eligibility flags; at most `cap` from the 'all' group per region."""
    car5 = {tuple(map(tuple, c)) for c in [x[np.lexsort(x.T[::-1])] for x in carriers_buried(a)]}
    bur = sv.buried_blobs(a)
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

def carrier_keys(a, kind):
    car = carriers_buried(a) if kind == "b5" else carriers_relaxed(a)
    out = []
    for c in car:
        r = c - np.round(c.mean(0)).astype(int)
        forms = [r] + _xz_transforms(r)
        keys = []
        for t in forms:
            t = t - t.min(0)
            keys.append(tuple(map(tuple, t[np.lexsort(t.T[::-1])])))
        out.append(min(keys))
    return sorted(out)
