"""V4b/V3b: blobs drawn from a simulated vanilla ore_coal_lower field (merged attempts included)."""
import math, hashlib
import numpy as np
from scipy import ndimage
import stego_variants as sv

def simulate_field(seed, L=512, H=64):
    """All-stone column Y=0..H-1, L x L blocks: 20 attempts/chunk, y=U[0,96]+U[0,96]."""
    rng = np.random.default_rng(seed)
    f = np.zeros((H, L, L), bool)
    for cz in range(L // 16):
        for cx in range(L // 16):
            for _ in range(20):
                x = cx * 16 + int(rng.integers(16)); z = cz * 16 + int(rng.integers(16))
                y = int(rng.integers(0, 97) + rng.integers(0, 97))
                if y > H + 4:
                    continue
                c = sv.ore_shape(rng, (y, z, x))
                if not len(c):
                    continue
                c = c[(c[:, 0] >= 0) & (c[:, 0] < H) & (c[:, 1] >= 0) & (c[:, 1] < L) & (c[:, 2] >= 0) & (c[:, 2] < L)]
                f[tuple(c.T)] = True
    return f

def library(seeds=(1, 2, 3, 4)):
    lib = []
    for s in seeds:
        f = simulate_field(s)
        lab, n = ndimage.label(f, sv.FACE)
        for i, sl in enumerate(ndimage.find_objects(lab), 1):
            cells = np.argwhere(lab[sl] == i) + np.array([q.start for q in sl])
            if sv.inside(cells, f.shape, m=4):
                lib.append(cells)
    return lib

def place_from_lib(b, rng, lib, ymin_target=None, ignore=None, tries=400, fixed_y=None):
    for _ in range(tries):
        cells = lib[int(rng.integers(len(lib)))]
        if fixed_y is not None:
            ys = int(round(cells[:, 0].mean()))
            if abs(ys - fixed_y) > 2:
                continue
        rel = cells - cells.min(0) * np.array([0, 1, 1])
        ext = rel.max(0)
        if ext[1] + 2 * sv.MARGIN + 2 >= b.shape[1] or ext[2] + 2 * sv.MARGIN + 2 >= b.shape[2]:
            continue
        z = int(rng.integers(sv.MARGIN + 1, b.shape[1] - ext[1] - sv.MARGIN - 1))
        x = int(rng.integers(sv.MARGIN + 1, b.shape[2] - ext[2] - sv.MARGIN - 1))
        new = rel + np.array([0, z, x])
        if sv.can_place(b, new, ignore=ignore):
            return new
    return None

def v_rebuild_lib(a, rng, lib, tries_per=2000):
    bl = sv.buried_blobs(a)
    b = a.copy()
    for cells in bl:
        b[tuple(cells.T)] = sv.STONE
    placed = 0
    for _ in bl:
        new = place_from_lib(b, rng, lib, tries=tries_per)
        if new is None:
            continue
        b[tuple(new.T)] = sv.COAL; placed += 1
    return b, placed, len(bl)

def v_regen_lib(a, bits, rng, lib, kbits=4, tries=400):
    bl = [c for c in sv.buried_blobs(a) if len(c) >= 5]
    need = math.ceil(bits / kbits) if bits else len(bl)
    if len(bl) < need:
        return None, 0
    b = a.copy(); changed = 0
    for i in rng.permutation(len(bl))[:need]:
        cells = bl[i]
        if rng.random() < 1 / 2 ** kbits:
            continue
        c0 = np.round(cells.mean(0)).astype(int)
        # local window placement near the old blob, same height band
        for _ in range(tries):
            src = lib[int(rng.integers(len(lib)))]
            if abs(int(round(src[:, 0].mean())) - c0[0]) > 2:
                continue
            rel = src - np.round(src.mean(0)).astype(int) * np.array([0, 1, 1])
            new = rel + np.array([0, c0[1], c0[2]]) + np.array([0, *rng.integers(-2, 3, size=2)])
            if sv.can_place(b, new, ignore=cells):
                b[tuple(cells.T)] = sv.STONE
                b[tuple(new.T)] = sv.COAL
                changed += 1
                break
    return b, changed

def v_rebuild_matched(a, rng, lib, tries_per=3000):
    """V4c: rebuild, each removed blob replaced by a vanilla-library blob of the same size (+-1)
    and mean height (+-3), anywhere in free stone of the region."""
    bl = sv.buried_blobs(a)
    b = a.copy()
    for cells in bl:
        b[tuple(cells.T)] = sv.STONE
    sizes = np.array([len(c) for c in lib]); ys = np.array([c[:, 0].mean() for c in lib])
    placed = 0
    for cells in bl:
        cand = np.flatnonzero((np.abs(sizes - len(cells)) <= 1) & (np.abs(ys - cells[:, 0].mean()) <= 3))
        if not len(cand):
            continue
        sub = [lib[i] for i in cand]
        new = place_from_lib(b, rng, sub, tries=tries_per)
        if new is None:
            continue
        b[tuple(new.T)] = sv.COAL; placed += 1
    return b, placed, len(bl)
