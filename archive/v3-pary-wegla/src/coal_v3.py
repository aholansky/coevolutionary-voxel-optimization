"""Coal pair-swap channel v3.1: move existing coal ore by one block, in memory.

The channel works on a dense array of block codes in [Y, Z, X] order. It never
writes a Minecraft world. Compared with the pilot in ``pomiary_wegla/analiza.py``:

1. Both cells of a pair, and all their face neighbours, may only hold ``stone``,
   ``coal_ore`` or ``deepslate_coal_ore``. A vacated cell therefore never becomes
   a stone hole inside granite, tuff, deepslate or a later ore body.
2. Pairs lie along X in one colour of a chunk checkerboard and along Z in the
   other, so swaps are not confined to one horizontal axis.
3. The order of pairs, and the checkerboard phase, come from a secret key. Pairs
   beyond the message are decoys and are never changed.

Why the receiver finds the same pairs: a swap only exchanges stone and coal
inside one candidate pair. Every test below depends on cells that a swap cannot
change (pair composition, the two-ore support pairs, membership of neighbours in
the allowed set, stationary coal), so the candidate list is identical before and
after embedding. ``decode`` uses only the stego array, the cube origin, the key and
the message length.
"""

from __future__ import annotations

import struct
from collections import deque
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from mcstego.voxel_episode import stable_digest
from mcstego.voxels.anvil import AIR, block_name
from mcstego.voxels.cube import VoxelCube

CHANNEL_V3 = "coal-pair-v3.1"
GROUP = 4
CHUNK = 16

OTHER, COAL, DEEP_COAL, STONE, DEEPSLATE = 0, 1, 2, 3, 4
GRANITE, DIORITE, ANDESITE, TUFF, AIR_CODE, WATER = 5, 6, 7, 8, 9, 10
LATER_ORE = 11
NAMES = {
    "minecraft:coal_ore": COAL,
    "minecraft:deepslate_coal_ore": DEEP_COAL,
    "minecraft:stone": STONE,
    "minecraft:deepslate": DEEPSLATE,
    "minecraft:granite": GRANITE,
    "minecraft:diorite": DIORITE,
    "minecraft:andesite": ANDESITE,
    "minecraft:tuff": TUFF,
    "minecraft:air": AIR_CODE,
    "minecraft:cave_air": AIR_CODE,
    "minecraft:void_air": AIR_CODE,
    "minecraft:water": WATER,
}
for _ore in ("iron", "copper", "gold", "redstone", "lapis", "diamond", "emerald"):
    NAMES[f"minecraft:{_ore}_ore"] = LATER_ORE
    NAMES[f"minecraft:deepslate_{_ore}_ore"] = LATER_ORE
NAMES["minecraft:infested_stone"] = LATER_ORE
NAMES["minecraft:infested_deepslate"] = LATER_ORE
ALLOWED = (COAL, DEEP_COAL, STONE)

AXIS_X, AXIS_Z = 0, 1
STEP = {AXIS_X: (0, 0, 1), AXIS_Z: (0, 1, 0)}  # (dy, dz, dx)
FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


class CapacityError(ValueError):
    pass


def code_of(state: str) -> int:
    return NAMES.get(block_name(state), OTHER)


def codes_from_cube(cube: VoxelCube) -> np.ndarray:
    """Return block codes in [Y, Z, X] order from an MCVX cube (stored x, y, z)."""
    sx, sy, sz = cube.shape
    lut = np.array([code_of(state) for state in cube.palette], dtype=np.uint8)
    ids = np.frombuffer(cube.voxels, dtype="<u2").reshape(sx, sy, sz)
    return np.ascontiguousarray(lut[ids].transpose(1, 2, 0))


def cube_origin_yzx(cube: VoxelCube) -> tuple[int, int, int]:
    x, y, z = cube.origin
    return y, z, x


def coal(a: np.ndarray) -> np.ndarray:
    return (a == COAL) | (a == DEEP_COAL)


def _phase(key: str) -> int:
    return stable_digest(CHANNEL_V3, "phase", key)[0] & 1


def _axis_of_chunks(origin: tuple[int, int, int], shape, key: str) -> np.ndarray:
    """Axis per (z, x) cell: AXIS_X on one chunk colour, AXIS_Z on the other."""
    _, oz, ox = origin
    cz = (oz + np.arange(shape[1])) // CHUNK
    cx = (ox + np.arange(shape[2])) // CHUNK
    return ((cz[:, None] + cx[None, :] + _phase(key)) & 1).astype(np.uint8)


def _neighbour_ok(a: np.ndarray) -> np.ndarray:
    """Interior cells whose six face neighbours are all stone or coal."""
    allowed = np.isin(a, ALLOWED)
    ok = np.zeros(a.shape, dtype=bool)
    inner = (slice(1, -1),) * 3
    ok[inner] = True
    for dy, dz, dx in FACES:
        ok[inner] &= allowed[1 + dy : a.shape[0] - 1 + dy,
                             1 + dz : a.shape[1] - 1 + dz,
                             1 + dx : a.shape[2] - 1 + dx]
    return ok


def _label(mask: np.ndarray) -> np.ndarray:
    """6-connected component labels, 0 for background. Pure Python BFS over the mask."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    shape = mask.shape
    current = 0
    for start in map(tuple, np.argwhere(mask)):
        if labels[start]:
            continue
        current += 1
        labels[start] = current
        queue = deque([start])
        while queue:
            y, z, x = queue.popleft()
            for dy, dz, dx in FACES:
                n = (y + dy, z + dz, x + dx)
                if (0 <= n[0] < shape[0] and 0 <= n[1] < shape[1] and 0 <= n[2] < shape[2]
                        and mask[n] and not labels[n]):
                    labels[n] = current
                    queue.append(n)
    return labels


def candidate_pairs(a: np.ndarray, origin: tuple[int, int, int], key: str) -> np.ndarray:
    """All usable pairs as rows (y, z, x, axis) of the lower cell, in a key-free order."""
    if a.ndim != 3 or min(a.shape) < 3:
        raise ValueError("Expected a [Y, Z, X] array with every side at least 3")
    axis_map = _axis_of_chunks(origin, a.shape, key)
    ok = _neighbour_ok(a)
    rows = []
    for axis in (AXIS_X, AXIS_Z):
        dim = 2 if axis == AXIS_X else 1
        start = (-origin[dim]) % 2  # pairs begin at even world coordinates
        n = (a.shape[dim] - start) // 2
        first = [slice(None)] * 3
        second = [slice(None)] * 3
        first[dim] = slice(start, start + 2 * n, 2)
        second[dim] = slice(start + 1, start + 2 * n, 2)
        f, s = a[tuple(first)], a[tuple(second)]
        single = ((f == COAL) & (s == STONE)) | ((f == STONE) & (s == COAL))
        both = (f == COAL) & (s == COAL)
        in_axis = (axis_map[None, :, :][tuple(first)] == axis)
        good = single & in_axis & ok[tuple(first)] & ok[tuple(second)]
        # Support: a two-ore pair of the same grid, in the same chunk, directly beside.
        support = np.zeros_like(both)
        support[1:] |= both[:-1]
        support[:-1] |= both[1:]
        side = 1 if axis == AXIS_X else 2  # the other horizontal axis in pair-index space
        world = origin[side] + np.arange(a.shape[side])
        same_lo = (world[1:] // CHUNK) == (world[:-1] // CHUNK)  # cell i and i-1 share chunk
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[side], hi[side] = slice(1, None), slice(None, -1)
        shape = [1, 1, 1]
        shape[side] = -1
        gate = same_lo.reshape(shape)
        support[tuple(lo)] |= both[tuple(hi)] & gate
        support[tuple(hi)] |= both[tuple(lo)] & gate
        good &= support
        idx = np.argwhere(good)
        idx[:, dim] = start + 2 * idx[:, dim]
        rows.append(np.column_stack((idx, np.full(len(idx), axis))))
    pairs = np.vstack(rows).astype(np.int64) if rows else np.empty((0, 4), dtype=np.int64)
    if not len(pairs):
        return pairs
    # Keep pairs whose moving zone touches exactly one stationary coal component.
    moving = np.zeros(a.shape, dtype=bool)
    cells = _pair_cells(pairs)
    moving[tuple(cells.reshape(-1, 3).T)] = True
    stationary = _label(coal(a) & ~moving)
    zones = _label(moving)
    touch: dict[int, set[int]] = {}
    for y, z, x in np.argwhere(moving):
        zone = zones[y, z, x]
        for dy, dz, dx in FACES:
            label = stationary[y + dy, z + dz, x + dx]
            if label:
                touch.setdefault(int(zone), set()).add(int(label))
    keep = np.array([len(touch.get(int(zones[tuple(p[:3])]), ())) == 1 for p in pairs])
    return pairs[keep]


def _pair_cells(pairs: np.ndarray) -> np.ndarray:
    """Array (n, 2, 3) with the two cells of each pair."""
    first = pairs[:, :3]
    step = np.where(pairs[:, 3:4] == AXIS_X, [[0, 0, 1]], [[0, 1, 0]])
    return np.stack((first, first + step), axis=1)


def ordered_pairs(a: np.ndarray, origin: tuple[int, int, int], key: str) -> np.ndarray:
    pairs = candidate_pairs(a, origin, key)
    oy, oz, ox = origin
    order = sorted(range(len(pairs)), key=lambda i: stable_digest(
        CHANNEL_V3, key, int(pairs[i, 3]),
        [int(oy + pairs[i, 0]), int(oz + pairs[i, 1]), int(ox + pairs[i, 2])]))
    return pairs[order]


def capacity(a: np.ndarray, origin: tuple[int, int, int], key: str) -> int:
    return len(candidate_pairs(a, origin, key)) // GROUP


def groups_for(a, origin, key, length: int) -> np.ndarray:
    pairs = ordered_pairs(a, origin, key)
    if len(pairs) < GROUP * length:
        raise CapacityError(f"Only {len(pairs) // GROUP} groups for {length} bits")
    return pairs[: GROUP * length].reshape(length, GROUP, 4)


def group_bits(a: np.ndarray, groups: np.ndarray) -> np.ndarray:
    lower = groups[:, :, :3]
    return (a[tuple(lower.reshape(-1, 3).T)] == COAL).reshape(len(groups), GROUP).sum(1) % 2


def decode(a: np.ndarray, origin, key: str, length: int) -> np.ndarray:
    return group_bits(a, groups_for(a, origin, key, length))


@dataclass(frozen=True)
class Task:
    """What a policy chooses from: one row of four pairs per group that needs a flip."""

    cover: np.ndarray
    origin: tuple[int, int, int]
    options: np.ndarray  # (m, 4, 4) pairs, only mismatched groups
    bits: np.ndarray
    groups: np.ndarray


def make_task(cover: np.ndarray, origin, key: str, bits) -> Task:
    bits = np.asarray(bits, dtype=np.int64)
    if bits.ndim != 1 or not len(bits) or np.any((bits != 0) & (bits != 1)):
        raise ValueError("Bits must be a nonempty 0/1 sequence")
    groups = groups_for(cover, origin, key, len(bits))
    mismatch = group_bits(cover, groups) != bits
    return Task(cover, tuple(origin), groups[mismatch], bits, groups)


def apply_swaps(a: np.ndarray, pairs) -> np.ndarray:
    v = a.copy()
    for cell_a, cell_b in _pair_cells(np.asarray(pairs, dtype=np.int64).reshape(-1, 4)):
        ta, tb = tuple(cell_a), tuple(cell_b)
        v[ta], v[tb] = v[tb], v[ta]
    return v


def chosen(task: Task, path) -> np.ndarray:
    return task.options[np.arange(len(path)), np.asarray(path, dtype=np.int64)]


# ----------------------------------------------------------------------------- cost

@dataclass(frozen=True)
class Weights:
    """J = D8 / 128 + lam * 0.5 * sum_k |dH(k)| + mu * sum_axis |dC(axis)|."""

    lam: float = 1.0
    mu: float = 1.0
    window: int = 8


@dataclass(frozen=True)
class Delta:
    d8: int
    hist: tuple[int, ...]  # change in counts of interior coal with k coal face neighbours
    contacts: tuple[int, int, int]  # change in coal-coal face contacts along Y, Z, X

    def cost(self, w: Weights) -> float:
        unit = 2 * w.window ** 3 - 2 * (w.window - 1) * w.window ** 2
        return (self.d8 / unit + w.lam * 0.5 * sum(map(abs, self.hist))
                + w.mu * sum(map(abs, self.contacts)))


def _changes(cover: np.ndarray, stego: np.ndarray, cells) -> list[tuple[tuple[int, int, int], int]]:
    out = []
    for c in {tuple(int(v) for v in cell) for cell in cells}:
        before, after = cover[c] == COAL, stego[c] == COAL
        if before != after:
            out.append((c, 1 if after else -1))
    return out


def delta(cover: np.ndarray, pairs) -> Delta:
    """Exact change caused by swapping the given pairs, computed locally."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 4)
    stego = apply_swaps(cover, pairs)
    changes = _changes(cover, stego, _pair_cells(pairs).reshape(-1, 3))
    w = Weights().window
    d8 = 0
    for p, s in changes:
        for q, t in changes:
            d8 += s * t * int(np.prod([max(0, w - abs(i - j)) for i, j in zip(p, q, strict=True)]))
    shape = cover.shape
    affected = set()
    for (y, z, x), _ in changes:
        affected.add((y, z, x))
        for dy, dz, dx in FACES:
            affected.add((y + dy, z + dz, x + dx))
    hist = [0] * 7
    cb, cs = coal(cover), coal(stego)
    for y, z, x in affected:
        if not (0 < y < shape[0] - 1 and 0 < z < shape[1] - 1 and 0 < x < shape[2] - 1):
            continue
        for arr, sign in ((cb, -1), (cs, 1)):
            if arr[y, z, x]:
                k = sum(bool(arr[y + dy, z + dz, x + dx]) for dy, dz, dx in FACES)
                hist[k] += sign
    edges = set()
    for (y, z, x), _ in changes:
        for axis, (dy, dz, dx) in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
            for lo in ((y - dy, z - dz, x - dx), (y, z, x)):
                hi = (lo[0] + dy, lo[1] + dz, lo[2] + dx)
                if all(0 <= lo[i] < shape[i] and 0 <= hi[i] < shape[i] for i in range(3)):
                    edges.add((axis, lo, hi))
    contacts = [0, 0, 0]
    for axis, lo, hi in edges:
        contacts[axis] += int(cs[lo] and cs[hi]) - int(cb[lo] and cb[hi])
    return Delta(d8, tuple(hist), tuple(contacts))


# ----------------------------------------------------------------------------- policies

def cost_of(task: Task, path, w: Weights) -> float:
    return delta(task.cover, chosen(task, path)).cost(w) if len(path) else 0.0


def increments(task: Task, prefix, w: Weights) -> list[float]:
    """Cost change of each of the four actions for the next mismatched group."""
    base = cost_of(task, prefix, w)
    return [cost_of(task, (*prefix, a), w) - base for a in range(GROUP)]


def greedy(task: Task, w: Weights) -> tuple[int, ...]:
    path: tuple[int, ...] = ()
    for _ in range(len(task.options)):
        inc = increments(task, path, w)
        path += (int(np.argmin(inc)),)
    return path


def random_path(task: Task, seed) -> tuple[int, ...]:
    rng = np.random.default_rng(seed)
    return tuple(int(v) for v in rng.integers(0, GROUP, size=len(task.options)))


def _signed_changes(cover: np.ndarray, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cells, signs = [], []
    for cell_a, cell_b in _pair_cells(pairs.reshape(-1, 4)):
        a_is_coal = cover[tuple(cell_a)] == COAL
        cells += [cell_a, cell_b]
        signs += [-1, 1] if a_is_coal else [1, -1]
    return np.array(cells).reshape(-1, 3), np.array(signs)


def _cross_d8(c1, s1, c2, s2, window: int) -> int:
    overlap = np.clip(window - np.abs(c1[:, None, :] - c2[None, :, :]), 0, None).prod(-1)
    return int(2 * (s1[:, None] * s2[None, :] * overlap).sum())


def _vector(d: Delta, unit: int) -> np.ndarray:
    return np.array([d.d8 / unit, *d.hist, *d.contacts], dtype=float)


def exact(task: Task, w: Weights, budget: int = 1_048_576) -> tuple[int, ...] | None:
    """Global optimum of J over all 4^m action choices, or None above the budget.

    Every choice is scored exactly without rebuilding the stego array:
    - D8 is a quadratic form, so it is the sum of single-swap terms and pairwise
      window terms between swaps of different groups;
    - histogram and contact changes of swaps farther apart than 2 blocks simply add
      up. For swaps that are closer, the exact joint change is restored by
      inclusion-exclusion terms computed with ``delta`` on those few subsets.
    """
    m = len(task.options)
    if not m:
        return ()
    if GROUP ** m > budget:
        return None
    unit = 2 * w.window ** 3 - 2 * (w.window - 1) * w.window ** 2
    single = np.zeros((m, GROUP, 11))
    changes = {}
    for g, a in product(range(m), range(GROUP)):
        pair = task.options[g, a][None]
        single[g, a] = _vector(delta(task.cover, pair), unit)
        changes[g, a] = _signed_changes(task.cover, pair)
    idx = np.indices((GROUP,) * m).reshape(m, -1).T
    total = single[np.arange(m), idx].sum(1)
    for g in range(m):
        for h in range(g + 1, m):
            cross = np.array([[_cross_d8(*changes[g, a], *changes[h, b], w.window)
                               for b in range(GROUP)] for a in range(GROUP)], dtype=float)
            if cross.any():
                total[:, 0] += cross[idx[:, g], idx[:, h]] / unit
    # Swaps of different groups closer than 3 blocks (Chebyshev) share degrees or contacts.
    options = list(product(range(m), range(GROUP)))
    near = {o: set() for o in options}
    for i, o in enumerate(options):
        for q in options[i + 1:]:
            if o[0] != q[0] and np.abs(changes[o][0][:, None, :]
                                       - changes[q][0][None, :, :]).max(-1).min() < 3:
                near[o].add(q)
                near[q].add(o)
    seen: dict[frozenset, np.ndarray] = {}

    def term(subset: frozenset) -> np.ndarray:
        """Inclusion-exclusion interaction of a set of swaps (D8 handled separately)."""
        if subset not in seen:
            if len(subset) == 1:
                (g, a), = subset
                value = single[g, a].copy()
            else:
                pairs = np.array([task.options[g, a] for g, a in sorted(subset)])
                value = _vector(delta(task.cover, pairs), unit)
                for k in range(1, len(subset)):
                    for part in combinations(sorted(subset), k):
                        value = value - term(frozenset(part))
            value[0] = 0.0
            seen[subset] = value
        return seen[subset]

    def grow(clique: frozenset, frontier: set):
        for q in sorted(frontier):
            if any(q[0] == g for g, _ in clique):
                continue
            bigger = clique | {q}
            if bigger in done:
                continue
            done.add(bigger)
            corr = term(bigger)
            if np.any(np.abs(corr[1:]) > 0):
                mask = np.all([idx[:, g] == a for g, a in bigger], axis=0)
                total[mask] += corr
            grow(bigger, (frontier | near[q]) - bigger)

    done: set[frozenset] = set()
    for o in options:
        grow(frozenset([o]), set(near[o]))
    costs = total[:, 0] + w.lam * 0.5 * np.abs(total[:, 1:8]).sum(1) \
        + w.mu * np.abs(total[:, 8:11]).sum(1)
    return tuple(int(a) for a in idx[int(np.argmin(costs))])


# ----------------------------------------------------------------------------- checks

def invariants(a: np.ndarray, origin) -> tuple:
    """Quantities v3 must preserve: per-chunk per-Y ore counts, deepslate ore,
    component sizes, isolated ore, air and water exposure."""
    _, oz, ox = origin
    cz = (oz + np.arange(a.shape[1])) // CHUNK
    cx = (ox + np.arange(a.shape[2])) // CHUNK
    chunk_id = (cz[:, None] - cz.min()) * (cx.max() - cx.min() + 1) + (cx[None, :] - cx.min())
    per_chunk = np.stack([np.bincount(chunk_id[layer == COAL], minlength=chunk_id.max() + 1)
                          for layer in a])
    mask = coal(a)
    labels = _label(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    isolated = np.flatnonzero((sizes == 1)[labels] & mask)

    def exposed(code):
        hit = np.pad(a == code, 1)
        near = np.zeros(a.shape, dtype=bool)
        y, z, x = a.shape
        for dy, dz, dx in FACES:
            near |= hit[1 + dy : 1 + dy + y, 1 + dz : 1 + dz + z, 1 + dx : 1 + dx + x]
        return np.flatnonzero(near & mask)

    return (per_chunk, a == DEEP_COAL, np.sort(sizes[sizes > 0]), isolated,
            exposed(AIR_CODE), exposed(WATER))


def same_invariants(cover: np.ndarray, stego: np.ndarray, origin) -> bool:
    return all(np.array_equal(x, y) for x, y in
               zip(invariants(cover, origin), invariants(stego, origin), strict=True))


def axis_contacts(a: np.ndarray) -> np.ndarray:
    c = coal(a)
    return np.array([(c[1:] & c[:-1]).sum(), (c[:, 1:] & c[:, :-1]).sum(),
                     (c[:, :, 1:] & c[:, :, :-1]).sum()])


# ----------------------------------------------------------------------------- MCVX

def render_stego(cover: VoxelCube, pairs, origin=None) -> VoxelCube:
    """Swap full block states of the chosen pairs on a copy of an MCVX cube."""
    sx, sy, sz = cover.shape
    states = [cover.palette[i] for i in cover.iter_ids()]
    for cell_a, cell_b in _pair_cells(np.asarray(pairs, dtype=np.int64).reshape(-1, 4)):
        ia = (int(cell_a[2]) * sy + int(cell_a[0])) * sz + int(cell_a[1])
        ib = (int(cell_b[2]) * sy + int(cell_b[0])) * sz + int(cell_b[1])
        if {code_of(states[ia]), code_of(states[ib])} != {COAL, STONE}:
            raise ValueError("A v3 swap must exchange stone and coal_ore")
        states[ia], states[ib] = states[ib], states[ia]
    palette = (AIR, *sorted(set(states) - {AIR}))
    ids = {state: i for i, state in enumerate(palette)}
    raw = bytearray(2 * len(states))
    for i, state in enumerate(states):
        struct.pack_into("<H", raw, 2 * i, ids[state])
    return VoxelCube(cover.origin, cover.shape, palette, bytes(raw), state_mode=cover.state_mode,
                     source={"channel": CHANNEL_V3, "role": "stego"})
