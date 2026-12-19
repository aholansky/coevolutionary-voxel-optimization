"""Coal blob channel v4 (ROT+V2h): move or turn whole buried coal blobs, in memory.

The channel works on a dense array of block codes in [Y, Z, X] order (codes of
``mcstego.coal_v3``). It never writes a Minecraft world.

Carrier
    A 6-connected blob of ``coal_ore`` (no ``deepslate_coal_ore``) with at least
    ``MIN_SIZE`` blocks, at least ``MARGIN`` blocks from every side of the array, whose
    whole face shell is ``stone`` and with no other coal within Chebyshev distance
    ``CLEARANCE`` (2): no edge or corner contact and no one-block gap to another blob.
    Blobs whose shape (up to translation and the 8 turns/mirrors about the vertical
    axis) occurs more than once are not used.

States of a carrier
    The blob as it is, shifted by one block in one of 8 horizontal directions, or
    turned by 90/180/270 degrees or mirrored (4 mirrors) about the vertical axis
    through its rounded centroid: up to 16 states. A state is allowed only if the
    new blocks replace ``stone`` (or blocks the blob leaves) and the new shell is
    ``stone`` only, and the clearance zone of the new position holds no other coal.
    Y never changes, the shape never changes, the coal count never changes, and no
    block next to anything other than stone is touched.

Symbol
    HMAC-SHA256(key, nonce, absolute cells of the blob) mod 9. Values 0..7 carry
    3 bits; value 8 means "skip this carrier" (wet paper: a carrier that cannot
    take the needed value is turned into a skip, or left as one).

Frame
    Message length in bytes (1 byte below 128, else 2 bytes with the top bit set),
    the message, CRC-16/CCITT, as 3-bit symbols.
    The sender tries ``NONCES`` nonces and keeps the one that needs the fewest
    changed blocks; the receiver tries the same nonces and accepts the first frame
    whose length fits and whose CRC matches.

Why the receiver finds the same carriers: a state change keeps the blob's shape,
size and Y, keeps its shell all stone and inside the margin, and only turns its own
old cells or stone into stone/coal, and no other coal lies within distance 2 of the
blob before or after the move. So the move enters and leaves no other blob's clearance
zone or shell, every blob keeps its carrier status, and the set of carriers and their
shape keys are identical before and after embedding; the order depends only on the key
and the shape key.

v4.0 -> v4.1: the clearance rule (v4.0 let moves change edge/corner contacts and
one-block gaps, which a region-level detector picked up at AUC 0.52-0.54) and a 1-byte
length for messages below 128 bytes (frame overhead 24 instead of 32 bits).
"""

from __future__ import annotations

import hashlib
import hmac
import struct
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from mcstego.coal_v3 import COAL, DEEP_COAL, STONE

CHANNEL_V4 = "coal-blob-v4.1-rot-v2h"
MIN_SIZE = 5
MARGIN = 2
CLEARANCE = 2  # no foreign coal within this Chebyshev distance of a carrier, before or after a move
NONCES = 16
SKIP = 8
FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
SHIFTS = tuple((0, dz, dx) for dz in (-1, 0, 1) for dx in (-1, 0, 1) if (dz, dx) != (0, 0))


class CapacityError(ValueError):
    """The region has too few usable carriers for the message."""


@dataclass
class EmbedReport:
    nonce: int
    carriers: int
    used: int
    skips: int
    changed_blocks: int
    moved_blobs: int
    changes: list = field(default_factory=list)  # (old_cells, new_cells) per moved blob


# ----------------------------------------------------------------------------- geometry

def _blobs(mask: np.ndarray) -> list[np.ndarray]:
    """6-connected components of a boolean mask as (N, 3) arrays of [y, z, x]."""
    cells = {tuple(c) for c in np.argwhere(mask)}
    out = []
    while cells:
        start = cells.pop()
        comp = [start]
        queue = deque([start])
        while queue:
            y, z, x = queue.popleft()
            for dy, dz, dx in FACES:
                n = (y + dy, z + dz, x + dx)
                if n in cells:
                    cells.remove(n)
                    comp.append(n)
                    queue.append(n)
        out.append(np.array(sorted(comp), dtype=np.int64))
    return out


def _shell(cells: np.ndarray, shape) -> list[tuple[int, int, int]]:
    s = set(map(tuple, cells))
    out = set()
    for y, z, x in s:
        for dy, dz, dx in FACES:
            n = (y + dy, z + dz, x + dx)
            if n not in s and 0 <= n[0] < shape[0] and 0 <= n[1] < shape[1] and 0 <= n[2] < shape[2]:
                out.add(n)
    return sorted(out)


def _inside(cells: np.ndarray, shape, m: int = MARGIN) -> bool:
    return bool(np.all(cells >= m) and np.all(cells < np.array(shape) - m))


def _zone_clear(a: np.ndarray, cells: np.ndarray, ignore: set | None = None, r: int = CLEARANCE) -> bool:
    """True if no coal other than ``cells`` (and ``ignore``) lies within Chebyshev distance ``r``.

    The zone is the blob dilated by a (2r+1)^3 cube, clipped to the array. It covers edge and
    corner contacts and one-block gaps to other blobs, which a face shell does not.
    """
    lo = np.maximum(cells.min(0) - r, 0)
    hi = np.minimum(cells.max(0) + r + 1, a.shape)
    box = a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    coal = (box == COAL) | (box == DEEP_COAL)
    own = set(map(tuple, cells)) | (ignore or set())
    for c in own:
        q = (c[0] - lo[0], c[1] - lo[1], c[2] - lo[2])
        if all(0 <= q[i] < coal.shape[i] for i in range(3)):
            coal[q] = False
    if not coal.any():
        return True
    blob = np.zeros(coal.shape, dtype=bool)
    rel = cells - lo
    blob[rel[:, 0], rel[:, 1], rel[:, 2]] = True
    zone = np.zeros_like(blob)
    sy, sz, sx = blob.shape
    for dy in range(-r, r + 1):
        for dz in range(-r, r + 1):
            for dx in range(-r, r + 1):
                zone[max(dy, 0):sy + min(dy, 0), max(dz, 0):sz + min(dz, 0), max(dx, 0):sx + min(dx, 0)] |= \
                    blob[max(-dy, 0):sy + min(-dy, 0), max(-dz, 0):sz + min(-dz, 0), max(-dx, 0):sx + min(-dx, 0)]
    return not bool((zone & coal).any())


def _transforms(rel: np.ndarray) -> list[np.ndarray]:
    """The 7 non-identity turns/mirrors about the vertical axis of [y, z, x] offsets."""
    y, z, x = rel[:, 0], rel[:, 1], rel[:, 2]
    return [np.stack(t, 1) for t in ((y, x, -z), (y, -z, -x), (y, -x, z),
                                     (y, -z, x), (y, z, -x), (y, x, z), (y, -x, -z))]


def _norm(cells: np.ndarray) -> bytes:
    r = cells - cells.min(0)
    r = r[np.lexsort((r[:, 2], r[:, 1], r[:, 0]))]
    return r.astype(np.int16).tobytes()


def shape_key(cells: np.ndarray) -> bytes:
    """Key of a blob's shape, the same after any shift, turn or mirror of the channel."""
    return min([_norm(cells)] + [_norm(t) for t in _transforms(cells)])


def states(cells: np.ndarray) -> list[np.ndarray]:
    """The 15 alternative positions of a blob (shifts first, then turns/mirrors)."""
    out = [cells + np.array(s) for s in SHIFTS]
    c0 = np.round(cells.mean(0)).astype(np.int64)
    base = set(map(tuple, cells))
    for t in _transforms(cells - c0):
        new = t + c0
        if set(map(tuple, new)) != base:
            out.append(new)
    return out


def allowed(a: np.ndarray, new: np.ndarray, old: np.ndarray) -> bool:
    """New position replaces only stone (or old cells), its shell is stone (or old cells)."""
    if not _inside(new, a.shape):
        return False
    olds = set(map(tuple, old))
    for c in map(tuple, new):
        if c not in olds and a[c] != STONE:
            return False
    for c in _shell(new, a.shape):
        if c not in olds and a[c] != STONE:
            return False
    return _zone_clear(a, new, ignore=olds)


# ----------------------------------------------------------------------------- carriers

def carriers(a: np.ndarray, key: str) -> list[np.ndarray]:
    """Usable blobs in key order."""
    c = (a == COAL) | (a == DEEP_COAL)
    found = []
    for cells in _blobs(c):
        if len(cells) < MIN_SIZE or not _inside(cells, a.shape):
            continue
        if np.any(a[tuple(cells.T)] != COAL):
            continue
        sh = _shell(cells, a.shape)
        if not sh or any(a[q] != STONE for q in sh):
            continue
        if not _zone_clear(a, cells):
            continue
        found.append((shape_key(cells), cells))
    counts: dict[bytes, int] = {}
    for k, _ in found:
        counts[k] = counts.get(k, 0) + 1
    usable = [(k, cells) for k, cells in found if counts[k] == 1]
    kb = key.encode()
    usable.sort(key=lambda t: hmac.new(kb, b"order|" + t[0], hashlib.sha256).digest())
    return [cells for _, cells in usable]


def symbol(key: str, nonce: int, origin, cells: np.ndarray) -> int:
    absolute = cells + np.array(origin, dtype=np.int64)
    absolute = absolute[np.lexsort((absolute[:, 2], absolute[:, 1], absolute[:, 0]))]
    msg = b"value|" + bytes([nonce]) + absolute.astype(np.int32).tobytes()
    return int.from_bytes(hmac.new(key.encode(), msg, hashlib.sha256).digest()[:8], "big") % 9


# ----------------------------------------------------------------------------- framing

def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def _length_bytes(n: int) -> bytes:
    """1 byte for lengths below 128, else 2 bytes with the top bit set (up to 32767)."""
    if n < 0x80:
        return bytes([n])
    if n <= 0x7FFF:
        return struct.pack(">H", 0x8000 | n)
    raise ValueError("message too long")


def frame(message: bytes) -> list[int]:
    """Length (1-2 bytes), message, CRC-16/CCITT of the message, as 3-bit symbols."""
    raw = _length_bytes(len(message)) + message + struct.pack(">H", crc16(message))
    bits = "".join(f"{b:08b}" for b in raw)
    bits += "0" * (-len(bits) % 3)
    return [int(bits[i:i + 3], 2) for i in range(0, len(bits), 3)]


def _symbols_needed(n_bytes: int) -> int:
    return -(-(8 * (n_bytes + len(_length_bytes(n_bytes)) + 2)) // 3)


def capacity_bytes(a: np.ndarray, key: str) -> int:
    """Rough estimate of message bytes: 8/9 of carriers carry 3 bits, minus 3 bytes of frame.

    Use ``max_message_bytes`` for the exact figure (it runs the coder).
    """
    return max(0, int(len(carriers(a, key)) * 8 / 9 * 3 // 8) - 3)


# ----------------------------------------------------------------------------- embed / extract

def moves(a: np.ndarray, cells: np.ndarray) -> list[tuple[np.ndarray, int]]:
    """Allowed alternative positions of a carrier and how many blocks each changes."""
    base = set(map(tuple, cells))
    return [(n, len(set(map(tuple, n)) ^ base)) for n in states(cells) if allowed(a, n, cells)]


def _options(key: str, nonce: int, origin, cells: np.ndarray, mv):
    """(value, changed blocks, cells) for the blob as it is and each allowed state."""
    return [(symbol(key, nonce, origin, cells), 0, cells)] + \
        [(symbol(key, nonce, origin, n), c, n) for n, c in mv]


def _plan(opts: list, target: list[int]):
    """Cheapest assignment of carriers to 'next symbol' or 'skip' (dynamic programming).

    Carrier j either carries target[i] (it must reach that value) or is a skip (it must
    reach SKIP). Returns the chosen option index per carrier up to the last one used.
    """
    n, m = len(opts), len(target)
    inf = float("inf")
    best = [[inf] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for j in range(n):
        cheapest: dict[int, tuple[int, int]] = {}
        for k, (v, c, _) in enumerate(opts[j]):
            if v not in cheapest or c < cheapest[v][0]:
                cheapest[v] = (c, k)
        for i in range(m + 1):
            if best[j][i] == inf:
                continue
            if i == m:
                if best[j][i] < best[j + 1][i]:
                    best[j + 1][i], back[j + 1][i] = best[j][i], (i, 0)
                continue
            if target[i] in cheapest:
                c, k = cheapest[target[i]]
                if best[j][i] + c < best[j + 1][i + 1]:
                    best[j + 1][i + 1], back[j + 1][i + 1] = best[j][i] + c, (i, k)
            if SKIP in cheapest:
                c, k = cheapest[SKIP]
                if best[j][i] + c < best[j + 1][i]:
                    best[j + 1][i], back[j + 1][i] = best[j][i] + c, (i, k)
    if best[n][m] == inf:
        return None
    picks, i = [0] * n, m
    for j in range(n, 0, -1):
        pi, k = back[j][i]
        picks[j - 1] = k
        i = pi
    return picks


def _try_nonce(a: np.ndarray, origin, key: str, car, mvs, target: list[int], nonce: int):
    opts = [_options(key, nonce, origin, cells, mv) for cells, mv in zip(car, mvs)]
    picks = _plan(opts, target)
    if picks is None:
        return None
    b = a.copy()
    used = skips = changed = 0
    changes = []
    for cells, o, k in zip(car, opts, picks):
        v, c, new = o[k]
        if k:
            # moves are planned on the cover; re-check against blobs already moved
            if not allowed(b, new, cells):
                return None
            b[tuple(cells.T)] = STONE
            b[tuple(new.T)] = COAL
            changes.append((cells, new))
            changed += c
        if used < len(target):
            if v == SKIP:
                skips += 1
            else:
                used += 1
    return b, EmbedReport(nonce, len(car), used, skips, changed, len(changes), changes)


def embed(a: np.ndarray, origin, key: str, message: bytes, *, _prepared=None
          ) -> tuple[np.ndarray, EmbedReport]:
    """Hide ``message`` in a copy of ``a``. Raises CapacityError if no nonce fits."""
    car, mvs = _prepared if _prepared is not None else prepare(a, key)
    target = frame(message)
    if len(target) > len(car):
        raise CapacityError(f"{len(target)} symbols needed, {len(car)} carriers")
    best = None
    for nonce in range(NONCES):
        r = _try_nonce(a, origin, key, car, mvs, target, nonce)
        if r is not None and (best is None or r[1].changed_blocks < best[1].changed_blocks):
            best = r
    if best is None:
        raise CapacityError("no nonce fits: too few spare carriers for skips")
    return best


def prepare(a: np.ndarray, key: str):
    """Carriers in key order and their allowed moves (reusable for several messages)."""
    car = carriers(a, key)
    return car, [moves(a, cells) for cells in car]


def max_message_bytes(a: np.ndarray, origin, key: str, *, trials: int = 3, _prepared=None) -> int:
    """Largest message length (bytes) for which ``trials`` random messages all fit.

    Whether a message fits depends a little on its content (the symbols it needs), so
    this is an empirical capacity, not a guarantee for every message of that length.
    Tries lengths downward from the carrier bound. Returns -1 if nothing fits.
    """
    prep = _prepared if _prepared is not None else prepare(a, key)
    n = len(prep[0]) * 3 // 8 - 3
    while n >= 0:
        try:
            for t in range(trials):
                probe = hashlib.shake_256(b"probe|%d|%d" % (n, t)).digest(n) if n else b""
                embed(a, origin, key, probe, _prepared=prep)
            return n
        except CapacityError:
            n -= 1
    return -1


def _read(a, origin, key, car, nonce) -> bytes | None:
    syms = []
    it = iter(car)

    def take(n):
        while len(syms) < n:
            cells = next(it, None)
            if cells is None:
                return False
            v = symbol(key, nonce, origin, cells)
            if v != SKIP:
                syms.append(v)
        return True

    def to_bytes(n_bytes):
        bits = "".join(f"{v:03b}" for v in syms)[: 8 * n_bytes]
        return bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))

    if not take(3):  # 3 symbols = 9 bits cover the first length byte
        return None
    first = to_bytes(1)[0]
    if first & 0x80:
        if not take(6):
            return None
        length, head = struct.unpack(">H", to_bytes(2))[0] & 0x7FFF, 2
        if length < 0x80:
            return None  # not the canonical length encoding
    else:
        length, head = first, 1
    need = _symbols_needed(length)
    if need > len(car) or not take(need):
        return None
    raw = to_bytes(head + length + 2)
    msg, crc = raw[head:head + length], struct.unpack(">H", raw[head + length:head + length + 2])[0]
    return msg if crc16(msg) == crc else None


def extract(a: np.ndarray, origin, key: str) -> bytes:
    """Recover the message. Raises ValueError if no nonce gives a valid frame."""
    car = carriers(a, key)
    for nonce in range(NONCES):
        msg = _read(a, origin, key, car, nonce)
        if msg is not None:
            return msg
    raise ValueError("no valid v4 frame found")


def changed_cells(cover: np.ndarray, stego: np.ndarray) -> np.ndarray:
    """[y, z, x] cells that differ; every change is coal_ore <-> stone."""
    diff = np.argwhere(cover != stego)
    pairs = {(int(cover[tuple(c)]), int(stego[tuple(c)])) for c in diff}
    if not pairs <= {(COAL, STONE), (STONE, COAL)}:
        raise ValueError("v4 changes must be coal_ore <-> stone only")
    return diff
