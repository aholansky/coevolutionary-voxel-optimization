"""Jednorazowy pomiar na ośmiu światach train. Uruchom z katalogu projektu.

Zobacz instrukcję w README.md. Odczytuje oryginalne światy bez ich modyfikacji.
Pracuje na tablicach [Y, Z, X]. Wszystkie zapisy wiadomości odbywają się w RAM.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from mcstego.voxel_episode import stable_digest
from mcstego.voxels.anvil import AnvilWorldReader
from mcstego.voxels.cube import verify_world_source

TAGS = {
    "coal_ore": 1,
    "deepslate_coal_ore": 2,
    "stone": 3,
    "deepslate": 4,
    "granite": 5,
    "diorite": 6,
    "andesite": 7,
    "tuff": 8,
    "air": 9,
    "cave_air": 9,
    "void_air": 9,
    "water": 10,
}
DIRECTIONS = np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int)))


def load_train(entry):
    world = Path("worlds/train") / entry["id"]
    manifest = verify_world_source(world)
    assert manifest["minecraft"]["version"] == "1.21.5"
    assert manifest["split"] == "train" and manifest["seed"] == entry["seed"]
    assert manifest["world_id"] == entry["id"]
    region = manifest["analysis_region"]
    assert region["min_chunk_x"] == region["min_chunk_z"] == -16
    assert region["max_chunk_x"] == region["max_chunk_z"] == 15
    reader = AnvilWorldReader(world, cache_size=4)
    a = np.full((384, 512, 512), 9, dtype=np.uint8)
    for iz in range(-16, 16):
        for ix in range(-16, 16):
            chunk = reader.load_chunk(ix, iz)
            assert chunk.status == "minecraft:full" and chunk.data_version == 4325
            z, x = (iz + 16) * 16, (ix + 16) * 16
            for sy, sec in chunk.sections.items():
                if not -4 <= sy <= 19:
                    continue
                y = sy * 16 + 64
                pal = np.array([block(name) for name in sec.palette], dtype=np.uint8)
                tile = a[y : y + 16, z : z + 16, x : x + 16]
                if len(pal) == 1:
                    tile[:] = pal[0]
                else:
                    # W formacie tej wersji indeks nie przekracza granicy słowa 64-bitowego.
                    bits = max(4, (len(pal) - 1).bit_length())
                    data = np.asarray(sec.packed_data, dtype=np.int64).view(np.uint64)
                    shift = np.arange(64 // bits, dtype=np.uint64) * bits
                    idx = ((data[:, None] >> shift) & ((1 << bits) - 1)).ravel()[:4096]
                    tile[:] = pal[idx.reshape(16, 16, 16)]
                for dx, dy, dz in ((0, 0, 0), (7, 13, 5), (15, 15, 15)):
                    assert tile[dy, dz, dx] == block(sec.block_state(dx, dy, dz))
    assert verify_world_source(world) == manifest
    return a, manifest["_manifest_sha256"]


def block(name):
    return TAGS.get(name.removeprefix("minecraft:").split("[")[0], 0)


def coal(a):
    return (a == 1) | (a == 2)


def six(a, positions):
    y, z, x = positions
    return np.stack([a[y + dy, z + dz, x + dx] for dy, dz, dx in DIRECTIONS])


def distribution(a):
    counts = np.stack([np.bincount(layer.ravel(), minlength=11) for layer in a])
    y, z, x = np.where(coal(a))
    inside = (x > 0) & (x < 511) & (z > 0) & (z < 511) & (y > 0) & (y < 383)
    ns = six(a, (y[inside], z[inside], x[inside]))
    degree = coal(ns).sum(axis=0)

    def by_y(mask):
        return np.bincount(y[inside][mask], minlength=384)

    layers = np.column_stack(
        (
            np.arange(-64, 320),
            counts[:, 1],
            counts[:, 2],
            counts[:, 1:9].sum(1),
            by_y(degree >= 0),
            by_y((ns == 9).any(axis=0)),
            by_y((ns == 10).any(axis=0)),
            *[by_y(degree == i) for i in range(7)],
        )
    )
    # Pomijamy całe składowe ucięte na granicy badanego regionu.
    assert y.min() > 0 and y.max() < 383
    labels, _ = ndi.label(coal(a[y.min() : y.max() + 1]))
    boundary = np.unique(
        np.concatenate([labels[:, :, [0, -1]].ravel(), labels[:, [0, -1], :].ravel()])
    )
    sizes = np.bincount(labels.ravel())
    sizes[boundary] = 0
    sizes[0] = 0
    freq = np.bincount(sizes[sizes > 0])
    assert freq[1] == (degree == 0).sum()
    return layers, freq


def pairs(a):
    """Przesuwamy tylko zwykłą rudę węgla wzdłuż osi X. Wynik to lewe końce par."""
    left, right = a[:, :, ::2], a[:, :, 1::2]
    single = ((left == 1) & (right == 3)) | ((left == 3) & (right == 1))
    both = (left == 1) & (right == 1)
    # Obie pozycje mają wspólną, nieruchomą parę sąsiednich rud.
    support = np.zeros_like(both)
    support[1:] |= both[:-1]
    support[:-1] |= both[1:]
    support[:, 1:] |= both[:, :-1]
    support[:, :-1] |= both[:, 1:]
    cand = single & support
    cand[[0, -1]] = False
    cand[:, [0, -1]] = False
    cand[:, :, [0, -1]] = False
    y, z, i = np.where(cand)
    ns = np.vstack([six(a, (y, z, i * 2)), six(a, (y, z, i * 2 + 1))])
    cand[y, z, i] = ~((ns == 9) | (ns == 10)).any(axis=0)
    moving = cand.repeat(2, axis=2)
    if not moving.any():
        return int(single.sum()), 0, np.empty((0, 3), dtype=int)
    # Każda spójna strefa obu możliwych pozycji musi być przy jednym stałym skupisku.
    stationary, _ = ndi.label(coal(a) & ~moving)
    slots, num = ndi.label(moving)
    p = np.where(moving)
    near = six(stationary, p)
    mn = np.full(num + 1, stationary.size)
    mx = np.zeros(num + 1, dtype=int)
    np.minimum.at(mn, slots[p], np.min(np.where(near > 0, near, stationary.size), axis=0))
    np.maximum.at(mx, slots[p], np.max(near, axis=0))
    assert np.all(mx[1:] > 0)
    pos = np.argwhere((mn == mx)[slots[:, :, ::2]])
    pos[:, 2] *= 2
    return int(single.sum()), int(cand.sum()), pos


def ordered(pos):
    # Stały porządek niezależny od bitów, akcji i kierunku pary.
    idx = sorted(range(len(pos)), key=lambda i: stable_digest("coal-pilot-1", pos[i].tolist()))
    return pos[idx]


def status(a):
    mask = coal(a)
    label, _ = ndi.label(mask)
    sizes = np.bincount(label.ravel())
    isolated = np.flatnonzero((sizes == 1)[label] & mask)
    exposure = [np.flatnonzero(mask & ndi.binary_dilation(a == code)) for code in (9, 10)]
    return ((a == 1).sum((1, 2)), np.sort(sizes[1:]), isolated, *exposure)


def test(a, pos, seed, length):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=length)
    v = a.copy()
    changes = 0
    choices = 0
    pos = ordered(pos)
    groups = pos[: 4 * length].reshape(-1, 4, 3)
    natural = (a[tuple(groups.transpose(2, 0, 1))] == 1).sum(axis=1) % 2
    for group, bit, old in zip(groups, bits, natural, strict=True):
        if old == bit:
            continue
        # Zmiana liczby styków ruda-ruda przy wyborze każdej z czterech akcji.
        y, z, x = group.T
        left = coal(six(v, (y, z, x))).sum(0)
        right = coal(six(v, (y, z, x + 1))).sum(0)
        delta = np.where(v[y, z, x] == 1, right - left - 1, left - right - 1)
        choices += int(np.ptp(delta) > 0)
        y, z, x = group[rng.integers(4)]
        v[y, z, x], v[y, z, x + 1] = v[y, z, x + 1], v[y, z, x]
        changes += 1
    # Odbiorca wyznacza pary samodzielnie na podstawie zmodyfikowanej tablicy.
    q = ordered(pairs(v)[2])
    decoded = (v[tuple(q[: 4 * length].T)] == 1).reshape(-1, 4).sum(axis=1) % 2
    errors = int((bits != decoded).sum())
    assert np.array_equal(pos, q) and not errors
    assert all(np.array_equal(be, af) for be, af in zip(status(a), status(v), strict=True))
    assert np.array_equal(v == 2, a == 2) and np.sum(v != a) == 2 * changes
    return length, changes, errors, int(natural.sum()), int(bits.sum()), choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Nowy katalog wyników")
    out = parser.parse_args().out
    if not __debug__:
        raise RuntimeError("Uruchom bez opcji -O, aby działały kontrole poprawności.")
    entries = json.loads(Path("config/seeds.public.json").read_text(encoding="utf-8"))["train"]
    assert [s["id"] for s in entries] == [f"train-{i:03d}" for i in range(1, 9)]
    out.mkdir(parents=True, exist_ok=False)
    layer_rows, size_rows, cap_rows, test_rows, manifests = [], [], [], [], []
    for idx, entry in enumerate(entries, 1):
        name = entry["id"]
        print(name, flush=True)
        a, check = load_train(entry)
        manifests.append([name, check])
        layers, freq = distribution(a)
        layer_rows.extend([name, *r] for r in layers)
        size_rows.extend([name, i, n] for i, n in enumerate(freq) if n)
        for w, h in [(32, 32), (64, 64), (128, 64)]:
            for y in range(0, 64, h):
                for z in range(0, 512, w):
                    for x in range(0, 512, w):
                        b = a[y + 64 : y + 64 + h, z : z + w, x : x + w]
                        n0, n1, pos = pairs(b)
                        key = [name, w, h, w, x - 256, y, z - 256]
                        cap_rows.append([*key, n0, n1, len(pos), len(pos) // 4])
                        length = {32: None, 64: 16, 128: 32}[w]
                        if length and len(pos) >= 4 * length:
                            row = test(b, pos, [20261219, idx, w, x, z, length], length)
                            test_rows.append([*key, *row])
        del a, b

    def save(name, headers, rows):
        with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers.split())
            writer.writerows(rows)

    key = "world size_x size_y size_z x y z "
    save("manifesty", "world sha256", manifests)
    save(
        "warstwy",
        "world y coal deep ore_and_hosts interior air water n0 n1 n2 n3 n4 n5 n6",
        layer_rows,
    )
    save("skupiska", "world size groups", size_rows)
    save("pojemnosc", key + "raw supported safe bits", cap_rows)
    save("odczyt", key + "bits swaps errors cover_ones message_ones varying_contacts", test_rows)
    print("Zakończono. Wszystkie kontrole poprawne.")


if __name__ == "__main__":
    main()
