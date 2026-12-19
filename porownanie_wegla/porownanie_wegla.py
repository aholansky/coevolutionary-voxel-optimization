"""Porównanie pojemności i liczby zmienionych bloków rudy na 8 światach train.

Umieść rozpakowany katalog porownanie_wegla obok src w projekcie.
Z katalogu projektu z zainstalowanym mcstego, NumPy i SciPy uruchom polecenie
python porownanie_wegla/porownanie_wegla.py

Wariant z pojedynczymi blokami to kontrola geometrii bez zapisu bitów.
Dwa warianty przesuwające skupiska używają potem tej samej reguły v3.
Skrypt nie zmienia plików świata. Każda próba dotyczy jednej wiadomości na kostkę.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from analiza import coal, load_train, ordered, pairs, six, status
from scipy import ndimage as ndi


def quota(a):
    return (a == 1).reshape(64, 4, 16, 4, 16).sum(axis=(2, 4))


def eligible(a):
    mask = ((a == 1) | (a == 3)) & ~ndi.binary_dilation((a == 9) | (a == 10))
    mask[[0, -1]] = False
    mask[:, [0, -1]] = False
    mask[:, :, [0, -1]] = False
    return mask


def scatter(a, rng):
    mask = eligible(a)
    b = a.copy()
    b[mask] = 3
    count = quota(a) - quota(b)
    for y, iz, ix in np.argwhere(count > 0):
        block = (y, slice(16 * iz, 16 * iz + 16), slice(16 * ix, 16 * ix + 16))
        coords = np.flatnonzero(mask[block])
        b[block].flat[rng.choice(coords, size=count[y, iz, ix], replace=False)] = 1
    assert np.array_equal(quota(a), quota(b)) and np.array_equal(a == 2, b == 2)
    return b


def singles(a):
    p = np.array(np.where(coal(a[1:-1, 1:-1, 1:-1]))) + 1
    return int((~coal(six(a, p)).any(axis=0)).sum())


def move(a, rng, need):
    label, _ = ndi.label(coal(a))
    b = a.copy()
    place = eligible(a)
    first = None
    for i, s in enumerate(ndi.find_objects(label), 1):
        old = tuple(k + sl.start for k, sl in zip(np.where(label[s] == i), s, strict=True))
        if not (place[old] & (a[old] == 1)).all():
            continue
        if len(old[0]) == 1:
            continue
        y, z, x = old
        # Całe skupisko przesuwa się poziomo. Każdy blok zostaje w swoim chunku.
        zr = z % 16
        xr = x % 16
        dz, dx = np.mgrid[-zr.min() : 16 - zr.max(), -xr.min() : 16 - xr.max()]
        nz = z + dz.reshape(-1, 1)
        nx = x + dx.reshape(-1, 1)
        ok = place[y, nz, nx].all(1) & ((dz.ravel() != 0) | (dx.ravel() != 0))
        if not ok.any():
            continue
        nz = nz[ok]
        nx = nx[ok]
        b[old] = 3
        ok = (b[y, nz, nx] == 3).all(1)
        for dy, dz, dx in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            ok &= ~coal(b[y + dy, nz + dz, nx + dx]).any(1)
        if ok.any():
            j = rng.choice(np.flatnonzero(ok))
            b[y, nz[j], nx[j]] = 1
            if need and first is None and len(pairs(b)[2]) >= 64:
                first = b.copy()
        else:
            b[old] = 1
    return b, first


def write_read(original, carrier, positions, seed):
    """Koszt mierzony liczbą bloków różniących się od pierwotnej kostki."""
    rg = np.random.default_rng(seed)
    bits = rg.integers(0, 2, size=16)
    v = carrier.copy()
    pos = ordered(positions)
    for group, bit in zip(pos[:64].reshape(16, 4, 3), bits, strict=True):
        if (v[tuple(group.T)] == 1).sum() % 2 != bit:
            y, z, x = group[rg.integers(4)]
            v[y, z, x], v[y, z, x + 1] = v[y, z, x + 1], v[y, z, x]
    q = ordered(pairs(v)[2])
    decoded = (v[tuple(q[:64].T)] == 1).reshape(16, 4).sum(axis=1) % 2
    assert np.array_equal(pos, q) and np.array_equal(decoded, bits)
    assert np.array_equal(quota(original), quota(v)) and np.array_equal(original == 2, v == 2)
    assert all(
        np.array_equal(before, after)
        for before, after in zip(status(original), status(v), strict=True)
    )
    return int(np.sum(v != original))


def main():
    if not __debug__:
        raise RuntimeError("Uruchom bez opcji -O, aby działały kontrole.")
    entries = json.loads(Path("config/seeds.public.json").read_text(encoding="utf-8"))["train"]
    assert [s["id"] for s in entries] == [f"train-{i:03d}" for i in range(1, 9)]
    rng = np.random.default_rng(20261219)
    t = Counter()
    for i, entry in enumerate(entries, 1):
        print(entry["id"], flush=True)
        full, _ = load_train(entry)
        for z in range(0, 512, 64):
            for x in range(0, 512, 64):
                a = full[64:128, z : z + 64, x : x + 64]
                pos = pairs(a)[2]
                ok = len(pos) >= 64
                seed = [20261219, i, 64, x, z, 16]
                t["kostki"] += 1
                if ok:
                    direct = write_read(a, a, pos, seed)
                    t.update(
                        v3=1,
                        zmiany_v3=direct,
                        samotne=singles(a),
                        samotne_po_losowaniu=singles(scatter(a, rng)),
                        rudy_wewnatrz=int(coal(a[1:-1, 1:-1, 1:-1]).sum()),
                    )
                b, first = move(a, np.random.default_rng([737, i, x, z]), not ok)
                moved = pairs(b)[2]
                if len(moved) >= 64:
                    cost = write_read(a, b, moved, seed)
                    t["po_przeniesieniu"] += 1
                    if ok:
                        t.update(wspolne=1, wspolne_v3=direct, wspolne_przeniesione=cost)
                if first is not None:
                    cost = write_read(a, first, pairs(first)[2], seed)
                    t.update(dodatkowe=1, zmiany_dodatkowe=cost)
    print(dict(t))
    print("Wariant awaryjny łącznie", t["v3"] + t["dodatkowe"], "z", t["kostki"])
    print(
        "Średnie liczby zmian na wspólnych kostkach",
        t["wspolne_v3"] / t["wspolne"],
        t["wspolne_przeniesione"] / t["wspolne"],
    )
    print("Średnia liczba zmian na dodatkowych kostkach", t["zmiany_dodatkowe"] / t["dodatkowe"])


if __name__ == "__main__":
    main()
