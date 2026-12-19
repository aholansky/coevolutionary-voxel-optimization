"""Pilot of the v4 coal channel (ROT+V2h) on dumped worlds; needs only NumPy.

Reads runs/v4-extended/cache/<world>.npz (codes [Y, Z, X], made by
runs/v4-extended/dump_codes128.py), cuts regions, hides a random message in each one
with mcstego.coal_v4, reads it back and checks the channel's promises.

Example (PowerShell, from the repository root):
    $env:PYTHONPATH = "src"
    .\\.venv\\Scripts\\python.exe scripts\\v4_pilot.py --worlds train-001 train-002 --height 64 --side 128 --bytes 4
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import time
from pathlib import Path

import numpy as np

from mcstego import coal_v4 as v4

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cache", type=Path, default=ROOT / "runs" / "v4-extended" / "cache")
    p.add_argument("--worlds", nargs="+", default=None, help="default: every .npz in --cache")
    p.add_argument("--height", type=int, default=64, help="region height from Y=0 (64 or 128)")
    p.add_argument("--side", type=int, default=128, help="region side in Z and X")
    p.add_argument("--stride", type=int, default=None, help="grid step in Z and X (default: side)")
    p.add_argument("--bytes", type=int, default=4, help="message length; 0 = largest that fits")
    p.add_argument("--key", default="dev-key")
    p.add_argument("--out", type=Path, default=None, help="optional CSV with one row per region")
    a = p.parse_args()
    worlds = a.worlds or sorted(f.stem for f in a.cache.glob("*.npz"))
    stride = a.stride or a.side
    rows = []
    for w in worlds:
        d = np.load(a.cache / f"{w}.npz")
        codes, org = d["codes"], tuple(int(v) for v in d["origin"])
        for z in range(0, codes.shape[1] - a.side + 1, stride):
            for x in range(0, codes.shape[2] - a.side + 1, stride):
                cube = np.ascontiguousarray(codes[:a.height, z:z + a.side, x:x + a.side])
                origin = (org[0], org[1] + z, org[2] + x)
                prep = v4.prepare(cube, a.key)
                seed = hashlib.sha256(f"{w}|{z}|{x}".encode()).digest()
                n = a.bytes if a.bytes > 0 else len(prep[0]) * 3 // 8 - 3
                row = dict(world=w, z=origin[1], x=origin[2], carriers=len(prep[0]))
                t = time.perf_counter()
                while True:
                    msg = hashlib.shake_256(seed).digest(n) if n > 0 else b""
                    try:
                        stego, rep = v4.embed(cube, origin, a.key, msg, _prepared=prep)
                        break
                    except v4.CapacityError:
                        if a.bytes > 0 or n <= 0:
                            stego = None
                            break
                        n -= 1
                row["t_embed_s"] = round(time.perf_counter() - t, 3)
                if stego is None:
                    row.update(fits=False)
                else:
                    ok = v4.extract(stego, origin, a.key) == msg
                    v4.changed_cells(cube, stego)  # raises if anything but coal <-> stone changed
                    same = [v4.shape_key(c) for c in v4.carriers(cube, a.key)] == \
                        [v4.shape_key(c) for c in v4.carriers(stego, a.key)]
                    row.update(fits=True, bytes=len(msg), decoded=ok, carriers_invariant=same,
                               changed=rep.changed_blocks, moved=rep.moved_blobs, skips=rep.skips)
                rows.append(row)
    fit = [r for r in rows if r["fits"]]
    print(f"regions {len(rows)}, message fits in {len(fit)}")
    if fit:
        print(f"decoded {sum(r['decoded'] for r in fit)}/{len(fit)}, "
              f"carriers unchanged {sum(r['carriers_invariant'] for r in fit)}/{len(fit)}")
        print(f"carriers median {int(np.median([r['carriers'] for r in rows]))}, "
              f"message bytes mean {np.mean([r['bytes'] for r in fit]):.1f}, "
              f"changed blocks per message bit {np.mean([r['changed'] / max(8 * r['bytes'], 1) for r in fit]):.1f}")
    if a.out:
        keys = sorted({k for r in rows for k in r})
        with a.out.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)


if __name__ == "__main__":
    main()
