"""Table of trials for the algorithm comparison (docs/PROTOKOL.md, section 6).

Written once, before any measurement; every method and every control reads its messages
from this table only. One row per (region, key, payload):
  * regions: 256x64x256 (Y 0-63), grid stride 128 in Z and X, 9 per world;
  * keys k1, k2, k3 with the same bytes in a region, so that key and content effects
    can be told apart;
  * payloads 8 B (main comparison), 16 B (common high load) and MAXFIT (k1 only: a
    128-byte message whose longest fitting prefix each method finds for itself).
The bytes come from SHA-256 counters seeded by (RUN, world, z, x, payload), so the table
does not depend on the order of rows or on any other random draw (feature sampling uses
its own generator).

usage: python trials.py OUT.csv [WORLD ...]     (default: train-001..008, validation-001..002)
"""
import csv
import hashlib
import sys

RUN = "protokol-1.1"
SIDE, HEIGHT, STRIDE, SPAN, ORIGIN = 256, 64, 128, 512, (0, -256, -256)  # cache arrays: 512x512 from (-256, -256)
KEYS = ("k1", "k2", "k3")
PAYLOADS = (8, 16)
MAXFIT_BYTES = 128
DEFAULT_WORLDS = [f"train-{i:03d}" for i in range(1, 9)] + ["validation-001", "validation-002"]


def message(world: str, z: int, x: int, payload, n: int) -> bytes:
    out, i = b"", 0
    while len(out) < n:
        out += hashlib.sha256(f"{RUN}|{world}|{z}|{x}|{payload}|{i}".encode()).digest()
        i += 1
    return out[:n]


def rows(worlds):
    for w in worlds:
        if w.startswith("test"):
            raise SystemExit("test worlds stay sealed until the final evaluation (docs/PROTOKOL.md, section 9)")
        for zi in range(0, SPAN - SIDE + 1, STRIDE):
            for xi in range(0, SPAN - SIDE + 1, STRIDE):
                z, x = ORIGIN[1] + zi, ORIGIN[2] + xi
                for payload in PAYLOADS:
                    msg = message(w, z, x, payload, payload)
                    for key in KEYS:
                        yield dict(world=w, z=z, x=x, height=HEIGHT, side=SIDE, key=key,
                                   payload=payload, msg=msg.hex())
                yield dict(world=w, z=z, x=x, height=HEIGHT, side=SIDE, key="k1", payload="MAXFIT",
                           msg=message(w, z, x, "MAXFIT", MAXFIT_BYTES).hex())


if __name__ == "__main__":
    out, worlds = sys.argv[1], sys.argv[2:] or DEFAULT_WORLDS
    table = list(rows(worlds))
    for i, r in enumerate(table):
        r["trial"] = f"T{i:05d}"
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["trial", "world", "z", "x", "height", "side", "key", "payload", "msg"])
        wr.writeheader()
        wr.writerows(table)
    print(out, len(table), "trials")
