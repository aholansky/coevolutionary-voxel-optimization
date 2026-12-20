"""Why does the x-ray evaluator E3 score above 0.5 on the real v4 coder?

For each region (stride 128, sizes from V4_SIZES as in v4_extended.py, all 30 worlds) and key k1 it embeds
8 B and MAXFIT messages and stores per-blob features for
  carrier : every natural v4 carrier of the cover (unique shape, buried) - the right negatives
  b5      : every natural buried blob >= 5 (the negatives E3 used so far, includes repeated shapes)
  pre     : blobs that the coder moves, at their ORIGINAL place in the cover (no change at all)
  post    : the same blobs after the move, in the stego region
If E3 separates `pre` from `carrier` as well as `post` from `carrier`, the signal is which
blobs the coder picks (a property the cover already has), not a trace of the move.
usage: python v4_e3_control.py OUT.csv
"""
import os, sys, hashlib
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # repository root
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
from mcstego import coal_v4 as v4  # noqa: E402
import features as ft  # noqa: E402
import v4_extended as ve  # noqa: E402

WORLDS = [f"train-{i:03d}" for i in range(1, 9)] + ["validation-001", "validation-002"] + \
    [f"extended-{i:03d}" for i in range(1, 21)]


def run(args):
    w, size, z0, x0 = args
    h, side, _ = ve.SIZES[size]
    full, org = ve.world(w)
    a = np.ascontiguousarray(full[:h, z0:z0 + side, x0:x0 + side])
    origin = (0, org[1] + z0, org[2] + x0)
    base = dict(world=w, rsize=size, z=origin[1], x=origin[2])
    rng = np.random.default_rng(ve.seed("e3ctl", w, size, z0, x0))
    prep = v4.prepare(a, "k1")
    rows = [{**base, "group": "carrier", "payload": 0, **ft.blob_feats(a, c)} for c in prep[0]]
    rows += [{**base, "group": "b5", "payload": 0, **ft.blob_feats(a, c)} for c in ft.carriers_buried(a)]
    long_msg = rng.bytes(max(len(prep[0]) * 3 // 8, 1))
    for tag in (8, 0):
        if tag:
            msg = rng.bytes(8)
            try:
                b, rep = v4.embed(a, origin, "k1", msg, _prepared=prep)
            except v4.CapacityError:
                continue
        else:
            n = len(prep[0]) * 3 // 8 - 3; b = None
            while n > 0 and b is None:
                try:
                    b, rep = v4.embed(a, origin, "k1", long_msg[:n], _prepared=prep)
                except v4.CapacityError:
                    n -= 1
            if b is None:
                continue
        for old, new in rep.changes:
            rows.append({**base, "group": "pre", "payload": tag, "moved_by": "shift" if _is_shift(old, new) else "turn",
                         **ft.blob_feats(a, old)})
            rows.append({**base, "group": "post", "payload": tag, "moved_by": "shift" if _is_shift(old, new) else "turn",
                         **ft.blob_feats(b, new)})
    return rows


def _is_shift(old, new):
    d = np.round(new.mean(0) - old.mean(0)).astype(int)
    return set(map(tuple, old + d)) == set(map(tuple, new))


if __name__ == "__main__":
    from multiprocessing import Pool
    # stride 128 for every size; V4_SIZES as in v4_extended.py (v4.0 control: V4_SIZES="S128h S128")
    U = [(w, s, z, x) for w in WORLDS for s, (_, side, _) in ve.SIZES.items()
         for z in range(0, 512 - side + 1, 128) for x in range(0, 512 - side + 1, 128)]
    out = []
    with Pool(4) as p:
        for r in p.imap(run, U, chunksize=1):
            out += r
    pd.DataFrame(out).to_csv(sys.argv[1], index=False)
    print("done", len(U), len(out))
