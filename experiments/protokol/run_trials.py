"""Run planners on the trial table and record the coder outcome of every trial.

Methods share one channel (mcstego.coal_v4): the same carriers, allowed states, legality
check (``_apply``) and reader. Registered now:
  dp         plain planner, a plan with colliding moves is rejected (the reference);
  dp-repair  branch-and-bound repair of such plans (exact unless the budget is reached).

One output row per (trial, method):
  outcome     ok | no_capacity | decode_error (reader raised) | decode_mismatch (other bytes)
  wrong_key   rejected | false_accept (reading with another key returned bytes)
  checks      only_coal_stone, carriers_invariant, y_counts_equal, exposed (changes next to
              air or water, required 0)
  cost        changed, changed_per_bit, moved, used, skips, carriers, changed_chunk_y
              (chunk x Y coal counters that differ), changed_chunks, dp_calls, budget_hit,
              t_embed (s)
MAXFIT rows: the longest prefix of the trial's message that the method fits (0 if none;
the row stays in the table), found by shortening one byte at a time.

usage: python run_trials.py TRIALS.csv OUT.csv [--methods dp,dp-repair] [--workers 4] [--limit N]
Input arrays: runs/v4-extended/cache/<world>.npz (V4_CACHE overrides), see scripts/dump_codes128.py.
"""
import argparse
import csv
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
from mcstego import coal_v4 as v4  # noqa: E402
from mcstego.blocks import AIR_CODE, COAL, WATER  # noqa: E402

CACHE = os.environ.get("V4_CACHE", os.path.join(ROOT, "runs", "v4-extended", "cache"))
METHODS = {"dp": v4.embed, "dp-repair": v4.embed_repair}
CHUNK = 16
FIELDS = ["trial", "world", "z", "x", "key", "payload", "method", "bytes", "outcome", "wrong_key",
          "only_coal_stone", "carriers_invariant", "y_counts_equal", "exposed", "carriers", "used", "skips",
          "moved", "changed", "changed_per_bit", "changed_chunk_y", "changed_chunks", "nonce", "dp_calls",
          "budget_hit", "t_embed"]


def region(world, z, x, height, side):
    d = np.load(os.path.join(CACHE, world + ".npz"))
    org = tuple(int(v) for v in d["origin"])
    zi, xi = z - org[1], x - org[2]
    if zi % CHUNK or xi % CHUNK or z % CHUNK or x % CHUNK:
        raise ValueError("regions must start on chunk borders")
    return np.ascontiguousarray(d["codes"][:height, zi:zi + side, xi:xi + side]), (0, z, x)


def chunk_y_counts(a):
    h, sz, sx = a.shape
    return (a == COAL).reshape(h, sz // CHUNK, CHUNK, sx // CHUNK, CHUNK).sum((2, 4))


def exposed(a, b):
    ch = a != b
    open_ = (a == AIR_CODE) | (a == WATER)
    near = np.zeros_like(open_)
    for ax in range(3):
        for s in (1, -1):
            near |= np.roll(open_, s, axis=ax)  # regions never touch changes at the border (margin 2)
    return int((ch & near).sum())


def measure(a, origin, key, msg, fn, prep, sig):
    row = {"bytes": len(msg)}
    t = time.perf_counter()
    try:
        b, rep = fn(a, origin, key, msg, _prepared=prep)
    except v4.CapacityError:
        row.update(outcome="no_capacity", t_embed=time.perf_counter() - t, carriers=len(prep[0]))
        return row, None
    row["t_embed"] = time.perf_counter() - t
    try:
        out = v4.extract(b, origin, key)
        row["outcome"] = "ok" if out == msg else "decode_mismatch"
    except ValueError:
        row["outcome"] = "decode_error"
    try:
        v4.extract(b, origin, "wrong-" + key)
        row["wrong_key"] = "false_accept"
    except ValueError:
        row["wrong_key"] = "rejected"
    try:
        v4.changed_cells(a, b)
        row["only_coal_stone"] = True
    except ValueError:
        row["only_coal_stone"] = False
    ca, cb = chunk_y_counts(a), chunk_y_counts(b)
    row.update(carriers_invariant=[v4.shape_key(c) for c in v4.carriers(b, key)] == sig,
               y_counts_equal=bool(np.array_equal(ca.sum((1, 2)), cb.sum((1, 2)))),
               exposed=exposed(a, b), carriers=rep.carriers, used=rep.used, skips=rep.skips,
               moved=rep.moved_blobs, changed=rep.changed_blocks,
               changed_per_bit=rep.changed_blocks / max(8 * len(msg), 1),
               changed_chunk_y=int((ca != cb).sum()), changed_chunks=int((ca != cb).any(0).sum()),
               nonce=rep.nonce, dp_calls=rep.dp_calls, budget_hit=rep.budget_hit)
    return row, b


def run_region(args):
    (world, z, x, height, side), trials, methods = args
    a, origin = region(world, z, x, height, side)
    preps, out = {}, []
    for t in trials:
        key = t["key"]
        if key not in preps:
            prep = v4.prepare(a, key)
            preps[key] = (prep, [v4.shape_key(c) for c in prep[0]])
        prep, sig = preps[key]
        msg = bytes.fromhex(t["msg"])
        for m in methods:
            base = {k: t[k] for k in ("trial", "world", "z", "x", "key", "payload")} | {"method": m}
            if t["payload"] != "MAXFIT":
                row, _ = measure(a, origin, key, msg, METHODS[m], prep, sig)
            else:
                n = min(len(msg), len(prep[0]) * 3 // 8 - 3)
                row = None
                while n > 0:
                    row, _ = measure(a, origin, key, msg[:n], METHODS[m], prep, sig)
                    if row["outcome"] != "no_capacity":
                        break
                    n -= 1
                if n <= 0:
                    row = {"bytes": 0, "outcome": "no_capacity", "carriers": len(prep[0])}
            out.append(base | row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trials"); ap.add_argument("out")
    ap.add_argument("--methods", default="dp,dp-repair")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="number of regions (for a quick check)")
    a = ap.parse_args()
    methods = a.methods.split(",")
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise SystemExit(f"unknown method(s) {unknown}; known: {sorted(METHODS)}")
    groups = defaultdict(list)
    with open(a.trials) as f:
        for t in csv.DictReader(f):
            if t["world"].startswith("test"):
                raise SystemExit("test worlds stay sealed (docs/PROTOKOL.md, section 9)")
            groups[(t["world"], int(t["z"]), int(t["x"]), int(t["height"]), int(t["side"]))].append(t)
    jobs = [(g, ts, methods) for g, ts in groups.items()][: a.limit or None]
    rows = []
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as p:
            for r in p.imap(run_region, jobs, chunksize=1):
                rows += r
    else:
        for j in jobs:
            rows += run_region(j)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    print(a.out, len(jobs), "regions", len(rows), "rows")


if __name__ == "__main__":
    main()
