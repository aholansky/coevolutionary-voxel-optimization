"""Extended test of the v4 coal channel (ROT+V2h) on all train+validation worlds.

For every region of a dense grid it runs the real coder (mcstego.coal_v4):
  * keys k1, k2, k3; random messages of 4, 8 and 16 bytes; for key k1 also
    MAX (a random message of the length max_message_bytes reports) and MAXFIT (one random
    message shortened until it fits: the largest length for that message);
  * checks: decoding with the right key, failure with a wrong key, carrier set and
    order unchanged, changes only coal_ore <-> stone, run time;
  * stores evaluator features of the cover and of the k1 stego regions (8 B and MAX)
    for E1 (analyst ML), E2 (player artefacts), E3 (x-ray per blob), E4 (statistician).

Region sizes (Y, Z, X): S256 = 64x256x256 (Y 0-63, stride 128, the protocol area),
S128h = 128x128x128 (Y 0-127), S128 = 64x128x128 (Y 0-63), S64 = 64x64x64 (Y 0-63);
the last three with grid stride 64 in Z and X. V4_SIZES (space-separated) selects the
sizes, default S256.

usage: python v4_extended.py OUT_PREFIX [N_REGIONS_LIMIT]

Input: runs/v4-extended/cache/<world>.npz (made by dump_codes128.py). Worlds: V4_WORLDS
(space-separated), default train+validation. Needs NumPy, pandas and SciPy.
"""
import os, sys, time, hashlib
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # repository root
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
from mcstego import coal_v4 as v4  # noqa: E402
import features as ft  # noqa: E402

CACHE = os.environ.get("V4_CACHE", os.path.join(ROOT, "runs", "v4-extended", "cache"))
WORLDS = os.environ.get("V4_WORLDS", "").split() or \
    [f"train-{i:03d}" for i in range(1, 9)] + ["validation-001", "validation-002"]
ALL_SIZES = {"S256": (64, 256, 128),  # protocol area (docs/PROTOKOL.md), 9 regions per world
             "S128h": (128, 128, 64), "S128": (64, 128, 64), "S64": (64, 64, 64)}  # (height, side, stride)
# V4_SIZES picks the sizes of a run; the default is the protocol area. The tables v41_* and ext30_*
# were made with V4_SIZES="S128h S128 S64".
SIZE_NAMES = os.environ.get("V4_SIZES", "S256").split()
if not SIZE_NAMES or any(n not in ALL_SIZES for n in SIZE_NAMES):
    raise SystemExit(f"V4_SIZES must name sizes from {sorted(ALL_SIZES)}")
SIZES = {n: ALL_SIZES[n] for n in SIZE_NAMES}
KEYS = ["k1", "k2", "k3"]
PAYLOADS = [4, 8, 16]


def seed(*p):
    return int.from_bytes(hashlib.sha256("|".join(map(str, p)).encode()).digest()[:8], "big")


_W = {}
def world(w):
    if w not in _W:
        d = np.load(os.path.join(CACHE, w + ".npz"))
        _W.clear(); _W[w] = (d["codes"], tuple(int(v) for v in d["origin"]))
    return _W[w]


def region_feats(a, origin):
    f = {**ft.features(a, origin), **ft.global_stats(a), **ft.artefacts(a)}
    if a.shape[0] > 64:  # extend the Y profiles to the full height (bins of 8)
        c = ft.coal(a); prof = c.sum((1, 2)).astype(float); n = max(int(c.sum()), 1); vol = a.size / 1e4
        for i in range(8, a.shape[0] // 8):
            f[f"yprof{i}"] = prof[8 * i:8 * i + 8].sum() / n
            f[f"g_yprof{i}"] = prof[8 * i:8 * i + 8].sum() / vol
    return f


def order_sig(a, key):
    return hashlib.sha256(b"".join(v4.shape_key(c) for c in v4.carriers(a, key))).hexdigest()[:16]


def run_region(args):
    w, size, z0, x0 = args
    h, side, _ = SIZES[size]
    full, org = world(w)
    a = np.ascontiguousarray(full[:h, z0:z0 + side, x0:x0 + side])
    origin = (0, org[1] + z0, org[2] + x0)
    base = dict(world=w, size=size, z=origin[1], x=origin[2])
    bbase = dict(world=w, rsize=size, z=origin[1], x=origin[2])  # blob rows: "size" is the blob's size
    rng = np.random.default_rng(seed("v4ext", w, size, z0, x0))
    coder, regs, blobs = [], [], []
    regs.append({**base, "method": "cover", "payload": 0, "infeasible": False, **region_feats(a, origin)})
    blobs += [{**bbase, "method": "natural", "payload": 0, **r} for r in ft.natural_blob_rows(a, rng)]
    for key in KEYS:
        t = time.perf_counter(); prep = v4.prepare(a, key); t_prep = time.perf_counter() - t
        sig = order_sig(a, key)
        if key == "k1":  # natural carriers of the method: the right negatives for the x-ray evaluator E3
            blobs += [{**bbase, "method": "carrier", "payload": 0, **ft.blob_feats(a, c)} for c in prep[0]]
        plan = [(p, rng.bytes(p)) for p in PAYLOADS]
        if key == "k1":
            t = time.perf_counter(); mx = v4.max_message_bytes(a, origin, key, _prepared=prep)
            t_max = time.perf_counter() - t
            if mx > 0:
                plan.append(("MAX", rng.bytes(mx)))
            # MAXFIT: the sender shortens one random message until it fits (largest length for it)
            long_msg = rng.bytes(len(prep[0]) * 3 // 8)
            n = len(prep[0]) * 3 // 8 - 3
            while n > 0:
                try:
                    v4.embed(a, origin, key, long_msg[:n], _prepared=prep); break
                except v4.CapacityError:
                    n -= 1
            if n > 0:
                plan.append(("MAXFIT", long_msg[:n]))
        for pay, msg in plan:
            row = {**base, "key": key, "payload": pay, "bytes": len(msg), "carriers": len(prep[0]),
                   "t_prepare": t_prep}
            if pay == "MAX":
                row["t_max_search"] = t_max
            t = time.perf_counter()
            try:
                b, rep = v4.embed(a, origin, key, msg, _prepared=prep)
            except v4.CapacityError:
                row.update(fits=False, t_embed=time.perf_counter() - t); coder.append(row); continue
            row.update(fits=True, t_embed=time.perf_counter() - t, nonce=rep.nonce, used=rep.used,
                       skips=rep.skips, changed=rep.changed_blocks, moved=rep.moved_blobs)
            t = time.perf_counter()
            try:
                out = v4.extract(b, origin, key); row["decode_error"] = False
            except ValueError:  # recorded as a failed read instead of stopping the run
                out = None; row["decode_error"] = True
            row["t_extract"] = time.perf_counter() - t
            row["decoded"] = out == msg
            try:
                v4.extract(b, origin, "wrong-" + key); row["wrong_key_rejected"] = False
            except ValueError:
                row["wrong_key_rejected"] = True
            try:
                v4.changed_cells(a, b); row["only_coal_stone"] = True
            except ValueError:
                row["only_coal_stone"] = False
            row["carriers_invariant"] = order_sig(b, key) == sig
            ch, ex = ft.exposed_changes(a, b); row["exposed"] = ex
            coder.append(row)
            if key == "k1" and pay in (8, "MAXFIT"):
                tag = 8 if pay == 8 else 0
                regs.append({**base, "method": "v4", "payload": tag, "infeasible": False, "bits_done": 8 * len(msg),
                             "changed": ch, "exposed": ex, **region_feats(b, origin)})
                tb = ft.touched_blobs(a, b)
                if len(tb) > 60:
                    tb = [tb[i] for i in rng.permutation(len(tb))[:60]]
                blobs += [{**bbase, "method": "v4", "payload": tag, **ft.blob_feats(b, c)} for c in tb]
        if key == "k1":
            for tag in (8, 0):
                if not any(r["method"] == "v4" and r["payload"] == tag for r in regs):
                    regs.append({**base, "method": "v4", "payload": tag, "infeasible": True})
    return coder, regs, blobs


def units(limit=None):
    U = []
    for w in WORLDS:
        for size, (h, side, stride) in SIZES.items():
            for z in range(0, 512 - side + 1, stride):
                for x in range(0, 512 - side + 1, stride):
                    U.append((w, size, z, x))
    return U[:limit] if limit else U


if __name__ == "__main__":
    from multiprocessing import Pool
    out = sys.argv[1]; lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
    U = units(lim)
    if lim:
        U = units()[::max(1, len(units()) // lim)][:lim]
    t0 = time.perf_counter(); C, R, B = [], [], []
    with Pool(4) as p:
        for i, (c, r, b) in enumerate(p.imap(run_region, U, chunksize=1)):
            C += c; R += r; B += b
            if i % 50 == 0:
                print(i, len(U), round(time.perf_counter() - t0), flush=True)
    pd.DataFrame(C).to_csv(out + "_coder.csv", index=False)
    pd.DataFrame(R).to_csv(out + "_regions.csv", index=False)
    pd.DataFrame(B).to_csv(out + "_blobs.csv", index=False)
    print("done", len(U), len(C), len(R), len(B), round(time.perf_counter() - t0), flush=True)
