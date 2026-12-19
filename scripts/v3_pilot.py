"""Capacity, decoding and policy comparison for coal channel v3.1 on training worlds.

In memory only: worlds are read, never written. For every aligned 64^3 cube at
Y = 0..63 in the analysis region of each training world the script measures v3.1
capacity, embeds one seeded random message with several policies, decodes it from
the stego array alone and checks the preserved quantities. Results go to a new
folder under runs/.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcstego import coal_v3 as v3  # noqa: E402
from mcstego.voxel_episode import stable_digest  # noqa: E402
from mcstego.voxels.anvil import AnvilWorldReader  # noqa: E402
from mcstego.voxels.cube import verify_world_source  # noqa: E402

SIZE = 64
Y_MIN = 0


def load_codes(world: Path, region: dict, y_min: int, height: int) -> tuple[np.ndarray, tuple]:
    """Codes [Y, Z, X] for the whole analysis region and Y in [y_min, y_min + height)."""
    reader = AnvilWorldReader(world, cache_size=4)
    cx0, cx1 = region["min_chunk_x"], region["max_chunk_x"]
    cz0, cz1 = region["min_chunk_z"], region["max_chunk_z"]
    a = np.full((height, (cz1 - cz0 + 1) * 16, (cx1 - cx0 + 1) * 16), v3.AIR_CODE, dtype=np.uint8)
    for cz in range(cz0, cz1 + 1):
        for cx in range(cx0, cx1 + 1):
            chunk = reader.load_chunk(cx, cz)
            if chunk.status != "minecraft:full":
                raise ValueError(f"Chunk {cx},{cz} is not fully generated")
            z, x = (cz - cz0) * 16, (cx - cx0) * 16
            for sy, sec in chunk.sections.items():
                lo = sy * 16 - y_min
                if lo + 16 <= 0 or lo >= height:
                    continue
                lut = np.array([v3.code_of(s) for s in sec.palette], dtype=np.uint8)
                if len(lut) == 1:
                    tile = np.full((16, 16, 16), lut[0], dtype=np.uint8)
                else:
                    bits = max(4, (len(lut) - 1).bit_length())
                    data = np.asarray(sec.packed_data, dtype=np.int64).view(np.uint64)
                    shift = np.arange(64 // bits, dtype=np.uint64) * bits
                    idx = ((data[:, None] >> shift) & np.uint64((1 << bits) - 1)).ravel()[:4096]
                    tile = lut[idx.astype(np.int64).reshape(16, 16, 16)]
                    for dx, dy, dz in ((0, 0, 0), (7, 13, 5), (15, 15, 15)):
                        if tile[dy, dz, dx] != v3.code_of(sec.block_state(dx, dy, dz)):
                            raise RuntimeError("Packed section decoding mismatch")
                top, bottom = max(lo, 0), min(lo + 16, height)
                a[top:bottom, z : z + 16, x : x + 16] = tile[top - lo : bottom - lo]
    return a, (y_min, cz0 * 16, cx0 * 16)


def run_cube(cube, origin, key, bits, weights, budget, seed):
    task = v3.make_task(cube, origin, key, bits)
    policies = {
        "random": v3.random_path(task, seed),
        "greedy_d8": v3.greedy(task, v3.Weights(lam=0.0, mu=0.0)),
        "greedy": v3.greedy(task, weights),
    }
    best = v3.exact(task, weights, budget)
    if best is not None:
        policies["exact"] = best
    out = {}
    before = v3.axis_contacts(cube)
    for name, path in policies.items():
        stego = v3.apply_swaps(cube, v3.chosen(task, path))
        if not np.array_equal(v3.decode(stego, origin, key, len(bits)), bits):
            raise RuntimeError(f"{name}: decoding failed")
        if not v3.same_invariants(cube, stego, origin):
            raise RuntimeError(f"{name}: a preserved quantity changed")
        d = v3.delta(cube, v3.chosen(task, path))
        if not np.array_equal(v3.axis_contacts(stego) - before, d.contacts):
            raise RuntimeError(f"{name}: local contact delta disagrees with a full recount")
        out[name] = {"cost": d.cost(weights), "d8": d.d8, "hist": list(d.hist),
                     "contacts": list(d.contacts), "changed": int((stego != cube).sum())}
    if "exact" in out and any(r["cost"] < out["exact"]["cost"] - 1e-9 for r in out.values()):
        raise RuntimeError("A policy scored below the exact optimum")
    return task, out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=16)
    parser.add_argument("--key", default="mcstego-dev-key-1", help="Stego key (keep secret in use)")
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--mu", type=float, default=1.0)
    parser.add_argument("--exact-budget", type=int, default=1_048_576)
    parser.add_argument("--worlds", nargs="*", default=[f"train-{i:03d}" for i in range(1, 9)])
    args = parser.parse_args()
    weights = v3.Weights(lam=args.lam, mu=args.mu)
    out = Path(tempfile.mkdtemp(prefix="v3-pilot-", dir=ROOT / "runs"))
    cap_rows, ep_rows = [], []
    totals: dict[str, dict] = {}
    start = time.perf_counter()
    for name in args.worlds:
        world = ROOT / "worlds" / "train" / name
        manifest = verify_world_source(world)
        if manifest["split"] != "train" or manifest["minecraft"]["version"] != "1.21.5":
            raise ValueError("The pilot reads Java 1.21.5 training worlds only")
        full, (oy, oz0, ox0) = load_codes(world, manifest["analysis_region"], Y_MIN, SIZE)
        print(name, flush=True)
        for z in range(0, full.shape[1] - SIZE + 1, SIZE):
            for x in range(0, full.shape[2] - SIZE + 1, SIZE):
                cube = full[:, z : z + SIZE, x : x + SIZE]
                origin = (oy, oz0 + z, ox0 + x)
                pairs = v3.candidate_pairs(cube, origin, args.key)
                n_x = int((pairs[:, 3] == v3.AXIS_X).sum())
                cap_rows.append([name, origin[2], origin[0], origin[1], len(pairs), n_x,
                                 len(pairs) - n_x, len(pairs) // v3.GROUP])
                if len(pairs) < v3.GROUP * args.bits:
                    continue
                seed = int.from_bytes(stable_digest("v3-pilot-bits", name, origin), "big")
                bits = np.random.default_rng(seed).integers(0, 2, size=args.bits)
                task, res = run_cube(cube, origin, args.key, bits, weights,
                                     args.exact_budget, seed + 1)
                swaps_x = int((task.options[:, 0, 3] == v3.AXIS_X).sum())
                for policy, r in res.items():
                    ep_rows.append([name, origin[2], origin[0], origin[1], len(task.options),
                                    swaps_x, policy, round(r["cost"], 6), r["d8"], *r["contacts"],
                                    sum(r["contacts"]), r["changed"]])
                    t = totals.setdefault(policy, {"cubes": 0, "cost": 0.0, "contacts": [0, 0, 0],
                                                   "cubes_contacts_down": 0})
                    t["cubes"] += 1
                    t["cost"] += r["cost"]
                    t["contacts"] = [a + b for a, b in
                                     zip(t["contacts"], r["contacts"], strict=True)]
                    t["cubes_contacts_down"] += int(sum(r["contacts"]) < 0)
        if verify_world_source(world) != manifest:
            raise RuntimeError(f"{name} changed during the run")

    def save(file, header, rows):
        with (out / file).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header.split())
            writer.writerows(rows)

    save("capacity.csv", "world x y z pairs pairs_x pairs_z bits", cap_rows)
    save("episodes.csv", "world x y z swaps swap_groups_x policy cost d8 dc_y dc_z dc_x dc_total "
         "changed", ep_rows)
    usable = sum(r[-1] >= args.bits for r in cap_rows)
    summary = {
        "channel": v3.CHANNEL_V3, "bits": args.bits, "cube": SIZE, "y_min": Y_MIN,
        "weights": {"lam": args.lam, "mu": args.mu}, "worlds": args.worlds,
        "cubes": len(cap_rows), "usable_cubes": usable,
        "pairs_x": sum(r[5] for r in cap_rows), "pairs_z": sum(r[6] for r in cap_rows),
        "bit_errors": 0, "invariant_failures": 0,
        "policies": {k: {**v, "mean_cost": v["cost"] / v["cubes"]} for k, v in totals.items()},
        "seconds": round(time.perf_counter() - start, 1),
        "note": "Key is a development key; results are in-memory only.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
