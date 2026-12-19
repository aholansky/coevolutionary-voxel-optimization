"""Compare deterministic, greedy, beam and exact block choices before RL."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcstego.episode_sampler import SAMPLER, sample_cover  # noqa: E402
from mcstego.parity_v2 import (  # noqa: E402
    CHANNEL_V2, active_options, decode_v2, octant, ordered_groups, render_stego,
)
from mcstego.voxel_episode import balanced_bits, groups, stable_digest  # noqa: E402
from mcstego.voxels.anvil import AnvilWorldReader  # noqa: E402
from mcstego.voxels.cube import verify_world_source  # noqa: E402
from mcstego.window_cost import WindowProblem  # noqa: E402

METRIC = "squared-ore-window-delta-v1"
WIDTH = 8


def run(args: argparse.Namespace) -> dict:
    world = args.world.resolve(strict=True)
    header = json.loads((world / "mcstego-world-manifest.json").read_text(encoding="utf-8"))
    if not isinstance(header, dict) or header.get("split") != "train":
        raise ValueError("Only training worlds are enabled in this pilot")
    manifest = verify_world_source(world)
    reader = AnvilWorldReader(world)
    cases = []
    for episode_id in range(args.start, args.start + args.episodes):
        cover, attempts = sample_cover(reader, manifest, args.sampler_seed, episode_id, args.bits)
        seed = int.from_bytes(stable_digest("benchmark-payload-v1", args.payload_seed, episode_id),
                              "big")
        payload = balanced_bits(args.bits, seed)
        problem = WindowProblem(active_options(cover, payload), WIDTH)
        first = (0,) * len(problem.options)
        last = tuple(len(row) - 1 for row in problem.options)
        oracle, workload = problem.oracle(args.oracle_budget)
        policies = {
            "first": (problem.cost(first), first),
            "last": (problem.cost(last), last),
            "random": problem.seeded_random(episode_id),
            "greedy": problem.greedy(),
            "beam": problem.beam(args.beam_width),
        }
        if oracle is not None:
            policies["exact"] = oracle
            if any(score < oracle[0] for score, _ in policies.values()):
                raise RuntimeError("An approximate policy scored below the exact optimum")
        costs = {}
        for name, (claimed_cost, path) in policies.items():
            if len(path) != len(problem.options) or problem.cost(path) != claimed_cost:
                raise RuntimeError(f"Policy {name} returned an invalid solution")
            # Fresh receiver sees only the resulting voxels and the bit count.
            stego = render_stego(cover, problem.edits(path))
            if decode_v2(stego, args.bits) != payload:
                raise RuntimeError(f"Policy {name} failed independent decoding")
            changes = sum(cover.palette[a] != stego.palette[b] for a, b in
                          zip(cover.iter_ids(), stego.iter_ids(), strict=True))
            if changes != len(problem.options):
                raise RuntimeError(f"Policy {name} changed the number of flips")
            costs[name] = claimed_cost
        cases.append({
            "episode_id": episode_id, "origin": cover.origin,
            "capacity_attempts": attempts, "payload_bits": args.bits,
            "changed_blocks": len(problem.options), "costs": costs, "bit_errors": 0,
            "oracle_required_assignments": workload,
            "largest_interaction_component": max(map(len, problem.components()), default=0),
            "v1_group_octants": dict(Counter(octant(g, cover.shape)
                                             for g in groups(cover)[:args.bits])),
            "v2_group_octants": dict(Counter(octant(g, cover.shape)
                                             for g in ordered_groups(cover)[:args.bits])),
        })

    if verify_world_source(world) != manifest:
        raise RuntimeError("Source verification changed over the run")
    exact_cases = [case["costs"] for case in cases if "exact" in case["costs"]]
    costs_by_policy = {name: mean(case["costs"][name] for case in cases)
                       for name in ("first", "last", "random", "greedy", "beam")}
    report = {
        "status": "pass", "pilot_only": True, "world_id": manifest["world_id"],
        "manifest_sha256": manifest["_manifest_sha256"], "source_still_verified": True,
        "channel": CHANNEL_V2, "cost": METRIC, "window_width": WIDTH, "sampler": SAMPLER,
        "sampler_seed": args.sampler_seed, "payload_seed": args.payload_seed,
        "bits": args.bits, "beam_width": args.beam_width,
        "episodes": len(cases), "unique_origins": len({case["origin"] for case in cases}),
        "episode_start": args.start, "bit_errors_all_policies": 0,
        "oracle_assignment_budget": args.oracle_budget, "exact_episodes": len(exact_cases),
        "greedy_suboptimal_on_exact": sum(c["greedy"] > c["exact"] for c in exact_cases),
        "beam_beats_greedy": sum(c["costs"]["beam"] < c["costs"]["greedy"] for c in cases),
        "beam_suboptimal_on_exact": sum(c["beam"] > c["exact"] for c in exact_cases),
        "mean_gap_to_exact": {name: mean(c[name] - c["exact"] for c in exact_cases)
                              if exact_cases else None for name in ("greedy", "beam")},
        "fully_covered_octants_v1": sum(len(c["v1_group_octants"]) == 8 for c in cases),
        "fully_covered_octants_v2": sum(len(c["v2_group_octants"]) == 8 for c in cases),
        "mean_cost": costs_by_policy,
    }
    if args.details:
        report["cases"] = cases
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, default=ROOT / "worlds/train/train-001")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--bits", type=int, default=32)
    parser.add_argument("--sampler-seed", type=int, default=12345)
    parser.add_argument("--payload-seed", type=int, default=54321)
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--oracle-budget", type=int, default=65_536)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.episodes <= 128 and args.start >= 0 and 2 <= args.bits <= 128
            and args.bits % 2 == 0 and 1 <= args.beam_width <= 128
            and 0 <= args.oracle_budget <= 1_048_576):
        parser.error("Invalid pilot limits; use an even bit count, 2..128")
    try:
        print(json.dumps(run(args), indent=2, sort_keys=True))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
