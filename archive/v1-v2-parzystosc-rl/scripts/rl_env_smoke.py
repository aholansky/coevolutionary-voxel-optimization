"""Replay the frozen train-001 benchmark through Gymnasium, without training."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from gymnasium.utils.env_checker import check_env as check_gym
from stable_baselines3.common.env_checker import check_env as check_sb3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcstego.episode_sampler import SAMPLER, SIZE, sample_cover  # noqa: E402
from mcstego.parity_v2 import CHANNEL_V2, Edit, active_options, decode_v2  # noqa: E402
from mcstego.rl_env import VoxelParityEnv  # noqa: E402
from mcstego.voxel_episode import GROUP_SIZE  # noqa: E402
from mcstego.voxels.anvil import AnvilWorldReader  # noqa: E402
from mcstego.voxels.cube import verify_world_source  # noqa: E402
from mcstego.window_cost import WindowProblem  # noqa: E402


def visible_increments(obs, width):
    """Greedy receives exactly the observation available to a policy."""
    rows = obs.reshape(-1, GROUP_SIZE, 4)
    xyz = np.rint(rows[:, :, :3] * (SIZE - 1)).astype(int)

    def edits(i):
        return tuple(
            Edit(tuple(map(int, xyz[i, a])), int(rows[i, a, 3]))
            for a in np.flatnonzero(rows[i, :, 3])
        )

    previous = np.count_nonzero(rows[:, :, 3], axis=1) == 1
    history = tuple(edits(i) for i in np.flatnonzero(previous))
    problem = WindowProblem((*history, edits(0)), width)
    return problem.increments((0,) * len(history))


def training_manifest(world: Path, world_id: str) -> dict:
    header = json.loads((world / "mcstego-world-manifest.json").read_text("utf-8"))
    if (
        not isinstance(header, dict)
        or header.get("split") != "train"
        or header.get("world_id") != world_id
    ):
        raise ValueError(f"Expected training world {world_id}")
    return verify_world_source(world)


def checked_reference(world: Path) -> tuple[dict, VoxelParityEnv]:
    reference = json.loads((ROOT / "tests/fixtures/train_001_greedy.json").read_text("utf-8"))
    if (len(reference["cases"]), reference["bits"], reference["sampler"], reference["channel"]) != (
        32,
        32,
        SAMPLER,
        CHANNEL_V2,
    ):
        raise ValueError("Unexpected regression fixture")
    manifest = training_manifest(world, reference["world_id"])
    reader = AnvilWorldReader(world)
    cases = []
    for i, case in enumerate(reference["cases"]):
        cover, _ = sample_cover(reader, manifest, reference["sampler_seed"], i, reference["bits"])
        if case["episode_id"] != i or list(cover.origin) != case["origin"]:
            raise RuntimeError(f"Episode {i}: different input cube")
        cases.append((cover, case["payload"]))

    env = VoxelParityEnv(cases)
    check_gym(env, skip_render_check=True)
    check_sb3(env)
    results = []
    ties = isolated = can_remove = 0
    for i, (cover, payload) in enumerate(cases):
        case = reference["cases"][i]
        problem = WindowProblem(active_options(cover, payload), reference["window_width"])
        cost, path = problem.greedy()
        if (cost, len(path)) != (case["cost"], case["changed_blocks"]):
            raise RuntimeError(f"Episode {i}: baseline differs from the original benchmark")
        isolated += sum(len(part) == 1 for part in problem.components())
        can_remove += sum(any(e.delta < 0 for e in row) for row in problem.options)
        obs, info = env.reset(options={"episode_id": i})
        total = 0
        for j, expected in enumerate(path):
            increments = visible_increments(obs, reference["window_width"])
            action = int(np.argmin(increments))
            ties += len(set(increments)) == 1
            if increments != problem.increments(path[:j]) or action != expected:
                raise RuntimeError(f"Episode {i}, step {j}: different costs or choice")
            obs, reward, done, truncated, info = env.step(action)
            total += reward
            if (
                reward != -increments[action]
                or total != -info["cost"]
                or truncated
                or done != (j + 1 == len(path))
                or obs not in env.observation_space
            ):
                raise RuntimeError(f"Episode {i}, step {j}: invalid transition")
        if (
            info["episode_id"] != i
            or total != -cost
            or env.path != path
            or info["changed_blocks"] != len(path)
            or info["bit_errors"]
        ):
            raise RuntimeError(f"Episode {i}: failed terminal checks")
        results.append(
            {
                "episode_id": i,
                "origin": cover.origin,
                "changed_blocks": info["changed_blocks"],
                "bit_errors": info["bit_errors"],
                "greedy_reward_sum": total,
                "original_ones": decode_v2(cover, len(payload)).count("1"),
                "payload_ones": payload.count("1"),
                "greedy": cost,
                "random": problem.seeded_random(i)[0],
                "beam": problem.beam(16)[0],
            }
        )

    if verify_world_source(world) != manifest:
        raise RuntimeError("Training world changed during the test")
    report = {
        "status": "pass",
        "world_id": manifest["world_id"],
        "source_still_verified": True,
        "world_seed": manifest["seed"],
        "manifest_sha256": manifest["_manifest_sha256"],
        "same_manifest_as_reference": manifest["_manifest_sha256"] == reference["manifest_sha256"],
        "gymnasium_check": "pass",
        "sb3_check": "pass",
        "episodes_matched": len(results),
        "bits_checked": sum(len(payload) for _, payload in cases),
        "bit_errors": sum(r["bit_errors"] for r in results),
        "decisions": sum(r["changed_blocks"] for r in results),
        "mean_cost_greedy": mean(r["greedy"] for r in results),
        "equal_immediate_cost_steps": ties,
        "isolated_groups": isolated,
        "groups_allowing_removal": can_remove,
        "original_ones": sum(r["original_ones"] for r in results),
        "payload_ones": sum(r["payload_ones"] for r in results),
        "cases": results,
    }
    return report, env


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, default=ROOT / "worlds/train/train-001")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    try:
        report, _ = checked_reference(args.world)
        if not args.details:
            report.pop("cases")
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        sys.exit(f"ERROR: {exc}")
