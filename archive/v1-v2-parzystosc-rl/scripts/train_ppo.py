"""Single CPU integration run. Both worlds belong to the training split."""

import json
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from gymnasium.wrappers import TransformReward
from rl_env_smoke import ROOT, checked_reference, training_manifest
from stable_baselines3 import PPO

from mcstego.episode_sampler import sample_cover
from mcstego.rl_env import VoxelParityEnv
from mcstego.voxel_episode import balanced_bits, stable_digest
from mcstego.voxels.anvil import AnvilWorldReader
from mcstego.voxels.cube import verify_world_source


def evaluate(model, env, cases):
    results = []
    for case in cases:
        obs, _ = env.reset(options={"episode_id": case["episode_id"]})
        total = 0
        for _ in range(case["changed_blocks"]):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total += reward
        if (
            not done
            or truncated
            or info["bit_errors"]
            or total != -info["cost"]
            or info["changed_blocks"] != case["changed_blocks"]
        ):
            raise RuntimeError(f"Invalid PPO rollout for episode {case['episode_id']}")
        results.append((info["cost"], env.path))
    return results


def run():
    torch.set_num_threads(1)
    train = ROOT / "worlds/train"
    print("Checking Gymnasium, SB3 and 32 reference episodes on train-001...", file=sys.stderr)
    reference, evaluation = checked_reference(train / "train-001")
    cases = reference.pop("cases")
    print("Loading 128 training cases from train-002...", file=sys.stderr)
    world = train / "train-002"
    manifest = training_manifest(world, "train-002")
    if manifest["seed"] == reference["world_seed"]:
        raise ValueError("The two pilot worlds must have different seeds")

    reader = AnvilWorldReader(world)
    pool = []
    for i in range(128):
        cover, _ = sample_cover(reader, manifest, 12345, i, 32)
        seed = int.from_bytes(stable_digest("benchmark-payload-v1", 54322, i), "big")
        pool.append((cover, balanced_bits(32, seed)))

    # One unit per isolated edit. Evaluation always uses the original integer cost.
    env = TransformReward(VoxelParityEnv(pool), lambda reward: reward / 512)
    model = PPO("MlpPolicy", env, device="cpu", gamma=1.0, seed=42, n_steps=512)
    before = evaluate(model, evaluation, cases)
    print("Training PPO on CPU for 32768 steps...", file=sys.stderr)
    start = perf_counter()
    model.learn(total_timesteps=32_768)
    elapsed = perf_counter() - start
    print("Evaluating PPO and checking the saved model...", file=sys.stderr)
    after = evaluate(model, evaluation, cases)
    if verify_world_source(world) != manifest:
        raise RuntimeError("Training world changed during the pilot")

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="ppo-pilot-", dir=runs))
    checkpoint = output / "model.zip"
    model.save(checkpoint)
    if after != evaluate(PPO.load(checkpoint, device="cpu"), evaluation, cases):
        raise RuntimeError("Different actions or costs after reloading the model")

    for case, (initial, _), (final, path) in zip(cases, before, after, strict=True):
        case.update(ppo_before=initial, ppo_after=final, ppo_actions=path)
    report = {
        "status": "pass",
        "pilot_only": True,
        "training_world": manifest["world_id"],
        "training_manifest_sha256": manifest["_manifest_sha256"],
        "training_seed": manifest["seed"],
        "training_pairs": len(pool),
        "unique_training_origins": len({c.origin for c, _ in pool}),
        "sampler_seed": 12345,
        "payload_seed": 54322,
        "ppo_seed": model.seed,
        "gamma": model.gamma,
        "reward_divisor": 512,
        "device": str(model.device),
        "n_steps": model.n_steps,
        "batch_size": model.batch_size,
        "n_epochs": model.n_epochs,
        "learning_rate": model.learning_rate,
        "steps": model.num_timesteps,
        "training_seconds": round(elapsed, 3),
        "reload_identical": True,
        "ppo_bit_errors": 0,
        "source_still_verified": True,
        "versions": {p: version(p) for p in ("gymnasium", "stable-baselines3", "torch", "numpy")},
        "reference": reference,
        "mean_cost": {
            k: mean(c[k] for c in cases)
            for k in ("random", "greedy", "beam", "ppo_before", "ppo_after")
        },
        "cases": cases,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "mean_cost": report["mean_cost"]}, indent=2))


if __name__ == "__main__":
    try:
        run()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        sys.exit(f"ERROR: {exc}")
