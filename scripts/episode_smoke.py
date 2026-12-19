"""Run or decode the in-memory parity-channel smoke test on Minecraft voxels."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcstego.episode_sampler import SAMPLER, sample_cover  # noqa: E402
from mcstego.voxel_episode import (  # noqa: E402
    CHANNEL, ParityEpisode, balanced_bits, decode, stable_digest,
)
from mcstego.voxels.anvil import AnvilWorldReader  # noqa: E402
from mcstego.voxels.cube import (  # noqa: E402
    VoxelCube, load_cube, verify_world_source, write_cube,
)


def cube_digest(cube: VoxelCube) -> str:
    payload_hash = hashlib.sha256(cube.voxels).hexdigest()
    return stable_digest(cube.origin, cube.shape, cube.palette, payload_hash).hex()


def read_stego(path: Path, length: int) -> str:
    cube = load_cube(path)
    if cube.source.get("channel") != CHANNEL or cube.source.get("role") != "stego":
        raise ValueError("Expected a stego MCVX from this pilot")
    return decode(cube, length)


def run(args: argparse.Namespace) -> dict:
    if args.episode_id < 0 or not (2 <= args.bits <= 512):
        raise ValueError("Expected a nonnegative episode ID and 2..512 payload bits")
    payload = balanced_bits(args.bits, args.payload_seed)
    world = args.world.resolve(strict=True)
    header = json.loads((world / "mcstego-world-manifest.json").read_text(encoding="utf-8"))
    if not isinstance(header, dict) or header.get("split") != "train":
        raise ValueError("Only train is enabled in this pilot")
    output = args.stego_out.resolve() if args.stego_out else None
    if output is not None:
        if output.suffix.lower() != ".mcvx":
            raise ValueError("Use a .mcvx extension for the optional audit file")
        if output.is_relative_to(world) or output.is_relative_to((ROOT / "worlds").resolve()):
            raise ValueError("Write the audit file outside all source worlds, e.g. under runs/")

    manifest = verify_world_source(world)
    cover, attempts = sample_cover(AnvilWorldReader(world), manifest, args.sampler_seed,
                                   args.episode_id, args.bits)
    episode = ParityEpisode(cover, payload)
    observation = episode.observe()
    while observation is not None:
        move = observation.actions[0 if args.policy == "first" else -1]
        observation = episode.step(move)

    stego = episode.stego()
    cover_bits = decode(cover, args.bits)
    recovered = decode(stego, args.bits)
    differences = sum(a != b for a, b in zip(payload, recovered, strict=True))
    initial_mismatches = sum(a != b for a, b in zip(payload, cover_bits, strict=True))
    observed_changes = sum(
        cover.palette[a] != stego.palette[b]
        for a, b in zip(cover.iter_ids(), stego.iter_ids(), strict=True)
    )
    if (differences != 0 or observed_changes != episode.changes
            or observed_changes != initial_mismatches):
        raise RuntimeError("Round-trip or planned changes check failed")
    if verify_world_source(world) != manifest:
        raise RuntimeError("Source verification changed over the run")
    if output is not None:
        write_cube(output, stego, overwrite=False)
        if read_stego(output, args.bits) != payload:
            raise RuntimeError("Audit file failed independent read-back")

    return {
        "status": "pass", "channel": CHANNEL, "sampler": SAMPLER,
        "world_id": manifest["world_id"], "source_manifest_sha256": manifest["_manifest_sha256"],
        "episode_id": args.episode_id, "sampler_seed": args.sampler_seed,
        "payload_seed": args.payload_seed, "policy": args.policy,
        "origin": cover.origin, "shape": cover.shape,
        "attempts": attempts, "capacity_bits": episode.capacity,
        "payload_bits": args.bits, "input_bits": payload, "recovered_bits": recovered,
        "bit_errors": differences, "changed_blocks": observed_changes,
        "cover_bit_errors": initial_mismatches, "source_still_verified": True,
        "cover_sha256": cube_digest(cover), "stego_sha256": cube_digest(stego),
        "audit_file": str(output) if output is not None else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    smoke = modes.add_parser("run")
    smoke.add_argument("--world", type=Path, default=ROOT / "worlds/train/train-001")
    smoke.add_argument("--episode-id", type=int, default=0)
    smoke.add_argument("--sampler-seed", type=int, default=12345)
    smoke.add_argument("--payload-seed", type=int, default=54321)
    smoke.add_argument("--bits", type=int, default=32)
    smoke.add_argument("--policy", choices=("first", "last"), default="first")
    smoke.add_argument("--stego-out", type=Path)
    receiver = modes.add_parser("decode")
    receiver.add_argument("--stego", type=Path, required=True)
    receiver.add_argument("--bits", type=int, required=True)
    args = parser.parse_args()
    try:
        result = run(args) if args.mode == "run" else {
            "recovered_bits": read_stego(args.stego, args.bits),
        }
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
