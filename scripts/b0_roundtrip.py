"""One bounded B0 smoke test: write with Minecraft, read with AnvilWorldReader."""

from __future__ import annotations

import argparse
import json
import queue
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mcstego.core.geometry import Bounds, Position  # noqa: E402
from mcstego.strategies.b0 import B0Strategy, ProbabilityModel  # noqa: E402
from mcstego.voxels.anvil import AnvilWorldReader  # noqa: E402
from mcstego.voxels.cube import validate_extraction_bounds, verify_world_source  # noqa: E402
from mcstego.worldgen.anvil import sha256_file  # noqa: E402
from mcstego.worldgen.generator import _ServerProcess  # noqa: E402
from mcstego.worldgen.nbt import read_level_metadata  # noqa: E402
from mcstego.worldgen.runtime import find_java, write_json_atomic  # noqa: E402

VERSION = "1.21.5"
SERVER_SHA256 = "ae7681dadce21b6b4017d28e7eb567d86b6c100a6969994f540b9e54f812dc29"
SIZE = 32
ORIGIN = (-16, 32, -16)
BIT_COUNT = 256
PAYLOAD_SEED = 12345
MODEL_PATH = PROJECT_ROOT / "data" / "legacy" / "ore_distribution.json"
MANIFEST = "mcstego-world-manifest.json"
JAVA_STATES = {
    "stone": "minecraft:stone",
    "coal_ore": "minecraft:coal_ore",
    "deepslate": "minecraft:deepslate[axis=y]",
    "deepslate_coal_ore": "minecraft:deepslate_coal_ore",
}


class TestVolume:
    """Read an Anvil world; writes only update a dictionary in RAM."""

    def __init__(self, reader: AnvilWorldReader, bounds: Bounds) -> None:
        self.reader = reader
        self.bounds = bounds
        self.overlay: dict[Position, str] = {}

    def state(self, position: Position) -> str:
        if not self.bounds.contains(position):
            raise IndexError(f"Position outside test cube: {position}")
        if position in self.overlay:
            return self.overlay[position]
        return self.reader.block_state(position.x, position.y, position.z)

    def get_block(self, position: Position) -> str:
        # B0 expects names like deepslate, not minecraft:deepslate[axis=y].
        return self.state(position).partition("[")[0].removeprefix("minecraft:")

    def set_block(self, position: Position, block_name: str) -> None:
        if not self.bounds.contains(position):
            raise IndexError(f"Position outside test cube: {position}")
        self.overlay[position] = JAVA_STATES[block_name]


def error_count(expected: str, actual: str) -> int:
    # Reject incorrect lengths instead of silently truncating with zip().
    if len(expected) != len(actual):
        raise ValueError("Decoded bit count differs from requested bit count")
    return sum(a != b for a, b in zip(expected, actual, strict=True))


def wait_until_chunks_loaded(server: _ServerProcess, bounds: Bounds) -> None:
    pending = {
        f"mcstego_ready_{cx}_{cz}": (cx * 16, cz * 16)
        for cx in range(bounds.min_x // 16, bounds.max_x // 16 + 1)
        for cz in range(bounds.min_z // 16, bounds.max_z // 16 + 1)
    }
    deadline = time.monotonic() + 30
    while pending and time.monotonic() < deadline:
        for marker, (x, z) in pending.items():
            server.send(f"execute if loaded {x} {bounds.min_y} {z} run say {marker}")
        retry_at = min(deadline, time.monotonic() + 1)
        while pending and time.monotonic() < retry_at:
            try:
                line = server.lines.get(timeout=max(0.0, retry_at - time.monotonic()))
            except queue.Empty:
                break
            pending.pop(line.rsplit(" ", 1)[-1], None)
    if pending:
        raise TimeoutError(f"Minecraft did not load {len(pending)} target chunks")


def write_world_copy(
    work: Path, java: Path, server_jar: Path, port: int, bounds: Bounds,
    edits: dict[Position, str],
) -> None:
    # The server runs in this new run directory, never in the cover directory.
    props = {
        "level-name": "stego",
        "server-ip": "127.0.0.1",
        "server-port": port,
        "online-mode": "true",
        "white-list": "true",
        "enforce-whitelist": "true",
        "enable-query": "false",
        "enable-rcon": "false",
        "enable-status": "false",
        "allow-nether": "false",
        "pause-when-empty-seconds": -1,
        "spawn-chunk-radius": 0,
        "view-distance": 3,
        "simulation-distance": 3,
    }
    (work / "eula.txt").write_text("eula=true\n", encoding="ascii")
    (work / "server.properties").write_text(
        "".join(f"{key}={value}\n" for key, value in props.items()), encoding="ascii"
    )
    server = _ServerProcess(
        [str(java), "-Xms512M", "-Xmx2G", "-jar", str(server_jar), "nogui"],
        work, work / "server.log", startup_timeout_seconds=90, shutdown_timeout_seconds=40,
    )
    box = f"{bounds.min_x} {bounds.min_z} {bounds.max_x} {bounds.max_z}"
    server.start()
    try:
        server.wait_ready()
        server.send("tick freeze")  # Reduce unrelated changes from world simulation.
        server.send(f"forceload add {box}")
        wait_until_chunks_loaded(server, bounds)
        for pos, state in edits.items():
            server.send(f"setblock {pos.x} {pos.y} {pos.z} {state} replace")
        server.send("save-all flush")
        server.send(f"forceload remove {box}")
        server.send("stop")
        if server.wait() != 0:
            raise RuntimeError("Minecraft did not exit cleanly; see server.log")
    finally:
        process = server.process
        if process is not None and process.poll() is None:
            # Only our own child, writing to the copy, can be stopped here.
            process.kill()
            process.wait(timeout=5)


def run(args: argparse.Namespace) -> int:
    world = args.world.resolve(strict=True)
    manifest = verify_world_source(world)
    if manifest["split"] != "train" or manifest["minecraft"]["version"] != VERSION:
        raise ValueError("This smoke test accepts only Minecraft 1.21.5 training covers")
    source_reader = AnvilWorldReader(world)
    validate_extraction_bounds(source_reader, manifest, ORIGIN, (SIZE,) * 3)
    x, y, z = ORIGIN
    bounds = Bounds(x, x + SIZE - 1, y, y + SIZE - 1, z, z + SIZE - 1)
    cover = TestVolume(source_reader, bounds)
    strategy = B0Strategy(ProbabilityModel.from_json(MODEL_PATH))
    available = sum(1 for _ in strategy.iter_candidate_positions(cover))
    if available < BIT_COUNT:
        raise ValueError(f"Fixed fixture has only {available}/{BIT_COUNT} B0 slots")

    # Known test input: shuffled, but exactly 128 ones and 128 zeros.
    bits = list("0" * (BIT_COUNT // 2) + "1" * (BIT_COUNT // 2))
    random.Random(PAYLOAD_SEED).shuffle(bits)
    payload = "".join(bits)
    control_errors = error_count(payload, strategy.extract(cover, BIT_COUNT))
    if control_errors == 0:
        raise ValueError("The untouched cover already decodes to the test payload")
    plan = TestVolume(source_reader, bounds)
    result = strategy.embed(plan, payload)
    if result.changed_blocks != len(plan.overlay) or not plan.overlay:
        raise ValueError("B0 edit trace and staged changes disagree")

    report = {
        "world_id": manifest["world_id"],
        "source_manifest_sha256": manifest["_manifest_sha256"],
        "model_sha256": sha256_file(MODEL_PATH),
        "origin": ORIGIN,
        "shape": (SIZE,) * 3,
        "available_slots": available,
        "written_bits_planned": result.written_bits,
        "expected_bits": payload,
        "payload_seed": PAYLOAD_SEED,
        "control_cover_bit_errors": control_errors,
        "planned_block_changes": result.changed_blocks,
    }
    if args.plan_only:
        print(json.dumps({**report, "status": "plan_only"}, indent=2))
        return 0

    if not args.accept_eula:
        raise ValueError("Read the Minecraft EULA and use --accept-eula only if you accept it")
    jar = args.server_jar.resolve(strict=True)
    if sha256_file(jar) != SERVER_SHA256:
        raise ValueError("Expected the exact vanilla Minecraft Java 1.21.5 server JAR")
    java = find_java(21, explicit=args.java, crystal_path=args.crystal_path)
    runs = (PROJECT_ROOT / "runs" / "b0-smoke").resolve()
    if runs.is_relative_to(world) or world.is_relative_to(runs):
        raise ValueError("Training cover and result directories must be separate")
    if any(path.is_symlink() for path in world.rglob("*")):
        raise ValueError("Refusing to copy a world containing symlinks")
    runs.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="roundtrip-", dir=runs))
    stego = work / "stego"
    print(f"B0 scratch run: {work}", flush=True)

    try:
        # Copy bytes, not links. Validate the copy before the server touches it.
        shutil.copytree(world, stego, ignore=shutil.ignore_patterns("session.lock"))
        if verify_world_source(stego) != manifest:
            raise ValueError("The copy does not match the verified source")
        (stego / MANIFEST).rename(work / "source-manifest.json")
        write_world_copy(work, java.path, jar, args.port, bounds, plan.overlay)

        # The receiver sees only the saved world, B0 settings, and bit count.
        reader = AnvilWorldReader(stego)
        validate_extraction_bounds(reader, manifest, ORIGIN, (SIZE,) * 3)
        saved_level = read_level_metadata(stego / "level.dat")
        if (saved_level.seed, saved_level.minecraft_version, saved_level.data_version) != (
            manifest["seed"], VERSION, manifest["minecraft"]["data_version"],
        ):
            raise ValueError("World identity metadata differs after save")
        restored = TestVolume(reader, bounds)
        receiver = B0Strategy(ProbabilityModel.from_json(MODEL_PATH))
        recovered = receiver.extract(restored, BIT_COUNT)
        errors = error_count(payload, recovered)

        # Independently compare all full block states in the cube, not just slots.
        changed = unexpected = 0
        for ox in range(bounds.min_x, bounds.max_x + 1):
            for oy in range(bounds.min_y, bounds.max_y + 1):
                for oz in range(bounds.min_z, bounds.max_z + 1):
                    pos = Position(ox, oy, oz)
                    actual = restored.state(pos)
                    changed += actual != cover.state(pos)
                    unexpected += actual != plan.state(pos)
        report.update(
            recovered_bits=recovered, bit_errors=errors, ber=errors / BIT_COUNT,
            observed_block_changes=changed, unexpected_block_states=unexpected,
            checked_voxels=SIZE ** 3, server_sha256=SERVER_SHA256,
        )
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        try:
            report["source_still_verified"] = verify_world_source(world) == manifest
        except (OSError, ValueError):
            report["source_still_verified"] = False
        report["status"] = "pass" if (
            report.get("bit_errors") == 0
            and report.get("unexpected_block_states") == 0
            and report.get("observed_block_changes") == result.changed_blocks
            and report["source_still_verified"]
        ) else "fail"
        write_json_atomic(work / "report.json", report)

    print(f"{report['status'].upper()}: {work / 'report.json'}")
    return 0 if report["status"] == "pass" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, default=PROJECT_ROOT / "worlds/train/train-001")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", action="store_true", help="Read and plan; never start Java")
    mode.add_argument("--server-jar", type=Path, help="Original vanilla Java 1.21.5 server JAR")
    parser.add_argument("--java", type=Path, help="Explicit Java 21 executable")
    parser.add_argument("--crystal-path", type=Path, default=Path(r"C:\Apps\Crystal-Launcher"))
    parser.add_argument("--port", type=int, default=25576, help="Localhost server port")
    parser.add_argument("--accept-eula", action="store_true", help="Explicitly accept Minecraft EULA")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be in 1024..65535")
    try:
        return run(args)
    except KeyboardInterrupt:
        print("ERROR: interrupted", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
