"""Generate the extra "extended" split (20 worlds) with the frozen worldgen pipeline.

The extended split is for measuring hiding methods on more terrain. It does not touch
train/validation/test: its seeds live in config/seeds.extended.json, its worlds in
worlds/extended/, its logs in runs/worldgen-extended/. Minecraft, Fabric, Chunky, the
server settings and the analysis region are the same as for the pilot (config/worldgen.json).

Commands (from the repository root):
    python scripts/worldgen_extended.py init-seeds        # once: draw 20 seeds with the OS CSPRNG
    python scripts/worldgen_extended.py generate [--world-id extended-001] [--java PATH]
    python scripts/worldgen_extended.py verify [--output runs/worldgen-extended/verification.json]

Seeds are drawn like the pilot's (secrets.randbits(64) as signed 64-bit; only zero,
duplicates and train/validation seeds are rejected) and the worlds are not looked at
before use. init-seeds refuses to overwrite an existing file.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcstego.worldgen.config import load_worldgen_config  # noqa: E402
from mcstego.worldgen.generator import GenerationPlan, generate_worlds, verify_plans  # noqa: E402
from mcstego.worldgen.runtime import bootstrap_runtime, find_java, write_json_atomic  # noqa: E402
from mcstego.worldgen.seeds import load_public_registry  # noqa: E402

SPLIT = "extended"
COUNT = 20
SEEDS = ROOT / "config" / "seeds.extended.json"
RUNS = Path("runs/worldgen-extended")


def _signed64(value: int) -> int:
    return value - (1 << 64) if value >= 1 << 63 else value


def _inputs():
    config = load_worldgen_config(ROOT / "config" / "worldgen.json")
    public = load_public_registry(ROOT / "config" / "seeds.public.json",
                                  expected_cohort_id=config.cohort_id,
                                  expected_counts=config.split_counts)
    # separate run folder, so the pilot's generation-status.json and logs stay as they are
    config = dataclasses.replace(config, paths=dataclasses.replace(config.paths, runs=RUNS))
    return config, public


def _plans(config, world_id=None):
    raw = json.loads(SEEDS.read_text(encoding="utf-8"))
    if raw.get("split") != SPLIT or raw.get("cohort_id") != config.cohort_id:
        raise ValueError(f"{SEEDS.name} does not belong to split {SPLIT!r} / cohort {config.cohort_id!r}")
    worlds_root = config.resolved_paths(ROOT).worlds
    plans = tuple(GenerationPlan(e["id"], SPLIT, int(e["seed"]), worlds_root / SPLIT / e["id"])
                  for e in raw["worlds"] if world_id is None or e["id"] == world_id)
    if not plans:
        raise ValueError(f"no world {world_id!r} in {SEEDS.name}")
    return plans


def cmd_init_seeds(args) -> int:
    if SEEDS.exists():
        raise FileExistsError(f"{SEEDS} already exists; refusing to draw new seeds")
    config, public = _inputs()
    taken = {0} | {e.seed for e in public.train} | {e.seed for e in public.validation}
    worlds = []
    while len(worlds) < COUNT:
        s = _signed64(secrets.randbits(64))
        if s in taken:
            continue
        taken.add(s)
        worlds.append({"id": f"{SPLIT}-{len(worlds) + 1:03d}", "seed": s})
    write_json_atomic(SEEDS, {
        "schema_version": 1,
        "cohort_id": config.cohort_id,
        "split": SPLIT,
        "purpose": "extra worlds for measuring hiding methods; not train/validation/test",
        "registry_created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed_generation": {
            "algorithm": "OS CSPRNG via Python secrets.randbits(64)",
            "post_selection": "reject zero, duplicates and train/validation seeds only",
            "worlds_inspected_before_split": False,
        },
        "worlds": worlds,
    })
    print(f"wrote {len(worlds)} seeds to {SEEDS}")
    return 0


def cmd_generate(args) -> int:
    config, _ = _inputs()
    plans = _plans(config, args.world_id)
    java = find_java(config.toolchain.java_major, explicit=args.java, crystal_path=args.crystal_path)
    bootstrap = bootstrap_runtime(config, ROOT, accept_eula=False)
    results = generate_worlds(config, plans, java=java, bootstrap=bootstrap, project_root=ROOT)
    print(json.dumps({"split": SPLIT,
                      "generated": sum(r["status"] == "generated" for r in results),
                      "skipped": sum(r["status"] == "skipped" for r in results),
                      "valid": all(r["valid"] for r in results)}, indent=2))
    return 0 if all(r["valid"] for r in results) else 3


def cmd_verify(args) -> int:
    config, _ = _inputs()
    reports = verify_plans(config, _plans(config, args.world_id), verify_hashes=not args.skip_hashes)
    summary = {"cohort_id": config.cohort_id, "split": SPLIT,
               "valid": all(r["valid"] for r in reports), "worlds": reports}
    if args.output:
        write_json_atomic(ROOT / args.output, summary)
    print(json.dumps({"valid": summary["valid"], "worlds": len(reports),
                      "invalid": [r.get("world_id") for r in reports if not r["valid"]]}, indent=2))
    return 0 if summary["valid"] else 3


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init-seeds").set_defaults(handler=cmd_init_seeds)
    g = sub.add_parser("generate")
    g.add_argument("--world-id")
    g.add_argument("--java")
    g.add_argument("--crystal-path", default=r"C:\Apps\Crystal-Launcher")
    g.set_defaults(handler=cmd_generate)
    v = sub.add_parser("verify")
    v.add_argument("--world-id")
    v.add_argument("--skip-hashes", action="store_true")
    v.add_argument("--output", default=str(RUNS / "verification.json"))
    v.set_defaults(handler=cmd_verify)
    args = p.parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
