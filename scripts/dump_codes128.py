"""Dump block codes [Y, Z, X] for Y 0..127 of each world's analysis region (read-only).

usage: python scripts/dump_codes128.py REPO_ROOT OUT_DIR WORLD [WORLD ...]
example: python scripts/dump_codes128.py . runs/v4-extended/cache train-001 extended-001
"""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "src"))
from mcstego.blocks import load_region_codes  # noqa: E402
from mcstego.voxels.cube import verify_world_source  # noqa: E402
out = Path(sys.argv[2])
for w in sys.argv[3:]:
    split = w.split("-")[0]
    world = ROOT / "worlds" / split / w
    man = verify_world_source(world)
    assert man["minecraft"]["version"] == "1.21.5"
    a, origin = load_region_codes(world, man["analysis_region"], 0, 128)
    assert verify_world_source(world) == man
    np.savez_compressed(out / f"{w}.npz", codes=a, origin=np.array(origin), split=split)
    print(w, a.shape, origin, int(((a==1)|(a==2)).sum()), flush=True)
