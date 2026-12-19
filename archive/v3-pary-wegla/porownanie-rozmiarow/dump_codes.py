"""Dump v3.1 block codes [Y,Z,X] for Y=0..63 of each world's analysis region (read-only)."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from v3_pilot import load_codes
from mcstego.voxels.cube import verify_world_source
out = Path(sys.argv[2])
for w in sys.argv[3:]:
    split = w.split("-")[0]
    world = ROOT / "worlds" / split / w
    man = verify_world_source(world)
    assert man["minecraft"]["version"] == "1.21.5"
    a, origin = load_codes(world, man["analysis_region"], 0, 64)
    assert verify_world_source(world) == man
    np.savez_compressed(out / f"{w}.npz", codes=a, origin=np.array(origin), split=split)
    print(w, a.shape, origin, int(((a==1)|(a==2)).sum()), flush=True)
