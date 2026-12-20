"""Add sealed test worlds: draw seeds, publish only their commitments.

Draws N signed 64-bit seeds from the OS CSPRNG (secrets.randbits), rejecting only zero and
values already used by train, validation or the extended worlds, plus a random 32-byte
nonce per seed. The public registry (config/seeds.public.json) gains one
``commitment_sha256`` per new id (test-004, test-005, ...); the seeds and nonces go to a
new private file that must never be committed (private/ is ignored by git). Merge its
entries into the existing private test file before the test split is unlocked
(``unlock_test_entries`` needs every test id in one file). Nothing is printed about the
seeds, and no world is generated.

usage: python scripts/add_test_commitments.py N PRIVATE_OUT.json
"""
import json
import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mcstego.worldgen.seeds import (  # noqa: E402
    PrivateTestEntry, load_public_registry, test_seed_commitment,
)

PUBLIC = ROOT / "config" / "seeds.public.json"
EXTENDED = ROOT / "config" / "seeds.extended.json"


def signed64() -> int:
    v = secrets.randbits(64)
    return v - (1 << 64) if v >= 1 << 63 else v


def main(n: int, out: Path) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite private seeds")
    if not out.resolve().is_relative_to(ROOT / "private") and ROOT in out.resolve().parents:
        raise SystemExit("inside the repository the private file must go to private/")
    reg = load_public_registry(PUBLIC)
    used = {e.seed for e in reg.train + reg.validation}
    if EXTENDED.exists():
        used |= {int(m) for m in re.findall(r'"seed":\s*(-?\d+)', EXTENDED.read_text(encoding="utf-8"))}
    start = max(int(t.id.split("-")[1]) for t in reg.test) + 1
    entries = []
    while len(entries) < n:
        seed = signed64()
        if seed == 0 or seed in used:
            continue
        used.add(seed)
        entries.append(PrivateTestEntry(f"test-{start + len(entries):03d}", seed, secrets.token_hex(32)))

    text = PUBLIC.read_text(encoding="utf-8")
    end = text.rindex("]")  # the test list is the last list of the file
    head = text[:end].rstrip()
    block = "".join(
        f',\n    {{\n      "id": "{e.id}",\n      "commitment_sha256": "{test_seed_commitment(e)}"\n    }}'
        for e in entries)
    new = head + block + "\n  " + text[end:]
    json.loads(new)  # still valid JSON
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema_version": 1, "cohort_id": reg.cohort_id,
                               "test": [{"id": e.id, "seed": e.seed, "nonce_hex": e.nonce_hex} for e in entries]},
                              indent=2) + "\n", encoding="utf-8")
    PUBLIC.write_text(new, encoding="utf-8")
    load_public_registry(PUBLIC)
    print(f"added {', '.join(e.id for e in entries)}; private file: {out}")


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
