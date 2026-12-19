"""Small deterministic sampler for the parity-channel pilot."""

from itertools import product

from mcstego.voxel_episode import CapacityError, Coord, groups, stable_digest
from mcstego.voxels.anvil import AnvilWorldReader
from mcstego.voxels.cube import VoxelCube, extract_cube, validate_extraction_bounds

SAMPLER = "aligned-cube-v1"
SIZE = 32
Y_ORIGINS = (-64, -32, 0, 32)
MAX_ATTEMPTS = 24


def ranked_origins(region: dict, world_id: str, seed: int, episode_id: int) -> list[Coord]:
    """Rank non-overlapping grid cells without replacement within one search."""
    xs = range(region["min_block_x"], region["max_block_x"] - SIZE + 2, SIZE)
    zs = range(region["min_block_z"], region["max_block_z"] - SIZE + 2, SIZE)
    return sorted(product(xs, Y_ORIGINS, zs),
                  key=lambda p: stable_digest(SAMPLER, world_id, seed, episode_id, p))


def sample_cover(
    reader: AnvilWorldReader, manifest: dict, seed: int, episode_id: int, length: int,
) -> tuple[VoxelCube, list[dict]]:
    """Reject only low capacity, log each candidate, never scan other splits."""
    if manifest["split"] != "train" or manifest["minecraft"]["version"] != "1.21.5":
        raise ValueError("Pilot accepts training covers from Java 1.21.5 only")
    attempts = []
    for origin in ranked_origins(manifest["analysis_region"], manifest["world_id"],
                                 seed, episode_id)[:MAX_ATTEMPTS]:
        validate_extraction_bounds(reader, manifest, origin, (SIZE,) * 3)
        cube = extract_cube(reader, origin=origin, shape=(SIZE,) * 3)
        capacity = len(groups(cube))
        attempts.append({"origin": origin, "capacity": capacity})
        if capacity >= length:
            return cube, attempts
    raise CapacityError(f"No cube with {length} parity groups; attempts={attempts}")
