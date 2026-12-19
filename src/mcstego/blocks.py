"""Block codes for dense [Y, Z, X] arrays used by the coal channels.

A region of a world is turned into a small integer array: one code per block. The
codes group block states that matter for coal steganography (coal ore, host rock,
openings, ores generated after coal). Everything else is ``OTHER``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mcstego.voxels.anvil import AnvilWorldReader, block_name
from mcstego.voxels.cube import VoxelCube

OTHER, COAL, DEEP_COAL, STONE, DEEPSLATE = 0, 1, 2, 3, 4
GRANITE, DIORITE, ANDESITE, TUFF, AIR_CODE, WATER = 5, 6, 7, 8, 9, 10
LATER_ORE = 11  # ores and infested blocks placed after coal by the generator

NAMES = {
    "minecraft:coal_ore": COAL,
    "minecraft:deepslate_coal_ore": DEEP_COAL,
    "minecraft:stone": STONE,
    "minecraft:deepslate": DEEPSLATE,
    "minecraft:granite": GRANITE,
    "minecraft:diorite": DIORITE,
    "minecraft:andesite": ANDESITE,
    "minecraft:tuff": TUFF,
    "minecraft:air": AIR_CODE,
    "minecraft:cave_air": AIR_CODE,
    "minecraft:void_air": AIR_CODE,
    "minecraft:water": WATER,
}
for _ore in ("iron", "copper", "gold", "redstone", "lapis", "diamond", "emerald"):
    NAMES[f"minecraft:{_ore}_ore"] = LATER_ORE
    NAMES[f"minecraft:deepslate_{_ore}_ore"] = LATER_ORE
NAMES["minecraft:infested_stone"] = LATER_ORE
NAMES["minecraft:infested_deepslate"] = LATER_ORE


def code_of(state: str) -> int:
    return NAMES.get(block_name(state), OTHER)


def codes_from_cube(cube: VoxelCube) -> np.ndarray:
    """Block codes in [Y, Z, X] order from an MCVX cube (stored x, y, z)."""
    sx, sy, sz = cube.shape
    lut = np.array([code_of(state) for state in cube.palette], dtype=np.uint8)
    ids = np.frombuffer(cube.voxels, dtype="<u2").reshape(sx, sy, sz)
    return np.ascontiguousarray(lut[ids].transpose(1, 2, 0))


def cube_origin_yzx(cube: VoxelCube) -> tuple[int, int, int]:
    x, y, z = cube.origin
    return y, z, x


def coal(a: np.ndarray) -> np.ndarray:
    return (a == COAL) | (a == DEEP_COAL)


def load_region_codes(world: Path, region: dict, y_min: int, height: int) -> tuple[np.ndarray, tuple]:
    """Codes [Y, Z, X] of a world's analysis region for Y in [y_min, y_min + height), read-only.

    Returns the array and its origin (y_min, z0, x0) in block coordinates. Unloaded space
    stays ``AIR_CODE``; every chunk must be fully generated.
    """
    reader = AnvilWorldReader(world, cache_size=4)
    cx0, cx1 = region["min_chunk_x"], region["max_chunk_x"]
    cz0, cz1 = region["min_chunk_z"], region["max_chunk_z"]
    a = np.full((height, (cz1 - cz0 + 1) * 16, (cx1 - cx0 + 1) * 16), AIR_CODE, dtype=np.uint8)
    for cz in range(cz0, cz1 + 1):
        for cx in range(cx0, cx1 + 1):
            chunk = reader.load_chunk(cx, cz)
            if chunk.status != "minecraft:full":
                raise ValueError(f"Chunk {cx},{cz} is not fully generated")
            z, x = (cz - cz0) * 16, (cx - cx0) * 16
            for sy, sec in chunk.sections.items():
                lo = sy * 16 - y_min
                if lo + 16 <= 0 or lo >= height:
                    continue
                lut = np.array([code_of(s) for s in sec.palette], dtype=np.uint8)
                if len(lut) == 1:
                    tile = np.full((16, 16, 16), lut[0], dtype=np.uint8)
                else:
                    bits = max(4, (len(lut) - 1).bit_length())
                    data = np.asarray(sec.packed_data, dtype=np.int64).view(np.uint64)
                    shift = np.arange(64 // bits, dtype=np.uint64) * bits
                    idx = ((data[:, None] >> shift) & np.uint64((1 << bits) - 1)).ravel()[:4096]
                    tile = lut[idx.astype(np.int64).reshape(16, 16, 16)]
                    for dx, dy, dz in ((0, 0, 0), (7, 13, 5), (15, 15, 15)):
                        if tile[dy, dz, dx] != code_of(sec.block_state(dx, dy, dz)):
                            raise RuntimeError("Packed section decoding mismatch")
                top, bottom = max(lo, 0), min(lo + 16, height)
                a[top:bottom, z : z + 16, x : x + 16] = tile[top - lo : bottom - lo]
    return a, (y_min, cz0 * 16, cx0 * 16)
