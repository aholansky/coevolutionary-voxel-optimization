"""Parity channel with deterministic coverage across the cube's octants."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from itertools import zip_longest

from mcstego.voxel_episode import (
    FLIP, TILE, VALUE, CapacityError, Coord, Group, groups, stable_digest,
)
from mcstego.voxels.anvil import AIR
from mcstego.voxels.cube import VoxelCube

CHANNEL_V2 = "voxel-parity-v2"


@dataclass(frozen=True, slots=True)
class Edit:
    position: Coord
    delta: int  # +1 adds ore, -1 removes it


Options = tuple[tuple[Edit, ...], ...]


def octant(group: Group, shape: Coord) -> int:
    parts = [2 * (p // TILE) >= size // TILE for p, size in zip(group[0], shape, strict=True)]
    return 4 * parts[0] + 2 * parts[1] + parts[2]


def ordered_groups(cube: VoxelCube) -> tuple[Group, ...]:
    """One group per nonempty octant in each round; no metadata key is needed."""
    bins: list[list[Group]] = [[] for _ in range(8)]
    for group in groups(cube):
        bins[octant(group, cube.shape)].append(group)
    for bucket in bins:
        bucket.sort(key=lambda group: (stable_digest(CHANNEL_V2, group[0]), group[0]))
    return tuple(group for row in zip_longest(*bins) for group in row if group is not None)


def parity(cube: VoxelCube, group: Group) -> int:
    return sum(VALUE[cube.block_state(*p)] for p in group) % 2


def decode_v2(cube: VoxelCube, length: int) -> str:
    if type(length) is not int or length < 1:
        raise ValueError("Bit count must be a positive integer")
    order = ordered_groups(cube)
    if len(order) < length:
        raise CapacityError(f"Only {len(order)} parity groups for {length} bits")
    return "".join(str(parity(cube, group)) for group in order[:length])


def active_options(cube: VoxelCube, payload: str) -> Options:
    """One ordered row of four legal choices for each group that needs a flip."""
    if not payload or any(bit not in "01" for bit in payload):
        raise ValueError("Payload must be a nonempty bit string")
    order = ordered_groups(cube)
    if len(order) < len(payload):
        raise CapacityError(f"Only {len(order)} parity groups for {len(payload)} bits")
    return tuple(
        tuple(Edit(p, 1 - 2 * VALUE[cube.block_state(*p)]) for p in group)
        for group, bit in zip(order[:len(payload)], payload, strict=True)
        if parity(cube, group) != int(bit)
    )


def render_stego(cover: VoxelCube, edits: tuple[Edit, ...]) -> VoxelCube:
    """Apply selected flips on a copy of the voxel data, not on the world."""
    if len({edit.position for edit in edits}) != len(edits):
        raise ValueError("Duplicate edit position")
    _, sy, sz = cover.shape
    states = [cover.palette[i] for i in cover.iter_ids()]
    for edit in edits:
        x, y, z = edit.position
        original = cover.block_state(x, y, z)
        if original not in VALUE or edit.delta != 1 - 2 * VALUE[original]:
            raise ValueError("Invalid flip for original block state")
        states[(x * sy + y) * sz + z] = FLIP[original]
    palette = (AIR, *sorted(set(states) - {AIR}))
    ids = {state: i for i, state in enumerate(palette)}
    raw = bytearray(2 * len(states))
    for i, state in enumerate(states):
        struct.pack_into("<H", raw, i * 2, ids[state])
    return VoxelCube(cover.origin, cover.shape, palette, bytes(raw),
                     source={"channel": CHANNEL_V2, "role": "stego"})
