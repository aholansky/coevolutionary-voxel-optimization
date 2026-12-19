"""Small in-memory reference channel; no training and no Minecraft writes."""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from itertools import product

from mcstego.voxels.anvil import AIR
from mcstego.voxels.cube import VoxelCube

CHANNEL = "voxel-parity-v1"
TILE = 4
GROUP_SIZE = 4
Coord = tuple[int, int, int]
Group = tuple[Coord, ...]

# Both members of a pair are eligible, so a permitted edit cannot change
# which coordinates the receiver selects. All other full states are untouched.
BLOCK_PAIRS = (
    ("minecraft:stone", "minecraft:coal_ore"),
    ("minecraft:deepslate[axis=y]", "minecraft:deepslate_coal_ore"),
)
VALUE = {state: value for pair in BLOCK_PAIRS for value, state in enumerate(pair)}
FLIP = {state: pair[1 - i] for pair in BLOCK_PAIRS for i, state in enumerate(pair)}


class CapacityError(ValueError):
    pass


def stable_digest(*fields: object) -> bytes:
    encoded = json.dumps(fields, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).digest()


def groups(cube: VoxelCube) -> tuple[Group, ...]:
    """In X,Y,Z order, take the first four eligible coordinates of each tile."""
    if cube.state_mode != "full" or any(size % TILE for size in cube.shape):
        raise ValueError("Channel needs full block states and dimensions divisible by four")
    result = []
    for x, y, z in product(*(range(0, size, TILE) for size in cube.shape)):
        found = []
        for p in product(range(x, x + TILE), range(y, y + TILE), range(z, z + TILE)):
            if cube.block_state(*p) in VALUE:
                found.append(p)
                if len(found) == GROUP_SIZE:
                    result.append(tuple(found))
                    break
    return tuple(result)


def decode(cube: VoxelCube, length: int) -> str:
    """Bob needs only the stego cube and agreed length, not the sender's choices."""
    if type(length) is not int or length < 1:
        raise ValueError("Bit count must be a positive integer")
    positions = groups(cube)
    if len(positions) < length:
        raise CapacityError(f"Only {len(positions)} parity groups for {length} bits")
    return "".join(str(sum(VALUE[cube.block_state(*p)] for p in g) % 2)
                   for g in positions[:length])


@dataclass(frozen=True)
class Observation:
    bit_index: int
    target: int
    parity: int
    candidates: Group
    states: tuple[str, ...]
    # -1 means no change. Otherwise the action is a candidate index, never
    # a global position or a block type chosen freely by the policy.
    actions: tuple[int, ...]


class ParityEpisode:
    """Minimal observation -> action -> next observation loop, not a Gym env."""

    def __init__(self, cover: VoxelCube, payload: str) -> None:
        if not payload or any(bit not in "01" for bit in payload):
            raise ValueError("Payload must be a nonempty bit string")
        positions = groups(cover)
        if len(positions) < len(payload):
            raise CapacityError(f"Only {len(positions)} parity groups for {len(payload)} bits")
        self.capacity = len(positions)
        self._groups = positions[:len(payload)]
        self._cover = cover
        self._payload = payload
        self._offset = 0
        self._edits: dict[Coord, str] = {}

    @property
    def changes(self) -> int:
        return len(self._edits)

    def observe(self) -> Observation | None:
        if self._offset == len(self._payload):
            return None
        candidates = self._groups[self._offset]
        # Tiles are disjoint. Earlier actions cannot change this tile.
        states = tuple(self._cover.block_state(*p) for p in candidates)
        parity = sum(VALUE[s] for s in states) % 2
        target = int(self._payload[self._offset])
        actions = (-1,) if target == parity else tuple(range(GROUP_SIZE))
        return Observation(self._offset, target, parity, candidates, states, actions)

    def step(self, action: int) -> Observation | None:
        observation = self.observe()
        if observation is None:
            raise RuntimeError("Episode already finished")
        if type(action) is not int or action not in observation.actions:
            raise ValueError(f"Illegal action; allowed: {observation.actions}")
        if action != -1:
            self._edits[observation.candidates[action]] = FLIP[observation.states[action]]
        self._offset += 1
        return self.observe()

    def stego(self) -> VoxelCube:
        if self.observe() is not None:
            raise RuntimeError("Finish the episode before exporting")
        # Rebuild a fresh public voxel object. No edit log, original bits,
        # or action list is written into its metadata.
        _, sy, sz = self._cover.shape
        states = [self._cover.palette[i] for i in self._cover.iter_ids()]
        for (x, y, z), state in self._edits.items():
            states[(x * sy + y) * sz + z] = state
        palette = (AIR, *sorted(set(states) - {AIR}))
        ids = {state: i for i, state in enumerate(palette)}
        payload = bytearray(2 * len(states))
        for i, state in enumerate(states):
            struct.pack_into("<H", payload, i * 2, ids[state])
        return VoxelCube(self._cover.origin, self._cover.shape, palette, bytes(payload),
                         source={"channel": CHANNEL, "role": "stego"})


def balanced_bits(length: int, seed: int) -> str:
    """Fixed-size balanced fixture, independent of OS and Python's RNG."""
    if length <= 0 or length % 2:
        raise ValueError("Test payload length must be positive and even")
    order = sorted(range(length), key=lambda i: stable_digest("payload-v1", seed, i))
    ones = set(order[:length // 2])
    return "".join("1" if i in ones else "0" for i in range(length))
