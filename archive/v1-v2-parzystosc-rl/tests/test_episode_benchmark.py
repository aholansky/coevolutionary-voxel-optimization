import struct
import tempfile
import unittest
from itertools import product
from pathlib import Path

from mcstego.parity_v2 import Edit, active_options, decode_v2, octant, ordered_groups, render_stego
from mcstego.voxel_episode import CapacityError, groups
from mcstego.voxels.cube import VoxelCube, load_cube, write_cube
from mcstego.window_cost import WindowProblem


def stone_cube(size):
    return VoxelCube((32, -32, 192), (size,) * 3, ("minecraft:air", "minecraft:stone"),
                     struct.pack("<H", 1) * size ** 3)


def direct_window_cost(edits, width):
    # Independent reference: count changed ore in each window explicitly.
    windows = {}
    for edit in edits:
        for anchor in product(*(range(p - width + 1, p + 1) for p in edit.position)):
            windows[anchor] = windows.get(anchor, 0) + edit.delta
    return sum(delta * delta for delta in windows.values())


class ParityV2Tests(unittest.TestCase):
    def test_first_pass_covers_all_nonempty_octants(self):
        cube = stone_cube(16)
        order = ordered_groups(cube)
        self.assertEqual(set(groups(cube)), set(order))
        self.assertEqual([octant(g, cube.shape) for g in order[:8]], list(range(8)))
        self.assertEqual([octant(g, cube.shape) for g in order[8:16]], list(range(8)))

    def test_roundtrip_independently_remaps_after_save_and_load(self):
        cover = stone_cube(8)
        payload = "01010110"
        options = active_options(cover, payload)
        first = render_stego(cover, tuple(row[0] for row in options))
        last = render_stego(cover, tuple(row[-1] for row in options))
        self.assertNotEqual(first.voxels, last.voxels)
        self.assertEqual(ordered_groups(cover), ordered_groups(last))
        self.assertEqual(decode_v2(cover, len(payload)), "00000000")
        self.assertEqual(decode_v2(first, len(payload)), payload)
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "last.mcvx"
            write_cube(file, last)
            reopened = load_cube(file)
        self.assertEqual(decode_v2(reopened, len(payload)), payload)
        self.assertEqual(reopened.source, {"role": "stego", "channel": "voxel-parity-v2"})

    def test_capacity_does_not_change(self):
        cube = stone_cube(8)
        with self.assertRaises(CapacityError):
            active_options(cube, "1" * 9)
        with self.assertRaises(CapacityError):
            decode_v2(cube, 9)


class WindowCostTests(unittest.TestCase):
    def test_overlap_formula_matches_explicit_windows_at_edge_with_signed_edits(self):
        options = ((Edit((0, 0, 0), 1),), (Edit((1, 0, 0), -1),),
                   (Edit((3, 3, 3), 1),))
        for width in (1, 2, 4, 8):
            problem = WindowProblem(options, width)
            for count in range(len(options) + 1):
                partial = tuple(row[0] for row in options[:count])
                self.assertEqual(problem.cost((0,) * count), direct_window_cost(partial, width))
        self.assertEqual(direct_window_cost((options[0][0],), 8), 512)

    def test_greedy_can_lose_and_beam_can_look_ahead(self):
        options = ((Edit((0, 0, 0), 1), Edit((6, 0, 0), 1)),
                   (Edit((1, 0, 0), 1), Edit((0, 1, 0), 1)))
        problem = WindowProblem(options, width=2)
        self.assertEqual(problem.greedy(), (24, (0, 0)))
        self.assertEqual(problem.beam(1), problem.greedy())
        self.assertEqual(problem.beam(2), (16, (1, 0)))
        self.assertEqual(problem.oracle(4), ((16, (1, 0)), 4))
        self.assertEqual(problem.oracle(3), (None, 4))

    def test_oracle_decomposition_matches_exhaustive_and_increments_telescope(self):
        options = ((Edit((0, 0, 0), 1), Edit((5, 5, 5), 1)),
                   (Edit((100, 0, 0), 1), Edit((101, 0, 0), 1)),
                   (Edit((1, 0, 0), -1), Edit((0, 1, 0), -1)))
        problem = WindowProblem(options, width=2)
        self.assertEqual(problem.components(), ((0, 2), (1,)))
        all_costs = [(direct_window_cost(problem.edits(path), 2), path)
                     for path in product(*((0, 1) for _ in options))]
        for cost, path in all_costs:
            self.assertEqual(problem.cost(path), cost)
        self.assertEqual(problem.oracle(6), (min(all_costs), 6))

    def test_no_modification_episode_is_well_defined(self):
        p = WindowProblem(())
        self.assertEqual(p.greedy(), (0, ()))
        self.assertEqual(p.beam(16), (0, ()))
        self.assertEqual(p.oracle(0), ((0, ()), 0))
