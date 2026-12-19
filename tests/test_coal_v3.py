import struct
import tempfile
import unittest
from itertools import product
from pathlib import Path

try:
    import numpy as np

    from mcstego import coal_v3 as v3
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    raise unittest.SkipTest("Install numpy (mcstego[rl]) to run the v3 channel tests") from exc

from mcstego.voxels.anvil import AIR
from mcstego.voxels.cube import VoxelCube, load_cube, write_cube

KEY = "unit-test-key"
ORIGIN = (0, -32, -32)  # (y, z, x), chunk aligned


def ore_blob(a, rng, centre, size=17):
    """Union of small balls along a short horizontal segment, like the game's ore feature."""
    angle = rng.uniform(0, np.pi)
    half = size / 8
    p0 = np.array([centre[0] + rng.integers(-2, 1), centre[1] - np.cos(angle) * half,
                   centre[2] - np.sin(angle) * half])
    p1 = np.array([centre[0] + rng.integers(-2, 1), centre[1] + np.cos(angle) * half,
                   centre[2] + np.sin(angle) * half])
    grid = np.indices(a.shape).transpose(1, 2, 3, 0) + 0.5
    for i in range(size):
        f = i / size
        c = p0 + (p1 - p0) * f
        r = ((np.sin(np.pi * f) + 1) * rng.random() * size / 16 + 1) / 2
        inside = (((grid - c) / r) ** 2).sum(-1) < 1
        a[inside & (a == v3.STONE)] = v3.COAL


def synthetic(seed=0, blobs=60, size=48):
    rng = np.random.default_rng(seed)
    a = np.full((size, size, size), v3.STONE, dtype=np.uint8)
    for _ in range(blobs):
        ore_blob(a, rng, rng.integers(3, size - 3, size=3))
    a[20:23, 5:12, 5:12] = v3.AIR_CODE  # a small cave
    a[30:32, 30:36, 2:8] = v3.WATER
    a[2:6, 2:10, 30:40][a[2:6, 2:10, 30:40] == v3.STONE] = v3.GRANITE
    return a


def to_cube(a, origin=ORIGIN):
    names = {v3.STONE: "minecraft:stone", v3.COAL: "minecraft:coal_ore",
             v3.AIR_CODE: "minecraft:cave_air", v3.WATER: "minecraft:water[level=0]",
             v3.GRANITE: "minecraft:granite"}
    xyz = a.transpose(2, 0, 1)  # MCVX stores x, y, z
    states = [names[int(c)] for c in xyz.ravel()]
    palette = (AIR, *sorted(set(states) - {AIR}))
    ids = {s: i for i, s in enumerate(palette)}
    raw = b"".join(struct.pack("<H", ids[s]) for s in states)
    y, z, x = origin
    return VoxelCube((x, y, z), (a.shape[2], a.shape[0], a.shape[1]), palette, raw)


class CoalV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = synthetic()
        cls.pairs = v3.candidate_pairs(cls.a, ORIGIN, KEY)

    def test_fixture_has_capacity_on_both_axes(self):
        self.assertGreaterEqual(len(self.pairs), 4 * 8)
        axes = set(self.pairs[:, 3].tolist())
        self.assertEqual(axes, {v3.AXIS_X, v3.AXIS_Z})

    def test_pairs_follow_the_chunk_checkerboard_and_stay_in_one_chunk(self):
        axis_map = v3._axis_of_chunks(ORIGIN, self.a.shape, KEY)
        for (_y, z, x, axis), (c1, c2) in zip(self.pairs, v3._pair_cells(self.pairs), strict=True):
            self.assertEqual(axis_map[z, x], axis)
            self.assertEqual(((ORIGIN[1] + c1[1]) // 16, (ORIGIN[2] + c1[2]) // 16),
                             ((ORIGIN[1] + c2[1]) // 16, (ORIGIN[2] + c2[2]) // 16))

    def test_every_pair_cell_touches_only_stone_or_coal(self):
        for cell in v3._pair_cells(self.pairs).reshape(-1, 3):
            for dy, dz, dx in v3.FACES:
                n = self.a[cell[0] + dy, cell[1] + dz, cell[2] + dx]
                self.assertIn(int(n), v3.ALLOWED)

    def test_foreign_neighbour_removes_a_pair(self):
        y, z, x, axis = self.pairs[0]
        b = self.a.copy()
        b[y + 1, z, x] = v3.GRANITE if b[y + 1, z, x] == v3.STONE else b[y + 1, z, x]
        b[y - 1, z, x] = v3.GRANITE if b[y - 1, z, x] == v3.STONE else b[y - 1, z, x]
        if (b == self.a).all():
            self.skipTest("Both vertical neighbours are coal in this fixture")
        kept = {tuple(p) for p in v3.candidate_pairs(b, ORIGIN, KEY).tolist()}
        self.assertNotIn((int(y), int(z), int(x), int(axis)), kept)

    def test_key_changes_order_and_phase_but_decoder_needs_it(self):
        bits = np.random.default_rng(1).integers(0, 2, size=8)
        task = v3.make_task(self.a, ORIGIN, KEY, bits)
        stego = v3.apply_swaps(self.a, v3.chosen(task, v3.random_path(task, 2)))
        np.testing.assert_array_equal(v3.decode(stego, ORIGIN, KEY, 8), bits)
        other = [v3.ordered_pairs(self.a, ORIGIN, f"k{i}")[:8].tolist() for i in range(4)]
        self.assertGreater(len({str(o) for o in other}), 1)

    def test_many_random_messages_round_trip_and_keep_invariants(self):
        rng = np.random.default_rng(7)
        for trial in range(25):
            bits = rng.integers(0, 2, size=8)
            task = v3.make_task(self.a, ORIGIN, KEY, bits)
            stego = v3.apply_swaps(self.a, v3.chosen(task, v3.random_path(task, trial)))
            with self.subTest(trial=trial):
                np.testing.assert_array_equal(v3.decode(stego, ORIGIN, KEY, 8), bits)
                np.testing.assert_array_equal(v3.candidate_pairs(stego, ORIGIN, KEY), self.pairs)
                self.assertTrue(v3.same_invariants(self.a, stego, ORIGIN))
                self.assertEqual(int((stego != self.a).sum()), 2 * len(task.options))

    def test_each_of_four_actions_flips_the_group_bit(self):
        groups = v3.groups_for(self.a, ORIGIN, KEY, 4)
        natural = v3.group_bits(self.a, groups)
        for g, action in product(range(4), range(4)):
            stego = v3.apply_swaps(self.a, groups[g, action])
            self.assertNotEqual(v3.group_bits(stego, groups)[g], natural[g])

    def test_matching_message_needs_no_change_and_capacity_is_enforced(self):
        groups = v3.groups_for(self.a, ORIGIN, KEY, 4)
        task = v3.make_task(self.a, ORIGIN, KEY, v3.group_bits(self.a, groups))
        self.assertEqual(len(task.options), 0)
        with self.assertRaises(v3.CapacityError):
            v3.make_task(self.a, ORIGIN, KEY, np.zeros(len(self.pairs) // 4 + 1, dtype=int))

    def test_local_delta_matches_full_recounts(self):
        bits = np.random.default_rng(3).integers(0, 2, size=8)
        task = v3.make_task(self.a, ORIGIN, KEY, bits)
        path = v3.random_path(task, 4)
        pairs = v3.chosen(task, path)
        stego = v3.apply_swaps(self.a, pairs)
        d = v3.delta(self.a, pairs)
        np.testing.assert_array_equal(v3.axis_contacts(stego) - v3.axis_contacts(self.a),
                                      d.contacts)

        def hist(arr):
            c = v3.coal(arr)
            inner = c[1:-1, 1:-1, 1:-1]
            deg = sum(c[1 + dy : c.shape[0] - 1 + dy, 1 + dz : c.shape[1] - 1 + dz,
                        1 + dx : c.shape[2] - 1 + dx].astype(int) for dy, dz, dx in v3.FACES)
            return np.bincount(deg[inner], minlength=7)

        np.testing.assert_array_equal(hist(stego) - hist(self.a), d.hist)
        diff = v3.coal(stego).astype(int) - v3.coal(self.a).astype(int)
        padded = np.pad(diff, 8)
        s = padded.cumsum(0).cumsum(1).cumsum(2)
        s = np.pad(s, ((1, 0), (1, 0), (1, 0)))
        w = 8
        box = (s[w:, w:, w:] - s[:-w, w:, w:] - s[w:, :-w, w:] - s[w:, w:, :-w]
               + s[:-w, :-w, w:] + s[:-w, w:, :-w] + s[w:, :-w, :-w] - s[:-w, :-w, :-w])
        self.assertEqual(int((box ** 2).sum()), d.d8)

    def test_exact_matches_brute_force_and_beats_greedy_and_random(self):
        w = v3.Weights()
        for seed in range(3):
            bits = np.random.default_rng(10 + seed).integers(0, 2, size=8)
            task = v3.make_task(self.a, ORIGIN, KEY, bits)
            if len(task.options) > 6:
                continue
            best = v3.exact(task, w)
            brute = min(v3.cost_of(task, p, w)
                        for p in product(range(4), repeat=len(task.options)))
            with self.subTest(seed=seed):
                self.assertAlmostEqual(v3.cost_of(task, best, w), brute)
                self.assertLessEqual(brute, v3.cost_of(task, v3.greedy(task, w), w) + 1e-9)
                self.assertLessEqual(brute, v3.cost_of(task, v3.random_path(task, 0), w) + 1e-9)

    def test_mcvx_round_trip_decodes_without_the_cover(self):
        cover = to_cube(self.a)
        np.testing.assert_array_equal(v3.codes_from_cube(cover), self.a)
        origin = v3.cube_origin_yzx(cover)
        bits = np.random.default_rng(5).integers(0, 2, size=8)
        task = v3.make_task(self.a, origin, KEY, bits)
        stego = v3.render_stego(cover, v3.chosen(task, v3.greedy(task, v3.Weights())))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stego.mcvx"
            write_cube(path, stego)
            loaded = load_cube(path)
        np.testing.assert_array_equal(
            v3.decode(v3.codes_from_cube(loaded), v3.cube_origin_yzx(loaded), KEY, 8), bits)
        self.assertNotIn("bits", str(loaded.source))


if __name__ == "__main__":
    unittest.main()
