import os
import unittest
from itertools import product
from pathlib import Path

try:
    import numpy as np

    from mcstego import blocks as blk
    from mcstego import coal
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    raise unittest.SkipTest("Install numpy (mcstego[rl]) to run the coal channel tests") from exc

KEY = "unit-test-key"
ORIGIN = (0, -48, -48)  # (y, z, x)


def ore_blob(a, rng, centre, size=17):
    """Union of small balls along a short horizontal segment, like the game's ore feature."""
    angle = rng.uniform(0, np.pi)
    half = size / 8
    p0 = np.array([centre[0] + rng.integers(-2, 1), centre[1] - np.cos(angle) * half,
                   centre[2] - np.sin(angle) * half])
    p1 = np.array([centre[0] + rng.integers(-2, 1), centre[1] + np.cos(angle) * half,
                   centre[2] + np.sin(angle) * half])
    lo = np.maximum(np.floor(np.minimum(p0, p1) - 3).astype(int), 0)
    hi = np.minimum(np.ceil(np.maximum(p0, p1) + 3).astype(int), a.shape)
    grid = np.indices(hi - lo).transpose(1, 2, 3, 0) + lo + 0.5
    view = a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    for i in range(size):
        f = i / size
        c = p0 + (p1 - p0) * f
        r = ((np.sin(np.pi * f) + 1) * rng.random() * size / 16 + 1) / 2
        inside = (((grid - c) / r) ** 2).sum(-1) < 1
        view[inside & (view == blk.STONE)] = blk.COAL


def synthetic(seed=0, blobs=260, size=96, height=48):
    rng = np.random.default_rng(seed)
    a = np.full((height, size, size), blk.STONE, dtype=np.uint8)
    for _ in range(blobs):
        ore_blob(a, rng, rng.integers(3, (height - 3, size - 3, size - 3)))
    a[20:23, 5:12, 5:12] = blk.AIR_CODE  # a small cave
    a[30:32, 30:36, 2:8] = blk.WATER
    a[2:6, 2:10, 30:40][a[2:6, 2:10, 30:40] == blk.STONE] = blk.GRANITE
    return a


def order_sig(a, key=KEY):
    return [coal.shape_key(c) for c in coal.carriers(a, key)]


class CoalChannelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = synthetic()
        cls.car = coal.carriers(cls.a, KEY)

    def test_enough_carriers_in_synthetic_cover(self):
        self.assertGreater(len(self.car), 40)

    def test_round_trip_several_messages_and_keys(self):
        for key, msg in (("k-a", b"Hi"), ("k-b", b"MCStego"), (KEY, b"")):
            with self.subTest(key=key, msg=msg):
                b, rep = coal.embed(self.a, ORIGIN, key, msg)
                self.assertEqual(coal.extract(b, ORIGIN, key), msg)
                self.assertGreaterEqual(rep.used, len(coal.frame(msg)))

    def test_cover_and_carriers_unchanged_in_shape_count_and_order(self):
        b, rep = coal.embed(self.a, ORIGIN, KEY, b"MCStego")
        self.assertGreater(rep.moved_blobs, 0)
        self.assertEqual(order_sig(self.a), order_sig(b))
        # same coal count in every Y layer (blobs keep their Y and shape)
        np.testing.assert_array_equal((self.a == blk.COAL).sum((1, 2)), (b == blk.COAL).sum((1, 2)))

    def test_changes_are_coal_stone_only_and_new_shells_are_stone(self):
        b, rep = coal.embed(self.a, ORIGIN, KEY, b"MCStego")
        diff = coal.changed_cells(self.a, b)
        self.assertEqual(len(diff), rep.changed_blocks)
        for old, new in rep.changes:
            self.assertTrue(np.all(b[tuple(new.T)] == blk.COAL))
            shell = coal._shell(new, b.shape)
            self.assertTrue(all(b[c] == blk.STONE for c in shell))
            # every changed cell and its face neighbours were stone or coal in the cover
            for c in map(tuple, np.concatenate([old, new])):
                for d in coal.FACES:
                    n = tuple(np.add(c, d))
                    self.assertIn(int(self.a[n]), (blk.STONE, blk.COAL))

    def test_wrong_key_and_plain_cover_fail(self):
        b, _ = coal.embed(self.a, ORIGIN, KEY, b"secret")
        with self.assertRaises(ValueError):
            coal.extract(b, ORIGIN, "another-key")
        with self.assertRaises(ValueError):
            coal.extract(b, (0, 0, 0), KEY)  # wrong origin changes every symbol

    def test_capacity_error_for_too_long_message(self):
        with self.assertRaises(coal.CapacityError):
            coal.embed(self.a, ORIGIN, KEY, bytes(len(self.car)))
        n = coal.max_message_bytes(self.a, ORIGIN, KEY, trials=1)
        self.assertGreater(n, 0)
        self.assertLessEqual(n, len(self.car) * 3 // 8 - 3)

    def test_states_keep_shape_key(self):
        for cells in self.car[:10]:
            k = coal.shape_key(cells)
            for s in coal.states(cells):
                self.assertEqual(coal.shape_key(s), k)
                self.assertEqual(sorted(s[:, 0]), sorted(cells[:, 0]))  # Y unchanged

    def test_non_carriers(self):
        a = np.full((20, 24, 24), blk.STONE, dtype=np.uint8)
        blob = [(10, 10, 10), (10, 10, 11), (10, 11, 10), (11, 10, 10), (10, 10, 12), (10, 12, 10)]
        for c in blob:
            a[c] = blk.COAL
        self.assertEqual(len(coal.carriers(a, KEY)), 1)
        b = a.copy(); b[9, 10, 10] = blk.GRANITE  # foreign block in the shell
        self.assertEqual(coal.carriers(b, KEY), [])
        b = a.copy(); b[10, 10, 10] = blk.DEEP_COAL  # deepslate ore in the blob
        self.assertEqual(coal.carriers(b, KEY), [])
        b = a.copy(); b[(10, 10, 10)] = blk.STONE; b[(10, 10, 11)] = blk.STONE  # too small / split
        self.assertEqual(coal.carriers(b, KEY), [])
        b = np.roll(a, -9, axis=2)  # now x = 1..3: inside the margin of 2
        self.assertEqual(coal.carriers(b, KEY), [])
        # two copies of the same shape: both excluded
        b = a.copy()
        for y, z, x in blob:
            b[y, z, x + 7] = blk.COAL
        self.assertEqual(coal.carriers(b, KEY), [])

    def test_clearance_rule(self):
        a = np.full((20, 24, 24), blk.STONE, dtype=np.uint8)
        blob = [(10, 10, 10), (10, 10, 11), (10, 11, 10), (11, 10, 10), (10, 10, 12), (10, 12, 10)]
        for c in blob:
            a[c] = blk.COAL
        for other, ok in (((11, 11, 11), False),   # corner contact
                          ((10, 10, 14), False),   # one-block gap along X
                          ((12, 12, 12), False),   # Chebyshev distance 2
                          ((10, 10, 15), True)):   # distance 3: fine
            with self.subTest(other=other):
                b = a.copy(); b[other] = blk.COAL
                self.assertEqual(len(coal.carriers(b, KEY)), int(ok))

    def test_moved_blobs_keep_clearance(self):
        b, rep = coal.embed(self.a, ORIGIN, KEY, b"MCStego")
        for old, new in rep.changes:
            self.assertTrue(coal._zone_clear(b, new))
            self.assertTrue(coal._zone_clear(self.a, old))

    def test_frame_length_encoding(self):
        for n, head in ((0, 1), (5, 1), (127, 1), (128, 2), (300, 2)):
            with self.subTest(n=n):
                syms = coal.frame(bytes(n))
                self.assertEqual(len(syms), coal._symbols_needed(n))
                bits = "".join(f"{v:03b}" for v in syms)
                self.assertEqual(bits[0], "0" if head == 1 else "1")
                self.assertTrue(8 * (head + n + 2) <= len(bits) < 8 * (head + n + 2) + 3)
        with self.assertRaises(ValueError):
            coal.frame(bytes(0x8000))

    def test_plan_is_optimal_on_small_instances(self):
        rng = np.random.default_rng(3)
        for _ in range(40):
            n, m = int(rng.integers(1, 6)), int(rng.integers(0, 4))
            target = [int(v) for v in rng.integers(0, 8, m)]
            opts = [[(int(rng.integers(0, 9)), 0 if k == 0 else int(rng.integers(1, 20)), None)
                     for k in range(int(rng.integers(1, 4)))] for _ in range(n)]
            picks = coal._plan(opts, target)
            best = None
            for choice in product(*[range(len(o)) for o in opts]):
                vals = [opts[j][k][0] for j, k in enumerate(choice)]
                syms = [v for v in vals if v != coal.SKIP]
                cost = sum(opts[j][k][1] for j, k in enumerate(choice))
                if syms[:m] == target and len(syms) >= m:
                    # carriers after the last used symbol must stay as they are (cost 0)
                    best = cost if best is None else min(best, cost)
            if best is None:
                self.assertIsNone(picks)
            else:
                self.assertIsNotNone(picks)
                self.assertEqual(sum(opts[j][k][1] for j, k in enumerate(picks)), best)

    def test_crc16_ccitt_false_check_value(self):
        self.assertEqual(coal.crc16(b"123456789"), 0x29B1)

    def test_states_are_distinct_and_differ_from_the_blob(self):
        for cells in self.car:
            keys = [frozenset(map(tuple, s)) for s in coal.states(cells)]
            self.assertEqual(len(keys), len(set(keys)))
            self.assertNotIn(frozenset(map(tuple, cells)), keys)

    def test_branch_and_bound_is_exact_on_small_instances(self):
        rng = np.random.default_rng(5)
        for _ in range(60):
            n, m = int(rng.integers(2, 6)), int(rng.integers(1, 4))
            target = [int(v) for v in rng.integers(0, 8, m)]
            full = [[(int(rng.integers(0, 9)), 0 if k == 0 else int(rng.integers(1, 20)), np.array([[j, k, 0]]))
                     for k in range(int(rng.integers(1, 5)))] for j in range(n)]
            moves = [(j, k) for j in range(n) for k in range(1, len(full[j]))]
            pairs = {tuple(sorted(map(tuple, rng.permutation(moves)[:2].tolist())))
                     for _ in range(int(rng.integers(0, 6)))} if len(moves) > 1 else set()
            pairs = {p for p in pairs if p[0][0] != p[1][0]}

            def check(opts, picks):
                chosen = [(j, int(opts[j][k][2][0, 1])) for j, k in enumerate(picks) if k]
                for p, q in pairs:
                    if p in chosen and q in chosen:
                        raise coal._Conflict(p[0], q[0])
                return chosen

            found, _, hit = coal._branch_and_bound(full, target, check, budget=10_000)
            self.assertFalse(hit)
            best = None
            for choice in product(*[range(len(o)) for o in full]):
                syms = [v for v in (full[j][k][0] for j, k in enumerate(choice)) if v != coal.SKIP]
                chosen = {(j, k) for j, k in enumerate(choice) if k}
                if syms[:m] != target or len(syms) < m or any(p in chosen and q in chosen for p, q in pairs):
                    continue
                cost = sum(full[j][k][1] for j, k in enumerate(choice))
                best = cost if best is None else min(best, cost)
            if best is None:
                self.assertIsNone(found)
            else:
                self.assertIsNotNone(found)
                self.assertEqual(found[0], best)

    def test_repair_never_costs_more_and_keeps_the_channel_rules(self):
        for key, msg in (("k-a", b"Hi"), ("k-b", b"MCStego"), (KEY, b"secret")):
            with self.subTest(key=key, msg=msg):
                b0, r0 = coal.embed(self.a, ORIGIN, key, msg)
                b1, r1 = coal.embed_repair(self.a, ORIGIN, key, msg)
                self.assertLessEqual(r1.changed_blocks, r0.changed_blocks)
                self.assertEqual(r1.planner, "dp-repair")
                self.assertEqual(coal.extract(b1, ORIGIN, key), msg)
                self.assertEqual(len(coal.changed_cells(self.a, b1)), r1.changed_blocks)
                self.assertEqual(order_sig(self.a, key), order_sig(b1, key))
                np.testing.assert_array_equal((self.a == blk.COAL).sum((1, 2)), (b1 == blk.COAL).sum((1, 2)))
                for old, new in r1.changes:
                    self.assertTrue(coal._zone_clear(b1, new))
                if r1.changed_blocks == r0.changed_blocks and r1.nonce == r0.nonce:
                    np.testing.assert_array_equal(b0, b1)


CACHE = Path(os.environ.get("MCSTEGO_CACHE", Path(__file__).resolve().parents[1] / "runs" / "cache"))
# Three 256x64x256 regions (Y 0-63) where the plain planner rejects a plan with colliding
# moves and settles for a dearer nonce: (world, z, x, key, message, embed cost, repair bound).
REPAIR_CASES = (
    ("train-007", 0, -256, "k2", "e461a5dbef48a6db", 502, 488),
    ("train-008", -128, 0, "k2", "2d5584e09363c63b", 454, 428),
    ("train-008", 0, 0, "k2", "f120f819029635ad", 536, 532),
)


@unittest.skipUnless((CACHE / "train-008.npz").exists(), "block dumps of train worlds not available")
class RepairRegressionTest(unittest.TestCase):
    def test_repair_cases(self):
        for w, z, x, key, hexmsg, plain, bound in REPAIR_CASES:
            with self.subTest(world=w, z=z, x=x):
                d = np.load(CACHE / f"{w}.npz")
                org = tuple(int(v) for v in d["origin"])
                zi, xi = z - org[1], x - org[2]
                a = np.ascontiguousarray(d["codes"][:64, zi:zi + 256, xi:xi + 256])
                origin, msg = (0, z, x), bytes.fromhex(hexmsg)
                prep = coal.prepare(a, key)
                _, r0 = coal.embed(a, origin, key, msg, _prepared=prep)
                b, r1 = coal.embed_repair(a, origin, key, msg, _prepared=prep)
                self.assertEqual(r0.changed_blocks, plain)
                self.assertLessEqual(r1.changed_blocks, bound)
                self.assertFalse(r1.budget_hit)
                self.assertEqual(coal.extract(b, origin, key), msg)
                self.assertEqual(len(coal.changed_cells(a, b)), r1.changed_blocks)
                self.assertEqual([coal.shape_key(c) for c in prep[0]], [coal.shape_key(c) for c in coal.carriers(b, key)])
                np.testing.assert_array_equal((a == blk.COAL).sum((1, 2)), (b == blk.COAL).sum((1, 2)))


if __name__ == "__main__":
    unittest.main()
