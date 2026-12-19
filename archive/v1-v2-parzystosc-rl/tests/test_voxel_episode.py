import struct
import unittest

from mcstego.episode_sampler import ranked_origins
from mcstego.voxel_episode import CapacityError, ParityEpisode, balanced_bits, decode, groups
from mcstego.voxels.cube import VoxelCube


def fixture():
    # Two disjoint tiles, each with four eligible stone slots.
    shape = (4, 4, 8)
    palette = ("minecraft:air", "minecraft:stone")
    return VoxelCube((-16, 0, -16), shape, palette, struct.pack("<128H", *([1] * 8 + [0] * 120)))


def play(cover, bits, choice):
    episode = ParityEpisode(cover, bits)
    observation = episode.observe()
    while observation is not None:
        observation = episode.step(observation.actions[choice])
    return episode.stego(), episode.changes


class VoxelEpisodeTests(unittest.TestCase):
    def test_receiver_needs_no_edit_list_and_groups_are_unchanged(self):
        cover = fixture()
        first, count = play(cover, "01", 0)
        last, last_count = play(cover, "01", -1)
        self.assertEqual((count, last_count), (1, 1))
        self.assertEqual(decode(cover, 2), "00")
        self.assertEqual(decode(first, 2), "01")
        self.assertEqual(decode(last, 2), "01")
        self.assertNotEqual(first.voxels, last.voxels)
        self.assertEqual(groups(cover), groups(first))
        self.assertEqual(groups(cover), groups(last))
        self.assertEqual(set(first.source), {"channel", "role"})

    def test_invalid_actions_do_not_advance_and_premature_export_fails(self):
        episode = ParityEpisode(fixture(), "01")
        with self.assertRaises(RuntimeError):
            episode.stego()
        with self.assertRaises(ValueError):
            episode.step(0)
        self.assertEqual(episode.observe().bit_index, 0)
        episode.step(-1)
        with self.assertRaises(ValueError):
            episode.step(-1)
        episode.step(3)
        with self.assertRaises(RuntimeError):
            episode.step(-1)

    def test_capacity_error_both_sides(self):
        with self.assertRaises(CapacityError):
            ParityEpisode(fixture(), "010")
        with self.assertRaises(CapacityError):
            decode(fixture(), 3)

    def test_flip_from_ore_to_stone(self):
        with_ore, _ = play(fixture(), "01", 0)
        recovered, count = play(with_ore, "00", 0)
        self.assertEqual(count, 1)
        self.assertEqual(decode(recovered, 2), "00")
        self.assertEqual(recovered.voxels, fixture().voxels)

    def test_balanced_payload_is_stable(self):
        self.assertEqual(balanced_bits(32, 54321).count("1"), 16)
        self.assertEqual(balanced_bits(32, 54321), "00111110000010011010011100011011")
        with self.assertRaises(ValueError):
            balanced_bits(31, 54321)

    def test_sampler_bounds_no_duplicates_and_replay(self):
        region = dict(min_block_x=-256, max_block_x=255, min_block_z=-256, max_block_z=255)
        origins = ranked_origins(region, "train-001", 12345, 0)
        self.assertEqual(len(set(origins)), 16 * 16 * 4)
        self.assertEqual(origins[0], (32, -32, 192))
        self.assertEqual(origins, ranked_origins(region, "train-001", 12345, 0))
        self.assertNotEqual(origins, ranked_origins(region, "train-001", 12345, 1))
        self.assertTrue(all(-256 <= p <= 224 for x, _, z in origins for p in (x, z)))
