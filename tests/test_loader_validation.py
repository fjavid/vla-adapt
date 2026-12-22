import unittest

from vla_adapt.loader_validation import partition_indices


class PartitionLoaderTests(unittest.TestCase):
    def test_noncontiguous_episodes_keep_original_frame_indices(self):
        metadata = [{'episode_index': i, 'length': n} for i, n in enumerate([2, 3, 1, 4])]
        groups = {'train': [0, 2], 'validation': [3], 'test': [1]}
        indices, bounds = partition_indices(metadata, groups)
        self.assertEqual(indices, {'train': [0, 1, 5], 'validation': [6, 7, 8, 9], 'test': [2, 3, 4]})
        self.assertEqual(bounds, {0: (0, 2), 1: (2, 5), 2: (5, 6), 3: (6, 10)})
        self.assertEqual(sorted(i for group in indices.values() for i in group), list(range(10)))


if __name__ == '__main__':
    unittest.main()
