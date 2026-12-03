import unittest

from src.intervention import exact_copy_control


class ExactCopyControlTests(unittest.TestCase):
    def test_each_level_replaces_exactly_the_requested_slots(self):
        names = [f'{index}.png' for index in range(9)]
        mapping, summary = exact_copy_control(names, dict(zip(names, names)), 42, 'sd21', 1, 2)
        for level in (0, 1, 3, 5, 7, 8):
            rows = [row for row in mapping if row['copies'] == level]
            self.assertEqual({row['target_filename'] for row in rows}, set(names))
            changed = [row for row in rows if row['source_filename'] != row['target_filename']]
            self.assertEqual(len(changed), level)
            self.assertTrue(all(row['source_filename'] == row['anchor_filename'] for row in changed))
        self.assertEqual([row['unique_images'] for row in summary], [9, 8, 6, 4, 2, 1])

    def test_existing_copies_are_measured_in_the_control(self):
        names = [f'{index}.png' for index in range(9)]
        hashes = dict.fromkeys(names, 'same')
        _, summary = exact_copy_control(names, hashes, 42, 'sd21', 1, 2)
        self.assertTrue(all(row['unique_images'] == 1 and row['duplicate_images'] == 8 for row in summary))
