import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.experiment import build_plan, coco_records
from src.pilot import read_pilot_jobs


def annotations():
    return {
        'images': [{'id': i, 'file_name': f'{i:012}.jpg'} for i in range(1, 5001)],
        'annotations': [
            {'id': 5000 + i, 'image_id': i, 'caption': f'Caption {i}, with a comma.'}
            for i in range(1, 5001)
        ] + [{'id': 1, 'image_id': 1, 'caption': 'Lowest annotation ID'}],
    }


def write_jobs(manifest, jobs):
    with manifest.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=jobs[0])
        writer.writeheader()
        writer.writerows(jobs)


class ExperimentTests(unittest.TestCase):
    def test_turbo_pilot_selects_one_complete_prompt_for_each_step_count(self):
        jobs = build_plan(annotations(), 42, 150).pilot
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / 'pilot.csv'
            write_jobs(manifest, jobs)
            one_step = read_pilot_jobs(manifest, 1, 1, 1)
            four_step = read_pilot_jobs(manifest, 4, 1, 1)
            self.assertEqual(len(one_step), 9)
            self.assertEqual(len(four_step), 9)
            self.assertEqual([(row['prompt_id'], row['seed']) for row in one_step],
                             [(row['prompt_id'], row['seed']) for row in four_step])

            write_jobs(manifest, [row for row in jobs if row['filename'] != one_step[0]['filename']])
            with self.assertRaisesRegex(ValueError, 'complete seed bank'):
                read_pilot_jobs(manifest, 1, 1, 1)

    def test_plan_counts_and_fallback(self):
        full = build_plan(annotations(), 42, 300)
        fallback = build_plan(annotations(), 42, 150)
        self.assertEqual(len(full.reference), 5000)
        self.assertEqual(len(full.pilot), 3240)
        self.assertEqual(len(full.main), 48600)
        self.assertEqual(len(fallback.main), 24300)
        self.assertEqual(full.pilot, fallback.pilot)
        pilot_ids = {row['prompt_id'] for row in full.pilot}
        main_ids = {row['prompt_id'] for row in full.main}
        self.assertTrue(pilot_ids.isdisjoint(main_ids))
        self.assertTrue({row['prompt_id'] for row in fallback.main} < main_ids)

    def test_sd21_uses_the_same_slots_as_turbo(self):
        jobs = build_plan(annotations(), 42, 150).pilot
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / 'pilot.csv'
            write_jobs(manifest, jobs)
            base = read_pilot_jobs(manifest, 25, 1, 3, model='sd21')
            turbo = read_pilot_jobs(manifest, 1, 1, 3)
        paired = [(row['prompt_id'], row['seed']) for row in turbo]
        self.assertEqual(len(base), 27)
        self.assertEqual([(row['prompt_id'], row['seed']) for row in base], paired)
        self.assertEqual({float(row['guidance_scale']) for row in base}, {7.5})

    def test_conditions_share_seed_banks_and_filenames_are_unique(self):
        jobs = build_plan(annotations(), 42, 150).pilot
        grid = {}
        for row in jobs:
            grid.setdefault((row['model'], row['steps'], row['guidance_scale']), set()).add(
                (row['prompt_id'], row['repetition'], row['seed_index'], row['seed'])
            )
        self.assertEqual(len(grid), 6)
        slots = next(iter(grid.values()))
        self.assertEqual(len(slots), 20 * 3 * 9)
        self.assertTrue(all(condition == slots for condition in grid.values()))
        self.assertEqual(len({slot[3] for slot in slots}), len(slots))
        self.assertEqual(len({row['filename'] for row in jobs}), len(jobs))

    def test_coco_order_does_not_change_plan_and_missing_caption_fails(self):
        data = annotations()
        plan = build_plan(data, 42, 150)
        data['images'].reverse()
        data['annotations'].reverse()
        self.assertEqual(build_plan(data, 42, 150), plan)
        self.assertEqual(coco_records(data)[1][1], (1, 'Lowest annotation ID'))
        data['annotations'].pop(1)
        with self.assertRaisesRegex(ValueError, 'missing a caption'):
            build_plan(data, 42, 150)
