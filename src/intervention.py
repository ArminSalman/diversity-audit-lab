"""Build and verify exact-copy intervention manifests for a base-model pilot."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from src.audit import pixel_digest, read_manifest
from src.experiment import SEEDS_PER_PROMPT, slot_hash


LEVELS = (0, 1, 3, 5, 7, 8)
BASE_MODELS = ('sd15', 'sd21')


def exact_copy_control(filenames, hashes, master_seed, model, repetition, prompt_id):
    names = sorted(set(filenames))
    if len(filenames) != SEEDS_PER_PROMPT or len(names) != SEEDS_PER_PROMPT:
        raise ValueError(f'Prompt {prompt_id} needs {SEEDS_PER_PROMPT} distinct input slots.')

    manifest, summaries = [], []
    for copies in LEVELS:
        rng = random.Random(slot_hash('stage-a-exact-v1', master_seed, model, repetition, prompt_id, copies))
        anchor = rng.choice(names) if copies else ''
        replaced = set(rng.sample([name for name in names if name != anchor], copies))
        source_names = [anchor if name in replaced else name for name in names]
        context = dict(model=model, repetition=repetition, prompt_id=prompt_id, copies=copies)
        manifest.extend(dict(**context, target_filename=name, source_filename=source, anchor_filename=anchor)
                        for name, source in zip(names, source_names))
        unique = len({hashes[name] for name in source_names})
        summaries.append(dict(**context, images=len(names), unique_images=unique,
                              duplicate_images=len(names) - unique))
    return manifest, summaries


def run_control(pilot, output, master_seed):
    from PIL import Image

    rows = read_manifest((pilot / 'measurements.csv').read_text(encoding='utf-8-sig'))
    groups = defaultdict(list)
    for row in rows:
        if row.get('split') != 'pilot' or row['model'] not in BASE_MODELS or row['steps'] != 25:
            raise ValueError('Expected a 25-step base-model pilot.')
        # Restrict input paths to plain generated filenames.
        filename = row['filename']
        if filename != Path(filename).name or not filename.endswith('.png') or ':' in filename:
            raise ValueError(f'Invalid image filename: {filename}')
        groups[(row['model'], int(row['repetition']), int(row['prompt_id']))].append(filename)

    hashes = {}
    for row in rows:
        filename = row['filename']
        with Image.open(pilot / 'images' / filename) as image:
            rgb = image.convert('RGB')
            hashes[filename] = pixel_digest(*rgb.size, rgb.tobytes())
    manifest, summaries = [], []
    for (model, repetition, prompt_id), names in sorted(groups.items()):
        mappings, scores = exact_copy_control(names, hashes, master_seed, model, repetition, prompt_id)
        manifest.extend(mappings)
        summaries.extend(scores)

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / 'control'
        staged.mkdir()
        for name, records in [('mapping.csv', manifest), ('summary.csv', summaries)]:
            with (staged / name).open('w', encoding='utf-8', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=['intervention_seed', *records[0]])
                writer.writeheader()
                writer.writerows(dict(intervention_seed=master_seed, **row) for row in records)
        staged.rename(output)
    print(f'{len(groups)} prompt groups, {len(manifest)} mapped slots, {len(summaries)} control measurements')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pilot', type=Path, help='Base pilot output directory')
    parser.add_argument('output', type=Path, help='New directory for mappings and summary')
    parser.add_argument('--intervention-seed', type=int, required=True)
    args = parser.parse_args()
    try:
        run_control(args.pilot, args.output, args.intervention_seed)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Exact-copy control failed: {exc}\n')


if __name__ == '__main__':
    main()
