"""Prepare the paired COCO generation plan for the revised proposal."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


REFERENCE_SIZE = 5_000
PILOT_SIZE = 20
MAIN_SIZES = (150, 300)
REPETITIONS = 3
SEEDS_PER_PROMPT = 9
RESOLUTION = 512
CAPTIONS_MEMBER = 'annotations/captions_val2017.json'
CONDITIONS = (
    ('sd15', 25, 7.5),
    ('lcm-lora-sd15', 2, 1.0),
    ('lcm-lora-sd15', 4, 1.0),
    ('sd21', 25, 7.5),
    ('sd-turbo', 1, 0.0),
    ('sd-turbo', 4, 0.0),
)


@dataclass
class ExperimentPlan:
    reference: list[dict]
    pilot: list[dict]
    main: list[dict]


def slot_hash(domain, *values):
    return sha256(':'.join(map(str, (domain, *values))).encode('ascii')).digest()


def coco_records(data):
    images = {image['id']: image['file_name'] for image in data['images']}
    if len(data['images']) != REFERENCE_SIZE or len(images) != REFERENCE_SIZE:
        raise ValueError(f'Expected {REFERENCE_SIZE:,} distinct COCO validation image IDs.')

    captions = {}
    for annotation in sorted(data['annotations'], key=lambda row: row['id']):
        image_id = annotation['image_id']
        if image_id not in images:
            raise ValueError(f'Caption points to an unknown image ID: {image_id}.')
        caption = annotation['caption'].strip()
        if caption:
            captions.setdefault(image_id, (annotation['id'], caption))

    missing = images.keys() - captions.keys()
    if missing:
        raise ValueError(f'Image ID {min(missing)} is missing a caption.')
    return images, captions


def generation_jobs(split, image_ids, captions, master_seed, used_seeds):
    slots = []
    for repetition in range(1, REPETITIONS + 1):
        for prompt_id in image_ids:
            caption_id, prompt = captions[prompt_id]
            for seed_index in range(1, SEEDS_PER_PROMPT + 1):
                digest = slot_hash('generation-seed-v1', master_seed, repetition, prompt_id, seed_index)
                seed = int.from_bytes(digest[:8], 'big') % (2 ** 63)
                if seed in used_seeds:
                    raise ValueError('Generation seed collision. Choose a different master seed.')
                used_seeds.add(seed)
                slots.append(dict(repetition=repetition, prompt_id=prompt_id, caption_id=caption_id,
                                  prompt=prompt, seed_index=seed_index, seed=seed))

    return [
        dict(split=split, model=model, steps=steps, guidance_scale=guidance, width=RESOLUTION,
             height=RESOLUTION, **slot,
             filename=f'{split}_{model}_{steps}steps_r{slot["repetition"]}_'
                      f'{slot["prompt_id"]:012d}_s{slot["seed_index"]}.png')
        for model, steps, guidance in CONDITIONS
        for slot in slots
    ]


def build_plan(data, master_seed, main_count):
    if main_count not in MAIN_SIZES:
        raise ValueError(f'Main prompt count must be one of {MAIN_SIZES}.')
    if master_seed < 0:
        raise ValueError('Master seed must be nonnegative.')

    images, captions = coco_records(data)
    ranked_ids = sorted(images, key=lambda image_id: (slot_hash('prompt-order-v1', master_seed, image_id), image_id))
    reference = [dict(image_id=image_id, filename=images[image_id]) for image_id in sorted(images)]
    used_seeds = set()
    pilot = generation_jobs('pilot', ranked_ids[:PILOT_SIZE], captions, master_seed, used_seeds)
    main = generation_jobs('main', ranked_ids[PILOT_SIZE:PILOT_SIZE + main_count],
                           captions, master_seed, used_seeds)
    return ExperimentPlan(reference, pilot, main)


def write_plan(plan, metadata, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / 'plan'
        staged.mkdir()
        for name, rows in (('reference', plan.reference), ('pilot', plan.pilot), ('main', plan.main)):
            with (staged / f'{name}.csv').open('w', encoding='utf-8', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        (staged / 'plan.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', type=Path, help='COCO captions_val2017.json or official train/val annotations ZIP')
    parser.add_argument('output', type=Path, help='New directory for the plan')
    parser.add_argument('--master-seed', type=int, required=True)
    parser.add_argument('--main-count', type=int, choices=MAIN_SIZES, required=True)
    args = parser.parse_args()

    try:
        if args.annotations.suffix.lower() == '.zip':
            with ZipFile(args.annotations) as archive:
                source = archive.read(CAPTIONS_MEMBER)
        else:
            source = args.annotations.read_bytes()
        plan = build_plan(json.loads(source), args.master_seed, args.main_count)
        metadata = dict(schema_version=1, dataset='COCO 2017 validation', captions_member=CAPTIONS_MEMBER,
                        captions_sha256=sha256(source).hexdigest(), master_seed=args.master_seed,
                        repetitions=REPETITIONS, seeds_per_prompt=SEEDS_PER_PROMPT,
                        pilot_prompts=PILOT_SIZE, main_prompts=args.main_count,
                        reference_images=len(plan.reference), pilot_jobs=len(plan.pilot), main_jobs=len(plan.main))
        write_plan(plan, metadata, args.output)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f'{len(plan.reference):,} reference IDs, {len(plan.pilot):,} pilot jobs, {len(plan.main):,} main jobs')


if __name__ == '__main__':
    main()
