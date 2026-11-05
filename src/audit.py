"""Dependency-free validation and exact duplicate diagnostics."""
import csv
import hashlib
import io
from collections import defaultdict

REQUIRED = {'model', 'steps', 'prompt_id', 'seed', 'filename'}
METRICS = ('fid', 'clip_score', 'coverage', 'vendi', 'lpips')


def read_manifest(text):
    reader = csv.DictReader(io.StringIO(text.lstrip('\ufeff')))
    if not REQUIRED.issubset(reader.fieldnames or []):
        raise ValueError('Required manifest columns: ' + ', '.join(sorted(REQUIRED)))
    rows = list(reader)
    if not rows:
        raise ValueError('The manifest is empty.')
    keys = set()
    filenames = set()
    for line, row in enumerate(rows, 2):
        if any(not (row.get(k) or '').strip() for k in REQUIRED):
            raise ValueError(f'Row {line}: a required field is empty.')
        try:
            steps, seed = int(row['steps']), int(row['seed'])
        except ValueError as exc:
            raise ValueError(f'Row {line}: steps and seed must be integers.') from exc
        if steps < 1 or seed < 0:
            raise ValueError(f'Row {line}: steps must be positive and seed must be nonnegative.')
        row['steps'], row['seed'] = steps, seed
        key = (row['model'], steps, row['prompt_id'], seed)
        if key in keys or row['filename'] in filenames:
            raise ValueError(f'Row {line}: duplicate experiment record or filename.')
        keys.add(key)
        filenames.add(row['filename'])
    return rows


def duplicate_audit(rows, pixel_hashes):
    groups = defaultdict(list)
    for row in rows:
        if row['filename'] not in pixel_hashes:
            raise ValueError('Missing image: ' + row['filename'])
        groups[(row['model'], row['steps'], row['prompt_id'])].append(row)
    results = []
    for (model, steps, prompt), group in sorted(groups.items()):
        unique = len({pixel_hashes[r['filename']] for r in group})
        count = len(group)
        results.append(dict(model=model, steps=steps, prompt_id=prompt,
                            images=count, unique_images=unique,
                            duplicate_fraction=(count - unique) / count,
                            comparable=count >= 2))
    return results


def pixel_digest(width, height, pixels):
    return hashlib.sha256(f'{width}x{height}:RGB:'.encode() + pixels).hexdigest()
