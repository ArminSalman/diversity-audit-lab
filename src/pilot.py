"""Run the paired SD 2.1-family pilot and record timing, VRAM and denoiser calls."""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

from src.experiment import CONDITIONS, PILOT_SIZE, REPETITIONS, RESOLUTION, SEEDS_PER_PROMPT


MODEL_ID = 'stabilityai/sd-turbo'
REVISION = 'b261bac6fd2cf515557d5d0707481eafa0485ec2'
CHECKPOINTS = {
    'sd-turbo': (MODEL_ID, REVISION),
    'sd21': ('sd2-community/stable-diffusion-2-1-base', '4e63672c03103b6c636b8fb4119ba982469b2955'),
}
PILOT_CONDITIONS = {(model, steps): scale for model, steps, scale in CONDITIONS if model in CHECKPOINTS}


def read_pilot_jobs(manifest, steps, repetition, prompt_count, *, model='sd-turbo'):
    if (model, steps) not in PILOT_CONDITIONS:
        raise ValueError(f'Unsupported pilot condition: {model} at {steps} steps.')
    guidance_scale = PILOT_CONDITIONS[model, steps]
    groups = {}
    with manifest.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            if (row['split'], row['model'], row['steps'], row['repetition']) == (
                'pilot', model, str(steps), str(repetition)
            ):
                groups.setdefault(row['prompt_id'], []).append(row)
    selected = list(groups.values())[:prompt_count]
    if len(selected) != prompt_count:
        raise ValueError(f'Expected {prompt_count} pilot prompts for {model} at {steps} steps.')

    filenames = set()
    seeds = set()
    for group in selected:
        if len(group) != SEEDS_PER_PROMPT or {int(row['seed_index']) for row in group} != set(range(1, SEEDS_PER_PROMPT + 1)):
            raise ValueError(f"Prompt {group[0]['prompt_id']} requires a complete seed bank.")
        if len({row['prompt'] for row in group}) != 1:
            raise ValueError(f"Prompt {group[0]['prompt_id']} has inconsistent captions.")
        for row in group:
            filename = row['filename']
            seed = int(row['seed'])
            if filename != Path(filename).name or not filename.endswith('.png') or filename in filenames:
                raise ValueError(f'Invalid or repeated output filename: {filename}')
            if seed in seeds or not 0 <= seed < 2 ** 63:
                raise ValueError(f'Invalid or repeated seed: {seed}')
            if float(row['guidance_scale']) != guidance_scale or (int(row['width']), int(row['height'])) != (RESOLUTION, RESOLUTION):
                raise ValueError(f'{model} pilot jobs require 512 x 512 images with CFG {guidance_scale:g}.')
            filenames.add(filename)
            seeds.add(seed)
    return [row for group in selected for row in sorted(group, key=lambda row: int(row['seed_index']))]


def run_pilot(jobs, output, cache, manifest):
    import torch
    from diffusers import AutoPipelineForText2Image, DPMSolverMultistepScheduler

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in the current PyTorch environment.')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    model = jobs[0]['model']
    model_id, revision = CHECKPOINTS[model]
    started = perf_counter()
    pipe = AutoPipelineForText2Image.from_pretrained(
        model_id, revision=revision, variant='fp16', torch_dtype=torch.float16,
        use_safetensors=True, cache_dir=cache,
    )
    if model == 'sd21':
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, algorithm_type='dpmsolver++', solver_order=2,
            solver_type='midpoint', use_karras_sigmas=False, thresholding=False,
            timestep_spacing='linspace', lambda_min_clipped=-1e15,
        )
    pipe.to('cuda')
    pipe.set_progress_bar_config(disable=True)
    torch.cuda.synchronize()
    load_seconds = perf_counter() - started

    denoiser_calls = 0

    def count_call(_module, _inputs):
        nonlocal denoiser_calls
        denoiser_calls += 1

    handle = pipe.unet.register_forward_pre_hook(count_call)
    try:
        with TemporaryDirectory(dir=output.parent) as temporary:
            staged = Path(temporary) / 'pilot'
            staged.mkdir()
            images = staged / 'images'
            images.mkdir()
            measurements = []
            for index, job in enumerate(jobs):
                denoiser_calls = 0
                generator = torch.Generator(device='cuda').manual_seed(int(job['seed']))
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                with torch.inference_mode():
                    image = pipe(prompt=job['prompt'], num_inference_steps=int(job['steps']),
                                 guidance_scale=float(job['guidance_scale']), width=RESOLUTION, height=RESOLUTION,
                                 generator=generator).images[0]
                torch.cuda.synchronize()
                seconds = perf_counter() - started
                image.save(images / job['filename'])
                measurements.append(dict(**job, inference_seconds=round(seconds, 6),
                                         first_image=(index == 0), denoiser_calls=denoiser_calls,
                                         peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20, 2),
                                         peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2 ** 20, 2)))
                print(f'{index + 1}/{len(jobs)}  {seconds:.3f}s  {denoiser_calls} denoiser calls', flush=True)
            with (staged / 'measurements.csv').open('w', encoding='utf-8', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=measurements[0])
                writer.writeheader()
                writer.writerows(measurements)
            metadata = dict(model_id=model_id, revision=revision, variant='fp16', dtype='float16',
                            device=torch.cuda.get_device_name(), total_vram_mib=torch.cuda.get_device_properties(0).total_memory / 2 ** 20,
                            cuda_version=torch.version.cuda, python=platform.python_version(),
                            packages={package: version(package) for package in ('torch', 'diffusers', 'transformers', 'accelerate', 'huggingface-hub', 'pillow')},
                            scheduler_class=type(pipe.scheduler).__name__, scheduler_config=dict(pipe.scheduler.config),
                            manifest_sha256=sha256(manifest.read_bytes()).hexdigest(), load_seconds=round(load_seconds, 6),
                            generated_images=len(measurements))
            (staged / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
            staged.rename(output)
    finally:
        handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', choices=CHECKPOINTS, default='sd-turbo')
    parser.add_argument('--steps', choices=(1, 4, 25), type=int, required=True)
    parser.add_argument('--repetition', choices=range(1, REPETITIONS + 1), type=int, default=1)
    parser.add_argument('--prompt-count', choices=range(1, PILOT_SIZE + 1), type=int, default=1)
    parser.add_argument('--cache-dir', type=Path, default=Path('data/model-cache'))
    args = parser.parse_args()
    try:
        jobs = read_pilot_jobs(args.manifest, args.steps, args.repetition, args.prompt_count, model=args.model)
        run_pilot(jobs, args.output, args.cache_dir, args.manifest)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f'Pilot failed: {exc}\n')


if __name__ == '__main__':
    main()
