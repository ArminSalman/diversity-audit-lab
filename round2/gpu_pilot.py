"""Resumable, offline six-condition GPU pilot from the frozen COCO manifest."""
import csv
import ctypes
import gc
import hashlib
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter, time

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "plans/coco-val2017-300/pilot.csv"
OUT = ROOT / "gpu_pilot"
SETTINGS = [
    ("sd15", 25, "sd15"), ("lcm-lora-sd15", 2, "sd15"),
    ("lcm-lora-sd15", 4, "sd15"), ("sd21", 25, "sd21"),
    ("sd-turbo", 1, "turbo"), ("sd-turbo", 4, "turbo"),
]

def gpu_status():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,driver_version,name", "--format=csv,noheader"],
        text=True).strip()

def main():
    import torch
    from diffusers import AutoPipelineForText2Image, DPMSolverMultistepScheduler, LCMScheduler
    from PIL import Image
    from importlib.metadata import version
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    # Confirm actual kernel execution before loading files.
    assert torch.ones(32, device="cuda").sum().item() == 32
    OUT.mkdir(exist_ok=True)
    with MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        jobs = list(csv.DictReader(handle))
    assert len(jobs) == 3240
    for model, steps, directory in SETTINGS:
        selected = [job for job in jobs if job["model"] == model and int(job["steps"]) == steps]
        assert len(selected) == 540
        dest = OUT / f"{model}-{steps}"
        dest.mkdir(exist_ok=True)
        images = dest / "images"
        images.mkdir(exist_ok=True)
        records = dest / "measurements.csv"
        completed = {}
        if records.exists():
            with records.open(newline="", encoding="utf-8") as handle:
                completed = {r["filename"]: r for r in csv.DictReader(handle)}
            for filename in completed:
                with Image.open(images / filename) as im:
                    assert im.size == (512, 512)
                    im.verify()
        if len(completed) == 540:
            continue
        start = perf_counter()
        kwargs = dict(variant="fp16", torch_dtype=torch.float16, local_files_only=True,
                      use_safetensors=True)
        if directory == "sd15":
            kwargs.update(safety_checker=None, feature_extractor=None)
        pipe = AutoPipelineForText2Image.from_pretrained(ROOT / directory, **kwargs)
        config = pipe.scheduler.config
        if model == "lcm-lora-sd15":
            pipe.load_lora_weights(ROOT / "lora", weight_name="pytorch_lora_weights.safetensors", local_files_only=True)
            pipe.scheduler = LCMScheduler.from_config(config)
        elif model in ("sd15", "sd21"):
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(config, algorithm_type="dpmsolver++",
                solver_order=2, solver_type="midpoint", use_karras_sigmas=False, thresholding=False,
                timestep_spacing="linspace", lambda_min_clipped=-1e15)
        pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        torch.cuda.synchronize()
        meta = dict(device=torch.cuda.get_device_name(), cuda=torch.version.cuda, gpu_status=gpu_status(),
                    packages={p: version(p) for p in ("torch", "diffusers", "transformers", "accelerate", "peft")},
                    scheduler=type(pipe.scheduler).__name__, scheduler_config=dict(pipe.scheduler.config),
                    manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                    load_seconds=perf_counter()-start, model=model, steps=steps)
        (dest / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        calls = 0
        def count(_module, _args):
            nonlocal calls
            calls += 1
        hook = pipe.unet.register_forward_pre_hook(count)
        with records.open("a", newline="", encoding="utf-8") as handle:
            writer = None
            first = True
            for job in selected:
                if job["filename"] in completed:
                    continue
                calls = 0
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                with torch.inference_mode():
                    image = pipe(job["prompt"], num_inference_steps=steps, guidance_scale=float(job["guidance_scale"]),
                        width=512, height=512, generator=torch.Generator(device="cuda").manual_seed(int(job["seed"]))).images[0]
                torch.cuda.synchronize()
                infer = perf_counter()-started
                path = images / job["filename"]
                tmp = path.with_suffix(".tmp")
                image.save(tmp, format="PNG")
                os.replace(tmp, path)
                save = perf_counter()-started-infer
                row = dict(job, inference_seconds=infer, save_seconds=save, first_image=first, denoiser_calls=calls,
                           peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                           gpu_status=gpu_status(), timestamp=time(), png_bytes=path.stat().st_size)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    if not completed:
                        writer.writeheader()
                writer.writerow(row)
                handle.flush()
                os.fsync(handle.fileno())
                completed[job["filename"]] = row
                first = False
                print(f"{model}/{steps} {len(completed)}/540 {infer:.3f}s", flush=True)
        hook.remove()
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Keep system awake only while the worker is running.
    if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
        raise OSError("Could not prevent sleep")
    try:
        main()
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
