# Diversity Audit Lab

A capstone research prototype for investigating diversity degradation in few-step diffusion models.

## Round 2 pilot analysis

[Reproduce the measurements](round2/README.md) or inspect [prompt scores](round2/metrics.csv), [bandwidth checks](round2/sensitivity.csv), [timings](round2/timing.csv) and [experiment plans](round2/plans/). The scripts reuse the 81 archived PNGs. The complete main experiment is pending.

The completed six-setting GPU pilot contains 3,240 verified PNG records. See [benchmark results](round2/gpu_pilot/verified_summary.csv), [budget decision](round2/gpu_pilot/budget.json), and [reproducible GPU workflow](round2/README.md). The 300-prompt main scope is selected (48,600 production outputs).

## Round 1 materials

- [Revised project proposal](output/pdf/Armin_Salman_Capstone_Revised_Proposal_3_Pages.pdf)
- [Round 1 progress report](output/pdf/Armin_Salman_Round_1_Progress_Report.pdf)
- [Code and evidence archive](output/Armin_Salman_Round_1_Code_and_Evidence.zip)

## Prepare the research manifests

Download the [COCO 2017 train/val annotations](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip) and save the archive under `data/coco/`. The planner uses `annotations/captions_val2017.json` directly from the archive. COCO annotations are provided by the [COCO Consortium under CC BY 4.0](https://cocodataset.org/dataset/termsofuse.htm).

```powershell
python -m src.experiment data/coco/annotations_trainval2017.zip data/plans/coco-val2017-300 --master-seed 20261202 --main-count 300
```

The planner writes `reference.csv` with the 5,000 image IDs and filenames, and separate `pilot.csv` and `main.csv` generation plans. The reference images themselves are a separate download. The six conditions share a caption and the same nine seeds per prompt and repetition. The planner orders prompt IDs by a seeded SHA-256 rank, reserves the first 20 for the pilot, and chooses the lowest-ID nonempty caption for each image. `plan.json` records the master seed, counts and SHA-256 of the caption source. To materialize the proposal's 150-prompt fallback, use `--main-count 150` and a different output directory. The fallback keeps the same pilot and the first 150 ranked main prompts. Choose the main sample size after measuring the pilot and before generating main outputs.

## Run an SD-Turbo GPU pilot subset

These commands use a separate Python 3.13 environment with CUDA PyTorch for the RTX 3070 Ti. The first run downloads [Stability AI's SD-Turbo checkpoint](https://huggingface.co/stabilityai/sd-turbo) at the pinned revision recorded in `src/pilot.py`.

```powershell
py -3.13 -m venv data/pilot-venv
.\data\pilot-venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.\data\pilot-venv\Scripts\python.exe -m pip install 'diffusers>=0.35,<0.38' 'transformers>=4.55,<5' 'accelerate>=1,<2' 'Pillow>=10.4,<13'
$env:HF_HOME = Join-Path $PWD 'data/huggingface'
.\data\pilot-venv\Scripts\python.exe -m src.pilot data/plans/coco-val2017-300/pilot.csv data/pilot/turbo-1step --steps 1
.\data\pilot-venv\Scripts\python.exe -m src.pilot data/plans/coco-val2017-300/pilot.csv data/pilot/turbo-4steps --steps 4
```

Each command uses one pilot prompt, nine seeds and the first repetition by default. Outputs include PNGs, `measurements.csv` with synchronized inference times, actual UNet forward passes, and PyTorch peak allocated and reserved VRAM, and `run.json` with the scheduler, checkpoint, package versions and manifest checksum. Time to download or load the model is recorded separately from per-image inference. The first inference is flagged to account for startup overhead. Use a new output directory for each run.

## Run the paired SD 2.1 base condition and Stage A copy control

Use the same pilot plan and the same prompt count in all three runs. Use `--prompt-count 3` on both SD-Turbo commands above to match this example. The 25-step baseline uses the pinned [SD 2.1-base checkpoint mirror](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/tree/4e63672c03103b6c636b8fb4119ba982469b2955), with a fixed second-order DPM-Solver++ scheduler and CFG 7.5. This checkpoint is a family-level baseline for SD-Turbo.

```powershell
.\data\pilot-venv\Scripts\python.exe -m src.pilot data/plans/coco-val2017-300/pilot.csv data/pilot/sd21-25steps --model sd21 --steps 25 --prompt-count 3
.\data\pilot-venv\Scripts\python.exe -m src.intervention data/pilot/sd21-25steps data/pilot/stage-a-exact --intervention-seed 20261202
```

The control records each output slot's source image in `mapping.csv`. It preserves nine slots per prompt and draws an anchor and replacement set separately for each nonzero level. `summary.csv` counts distinct RGB pixel digests within each prompt and level, including the untouched control. The source PNGs are reused through the mapping.

## Scientific limitations

The GPU pilot measures runtime, VRAM use, and UNet forward passes. The Stage A control counts exact RGB-pixel duplicates. These checks do not measure perceptual similarity or generation quality, establish mode dropping, or test statistical significance. Round 2 adds DINOv2 Vendi and LPIPS on three pilot prompts. FID, CLIPScore and Coverage remain pending.

## Validation

```powershell
python -m unittest discover -s tests -v
```

Five-week implementation plan: [docs/ROADMAP.md](docs/ROADMAP.md).
