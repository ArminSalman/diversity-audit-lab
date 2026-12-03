# Diversity Audit Lab

A capstone research prototype for investigating diversity degradation in few-step diffusion models.

## Round 1 materials

- [Revised project proposal](output/pdf/Armin_Salman_Capstone_Revised_Proposal_3_Pages.pdf)
- [Round 1 progress report](output/pdf/Armin_Salman_Round_1_Progress_Report.pdf)
- [Code and evidence archive](output/Armin_Salman_Round_1_Code_and_Evidence.zip)

## Run the application

With Python 3.10+ installed, run these commands from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address displayed in the terminal. Streamlit applies its default per-file upload limit. A future version should use disk-based batch processing for large research datasets.

## Inputs

Manifest CSV: `model,steps,prompt_id,seed,filename`, with an optional `prompt` column.
Every filename and model/steps/prompt/seed record must be unique. Uploaded image filenames must match the manifest.

Metrics CSV: `model,steps` and at least one of `fid,clip_score,coverage,vendi,lpips`. Provide one row per model/steps condition. Only compare results calculated using the same experimental protocol.

## Scientific limitations

This version does not calculate research metrics. Duplicate detection measures exact pixel equality after RGB conversion; it does not establish perceptual similarity, mode dropping, or generation quality. CSV charts are not statistical significance tests. No demo metrics or fabricated scores are included.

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

Each command uses one pilot prompt, nine seeds and the first repetition by default. Outputs include PNGs, `measurements.csv` with synchronized inference times, actual UNet forward passes, and PyTorch peak allocated and reserved VRAM, and `run.json` with the scheduler, checkpoint, package versions and manifest checksum. Time to download or load the model is recorded separately from per-image inference. The first inference is flagged to account for startup overhead. Use a new output directory for each run. A dashboard upload should contain the images and measurement rows from a single repetition.

## Run the paired SD 2.1 base condition and Stage A copy control

Use the same pilot plan and the same prompt count in all three runs. Use `--prompt-count 3` on both SD-Turbo commands above to match this example. The 25-step baseline uses the pinned [SD 2.1-base checkpoint mirror](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/tree/4e63672c03103b6c636b8fb4119ba982469b2955), with a fixed second-order DPM-Solver++ scheduler and CFG 7.5. This checkpoint is a family-level baseline for SD-Turbo.

```powershell
.\data\pilot-venv\Scripts\python.exe -m src.pilot data/plans/coco-val2017-300/pilot.csv data/pilot/sd21-25steps --model sd21 --steps 25 --prompt-count 3
.\data\pilot-venv\Scripts\python.exe -m src.intervention data/pilot/sd21-25steps data/pilot/stage-a-exact --intervention-seed 20261202
```

The control records each output slot's source image in `mapping.csv`. It preserves nine slots per prompt and draws an anchor and replacement set separately for each nonzero level. `summary.csv` counts distinct RGB pixel digests within each prompt and level, including the untouched control. The source PNGs are reused through the mapping.

## Validation

```powershell
python -m unittest discover -s tests -v
```

Five-week implementation plan: [docs/ROADMAP.md](docs/ROADMAP.md).
