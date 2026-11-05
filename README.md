# Diversity Audit Lab

A capstone research prototype for investigating diversity degradation in few-step diffusion models.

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

## Validation

```powershell
python -m unittest discover -s tests -v
```

Five-week implementation plan: [docs/ROADMAP.md](docs/ROADMAP.md).
