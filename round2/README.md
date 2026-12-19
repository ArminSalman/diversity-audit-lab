# Round 2 pilot analysis

The three prompts and first seed bank are excluded from production. All 81 images are in the Round 1 evidence archive. Each prompt contributes nine images per setting. Results are descriptive.

## Reproduce from a checkout

Use Python 3.12 and run the commands below from round2/. The standalone evidence package includes the same archive in its own folder. In that case, set the archive path to ./Armin_Salman_Round_1_Code_and_Evidence.zip.

    python -m pip install -r requirements.txt
    python restore_plans.py ../output/Armin_Salman_Round_1_Code_and_Evidence.zip
    python fetch_models.py
    python metrics.py ../output/Armin_Salman_Round_1_Code_and_Evidence.zip
    python verify.py ../output/Armin_Salman_Round_1_Code_and_Evidence.zip
    python plot.py

The downloader needs curl and access to Hugging Face. Torchvision downloads AlexNet on first use. Model licenses remain with the providers. The plot uses Arial on Windows. The verification script uses only NumPy, Pillow and the standard library with features.npz in the evidence ZIP. Running metrics.py recreates that cache. Off-block LPIPS entries are unused. Each 9 by 9 diagonal block corresponds to one prompt and setting. The script checks all 24 rows against an independent NumPy calculation. The plotted figure uses the 18 SD 2.1 groups. Original settings share the same DINOv2 bandwidth of 0.9276622042631066.

## Results and scope

- metrics.csv records normalized Vendi and mean LPIPS. sensitivity.csv varies only the RBF bandwidth. controls.csv records equal-pair counts and descriptive pixel differences. timing.csv excludes warm-up and two documented resume events only from timing.
- The reviewed plan used 100 prompts, five seeds, two banks and four conditions. The expanded Round 1 design uses 300 prompts, nine seeds, three banks and six settings for more caption coverage, 36 pairs, independent repetition and within-model step comparisons. The 20-prompt pilot has 3,240 planned slots. The 48,600 main slots are planned, with 24,300 if the projected complete workload including 20% reserve exceeds 119.1 GPU-hours. Production has not been reported.
- plans/ holds both small plan configurations. The archived pilot and 5,000-row real reference index are restored by restore_plans.py. The root README explains how to regenerate the main CSV from COCO annotations.
- Optional local compatibility test. Run python fetch_models.py --smoke and python smoke_test.py to generate one CPU image per SD 1.5 and LCM setting. This requires several GB of storage and RAM. It uses a fixed benign cat caption for local auditing only. These outputs are excluded from the metric tables.
