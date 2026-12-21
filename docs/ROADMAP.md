# Five-week implementation plan

1. **Infrastructure and pilot:** Prepare the COCO job manifests and measure VRAM and timing for the 20 reserved prompts × 9 seeds × 3 repetitions across the six conditions. Deliverable: a working pilot and measured compute budget.
2. **Reference data and controlled experiments:** Index the fixed 5,000-image COCO 2017 validation reference pool. Implement separate SwAV clustering for global interventions and exact/near duplicate protocols within prompts. Deliverable: reproducible Stage A experiments with recorded intervention levels and actual removed mass.
3. **Model experiments and metric engines:** Generate LCM and SD-Turbo outputs using fixed prompts and seeds. Cache Inception/CLIP/DINO features and integrate validated metric implementations. Deliverable: real results for each model/step condition.
4. **Statistics:** Implement prompt-level paired bootstrap, confidence intervals, metric direction conflicts, and selected ablation experiments. Deliverable: plots with uncertainty estimates.
5. **Submission:** Complete the report, code documentation, a small reproducibility experiment, and presentation. Reserve the final two days for corrections.

## Experiment logging contract

For each generation run, record the model identifier/revision, scheduler, step count, measured NFE, guidance scale, resolution, prompt, seed, package versions, and elapsed time. For each metric report, record the reference pool, sample size, backbone, preprocessing, and neighborhood parameter.

## Priorities

Core scope: Two degradation protocols; reference/LCM/SD-Turbo comparisons; FID/CLIP/Coverage/Vendi/LPIPS; and confidence intervals.

Extended scope: Precision/Recall/Density, all backbone comparisons, CFG ablations, and sample-size ablations.

## Hardware and open decisions

`nvidia-smi` reported an NVIDIA GeForce RTX 3070 Ti Laptop GPU with 8,192 MiB VRAM. The pilot measures per-image inference time and VRAM at 512 × 512, batch size 1. Load models sequentially and run generation and feature extraction in separate stages.

The reviewed proposal used 4,000 main images and 120 pilot images. The expanded Round 1 plan uses 3,240 pilot outputs and up to 48,600 main outputs across six conditions. See [Round 2](../round2/README.md) for the design amendment and timing gate. The completed six-setting pilot measured 1.08 GPU-hours and projects 16.10 hours for 48,600 production outputs. Including the 20-hour metric reserve and 20% contingency, the 44.61-hour estimate is within the 119.1-hour ceiling. Select 300 main prompts. All pinned weight hashes matched and GPU validation passed. Drop extra guidance settings before secondary neighborhood and backbone sweeps. The main experiment and global metric timing remain pending.
