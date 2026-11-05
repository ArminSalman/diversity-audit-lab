# Five-week implementation plan

1. **Infrastructure and pilot:** Build the dashboard, manifest contract, and data records. Then measure GPU/VRAM usage and generation time using 20–50 prompts × 9 seeds. Deliverable: a working pilot and measured compute budget.
2. **Reference data and controlled experiments:** Create a separate reference split. Implement global cluster dropping and intra-prompt duplication protocols. Do not describe the intervention rate as the actual percentage of diversity loss. Deliverable: reproducible Stage A experiments.
3. **Model experiments and metric engines:** Generate LCM and SD-Turbo outputs using fixed prompts and seeds. Cache Inception/CLIP/DINO features and integrate validated metric implementations. Deliverable: real results for each model/step condition.
4. **Statistics:** Implement prompt-level paired bootstrap, confidence intervals, metric direction conflicts, and selected ablation experiments. Deliverable: plots with uncertainty estimates.
5. **Submission:** Complete the report, code documentation, a small reproducibility experiment, and presentation. Reserve the final two days for corrections.

## Experiment logging contract

For each generation run, record the model identifier/revision, scheduler, step count, measured NFE, guidance scale, resolution, prompt, seed, package versions, and elapsed time. For each metric report, record the reference pool, sample size, backbone, preprocessing, and neighborhood parameter.

## Priorities

Core scope: Two degradation protocols; reference/LCM/SD-Turbo comparisons; FID/CLIP/Coverage/Vendi/LPIPS; and confidence intervals.

Extended scope: Precision/Recall/Density, all backbone comparisons, CFG ablations, and sample-size ablations.

## Hardware and open decisions

User-reported GPU: NVIDIA RTX 3070 Ti with approximately 8 GB VRAM. The initial pilot will verify actual VRAM capacity and measure single-image generation, suitable resolution, and runtime. Load models sequentially and run generation and feature extraction in separate stages. Choose the full experiment size based on the pilot results; do not transfer the proposal's runtime estimate for a 24 GB GPU to this card.

Confirm daily availability, submission date, and the supervisor's required experiment scope before the initial pilot. The full grid of 8 conditions × 2,000 prompts × 9 seeds requires 144,000 images, excluding CFG variations.
