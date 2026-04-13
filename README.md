# BiasAudit-Bench

BiasAudit-Bench is a toolkit-first, open-source framework for reproducible diversity and fairness auditing in text-to-image generation.

It is designed to help researchers move from one-off analysis toward a configurable auditing workflow that can be reused across prompts, model families, and experimental settings. The toolkit supports:

- balanced bootstrap diversity evaluation
- scale-dependent k-ablation analysis
- empirical significance testing with Benjamini-Hochberg correction
- stratified demographic diversity analysis
- automated reporting and artifact generation

## What It Shows

BiasAudit-Bench can surface several kinds of evidence from a generation corpus:

- whether diversity changes as projection scale changes
- where one model becomes more diverse than another under matched resampling
- which demographic slices are concentrated or underrepresented
- how stable subgroup conclusions are under small-count or noisy buckets
- how benchmark outputs can be converted into reproducible tables, figures, and summaries

The exact findings depend on the model, prompts, and dataset you plug into the pipeline. The repository is intentionally data-agnostic so it can be reused beyond the original SD1.5 vs SDXL study.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

## CLI

```bash
biasaudit-bench validate --root .
biasaudit-bench report --root . --out-dir benchmark_dist

# Universal bridge to all bundled pipeline stages
biasaudit-bench stages
biasaudit-bench run --stage ablate-k -- --k-values 2 3 5 8 10 16 24
```

### Full Workflow Commands

```bash
# 1) Generation engine
biasaudit-bench generate --model sdxl --num-images 1000 --output-dir generated_faces_sdxl

# 2) Subspace computation
biasaudit-bench subspace

# 3) Feature extraction / proxy annotation
biasaudit-bench extract-features --image-dir generated_faces_sdxl --output-features sdxl_face_features.npz
biasaudit-bench annotate --image-dir generated_faces_sdxl --output-csv sdxl_face_demographics.csv --output-features sdxl_face_features.npz --backend clip

# 4) Balanced bootstrap + k-ablation + BH significance
biasaudit-bench ablate-k --p-dir step8_outputs --repeats 300 --sample-size 100
biasaudit-bench test-significance --p-dir step8_outputs --repeats 300 --sample-size 100

# 5) Proxy fairness auditing + figures + follow-up evidence
biasaudit-bench fairness-audit --demographics-csv sdxl_face_demographics.csv --features-npz sdxl_face_features.npz
biasaudit-bench make-figures
biasaudit-bench followup --out-dir step20_followup

# 6) Optional vision API annotation (OpenAI-compatible endpoint)
biasaudit-bench annotate --image-dir generated_faces_sdxl --output-csv sdxl_face_demographics_api.csv --output-features sdxl_face_features_api.npz --backend openai_compat --model-id your-vision-model --api-base-url https://your-vision-api.example/v1 --api-key-env VISION_API_KEY

# 7) Benchmark manifest
biasaudit-bench report --root . --out-dir benchmark_dist
```

### Pipeline Mode (YAML/JSON)

Use one config file to run a full end-to-end workflow:

```bash
biasaudit-bench pipeline --config pipeline_config.example.yaml
```

Example `pipeline_config.yaml`:

```yaml
stages:
	- subspace
	- annotate
	- ablate-k
	- test-significance
	- make-figures
	- followup
	- report

annotation:
	image_dir: generated_faces_sdxl
	output_csv: sdxl_face_demographics.csv
	output_features: sdxl_face_features.npz
	backend: clip
	max_images: 1000

subspace:
	prompt_path: gemini_facial_prompts.txt
	output_dir: subspace_output
	k: 5
	model_id: openai/clip-vit-base-patch32
	batch_size: 256
	seed: 42

ablation:
	p_dir: step8_outputs
	k_values: [2, 3, 5, 8, 10, 16, 24]
	repeats: 300
	sample_size: 100
	seed: 42

significance:
	p_dir: step8_outputs
	k_values: [2, 3, 5, 8, 10, 16, 24]
	repeats: 300
	sample_size: 100
	seed: 42

figures:
	out_dir: step16_figures

followup:
	out_dir: step20_followup

report:
	out_dir: benchmark_dist
```

Compatibility mode is also supported:

```bash
python biasaudit.py validate --root .
python biasaudit.py report --root . --out-dir benchmark_dist
```

The report command writes:

- `benchmark_dist/benchmark_manifest.json`
- `benchmark_dist/benchmark_summary.md`

## Expected Output Artifacts

This repository does not ship with precomputed benchmark outputs. Instead, the toolkit generates them when you run the pipeline on your own data.

- Stages: image annotation, stratified diversity, diversity-fairness trade-off, insight generation, balanced evaluation, significance testing, figure generation, follow-up analysis
- Stages: image annotation, stratified diversity, diversity-fairness trade-off, balanced evaluation, significance testing, figure generation, follow-up analysis
- Results: `step14_balanced_k_results.csv`, `step15_significance_table.csv`, `step15_significance_report.md`
- Figures: `step16_figures/fig1_diversity_crossover.png`, `step16_figures/fig2_bootstrap_violin.png`, `step16_figures/fig3_intersectional_heatmap.png`

These outputs are produced by the pipeline and will be written into your working directory when you run the relevant commands.

## Limitations

BiasAudit-Bench is a measurement toolkit, not a ground-truth fairness oracle.

- Proxy demographic labels are approximate and should be treated as audit signals rather than absolute truth.
- Results depend on the quality and representativeness of the prompts, image corpus, and feature extractor.
- Sparse subgroups can produce high-variance estimates, so small buckets should be interpreted cautiously.
- External vision APIs (OpenAI-compatible) require valid credentials and network access.
- Large diffusion models may require GPU resources and substantial local storage, even when caching is enabled.

The toolkit is intended to make these limitations visible, not to hide them behind a single score.

## Quick Release

```bash
git init
git add .
git commit -m "feat: BiasAudit-Bench initial release"
git branch -M main
gh auth login
gh repo create BiasAudit-Bench --source . --remote origin --private --push
```
