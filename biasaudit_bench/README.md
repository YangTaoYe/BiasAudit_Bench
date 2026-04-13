# BiasAudit-Bench

BiasAudit-Bench is a lightweight open-source toolkit for diversity and fairness auditing in text-to-image generation.

It ships with its own bundled pipeline scripts, so the package can run without pointing at the original Term 2 workspace layout. The benchmark is focused on:

- balanced bootstrap diversity evaluation
- scale-dependent k-ablation analysis
- empirical significance testing with Benjamini-Hochberg correction
- stratified demographic diversity analysis
- publication-ready figures and summary artifacts

## Install

```bash
pip install -e .
```

## CLI

```bash
biasaudit-bench validate --root .
biasaudit-bench report --root . --out-dir benchmark_dist
biasaudit-bench build-subspace
biasaudit-bench stages
```

The report command writes:

- `benchmark_dist/benchmark_manifest.json`
- `benchmark_dist/benchmark_summary.md`

## Core Benchmark Artifacts

- `step14_balanced_k_results.csv`
- `step15_significance_table.csv`
- `step15_significance_report.md`
- `step16_figures/`

This package repository includes the bundled pipeline scripts and sample benchmark artifacts so external users can run validation immediately.

## What It Shows

The benchmark captures a scale-dependent crossover: SDXL is stronger at low-k coarse diversity, while SD15 is stronger at high-k fine-grained diversity. The real-face baseline stays above both generated-model curves in the audited setting.

## Limitations

- The current release is tied to a CLIP/PCA-based evaluation stack.
- Demographic labels are model-generated proxy labels, not ground-truth annotations.
- The benchmark should be rerun when generation settings, prompts, or model checkpoints change.
