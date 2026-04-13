from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

from .runtime import (
    annotate_demographics as rt_annotate_demographics,
    build_subspace as rt_build_subspace,
    extract_clip_features as rt_extract_clip_features,
    generate_images as rt_generate_images,
    list_stages as rt_list_stages,
    run_ablation as rt_run_ablation,
    run_fairness_audit as rt_run_fairness_audit,
    run_figures as rt_run_figures,
    run_followup as rt_run_followup,
    run_significance as rt_run_significance,
)


def resolve_pipeline_root(pipeline_root: str | None) -> Path:
    if pipeline_root:
        return Path(pipeline_root).resolve()
    return Path.cwd().resolve()


def run_generation(model: str, pipeline_root: Path, num_images: int, output_dir: str) -> None:
    del pipeline_root
    rt_generate_images(model=model, output_dir=output_dir, num_images=num_images)


def run_build_subspace(
    pipeline_root: Path,
    prompt_path: str,
    output_dir: str,
    k: int,
    model_id: str,
    batch_size: int,
    seed: int,
) -> None:
    del pipeline_root
    rt_build_subspace(
        prompt_path=prompt_path,
        output_dir=output_dir,
        k=k,
        model_id=model_id,
        batch_size=batch_size,
        seed=seed,
    )


def run_extract_features(pipeline_root: Path, image_dir: str, output_features: str, max_images: int) -> None:
    del pipeline_root
    features = rt_extract_clip_features(image_dir=image_dir, max_images=max_images)
    Path(output_features).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)

    import numpy as np

    np.savez(output_features, features=features)
    print(f"Saved CLIP features to {output_features} shape={features.shape}")


def run_annotation(
    pipeline_root: Path,
    image_dir: str,
    output_csv: str,
    output_features: str,
    backend: str,
    max_images: int,
    model_id: str,
    api_base_url: str,
    api_key_env: str,
) -> None:
    del pipeline_root
    rt_annotate_demographics(
        image_dir=image_dir,
        output_csv=output_csv,
        output_features=output_features,
        backend=backend,
        max_images=max_images,
        model_id=model_id,
        api_base_url=api_base_url,
        api_key_env=api_key_env,
    )


def run_ablation_stage(
    pipeline_root: Path,
    p_dir: str,
    sd15_features: str,
    sdxl_features: str,
    real_features: str,
    k_values: List[int],
    repeats: int,
    sample_size: int,
    seed: int,
    out_csv: str,
    out_md: str,
) -> None:
    del pipeline_root
    rt_run_ablation(
        p_dir=p_dir,
        sd15_features=sd15_features,
        sdxl_features=sdxl_features,
        real_features=real_features,
        k_values=k_values,
        repeats=repeats,
        sample_size=sample_size,
        seed=seed,
        out_csv=out_csv,
        out_md=out_md,
    )


def run_ablation(
    pipeline_root: Path,
    p_dir: str,
    sd15_features: str,
    sdxl_features: str,
    real_features: str,
    k_values: List[int],
    repeats: int,
    sample_size: int,
    seed: int,
    out_csv: str,
    out_md: str,
) -> None:
    run_ablation_stage(
        pipeline_root=pipeline_root,
        p_dir=p_dir,
        sd15_features=sd15_features,
        sdxl_features=sdxl_features,
        real_features=real_features,
        k_values=k_values,
        repeats=repeats,
        sample_size=sample_size,
        seed=seed,
        out_csv=out_csv,
        out_md=out_md,
    )


def run_significance_stage(
    pipeline_root: Path,
    p_dir: str,
    sd15_features: str,
    sdxl_features: str,
    real_features: str,
    k_values: List[int],
    repeats: int,
    sample_size: int,
    seed: int,
    out_summary: str,
    out_replicates: str,
    out_md: str,
) -> None:
    del pipeline_root
    rt_run_significance(
        p_dir=p_dir,
        sd15_features=sd15_features,
        sdxl_features=sdxl_features,
        real_features=real_features,
        k_values=k_values,
        sample_size=sample_size,
        repeats=repeats,
        seed=seed,
        out_summary=out_summary,
        out_replicates=out_replicates,
        out_md=out_md,
    )


def run_significance(
    pipeline_root: Path,
    p_dir: str,
    sd15_features: str,
    sdxl_features: str,
    real_features: str,
    k_values: List[int],
    repeats: int,
    sample_size: int,
    seed: int,
    out_summary: str,
    out_replicates: str,
    out_md: str,
) -> None:
    run_significance_stage(
        pipeline_root=pipeline_root,
        p_dir=p_dir,
        sd15_features=sd15_features,
        sdxl_features=sdxl_features,
        real_features=real_features,
        k_values=k_values,
        repeats=repeats,
        sample_size=sample_size,
        seed=seed,
        out_summary=out_summary,
        out_replicates=out_replicates,
        out_md=out_md,
    )


def run_fairness_audit_stage(
    pipeline_root: Path,
    demographics_csv: str,
    features_npz: str,
    out_csv: str,
    out_summary: str,
) -> None:
    del pipeline_root
    rt_run_fairness_audit(
        demographics_csv=demographics_csv,
        features_npz=features_npz,
        out_csv=out_csv,
        out_summary=out_summary,
    )


def run_fairness_audit(
    pipeline_root: Path,
    demographics_csv: str,
    features_npz: str,
    out_csv: str,
    out_summary: str,
) -> None:
    run_fairness_audit_stage(
        pipeline_root=pipeline_root,
        demographics_csv=demographics_csv,
        features_npz=features_npz,
        out_csv=out_csv,
        out_summary=out_summary,
    )


def run_figures_stage(
    pipeline_root: Path,
    step15_summary: str,
    step15_replicates: str,
    sd15_demographics: str,
    sdxl_demographics: str,
    out_dir: str,
) -> None:
    del pipeline_root
    rt_run_figures(
        step15_summary=step15_summary,
        step15_replicates=step15_replicates,
        sd15_demographics=sd15_demographics,
        sdxl_demographics=sdxl_demographics,
        out_dir=out_dir,
    )


def run_figures(
    pipeline_root: Path,
    step15_summary: str,
    step15_replicates: str,
    sd15_demographics: str,
    sdxl_demographics: str,
    out_dir: str,
) -> None:
    run_figures_stage(
        pipeline_root=pipeline_root,
        step15_summary=step15_summary,
        step15_replicates=step15_replicates,
        sd15_demographics=sd15_demographics,
        sdxl_demographics=sdxl_demographics,
        out_dir=out_dir,
    )


def run_followup_stage(
    pipeline_root: Path,
    replicates: str,
    significance: str,
    sd15_demo: str,
    sdxl_demo: str,
    out_dir: str,
) -> None:
    del pipeline_root
    rt_run_followup(
        replicates=replicates,
        significance=significance,
        sd15_demo=sd15_demo,
        sdxl_demo=sdxl_demo,
        out_dir=out_dir,
    )


def run_followup(pipeline_root: Path, out_dir: str) -> None:
    run_followup_stage(
        pipeline_root=pipeline_root,
        replicates="step15_bootstrap_replicates.csv",
        significance="step15_significance_table.csv",
        sd15_demo="sd15_face_demographics.csv",
        sdxl_demo="sdxl_face_demographics.csv",
        out_dir=out_dir,
    )


def list_step_scripts(pipeline_root: Path) -> List[str]:
    del pipeline_root
    return rt_list_stages()


def _build_stage_parser(stage: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"biasaudit-bench run {stage}", add_help=False)

    if stage == "generate":
        parser.add_argument("--model", choices=["sd15", "sdxl"], required=True)
        parser.add_argument("--num-images", type=int, default=1000)
        parser.add_argument("--output-dir", default="generated_faces")
        return parser

    if stage == "subspace":
        parser.add_argument("--prompt-path", default="gemini_facial_prompts.txt")
        parser.add_argument("--output-dir", default="subspace_output")
        parser.add_argument("--k", type=int, default=5)
        parser.add_argument("--model-id", default="openai/clip-vit-base-patch32")
        parser.add_argument("--batch-size", type=int, default=256)
        parser.add_argument("--seed", type=int, default=42)
        return parser

    if stage == "extract-features":
        parser.add_argument("--image-dir", required=True)
        parser.add_argument("--output-features", required=True)
        parser.add_argument("--max-images", type=int, default=1000)
        return parser

    if stage == "annotate":
        parser.add_argument("--image-dir", required=True)
        parser.add_argument("--output-csv", required=True)
        parser.add_argument("--output-features", required=True)
        parser.add_argument("--backend", choices=["clip", "openai_compat"], default="clip")
        parser.add_argument("--max-images", type=int, default=1000)
        parser.add_argument("--model-id", default="vision-model")
        parser.add_argument("--api-base-url", default="https://your-vision-api.example/v1")
        parser.add_argument("--api-key-env", default="VISION_API_KEY")
        return parser

    if stage == "ablate-k":
        parser.add_argument("--p-dir", default="step8_outputs")
        parser.add_argument("--sd15-features", default="sd15_face_features.npz")
        parser.add_argument("--sdxl-features", default="sdxl_face_features.npz")
        parser.add_argument("--real-features", default="real_face_features.npz")
        parser.add_argument("--k-values", nargs="+", type=int, default=[2, 3, 5, 8, 10, 16, 24])
        parser.add_argument("--repeats", type=int, default=300)
        parser.add_argument("--sample-size", type=int, default=100)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--out-csv", default="step14_balanced_k_results.csv")
        parser.add_argument("--out-md", default="step14_balanced_k_summary.md")
        return parser

    if stage == "test-significance":
        parser.add_argument("--p-dir", default="step8_outputs")
        parser.add_argument("--sd15-features", default="sd15_face_features.npz")
        parser.add_argument("--sdxl-features", default="sdxl_face_features.npz")
        parser.add_argument("--real-features", default="real_face_features.npz")
        parser.add_argument("--k-values", nargs="+", type=int, default=[2, 3, 5, 8, 10, 16, 24])
        parser.add_argument("--repeats", type=int, default=300)
        parser.add_argument("--sample-size", type=int, default=100)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--out-summary", default="step15_significance_table.csv")
        parser.add_argument("--out-replicates", default="step15_bootstrap_replicates.csv")
        parser.add_argument("--out-md", default="step15_significance_report.md")
        return parser

    if stage == "fairness-audit":
        parser.add_argument("--demographics-csv", required=True)
        parser.add_argument("--features-npz", required=True)
        parser.add_argument("--out-csv", default="step11_stratified_vendi.csv")
        parser.add_argument("--out-summary", default="step11_stratified_summary.md")
        return parser

    if stage == "make-figures":
        parser.add_argument("--step15-summary", default="step15_significance_table.csv")
        parser.add_argument("--step15-replicates", default="step15_bootstrap_replicates.csv")
        parser.add_argument("--sd15-demographics", default="sd15_face_demographics.csv")
        parser.add_argument("--sdxl-demographics", default="sdxl_face_demographics.csv")
        parser.add_argument("--out-dir", default="step16_figures")
        return parser

    if stage == "followup":
        parser.add_argument("--replicates", default="step15_bootstrap_replicates.csv")
        parser.add_argument("--significance", default="step15_significance_table.csv")
        parser.add_argument("--sd15-demo", default="sd15_face_demographics.csv")
        parser.add_argument("--sdxl-demo", default="sdxl_face_demographics.csv")
        parser.add_argument("--out-dir", default="step20_followup")
        return parser

    raise ValueError(f"Unknown stage: {stage}")


def run_named_step(pipeline_root: Path, step_script: str, passthrough_args: Sequence[str]) -> None:
    del pipeline_root
    script = step_script.strip()
    stage_aliases = {
        "build-subspace": "subspace",
        "step0_generate_images.py": "generate",
        "step2_build_pca_subspace.py": "subspace",
        "step8_k_bootstrap_eval.py": "ablate-k",
        "step10_classify_demographic_attrs.py": "annotate",
        "step11_stratified_vendi_by_demographics.py": "fairness-audit",
        "step14_balanced_k_eval_fast.py": "ablate-k",
        "step15_significance_bh.py": "test-significance",
        "step16_make_figures.py": "make-figures",
        "step20_followup_analyses.py": "followup",
    }

    stage = stage_aliases.get(script, script)
    if stage not in rt_list_stages():
        raise FileNotFoundError(f"No packaged stage matched: {step_script}")

    parser = _build_stage_parser(stage)
    args = parser.parse_args(list(passthrough_args))

    if stage == "generate":
        run_generation(args.model, Path.cwd(), args.num_images, args.output_dir)
    elif stage == "subspace":
        run_build_subspace(Path.cwd(), args.prompt_path, args.output_dir, args.k, args.model_id, args.batch_size, args.seed)
    elif stage == "extract-features":
        run_extract_features(Path.cwd(), args.image_dir, args.output_features, args.max_images)
    elif stage == "annotate":
        run_annotation(Path.cwd(), args.image_dir, args.output_csv, args.output_features, args.backend, args.max_images, args.model_id, args.api_base_url, args.api_key_env)
    elif stage == "ablate-k":
        run_ablation_stage(Path.cwd(), args.p_dir, args.sd15_features, args.sdxl_features, args.real_features, args.k_values, args.repeats, args.sample_size, args.seed, args.out_csv, args.out_md)
    elif stage == "test-significance":
        run_significance_stage(Path.cwd(), args.p_dir, args.sd15_features, args.sdxl_features, args.real_features, args.k_values, args.repeats, args.sample_size, args.seed, args.out_summary, args.out_replicates, args.out_md)
    elif stage == "fairness-audit":
        run_fairness_audit_stage(Path.cwd(), args.demographics_csv, args.features_npz, args.out_csv, args.out_summary)
    elif stage == "make-figures":
        run_figures_stage(Path.cwd(), args.step15_summary, args.step15_replicates, args.sd15_demographics, args.sdxl_demographics, args.out_dir)
    elif stage == "followup":
        run_followup_stage(Path.cwd(), args.replicates, args.significance, args.sd15_demo, args.sdxl_demo, args.out_dir)
    else:
        raise ValueError(f"Unsupported stage: {stage}")


def load_workflow_config(path: Path) -> Dict[str, object]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)

    try:
        import yaml  # type: ignore
    except Exception as exc:
        raise RuntimeError("YAML config requires pyyaml. Install with: pip install pyyaml") from exc

    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("Config root must be a mapping")
    return data
