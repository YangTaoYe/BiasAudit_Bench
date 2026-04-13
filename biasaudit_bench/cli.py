from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import build_benchmark_manifest, benchmark_summary_markdown, dump_manifest, validate_benchmark
from .workflow import (
    list_step_scripts,
    load_workflow_config,
    resolve_pipeline_root,
    run_ablation,
    run_annotation,
    run_build_subspace,
    run_extract_features,
    run_fairness_audit,
    run_figures,
    run_followup,
    run_generation,
    run_named_step,
    run_significance,
)


def main() -> None:
    parser = argparse.ArgumentParser(prog="biasaudit-bench", description="BiasAudit-Bench toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    report = sub.add_parser("report", help="Build a benchmark manifest and summary from existing artifacts")
    report.add_argument("--root", default=".", help="Repository or artifact root")
    report.add_argument("--out-dir", default="benchmark_dist", help="Directory to write manifest and summary")

    validate = sub.add_parser("validate", help="Validate benchmark artifacts are present")
    validate.add_argument("--root", default=".", help="Repository or artifact root")

    generate = sub.add_parser("generate", help="Generate images using the packaged image generator")
    generate.add_argument("--pipeline-root", default=".", help="Workspace root used for relative paths")
    generate.add_argument("--model", choices=["sd15", "sdxl"], required=True)
    generate.add_argument("--num-images", type=int, default=1000)
    generate.add_argument("--output-dir", default="generated_faces")

    subspace = sub.add_parser("build-subspace", aliases=["subspace"], help="Build CLIP human subspace projection matrix")
    subspace.add_argument("--pipeline-root", default=".", help="Workspace root used for relative paths")
    subspace.add_argument("--prompt-path", default="gemini_facial_prompts.txt")
    subspace.add_argument("--output-dir", default="subspace_output")
    subspace.add_argument("--k", type=int, default=5)
    subspace.add_argument("--model-id", default="openai/clip-vit-base-patch32")
    subspace.add_argument("--batch-size", type=int, default=256)
    subspace.add_argument("--seed", type=int, default=42)

    extract = sub.add_parser("extract-features", help="Extract CLIP image features into NPZ")
    extract.add_argument("--pipeline-root", default=".", help="Workspace root used for relative paths")
    extract.add_argument("--image-dir", required=True)
    extract.add_argument("--output-features", required=True)
    extract.add_argument("--max-images", type=int, default=1000)

    annotate = sub.add_parser("annotate", help="Classify demographic proxies and export features")
    annotate.add_argument("--pipeline-root", default=".", help="Workspace root used for relative paths")
    annotate.add_argument("--image-dir", required=True)
    annotate.add_argument("--output-csv", required=True)
    annotate.add_argument("--output-features", required=True)
    annotate.add_argument("--backend", choices=["clip", "openai_compat"], default="clip")
    annotate.add_argument("--max-images", type=int, default=1000)
    annotate.add_argument("--model-id", default="vision-model")
    annotate.add_argument("--api-base-url", default="https://your-vision-api.example/v1")
    annotate.add_argument("--api-key-env", default="VISION_API_KEY")

    ablate = sub.add_parser("ablate-k", help="Run balanced bootstrap and k-ablation")
    ablate.add_argument("--pipeline-root", default=".", help="Workspace root used for relative paths")
    ablate.add_argument("--p-dir", default="step8_outputs")
    ablate.add_argument("--sd15-features", default="sd15_face_features.npz")
    ablate.add_argument("--sdxl-features", default="sdxl_face_features.npz")
    ablate.add_argument("--real-features", default="real_face_features.npz")
    ablate.add_argument("--k-values", nargs="+", type=int, default=[2, 3, 5, 8, 10, 16, 24])
    ablate.add_argument("--repeats", type=int, default=300)
    ablate.add_argument("--sample-size", type=int, default=100)
    ablate.add_argument("--seed", type=int, default=42)
    ablate.add_argument("--out-csv", default="step14_balanced_k_results.csv")
    ablate.add_argument("--out-md", default="step14_balanced_k_summary.md")

    sig = sub.add_parser("test-significance", help="Run bootstrap significance test with BH correction")
    sig.add_argument("--pipeline-root", default=".", help="Workspace root used for relative paths")
    sig.add_argument("--p-dir", default="step8_outputs")
    sig.add_argument("--sd15-features", default="sd15_face_features.npz")
    sig.add_argument("--sdxl-features", default="sdxl_face_features.npz")
    sig.add_argument("--real-features", default="real_face_features.npz")
    sig.add_argument("--k-values", nargs="+", type=int, default=[2, 3, 5, 8, 10, 16, 24])
    sig.add_argument("--repeats", type=int, default=300)
    sig.add_argument("--sample-size", type=int, default=100)
    sig.add_argument("--seed", type=int, default=42)
    sig.add_argument("--out-summary", default="step15_significance_table.csv")
    sig.add_argument("--out-replicates", default="step15_bootstrap_replicates.csv")
    sig.add_argument("--out-md", default="step15_significance_report.md")

    fairness = sub.add_parser("fairness-audit", help="Run stratified diversity analysis by proxy demographics")
    fairness.add_argument("--pipeline-root", default=".", help="Workspace root used for relative paths")
    fairness.add_argument("--demographics-csv", required=True)
    fairness.add_argument("--features-npz", required=True)
    fairness.add_argument("--out-csv", default="step11_stratified_vendi.csv")
    fairness.add_argument("--out-summary", default="step11_stratified_summary.md")

    figures = sub.add_parser("make-figures", help="Render benchmark figures from significance and demographics")
    figures.add_argument("--pipeline-root", default=".", help="Workspace root used for relative paths")
    figures.add_argument("--step15-summary", default="step15_significance_table.csv")
    figures.add_argument("--step15-replicates", default="step15_bootstrap_replicates.csv")
    figures.add_argument("--sd15-demographics", default="sd15_face_demographics.csv")
    figures.add_argument("--sdxl-demographics", default="sdxl_face_demographics.csv")
    figures.add_argument("--out-dir", default="step16_figures")

    follow = sub.add_parser("followup", help="Run additional 48h follow-up analyses")
    follow.add_argument("--pipeline-root", default=".", help="Workspace root used for relative paths")
    follow.add_argument("--out-dir", default="step20_followup")

    pipeline = sub.add_parser("pipeline", help="Run end-to-end benchmark workflow from a config file")
    pipeline.add_argument("--pipeline-root", default=".", help="Workspace root used for relative paths")
    pipeline.add_argument("--config", required=True, help="YAML or JSON config path")

    stages = sub.add_parser("stages", help="List the packaged pipeline stages")
    stages.add_argument("--pipeline-root", default=".", help="Directory containing the packaged pipeline")

    run_stage = sub.add_parser("run", help="Run a packaged pipeline stage with passthrough args")
    run_stage.add_argument("--pipeline-root", default=".", help="Directory containing the packaged pipeline")
    run_stage.add_argument("--stage", required=True, help="Stage name, e.g. ablate-k or subspace")
    run_stage.add_argument("stage_args", nargs=argparse.REMAINDER, help="Arguments passed to the target stage")

    args = parser.parse_args()

    if args.command == "validate":
        root = Path(args.root).resolve()
        missing = validate_benchmark(root)
        if missing:
            print("Missing benchmark artifacts:")
            for item in missing:
                print(f"- {item}")
            raise SystemExit(1)
        print("Benchmark validation passed.")
        return

    if args.command == "report":
        root = Path(args.root).resolve()
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        manifest = build_benchmark_manifest(root)
        dump_manifest(out_dir / "benchmark_manifest.json", manifest)
        (out_dir / "benchmark_summary.md").write_text(benchmark_summary_markdown(manifest), encoding="utf-8")

        print(f"Wrote: {out_dir / 'benchmark_manifest.json'}")
        print(f"Wrote: {out_dir / 'benchmark_summary.md'}")
        return

    pipeline_root = resolve_pipeline_root(getattr(args, "pipeline_root", None))

    if args.command == "generate":
        run_generation(args.model, pipeline_root, args.num_images, args.output_dir)
        return

    if args.command in {"build-subspace", "subspace"}:
        run_build_subspace(
            pipeline_root,
            prompt_path=args.prompt_path,
            output_dir=args.output_dir,
            k=args.k,
            model_id=args.model_id,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        return

    if args.command == "extract-features":
        run_extract_features(pipeline_root, args.image_dir, args.output_features, args.max_images)
        return

    if args.command == "annotate":
        run_annotation(
            pipeline_root,
            image_dir=args.image_dir,
            output_csv=args.output_csv,
            output_features=args.output_features,
            backend=args.backend,
            max_images=args.max_images,
            model_id=args.model_id,
            api_base_url=args.api_base_url,
            api_key_env=args.api_key_env,
        )
        return

    if args.command == "ablate-k":
        run_ablation(
            pipeline_root,
            p_dir=args.p_dir,
            sd15_features=args.sd15_features,
            sdxl_features=args.sdxl_features,
            real_features=args.real_features,
            k_values=args.k_values,
            repeats=args.repeats,
            sample_size=args.sample_size,
            seed=args.seed,
            out_csv=args.out_csv,
            out_md=args.out_md,
        )
        return

    if args.command == "test-significance":
        run_significance(
            pipeline_root,
            p_dir=args.p_dir,
            sd15_features=args.sd15_features,
            sdxl_features=args.sdxl_features,
            real_features=args.real_features,
            k_values=args.k_values,
            repeats=args.repeats,
            sample_size=args.sample_size,
            seed=args.seed,
            out_summary=args.out_summary,
            out_replicates=args.out_replicates,
            out_md=args.out_md,
        )
        return

    if args.command == "fairness-audit":
        run_fairness_audit(
            pipeline_root,
            demographics_csv=args.demographics_csv,
            features_npz=args.features_npz,
            out_csv=args.out_csv,
            out_summary=args.out_summary,
        )
        return

    if args.command == "make-figures":
        run_figures(
            pipeline_root,
            step15_summary=args.step15_summary,
            step15_replicates=args.step15_replicates,
            sd15_demographics=args.sd15_demographics,
            sdxl_demographics=args.sdxl_demographics,
            out_dir=args.out_dir,
        )
        return

    if args.command == "followup":
        run_followup(pipeline_root, args.out_dir)
        return

    if args.command == "stages":
        steps = list_step_scripts(pipeline_root)
        for s in steps:
            print(s)
        return

    if args.command == "run":
        passthrough = list(args.stage_args)
        if passthrough and passthrough[0] == "--":
            passthrough = passthrough[1:]
        run_named_step(pipeline_root, args.stage, passthrough)
        return

    if args.command == "pipeline":
        cfg = load_workflow_config(Path(args.config).resolve())
        stages = cfg.get("stages", [])
        if not isinstance(stages, list) or not stages:
            raise ValueError("config.stages must be a non-empty list")

        for stage in stages:
            if stage in {"build-subspace", "subspace"}:
                s = cfg.get("subspace", {})
                if not isinstance(s, dict):
                    raise ValueError("config.subspace must be a mapping")
                run_build_subspace(
                    pipeline_root,
                    prompt_path=str(s.get("prompt_path", "gemini_facial_prompts.txt")),
                    output_dir=str(s.get("output_dir", "subspace_output")),
                    k=int(s.get("k", 5)),
                    model_id=str(s.get("model_id", "openai/clip-vit-base-patch32")),
                    batch_size=int(s.get("batch_size", 256)),
                    seed=int(s.get("seed", 42)),
                )
            elif stage == "generate":
                g = cfg.get("generation", {})
                if not isinstance(g, dict):
                    raise ValueError("config.generation must be a mapping")
                run_generation(
                    model=str(g.get("model", "sdxl")),
                    pipeline_root=pipeline_root,
                    num_images=int(g.get("num_images", 1000)),
                    output_dir=str(g.get("output_dir", "generated_faces_sdxl")),
                )
            elif stage == "extract-features":
                e = cfg.get("extract_features", {})
                if not isinstance(e, dict):
                    raise ValueError("config.extract_features must be a mapping")
                run_extract_features(
                    pipeline_root,
                    image_dir=str(e.get("image_dir", "generated_faces_sdxl")),
                    output_features=str(e.get("output_features", "sdxl_face_features.npz")),
                    max_images=int(e.get("max_images", 1000)),
                )
            elif stage == "annotate":
                a = cfg.get("annotation", {})
                if not isinstance(a, dict):
                    raise ValueError("config.annotation must be a mapping")
                run_annotation(
                    pipeline_root,
                    image_dir=str(a.get("image_dir", "generated_faces_sdxl")),
                    output_csv=str(a.get("output_csv", "sdxl_face_demographics.csv")),
                    output_features=str(a.get("output_features", "sdxl_face_features.npz")),
                    backend=str(a.get("backend", "clip")),
                    max_images=int(a.get("max_images", 1000)),
                    model_id=str(a.get("model_id", "vision-model")),
                    api_base_url=str(a.get("api_base_url", "https://your-vision-api.example/v1")),
                    api_key_env=str(a.get("api_key_env", "VISION_API_KEY")),
                )
            elif stage == "ablate-k":
                k = cfg.get("ablation", {})
                if not isinstance(k, dict):
                    raise ValueError("config.ablation must be a mapping")
                run_ablation(
                    pipeline_root,
                    p_dir=str(k.get("p_dir", "step8_outputs")),
                    sd15_features=str(k.get("sd15_features", "sd15_face_features.npz")),
                    sdxl_features=str(k.get("sdxl_features", "sdxl_face_features.npz")),
                    real_features=str(k.get("real_features", "real_face_features.npz")),
                    k_values=[int(v) for v in k.get("k_values", [2, 3, 5, 8, 10, 16, 24])],
                    repeats=int(k.get("repeats", 300)),
                    sample_size=int(k.get("sample_size", 100)),
                    seed=int(k.get("seed", 42)),
                    out_csv=str(k.get("out_csv", "step14_balanced_k_results.csv")),
                    out_md=str(k.get("out_md", "step14_balanced_k_summary.md")),
                )
            elif stage == "test-significance":
                s = cfg.get("significance", {})
                if not isinstance(s, dict):
                    raise ValueError("config.significance must be a mapping")
                run_significance(
                    pipeline_root,
                    p_dir=str(s.get("p_dir", "step8_outputs")),
                    sd15_features=str(s.get("sd15_features", "sd15_face_features.npz")),
                    sdxl_features=str(s.get("sdxl_features", "sdxl_face_features.npz")),
                    real_features=str(s.get("real_features", "real_face_features.npz")),
                    k_values=[int(v) for v in s.get("k_values", [2, 3, 5, 8, 10, 16, 24])],
                    repeats=int(s.get("repeats", 300)),
                    sample_size=int(s.get("sample_size", 100)),
                    seed=int(s.get("seed", 42)),
                    out_summary=str(s.get("out_summary", "step15_significance_table.csv")),
                    out_replicates=str(s.get("out_replicates", "step15_bootstrap_replicates.csv")),
                    out_md=str(s.get("out_md", "step15_significance_report.md")),
                )
            elif stage == "make-figures":
                f = cfg.get("figures", {})
                if not isinstance(f, dict):
                    raise ValueError("config.figures must be a mapping")
                run_figures(
                    pipeline_root,
                    step15_summary=str(f.get("step15_summary", "step15_significance_table.csv")),
                    step15_replicates=str(f.get("step15_replicates", "step15_bootstrap_replicates.csv")),
                    sd15_demographics=str(f.get("sd15_demographics", "sd15_face_demographics.csv")),
                    sdxl_demographics=str(f.get("sdxl_demographics", "sdxl_face_demographics.csv")),
                    out_dir=str(f.get("out_dir", "step16_figures")),
                )
            elif stage == "followup":
                ff = cfg.get("followup", {})
                if not isinstance(ff, dict):
                    raise ValueError("config.followup must be a mapping")
                run_followup(pipeline_root, str(ff.get("out_dir", "step20_followup")))
            elif stage == "report":
                r = cfg.get("report", {})
                if not isinstance(r, dict):
                    raise ValueError("config.report must be a mapping")
                root = Path(str(r.get("root", pipeline_root))).resolve()
                out_dir = Path(str(r.get("out_dir", "benchmark_dist"))).resolve()
                out_dir.mkdir(parents=True, exist_ok=True)
                manifest = build_benchmark_manifest(root)
                dump_manifest(out_dir / "benchmark_manifest.json", manifest)
                (out_dir / "benchmark_summary.md").write_text(benchmark_summary_markdown(manifest), encoding="utf-8")
            else:
                raise ValueError(f"Unknown stage in config.stages: {stage}")

        print("Pipeline completed.")
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
