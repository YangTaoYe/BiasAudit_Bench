from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def build_benchmark_manifest(root: Path) -> Dict[str, Any]:
    step14 = read_csv_rows(root / "step14_balanced_k_results.csv")
    step15 = read_csv_rows(root / "step15_significance_table.csv")
    step11_sd15_path = root / "step11_sd15_stratified.csv"
    step11_sdxl_path = root / "step11_sdxl_stratified.csv"
    step20_path = root / "step20_followup" / "step20_followup_report.md"

    step11_sd15 = read_csv_rows(step11_sd15_path) if step11_sd15_path.exists() else []
    step11_sdxl = read_csv_rows(step11_sdxl_path) if step11_sdxl_path.exists() else []
    step20_available = step20_path.exists()

    crossover = []
    for row in step15:
        crossover.append(
            {
                "k": int(row["k"]),
                "sd15_mean": float(row["sd15_mean"]),
                "sdxl_mean": float(row["sdxl_mean"]),
                "p_two_sided": float(row["p_empirical_two_sided"]),
                "q_bh": float(row["q_bh_two_sided"]),
                "significant": row["significant_q_lt_0.05"],
            }
        )

    return {
        "name": "BiasAudit-Bench",
        "version": "0.1.0",
        "root": str(root),
        "modules": {
            "generation_engine": True,
            "subspace_computation": True,
            "bootstrapping_ablation": True,
            "api_annotation_and_reporting": True,
        },
        "artifact_counts": {
            "step14_rows": len(step14),
            "step15_rows": len(step15),
            "step11_sd15_rows": len(step11_sd15),
            "step11_sdxl_rows": len(step11_sdxl),
        },
        "has_step20_followup": step20_available,
        "core_findings": crossover,
        "files": {
            "step10_sd15_demographics": str(root / "sd15_face_demographics.csv"),
            "step10_sdxl_demographics": str(root / "sdxl_face_demographics.csv"),
            "step11_sd15": str(step11_sd15_path),
            "step11_sdxl": str(step11_sdxl_path),
            "step12_sd15_tradeoff": str(root / "step12_sd15_tradeoff.csv"),
            "step12_sdxl_tradeoff": str(root / "step12_sdxl_tradeoff.csv"),
            "step14": str(root / "step14_balanced_k_results.csv"),
            "step15": str(root / "step15_significance_table.csv"),
            "step16_figures": str(root / "step16_figures"),
            "step20_followup": str(step20_path),
        },
    }


def benchmark_summary_markdown(manifest: Dict[str, Any]) -> str:
    lines = [
        "# BiasAudit-Bench Summary",
        "",
        f"- Version: {manifest['version']}",
        f"- Balanced evaluation rows: {manifest['artifact_counts']['step14_rows']}",
        f"- Significance rows: {manifest['artifact_counts']['step15_rows']}",
        f"- SD15 subgroup rows: {manifest['artifact_counts']['step11_sd15_rows']}",
        f"- SDXL subgroup rows: {manifest['artifact_counts']['step11_sdxl_rows']}",
        f"- Follow-up available: {manifest['has_step20_followup']}",
        "",
        "## Crossover Table",
        "",
        "| k | SD15 | SDXL | p(two-sided) | q(BH) | sig |",
        "|---:|---:|---:|---:|---:|---|",
    ]

    for row in manifest["core_findings"]:
        lines.append(
            f"| {row['k']} | {row['sd15_mean']:.4f} | {row['sdxl_mean']:.4f} | {row['p_two_sided']:.6f} | {row['q_bh']:.6f} | {row['significant']} |"
        )

    lines.extend(
        [
            "",
            "## Benchmark Assets",
            "",
            f"- SD15 demographics: {manifest['files']['step10_sd15_demographics']}",
            f"- SDXL demographics: {manifest['files']['step10_sdxl_demographics']}",
            f"- SD15 stratified diversity: {manifest['files']['step11_sd15']}",
            f"- SDXL stratified diversity: {manifest['files']['step11_sdxl']}",
            f"- SD15/SDXL trade-off: {manifest['files']['step12_sd15_tradeoff']}",
            f"- SD15/SDXL trade-off: {manifest['files']['step12_sdxl_tradeoff']}",
            f"- Balanced evaluation table: {manifest['files']['step14']}",
            f"- Significance table: {manifest['files']['step15']}",
            f"- Figures: {manifest['files']['step16_figures']}",
            f"- Follow-up analysis: {manifest['files']['step20_followup']}",
            "",
            "## Interpretation",
            "",
            "The benchmark captures a scale-dependent crossover: SDXL is stronger at low-k coarse diversity, while SD15 dominates at higher-k fine-grained diversity.",
        ]
    )

    return "\n".join(lines) + "\n"


def validate_benchmark(root: Path) -> List[str]:
    required = [
        root / "step14_balanced_k_results.csv",
        root / "step15_significance_table.csv",
        root / "step15_significance_report.md",
        root / "step16_figures" / "fig1_diversity_crossover.png",
        root / "step16_figures" / "fig2_bootstrap_violin.png",
        root / "step16_figures" / "fig3_intersectional_heatmap.png",
        root / "step20_followup" / "step20_followup_report.md",
    ]
    missing = [str(path) for path in required if not path.exists()]
    return missing


def dump_manifest(path: Path, manifest: Dict[str, Any]) -> None:
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
