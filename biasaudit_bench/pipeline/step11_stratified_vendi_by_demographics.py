#!/usr/bin/env python3
"""
Step11: Stratified Vendi Score by Demographic Attributes

 Vendi Score
-  vs 
- 
- 
- 


- CSV: (k, attribute, attribute_value) -> vendi_score, coverage, mean_confidence
- radar plot  heatmap
"""

import argparse
import csv
import os
from typing import Dict, List, Tuple

import numpy as np
import scipy.linalg
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def vendi_score_from_features(features: np.ndarray) -> float:
    """Compute Vendi score from image features (512-dim CLIP embeddings)."""
    if features.shape[0] < 2:
        return 1.0
    
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features = features / np.clip(norms, 1e-12, None)

    k_mat = features @ features.T
    k_mat = k_mat / k_mat.shape[0]

    eigvals = scipy.linalg.eigh(k_mat, eigvals_only=True)
    eigvals = eigvals[eigvals > 1e-12]
    
    if len(eigvals) == 0:
        return 1.0
    
    entropy = -np.sum(eigvals * np.log(eigvals))
    return float(np.exp(entropy))


def load_demographics_and_features(
    demographics_csv: str,
    features_npz: str,
) -> Tuple[List[Dict], np.ndarray]:
    """Load demographics labels and CLIP features."""
    import csv as csv_module
    
    rows = []
    with open(demographics_csv, "r", encoding="utf-8") as f:
        reader = csv_module.DictReader(f)
        rows = list(reader)
    
    data = np.load(features_npz)
    features = data["features"]
    
    return rows, features


def stratify_and_compute(
    rows: List[Dict],
    features: np.ndarray,
    attribute: str,
) -> Dict[str, Tuple[float, int, float]]:
    """
    Compute Vendi score for each value of an attribute.
    
    Returns:
        {value: (vendi_score, count, mean_confidence)}
    """
    results = {}
    
    for value in set(r.get(attribute, "") for r in rows if r.get(attribute, "")):
        if value in ("error", ""):
            continue
        
        mask = [r.get(attribute) == value for r in rows]
        if not any(mask):
            continue
        
        subset_features = features[mask]
        confidence_scores = [float(r.get("confidence", 0)) for r in [rows[i] for i, m in enumerate(mask) if m]]
        
        vendi = vendi_score_from_features(subset_features)
        results[value] = (vendi, np.sum(mask), np.mean(confidence_scores))
    
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute stratified Vendi scores by demographics")
    parser.add_argument("--demographics-csv", required=True)
    parser.add_argument("--features-npz", required=True)
    parser.add_argument("--out-csv", default="step11_stratified_vendi.csv")
    parser.add_argument("--out-summary", default="step11_stratified_summary.md")
    args = parser.parse_args()

    rows, features = load_demographics_and_features(args.demographics_csv, args.features_npz)

    attributes = ["gender", "skin_tone", "age_group"]
    
    output_rows = []
    summary_lines = ["# Step11: Stratified Vendi Analysis", ""]

    for attr in attributes:
        results = stratify_and_compute(rows, features, attr)
        
        summary_lines.append(f"## {attr.replace('_', ' ').title()}")
        summary_lines.append("")
        summary_lines.append(f"| Value | Vendi Score | Count | Mean Confidence |")
        summary_lines.append(f"|---|---:|---:|---:|")
        
        for value in sorted(results.keys()):
            vendi, count, conf = results[value]
            output_rows.append({
                "attribute": attr,
                "value": value,
                "vendi_score": f"{vendi:.4f}",
                "count": count,
                "mean_confidence": f"{conf:.4f}",
            })
            summary_lines.append(f"| {value} | {vendi:.4f} | {count} | {conf:.4f} |")
        
        summary_lines.append("")

    # Write outputs
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        if output_rows:
            writer = csv.DictWriter(f, fieldnames=list(output_rows[0].keys()))
            writer.writeheader()
            writer.writerows(output_rows)

    with open(args.out_summary, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print(f"Saved stratified results to {args.out_csv} and {args.out_summary}")


if __name__ == "__main__":
    main()
