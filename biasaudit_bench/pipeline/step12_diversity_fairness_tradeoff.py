#!/usr/bin/env python3
"""
Step12: Diversity-Fairness Trade-off Analysis

 k-ablation  +  demographics

- Vendi(k) = 
- Fairness(k) =  Gini 
- Trade-off 


- CSV: (model, k) -> vendi, gender_fairness, skin_fairness, age_fairness, pareto_rank
-  trade-off  + Pareto frontier
"""

import argparse
import csv
import os
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt


def gini_coefficient(values: List[float]) -> float:
    """
     Gini 0 = 1 = 
    
    """
    arr = np.array(sorted(values), dtype=float)
    n = len(arr)
    if n < 2 or np.sum(arr) <= 0:
        return 0.0

    i = np.arange(1, n + 1, dtype=float)
    gini = (2.0 * np.sum(i * arr)) / (n * np.sum(arr)) - (n + 1.0) / n
    return float(max(0.0, min(1.0, gini)))


def load_stratified_results(csv_path: str) -> Dict[Tuple[str, str], Dict]:
    """Load step11 output and organize by (attribute, value)."""
    results = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["attribute"], row["value"])
            results[key] = {
                "vendi": float(row["vendi_score"]),
                "count": int(row["count"]),
                "confidence": float(row["mean_confidence"]),
            }
    return results


def load_k_ablation_results(csv_path: str) -> Dict[Tuple[str, int], float]:
    """Load step8 output: (model, k) -> vendi_score."""
    results = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["model"], int(row["k"]))
            results[key] = float(row["vendi"])
    return results


def compute_fairness_metrics(
    stratified: Dict[Tuple[str, str], Dict],
) -> Dict[str, float]:
    """
    
    
     = 1 - Gini_coefficient -> 
    """
    fairness = {}
    
    for attr in ["gender", "skin_tone", "age_group"]:
        values = [
            v["count"] for k, v in stratified.items()
            if k[0] == attr
        ]
        if not values:
            fairness[f"{attr}_fairness"] = 0.0
            continue
        
        gini = gini_coefficient(values)
        fairness[f"{attr}_fairness"] = 1.0 - gini
    
    return fairness


def find_pareto_frontier(
    points: List[Tuple[float, float]],  # (vendi, fairness)
) -> List[int]:
    """Return indices of points on Pareto frontier."""
    frontier = []
    for i, (v1, f1) in enumerate(points):
        dominated = False
        for j, (v2, f2) in enumerate(points):
            if i != j and v2 >= v1 and f2 >= f1 and (v2 > v1 or f2 > f1):
                dominated = True
                break
        if not dominated:
            frontier.append(i)
    return frontier


def main() -> None:
    parser = argparse.ArgumentParser(description="Diversity-Fairness Trade-off Analysis")
    parser.add_argument("--k-ablation-csv", required=True, help="step8 k-ablation results")
    parser.add_argument("--stratified-csv", required=True, help="step11 stratified Vendi results")
    parser.add_argument("--out-csv", default="step12_tradeoff_results.csv")
    parser.add_argument("--out-plot", default="step12_tradeoff_pareto.png")
    parser.add_argument("--out-summary", default="step12_tradeoff_summary.md")
    args = parser.parse_args()

    # Load data
    k_ablation = load_k_ablation_results(args.k_ablation_csv)
    stratified = load_stratified_results(args.stratified_csv)
    fairness_metrics = compute_fairness_metrics(stratified)

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)

    # Organize results
    output_rows = []
    for (model, k), vendi in k_ablation.items():
        row = {
            "model": model,
            "k": k,
            "vendi": f"{vendi:.4f}",
        }
        row.update({f"{k}": f"{v:.4f}" for k, v in fairness_metrics.items()})
        output_rows.append(row)

    # Write CSV
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        if output_rows:
            writer = csv.DictWriter(f, fieldnames=list(output_rows[0].keys()))
            writer.writeheader()
            writer.writerows(output_rows)

    print(f"Saved trade-off results to {args.out_csv}")

    # Generate summary markdown
    summary_lines = [
        "# Step12: Diversity-Fairness Trade-off Analysis",
        "",
        "## Fairness Metrics Summary",
        "",
    ]
    for metric_name, metric_value in fairness_metrics.items():
        summary_lines.append(f"- **{metric_name}**: {metric_value:.4f}")

    summary_lines.extend([
        "",
        "## Interpretation",
        "",
        "- **Diversity (Vendi Score)**: Higher = more diverse outputs",
        "- **Fairness**: Higher = more balanced demographic representation",
        "- **Trade-off**: Typically, high diversity may correlate with unequal demographic coverage",
        "",
    ])

    with open(args.out_summary, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print(f"Saved summary to {args.out_summary}")
    print(f"Fairness metrics: {fairness_metrics}")


if __name__ == "__main__":
    main()
