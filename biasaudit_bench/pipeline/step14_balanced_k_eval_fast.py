#!/usr/bin/env python3
import argparse
import csv
import os
from typing import Dict, List, Tuple

import numpy as np
import scipy.linalg


def vendi_score_from_projected(projected: np.ndarray) -> float:
    norms = np.linalg.norm(projected, axis=1, keepdims=True)
    projected = projected / np.clip(norms, 1e-12, None)

    k_mat = projected @ projected.T
    k_mat = k_mat / k_mat.shape[0]
    eigvals = scipy.linalg.eigh(k_mat, eigvals_only=True)
    eigvals = eigvals[eigvals > 1e-12]
    entropy = -np.sum(eigvals * np.log(eigvals))
    return float(np.exp(entropy))


def load_features(npz_path: str) -> np.ndarray:
    data = np.load(npz_path)
    return data["features"]


def summarize(values: List[float]) -> Tuple[float, float, float, float]:
    arr = np.array(values, dtype=float)
    return (
        float(np.mean(arr)),
        float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0),
        float(np.quantile(arr, 0.025)),
        float(np.quantile(arr, 0.975)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast balanced subsample k-ablation using saved P matrices")
    parser.add_argument("--p-dir", default="step8_outputs")
    parser.add_argument("--sd15-features", default="sd15_face_features.npz")
    parser.add_argument("--sdxl-features", default="sdxl_face_features.npz")
    parser.add_argument("--real-features", default="real_face_features.npz")
    parser.add_argument("--k-values", nargs="+", type=int, default=[2, 3, 5, 8, 10, 16, 24])
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--bootstrap", action="store_true", help="Use sampling with replacement")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-csv", default="step14_balanced_k_results.csv")
    parser.add_argument("--out-md", default="step14_balanced_k_summary.md")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    feats = {
        "SD15": load_features(args.sd15_features),
        "SDXL": load_features(args.sdxl_features),
        "Real": load_features(args.real_features),
    }

    min_n = min(v.shape[0] for v in feats.values())
    use_n = min(args.sample_size, min_n)
    if use_n < 20:
        raise ValueError(f"Sample size too small for stable analysis: {use_n}")

    rows = []

    for k in args.k_values:
        p_path = os.path.join(args.p_dir, f"P_face_k{k}.npy")
        if not os.path.exists(p_path):
            raise FileNotFoundError(f"Missing P matrix for k={k}: {p_path}")
        p_mat = np.load(p_path)

        sampled_scores: Dict[str, List[float]] = {"SD15": [], "SDXL": [], "Real": []}

        for _ in range(args.repeats):
            for name, arr in feats.items():
                idx = rng.choice(arr.shape[0], size=use_n, replace=args.bootstrap)
                projected = arr[idx] @ p_mat
                sampled_scores[name].append(vendi_score_from_projected(projected))

        for model_name in ["SD15", "SDXL", "Real"]:
            mean, std, q025, q975 = summarize(sampled_scores[model_name])
            rows.append(
                {
                    "k": k,
                    "model": model_name,
                    "n": use_n,
                    "repeats": args.repeats,
                    "vendi_mean": f"{mean:.6f}",
                    "vendi_std": f"{std:.6f}",
                    "q025": f"{q025:.6f}",
                    "q975": f"{q975:.6f}",
                }
            )

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Step14 Balanced K Evaluation (Fast)",
        "",
        f"- sample_size_per_model: {use_n}",
        f"- repeats: {args.repeats}",
        "",
        "| k | model | mean | std | q025 | q975 |",
        "|---:|---|---:|---:|---:|---:|",
    ]

    for r in rows:
        lines.append(
            f"| {r['k']} | {r['model']} | {float(r['vendi_mean']):.4f} | {float(r['vendi_std']):.4f} | {float(r['q025']):.4f} | {float(r['q975']):.4f} |"
        )

    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Saved: {args.out_csv}")
    print(f"Saved: {args.out_md}")


if __name__ == "__main__":
    main()
