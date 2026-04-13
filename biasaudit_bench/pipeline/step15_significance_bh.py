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


def benjamini_hochberg(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    qvals = np.zeros(m, dtype=float)

    prev = 1.0
    for i in range(m - 1, -1, -1):
        idx = order[i]
        rank = i + 1
        val = pvals[idx] * m / rank
        prev = min(prev, val)
        qvals[idx] = min(1.0, prev)
    return qvals.tolist()


def summarize(arr: np.ndarray) -> Tuple[float, float, float, float]:
    return (
        float(np.mean(arr)),
        float(np.std(arr, ddof=1) if arr.shape[0] > 1 else 0.0),
        float(np.quantile(arr, 0.025)),
        float(np.quantile(arr, 0.975)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap significance test with BH correction")
    parser.add_argument("--p-dir", default="step8_outputs")
    parser.add_argument("--sd15-features", default="sd15_face_features.npz")
    parser.add_argument("--sdxl-features", default="sdxl_face_features.npz")
    parser.add_argument("--real-features", default="real_face_features.npz")
    parser.add_argument("--k-values", nargs="+", type=int, default=[2, 3, 5, 8, 10, 16, 24])
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-summary", default="step15_significance_table.csv")
    parser.add_argument("--out-replicates", default="step15_bootstrap_replicates.csv")
    parser.add_argument("--out-md", default="step15_significance_report.md")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    feats = {
        "SD15": load_features(args.sd15_features),
        "SDXL": load_features(args.sdxl_features),
        "Real": load_features(args.real_features),
    }
    use_n = min(args.sample_size, min(v.shape[0] for v in feats.values()))

    rep_rows: List[Dict[str, str]] = []
    sum_rows: List[Dict[str, str]] = []
    pvals: List[float] = []
    k_order: List[int] = []

    for k in args.k_values:
        p_path = os.path.join(args.p_dir, f"P_face_k{k}.npy")
        if not os.path.exists(p_path):
            raise FileNotFoundError(f"Missing projection matrix: {p_path}")
        p_mat = np.load(p_path)

        vals = {"SD15": [], "SDXL": [], "Real": []}
        for rep in range(args.repeats):
            for model_name, arr in feats.items():
                idx = rng.choice(arr.shape[0], size=use_n, replace=True)
                score = vendi_score_from_projected(arr[idx] @ p_mat)
                vals[model_name].append(score)
                rep_rows.append(
                    {
                        "k": str(k),
                        "repeat": str(rep),
                        "model": model_name,
                        "vendi": f"{score:.8f}",
                    }
                )

        sd15_arr = np.array(vals["SD15"], dtype=float)
        sdxl_arr = np.array(vals["SDXL"], dtype=float)
        real_arr = np.array(vals["Real"], dtype=float)

        diff = sd15_arr - sdxl_arr
        p_one_sided_sd15_gt = float(np.mean(diff <= 0.0))
        p_one_sided_sdxl_gt = float(np.mean(diff >= 0.0))
        p_two_sided = float(min(1.0, 2.0 * min(p_one_sided_sd15_gt, p_one_sided_sdxl_gt)))
        pvals.append(p_two_sided)
        k_order.append(k)

        s_mean, s_std, s_lo, s_hi = summarize(sd15_arr)
        x_mean, x_std, x_lo, x_hi = summarize(sdxl_arr)
        r_mean, r_std, r_lo, r_hi = summarize(real_arr)

        sum_rows.append(
            {
                "k": str(k),
                "n": str(use_n),
                "repeats": str(args.repeats),
                "sd15_mean": f"{s_mean:.6f}",
                "sd15_q025": f"{s_lo:.6f}",
                "sd15_q975": f"{s_hi:.6f}",
                "sdxl_mean": f"{x_mean:.6f}",
                "sdxl_q025": f"{x_lo:.6f}",
                "sdxl_q975": f"{x_hi:.6f}",
                "real_mean": f"{r_mean:.6f}",
                "real_q025": f"{r_lo:.6f}",
                "real_q975": f"{r_hi:.6f}",
                "delta_sd15_minus_sdxl": f"{(s_mean - x_mean):.6f}",
                "p_empirical_two_sided": f"{p_two_sided:.8f}",
                "p_empirical_sd15_gt_sdxl": f"{p_one_sided_sd15_gt:.8f}",
                "p_empirical_sdxl_gt_sd15": f"{p_one_sided_sdxl_gt:.8f}",
            }
        )

    qvals = benjamini_hochberg(pvals)
    k_to_q = {k: q for k, q in zip(k_order, qvals)}
    for row in sum_rows:
        k = int(row["k"])
        row["q_bh_two_sided"] = f"{k_to_q[k]:.8f}"
        row["significant_q_lt_0.05"] = "yes" if k_to_q[k] < 0.05 else "no"

    with open(args.out_replicates, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rep_rows[0].keys()))
        w.writeheader()
        w.writerows(rep_rows)

    with open(args.out_summary, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    lines = [
        "# Step15 Significance Test (Bootstrap + BH)",
        "",
        f"- sample_size_per_model: {use_n}",
        f"- repeats: {args.repeats}",
        "- p-values: empirical from bootstrap replicates",
        "- multiple testing: Benjamini-Hochberg q-values",
        "",
        "| k | SD15 mean [q025, q975] | SDXL mean [q025, q975] | delta | p(two-sided) | q(BH) | sig(q<0.05) |",
        "|---:|---|---|---:|---:|---:|---|",
    ]
    for row in sum_rows:
        lines.append(
            f"| {row['k']} | {float(row['sd15_mean']):.4f} [{float(row['sd15_q025']):.4f}, {float(row['sd15_q975']):.4f}] | "
            f"{float(row['sdxl_mean']):.4f} [{float(row['sdxl_q025']):.4f}, {float(row['sdxl_q975']):.4f}] | "
            f"{float(row['delta_sd15_minus_sdxl']):.4f} | {float(row['p_empirical_two_sided']):.6f} | {float(row['q_bh_two_sided']):.6f} | {row['significant_q_lt_0.05']} |"
        )

    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Saved: {args.out_summary}")
    print(f"Saved: {args.out_replicates}")
    print(f"Saved: {args.out_md}")


if __name__ == "__main__":
    main()
