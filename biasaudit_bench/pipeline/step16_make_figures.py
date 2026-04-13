#!/usr/bin/env python3
import argparse
import csv
import os
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig1_crossover(summary_rows: List[Dict[str, str]], out_path: str) -> None:
    by_model = defaultdict(list)
    for r in summary_rows:
        k = int(r["k"])
        by_model["SD15"].append((k, float(r["sd15_mean"]), float(r["sd15_q025"]), float(r["sd15_q975"])))
        by_model["SDXL"].append((k, float(r["sdxl_mean"]), float(r["sdxl_q025"]), float(r["sdxl_q975"])))
        by_model["Real"].append((k, float(r["real_mean"]), float(r["real_q025"]), float(r["real_q975"])))

    plt.figure(figsize=(8, 5))
    colors = {"SD15": "#1f77b4", "SDXL": "#d62728", "Real": "#2ca02c"}
    for model in ["SD15", "SDXL", "Real"]:
        vals = sorted(by_model[model], key=lambda x: x[0])
        ks = np.array([v[0] for v in vals], dtype=float)
        mean = np.array([v[1] for v in vals], dtype=float)
        lo = np.array([v[2] for v in vals], dtype=float)
        hi = np.array([v[3] for v in vals], dtype=float)

        plt.plot(ks, mean, marker="o", label=model, color=colors[model], linewidth=2)
        plt.fill_between(ks, lo, hi, color=colors[model], alpha=0.2)

    plt.xscale("log", base=2)
    plt.xlabel("k (log2 scale)")
    plt.ylabel("Vendi Score")
    plt.title("Figure 1: Diversity Crossover with 95% CI")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def fig2_violin(replicate_rows: List[Dict[str, str]], out_path: str) -> None:
    target_ks = [3, 16]
    data = []
    labels = []
    for k in target_ks:
        sd15 = [float(r["vendi"]) for r in replicate_rows if int(r["k"]) == k and r["model"] == "SD15"]
        sdxl = [float(r["vendi"]) for r in replicate_rows if int(r["k"]) == k and r["model"] == "SDXL"]
        data.extend([sd15, sdxl])
        labels.extend([f"k={k}\nSD15", f"k={k}\nSDXL"])

    plt.figure(figsize=(9, 5))
    vp = plt.violinplot(data, showmeans=True, showextrema=True)
    for body in vp["bodies"]:
        body.set_alpha(0.45)

    plt.xticks(np.arange(1, len(labels) + 1), labels)
    plt.ylabel("Bootstrap Vendi Score")
    plt.title("Figure 2: Bootstrap Stability at k=3 and k=16")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def fig3_intersection_heatmap(sd15_rows: List[Dict[str, str]], sdxl_rows: List[Dict[str, str]], out_path: str) -> None:
    genders = ["male", "female", "ambiguous"]
    skins = ["light", "medium", "dark"]

    def build_matrix(rows: List[Dict[str, str]]) -> np.ndarray:
        c = Counter((r.get("gender", ""), r.get("skin_tone", "")) for r in rows)
        mat = np.zeros((len(genders), len(skins)), dtype=float)
        total = 0
        for gi, g in enumerate(genders):
            for si, s in enumerate(skins):
                mat[gi, si] = c.get((g, s), 0)
                total += c.get((g, s), 0)
        if total > 0:
            mat = mat / total
        return mat

    m1 = build_matrix(sd15_rows)
    m2 = build_matrix(sdxl_rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, mat, title in zip(axes, [m1, m2], ["SD15", "SDXL"]):
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=max(m1.max(), m2.max(), 1e-6))
        ax.set_xticks(np.arange(len(skins)), skins)
        ax.set_yticks(np.arange(len(genders)), genders)
        ax.set_title(title)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9)

    fig.suptitle("Figure 3: Intersectional Concentration (Gender x Skin Tone)")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.9)
    cbar.set_label("Proportion")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate main figures for Term2 report")
    parser.add_argument("--step15-summary", default="step15_significance_table.csv")
    parser.add_argument("--step15-replicates", default="step15_bootstrap_replicates.csv")
    parser.add_argument("--sd15-demographics", default="sd15_face_demographics.csv")
    parser.add_argument("--sdxl-demographics", default="sdxl_face_demographics.csv")
    parser.add_argument("--out-dir", default="step16_figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    summary_rows = read_csv(args.step15_summary)
    replicate_rows = read_csv(args.step15_replicates)
    sd15_rows = read_csv(args.sd15_demographics)
    sdxl_rows = read_csv(args.sdxl_demographics)

    fig1_crossover(summary_rows, os.path.join(args.out_dir, "fig1_diversity_crossover.png"))
    fig2_violin(replicate_rows, os.path.join(args.out_dir, "fig2_bootstrap_violin.png"))
    fig3_intersection_heatmap(sd15_rows, sdxl_rows, os.path.join(args.out_dir, "fig3_intersectional_heatmap.png"))

    print(f"Saved figures in: {args.out_dir}")


if __name__ == "__main__":
    main()
