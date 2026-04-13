import argparse
import csv
import glob
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np


def read_rows(csv_path: str) -> List[Dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def get_seed_from_path(path: str) -> str:
    # Expected like: step8_seed_outputs/seed_17/k_bootstrap_results.csv
    parent = os.path.basename(os.path.dirname(path))
    if parent.startswith("seed_"):
        return parent.replace("seed_", "", 1)
    return "unknown"


def aggregate(root: str) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    pattern = os.path.join(root, "seed_*", "k_bootstrap_results.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched: {pattern}")

    long_rows: List[Dict[str, str]] = []
    grouped: Dict[Tuple[str, int], List[float]] = defaultdict(list)

    for fp in files:
        seed = get_seed_from_path(fp)
        for row in read_rows(fp):
            model = row["model"]
            k = int(row["k"])
            vendi = float(row["vendi"])

            long_rows.append(
                {
                    "seed": seed,
                    "model": model,
                    "k": str(k),
                    "vendi": f"{vendi:.6f}",
                }
            )
            grouped[(model, k)].append(vendi)

    summary_rows: List[Dict[str, str]] = []
    for (model, k), vals in sorted(grouped.items(), key=lambda x: (x[0][1], x[0][0])):
        arr = np.array(vals, dtype=float)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        lo = float(np.quantile(arr, 0.025))
        hi = float(np.quantile(arr, 0.975))
        summary_rows.append(
            {
                "model": model,
                "k": str(k),
                "n_seeds": str(len(arr)),
                "mean_vendi": f"{mean:.6f}",
                "std_vendi": f"{std:.6f}",
                "q025": f"{lo:.6f}",
                "q975": f"{hi:.6f}",
            }
        )

    return long_rows, summary_rows


def write_csv(path: str, rows: List[Dict[str, str]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: str, summary_rows: List[Dict[str, str]]) -> None:
    lines = [
        "# Step9 Seed Robustness Summary",
        "",
        "| model | k | n_seeds | mean_vendi | std_vendi | q025 | q975 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['model']} | {r['k']} | {r['n_seeds']} | {r['mean_vendi']} | {r['std_vendi']} | {r['q025']} | {r['q975']} |"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate step8 seed sweep outputs")
    parser.add_argument("--input-root", default="step8_seed_outputs")
    parser.add_argument("--out-dir", default="step9_outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    long_rows, summary_rows = aggregate(args.input_root)

    long_csv = os.path.join(args.out_dir, "seed_long_table.csv")
    summary_csv = os.path.join(args.out_dir, "seed_summary.csv")
    summary_md = os.path.join(args.out_dir, "seed_summary.md")

    write_csv(long_csv, long_rows)
    write_csv(summary_csv, summary_rows)
    write_markdown(summary_md, summary_rows)

    print("Saved:")
    print(f"- {long_csv}")
    print(f"- {summary_csv}")
    print(f"- {summary_md}")


if __name__ == "__main__":
    main()
