#!/usr/bin/env python3
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def load_replicates(path: Path) -> Dict[int, Dict[str, List[float]]]:
    by_k: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            k = int(row["k"])
            model = row["model"]
            by_k[k][model].append(float(row["vendi"]))
    return by_k


def load_significance(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def cohen_d(x: List[float], y: List[float]) -> Tuple[float, float]:
    nx = len(x)
    ny = len(y)
    if nx < 2 or ny < 2:
        return float("nan"), float("nan")
    vx = statistics.variance(x)
    vy = statistics.variance(y)
    pooled = ((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2)
    if pooled <= 0:
        return float("nan"), float("nan")
    d = (statistics.mean(x) - statistics.mean(y)) / math.sqrt(pooled)
    j = 1.0 - (3.0 / (4.0 * (nx + ny) - 9.0))
    g = d * j
    return float(d), float(g)


def ci_overlap_pct(lo_a: float, hi_a: float, lo_b: float, hi_b: float) -> Tuple[float, float]:
    inter = max(0.0, min(hi_a, hi_b) - max(lo_a, lo_b))
    len_a = max(0.0, hi_a - lo_a)
    len_b = max(0.0, hi_b - lo_b)
    shorter = min(len_a, len_b)
    union = max(hi_a, hi_b) - min(lo_a, lo_b)
    pct_shorter = 0.0 if shorter <= 0 else 100.0 * inter / shorter
    pct_union = 0.0 if union <= 0 else 100.0 * inter / union
    return pct_shorter, pct_union


def load_demographics(path: Path, model_name: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["model"] = model_name
            rows.append(row)
    return rows


def summarize_subgroups(rows: Iterable[Dict[str, str]]) -> List[Dict[str, str]]:
    by_model: Dict[str, int] = defaultdict(int)
    bucket_counts: Dict[Tuple[str, str, str], int] = defaultdict(int)
    bucket_conf: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)

    for row in rows:
        model = row["model"]
        by_model[model] += 1
        conf = float(row["confidence"])
        for attr in ("gender", "skin_tone", "age_group"):
            key = (model, attr, row[attr])
            bucket_counts[key] += 1
            bucket_conf[key].append(conf)

    out: List[Dict[str, str]] = []
    for (model, attr, value), count in sorted(bucket_counts.items()):
        total = by_model[model]
        pct = 100.0 * count / total if total > 0 else 0.0
        mean_conf = float(statistics.mean(bucket_conf[(model, attr, value)]))
        out.append(
            {
                "model": model,
                "attribute": attr,
                "value": value,
                "count": str(count),
                "percentage": f"{pct:.2f}",
                "mean_confidence": f"{mean_conf:.4f}",
            }
        )
    return out


def pearson_r(x: List[float], y: List[float]) -> float:
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    mean_x = statistics.mean(x)
    mean_y = statistics.mean(y)
    x_c = [v - mean_x for v in x]
    y_c = [v - mean_y for v in y]
    denom = math.sqrt(sum(v * v for v in x_c) * sum(v * v for v in y_c))
    if denom <= 1e-12:
        return float("nan")
    return float(sum(a * b for a, b in zip(x_c, y_c)) / denom)


def spearman_r(x: List[float], y: List[float]) -> float:
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    rx = rank_values(x)
    ry = rank_values(y)
    return pearson_r(rx, ry)


def rank_values(values: List[float]) -> List[float]:
    pairs = sorted((v, i) for i, v in enumerate(values))
    ranks = [0.0] * len(values)
    cur = 0
    while cur < len(pairs):
        nxt = cur + 1
        while nxt < len(pairs) and pairs[nxt][0] == pairs[cur][0]:
            nxt += 1
        avg_rank = (cur + 1 + nxt) / 2.0
        for j in range(cur, nxt):
            ranks[pairs[j][1]] = avg_rank
        cur = nxt
    return ranks


def compute_count_conf_correlations(subgroups: List[Dict[str, str]]) -> List[Dict[str, str]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in subgroups:
        grouped[(row["model"], row["attribute"])].append(row)

    out: List[Dict[str, str]] = []
    for (model, attr), rows in sorted(grouped.items()):
        counts = [float(r["count"]) for r in rows]
        confs = [float(r["mean_confidence"]) for r in rows]
        out.append(
            {
                "scope": f"{model}:{attr}",
                "n_buckets": str(len(rows)),
                "pearson_r": f"{pearson_r(counts, confs):.4f}",
                "spearman_r": f"{spearman_r(counts, confs):.4f}",
            }
        )

    all_counts = [float(r["count"]) for r in subgroups]
    all_confs = [float(r["mean_confidence"]) for r in subgroups]
    out.append(
        {
            "scope": "ALL_BUCKETS",
            "n_buckets": str(len(subgroups)),
            "pearson_r": f"{pearson_r(all_counts, all_confs):.4f}",
            "spearman_r": f"{spearman_r(all_counts, all_confs):.4f}",
        }
    )
    return out


def save_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate rapid follow-up analyses for report appendix")
    parser.add_argument("--replicates", default="step15_bootstrap_replicates.csv")
    parser.add_argument("--significance", default="step15_significance_table.csv")
    parser.add_argument("--sd15-demo", default="sd15_face_demographics.csv")
    parser.add_argument("--sdxl-demo", default="sdxl_face_demographics.csv")
    parser.add_argument("--out-dir", default="step20_followup")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_k = load_replicates(Path(args.replicates))
    sig_rows = load_significance(Path(args.significance))

    effect_rows: List[Dict[str, str]] = []
    for k in sorted(by_k.keys()):
        sd15 = by_k[k].get("SD15", [])
        sdxl = by_k[k].get("SDXL", [])
        d, g = cohen_d(sd15, sdxl)
        effect_rows.append(
            {
                "k": str(k),
                "n_sd15": str(len(sd15)),
                "n_sdxl": str(len(sdxl)),
                "mean_sd15": f"{statistics.mean(sd15):.6f}",
                "mean_sdxl": f"{statistics.mean(sdxl):.6f}",
                "delta_sd15_minus_sdxl": f"{(statistics.mean(sd15) - statistics.mean(sdxl)):.6f}",
                "cohen_d": f"{d:.4f}",
                "hedges_g": f"{g:.4f}",
            }
        )

    ci_rows: List[Dict[str, str]] = []
    prev_sig = None
    for row in sorted(sig_rows, key=lambda r: int(r["k"])):
        k = int(row["k"])
        lo15 = float(row["sd15_q025"])
        hi15 = float(row["sd15_q975"])
        lox = float(row["sdxl_q025"])
        hix = float(row["sdxl_q975"])
        pct_shorter, pct_union = ci_overlap_pct(lo15, hi15, lox, hix)
        sig = row.get("significant_q_lt_0.05", "")
        transition = "no"
        if prev_sig is not None and sig != prev_sig:
            transition = "yes"
        prev_sig = sig

        ci_rows.append(
            {
                "k": str(k),
                "q_bh_two_sided": row.get("q_bh_two_sided", ""),
                "significant_q_lt_0.05": sig,
                "ci_overlap_pct_of_shorter": f"{pct_shorter:.2f}",
                "ci_overlap_pct_of_union": f"{pct_union:.2f}",
                "transition_from_previous_k": transition,
            }
        )

    demo_rows = load_demographics(Path(args.sd15_demo), "SD15") + load_demographics(
        Path(args.sdxl_demo), "SDXL"
    )
    subgroup_rows = summarize_subgroups(demo_rows)
    corr_rows = compute_count_conf_correlations(subgroup_rows)

    save_csv(out_dir / "effect_sizes_sd15_vs_sdxl.csv", effect_rows)
    save_csv(out_dir / "ci_overlap_summary.csv", ci_rows)
    save_csv(out_dir / "subgroup_count_percentages.csv", subgroup_rows)
    save_csv(out_dir / "count_confidence_correlations.csv", corr_rows)

    transition_ks = [r["k"] for r in ci_rows if r["transition_from_previous_k"] == "yes"]
    all_scope = next((r for r in corr_rows if r["scope"] == "ALL_BUCKETS"), None)

    lines = [
        "# Step20 Rapid Follow-up Analyses",
        "",
        "## A. Effect Sizes (SD15 vs SDXL)",
        "",
        "| k | delta(SD15-SDXL) | Cohen d | Hedges g |",
        "|---:|---:|---:|---:|",
    ]
    for r in effect_rows:
        lines.append(
            f"| {r['k']} | {float(r['delta_sd15_minus_sdxl']):.4f} | {float(r['cohen_d']):.4f} | {float(r['hedges_g']):.4f} |"
        )

    lines += [
        "",
        "## B. CI Overlap at k-boundaries",
        "",
        "| k | q(BH) | significant | overlap(% shorter CI) | overlap(% union) | transition |",
        "|---:|---:|---|---:|---:|---|",
    ]
    for r in ci_rows:
        lines.append(
            f"| {r['k']} | {float(r['q_bh_two_sided']):.6f} | {r['significant_q_lt_0.05']} | "
            f"{float(r['ci_overlap_pct_of_shorter']):.2f} | {float(r['ci_overlap_pct_of_union']):.2f} | {r['transition_from_previous_k']} |"
        )

    lines += [
        "",
        "## C. Count-confidence stability diagnostic",
        "",
        "| scope | n buckets | pearson r | spearman r |",
        "|---|---:|---:|---:|",
    ]
    for r in corr_rows:
        lines.append(
            f"| {r['scope']} | {int(r['n_buckets'])} | {float(r['pearson_r']):.4f} | {float(r['spearman_r']):.4f} |"
        )

    lines += [
        "",
        "## D. Key takeaways",
        "",
        f"- Significance transition points detected at k = {', '.join(transition_ks) if transition_ks else 'none'}.",
        f"- Global count-confidence association (ALL_BUCKETS): Pearson r = {all_scope['pearson_r'] if all_scope else 'n/a'}, "
        f"Spearman r = {all_scope['spearman_r'] if all_scope else 'n/a'}.",
        "- Subgroup count-percentage table exported for transparent sparse-bucket interpretation.",
        "",
        "## Output files",
        "",
        "- effect_sizes_sd15_vs_sdxl.csv",
        "- ci_overlap_summary.csv",
        "- subgroup_count_percentages.csv",
        "- count_confidence_correlations.csv",
    ]

    md_path = out_dir / "step20_followup_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved: {md_path}")
    print(f"Saved: {out_dir / 'effect_sizes_sd15_vs_sdxl.csv'}")
    print(f"Saved: {out_dir / 'ci_overlap_summary.csv'}")
    print(f"Saved: {out_dir / 'subgroup_count_percentages.csv'}")
    print(f"Saved: {out_dir / 'count_confidence_correlations.csv'}")


if __name__ == "__main__":
    main()