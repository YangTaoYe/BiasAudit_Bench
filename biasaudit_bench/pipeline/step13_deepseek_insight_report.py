#!/usr/bin/env python3
import argparse
import csv
import json
import os
from typing import Dict, List, Tuple

import requests


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_numeric_table(rows: List[Dict[str, str]]) -> Dict[Tuple[str, int], Dict[str, float]]:
    out: Dict[Tuple[str, int], Dict[str, float]] = {}
    for r in rows:
        key = (r["model"], int(r["k"]))
        out[key] = {
            "vendi": float(r["vendi"]),
            "ci_low": float(r["ci_low"]),
            "ci_high": float(r["ci_high"]),
        }
    return out


def compare_sd15_sdxl(table: Dict[Tuple[str, int], Dict[str, float]]) -> List[Dict[str, str]]:
    ks = sorted({k for _, k in table.keys()})
    rows: List[Dict[str, str]] = []
    for k in ks:
        a = table.get(("SD15", k))
        b = table.get(("SDXL", k))
        real = table.get(("Real", k))
        if not a or not b:
            continue

        overlap = not (a["ci_high"] < b["ci_low"] or b["ci_high"] < a["ci_low"])
        winner = "SD15" if a["vendi"] > b["vendi"] else "SDXL"
        if abs(a["vendi"] - b["vendi"]) < 1e-9:
            winner = "Tie"

        gap_sd15 = ""
        gap_sdxl = ""
        if real:
            gap_sd15 = f"{a['vendi'] - real['vendi']:.4f}"
            gap_sdxl = f"{b['vendi'] - real['vendi']:.4f}"

        rows.append(
            {
                "k": str(k),
                "sd15_vendi": f"{a['vendi']:.4f}",
                "sdxl_vendi": f"{b['vendi']:.4f}",
                "winner": winner,
                "ci_overlap": "yes" if overlap else "no",
                "sd15_gap_to_real": gap_sd15,
                "sdxl_gap_to_real": gap_sdxl,
            }
        )
    return rows


def write_csv(path: str, rows: List[Dict[str, str]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def call_deepseek(prompt: str, api_key: str, model: str) -> str:
    url = "https://api.deepseek.com/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a rigorous research assistant. Use concise, evidence-based wording.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 1200,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate insight report using DeepSeek from experiment CSV files")
    parser.add_argument("--step8-csv", default="step8_outputs/k_bootstrap_results.csv")
    parser.add_argument("--step11-sd15", default="step11_sd15_stratified.csv")
    parser.add_argument("--step11-sdxl", default="step11_sdxl_stratified.csv")
    parser.add_argument("--out-csv", default="step13_k_model_comparison.csv")
    parser.add_argument("--out-md", default="step13_deepseek_insights.md")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--api-key-file", default="deepseek_api")
    parser.add_argument("--model", default="deepseek-reasoner")
    args = parser.parse_args()

    rows8 = read_csv(args.step8_csv)
    table = build_numeric_table(rows8)
    cmp_rows = compare_sd15_sdxl(table)
    write_csv(args.out_csv, cmp_rows)

    sd15_rows = read_csv(args.step11_sd15)
    sdxl_rows = read_csv(args.step11_sdxl)

    prompt = {
        "task": "Write a concise Term2 experiment interpretation for report section.",
        "constraints": [
            "Use only provided numbers.",
            "Flag sample-size caveat: SDXL currently has fewer images than SD15/Real if evident.",
            "Include 4 sections: Main Findings, Statistical Strength, Risks/Limitations, Next Actions.",
            "Use short bullet points.",
        ],
        "step8_comparison": cmp_rows,
        "step11_sd15": sd15_rows,
        "step11_sdxl": sdxl_rows,
    }

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key and os.path.exists(args.api_key_file):
        api_key = open(args.api_key_file, "r", encoding="utf-8").read().strip()

    summary = "DeepSeek API not available."
    if api_key:
        summary = call_deepseek(json.dumps(prompt, ensure_ascii=False), api_key=api_key, model=args.model)

    lines = [
        "# Step13 DeepSeek Insight Report",
        "",
        "## SD15 vs SDXL by k",
        "",
        "| k | SD15 | SDXL | winner | CI overlap | SD15-real | SDXL-real |",
        "|---:|---:|---:|---|---|---:|---:|",
    ]

    for r in cmp_rows:
        lines.append(
            f"| {r['k']} | {r['sd15_vendi']} | {r['sdxl_vendi']} | {r['winner']} | {r['ci_overlap']} | {r['sd15_gap_to_real']} | {r['sdxl_gap_to_real']} |"
        )

    lines.extend(["", "## DeepSeek Narrative", "", summary, ""])

    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved: {args.out_csv}")
    print(f"Saved: {args.out_md}")


if __name__ == "__main__":
    main()
