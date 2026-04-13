#!/usr/bin/env python3
"""Step19: Academic rewriting + reviewer red-teaming for final report drafts."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import requests


def read_api_key(api_key_env: str, api_key_file: str) -> str:
    key = os.environ.get(api_key_env, "").strip()
    if key:
        return key
    p = Path(api_key_file)
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    return ""


def call_deepseek(prompt: str, api_key: str, model: str, api_base: str, max_tokens: int = 1800) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a strict FAccT/CVPR-style reviewer and scientific editor. "
                    "Be precise and evidence-based."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    resp = requests.post(url, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def split_tex_sections(tex: str) -> list[tuple[str, str]]:
    pat = re.compile(r"\\section\{([^}]+)\}")
    matches = list(pat.finditer(tex))
    if not matches:
        return [("FullDraft", tex)]

    parts: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(tex)
        title = m.group(1)
        body = tex[start:end].strip()
        parts.append((title, body))
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description="Academic rewrite + red-team review")
    parser.add_argument("--tex", default="term2_report.tex")
    parser.add_argument("--api-base", default="https://api.deepseek.com/v1")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--api-key-file", default="deepseek_api")
    parser.add_argument("--rewrite-model", default="deepseek-chat")
    parser.add_argument("--review-model", default="deepseek-reasoner")
    parser.add_argument("--out-rewrite", default="step19_section_rewrites.md")
    parser.add_argument("--out-redteam", default="step19_redteam_qna.md")
    args = parser.parse_args()

    key = read_api_key(args.api_key_env, args.api_key_file)
    if not key:
        raise SystemExit("DeepSeek API key not found.")

    tex_path = Path(args.tex)
    if not tex_path.exists():
        bundled = Path(__file__).resolve().with_name("term2_report.tex")
        if bundled.exists():
            tex_path = bundled
    content = tex_path.read_text(encoding="utf-8")
    sections = split_tex_sections(content)

    rewrite_lines = ["# Step19 Section Rewrites", ""]
    for title, body in sections:
        prompt = (
            "Rewrite this report section for stronger academic clarity, tighter logic, "
            "and reviewer-facing rigor while preserving factual claims. Return markdown only.\n\n"
            f"Section title: {title}\n"
            f"Section text:\n{body[:12000]}"
        )
        rewritten = call_deepseek(prompt, key, args.rewrite_model, args.api_base, max_tokens=1600)
        rewrite_lines.append(f"## {title}")
        rewrite_lines.append("")
        rewrite_lines.append(rewritten)
        rewrite_lines.append("")

    Path(args.out_rewrite).write_text("\n".join(rewrite_lines), encoding="utf-8")

    redteam_prompt = (
        "Act as a harsh conference reviewer. Produce 10 strongest criticisms of this report, "
        "then provide a defense response for each criticism. Output markdown with numbered list.\n\n"
        f"Report draft:\n{content[:30000]}"
    )
    redteam = call_deepseek(redteam_prompt, key, args.review_model, args.api_base, max_tokens=2400)
    Path(args.out_redteam).write_text("# Step19 Red-Team Review and Defense\n\n" + redteam + "\n", encoding="utf-8")

    print(f"Saved: {args.out_rewrite}")
    print(f"Saved: {args.out_redteam}")


if __name__ == "__main__":
    main()
