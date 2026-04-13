#!/usr/bin/env python3
"""Step17: DeepSeek-assisted docstring/type-hint engineering.

This script scans Python files, extracts function/class signatures, and asks a
DeepSeek model to produce:
1) Google-style docstring suggestions
2) Type-hint suggestions for untyped parameters/returns
3) Optional Chinese->English comment polishing notes

It writes suggestions to JSONL and Markdown reports (non-destructive by default).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import time
from pathlib import Path
from typing import Any

import requests


def read_api_key(api_key_env: str, api_key_file: str) -> str:
    key = os.environ.get(api_key_env, "").strip()
    if key:
        return key
    p = Path(api_key_file)
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    return ""


def call_deepseek(prompt: str, api_key: str, model: str, api_base: str) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a senior Python maintainer. Return concise, precise, "
                    "engineering-grade outputs."
                ),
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


def get_node_source(lines: list[str], node: ast.AST) -> str:
    if not hasattr(node, "lineno") or not hasattr(node, "end_lineno"):
        return ""
    start = max(1, int(node.lineno))
    end = max(start, int(node.end_lineno))
    return "\n".join(lines[start - 1 : end])


def collect_targets(py_path: Path) -> list[dict[str, Any]]:
    code = py_path.read_text(encoding="utf-8")
    tree = ast.parse(code)
    lines = code.splitlines()
    out: list[dict[str, Any]] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
            node_type = type(node).__name__
            doc = ast.get_docstring(node)
            source = get_node_source(lines, node)

            missing_type_hints = False
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                missing_type_hints = node.returns is None or any(
                    arg.annotation is None
                    for arg in list(node.args.posonlyargs)
                    + list(node.args.args)
                    + list(node.args.kwonlyargs)
                )

            out.append(
                {
                    "file": str(py_path),
                    "name": name,
                    "node_type": node_type,
                    "lineno": getattr(node, "lineno", None),
                    "has_docstring": bool(doc),
                    "missing_type_hints": missing_type_hints,
                    "source": source,
                }
            )
    return out


def build_prompt(target: dict[str, Any]) -> str:
    return (
        "Task: improve Python documentation quality for this symbol.\n"
        "Return strict JSON with keys: summary, google_docstring, type_hint_suggestions, cn_comment_polish.\n"
        "Do not include markdown fences.\n\n"
        f"File: {target['file']}\n"
        f"Symbol: {target['node_type']} {target['name']}\n"
        f"Has docstring: {target['has_docstring']}\n"
        f"Missing type hints: {target['missing_type_hints']}\n"
        "Source:\n"
        f"{target['source']}\n"
    )


def write_outputs(results: list[dict[str, Any]], out_jsonl: Path, out_md: Path) -> None:
    with out_jsonl.open("w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    lines = ["# Step17 Docstring/Type-Hint Suggestions", ""]
    for item in results:
        t = item["target"]
        s = item["suggestion"]
        lines.append(f"## {t['node_type']} {t['name']} ({t['file']}:{t['lineno']})")
        lines.append("")
        lines.append(f"- has_docstring: {t['has_docstring']}")
        lines.append(f"- missing_type_hints: {t['missing_type_hints']}")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(s, ensure_ascii=False, indent=2))
        lines.append("```")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepSeek docstring assistant")
    parser.add_argument("--glob", default="step*.py", help="Glob for python files")
    parser.add_argument("--api-base", default="https://api.deepseek.com/v1")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--api-key-file", default="deepseek_api")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--out-jsonl", default="step17_docstring_suggestions.jsonl")
    parser.add_argument("--out-md", default="step17_docstring_suggestions.md")
    parser.add_argument("--max-symbols", type=int, default=80)
    parser.add_argument("--progress-every", type=int, default=1, help="Print progress every N symbols")
    parser.add_argument("--save-every", type=int, default=10, help="Persist partial outputs every N symbols")
    args = parser.parse_args()

    key = read_api_key(args.api_key_env, args.api_key_file)
    if not key:
        raise SystemExit("DeepSeek API key not found.")

    py_files = sorted(Path(".").glob(args.glob))
    targets: list[dict[str, Any]] = []
    print(f"[step17] scanning files with glob={args.glob}")
    for p in py_files:
        if p.name.startswith("."):
            continue
        targets.extend(collect_targets(p))

    # Prioritize items lacking docs/hints.
    targets = sorted(
        targets,
        key=lambda x: (x["has_docstring"], not x["missing_type_hints"], x["file"], x["lineno"] or 0),
    )[: args.max_symbols]

    total = len(targets)
    print(f"[step17] candidates={total}, model={args.model}")
    if total == 0:
        print("[step17] no symbols matched. Nothing to do.")
        return

    results: list[dict[str, Any]] = []
    out_jsonl = Path(args.out_jsonl)
    out_md = Path(args.out_md)

    ok_count = 0
    fallback_count = 0
    started = time.time()

    try:
        for idx, t in enumerate(targets, start=1):
            prompt = build_prompt(t)
            text = call_deepseek(prompt, key, args.model, args.api_base)
            try:
                parsed = json.loads(text)
                ok_count += 1
            except Exception:
                parsed = {"raw": text}
                fallback_count += 1

            results.append({"target": t, "suggestion": parsed})

            if idx % args.progress_every == 0 or idx == total:
                elapsed = time.time() - started
                rate = idx / elapsed if elapsed > 0 else 0.0
                eta = (total - idx) / rate if rate > 0 else 0.0
                print(
                    f"[step17] {idx}/{total} | {t['node_type']} {t['name']} | "
                    f"ok={ok_count} fallback={fallback_count} | "
                    f"elapsed={elapsed:.1f}s eta={eta:.1f}s"
                )

            if idx % args.save_every == 0:
                write_outputs(results, out_jsonl, out_md)
                print(f"[step17] partial save: {out_jsonl}, {out_md}")
    except KeyboardInterrupt:
        print("[step17] interrupted by user, saving partial outputs...")
        write_outputs(results, out_jsonl, out_md)
        print(f"[step17] partial saved: {out_jsonl}")
        print(f"[step17] partial saved: {out_md}")
        raise SystemExit(130)

    write_outputs(results, out_jsonl, out_md)
    print(f"Saved: {out_jsonl}")
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
