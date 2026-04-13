import argparse
import csv
import glob
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import scipy.linalg
import torch
from PIL import Image
from sklearn.decomposition import PCA
from transformers import CLIPModel, CLIPProcessor


@dataclass
class ScoreResult:
    model: str
    k: int
    n_images: int
    vendi: float
    ci_low: float
    ci_high: float


def parse_model_dirs(items: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --model-dirs item: {item}. Expected NAME=PATH")
        name, path = item.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"Invalid --model-dirs item: {item}")
        out[name] = path
    return out


def list_images(folder: str) -> List[str]:
    exts = ["*.png", "*.jpg", "*.jpeg", "*.JPEG", "*.webp"]
    paths: List[str] = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(paths)


def vendi_score_from_projected(projected: np.ndarray) -> float:
    norms = np.linalg.norm(projected, axis=1, keepdims=True)
    projected = projected / np.clip(norms, 1e-12, None)

    k_mat = projected @ projected.T
    k_mat = k_mat / k_mat.shape[0]

    eigvals = scipy.linalg.eigh(k_mat, eigvals_only=True)
    eigvals = eigvals[eigvals > 1e-12]
    entropy = -np.sum(eigvals * np.log(eigvals))
    return float(np.exp(entropy))


def bootstrap_ci(
    projected: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    n = projected.shape[0]
    if n_bootstrap <= 0:
        score = vendi_score_from_projected(projected)
        return score, score

    values = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        values.append(vendi_score_from_projected(projected[idx]))

    low = float(np.quantile(values, alpha / 2.0))
    high = float(np.quantile(values, 1.0 - alpha / 2.0))
    return low, high


def build_text_subspace(
    prompt_path: str,
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
    batch_size: int,
    k: int,
    seed: int,
) -> np.ndarray:
    candidate = Path(prompt_path)
    if not candidate.exists():
        bundled = Path(__file__).resolve().with_name("gemini_facial_prompts.txt")
        if bundled.exists():
            candidate = bundled

    with candidate.open("r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]

    all_emb = []
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True)
            inputs = {kk: vv.to(device) for kk, vv in inputs.items()}
            emb = model.get_text_features(**inputs)
            emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
            all_emb.append(emb.cpu().numpy())

    text_emb = np.concatenate(all_emb, axis=0)
    pca = PCA(n_components=k, svd_solver="auto", random_state=seed)
    pca.fit(text_emb)
    return pca.components_.T


def extract_image_features(
    image_paths: List[str],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
) -> np.ndarray:
    all_feats = []
    with torch.no_grad():
        for p in image_paths:
            image = Image.open(p).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to(device)
            emb = model.get_image_features(**inputs)
            emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
            all_feats.append(emb.cpu().numpy())
    return np.concatenate(all_feats, axis=0)


def write_csv(path: str, rows: List[ScoreResult]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "k", "n_images", "vendi", "ci_low", "ci_high"])
        for r in rows:
            writer.writerow([r.model, r.k, r.n_images, f"{r.vendi:.6f}", f"{r.ci_low:.6f}", f"{r.ci_high:.6f}"])


def write_markdown(path: str, rows: List[ScoreResult]) -> None:
    lines = [
        "# Step8: K-Ablation + Bootstrap CI",
        "",
        "| model | k | n_images | vendi | 95% CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.model} | {r.k} | {r.n_images} | {r.vendi:.4f} | [{r.ci_low:.4f}, {r.ci_high:.4f}] |"
        )

    lines.extend(["", "## Gap vs Real", ""])
    by_k: Dict[int, Dict[str, ScoreResult]] = {}
    for r in rows:
        by_k.setdefault(r.k, {})[r.model] = r

    lines.extend([
        "| k | model | gap_to_real |",
        "|---:|---|---:|",
    ])
    for k in sorted(by_k.keys()):
        group = by_k[k]
        if "Real" not in group:
            continue
        real_v = group["Real"].vendi
        for name, rr in sorted(group.items()):
            if name == "Real":
                continue
            gap = rr.vendi - real_v
            lines.append(f"| {k} | {name} | {gap:.4f} |")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run k-ablation and bootstrap CI for Human-Facial Vendi")
    parser.add_argument("--prompt-path", default="gemini_facial_prompts.txt")
    parser.add_argument(
        "--model-dirs",
        nargs="+",
        default=[
            "SD15=generated_faces_sd15",
            "SDXL=generated_faces_sdxl",
            "Real=real_faces_celeba",
        ],
        help="List of NAME=PATH pairs",
    )
    parser.add_argument("--k-values", nargs="+", type=int, default=[2, 3, 5, 8, 10, 16])
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--model-id", default="openai/clip-vit-base-patch32")
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="step8_outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model_dirs = parse_model_dirs(args.model_dirs)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Loading CLIP model: {args.model_id}")
    clip_model = CLIPModel.from_pretrained(args.model_id).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_id)
    clip_model.eval()

    # Extract image features once per folder and reuse for every k.
    folder_feats: Dict[str, np.ndarray] = {}
    for name, folder in model_dirs.items():
        img_paths = list_images(folder)
        if len(img_paths) == 0:
            raise FileNotFoundError(f"No images found in {folder} for model {name}")
        if args.max_images > 0:
            img_paths = img_paths[: args.max_images]
        print(f"[{name}] images: {len(img_paths)}")
        folder_feats[name] = extract_image_features(img_paths, clip_model, processor, device)

    rng = np.random.default_rng(args.seed)
    results: List[ScoreResult] = []

    for k in args.k_values:
        print(f"\n=== Evaluating k={k} ===")
        p_mat = build_text_subspace(
            prompt_path=args.prompt_path,
            model=clip_model,
            processor=processor,
            device=device,
            batch_size=args.batch_size,
            k=k,
            seed=args.seed,
        )

        np.save(os.path.join(args.out_dir, f"P_face_k{k}.npy"), p_mat)

        for name, feats in folder_feats.items():
            projected = feats @ p_mat
            vendi = vendi_score_from_projected(projected)
            ci_low, ci_high = bootstrap_ci(projected, n_bootstrap=args.bootstrap, rng=rng)

            rec = ScoreResult(
                model=name,
                k=k,
                n_images=projected.shape[0],
                vendi=vendi,
                ci_low=ci_low,
                ci_high=ci_high,
            )
            results.append(rec)
            print(f"[{name}] vendi={vendi:.4f} | 95% CI=[{ci_low:.4f}, {ci_high:.4f}]")

    csv_path = os.path.join(args.out_dir, "k_bootstrap_results.csv")
    md_path = os.path.join(args.out_dir, "k_bootstrap_summary.md")
    write_csv(csv_path, results)
    write_markdown(md_path, results)
    print("\nSaved:")
    print(f"- {csv_path}")
    print(f"- {md_path}")


if __name__ == "__main__":
    main()
