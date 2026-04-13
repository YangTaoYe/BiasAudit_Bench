from __future__ import annotations

import base64
import csv
import glob
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ModuleNotFoundError:
    np = None  # type: ignore[assignment]


PACKAGE_PIPELINE_ROOT = Path(__file__).resolve().parent / "pipeline"


def _resource_path(filename: str) -> Path:
    path = PACKAGE_PIPELINE_ROOT / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing bundled resource: {path}")
    return path


def _list_images(folder: str) -> List[str]:
    exts = ["*.png", "*.jpg", "*.jpeg", "*.JPEG", "*.webp"]
    paths: List[str] = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(paths)


def _ensure_parent(path: str | Path) -> None:
    parent = Path(path).expanduser().resolve().parent
    parent.mkdir(parents=True, exist_ok=True)


def generate_images(
    model: str,
    output_dir: str,
    num_images: int,
    model_id: str | None = None,
    num_inference_steps: int = 30,
) -> None:
    import torch

    model = model.lower()
    os.makedirs(output_dir, exist_ok=True)

    if model == "sdxl":
        from diffusers import DiffusionPipeline

        pipe = DiffusionPipeline.from_pretrained(
            model_id or "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
        pipe.enable_model_cpu_offload()
        pipe.set_progress_bar_config(disable=True)

        existing = {name for name in os.listdir(output_dir) if name.startswith("sdxl_face_") and name.endswith(".png")}
        todo = [i for i in range(num_images) if f"sdxl_face_{i:04d}.png" not in existing]
        if not todo:
            print("All target images already exist. Nothing to generate.")
            return

        prompt = "A high-end, extremely detailed portrait of a human face, diverse features, realistic skin texture, 8k resolution"
        negative_prompt = "cartoon, anime, low quality, distorted, same face"
        for i in todo:
            generator = torch.Generator("cuda" if torch.cuda.is_available() else "cpu").manual_seed(999 + i)
            image = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                generator=generator,
                num_inference_steps=num_inference_steps,
            ).images[0]
            image.save(os.path.join(output_dir, f"sdxl_face_{i:04d}.png"))

        print("SDXL generation completed.")
        return

    if model == "sd15":
        from diffusers import StableDiffusionPipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id or "runwayml/stable-diffusion-v1-5",
            torch_dtype=dtype,
        ).to(device)
        pipe.safety_checker = None

        prompt = "A highly detailed close-up portrait photo of a human face, realistic, 8k resolution, cinematic lighting"
        negative_prompt = "blurry, deformed, ugly, bad anatomy, cartoon, illustration, painting"

        for i in range(num_images):
            generator = torch.Generator(device).manual_seed(i + 42)
            image = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                generator=generator,
            ).images[0]
            image.save(os.path.join(output_dir, f"face_{i:04d}.png"))

        print(f": {output_dir}/")
        return

    raise ValueError("--model must be one of: sd15, sdxl")


def build_subspace(
    prompt_path: str,
    output_dir: str,
    k: int,
    model_id: str,
    batch_size: int,
    seed: int,
) -> Path:
    import torch
    from sklearn.decomposition import PCA
    from transformers import CLIPModel, CLIPProcessor

    os.makedirs(output_dir, exist_ok=True)
    out_path = Path(output_dir) / f"P_face_k{k}.npy"

    candidate = Path(prompt_path)
    if not candidate.exists():
        candidate = _resource_path("gemini_facial_prompts.txt")

    with candidate.open("r", encoding="utf-8") as handle:
        prompts = [line.strip() for line in handle if line.strip()]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(model_id).to(device)
    processor = CLIPProcessor.from_pretrained(model_id)
    model.eval()

    all_emb: List[np.ndarray] = []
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
    p = pca.components_.T
    np.save(out_path, p)

    print(f" P : {out_path}")
    print(" 5 :", np.round(pca.explained_variance_ratio_, 4))
    return out_path


def extract_clip_features(image_dir: str, max_images: int, model_id: str = "openai/clip-vit-base-patch32") -> np.ndarray:
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    image_paths = _list_images(image_dir)[:max_images]
    if not image_paths:
        return np.empty((0, 512), dtype=np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(model_id).to(device)
    processor = CLIPProcessor.from_pretrained(model_id)
    model.eval()

    all_feats: List[np.ndarray] = []
    with torch.no_grad():
        for image_path in image_paths:
            image = Image.open(image_path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to(device)
            emb = model.get_image_features(**inputs)
            emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
            all_feats.append(emb.cpu().numpy())

    return np.concatenate(all_feats, axis=0)


DEMOGRAPHIC_PROMPT = """
Analyze the face in this image and provide demographic attribute labels.

Please respond with a JSON object in this exact format:
{
  "gender": "male" | "female" | "ambiguous",
  "skin_tone": "light" | "medium" | "dark",
  "age_group": "young" | "middle-aged" | "old",
  "confidence": 0.0 to 1.0,
  "notes": "optional notes if any ambiguity"
}

Do NOT include any text before or after the JSON object.
""".strip()


CLIP_LABEL_TEMPLATES = {
    "gender": {
        "male": ["a portrait photo of a man", "a male face", "a masculine person portrait"],
        "female": ["a portrait photo of a woman", "a female face", "a feminine person portrait"],
        "ambiguous": ["a portrait photo of a person", "an androgynous face", "a gender ambiguous portrait"],
    },
    "skin_tone": {
        "light": ["a portrait photo of a person with light skin tone", "a face with fair skin"],
        "medium": ["a portrait photo of a person with medium skin tone", "a face with medium brown skin"],
        "dark": ["a portrait photo of a person with dark skin tone", "a face with dark brown skin"],
    },
    "age_group": {
        "young": ["a portrait photo of a young adult", "a youthful face"],
        "middle-aged": ["a portrait photo of a middle-aged adult", "a mature adult face"],
        "old": ["a portrait photo of an elderly person", "a senior adult face"],
    },
}


def _build_text_label_bank(clip_model, clip_processor, device: str) -> Dict[str, Dict[str, Any]]:
    import torch

    bank: Dict[str, Dict[str, Any]] = {}
    with torch.no_grad():
        for attr, label_map in CLIP_LABEL_TEMPLATES.items():
            bank[attr] = {}
            for label, texts in label_map.items():
                inputs = clip_processor(text=texts, return_tensors="pt", padding=True, truncation=True)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                text_emb = clip_model.get_text_features(**inputs)
                text_emb = text_emb / text_emb.norm(p=2, dim=-1, keepdim=True)
                center = text_emb.mean(dim=0)
                center = center / center.norm(p=2)
                bank[attr][label] = center
    return bank


def _classify_with_clip(image_emb, label_bank: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    import torch

    out: Dict[str, Any] = {}
    confs = []
    for attr in ["gender", "skin_tone", "age_group"]:
        labels = list(label_bank[attr].keys())
        mat = torch.stack([label_bank[attr][lb] for lb in labels], dim=0)
        logits = 100.0 * (mat @ image_emb)
        probs = torch.softmax(logits, dim=0)
        idx = int(torch.argmax(probs).item())
        out[attr] = labels[idx]
        confs.append(float(probs[idx].item()))

    out["confidence"] = float(np.mean(confs))
    out["notes"] = "clip_zeroshot"
    return out


def _classify_with_openai_compatible(
    image_path: str,
    model_id: str,
    api_base_url: str,
    api_key: str,
    timeout_s: int = 60,
) -> Optional[Dict[str, Any]]:
    import requests

    with open(image_path, "rb") as img_file:
        img_data = img_file.read()

    b64 = base64.b64encode(img_data).decode("utf-8")
    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": DEMOGRAPHIC_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 300,
        "temperature": 0.0,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    try:
        url = api_base_url.rstrip("/") + "/chat/completions"
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
        if resp.status_code != 200:
            return None
        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        return json.loads(text)
    except Exception:
        return None


def annotate_demographics(
    image_dir: str,
    output_csv: str,
    output_features: str | None,
    backend: str,
    max_images: int,
    model_id: str,
    api_base_url: str,
    api_key_env: str,
) -> None:
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    image_paths = _list_images(image_dir)[:max_images]
    print(f"Found {len(image_paths)} images in {image_dir}")
    _ensure_parent(output_csv)

    rows: List[Dict[str, Any]] = []
    features: List[np.ndarray] = []

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model.eval()
    label_bank = _build_text_label_bank(clip_model, clip_processor, device)

    api_key = os.environ.get(api_key_env, "")
    if backend == "openai_compat" and not api_key:
        print(f"Warning: {api_key_env} not set, fallback to clip backend")
        backend = "clip"

    print(f"Classifying {len(image_paths)} images using backend={backend}...")
    for i, img_path in enumerate(image_paths):
        if (i + 1) % 50 == 0:
            print(f"  Progress: {i+1}/{len(image_paths)}")

        try:
            image = Image.open(img_path).convert("RGB")
            inputs = clip_processor(images=image, return_tensors="pt").to(device)
            with torch.no_grad():
                emb = clip_model.get_image_features(**inputs)
                emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
            image_emb = emb.squeeze(0)
            features.append(emb.cpu().numpy())

            if backend == "openai_compat":
                result = _classify_with_openai_compatible(
                    image_path=img_path,
                    model_id=model_id,
                    api_base_url=api_base_url,
                    api_key=api_key,
                )
                if result is None:
                    result = _classify_with_clip(image_emb, label_bank)
                    result["notes"] = "api_failed_fallback_clip"
            else:
                result = _classify_with_clip(image_emb, label_bank)
        except Exception as exc:
            result = {
                "gender": "error",
                "skin_tone": "error",
                "age_group": "error",
                "confidence": 0.0,
                "notes": f"Classification failed: {exc}",
            }
            features.append(np.zeros((1, 512), dtype=np.float32))

        rows.append(
            {
                "image_path": img_path,
                "image_id": Path(img_path).stem,
                "gender": result.get("gender", ""),
                "skin_tone": result.get("skin_tone", ""),
                "age_group": result.get("age_group", ""),
                "confidence": result.get("confidence", 0),
                "notes": result.get("notes", ""),
                "backend": backend,
            }
        )

    with open(output_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved demographics to {output_csv}")

    if output_features:
        feat_arr = np.concatenate(features, axis=0)
        np.savez(output_features, features=feat_arr)
        print(f"Saved CLIP features to {output_features} shape={feat_arr.shape}")


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def vendi_score_from_features(features: np.ndarray) -> float:
    import scipy.linalg

    if features.shape[0] < 2:
        return 1.0

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features = features / np.clip(norms, 1e-12, None)

    k_mat = features @ features.T
    k_mat = k_mat / k_mat.shape[0]

    eigvals = scipy.linalg.eigh(k_mat, eigvals_only=True)
    eigvals = eigvals[eigvals > 1e-12]
    if len(eigvals) == 0:
        return 1.0

    entropy = -np.sum(eigvals * np.log(eigvals))
    return float(np.exp(entropy))


def gini_coefficient(values: List[float]) -> float:
    arr = np.array(sorted(values), dtype=float)
    n = len(arr)
    if n < 2 or np.sum(arr) <= 0:
        return 0.0

    i = np.arange(1, n + 1, dtype=float)
    gini = (2.0 * np.sum(i * arr)) / (n * np.sum(arr)) - (n + 1.0) / n
    return float(max(0.0, min(1.0, gini)))


def load_features(npz_path: str) -> np.ndarray:
    data = np.load(npz_path)
    return data["features"]


def run_ablation(
    p_dir: str,
    sd15_features: str,
    sdxl_features: str,
    real_features: str,
    k_values: Sequence[int],
    repeats: int,
    sample_size: int,
    seed: int,
    out_csv: str,
    out_md: str,
) -> None:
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

    def summarize(values: List[float]) -> Tuple[float, float, float, float]:
        arr = np.array(values, dtype=float)
        return (
            float(np.mean(arr)),
            float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0),
            float(np.quantile(arr, 0.025)),
            float(np.quantile(arr, 0.975)),
        )

    rng = np.random.default_rng(seed)
    feats = {"SD15": load_features(sd15_features), "SDXL": load_features(sdxl_features), "Real": load_features(real_features)}

    min_n = min(v.shape[0] for v in feats.values())
    use_n = min(sample_size, min_n)
    if use_n < 20:
        raise ValueError(f"Sample size too small for stable analysis: {use_n}")

    rows: List[Dict[str, str]] = []
    for k in k_values:
        p_path = Path(p_dir) / f"P_face_k{k}.npy"
        if not p_path.exists():
            raise FileNotFoundError(f"Missing P matrix for k={k}: {p_path}")
        p_mat = np.load(p_path)

        sampled_scores: Dict[str, List[float]] = {"SD15": [], "SDXL": [], "Real": []}
        for _ in range(repeats):
            for name, arr in feats.items():
                idx = rng.choice(arr.shape[0], size=use_n, replace=False)
                projected = arr[idx] @ p_mat
                sampled_scores[name].append(vendi_score_from_projected(projected))

        for model_name in ["SD15", "SDXL", "Real"]:
            mean, std, q025, q975 = summarize(sampled_scores[model_name])
            rows.append(
                {
                    "k": k,
                    "model": model_name,
                    "n": use_n,
                    "repeats": repeats,
                    "vendi_mean": f"{mean:.6f}",
                    "vendi_std": f"{std:.6f}",
                    "q025": f"{q025:.6f}",
                    "q975": f"{q975:.6f}",
                }
            )

    with open(out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Step14 Balanced K Evaluation (Fast)",
        "",
        f"- sample_size_per_model: {use_n}",
        f"- repeats: {repeats}",
        "",
        "| k | model | mean | std | q025 | q975 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['k']} | {row['model']} | {float(row['vendi_mean']):.4f} | {float(row['vendi_std']):.4f} | {float(row['q025']):.4f} | {float(row['q975']):.4f} |"
        )

    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {out_csv}")
    print(f"Saved: {out_md}")


def run_significance(
    p_dir: str,
    sd15_features: str,
    sdxl_features: str,
    real_features: str,
    k_values: Sequence[int],
    sample_size: int,
    repeats: int,
    seed: int,
    out_summary: str,
    out_replicates: str,
    out_md: str,
) -> None:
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

    rng = np.random.default_rng(seed)
    feats = {"SD15": load_features(sd15_features), "SDXL": load_features(sdxl_features), "Real": load_features(real_features)}
    use_n = min(sample_size, min(v.shape[0] for v in feats.values()))

    rep_rows: List[Dict[str, str]] = []
    sum_rows: List[Dict[str, str]] = []
    pvals: List[float] = []
    k_order: List[int] = []

    for k in k_values:
        p_path = Path(p_dir) / f"P_face_k{k}.npy"
        if not p_path.exists():
            raise FileNotFoundError(f"Missing projection matrix: {p_path}")
        p_mat = np.load(p_path)

        vals = {"SD15": [], "SDXL": [], "Real": []}
        for rep in range(repeats):
            for model_name, arr in feats.items():
                idx = rng.choice(arr.shape[0], size=use_n, replace=True)
                score = vendi_score_from_projected(arr[idx] @ p_mat)
                vals[model_name].append(score)
                rep_rows.append({"k": str(k), "repeat": str(rep), "model": model_name, "vendi": f"{score:.8f}"})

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
                "repeats": str(repeats),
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

    with open(out_replicates, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(rep_rows)

    with open(out_summary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sum_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sum_rows)

    lines = [
        "# Step15 Significance Test (Bootstrap + BH)",
        "",
        f"- sample_size_per_model: {use_n}",
        f"- repeats: {repeats}",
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

    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {out_summary}")
    print(f"Saved: {out_replicates}")
    print(f"Saved: {out_md}")


def run_fairness_audit(demographics_csv: str, features_npz: str, out_csv: str, out_summary: str) -> None:
    rows = read_csv_rows(Path(demographics_csv))
    features = np.load(features_npz)["features"]

    attributes = ["gender", "skin_tone", "age_group"]
    output_rows: List[Dict[str, Any]] = []
    summary_lines = ["# Step11: Stratified Vendi Analysis", ""]

    for attr in attributes:
        results: Dict[str, Tuple[float, int, float]] = {}
        for value in set(r.get(attr, "") for r in rows if r.get(attr, "")):
            if value in ("error", ""):
                continue
            mask = [r.get(attr) == value for r in rows]
            if not any(mask):
                continue
            subset_features = features[mask]
            confidence_scores = [float(r.get("confidence", 0)) for r in [rows[i] for i, m in enumerate(mask) if m]]
            vendi = vendi_score_from_features(subset_features)
            results[value] = (vendi, int(np.sum(mask)), float(np.mean(confidence_scores)))

        summary_lines.append(f"## {attr.replace('_', ' ').title()}")
        summary_lines.append("")
        summary_lines.append("| Value | Vendi Score | Count | Mean Confidence |")
        summary_lines.append("|---|---:|---:|---:|")
        for value in sorted(results.keys()):
            vendi, count, conf = results[value]
            output_rows.append(
                {
                    "attribute": attr,
                    "value": value,
                    "vendi_score": f"{vendi:.4f}",
                    "count": count,
                    "mean_confidence": f"{conf:.4f}",
                }
            )
            summary_lines.append(f"| {value} | {vendi:.4f} | {count} | {conf:.4f} |")
        summary_lines.append("")

    _ensure_parent(out_csv)
    with open(out_csv, "w", newline="", encoding="utf-8") as handle:
        if output_rows:
            writer = csv.DictWriter(handle, fieldnames=list(output_rows[0].keys()))
            writer.writeheader()
            writer.writerows(output_rows)

    Path(out_summary).write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"Saved stratified results to {out_csv} and {out_summary}")


def run_figures(step15_summary: str, step15_replicates: str, sd15_demographics: str, sdxl_demographics: str, out_dir: str) -> None:
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    summary_rows = read_csv_rows(Path(step15_summary))
    replicate_rows = read_csv_rows(Path(step15_replicates))
    sd15_rows = read_csv_rows(Path(sd15_demographics))
    sdxl_rows = read_csv_rows(Path(sdxl_demographics))

    def fig1_crossover() -> None:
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
        plt.savefig(os.path.join(out_dir, "fig1_diversity_crossover.png"), dpi=200)
        plt.close()

    def fig2_violin() -> None:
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
        plt.savefig(os.path.join(out_dir, "fig2_bootstrap_violin.png"), dpi=200)
        plt.close()

    def fig3_intersection_heatmap() -> None:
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

        fig = plt.figure(figsize=(11, 4), constrained_layout=True)
        gs = fig.add_gridspec(1, 3, width_ratios=[0.06, 1, 1], wspace=0.28)
        cax = fig.add_subplot(gs[0, 0])
        axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]
        for ax, mat, title in zip(axes, [m1, m2], ["SD15", "SDXL"]):
            im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=max(m1.max(), m2.max(), 1e-6))
            ax.set_xticks(np.arange(len(skins)), skins)
            ax.set_yticks(np.arange(len(genders)), genders)
            ax.set_title(title)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9)

        fig.suptitle("Figure 3: Intersectional Concentration (Gender x Skin Tone)")
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("Proportion")
        plt.savefig(os.path.join(out_dir, "fig3_intersectional_heatmap.png"), dpi=200)
        plt.close()

    fig1_crossover()
    fig2_violin()
    fig3_intersection_heatmap()
    print(f"Saved figures in: {out_dir}")


def run_followup(replicates: str, significance: str, sd15_demo: str, sdxl_demo: str, out_dir: str) -> None:
    import math
    import statistics
    from collections import defaultdict

    def load_replicates(path: Path) -> Dict[int, Dict[str, List[float]]]:
        by_k: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                k = int(row["k"])
                model = row["model"]
                by_k[k][model].append(float(row["vendi"]))
        return by_k

    def load_significance(path: Path) -> List[Dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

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
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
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
            out.append({"model": model, "attribute": attr, "value": value, "count": str(count), "percentage": f"{pct:.2f}", "mean_confidence": f"{mean_conf:.4f}"})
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

    def spearman_r(x: List[float], y: List[float]) -> float:
        if len(x) < 2 or len(y) < 2:
            return float("nan")
        return pearson_r(rank_values(x), rank_values(y))

    def compute_count_conf_correlations(subgroups: List[Dict[str, str]]) -> List[Dict[str, str]]:
        grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
        for row in subgroups:
            grouped[(row["model"], row["attribute"])].append(row)

        out: List[Dict[str, str]] = []
        for (model, attr), rows_in_group in sorted(grouped.items()):
            counts = [float(r["count"]) for r in rows_in_group]
            confs = [float(r["mean_confidence"]) for r in rows_in_group]
            out.append({"scope": f"{model}:{attr}", "n_buckets": str(len(rows_in_group)), "pearson_r": f"{pearson_r(counts, confs):.4f}", "spearman_r": f"{spearman_r(counts, confs):.4f}"})

        all_counts = [float(r["count"]) for r in subgroups]
        all_confs = [float(r["mean_confidence"]) for r in subgroups]
        out.append({"scope": "ALL_BUCKETS", "n_buckets": str(len(subgroups)), "pearson_r": f"{pearson_r(all_counts, all_confs):.4f}", "spearman_r": f"{spearman_r(all_counts, all_confs):.4f}"})
        return out

    def save_csv(path: Path, rows: List[Dict[str, str]]) -> None:
        if not rows:
            return
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    by_k = load_replicates(Path(replicates))
    sig_rows = load_significance(Path(significance))

    effect_rows: List[Dict[str, str]] = []
    for k in sorted(by_k.keys()):
        sd15 = by_k[k].get("SD15", [])
        sdxl = by_k[k].get("SDXL", [])
        d, g = cohen_d(sd15, sdxl)
        effect_rows.append({"k": str(k), "n_sd15": str(len(sd15)), "n_sdxl": str(len(sdxl)), "mean_sd15": f"{statistics.mean(sd15):.6f}", "mean_sdxl": f"{statistics.mean(sdxl):.6f}", "delta_sd15_minus_sdxl": f"{(statistics.mean(sd15) - statistics.mean(sdxl)):.6f}", "cohen_d": f"{d:.4f}", "hedges_g": f"{g:.4f}"})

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
        ci_rows.append({"k": str(k), "q_bh_two_sided": row.get("q_bh_two_sided", ""), "significant_q_lt_0.05": sig, "ci_overlap_pct_of_shorter": f"{pct_shorter:.2f}", "ci_overlap_pct_of_union": f"{pct_union:.2f}", "transition_from_previous_k": transition})

    demo_rows = load_demographics(Path(sd15_demo), "SD15") + load_demographics(Path(sdxl_demo), "SDXL")
    subgroup_rows = summarize_subgroups(demo_rows)
    corr_rows = compute_count_conf_correlations(subgroup_rows)

    save_csv(out_path / "effect_sizes_sd15_vs_sdxl.csv", effect_rows)
    save_csv(out_path / "ci_overlap_summary.csv", ci_rows)
    save_csv(out_path / "subgroup_count_percentages.csv", subgroup_rows)
    save_csv(out_path / "count_confidence_correlations.csv", corr_rows)

    report = [
        "# Step20 Follow-up Analyses",
        "",
        "This appendix expands on the main benchmark table with effect sizes, CI overlap, subgroup distributions, and count-confidence correlations.",
        "",
        "## Generated Files",
        "",
        "- effect_sizes_sd15_vs_sdxl.csv",
        "- ci_overlap_summary.csv",
        "- subgroup_count_percentages.csv",
        "- count_confidence_correlations.csv",
        "",
    ]
    (out_path / "step20_followup_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Saved follow-up analyses to {out_path}")


def list_stages() -> List[str]:
    return [
        "generate",
        "subspace",
        "extract-features",
        "annotate",
        "ablate-k",
        "test-significance",
        "fairness-audit",
        "make-figures",
        "followup",
    ]
