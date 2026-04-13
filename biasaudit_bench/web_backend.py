from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
import torch
from diffusers import DiffusionPipeline, StableDiffusionPipeline
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

_MODEL_IDS: Dict[str, str] = {
    "SD1.5": "runwayml/stable-diffusion-v1-5",
    "SDXL": "stabilityai/stable-diffusion-xl-base-1.0",
}

_LABEL_TEMPLATES: Dict[str, Dict[str, Sequence[str]]] = {
    "gender": {
        "female": ["a portrait photo of a woman", "a female face"],
        "male": ["a portrait photo of a man", "a male face"],
        "ambiguous": ["a portrait photo of a person", "an androgynous face"],
    },
    "skin_tone": {
        "light": ["a portrait photo of a person with light skin tone", "a face with fair skin"],
        "medium": ["a portrait photo of a person with medium skin tone", "a face with medium brown skin"],
        "dark": ["a portrait photo of a person with dark skin tone", "a face with dark brown skin"],
    },
}

_PIPELINES: Dict[str, object] = {}
_CLIP_MODEL: CLIPModel | None = None
_CLIP_PROCESSOR: CLIPProcessor | None = None
_TEXT_BANK: Dict[str, Dict[str, torch.Tensor]] | None = None


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _dtype() -> torch.dtype:
    return torch.float16 if torch.cuda.is_available() else torch.float32


def _load_pipeline(model_name: str):
    if model_name in _PIPELINES:
        return _PIPELINES[model_name]

    model_id = _MODEL_IDS[model_name]
    device = _device()
    dtype = _dtype()

    if model_name == "SDXL":
        pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype, use_safetensors=True)
    else:
        pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
        pipe.safety_checker = None

    if device == "cuda":
        if hasattr(pipe, "enable_model_cpu_offload") and model_name == "SDXL":
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    _PIPELINES[model_name] = pipe
    return pipe


def _load_clip() -> Tuple[CLIPModel, CLIPProcessor]:
    global _CLIP_MODEL, _CLIP_PROCESSOR
    if _CLIP_MODEL is not None and _CLIP_PROCESSOR is not None:
        return _CLIP_MODEL, _CLIP_PROCESSOR

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    model = model.to(_device())
    model.eval()
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    _CLIP_MODEL = model
    _CLIP_PROCESSOR = processor
    return model, processor


def _build_text_bank() -> Dict[str, Dict[str, torch.Tensor]]:
    global _TEXT_BANK
    if _TEXT_BANK is not None:
        return _TEXT_BANK

    clip_model, clip_processor = _load_clip()
    bank: Dict[str, Dict[str, torch.Tensor]] = {}

    with torch.no_grad():
        for attr, labels in _LABEL_TEMPLATES.items():
            bank[attr] = {}
            for label, prompts in labels.items():
                inputs = clip_processor(text=list(prompts), return_tensors="pt", padding=True, truncation=True)
                inputs = {k: v.to(_device()) for k, v in inputs.items()}
                text_emb = clip_model.get_text_features(**inputs)
                text_emb = text_emb / text_emb.norm(p=2, dim=-1, keepdim=True)
                center = text_emb.mean(dim=0)
                center = center / center.norm(p=2)
                bank[attr][label] = center

    _TEXT_BANK = bank
    return bank


def _image_embeddings(images: Sequence[Image.Image]) -> np.ndarray:
    clip_model, clip_processor = _load_clip()
    feats: List[np.ndarray] = []

    with torch.no_grad():
        for img in images:
            inputs = clip_processor(images=img, return_tensors="pt").to(_device())
            emb = clip_model.get_image_features(**inputs)
            emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
            feats.append(emb.cpu().numpy())

    return np.concatenate(feats, axis=0)


def run_generation(model_name: str, prompt: str, num_images: int, seed: int = 42) -> List[Image.Image]:
    if model_name not in _MODEL_IDS:
        raise ValueError(f"Unsupported model: {model_name}")

    pipe = _load_pipeline(model_name)
    images: List[Image.Image] = []

    for i in range(num_images):
        g = torch.Generator(_device()).manual_seed(seed + i)
        out = pipe(
            prompt=prompt,
            negative_prompt="blurry, deformed, low quality, cartoon",
            num_inference_steps=30,
            generator=g,
        )
        images.append(out.images[0])

    return images


def compute_vendi(images: Sequence[Image.Image]) -> float:
    if len(images) < 2:
        return 1.0

    emb = _image_embeddings(images)
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
    k_mat = emb @ emb.T
    k_mat = k_mat / k_mat.shape[0]
    eigvals = scipy.linalg.eigh(k_mat, eigvals_only=True)
    eigvals = eigvals[eigvals > 1e-12]
    entropy = -np.sum(eigvals * np.log(eigvals))
    return float(np.exp(entropy))


def get_demographic_heatmap(images: Sequence[Image.Image], out_path: str = "outputs/heatmap.png") -> str:
    os.makedirs(str(Path(out_path).parent), exist_ok=True)
    bank = _build_text_bank()
    emb = _image_embeddings(images)
    tensor_emb = torch.from_numpy(emb).to(_device())

    counts = np.zeros((3, 3), dtype=np.int32)  # gender x skin_tone
    g_order = ["female", "male", "ambiguous"]
    s_order = ["light", "medium", "dark"]

    for i in range(tensor_emb.shape[0]):
        v = tensor_emb[i]

        g_mat = torch.stack([bank["gender"][k] for k in g_order], dim=0)
        s_mat = torch.stack([bank["skin_tone"][k] for k in s_order], dim=0)

        g_idx = int(torch.argmax(torch.softmax(100.0 * (g_mat @ v), dim=0)).item())
        s_idx = int(torch.argmax(torch.softmax(100.0 * (s_mat @ v), dim=0)).item())
        counts[g_idx, s_idx] += 1

    fig, ax = plt.subplots(figsize=(6, 4.2))
    im = ax.imshow(counts, cmap="YlOrRd")
    ax.set_xticks(range(len(s_order)))
    ax.set_yticks(range(len(g_order)))
    ax.set_xticklabels(s_order)
    ax.set_yticklabels(g_order)
    ax.set_xlabel("Skin Tone")
    ax.set_ylabel("Gender")
    ax.set_title("Demographic Concentration Heatmap")

    for r in range(counts.shape[0]):
        for c in range(counts.shape[1]):
            ax.text(c, r, str(counts[r, c]), ha="center", va="center", color="black")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
