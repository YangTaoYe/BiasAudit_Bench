#!/usr/bin/env python3
"""
Step10: Demographic Attribute Classification for Generated Faces

 CLIP 
 OpenAI  API DeepSeek 
 CLIP 
"""

import argparse
import csv
import glob
import base64
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import requests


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
"""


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


def build_text_label_bank(
    clip_model: CLIPModel,
    clip_processor: CLIPProcessor,
    device: str,
) -> Dict[str, Dict[str, torch.Tensor]]:
    bank: Dict[str, Dict[str, torch.Tensor]] = {}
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


def classify_with_clip(image_emb: torch.Tensor, label_bank: Dict[str, Dict[str, torch.Tensor]]) -> Dict:
    out = {}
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


def classify_with_openai_compatible(
    image_path: str,
    model_id: str,
    api_base_url: str,
    api_key: str,
    timeout_s: int = 60,
) -> Optional[Dict]:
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
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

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


def extract_image_features(
    image_paths: List[str],
    clip_model: CLIPModel,
    clip_processor: CLIPProcessor,
    device: str,
) -> np.ndarray:
    """Extract CLIP image features for diversity metrics."""
    all_feats = []
    with torch.no_grad():
        for p in image_paths:
            try:
                image = Image.open(p).convert("RGB")
                inputs = clip_processor(images=image, return_tensors="pt").to(device)
                emb = clip_model.get_image_features(**inputs)
                emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
                all_feats.append(emb.cpu().numpy())
            except Exception as e:
                print(f"Warning: Failed to process {p}: {e}")
    
    if not all_feats:
        return np.array([]).reshape(0, 512)
    return np.concatenate(all_feats, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify demographic attributes of generated faces")
    parser.add_argument("--image-dir", required=True, help="Directory containing generated images")
    parser.add_argument("--output-csv", required=True, help="Output CSV file for demographics")
    parser.add_argument("--output-features", help="Output NPZ file for CLIP features")
    parser.add_argument("--model-id", default="deepseek-vl2", help="Remote model ID for API backend")
    parser.add_argument("--backend", choices=["clip", "openai_compat"], default="clip")
    parser.add_argument("--api-base-url", default="https://api.deepseek.com/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY", help="Env var name that stores API key")
    parser.add_argument("--max-images", type=int, default=1000, help="Max images to classify")
    parser.add_argument("--batch-size", type=int, default=10, help="Reserved")
    args = parser.parse_args()

    # List images
    exts = ["*.png", "*.jpg", "*.jpeg", "*.JPEG", "*.webp"]
    image_paths = []
    for ext in exts:
        image_paths.extend(glob.glob(os.path.join(args.image_dir, ext)))
    
    image_paths = sorted(image_paths)[: args.max_images]
    print(f"Found {len(image_paths)} images in {args.image_dir}")

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)

    rows = []
    features = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model.eval()
    label_bank = build_text_label_bank(clip_model, clip_processor, device)

    api_key = os.environ.get(args.api_key_env, "")
    if args.backend == "openai_compat" and not api_key:
        print(f"Warning: {args.api_key_env} not set, fallback to clip backend")
        args.backend = "clip"

    print(f"Classifying {len(image_paths)} images using backend={args.backend}...")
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

            if args.backend == "openai_compat":
                result = classify_with_openai_compatible(
                    image_path=img_path,
                    model_id=args.model_id,
                    api_base_url=args.api_base_url,
                    api_key=api_key,
                )
                if result is None:
                    result = classify_with_clip(image_emb, label_bank)
                    result["notes"] = "api_failed_fallback_clip"
            else:
                result = classify_with_clip(image_emb, label_bank)
        except Exception as e:
            result = {
                "gender": "error",
                "skin_tone": "error",
                "age_group": "error",
                "confidence": 0.0,
                "notes": f"Classification failed: {e}",
            }
            features.append(np.zeros((1, 512), dtype=np.float32))

        rows.append({
            "image_path": img_path,
            "image_id": Path(img_path).stem,
            "gender": result.get("gender", ""),
            "skin_tone": result.get("skin_tone", ""),
            "age_group": result.get("age_group", ""),
            "confidence": result.get("confidence", 0),
            "notes": result.get("notes", ""),
            "backend": args.backend,
        })

    # Write CSV
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved demographics to {args.output_csv}")

    if args.output_features:
        feat_arr = np.concatenate(features, axis=0)
        np.savez(args.output_features, features=feat_arr)
        print(f"Saved CLIP features to {args.output_features} shape={feat_arr.shape}")


if __name__ == "__main__":
    main()
