import argparse
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from transformers import CLIPModel, CLIPProcessor


def resolve_prompt_path(prompt_path: str) -> Path:
    candidate = Path(prompt_path)
    if candidate.exists():
        return candidate.resolve()

    bundled = Path(__file__).resolve().with_name("gemini_facial_prompts.txt")
    if bundled.exists():
        return bundled

    raise FileNotFoundError(f"Prompt file not found: {prompt_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CLIP human subspace projection matrix")
    parser.add_argument("--prompt-path", default="gemini_facial_prompts.txt")
    parser.add_argument("--output-dir", default="subspace_output")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--model-id", default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    out_p = os.path.join(args.output_dir, f"P_face_k{args.k}.npy")

    prompt_file = resolve_prompt_path(args.prompt_path)
    with prompt_file.open("r", encoding="utf-8") as handle:
        prompts = [line.strip() for line in handle if line.strip()]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(args.model_id).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_id)
    model.eval()

    all_emb = []
    with torch.no_grad():
        for i in range(0, len(prompts), args.batch_size):
            batch = prompts[i : i + args.batch_size]
            inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            emb = model.get_text_features(**inputs)
            emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
            all_emb.append(emb.cpu().numpy())

    text_emb = np.concatenate(all_emb, axis=0)
    pca = PCA(n_components=args.k, svd_solver="auto", random_state=args.seed)
    pca.fit(text_emb)

    p = pca.components_.T
    np.save(out_p, p)

    print(f" P : {out_p}")
    print(" 5 :", np.round(pca.explained_variance_ratio_, 4))


if __name__ == "__main__":
    main()