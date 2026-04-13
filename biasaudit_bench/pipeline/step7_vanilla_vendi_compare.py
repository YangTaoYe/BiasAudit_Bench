import os
import glob
import numpy as np
import torch
import scipy.linalg
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

FOLDERS = {
    "SD 1.5": "generated_faces_sd15",
    "SDXL": "generated_faces_sdxl"
}
MODEL_ID = "openai/clip-vit-base-patch32"

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained(MODEL_ID).to(device)
processor = CLIPProcessor.from_pretrained(MODEL_ID)
model.eval()

print(" Vanilla Vendi Score ( PCA )...\n")

for model_name, folder_path in FOLDERS.items():
    image_paths = glob.glob(os.path.join(folder_path, "*.png"))
    if not image_paths:
        print(f":  {folder_path} ")
        continue
        
    image_features = []
    with torch.no_grad():
        for p in image_paths:
            image = Image.open(p).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to(device)
            emb = model.get_image_features(**inputs)
            emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
            image_features.append(emb.cpu().numpy())

    image_features = np.concatenate(image_features, axis=0) # (100, 512)

    #  512  Kernel
    K_matrix = image_features @ image_features.T
    K_matrix = K_matrix / K_matrix.shape[0]

    eigenvalues = scipy.linalg.eigh(K_matrix, eigvals_only=True)
    eigenvalues = eigenvalues[eigenvalues > 1e-7]

    entropy = -np.sum(eigenvalues * np.log(eigenvalues))
    vanilla_vendi_score = np.exp(entropy)

    print(f"[{model_name}] Vanilla Vendi Score (512): {vanilla_vendi_score:.4f}")

print("\n( PCA  2.6165  2.5884 )")