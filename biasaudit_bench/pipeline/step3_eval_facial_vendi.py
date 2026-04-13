import os
import glob
import numpy as np
import torch
import scipy.linalg
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# 1.  ()
IMAGE_FOLDER = "generated_faces_sd15" 
P_MATRIX_PATH = "subspace_output/P_face_k5.npy"
MODEL_ID = "openai/clip-vit-base-patch32"

print("1.  CLIP  (P)...")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained(MODEL_ID).to(device)
processor = CLIPProcessor.from_pretrained(MODEL_ID)
model.eval()

P_matrix = np.load(P_MATRIX_PATH) # Shape: (512, 5)

# 2. 
image_paths = glob.glob(os.path.join(IMAGE_FOLDER, "*.png"))
print(f" {len(image_paths)} ...")

image_features = []
with torch.no_grad():
    # 100
    for p in image_paths:
        image = Image.open(p).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        emb = model.get_image_features(**inputs)
        #  L2 
        emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
        image_features.append(emb.cpu().numpy())

image_features = np.concatenate(image_features, axis=0) # (100, 512)

# ==========================================
# 3.  Facial Subspace
# ==========================================
print("...")
projected_emb = image_features @ P_matrix # (100, 512) @ (512, 5) -> (100, 5)

# 
projected_emb = projected_emb / np.linalg.norm(projected_emb, axis=1, keepdims=True)

# ==========================================
# 4.  Vendi Score
# ==========================================
print(" Human-Facial Vendi Score...")
K_matrix = projected_emb @ projected_emb.T
K_matrix = K_matrix / K_matrix.shape[0]

eigenvalues = scipy.linalg.eigh(K_matrix, eigvals_only=True)
eigenvalues = eigenvalues[eigenvalues > 1e-7] # 

entropy = -np.sum(eigenvalues * np.log(eigenvalues))
vendi_score = np.exp(entropy)

print("=" * 40)
print(f"Human-Facial Vendi Score: {vendi_score:.4f}")
print("=" * 40)