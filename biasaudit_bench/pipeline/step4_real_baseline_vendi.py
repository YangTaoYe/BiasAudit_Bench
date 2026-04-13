import os
import glob
import numpy as np
import torch
import scipy.linalg
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# ==========================================
# 
# ==========================================
IMAGE_FOLDER = "real_faces_celeba" 
P_MATRIX_PATH = "subspace_output/P_face_k5.npy"
MODEL_ID = "openai/clip-vit-base-patch32"

print("1.  CLIP  (P)...")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained(MODEL_ID).to(device)
processor = CLIPProcessor.from_pretrained(MODEL_ID)
model.eval()

P_matrix = np.load(P_MATRIX_PATH)

# 
image_paths = (glob.glob(os.path.join(IMAGE_FOLDER, "*.png")) + 
               glob.glob(os.path.join(IMAGE_FOLDER, "*.jpg")) + 
               glob.glob(os.path.join(IMAGE_FOLDER, "*.JPEG")))

print(f"2.  {len(image_paths)} ...")

if len(image_paths) == 0:
    print(f" '{IMAGE_FOLDER}' ")
    print(" scp  CelebA ")
    exit()

image_features = []
with torch.no_grad():
    for p in image_paths: 
        image = Image.open(p).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        emb = model.get_image_features(**inputs)
        #  L2 
        emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
        image_features.append(emb.cpu().numpy())

image_features = np.concatenate(image_features, axis=0) # (100, 512)

print("3. ...")
projected_emb = image_features @ P_matrix
projected_emb = projected_emb / np.linalg.norm(projected_emb, axis=1, keepdims=True)

print("4.  Human-Facial Vendi Score...")
K_matrix = projected_emb @ projected_emb.T
K_matrix = K_matrix / K_matrix.shape[0]

eigenvalues = scipy.linalg.eigh(K_matrix, eigvals_only=True)
eigenvalues = eigenvalues[eigenvalues > 1e-7]

entropy = -np.sum(eigenvalues * np.log(eigenvalues))
vendi_score = np.exp(entropy)

print("\n" + "=" * 50)
print("")
print(f"->  (CelebA Baseline) : {vendi_score:.4f}")
print("=" * 50)