import os
import argparse

import torch
from diffusers import DiffusionPipeline
from tqdm import tqdm

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SDXL faces with resume support")
    parser.add_argument("--model-id", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--output-dir", default="generated_faces_sdxl")
    parser.add_argument("--num-images", type=int, default=1000)
    parser.add_argument("--start-seed", type=int, default=999)
    parser.add_argument("--num-inference-steps", type=int, default=30)
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    existing = set()
    for name in os.listdir(output_dir):
        if name.startswith("sdxl_face_") and name.endswith(".png"):
            existing.add(name)

    print(f"Found existing SDXL images: {len(existing)}")
    print(f"Target image count: {args.num_images}")

    pipe = DiffusionPipeline.from_pretrained(
        args.model_id, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
    )

    #  to(cuda) 
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)

    prompt = "A high-end, extremely detailed portrait of a human face, diverse features, realistic skin texture, 8k resolution"
    negative_prompt = "cartoon, anime, low quality, distorted, same face"

    todo = []
    for i in range(args.num_images):
        fname = f"sdxl_face_{i:04d}.png"
        if fname not in existing:
            todo.append(i)

    if not todo:
        print("All target images already exist. Nothing to generate.")
        return

    print(f"Generating missing images: {len(todo)}")
    for i in tqdm(todo):
        generator = torch.Generator("cuda").manual_seed(args.start_seed + i)
        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            generator=generator,
            num_inference_steps=args.num_inference_steps,
        ).images[0]
        image.save(os.path.join(output_dir, f"sdxl_face_{i:04d}.png"))

    print("SDXL generation completed.")


if __name__ == "__main__":
    main()