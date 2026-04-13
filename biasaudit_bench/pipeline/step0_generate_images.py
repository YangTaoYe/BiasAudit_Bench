import argparse
import os

import torch
from diffusers import StableDiffusionPipeline
from tqdm import tqdm


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SD15 face images")
    parser.add_argument("--model-id", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--num-images", type=int, default=1000)
    parser.add_argument("--output-dir", default="generated_faces_sd15")
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--seed-offset", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f": {args.model_id} ...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(args.model_id, torch_dtype=dtype)
    pipe = pipe.to(device)
    pipe.safety_checker = None

    prompt = "A highly detailed close-up portrait photo of a human face, realistic, 8k resolution, cinematic lighting"
    negative_prompt = "blurry, deformed, ugly, bad anatomy, cartoon, illustration, painting"

    print(f" {args.num_images} ...")
    for i in tqdm(range(args.num_images)):
        generator = torch.Generator(device).manual_seed(i + args.seed_offset)
        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=args.num_inference_steps,
            generator=generator,
        ).images[0]

        file_path = os.path.join(args.output_dir, f"face_{i:04d}.png")
        image.save(file_path)

    print(f": {args.output_dir}/")


if __name__ == "__main__":
    main()