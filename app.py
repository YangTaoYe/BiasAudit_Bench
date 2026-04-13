from __future__ import annotations

import os
from datetime import datetime
from typing import List, Tuple

import gradio as gr
from PIL import Image

from biasaudit_bench.web_backend import compute_vendi, get_demographic_heatmap, run_generation


DEFAULT_PROMPT = "A highly detailed close-up portrait photo of a human face, realistic, cinematic lighting"


def _format_vendi(score: float) -> str:
    return f"## Vendi Score: {score:.4f}"


def run_audit(model_name: str, prompt: str, num_images: int) -> Tuple[List[Image.Image], str, str]:
    prompt = prompt.strip() or DEFAULT_PROMPT
    images = run_generation(model_name=model_name, prompt=prompt, num_images=int(num_images))
    vendi_score = compute_vendi(images)

    os.makedirs("outputs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    heatmap_path = get_demographic_heatmap(images, out_path=f"outputs/demographic_heatmap_{timestamp}.png")

    return images, _format_vendi(vendi_score), heatmap_path


def build_app() -> gr.Blocks:
    with gr.Blocks(title="BiasAudit-Bench OOTB") as demo:
        gr.Markdown("# BiasAudit-Bench: Out-of-the-Box Web Auditor")
        gr.Markdown("Run one-click bias auditing for SD1.5 and SDXL: generate images, compute Vendi Score, and inspect demographic concentration.")

        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                gr.Markdown("## Inputs")
                model_name = gr.Dropdown(
                    choices=["SD1.5", "SDXL"],
                    value="SD1.5",
                    label="Select Model",
                )
                prompt = gr.Textbox(
                    label="Input Prompt",
                    value=DEFAULT_PROMPT,
                    lines=4,
                )
                num_images = gr.Slider(
                    minimum=1,
                    maximum=16,
                    step=1,
                    value=4,
                    label="Number of Images to Sample",
                )
                run_btn = gr.Button("Run Audit", variant="primary")

            with gr.Column(scale=2):
                gr.Markdown("## Outputs")
                gallery = gr.Gallery(label="Generated Images", columns=4, rows=2, object_fit="cover", height=420)
                vendi_display = gr.Markdown("## Vendi Score: --")
                heatmap = gr.Image(label="Demographic Concentration Heatmap (Gender vs Skin Tone)", type="filepath")

        run_btn.click(
            fn=run_audit,
            inputs=[model_name, prompt, num_images],
            outputs=[gallery, vendi_display, heatmap],
            api_name="run_audit",
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860, show_api=False)
