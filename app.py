# -*- coding: utf-8 -*-
"""
app.py — Gradio frontend for MixLoRA interactive demo.

Usage
-----
    python app.py                     # launch on http://localhost:7860
    python app.py --share             # create a public Gradio link
    python app.py --model-dir my_dir  # custom model directory
"""

import argparse
import json
import os
import sys

import torch
import gradio as gr

from model import (
    ADAPTER_NAMES,
    DEVICE,
    apply_mixlora,
    load_mixlora_model,
)

# ──────────────────────── Global State ─────────────────────────────

MODEL = None
TOKENIZER = None
GATING_NET = None


def initialize_model(model_dir: str):
    """Load the MixLoRA model, tokenizer, and gating network."""
    global MODEL, TOKENIZER, GATING_NET
    print(f"Loading MixLoRA model from '{model_dir}'…")
    MODEL, TOKENIZER, GATING_NET = load_mixlora_model(model_dir, DEVICE)
    print(f"✓ Model loaded on {DEVICE}.")


# ──────────────────────── Inference ────────────────────────────────


def predict(prompt: str, max_tokens: int) -> tuple[str, str, str]:
    """Run MixLoRA inference and return formatted results.

    Returns
    -------
    output_text : str
        The generated text.
    routing_info : str
        Formatted routing weights.
    selected : str
        Name of the selected adapter.
    """
    if not prompt or not prompt.strip():
        return "", "⚠️ Please enter a prompt.", ""

    inputs, sparse_weights, selected, raw_weights = apply_mixlora(
        MODEL, TOKENIZER, GATING_NET, prompt, DEVICE
    )

    outputs = MODEL.generate(**inputs, max_new_tokens=int(max_tokens))
    output_text = TOKENIZER.decode(outputs[0], skip_special_tokens=True)

    # Format routing weights
    lines = []
    for i, name in enumerate(ADAPTER_NAMES):
        w = raw_weights[i].item()
        bar = "█" * int(w * 20) + "░" * (20 - int(w * 20))
        active = " ◀ ACTIVE" if name == selected else ""
        lines.append(f"{name:<12}  {bar}  {w:.4f}{active}")
    routing_info = "\n".join(lines)

    return output_text, routing_info, f"🎯 Selected: **{selected}**"


# ──────────────────────── UI Layout ────────────────────────────────


def load_examples() -> list[list]:
    """Load example prompts from sample_prompts.json."""
    path = os.path.join(os.path.dirname(__file__), "sample_prompts.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [[item["text"], 60] for item in data]
    return [
        ["The product was amazing and I loved it.", 60],
        ["Summarize this review: Great visuals but weak story.", 60],
    ]


def build_ui() -> gr.Blocks:
    """Construct the Gradio Blocks interface."""
    examples = load_examples()

    css = """
    .main-title {
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5em;
        font-weight: 800;
        margin-bottom: 0;
    }
    .subtitle {
        text-align: center;
        color: #6b7280;
        font-size: 1.1em;
        margin-top: 0;
    }
    """

    with gr.Blocks(
        title="MixLoRA — Multi-Skill LLM Demo",
        css=css,
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="purple",
        ),
    ) as demo:
        gr.HTML(
            """
            <h1 class="main-title">🚀 MixLoRA</h1>
            <p class="subtitle">Multi-Skill Language Models via Low-Rank Adapter Mixing</p>
            <hr style="border: 1px solid #e5e7eb; margin: 1em 0;">
            """
        )

        with gr.Row():
            with gr.Column(scale=3):
                prompt_box = gr.Textbox(
                    label="💬 Enter your prompt",
                    placeholder="e.g. Summarize the emotional tone of this review: The service was slow but polite.",
                    lines=4,
                )
                max_tokens_slider = gr.Slider(
                    label="Max new tokens",
                    minimum=10,
                    maximum=200,
                    value=60,
                    step=10,
                )
                run_btn = gr.Button("🔮 Run MixLoRA", variant="primary", size="lg")

            with gr.Column(scale=2):
                selected_md = gr.Markdown(label="Selected Adapter")
                routing_box = gr.Textbox(
                    label="📊 Adapter Routing Weights",
                    lines=3,
                    interactive=False,
                )

        output_box = gr.Textbox(
            label="📝 Generated Output",
            lines=6,
            interactive=False,
        )

        gr.Examples(
            examples=examples,
            inputs=[prompt_box, max_tokens_slider],
            label="📌 Try these examples",
        )

        gr.HTML(
            """
            <div style="text-align:center; color:#9ca3af; margin-top:2em; font-size:0.9em;">
                MixLoRA uses a learned gating network to route prompts to
                specialised LoRA adapters (sentiment / summary) on a frozen
                TinyLlama-1.1B backbone.
            </div>
            """
        )

        # Event binding
        run_btn.click(
            fn=predict,
            inputs=[prompt_box, max_tokens_slider],
            outputs=[output_box, routing_box, selected_md],
        )
        prompt_box.submit(
            fn=predict,
            inputs=[prompt_box, max_tokens_slider],
            outputs=[output_box, routing_box, selected_md],
        )

    return demo


# ═══════════════════════════ Main ═════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="MixLoRA Gradio Demo")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="outputs",
        help="Directory with trained adapters and gating network (default: outputs/).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port to run the server on (default: 7860).",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.model_dir):
        print(f"ERROR: Model directory '{args.model_dir}' not found.")
        print("Run 'python train.py' first to train the model.")
        sys.exit(1)

    initialize_model(args.model_dir)

    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
