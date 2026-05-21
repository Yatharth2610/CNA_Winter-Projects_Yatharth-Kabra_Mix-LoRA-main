# -*- coding: utf-8 -*-
"""
inference.py — Run MixLoRA inference from the command line.

Usage
-----
    python inference.py --prompt "Summarize this review: The food was great."
    python inference.py --samples                   # run all sample_prompts.json
    python inference.py --samples --max-tokens 100  # longer outputs
"""

import argparse
import json
import os
import sys

import torch

from model import (
    ADAPTER_NAMES,
    DEVICE,
    apply_mixlora,
    load_mixlora_model,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run MixLoRA inference on prompts."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--prompt",
        type=str,
        help="A single prompt to run inference on.",
    )
    group.add_argument(
        "--samples",
        action="store_true",
        help="Run inference on all prompts from sample_prompts.json.",
    )
    parser.add_argument(
        "--samples-file",
        type=str,
        default="sample_prompts.json",
        help="Path to the JSON file with sample prompts (default: sample_prompts.json).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=60,
        help="Maximum number of new tokens to generate (default: 60).",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="outputs",
        help="Directory containing trained adapters and gating network (default: outputs/).",
    )
    return parser.parse_args()


def run_single_prompt(model, tokenizer, gating_net, prompt, max_tokens):
    """Run inference on a single prompt and print results."""
    inputs, sparse_weights, selected, raw_weights = apply_mixlora(
        model, tokenizer, gating_net, prompt, DEVICE
    )

    print(f"\n{'─' * 60}")
    print(f"  Prompt  : {prompt[:80]}{'…' if len(prompt) > 80 else ''}")
    print(f"  Router  : ", end="")
    for i, name in enumerate(ADAPTER_NAMES):
        print(f"{name}={raw_weights[i].item():.2f}  ", end="")
    print(f"\n  Selected: {selected}")

    outputs = model.generate(**inputs, max_new_tokens=max_tokens)
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print(f"  Output  : {text}")
    print(f"{'─' * 60}")

    return {
        "prompt": prompt,
        "selected_adapter": selected,
        "weights": {
            name: round(raw_weights[i].item(), 4) for i, name in enumerate(ADAPTER_NAMES)
        },
        "output": text,
    }


def main():
    args = parse_args()

    # Verify model directory exists
    if not os.path.isdir(args.model_dir):
        print(f"ERROR: Model directory '{args.model_dir}' not found.")
        print(f"Run 'python train.py' first to train the adapters and gating network.")
        sys.exit(1)

    print(f"\nMixLoRA Inference")
    print(f"Device : {DEVICE}")
    print(f"Models : {args.model_dir}/")

    # Load model
    print("Loading model and adapters…")
    model, tokenizer, gating_net = load_mixlora_model(args.model_dir, DEVICE)
    print("✓ Model loaded.\n")

    if args.prompt:
        # Single prompt mode
        run_single_prompt(model, tokenizer, gating_net, args.prompt, args.max_tokens)

    elif args.samples:
        # Batch mode from sample_prompts.json
        if not os.path.exists(args.samples_file):
            print(f"ERROR: Samples file '{args.samples_file}' not found.")
            sys.exit(1)

        with open(args.samples_file, "r", encoding="utf-8") as f:
            prompts = json.load(f)

        print(f"Running {len(prompts)} sample prompts…")

        results = []
        for item in prompts:
            prompt_text = item["text"]
            result = run_single_prompt(
                model, tokenizer, gating_net, prompt_text, args.max_tokens
            )
            result["scenario"] = item.get("scenario", "unknown")
            results.append(result)

        # Print summary table
        print(f"\n{'═' * 60}")
        print("Summary")
        print(f"{'═' * 60}")
        print(f"{'Scenario':<20} {'Selected':<12} {'Sentiment':>10} {'Summary':>10}")
        print(f"{'─' * 20} {'─' * 12} {'─' * 10} {'─' * 10}")
        for r in results:
            print(
                f"{r['scenario']:<20} {r['selected_adapter']:<12} "
                f"{r['weights']['sentiment']:>10.2f} {r['weights']['summary']:>10.2f}"
            )


if __name__ == "__main__":
    main()
