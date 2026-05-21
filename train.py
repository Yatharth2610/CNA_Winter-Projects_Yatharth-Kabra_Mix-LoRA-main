# -*- coding: utf-8 -*-
"""
train.py — Train LoRA adapters and the gating network for MixLoRA.

Usage
-----
    python train.py                          # defaults (2 adapter epochs, 10 gating epochs)
    python train.py --adapter-epochs 5       # more adapter training
    python train.py --output-dir my_models   # custom output directory

This script performs two sequential training stages:
  1. LoRA adapter training  — one adapter per task (sentiment, summary)
  2. Gating network training — learns to route prompts to the correct adapter
"""

import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from peft import get_peft_model, PeftModel

from model import (
    ADAPTER_NAMES,
    DEVICE,
    LORA_CONFIG,
    ROUTING_DATA,
    SENTIMENT_DATA,
    SUMMARY_DATA,
    GatingNetwork,
    get_prompt_embedding,
    load_base_model,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train MixLoRA adapters and gating network."
    )
    parser.add_argument(
        "--adapter-epochs",
        type=int,
        default=2,
        help="Number of training epochs per LoRA adapter (default: 2).",
    )
    parser.add_argument(
        "--gating-epochs",
        type=int,
        default=10,
        help="Number of training epochs for the gating network (default: 10).",
    )
    parser.add_argument(
        "--adapter-lr",
        type=float,
        default=5e-4,
        help="Learning rate for adapter training (default: 5e-4).",
    )
    parser.add_argument(
        "--gating-lr",
        type=float,
        default=1e-3,
        help="Learning rate for gating network (default: 1e-3).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum token length for training samples (default: 128).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save trained adapters and gating network (default: outputs/).",
    )
    return parser.parse_args()


# ═══════════════════════ Stage 1: LoRA Adapters ════════════════════


def train_lora_adapter(base_model, tokenizer, texts, save_path, args):
    """Train a single LoRA adapter on the given texts and save it."""
    model = get_peft_model(base_model, LORA_CONFIG)
    model.train()

    optimizer = optim.AdamW(model.parameters(), lr=args.adapter_lr)

    print(f"\n  Training adapter → {os.path.basename(save_path)}")
    print(f"  Samples: {len(texts)} | Epochs: {args.adapter_epochs}")

    for epoch in range(args.adapter_epochs):
        epoch_loss = 0.0
        for text in texts:
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_length,
            ).to(DEVICE)

            outputs = model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(texts)
        print(f"    Epoch {epoch + 1}/{args.adapter_epochs} — loss: {avg_loss:.4f}")

    model.save_pretrained(save_path)
    print(f"  ✓ Saved → {save_path}")


def train_all_adapters(args):
    """Train both sentiment and summary LoRA adapters."""
    print("=" * 60)
    print("STAGE 1: Training LoRA Adapters")
    print("=" * 60)

    base_model, tokenizer = load_base_model(DEVICE)

    task_data = {
        "lora_sentiment": SENTIMENT_DATA,
        "lora_summary": SUMMARY_DATA,
    }

    for adapter_name, data in task_data.items():
        save_path = os.path.join(args.output_dir, adapter_name)
        train_lora_adapter(base_model, tokenizer, data, save_path, args)

    return base_model, tokenizer


# ═══════════════════ Stage 2: Gating Network ══════════════════════


def train_gating_network(base_model, tokenizer, args):
    """Train the gating network to route prompts to the correct adapter."""
    print("\n" + "=" * 60)
    print("STAGE 2: Training Gating Network")
    print("=" * 60)

    # Load model with both adapters
    sentiment_path = os.path.join(args.output_dir, "lora_sentiment")
    summary_path = os.path.join(args.output_dir, "lora_summary")

    model = PeftModel.from_pretrained(
        base_model, sentiment_path, adapter_name="sentiment"
    )
    model.load_adapter(summary_path, adapter_name="summary")
    model.eval()

    hidden_size = model.config.hidden_size
    gating_net = GatingNetwork(hidden_size, len(ADAPTER_NAMES)).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(gating_net.parameters(), lr=args.gating_lr)

    gating_net.train()

    print(f"\n  Routing samples: {len(ROUTING_DATA)} | Epochs: {args.gating_epochs}")

    for epoch in range(args.gating_epochs):
        total_loss = 0.0
        for text, label in ROUTING_DATA:
            inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
            embedding = get_prompt_embedding(
                model, inputs["input_ids"], inputs["attention_mask"]
            )

            preds = gating_net(embedding)
            loss = criterion(preds, torch.tensor([label]).to(DEVICE))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(ROUTING_DATA)
        print(f"    Epoch {epoch + 1}/{args.gating_epochs} — loss: {avg_loss:.4f}")

    # Save gating network
    gating_path = os.path.join(args.output_dir, "gating_net.pt")
    torch.save(gating_net.state_dict(), gating_path)
    print(f"\n  ✓ Gating network saved → {gating_path}")


# ═══════════════════════════ Main ═════════════════════════════════


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\nMixLoRA Training Pipeline")
    print(f"Device: {DEVICE}")
    print(f"Output: {args.output_dir}/")
    print()

    base_model, tokenizer = train_all_adapters(args)
    train_gating_network(base_model, tokenizer, args)

    print("\n" + "=" * 60)
    print("✓ Training complete! All artifacts saved to:", args.output_dir)
    print("=" * 60)
    print("\nNext steps:")
    print(f"  python inference.py --prompt \"Your text here\"")
    print(f"  python inference.py --samples")
    print(f"  python app.py")


if __name__ == "__main__":
    main()
