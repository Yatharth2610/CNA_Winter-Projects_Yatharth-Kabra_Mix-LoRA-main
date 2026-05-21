# -*- coding: utf-8 -*-
"""
model.py — Core MixLoRA components.

Shared model definitions, utilities, and configuration used by
train.py, inference.py, and app.py.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel

# ──────────────────────────── Constants ────────────────────────────

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

ADAPTER_NAMES = ["sentiment", "summary"]

LORA_CONFIG = LoraConfig(
    r=4,
    lora_alpha=8,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

SENTIMENT_DATA = [
    "The product was amazing and I loved it.",
    "This was the worst experience ever.",
]

SUMMARY_DATA = [
    "Summarize: The movie had great visuals but weak story.",
    "Summarize: The phone has good battery but poor camera.",
]

ROUTING_DATA = [
    ("The product was terrible", 0),        # → sentiment
    ("Summarize this review", 1),            # → summary
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ──────────────────────── Gating Network ───────────────────────────


class GatingNetwork(nn.Module):
    """Lightweight MLP that predicts adapter routing weights from a
    prompt embedding."""

    def __init__(self, hidden_size: int, num_adapters: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, num_adapters),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x), dim=-1)


# ──────────────────────── Helper Functions ─────────────────────────


def get_device() -> str:
    """Return 'cuda' if available, else 'cpu'."""
    return DEVICE


def load_tokenizer():
    """Load and configure the tokenizer for the base model."""
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(device: str | None = None):
    """Load the frozen TinyLlama base model and its tokenizer.

    Returns
    -------
    model : AutoModelForCausalLM
    tokenizer : AutoTokenizer
    """
    if device is None:
        device = get_device()

    tokenizer = load_tokenizer()

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).to(device)

    model.config.pad_token_id = tokenizer.eos_token_id
    model.eval()
    return model, tokenizer


def load_mixlora_model(
    adapter_dir: str = "outputs",
    device: str | None = None,
):
    """Load the base model with both LoRA adapters and the trained
    gating network.

    Parameters
    ----------
    adapter_dir : str
        Directory containing ``lora_sentiment/``, ``lora_summary/``,
        and ``gating_net.pt``.
    device : str, optional
        Compute device.

    Returns
    -------
    model : PeftModel
    tokenizer : AutoTokenizer
    gating_net : GatingNetwork
    """
    import os

    if device is None:
        device = get_device()

    base_model, tokenizer = load_base_model(device)

    sentiment_path = os.path.join(adapter_dir, "lora_sentiment")
    summary_path = os.path.join(adapter_dir, "lora_summary")
    gating_path = os.path.join(adapter_dir, "gating_net.pt")

    # Load first adapter
    model = PeftModel.from_pretrained(
        base_model, sentiment_path, adapter_name="sentiment"
    )
    # Load second adapter
    model.load_adapter(summary_path, adapter_name="summary")
    model.eval()

    # Load gating network
    hidden_size = model.config.hidden_size
    gating_net = GatingNetwork(hidden_size, len(ADAPTER_NAMES)).to(device)
    gating_net.load_state_dict(torch.load(gating_path, map_location=device))
    gating_net.eval()

    return model, tokenizer, gating_net


def get_prompt_embedding(model, input_ids, attention_mask):
    """Compute the mean hidden-state embedding of the last layer for a
    given prompt (used as input to the gating network)."""
    with torch.no_grad():
        outputs = model.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
    return outputs.hidden_states[-1].mean(dim=1)


def sparse_top1(weights: torch.Tensor) -> torch.Tensor:
    """Return a one-hot vector with 1.0 at the argmax position."""
    idx = torch.argmax(weights)
    sparse = torch.zeros_like(weights)
    sparse[idx] = 1.0
    return sparse


def apply_mixlora(model, tokenizer, gating_net, prompt, device=None):
    """Run the MixLoRA routing pipeline for a single prompt.

    Returns
    -------
    inputs : dict
        Tokenized inputs (on device).
    sparse_weights : Tensor
        One-hot routing weights.
    selected_adapter : str
        Name of the activated adapter.
    raw_weights : Tensor
        Raw (soft) gating scores.
    """
    if device is None:
        device = get_device()

    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=256
    ).to(device)

    embedding = get_prompt_embedding(
        model, inputs["input_ids"], inputs["attention_mask"]
    )

    raw_weights = gating_net(embedding)[0]
    sparse_weights = sparse_top1(raw_weights)

    activated_idx = torch.argmax(sparse_weights).item()
    selected_adapter = ADAPTER_NAMES[activated_idx]
    model.set_adapter(selected_adapter)

    return inputs, sparse_weights, selected_adapter, raw_weights
