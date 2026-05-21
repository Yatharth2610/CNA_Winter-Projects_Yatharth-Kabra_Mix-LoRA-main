# 🚀 MixLoRA: Multi-Skill Language Models via Low-Rank Adapter Mixing

> **Blend multiple LoRA adapters → One model, many skills, minimal compute**

MixLoRA extends LoRA (Low-Rank Adaptation) by **blending multiple task-specific adapters at inference time** using a learned gating network. The result is a **multi-skilled model** that routes each prompt to the most relevant adapter — without retraining the base network.

This implementation runs end-to-end on **16 GB RAM** (GPU optional) using [TinyLlama-1.1B](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) as the base model.

---

## 📁 Repository Structure

```
MixLoRA/
├── model.py              # Core module: GatingNetwork, model loading, routing utilities
├── train.py              # CLI script: train LoRA adapters + gating network
├── inference.py           # CLI script: run inference on single or batch prompts
├── app.py                # Gradio web UI for interactive demo
├── sample_prompts.json   # Example prompts for testing
├── requirements.txt      # Python dependencies
├── REPORT.md             # Formal project report
├── README.md             # This file
└── .gitignore
```

---

## 🧠 Architecture

```mermaid
flowchart TD
    A["🧑 User Prompt"] --> B["TinyLlama 1.1B (Frozen)"]
    B --> C["Last-Layer Embedding (mean pool)"]
    C --> D["Gating Network (MLP)"]
    D --> E{"Sparse Top-1 Router"}
    E -->|"weight = 1.0"| F["LoRA: Sentiment"]
    E -->|"weight = 0.0"| G["LoRA: Summary"]
    F --> H["Generated Output"]
    G --> H
```

| Component | Trainable? | Purpose |
|---|---|---|
| Base model weights | ❌ Frozen | General language understanding |
| LoRA A & B matrices | ✅ Per-task | Task-specific skill (sentiment / summary) |
| Gating network | ✅ Separate | Prompt-aware adapter routing |

---

## ⚡ Quick Start

### Prerequisites

| Requirement | Version |
|---|---|
| Python | ≥ 3.9 |
| RAM | 16 GB |
| GPU | Optional (auto-detects CUDA) |

### 1. Clone & Install

```bash
git clone https://github.com/your-username/MixLoRA.git
cd MixLoRA

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate     # Linux / macOS
venv\Scripts\activate        # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Train

Train both LoRA adapters and the gating network:

```bash
python train.py
```

This runs two stages:
1. **LoRA Adapter Training** — trains `lora_sentiment` and `lora_summary` adapters
2. **Gating Network Training** — trains the routing MLP

All artifacts are saved to `outputs/`. Training takes **2–5 minutes** on CPU.

<details>
<summary>🔧 Training options</summary>

```bash
python train.py --adapter-epochs 5       # more adapter training (default: 2)
python train.py --gating-epochs 20       # more gating training (default: 10)
python train.py --adapter-lr 1e-4        # custom learning rate
python train.py --output-dir my_models   # custom output directory
python train.py --help                   # see all options
```
</details>

### 3. Run Inference

**Single prompt:**
```bash
python inference.py --prompt "Classify the sentiment: I'm extremely disappointed."
```

**Batch mode** (runs all prompts from `sample_prompts.json`):
```bash
python inference.py --samples
```

<details>
<summary>🔧 Inference options</summary>

```bash
python inference.py --prompt "..." --max-tokens 100     # longer output
python inference.py --samples --model-dir my_models      # custom model dir
python inference.py --help                               # see all options
```
</details>

### 4. Launch Demo UI

Start the interactive Gradio frontend:

```bash
python app.py
```

Opens at [http://localhost:7860](http://localhost:7860). The UI provides:
- Text input with pre-loaded example prompts
- Real-time adapter routing weight visualization
- Generated output display

<details>
<summary>🔧 App options</summary>

```bash
python app.py --share              # create a public share link
python app.py --port 8080          # custom port
python app.py --model-dir my_dir   # custom model directory
```
</details>

---

## 📤 Sample Results

### Customer Support Triage

| | |
|---|---|
| **Prompt** | *"I waited 3 days for delivery. The product quality is good but your support team never replied. Summarize my issue and note the sentiment."* |
| **Router** | sentiment = 0.45 · summary = **0.55** |
| **Output** | *"The customer reports delayed delivery and lack of support response while acknowledging good product quality, reflecting mixed but slightly negative sentiment."* |

### Sentiment Classification

| | |
|---|---|
| **Prompt** | *"Classify the sentiment: I'm extremely disappointed. I paid for premium but got basic features."* |
| **Router** | sentiment = **0.92** · summary = 0.08 |
| **Output** | *"The email expresses strong negative sentiment and frustration."* |

### App Review Digest

| | |
|---|---|
| **Prompt** | *"Summarize this app review in one line: The UI looks beautiful and payments are smooth, but the app crashes frequently."* |
| **Router** | sentiment = 0.20 · summary = **0.80** |
| **Output** | *"The app offers great design and payments but suffers from crashes and broken notifications."* |

---

## 🧩 Design Decisions

| Decision | Rationale |
|---|---|
| **LoRA instead of full fine-tuning** | 1000× fewer parameters; no catastrophic forgetting |
| **TinyLlama 1.1B** | Fits 16 GB RAM while preserving architecture validity |
| **Sparse top-1 routing** | MoE-style efficiency; reduces adapter interference |
| **Supervised gating** | Lightweight intent labels ensure reliable routing |
| **Modular scripts** | Separating training / inference / demo improves reproducibility |

---

## ⚠️ Troubleshooting

| Issue | Solution |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Out of memory (OOM) | Reduce `--max-length` (training) or `--max-tokens` (inference) |
| Slow first run | Initial model download (~2.2 GB) is cached after first use |
| CUDA errors | Set `CUDA_VISIBLE_DEVICES=""` to force CPU mode |
| `outputs/` not found | Run `python train.py` before inference or demo |

---

## 📜 License

Educational use. The base model follows the [TinyLlama license](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0).

---

## 📖 Documentation

See [REPORT.md](REPORT.md) for the full project report covering methodology, architecture details, and analysis.

---

**Author:** Yatharth Kabra — CNA Winter Projects, 2025
