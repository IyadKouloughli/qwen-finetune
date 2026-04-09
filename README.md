# Qwen2.5-Coder-1.5B QLoRA Finetuning

Fine-tuning [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) on coding instruction data using QLoRA — running entirely on a free Google Colab T4 GPU.

---

## Overview

This project finetunes a 1.5B parameter code-specialized language model using **QLoRA** (Quantized Low-Rank Adaptation), a modern parameter-efficient finetuning technique that makes it possible to train large models on consumer-grade hardware with minimal VRAM.

The entire pipeline — data preparation, training, evaluation, and model upload — runs on **Google Colab free tier** (T4 GPU, 16GB VRAM) with no local GPU required.

---

## Method — QLoRA

Instead of updating all model weights (which would require 40+ GB VRAM), QLoRA works in two steps:

1. **4-bit quantization** — compresses the frozen base model from 32-bit floats to 4-bit integers, reducing memory by ~75%
2. **LoRA adapters** — adds small trainable matrices to the attention layers; only these ~2M parameters are trained, not the full 1.5B

This means the model trains on ~13GB VRAM instead of the ~28GB a full finetune would require.

| | Full Finetune | QLoRA (this project) |
|---|---|---|
| VRAM required | ~28 GB | ~13 GB |
| Parameters trained | 1.5B (100%) | 2.2M (0.14%) |
| Quality loss | None | Minimal |
| Hardware needed | A100 / H100 | Free T4 GPU |

---

## Dataset

**[CodeAlpaca-20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k)** — 20,022 coding instruction-response pairs covering Python, JavaScript, SQL, Java, C++ and more.

Each sample is formatted using the Alpaca instruction template:

```
### Instruction:
Write a Python function that returns the sum of all even numbers in a list.

### Response:
def sum_even(numbers):
    return sum(n for n in numbers if n % 2 == 0)
```

---

## Project Structure

```
Qwen2.5-Coder-1.5B-QLoRA-Finetuning/
├── requirements.txt          — pip dependencies
├── README.md                 — this file
├── .gitignore                — git ignore rules
├── src/
│   ├── config.py             — all hyperparameters and paths in one place
│   ├── model_utils.py        — load model in 4-bit, apply LoRA adapters
│   ├── prepare_data.py       — download, format, tokenize and save dataset
│   ├── train.py              — main QLoRA finetuning script
│   ├── evaluate.py           — test model on coding prompts after training
│   ├── push_to_hub.py        — upload trained adapter to HuggingFace Hub
│   └── utils.py              — logging, GPU memory, timing utilities
├── notebooks/
│   └── colab_runner.ipynb    — Colab notebook that runs the full pipeline
├── data/
│   ├── raw/                  — original downloaded dataset (created after prepare_data.py)
│   └── processed/            — tokenized Arrow dataset ready for training (created after prepare_data.py)
└── outputs/
    ├── checkpoints/          — saved automatically every epoch (created during training)
    └── final_adapter/        — final LoRA weights after training (created after training)
```

---

## Training Configuration

| Parameter | Value |
|---|---|
| Base model | Qwen2.5-Coder-1.5B-Instruct |
| Dataset | CodeAlpaca-20k (20,022 samples) |
| Method | QLoRA |
| Quantization | 4-bit NF4 + double quantization |
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| LoRA target modules | q_proj, v_proj |
| Trainable parameters | 2,179,072 (0.14%) |
| Epochs | 1 |
| Batch size | 4 |
| Gradient accumulation | 4 (effective batch = 16) |
| Learning rate | 2e-4 |
| Optimizer | paged_adamw_8bit |
| Max sequence length | 1024 tokens |
| Hardware | Google Colab T4 (16GB VRAM) |
| Training time | ~3.5 hours |

---

## Training Results

Loss curve during training (1 epoch, 20,022 samples):

| Step | Loss | Token Accuracy |
|---|---|---|
| Early (warmup) | 1.24 | 70.6% |
| Mid training | 0.83 | 76.3% |
| End of epoch | ~0.65 | ~79% |

The loss drops consistently throughout training with no signs of overfitting, confirming that 1 epoch on this dataset size is appropriate.

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/IyadKouloughli/Qwen2.5-Coder-1.5B-QLoRA-Finetuning
cd Qwen2.5-Coder-1.5B-QLoRA-Finetuning
```

### 2. Upload to Google Drive

Upload the cloned repository folder to your Google Drive root. The folder structure will be preserved.

### 3. Open the notebook on Colab

Open `notebooks/colab_runner.ipynb` directly from your Google Drive.
Set runtime to **T4 GPU**: Runtime → Change runtime type → T4 GPU.

### 4. Set your HuggingFace token

In the first code cell, set your token as an environment variable:

```python
import os
os.environ["HF_TOKEN"] = "hf_your_token_here"
```

Get your token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) — requires Write permission.

### 5. Update config.py

Open `src/config.py` and set your HuggingFace username:

```python
hub_model_id: str = "your-username/qwen-coder-finetuned"
push_to_hub: bool = True
```

### 6. Run cells in order

| Cell | Action |
|---|---|
| GPU check | Verifies T4 is available |
| Mount Drive | Connects Google Drive |
| Navigate | Changes to project folder |
| Install | `pip install -r requirements.txt` |
| Prepare data | Downloads and tokenizes dataset (run once) |
| Train | Runs QLoRA finetuning (~3.5 hours) |
| Evaluate | Tests model on coding prompts |
| Push to Hub | Uploads adapter to HuggingFace |

---

## Requirements

```
transformers>=4.40.0
trl>=0.8.6
peft>=0.10.0
bitsandbytes>=0.43.0
accelerate>=0.29.0
datasets>=2.18.0
huggingface_hub>=0.22.0
torch>=2.2.0
```

---

## Finetuned Model

The trained LoRA adapter is available on HuggingFace Hub:
**[iyadkl/qwen-coder-finetuned](https://huggingface.co/iyadkl/qwen-coder-finetuned)**

To load and use the finetuned model:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto"
)

model = PeftModel.from_pretrained(base_model, "iyadkl/qwen-coder-finetuned")
tokenizer = AutoTokenizer.from_pretrained("iyadkl/qwen-coder-finetuned")

prompt = "### Instruction:\nWrite a Python function to check if a number is prime.\n\n### Response:\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=200, temperature=0.1, do_sample=True)

print(tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

---

## Key Learnings

- QLoRA makes finetuning accessible — a 1.5B model fits comfortably in 13GB VRAM using 4-bit quantization
- Separating data preparation from training saves significant time on repeated runs
- The `trl` library's `SFTTrainer` handles most training complexity, but its API changes across versions — always check for breaking changes
- Saving checkpoints to Google Drive every epoch is critical on Colab to survive session disconnects
- 1 epoch on 20k samples is enough to see meaningful loss reduction without overfitting

---

## References

- [QLoRA paper — Dettmers et al. 2023](https://arxiv.org/abs/2305.14314)
- [Qwen2.5-Coder model card](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)
- [CodeAlpaca-20k dataset](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k)
- [PEFT library documentation](https://huggingface.co/docs/peft)
- [TRL library documentation](https://huggingface.co/docs/trl)

---

## License

This project is open source under the MIT License.
The base model (Qwen2.5-Coder) is subject to its own [license](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct).
