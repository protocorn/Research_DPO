# Phi-3 Mini DPO LoRA Adapter — AT Domain

This directory contains the LoRA adapter produced by fine-tuning
`microsoft/Phi-3-mini-4k-instruct` via QLoRA + DPO on 985 assistive
technology preference pairs.

## Contents

| File | Description |
|------|-------------|
| `adapter_config.json` | LoRA configuration (rank 16, alpha 32) |
| `adapter_model.safetensors` | Adapter weights (~50MB, not tracked in git) |
| `tokenizer.json` | Tokenizer vocabulary |
| `tokenizer_config.json` | Tokenizer settings |
| `chat_template.jinja` | Phi-3 chat template |

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch

bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16)
base = AutoModelForCausalLM.from_pretrained(
    "microsoft/Phi-3-mini-4k-instruct",
    quantization_config=bnb_config, device_map="auto"
)
model = PeftModel.from_pretrained(base, "./final_adapter")
tokenizer = AutoTokenizer.from_pretrained("./final_adapter")
```

## Training details

See the root `README.md` for full methodology, hyperparameters, and results.

## Notes

- `adapter_model.safetensors` is excluded from git (`.gitignore`).
  Download or reproduce it by running `python train_dpo.py --no-wandb`.
- The `ref/` subdirectory holds a copy of the base adapter config used as
  the DPO reference model anchor.
