"""
Model:   microsoft/Phi-3-mini-4k-instruct
Method:  QLoRA (4-bit quantization) + DPO
Data:    dpo_clean.jsonl

Run:
    python train_dpo.py
    python train_dpo.py --dry-run   (2 steps, just to verify setup)
"""

import os
import json
import argparse
import torch
from dataclasses import dataclass, field
from datasets import Dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import DPOTrainer, DPOConfig
import wandb


# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# Everything in one place. Change nothing else in the script.
# ---------------------------------------------------------------------------

@dataclass
class Config:
    # Model
    model_name: str = "microsoft/Phi-3-mini-4k-instruct"
    
    # Data
    data_path: str = "dpo_clean.jsonl"
    val_split: float = 0.05          # 5% held out for validation
    max_length: int = 512            # max tokens per sample (prompt+chosen or prompt+rejected)
    max_prompt_length: int = 256     # max tokens for prompt alone
    
    # DPO
    beta: float = 0.1                # KL penalty coefficient
                                     # 0.1 = allow drift, 0.5 = stay close to reference
                                     # Start with 0.1 for domain-specific alignment
    
    # QLoRA
    lora_r: int = 16                 # LoRA rank — higher = more capacity, more memory
    lora_alpha: int = 32             # LoRA scaling factor (typically 2x rank)
    lora_dropout: float = 0.05
    lora_target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",  # attention layers
        "gate_proj", "up_proj", "down_proj"        # MLP layers
    ])
    
    # Training
    num_epochs: int = 2              # 2 epochs is standard for DPO
                                     # More risks overfitting on 985 pairs
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8   # effective batch = 2*8 = 16
    learning_rate: float = 5e-5
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    gradient_checkpointing: bool = True
    optim: str = "paged_adamw_8bit"
    fp16: bool = False
    bf16: bool = True                # RTX 3090/4090 support bf16 natively
    
    # Logging & Saving
    output_dir: str = "./phi3-dpo-at"
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    run_name: str = "phi3-dpo-at-alignment"
    
    # W&B — set to None to disable
    wandb_project: str = "at-speculative-decoding"


# ---------------------------------------------------------------------------
# 2. LOAD AND PREPARE DATASET
# ---------------------------------------------------------------------------

def load_dataset(data_path: str, val_split: float) -> tuple[Dataset, Dataset]:
    """
    Loads JSONL preference dataset and splits into train/val.
    
    DPOTrainer expects columns: prompt, chosen, rejected
    That's exactly what our clean JSONL has.
    """
    pairs = []
    with open(data_path) as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))

    print(f"\nLoaded {len(pairs)} pairs from {data_path}")

    # Shuffle before splitting
    import random
    random.seed(42)
    random.shuffle(pairs)

    # Split
    val_size = int(len(pairs) * val_split)
    train_pairs = pairs[val_size:]
    val_pairs = pairs[:val_size]

    print(f"Train: {len(train_pairs)} | Val: {len(val_pairs)}\n")

    # Convert to HuggingFace Dataset
    def to_hf_dataset(pairs):
        return Dataset.from_dict({
            "prompt":   [p["prompt"]   for p in pairs],
            "chosen":   [p["chosen"]   for p in pairs],
            "rejected": [p["rejected"] for p in pairs],
        })

    return to_hf_dataset(train_pairs), to_hf_dataset(val_pairs)


# ---------------------------------------------------------------------------
# 3. LOAD MODEL IN 4-BIT (QLoRA)
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(config: Config):
    """
    Loads Phi-3 Mini in 4-bit quantization with QLoRA adapters.
    
    4-bit quantization: reduces model from ~7GB to ~2.5GB VRAM
    LoRA adapters: only train ~0.5% of parameters instead of all 3.8B
    """

    # 4-bit quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",           # NormalFloat4 — best quality 4-bit format
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,       # quantize the quantization constants too
                                               # saves extra ~0.4GB VRAM
    )

    print(f"Loading {config.model_name} in 4-bit...")

    model_cfg = load_compatible_phi3_config(config.model_name)

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        config=model_cfg,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",         # flash-attn not installed; eager is safe
    )

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        trust_remote_code=True
    )

    # Phi-3 doesn't have a pad token by default — use eos token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model.config.use_cache = False           # required for gradient checkpointing

    # Apply LoRA
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    # Expected output: trainable params ~14M out of 3.8B (~0.4%)

    return model, tokenizer


def load_compatible_phi3_config(model_name: str):
    """
    Normalizes Phi-3 rope_scaling fields across transformers/model-code versions.
    """
    model_cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    if hasattr(model_cfg, "rope_scaling") and isinstance(model_cfg.rope_scaling, dict):
        rope_type = model_cfg.rope_scaling.get("rope_type") or model_cfg.rope_scaling.get("type", "")
        if rope_type == "default":
            model_cfg.rope_scaling = None
        elif "type" not in model_cfg.rope_scaling:
            model_cfg.rope_scaling["type"] = rope_type
    return model_cfg


# ---------------------------------------------------------------------------
# 4. TRAINING
# ---------------------------------------------------------------------------

def train(config: Config, dry_run: bool = False):

    # W&B setup
    if config.wandb_project:
        wandb.init(
            project=config.wandb_project,
            name=config.run_name,
            config={
                "model": config.model_name,
                "beta": config.beta,
                "lora_r": config.lora_r,
                "lora_alpha": config.lora_alpha,
                "learning_rate": config.learning_rate,
                "num_epochs": config.num_epochs,
                "batch_size": config.per_device_train_batch_size * config.gradient_accumulation_steps,
                "max_length": config.max_length,
            }
        )

    # Load data
    train_dataset, val_dataset = load_dataset(config.data_path, config.val_split)

    # Load model
    model, tokenizer = load_model_and_tokenizer(config)

    # DPO training config
    max_steps = 10 if dry_run else -1   # -1 means run all epochs

    # Compute warmup_steps from warmup_ratio (warmup_ratio is deprecated in TRL v5.2+)
    steps_per_epoch = max(1, len(train_dataset) // (
        config.per_device_train_batch_size * config.gradient_accumulation_steps
    ))
    total_steps = steps_per_epoch * config.num_epochs if max_steps == -1 else max_steps
    warmup_steps = max(1, int(total_steps * config.warmup_ratio))

    dpo_config = DPOConfig(
        # Core DPO
        beta=config.beta,
        max_length=config.max_length,   # max_length lives in DPOConfig (current TRL)

        # Training
        num_train_epochs=config.num_epochs,
        max_steps=max_steps,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        lr_scheduler_type=config.lr_scheduler_type,
        warmup_steps=warmup_steps,
        gradient_checkpointing=config.gradient_checkpointing,
        optim=config.optim,
        fp16=config.fp16,
        bf16=config.bf16,

        # Logging
        output_dir=config.output_dir,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
        eval_strategy="steps",
        save_total_limit=2,
        load_best_model_at_end=True,
        report_to="wandb" if config.wandb_project else "none",
        run_name=config.run_name,

        remove_unused_columns=False,
    )

    # DPO Trainer — use processing_class (tokenizer was renamed in TRL 0.9)
    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )

    # Log VRAM usage before training
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"\nVRAM before training:")
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Reserved:  {reserved:.2f} GB\n")

    print("Starting DPO training...")
    print(f"Mode: {'DRY RUN (10 steps)' if dry_run else 'FULL TRAINING'}\n")

    trainer.train()

    # Log final VRAM
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"\nPeak VRAM used: {peak:.2f} GB")

    # Save the final LoRA adapter
    # This saves ONLY the adapter weights (~50MB), not the full model
    adapter_path = os.path.join(config.output_dir, "final_adapter")
    trainer.model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"\nAdapter saved to: {adapter_path}")
    print("This is all you need to load the fine-tuned model later.")

    if config.wandb_project:
        wandb.finish()

    return trainer


# ---------------------------------------------------------------------------
# 5. QUICK INFERENCE TEST
# Run this after training to verify the model actually changed behavior
# ---------------------------------------------------------------------------

def test_inference(config: Config):
    """
    Loads the fine-tuned model and runs a quick inference test.
    Compare output against base model manually.
    """
    from peft import PeftModel
    from transformers import pipeline

    print("\nLoading fine-tuned model for inference test...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model_cfg = load_compatible_phi3_config(config.model_name)

    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        config=model_cfg,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )

    adapter_path = os.path.join(config.output_dir, "final_adapter")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)

    test_prompts = [
        "What screen reader works best for a blind developer using VS Code?",
        "How do I make my React app accessible for users with motor impairments?",
        "What AT tools help someone with ALS who cannot type?",
    ]

    print("\n" + "="*60)
    print("INFERENCE TEST — Fine-tuned Model")
    print("="*60)

    for prompt in test_prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=True)
        print(f"\nPROMPT: {prompt}")
        print(f"RESPONSE: {response.strip()}")
        print("-" * 60)


# ---------------------------------------------------------------------------
# 6. ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Run 10 steps only to verify setup")
    parser.add_argument("--test", action="store_true",
                        help="Run inference test on saved model")
    parser.add_argument("--beta", type=float, default=0.1,
                        help="DPO beta parameter (default: 0.1)")
    parser.add_argument("--no-wandb", action="store_true",
                        help="Disable W&B logging")
    args = parser.parse_args()

    config = Config()
    config.beta = args.beta
    if args.no_wandb:
        config.wandb_project = None

    if args.test:
        test_inference(config)
    else:
        train(config, dry_run=args.dry_run)
        if not args.dry_run:
            test_inference(config)