r"""
Inference-only test for a trained Phi-3 LoRA adapter.

Run:
    python test_trained_model.py
    python test_trained_model.py --adapter-path ./phi3-dpo-at/final_adapter
"""

import argparse
import os
import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def test_trained_model(
    model_name: str,
    adapter_path: str,
    max_new_tokens: int = 150,
):
    normalized_adapter_path = os.path.normpath(
        adapter_path.replace("\\", os.sep).replace("/", os.sep)
    )
    if not os.path.isdir(normalized_adapter_path):
        raise FileNotFoundError(
            f"Adapter path not found: {adapter_path} (resolved: {normalized_adapter_path})"
        )

    print(f"transformers: {transformers.__version__}")
    print("Loading models for base vs adapter comparison...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    # Do NOT pass trust_remote_code=True — transformers 5.x has native Phi-3
    # support.  The cached remote model code (written for ~4.41) is incompatible
    # with the new DynamicCache API and causes runtime errors during generation.
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    base_model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    test_prompts = [
        "What screen reader works best for a blind developer using VS Code?",
        "How do I make my React app accessible for users with motor impairments?",
        "What AT tools help someone with ALS who cannot type?",
    ]

    def generate_response(model, prompt: str, label: str) -> str:
        messages = [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt},
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        # Print decoded input once (first prompt, base model) to verify format.
        if label == "BASE" and prompt == test_prompts[0]:
            print("\n[DEBUG] Decoded input to model:")
            print(tokenizer.decode(inputs["input_ids"][0]))
            print()

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )
        response_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(response_tokens, skip_special_tokens=True).strip()

    print("\n" + "=" * 72)
    print("BASE VS ADAPTER INFERENCE COMPARISON")
    print("=" * 72)

    base_outputs = [generate_response(base_model, p, "BASE") for p in test_prompts]

    adapter_model = PeftModel.from_pretrained(base_model, normalized_adapter_path)
    adapter_model.eval()
    adapter_outputs = [generate_response(adapter_model, p, "ADAPTER") for p in test_prompts]

    for prompt, base_resp, adapter_resp in zip(test_prompts, base_outputs, adapter_outputs):
        print(f"\nPROMPT: {prompt}")
        print("\n[BASE MODEL]")
        print(base_resp)
        print("\n[ADAPTER MODEL]")
        print(adapter_resp)
        print("-" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference-only test for trained LoRA adapter")
    parser.add_argument(
        "--model-name",
        type=str,
        default="microsoft/Phi-3-mini-4k-instruct",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=os.path.join(".", "phi3-dpo-at", "final_adapter"),
        help="Path to saved LoRA adapter directory",
    )
    parser.add_argument("--max-new-tokens", type=int, default=150)
    args = parser.parse_args()

    test_trained_model(
        model_name=args.model_name,
        adapter_path=args.adapter_path,
        max_new_tokens=args.max_new_tokens,
    )
