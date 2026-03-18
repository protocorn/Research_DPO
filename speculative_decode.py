"""
Day 3: Speculative Decoding Engine

Implements speculative decoding from scratch.
Supports two modes:
  - Base draft model (Phi-3 Mini, no fine-tuning)
  - DPO-tuned draft model (Phi-3 Mini + LoRA adapter)

Both use the same verifier: Phi-3-medium-4k-instruct

Run:
    python speculative_decode.py --mode base    --prompt "What screen reader works best for blind users?"
    python speculative_decode.py --mode dpo     --prompt "What screen reader works best for blind users?"
    python speculative_decode.py --mode compare --prompt "What screen reader works best for blind users?"
"""

import torch
import time
import argparse
import json
from dataclasses import dataclass
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------

@dataclass
class Config:
    # Models
    draft_model_name: str  = "microsoft/Phi-3-mini-4k-instruct"
    verifier_model_name: str = "microsoft/Phi-3-medium-4k-instruct"
    adapter_path: str = "./final_adapter"   # your downloaded LoRA adapter

    # Speculative decoding
    K: int = 4                  # tokens drafted per round
    max_new_tokens: int = 200
    temperature: float = 0.7
    use_chat_template: bool = True  # False = raw text, better cross-arch acceptance

    # Device — your RTX 4060 has 8GB, both models in 4-bit fits
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# 2. MODEL LOADING
# ---------------------------------------------------------------------------

def load_draft_model(config: Config, use_dpo: bool):
    """
    Loads Phi-3 Mini either as base or with DPO adapter.
    Always loads in 4-bit to save VRAM.
    """
    from transformers import BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"Loading draft model ({'DPO-tuned' if use_dpo else 'base'})...")
    from transformers import AutoConfig
    phi_cfg = AutoConfig.from_pretrained(config.draft_model_name, trust_remote_code=False)
    # Older cached configs may store rope_scaling without the "type" key that
    # newer modeling_phi3.py expects; patch it in-place before model init.
    if hasattr(phi_cfg, "rope_scaling") and isinstance(phi_cfg.rope_scaling, dict):
        if "type" not in phi_cfg.rope_scaling:
            phi_cfg.rope_scaling["type"] = phi_cfg.rope_scaling.get("rope_type", "longrope")

    base = AutoModelForCausalLM.from_pretrained(
        config.draft_model_name,
        config=phi_cfg,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=False,
        attn_implementation="eager",
    )

    if use_dpo:
        base = PeftModel.from_pretrained(base, config.adapter_path)
        print(f"  LoRA adapter loaded from {config.adapter_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        config.draft_model_name,
        trust_remote_code=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base.eval()
    return base, tokenizer


def load_verifier_model(config: Config):
    """
    Loads Phi-3-medium as the verifier. Always frozen, never modified.
    Loaded in 4-bit to fit on a 24 GB GPU alongside the draft model.
    """
    from transformers import BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"Loading verifier model (Phi-3-medium)...")
    model = AutoModelForCausalLM.from_pretrained(
        config.verifier_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=False,
        attn_implementation="eager",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        config.verifier_model_name,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# 3. CORE SPECULATIVE DECODING ALGORITHM
# ---------------------------------------------------------------------------

class SpeculativeDecoder:
    """
    Implements speculative decoding with full metrics tracking.
    
    Key metrics tracked per generation:
      - acceptance_rate: fraction of draft tokens accepted
      - tokens_per_verifier_call: efficiency metric
      - latency_ms: wall clock time
      - n_rounds: how many draft/verify cycles were needed
    """

    def __init__(self, draft_model, draft_tokenizer,
                 verifier_model, verifier_tokenizer,
                 config: Config):
        self.draft_model = draft_model
        self.draft_tok = draft_tokenizer
        self.verifier_model = verifier_model
        self.verifier_tok = verifier_tokenizer
        self.config = config

        # Both models are Phi-3 family and share the exact same vocabulary.
        # No masking or truncation needed.
        draft_vocab    = len(draft_tokenizer)
        verifier_vocab = len(verifier_tokenizer)
        if draft_vocab != verifier_vocab:
            raise ValueError(
                f"Vocabulary size mismatch: draft={draft_vocab}, verifier={verifier_vocab}. "
                f"Both models must share the same vocabulary for speculative decoding."
            )
        self.shared_vocab = draft_vocab

    def _get_logprobs(self, model, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Single forward pass through model.
        Returns log-probability distribution over vocabulary at the LAST position.
        Shape: [vocab_size]
        """
        with torch.no_grad():
            outputs = model(input_ids)
            # outputs.logits shape: [batch=1, seq_len, vocab_size]
            # We want the distribution at the last token position
            logits = outputs.logits[0, -1, :]          # [vocab_size]
            logprobs = torch.log_softmax(logits / self.config.temperature, dim=-1)
            return logprobs

    def _get_logprobs_all_positions(self, model, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Single forward pass — returns log-probs at ALL positions.
        This is the parallel verification step.
        Shape: [seq_len, vocab_size]
        
        This is the KEY operation in speculative decoding:
        one forward pass gives us the verifier's opinion on every draft token.
        """
        with torch.no_grad():
            outputs = model(input_ids)
            logits = outputs.logits[0]                  # [seq_len, vocab_size]
            logprobs = torch.log_softmax(
                logits / self.config.temperature, dim=-1
            )
            return logprobs

    def _get_draft_logprobs(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Draft forward pass at the last position.
        Shape: [vocab_size]
        """
        return self._get_logprobs(self.draft_model, input_ids)

    def _sample_from_logprobs(self, logprobs: torch.Tensor) -> int:
        """Sample a token from a log-probability distribution."""
        probs = torch.exp(logprobs)
        return torch.multinomial(probs, num_samples=1).item()

    def _sample_residual(self, p_logprobs: torch.Tensor,
                         q_logprobs: torch.Tensor) -> int:
        """
        Sample from the residual distribution used on rejection:
            residual(t) = normalize(max(0, p(t) - q(t)))
        
        This ensures the output distribution remains identical to
        sampling from the verifier alone. See derivation in README.
        """
        p_probs = torch.exp(p_logprobs)
        q_probs = torch.exp(q_logprobs)
        residual = torch.clamp(p_probs - q_probs, min=0.0)
        residual_sum = residual.sum()

        if residual_sum < 1e-8:
            # Distributions are nearly identical — sample from p directly
            return self._sample_from_logprobs(p_logprobs)

        residual = residual / residual_sum
        return torch.multinomial(residual, num_samples=1).item()

    def generate(self, prompt: str) -> dict:
        """
        Main speculative decoding generation loop.
        
        Returns a dict with:
          - text: generated text
          - acceptance_rate: α (key research metric)
          - n_draft_tokens: total tokens proposed by draft model
          - n_accepted_tokens: total tokens accepted by verifier
          - n_verifier_calls: how many times verifier ran
          - latency_ms: wall clock time in milliseconds
          - tokens_per_second: throughput
        """
        # Both models are Phi-3 family and share the same chat template.
        # Use the draft tokenizer's template (matches DPO fine-tuning format).
        # --no-chat-template falls back to raw text for ablation experiments.
        if self.config.use_chat_template:
            messages = [{"role": "user", "content": prompt}]
            prompt_text = self.draft_tok.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False
            )
        else:
            prompt_text = prompt

        input_ids = self.draft_tok(
            prompt_text, return_tensors="pt"
        ).input_ids.to(self.config.device)

        prompt_len = input_ids.shape[1]
        generated_ids = input_ids.clone()

        # Metrics
        total_draft_tokens = 0
        total_accepted_tokens = 0
        total_verifier_calls = 0
        n_rounds = 0

        start_time = time.time()

        while (generated_ids.shape[1] - prompt_len) < self.config.max_new_tokens:
            n_rounds += 1
            tokens_so_far = generated_ids.shape[1] - prompt_len
            elapsed = time.time() - start_time
            print(f"\r  Round {n_rounds:3d} | {tokens_so_far:3d}/{self.config.max_new_tokens} tokens"
                  f" | {elapsed:.1f}s elapsed", end="", flush=True)

            # ----------------------------------------------------------
            # DRAFT PHASE
            # Draft model autoregressively generates K tokens
            # Store each token and its probability under q
            # ----------------------------------------------------------
            draft_tokens = []
            # Store the full log-prob distribution at each draft position so
            # that rejected positions can use the residual distribution without
            # an extra forward pass through the draft model.
            draft_logprobs_full = []   # List of [vocab_size] tensors

            current_ids = generated_ids.clone()

            for _ in range(self.config.K):
                q_logprobs = self._get_draft_logprobs(current_ids)  # [shared_vocab]
                token = self._sample_from_logprobs(q_logprobs)

                draft_tokens.append(token)
                draft_logprobs_full.append(q_logprobs)  # full distribution kept

                # Append drafted token for next draft step
                token_tensor = torch.tensor([[token]], device=self.config.device)
                current_ids = torch.cat([current_ids, token_tensor], dim=1)

            total_draft_tokens += len(draft_tokens)

            # ----------------------------------------------------------
            # VERIFY PHASE
            # Feed prompt + all K draft tokens to verifier in ONE pass
            # Get verifier's distribution at each position
            # ----------------------------------------------------------
            total_verifier_calls += 1
            draft_tensor = torch.tensor(
                [draft_tokens], device=self.config.device
            )
            verify_input = torch.cat([generated_ids, draft_tensor], dim=1)

            # One forward pass → distributions at all positions
            all_p_logprobs = self._get_logprobs_all_positions(
                self.verifier_model, verify_input
            )
            # all_p_logprobs[i] = verifier distribution AFTER seeing token i
            # For draft token at position j (0-indexed from end of prompt):
            #   verifier's distribution is at position (prompt+generated_len - 1 + j)

            base_pos = generated_ids.shape[1] - 1  # last position before draft

            # ----------------------------------------------------------
            # ACCEPT / REJECT
            # Apply the acceptance rule: accept with prob min(1, p(t)/q(t))
            # ----------------------------------------------------------
            n_accepted = 0
            accepted_all = True

            for i, (draft_token, q_logprobs_at_pos) in enumerate(
                zip(draft_tokens, draft_logprobs_full)
            ):
                pos = base_pos + i
                p_logprobs_at_pos = all_p_logprobs[pos]   # verifier dist at this position
                log_p = p_logprobs_at_pos[draft_token].item()
                log_q = q_logprobs_at_pos[draft_token].item()

                # Acceptance probability = min(1, p(t)/q(t))
                # In log space: min(0, log_p - log_q)
                log_accept_prob = min(0.0, log_p - log_q)
                accept_prob = torch.exp(torch.tensor(log_accept_prob)).item()

                # Bernoulli trial
                if torch.rand(1).item() < accept_prob:
                    # Accept this draft token
                    token_tensor = torch.tensor(
                        [[draft_token]], device=self.config.device
                    )
                    generated_ids = torch.cat([generated_ids, token_tensor], dim=1)
                    n_accepted += 1

                    if draft_token == self.draft_tok.eos_token_id:
                        accepted_all = False
                        break
                else:
                    # Reject — sample correction token from the residual distribution.
                    # q_logprobs_at_pos was already computed in the draft phase;
                    # no extra forward pass needed.
                    correction_token = self._sample_residual(
                        p_logprobs_at_pos, q_logprobs_at_pos
                    )
                    token_tensor = torch.tensor(
                        [[correction_token]], device=self.config.device
                    )
                    generated_ids = torch.cat([generated_ids, token_tensor], dim=1)
                    accepted_all = False
                    break

            total_accepted_tokens += n_accepted

            # ----------------------------------------------------------
            # FREE TOKEN
            # If all K draft tokens accepted, sample one more from
            # verifier's distribution at position K (already computed)
            # ----------------------------------------------------------
            if accepted_all:
                free_pos = base_pos + self.config.K
                if free_pos < all_p_logprobs.shape[0]:
                    free_token = self._sample_from_logprobs(
                        all_p_logprobs[free_pos]
                    )
                    token_tensor = torch.tensor(
                        [[free_token]], device=self.config.device
                    )
                    generated_ids = torch.cat([generated_ids, token_tensor], dim=1)
                    total_accepted_tokens += 1

                    if free_token == self.draft_tok.eos_token_id:
                        break

        # ----------------------------------------------------------
        # DECODE AND COMPUTE METRICS
        # ----------------------------------------------------------
        print()  # newline after progress line
        elapsed_ms = (time.time() - start_time) * 1000
        generated_token_ids = generated_ids[0, prompt_len:]
        generated_text = self.draft_tok.decode(
            generated_token_ids, skip_special_tokens=True
        )
        n_generated = len(generated_token_ids)

        acceptance_rate = (
            total_accepted_tokens / total_draft_tokens
            if total_draft_tokens > 0 else 0.0
        )

        return {
            "text": generated_text,
            "acceptance_rate": acceptance_rate,
            "n_generated_tokens": n_generated,
            "n_draft_tokens": total_draft_tokens,
            "n_accepted_tokens": total_accepted_tokens,
            "n_verifier_calls": total_verifier_calls,
            "n_rounds": n_rounds,
            "latency_ms": elapsed_ms,
            "tokens_per_second": n_generated / (elapsed_ms / 1000),
        }


# ---------------------------------------------------------------------------
# 4. BASELINE — Standard autoregressive generation (no speculative decoding)
# Used to measure speedup relative to baseline
# ---------------------------------------------------------------------------

def baseline_generate(verifier_model, tokenizer, prompt: str,
                      config: Config) -> dict:
    """
    Standard autoregressive generation from verifier model only.
    No draft model involved.
    This is the baseline everything is compared against.
    """
    messages = [{"role": "user", "content": prompt}]
    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(config.device)

    prompt_len = input_ids.shape[1]
    start_time = time.time()

    with torch.no_grad():
        output = verifier_model.generate(
            input_ids,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    elapsed_ms = (time.time() - start_time) * 1000
    generated_ids = output[0, prompt_len:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    n_generated = len(generated_ids)

    return {
        "text": text,
        "latency_ms": elapsed_ms,
        "n_generated_tokens": n_generated,
        "tokens_per_second": n_generated / (elapsed_ms / 1000),
    }


# ---------------------------------------------------------------------------
# 5. PRETTY PRINT RESULTS
# ---------------------------------------------------------------------------

def print_results(label: str, result: dict):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Response:          {result['text'][:200]}...")
    print(f"  Latency:           {result['latency_ms']:.0f} ms")
    print(f"  Tokens generated:  {result['n_generated_tokens']}")
    print(f"  Tokens/sec:        {result['tokens_per_second']:.1f}")

    if "acceptance_rate" in result:
        print(f"  Acceptance rate α: {result['acceptance_rate']:.3f}")
        print(f"  Draft tokens:      {result['n_draft_tokens']}")
        print(f"  Accepted tokens:   {result['n_accepted_tokens']}")
        print(f"  Verifier calls:    {result['n_verifier_calls']}")
        print(f"  Rounds:            {result['n_rounds']}")


# ---------------------------------------------------------------------------
# 6. ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["base", "dpo", "compare"],
                        default="compare",
                        help="base=base draft, dpo=fine-tuned draft, compare=both")
    parser.add_argument("--prompt", type=str,
                        default="What screen reader works best for blind developers?")
    parser.add_argument("--K", type=int, default=4,
                        help="Number of tokens to draft per round")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--adapter-path", type=str, default="./final_adapter")
    parser.add_argument("--no-chat-template", action="store_true",
                        help="Use raw text instead of chat template (higher acceptance rate)")
    args = parser.parse_args()

    config = Config()
    config.K = args.K
    config.max_new_tokens = args.max_tokens
    config.adapter_path = args.adapter_path
    config.use_chat_template = not args.no_chat_template

    print(f"\nPrompt: {args.prompt}")
    print(f"K={config.K}, max_tokens={config.max_new_tokens}")
    print(f"Device: {config.device}\n")

    # Load verifier (always needed)
    verifier_model, verifier_tok = load_verifier_model(config)

    if args.mode == "base" or args.mode == "compare":
        draft_base, draft_base_tok = load_draft_model(config, use_dpo=False)
        decoder_base = SpeculativeDecoder(
            draft_base, draft_base_tok,
            verifier_model, verifier_tok,
            config
        )
        result_base = decoder_base.generate(args.prompt)
        print_results("SPECULATIVE DECODING — Base Draft Model", result_base)

        if args.mode == "compare":
            # Free draft_base from VRAM before loading DPO model to avoid OOM
            del draft_base, draft_base_tok, decoder_base
            torch.cuda.empty_cache()

    if args.mode == "dpo" or args.mode == "compare":
        draft_dpo, draft_dpo_tok = load_draft_model(config, use_dpo=True)
        decoder_dpo = SpeculativeDecoder(
            draft_dpo, draft_dpo_tok,
            verifier_model, verifier_tok,
            config
        )
        result_dpo = decoder_dpo.generate(args.prompt)
        print_results("SPECULATIVE DECODING — DPO-Tuned Draft Model", result_dpo)

    if args.mode == "compare":
        print(f"\n{'='*60}")
        print(f"  COMPARISON SUMMARY")
        print(f"{'='*60}")
        print(f"  Acceptance rate:  base={result_base['acceptance_rate']:.3f}  "
              f"dpo={result_dpo['acceptance_rate']:.3f}  "
              f"delta={result_dpo['acceptance_rate']-result_base['acceptance_rate']:+.3f}")
        print(f"  Latency (ms):     base={result_base['latency_ms']:.0f}  "
              f"dpo={result_dpo['latency_ms']:.0f}  "
              f"delta={result_dpo['latency_ms']-result_base['latency_ms']:+.0f}")
        print(f"  Tokens/sec:       base={result_base['tokens_per_second']:.1f}  "
              f"dpo={result_dpo['tokens_per_second']:.1f}")