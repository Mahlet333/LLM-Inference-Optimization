"""
speculative_decoding/speculative.py

Speculative Decoding from scratch.

Paper: "Fast Inference from Transformers via Speculative Decoding"
       Leviathan, Kalman, Matias (Google, 2023)
Also:  "Accelerating Large Language Model Decoding with Speculative Sampling"
       Chen et al. (DeepMind, 2023)

─── The Problem ─────────────────────────────────────────────────────────────

Standard autoregressive decoding generates ONE token per forward pass:
  y_1 = sample(p_target(·|x))
  y_2 = sample(p_target(·|x, y_1))
  y_3 = sample(p_target(·|x, y_1, y_2))
  ...

Each forward pass through a 7B+ model takes ~50-200ms on a single GPU.
For a 100-token response: 5-20 SECONDS of latency.

The bottleneck: LLM inference is MEMORY BANDWIDTH bound, not compute bound.
The GPU spends most of its time loading model weights from HBM memory,
not doing matrix multiplications. Each token generation loads all weights.

─── The Solution ────────────────────────────────────────────────────────────

Speculative decoding exploits two facts:

  1. A small draft model (e.g., 125M params) can generate k candidate
     tokens in k forward passes — but these passes are FAST (10-50ms each).

  2. A large target model can VERIFY k tokens in ONE forward pass
     (because attention is parallelized over all positions simultaneously).
     This same forward pass that would normally generate 1 token now
     verifies k draft tokens.

Algorithm:
  1. Draft model generates k tokens: [d_1, d_2, ..., d_k]
  2. Target model runs ONE forward pass on (context + d_1..d_k)
     → gets target distribution at ALL k+1 positions simultaneously
  3. Accept/reject each draft token using rejection sampling:
     - Token d_i is accepted with probability min(1, p_target(d_i) / p_draft(d_i))
     - If rejected, resample from adjusted distribution and STOP
  4. Always generate at least 1 new token (from position after last accepted)

─── Why This Is Lossless ────────────────────────────────────────────────────

The accept/reject scheme is a form of rejection sampling that produces
EXACTLY the same distribution as sampling from the target model alone.
This is NOT an approximation — the output distribution is identical.

Proof sketch:
  Let draft = q(x), target = p(x).
  Accept with prob min(1, p(x)/q(x)).
  If rejected, sample from max(0, p(x) - q(x)) / (1 - acceptance_rate).
  The resulting distribution = p(x). QED.

─── Expected Speedup ────────────────────────────────────────────────────────

Speedup depends on the acceptance rate α:
  Expected accepted tokens per step = (1 - α^(k+1)) / (1 - α)
  
  α = 0.9, k = 5: expected 4.7 accepted tokens per step → ~4.7× speedup
                   (assuming draft is much faster than target)
  
  α = 0.7, k = 5: expected 2.7 accepted tokens per step → ~2.7× speedup

Acceptance rate depends on how similar draft and target models are.
Same model family, smaller draft → high acceptance (0.8-0.95).
Unrelated models → low acceptance (0.5-0.7).
"""

import time
import logging
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


# ─── Result Containers ────────────────────────────────────────────────────────

@dataclass
class SpeculativeStep:
    """Statistics for one speculative decoding step."""
    n_draft_tokens:    int       # how many tokens the draft model proposed
    n_accepted_tokens: int       # how many were accepted by the target
    acceptance_rate:   float     # accepted / draft
    draft_time_ms:     float     # time to generate draft tokens
    verify_time_ms:    float     # time to verify with target
    tokens_generated:  List[int] = field(default_factory=list)


@dataclass
class SpeculativeResult:
    """Result of speculative decoding for one prompt."""
    generated_ids:    List[int]
    generated_text:   str
    total_tokens:     int
    total_time_ms:    float
    tokens_per_second: float
    steps:            List[SpeculativeStep]
    mean_acceptance_rate: float
    effective_speedup:    float   # vs autoregressive baseline

    def summary(self) -> str:
        return (
            f"Generated {self.total_tokens} tokens in {self.total_time_ms:.1f}ms "
            f"({self.tokens_per_second:.1f} tok/s) | "
            f"Acceptance rate: {self.mean_acceptance_rate:.1%} | "
            f"Effective speedup: {self.effective_speedup:.2f}×"
        )


# ─── Core Algorithm ───────────────────────────────────────────────────────────

class SpeculativeDecoder:
    """
    Speculative decoding with a draft model and target model.

    The draft model is small and fast — it proposes candidate tokens.
    The target model is large and accurate — it verifies them.

    Usage:
        decoder = SpeculativeDecoder(
            draft_model_name='gpt2',
            target_model_name='gpt2-medium',
        )
        result = decoder.generate("Once upon a time", max_new_tokens=100)
        print(result.generated_text)
        print(result.summary())

    Args:
        draft_model_name:  HuggingFace model name for the draft model
        target_model_name: HuggingFace model name for the target model
        n_draft_tokens:    number of tokens the draft model proposes per step
        temperature:       sampling temperature (1.0 = no scaling)
        device:            'cuda' or 'cpu'
    """

    def __init__(
        self,
        draft_model_name:  str = 'gpt2',
        target_model_name: str = 'gpt2-medium',
        n_draft_tokens:    int = 5,
        temperature:       float = 1.0,
        device:            str = 'cuda',
    ):
        self.n_draft_tokens = n_draft_tokens
        self.temperature    = temperature
        self.device         = torch.device(device if torch.cuda.is_available() else 'cpu')

        logger.info(f"Loading draft model:  {draft_model_name}")
        self.draft_model = AutoModelForCausalLM.from_pretrained(
            draft_model_name,
            torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32,
        ).to(self.device).eval()

        logger.info(f"Loading target model: {target_model_name}")
        self.target_model = AutoModelForCausalLM.from_pretrained(
            target_model_name,
            torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32,
        ).to(self.device).eval()

        self.tokenizer = AutoTokenizer.from_pretrained(target_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        n_draft  = sum(p.numel() for p in self.draft_model.parameters())
        n_target = sum(p.numel() for p in self.target_model.parameters())
        logger.info(f"Draft model:  {n_draft/1e6:.0f}M params")
        logger.info(f"Target model: {n_target/1e6:.0f}M params")
        logger.info(f"Size ratio:   {n_target/n_draft:.1f}× (larger target is better)")

    @torch.no_grad()
    def _draft_step(
        self,
        input_ids: torch.Tensor,   # [1, seq_len]
        n_tokens:  int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate k draft tokens autoregressively with the draft model.

        Returns:
            draft_tokens:   [k] generated token ids
            draft_log_probs: [k, vocab_size] log probabilities at each step
        """
        draft_tokens    = []
        draft_log_probs = []
        current_ids     = input_ids.clone()

        for _ in range(n_tokens):
            logits = self.draft_model(current_ids).logits[:, -1, :]  # [1, vocab]

            if self.temperature != 1.0:
                logits = logits / self.temperature

            log_probs = F.log_softmax(logits, dim=-1)  # [1, vocab]
            probs     = log_probs.exp()

            # Sample next token
            next_token = torch.multinomial(probs, num_samples=1)  # [1, 1]

            draft_tokens.append(next_token.squeeze())
            draft_log_probs.append(log_probs.squeeze(0))  # [vocab]

            # Append to context for next draft step
            current_ids = torch.cat([current_ids, next_token], dim=-1)

        return (
            torch.stack(draft_tokens),    # [k]
            torch.stack(draft_log_probs), # [k, vocab]
        )

    @torch.no_grad()
    def _verify_step(
        self,
        input_ids:    torch.Tensor,  # [1, seq_len]
        draft_tokens: torch.Tensor,  # [k]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Verify k draft tokens with the target model in ONE forward pass.

        This is the key: the target model processes ALL k draft tokens
        simultaneously using its parallel attention mechanism.
        One forward pass → k+1 target distributions.

        Returns:
            target_log_probs: [k+1, vocab] target distributions at each position
                              positions 0..k-1 correspond to each draft token
                              position k is the distribution for the next new token
            accepted_mask:    [k] boolean — which draft tokens were accepted
        """
        # Construct full sequence: original context + all draft tokens
        draft_ids = draft_tokens.unsqueeze(0)                        # [1, k]
        full_ids  = torch.cat([input_ids, draft_ids], dim=-1)        # [1, seq_len+k]

        # ONE forward pass through target model — processes all k+1 positions
        logits = self.target_model(full_ids).logits                  # [1, seq_len+k, vocab]

        # We care about the last k+1 positions:
        #   position seq_len-1+i gives distribution for draft token i
        #   position seq_len-1+k gives distribution for the next new token
        target_logits = logits[0, -(self.n_draft_tokens + 1):, :]    # [k+1, vocab]

        if self.temperature != 1.0:
            target_logits = target_logits / self.temperature

        target_log_probs = F.log_softmax(target_logits, dim=-1)      # [k+1, vocab]
        return target_log_probs

    @torch.no_grad()
    def _accept_reject(
        self,
        draft_tokens:     torch.Tensor,  # [k]
        draft_log_probs:  torch.Tensor,  # [k, vocab]
        target_log_probs: torch.Tensor,  # [k+1, vocab]
    ) -> Tuple[List[int], int]:
        """
        Rejection sampling accept/reject for each draft token.

        For each draft token d_i:
          p_target = target_log_probs[i, d_i].exp()
          p_draft  = draft_log_probs[i, d_i].exp()
          accept_prob = min(1, p_target / p_draft)
          
          With prob accept_prob: accept d_i
          Otherwise: reject d_i, resample from residual distribution, STOP

        After last accepted token (or rejection), always sample one
        new token from the target distribution (bonus token).

        Returns:
            accepted_tokens: list of accepted token ids
            n_accepted: number of draft tokens accepted (0 to k)
        """
        accepted_tokens = []
        n_accepted      = 0

        for i in range(len(draft_tokens)):
            d_i = draft_tokens[i].item()

            # Target and draft probabilities at this token
            p_target = target_log_probs[i, d_i].exp().item()
            p_draft  = draft_log_probs[i, d_i].exp().item()

            # Acceptance probability (clamped to [0, 1])
            accept_prob = min(1.0, p_target / (p_draft + 1e-9))

            if torch.rand(1).item() < accept_prob:
                # Accept this draft token
                accepted_tokens.append(d_i)
                n_accepted += 1
            else:
                # Reject — resample from RESIDUAL distribution
                # Residual = max(0, p_target - p_draft) / Z
                # This ensures the overall distribution matches target exactly
                residual = (target_log_probs[i].exp() - draft_log_probs[i].exp()).clamp(min=0)
                residual_sum = residual.sum()

                if residual_sum > 1e-9:
                    residual    = residual / residual_sum
                    bonus_token = torch.multinomial(residual, 1).item()
                else:
                    # Fallback: sample from target directly
                    bonus_token = torch.multinomial(
                        target_log_probs[i].exp(), 1
                    ).item()

                accepted_tokens.append(bonus_token)
                return accepted_tokens, n_accepted

        # All k draft tokens accepted — sample one bonus token from target
        bonus_token = torch.multinomial(
            target_log_probs[-1].exp(), 1
        ).item()
        accepted_tokens.append(bonus_token)

        return accepted_tokens, n_accepted

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
    ) -> SpeculativeResult:
        """
        Generate text using speculative decoding.

        Args:
            prompt:         input text
            max_new_tokens: maximum tokens to generate

        Returns:
            SpeculativeResult with generated text + performance statistics
        """
        input_ids = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
        n_prompt   = input_ids.shape[1]

        generated_ids = input_ids.clone()
        steps         = []
        t_total_start = time.perf_counter()

        while (generated_ids.shape[1] - n_prompt) < max_new_tokens:
            remaining = max_new_tokens - (generated_ids.shape[1] - n_prompt)
            k         = min(self.n_draft_tokens, remaining)

            # ── Draft phase ───────────────────────────────────────────────
            t_draft = time.perf_counter()
            draft_tokens, draft_log_probs = self._draft_step(generated_ids, k)
            t_draft_ms = (time.perf_counter() - t_draft) * 1000

            # ── Verify phase ──────────────────────────────────────────────
            t_verify = time.perf_counter()
            target_log_probs = self._verify_step(generated_ids, draft_tokens)
            t_verify_ms = (time.perf_counter() - t_verify) * 1000

            # ── Accept/reject ─────────────────────────────────────────────
            new_tokens, n_accepted = self._accept_reject(
                draft_tokens, draft_log_probs, target_log_probs
            )

            # Append accepted tokens to generated sequence
            new_ids = torch.tensor(new_tokens, device=self.device).unsqueeze(0)
            generated_ids = torch.cat([generated_ids, new_ids], dim=-1)

            steps.append(SpeculativeStep(
                n_draft_tokens=k,
                n_accepted_tokens=n_accepted,
                acceptance_rate=n_accepted / k if k > 0 else 0,
                draft_time_ms=t_draft_ms,
                verify_time_ms=t_verify_ms,
                tokens_generated=new_tokens,
            ))

            # Stop if EOS was generated
            if self.tokenizer.eos_token_id in new_tokens:
                break

        t_total_ms   = (time.perf_counter() - t_total_start) * 1000
        total_tokens = generated_ids.shape[1] - n_prompt
        generated_text = self.tokenizer.decode(
            generated_ids[0, n_prompt:], skip_special_tokens=True
        )

        mean_acceptance = (
            sum(s.n_accepted_tokens for s in steps) /
            max(sum(s.n_draft_tokens for s in steps), 1)
        )

        # Compute effective speedup vs autoregressive baseline
        # Baseline: total_tokens × (single token verify time)
        # Actual: n_steps × (k draft tokens + 1 verify pass)
        avg_verify_ms = sum(s.verify_time_ms for s in steps) / max(len(steps), 1)
        baseline_ms   = total_tokens * avg_verify_ms  # one verify per token
        speedup       = baseline_ms / max(t_total_ms, 1)

        return SpeculativeResult(
            generated_ids=generated_ids[0, n_prompt:].tolist(),
            generated_text=generated_text,
            total_tokens=total_tokens,
            total_time_ms=t_total_ms,
            tokens_per_second=total_tokens / (t_total_ms / 1000),
            steps=steps,
            mean_acceptance_rate=mean_acceptance,
            effective_speedup=speedup,
        )

    def benchmark_acceptance_rate(
        self,
        prompts: List[str],
        n_tokens: int = 50,
    ) -> Dict:
        """
        Measure acceptance rate across a set of prompts.
        Higher acceptance rate → better speedup.

        Also measures the optimal n_draft_tokens:
        More draft tokens → higher speedup IF acceptance rate is high.
        """
        results = []
        for prompt in prompts:
            result = self.generate(prompt, max_new_tokens=n_tokens)
            results.append({
                'acceptance_rate': result.mean_acceptance_rate,
                'speedup':         result.effective_speedup,
                'tokens_per_sec':  result.tokens_per_second,
            })

        import numpy as np
        return {
            'mean_acceptance_rate': np.mean([r['acceptance_rate'] for r in results]),
            'std_acceptance_rate':  np.std([r['acceptance_rate'] for r in results]),
            'mean_speedup':         np.mean([r['speedup'] for r in results]),
            'mean_tokens_per_sec':  np.mean([r['tokens_per_sec'] for r in results]),
            'n_prompts': len(prompts),
        }


# ─── Baseline: Standard Autoregressive ───────────────────────────────────────

class AutoregressiveDecoder:
    """
    Standard autoregressive decoding — the baseline to compare against.
    One forward pass per token. No tricks.
    """

    def __init__(self, model_name: str = 'gpt2-medium', device: str = 'cuda'):
        self.device    = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model     = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32,
        ).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 100) -> Dict:
        input_ids = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
        n_prompt   = input_ids.shape[1]

        t0 = time.perf_counter()
        output = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        elapsed_ms   = (time.perf_counter() - t0) * 1000
        total_tokens = output.shape[1] - n_prompt

        return {
            'generated_text':  self.tokenizer.decode(output[0, n_prompt:], skip_special_tokens=True),
            'total_tokens':    total_tokens,
            'total_time_ms':   elapsed_ms,
            'tokens_per_sec':  total_tokens / (elapsed_ms / 1000),
        }
