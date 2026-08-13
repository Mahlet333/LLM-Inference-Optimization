"""
serving/continuous_batching.py

Continuous Batching (also called "iteration-level scheduling")
Paper: "Orca: A Distributed Serving System for Transformer-Based
        Generative Models" — Yu et al., OSDI 2022

─── The Problem with Static Batching ────────────────────────────────────────

Traditional batching for inference:
  1. Collect N requests into a batch
  2. Pad all sequences to the SAME length (the longest one)
  3. Run the entire batch until ALL sequences finish
  4. Only then accept new requests

Problems:
  Wasted computation:
    Batch: [seq_A: 512 tokens, seq_B: 10 tokens]
    seq_B finishes at step 10, but the GPU waits 502 more steps
    doing PADDING computation for seq_A → 502 wasted forward passes

  GPU idle time:
    While waiting to fill the next batch, the GPU sits idle.
    For a 200ms mean generation time and 50ms inter-arrival time:
    GPU could be 4× busier but isn't.

  Memory waste:
    Pre-allocating KV cache for MAX sequence length per batch element
    means most of the KV cache is unused padding.

─── Continuous Batching Solution ────────────────────────────────────────────

Key insight: for autoregressive LLMs, each ITERATION (single forward pass)
generates exactly one token for each sequence in the batch. So we can
make batching decisions at the ITERATION level, not the request level.

Algorithm:
  At each iteration:
    1. Check waiting queue for new requests
    2. If GPU has capacity (free KV cache blocks), ADD new requests to batch
    3. Run one forward pass for ALL active sequences
    4. Remove FINISHED sequences (those that generated EOS or hit max_len)
    5. Go to step 1

Benefits:
  - Finished sequences immediately leave the batch → no wasted computation
  - New requests immediately join when capacity opens → no GPU idle time
  - Works with PagedAttention → no padding waste in KV cache
  - Result: 2-5× higher throughput vs static batching

Example:
  Time t=0:  Batch = [A, B, C]  (3 sequences)
  Time t=10: B finishes.  Batch = [A, C, D]  (D was waiting, joins immediately)
  Time t=15: C finishes.  Batch = [A, D, E, F]  (E and F join)
  ...
  GPU never idles. No wasted computation. Max utilization.
"""

import time
import asyncio
import logging
import threading
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
from queue import Queue, Empty

import torch

logger = logging.getLogger(__name__)


# ─── Request / Response Types ─────────────────────────────────────────────────

class RequestStatus(Enum):
    WAITING   = "waiting"    # in queue, not yet running
    RUNNING   = "running"    # currently in active batch
    FINISHED  = "finished"   # completed (EOS or max_len)
    ABORTED   = "aborted"    # cancelled by client


@dataclass
class GenerationRequest:
    """A single text generation request."""
    request_id:    str
    prompt_ids:    List[int]                # tokenized prompt
    max_new_tokens: int = 256
    temperature:   float = 0.8
    top_p:         float = 0.95
    stop_tokens:   List[int] = field(default_factory=list)

    # State (mutated during generation)
    status:          RequestStatus = RequestStatus.WAITING
    generated_ids:   List[int]     = field(default_factory=list)
    n_prompt_tokens: int            = 0
    arrival_time:    float          = field(default_factory=time.time)
    start_time:      Optional[float] = None   # when first scheduled
    finish_time:     Optional[float] = None

    def __post_init__(self):
        self.n_prompt_tokens = len(self.prompt_ids)

    @property
    def n_generated(self) -> int:
        return len(self.generated_ids)

    @property
    def is_finished(self) -> bool:
        return self.status in (RequestStatus.FINISHED, RequestStatus.ABORTED)

    @property
    def reached_max_tokens(self) -> bool:
        return self.n_generated >= self.max_new_tokens

    @property
    def ttft_ms(self) -> Optional[float]:
        """Time to first token (ms)."""
        if self.start_time and self.generated_ids:
            return (self.start_time - self.arrival_time) * 1000
        return None

    @property
    def e2e_latency_ms(self) -> Optional[float]:
        """End-to-end latency (ms)."""
        if self.finish_time:
            return (self.finish_time - self.arrival_time) * 1000
        return None

    @property
    def tpot_ms(self) -> Optional[float]:
        """Time per output token (ms)."""
        if self.finish_time and self.start_time and self.n_generated > 0:
            return (self.finish_time - self.start_time) * 1000 / self.n_generated
        return None


@dataclass
class GenerationResult:
    """Result returned to the client when generation completes."""
    request_id:    str
    generated_ids: List[int]
    generated_text: str
    n_prompt_tokens: int
    n_generated_tokens: int
    ttft_ms:       Optional[float]
    e2e_latency_ms: Optional[float]
    tpot_ms:       Optional[float]
    finish_reason: str   # "eos" | "max_tokens" | "stop_token"


# ─── Scheduler ────────────────────────────────────────────────────────────────

class FCFSScheduler:
    """
    First-Come-First-Served scheduler for continuous batching.

    Decides which waiting requests to add to the active batch
    at each iteration, based on available KV cache capacity.

    A more sophisticated scheduler (e.g., priority-based) would
    consider request deadlines, user tiers, or estimated completion times.
    FCFS is simple and fair — a solid baseline.
    """

    def __init__(self, max_batch_size: int = 32, max_waiting_tokens: int = 50):
        self.max_batch_size      = max_batch_size
        self.max_waiting_tokens  = max_waiting_tokens
        self.waiting_queue:  List[GenerationRequest] = []
        self.running_batch:  List[GenerationRequest] = []
        self._lock = threading.Lock()

    def add_request(self, request: GenerationRequest):
        """Add a new request to the waiting queue."""
        with self._lock:
            self.waiting_queue.append(request)
            logger.debug(f"Request {request.request_id} queued. Queue size: {len(self.waiting_queue)}")

    def schedule(self, n_free_kv_blocks: int, kv_block_size: int) -> List[GenerationRequest]:
        """
        Determine which waiting requests to add to the running batch.

        Called at the START of each iteration.
        Adds requests as long as:
          1. Batch size limit not reached
          2. Sufficient KV cache blocks available for new sequence's prompt
        """
        with self._lock:
            n_slots_available = self.max_batch_size - len(self.running_batch)
            newly_scheduled   = []

            for req in list(self.waiting_queue):
                if n_slots_available <= 0:
                    break

                # Estimate KV blocks needed for this request's prompt
                import math
                blocks_needed = math.ceil(req.n_prompt_tokens / kv_block_size)

                if blocks_needed <= n_free_kv_blocks:
                    req.status     = RequestStatus.RUNNING
                    req.start_time = time.time()
                    self.running_batch.append(req)
                    self.waiting_queue.remove(req)
                    n_free_kv_blocks -= blocks_needed
                    n_slots_available -= 1
                    newly_scheduled.append(req)
                    logger.debug(
                        f"Scheduled {req.request_id} "
                        f"(prompt={req.n_prompt_tokens} tokens, "
                        f"blocks_needed={blocks_needed})"
                    )

            return newly_scheduled

    def step(self, new_token_ids: Dict[str, int], eos_token_id: int) -> List[GenerationRequest]:
        """
        Update request states after one generation step.
        Returns list of FINISHED requests to be removed from batch.

        Called at the END of each iteration after token generation.
        """
        with self._lock:
            finished = []
            for req in self.running_batch:
                token_id = new_token_ids.get(req.request_id)
                if token_id is None:
                    continue

                req.generated_ids.append(token_id)

                # Check termination conditions
                finish_reason = None
                if token_id == eos_token_id:
                    finish_reason = "eos"
                elif req.reached_max_tokens:
                    finish_reason = "max_tokens"
                elif token_id in req.stop_tokens:
                    finish_reason = "stop_token"

                if finish_reason:
                    req.status      = RequestStatus.FINISHED
                    req.finish_time = time.time()
                    finished.append(req)
                    logger.debug(
                        f"Request {req.request_id} finished: "
                        f"{req.n_generated} tokens, reason={finish_reason}"
                    )

            for req in finished:
                self.running_batch.remove(req)

            return finished

    @property
    def n_waiting(self) -> int:
        return len(self.waiting_queue)

    @property
    def n_running(self) -> int:
        return len(self.running_batch)

    def stats(self) -> dict:
        with self._lock:
            return {
                'n_waiting': len(self.waiting_queue),
                'n_running': len(self.running_batch),
                'total':     len(self.waiting_queue) + len(self.running_batch),
            }


# ─── Continuous Batching Engine ───────────────────────────────────────────────

class ContinuousBatchingEngine:
    """
    The core serving engine implementing continuous batching.

    Manages the generate loop:
      While True:
        1. Schedule new requests (if capacity available)
        2. Prefill step for newly added requests (process entire prompt)
        3. Decode step for all running requests (generate one token each)
        4. Remove finished requests, return results to clients

    Key difference from static batching:
      - We don't wait for the batch to be "full" before starting
      - We don't wait for all sequences to finish before accepting more
      - Every single forward pass may have a different set of sequences

    Args:
        model:         the language model to serve
        tokenizer:     tokenizer for the model
        scheduler:     request scheduler (FCFS or priority)
        block_manager: PagedAttention block manager
        eos_token_id:  end-of-sequence token id
    """

    def __init__(
        self,
        model,
        tokenizer,
        scheduler:     FCFSScheduler,
        block_manager,    # BlockManager from paged_attention.py
        eos_token_id:  int,
        device:        torch.device,
    ):
        self.model          = model
        self.tokenizer      = tokenizer
        self.scheduler      = scheduler
        self.block_manager  = block_manager
        self.eos_token_id   = eos_token_id
        self.device         = device

        # Metrics tracking
        self.total_requests_served = 0
        self.total_tokens_generated = 0
        self.generation_start_time  = None
        self._result_callbacks: Dict[str, Callable] = {}
        self._running = False

    def register_callback(self, request_id: str, callback: Callable):
        """Register a callback to be called when a request completes."""
        self._result_callbacks[request_id] = callback

    @torch.no_grad()
    def _prefill(self, requests: List[GenerationRequest]) -> Dict[str, int]:
        """
        Prefill step: process the full prompt for newly added requests.

        For each new request, we run the model on the entire prompt to:
          1. Populate the KV cache with prompt key/value pairs
          2. Get the distribution for the FIRST generated token

        Unlike the decode step (1 token at a time), prefill processes
        the full prompt in PARALLEL — this is where the transformer's
        parallelism shines.

        Returns:
            first_tokens: dict mapping request_id → first generated token id
        """
        if not requests:
            return {}

        first_tokens = {}
        for req in requests:
            # Initialize KV cache for this sequence
            self.block_manager.init_sequence(req.request_id)

            # Tokenize and run the prompt through the model
            prompt_ids = torch.tensor(
                req.prompt_ids, dtype=torch.long, device=self.device
            ).unsqueeze(0)   # [1, n_prompt]

            # Forward pass: fills KV cache, returns logits for next token
            outputs = self.model(prompt_ids)
            next_token_logits = outputs.logits[0, -1, :]  # [vocab]

            # Sample first token
            first_token = self._sample(next_token_logits, req.temperature, req.top_p)
            first_tokens[req.request_id] = first_token

        return first_tokens

    @torch.no_grad()
    def _decode(self, requests: List[GenerationRequest]) -> Dict[str, int]:
        """
        Decode step: generate one new token for each running request.

        All sequences generate ONE token per forward pass.
        This is the "1 token per iteration" property of continuous batching.

        For each sequence, we feed:
          - The LAST generated token as input
          - The KV cache handles the full context history

        Returns:
            new_tokens: dict mapping request_id → newly generated token id
        """
        if not requests:
            return {}

        new_tokens = {}

        # In a real implementation, all sequences run in one batched forward pass.
        # Here we process them sequentially for clarity.
        # Production systems batch by padding token ids and using a custom
        # attention kernel that handles variable-length sequences.
        for req in requests:
            # Input: only the last generated token (context is in KV cache)
            if req.generated_ids:
                last_token_id = req.generated_ids[-1]
            else:
                last_token_id = req.prompt_ids[-1]

            input_ids = torch.tensor(
                [[last_token_id]], dtype=torch.long, device=self.device
            )  # [1, 1]

            outputs = self.model(input_ids)
            logits  = outputs.logits[0, -1, :]  # [vocab]

            next_token = self._sample(logits, req.temperature, req.top_p)
            new_tokens[req.request_id] = next_token

        return new_tokens

    def _sample(self, logits: torch.Tensor, temperature: float, top_p: float) -> int:
        """Sample a token from logits using temperature + top-p (nucleus) sampling."""
        if temperature == 0:
            return logits.argmax().item()

        logits = logits / temperature
        probs  = torch.softmax(logits, dim=-1)

        # Top-p (nucleus) sampling
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
        # Remove tokens with cumulative probability above top_p
        sorted_mask = cumsum_probs - sorted_probs > top_p
        sorted_probs[sorted_mask] = 0
        sorted_probs /= sorted_probs.sum()

        sampled_idx = torch.multinomial(sorted_probs, 1).item()
        return sorted_indices[sampled_idx].item()

    def _handle_finished(self, finished: List[GenerationRequest]):
        """Process finished requests: decode text, invoke callbacks."""
        for req in finished:
            # Free KV cache blocks for this sequence
            self.block_manager.free_sequence(req.request_id)

            # Decode generated tokens to text
            generated_text = self.tokenizer.decode(
                req.generated_ids, skip_special_tokens=True
            )

            result = GenerationResult(
                request_id=req.request_id,
                generated_ids=req.generated_ids,
                generated_text=generated_text,
                n_prompt_tokens=req.n_prompt_tokens,
                n_generated_tokens=req.n_generated,
                ttft_ms=req.ttft_ms,
                e2e_latency_ms=req.e2e_latency_ms,
                tpot_ms=req.tpot_ms,
                finish_reason="eos" if req.generated_ids[-1] == self.eos_token_id else "max_tokens",
            )

            self.total_requests_served  += 1
            self.total_tokens_generated += req.n_generated

            # Invoke client callback if registered
            if req.request_id in self._result_callbacks:
                self._result_callbacks.pop(req.request_id)(result)

    def run_step(self) -> dict:
        """
        Execute one iteration of the continuous batching loop.

        Returns step statistics for monitoring.
        """
        t0 = time.perf_counter()

        # 1. Schedule new requests
        newly_added = self.scheduler.schedule(
            n_free_kv_blocks=self.block_manager.n_free_blocks,
            kv_block_size=self.block_manager.block_size,
        )

        # 2. Prefill newly added requests
        first_tokens = {}
        if newly_added:
            first_tokens = self._prefill(newly_added)

        # 3. Decode step for all PREVIOUSLY running requests
        previously_running = [
            r for r in self.scheduler.running_batch
            if r not in newly_added
        ]
        decode_tokens = self._decode(previously_running)

        # Merge new tokens from prefill and decode
        all_new_tokens = {**first_tokens, **decode_tokens}

        # 4. Update scheduler, check for finished requests
        finished = self.scheduler.step(all_new_tokens, self.eos_token_id)
        self._handle_finished(finished)

        step_time_ms = (time.perf_counter() - t0) * 1000

        return {
            'step_time_ms':  step_time_ms,
            'n_running':     self.scheduler.n_running,
            'n_waiting':     self.scheduler.n_waiting,
            'n_finished':    len(finished),
            'n_new_tokens':  len(all_new_tokens),
            'kv_utilization': self.block_manager.utilization,
        }

    def run(self, poll_interval: float = 0.001):
        """
        Main serving loop. Call this in a background thread or async context.
        Runs continuously until stop() is called.
        """
        self._running = True
        self.generation_start_time = time.time()
        logger.info("Continuous batching engine started")

        while self._running:
            if self.scheduler.n_running > 0 or self.scheduler.n_waiting > 0:
                stats = self.run_step()
            else:
                time.sleep(poll_interval)

        logger.info(
            f"Engine stopped. Served {self.total_requests_served} requests, "
            f"{self.total_tokens_generated} total tokens."
        )

    def stop(self):
        self._running = False

    def throughput_stats(self) -> dict:
        """Return aggregate throughput statistics."""
        elapsed = time.time() - (self.generation_start_time or time.time())
        return {
            'total_requests':   self.total_requests_served,
            'total_tokens':     self.total_tokens_generated,
            'elapsed_s':        elapsed,
            'requests_per_sec': self.total_requests_served / max(elapsed, 1),
            'tokens_per_sec':   self.total_tokens_generated / max(elapsed, 1),
        }
