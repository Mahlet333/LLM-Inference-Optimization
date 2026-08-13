"""
kv_cache/paged_attention.py

PagedAttention: Virtual Memory for KV Caches
Paper: "Efficient Memory Management for Large Language Model Serving
        with PagedAttention" — Kwon et al., SOSP 2023
        (The core innovation behind vLLM)

─── The Problem ─────────────────────────────────────────────────────────────

Standard KV cache management pre-allocates a contiguous block of GPU memory
for each request equal to max_seq_len:

  Request A (actual length 50):  [K_0 K_1 ... K_49 | EMPTY ... EMPTY]
                                  ←── 50 used ──→ ←── 462 wasted ──→
  Request B (actual length 200): [K_0 ... K_199 | EMPTY ... EMPTY]

Problems:
  1. INTERNAL FRAGMENTATION: most of the pre-allocated memory is wasted
     because we don't know the final sequence length in advance
  
  2. EXTERNAL FRAGMENTATION: requests with different lengths create gaps
     between allocations that are too small for new requests
  
  3. MEMORY WASTE: a server with 80GB GPU might serve only 20 concurrent
     requests because most memory is wasted on padding/fragmentation

Typical utilization with naive KV cache: 20-40% of GPU memory is wasted.

─── The Solution: PagedAttention ────────────────────────────────────────────

Inspired by virtual memory in operating systems:
  - Divide KV cache into fixed-size BLOCKS (like OS memory pages)
  - Each block holds keys/values for BLOCK_SIZE tokens
  - Blocks are allocated on demand as sequences grow
  - Blocks for one sequence don't need to be contiguous in memory
  - A PAGE TABLE maps (sequence, block_idx) → physical block location

For a sequence that grows to 37 tokens with block_size=16:
  Block 0: tokens [0..15]    → physical block #7
  Block 1: tokens [16..31]   → physical block #2  (not contiguous!)
  Block 2: tokens [32..36]   → physical block #15 (partially filled)

Benefits:
  - Near-zero internal fragmentation (last block may be partially filled)
  - Zero external fragmentation (blocks are uniform size)
  - Memory utilization: 60-95% (vs 20-40% for naive approach)
  - 2-4× more concurrent requests on same hardware

─── Attention with PagedAttention ───────────────────────────────────────────

Modified attention computation:
  Instead of: attn(Q, K_contiguous, V_contiguous)
  We use:     gather K,V blocks from the page table, then compute attention

In practice this requires a custom CUDA kernel (implemented in vLLM using
Triton). Our Python implementation simulates the logic using PyTorch gather
operations — the key data structures and algorithms are identical.
"""

import math
import time
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ─── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class KVBlock:
    """
    A single physical KV cache block.
    Stores keys and values for up to block_size tokens.

    Physical layout in GPU memory:
        keys:   [num_heads, block_size, head_dim]
        values: [num_heads, block_size, head_dim]
    """
    block_id:   int
    keys:       torch.Tensor    # [num_heads, block_size, head_dim]
    values:     torch.Tensor    # [num_heads, block_size, head_dim]
    n_filled:   int = 0         # how many token slots are filled
    ref_count:  int = 0         # reference count (for copy-on-write / prefix sharing)

    @property
    def is_full(self) -> bool:
        return self.n_filled >= self.keys.shape[1]

    @property
    def remaining_slots(self) -> int:
        return self.keys.shape[1] - self.n_filled


@dataclass
class SequenceKVCache:
    """
    Virtual KV cache for a single sequence.
    Maps logical token positions to physical blocks via page table.

    page_table[i] = physical block holding tokens [i*block_size .. (i+1)*block_size - 1]
    """
    seq_id:     int
    page_table: List[int] = field(default_factory=list)   # logical → physical block ids
    n_tokens:   int = 0                                    # total tokens in this sequence

    def n_logical_blocks(self) -> int:
        return len(self.page_table)

    def last_block_id(self) -> Optional[int]:
        return self.page_table[-1] if self.page_table else None


# ─── Block Manager ────────────────────────────────────────────────────────────

class BlockManager:
    """
    Physical KV cache block manager.
    Analogous to the OS memory allocator for virtual memory.

    Manages a pool of physical blocks in GPU memory.
    Tracks which blocks are free and which are in use.
    Handles allocation, deallocation, and the page table.
    """

    def __init__(
        self,
        num_blocks:  int,
        block_size:  int,
        num_heads:   int,
        head_dim:    int,
        device:      torch.device,
        dtype:       torch.dtype = torch.float16,
    ):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_heads  = num_heads
        self.head_dim   = head_dim
        self.device     = device
        self.dtype      = dtype

        # Pre-allocate the ENTIRE KV cache pool at initialization
        # This is key: we allocate once upfront rather than dynamically
        # to avoid GPU memory allocation overhead during inference
        logger.info(
            f"Allocating KV cache: {num_blocks} blocks × {block_size} tokens "
            f"× {num_heads} heads × {head_dim} dim"
        )
        kv_cache_bytes = (
            num_blocks * block_size * num_heads * head_dim * 2  # K and V
            * (2 if dtype == torch.float16 else 4)               # bytes per element
        ) / 1e9
        logger.info(f"KV cache size: {kv_cache_bytes:.2f} GB")

        # Physical key/value storage: [num_blocks, num_heads, block_size, head_dim]
        self.key_cache   = torch.zeros(num_blocks, num_heads, block_size, head_dim,
                                        dtype=dtype, device=device)
        self.value_cache = torch.zeros(num_blocks, num_heads, block_size, head_dim,
                                        dtype=dtype, device=device)

        # Free block tracking: a stack of available block ids
        self.free_blocks: List[int] = list(range(num_blocks))
        self.used_blocks: Dict[int, int] = {}   # block_id → ref_count

        # Sequence page tables
        self.seq_caches: Dict[int, SequenceKVCache] = {}

        logger.info(f"Block manager ready: {num_blocks} blocks available")

    # ── Block Allocation ──────────────────────────────────────────────────────

    def allocate_block(self) -> int:
        """Allocate a free physical block. Returns block id."""
        if not self.free_blocks:
            raise RuntimeError(
                f"KV cache OOM: no free blocks. "
                f"Currently serving {len(self.seq_caches)} sequences. "
                f"Consider evicting sequences or increasing num_blocks."
            )
        block_id = self.free_blocks.pop()
        self.used_blocks[block_id] = 1
        return block_id

    def free_block(self, block_id: int):
        """Return a block to the free pool."""
        if block_id in self.used_blocks:
            self.used_blocks[block_id] -= 1
            if self.used_blocks[block_id] == 0:
                del self.used_blocks[block_id]
                self.free_blocks.append(block_id)
                # Zero out the block for security (optional)
                self.key_cache[block_id].zero_()
                self.value_cache[block_id].zero_()

    @property
    def n_free_blocks(self) -> int:
        return len(self.free_blocks)

    @property
    def n_used_blocks(self) -> int:
        return len(self.used_blocks)

    @property
    def utilization(self) -> float:
        return self.n_used_blocks / self.num_blocks

    # ── Sequence Management ───────────────────────────────────────────────────

    def init_sequence(self, seq_id: int):
        """Initialize KV cache tracking for a new sequence."""
        if seq_id in self.seq_caches:
            raise ValueError(f"Sequence {seq_id} already exists")
        self.seq_caches[seq_id] = SequenceKVCache(seq_id=seq_id)

    def free_sequence(self, seq_id: int):
        """Free all KV cache blocks for a completed/evicted sequence."""
        if seq_id not in self.seq_caches:
            return
        cache = self.seq_caches.pop(seq_id)
        for block_id in cache.page_table:
            self.free_block(block_id)

    def can_append_token(self, seq_id: int) -> bool:
        """Check if we can append a token (need free block if current is full)."""
        cache = self.seq_caches[seq_id]
        if not cache.page_table:
            return self.n_free_blocks > 0
        last_block_id = cache.last_block_id()
        block_offset  = cache.n_tokens % self.block_size
        if block_offset == 0:
            # Current block is full — need a new one
            return self.n_free_blocks > 0
        return True

    # ── KV Cache Read/Write ───────────────────────────────────────────────────

    def append_token_kv(
        self,
        seq_id:    int,
        key:       torch.Tensor,    # [num_heads, head_dim]
        value:     torch.Tensor,    # [num_heads, head_dim]
    ):
        """
        Append one token's KV pair to the sequence's cache.
        Allocates a new block if the current one is full.
        """
        cache        = self.seq_caches[seq_id]
        block_offset = cache.n_tokens % self.block_size

        # Allocate new block if needed
        if block_offset == 0:
            new_block_id = self.allocate_block()
            cache.page_table.append(new_block_id)

        # Write KV to the current block at the right offset
        current_block_id = cache.last_block_id()
        self.key_cache[current_block_id, :, block_offset, :]   = key
        self.value_cache[current_block_id, :, block_offset, :] = value
        cache.n_tokens += 1

    def gather_kv(self, seq_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Gather all cached K and V tensors for a sequence.

        The blocks may not be contiguous in physical memory —
        we gather them using the page table into a contiguous tensor
        for attention computation.

        Returns:
            keys:   [num_heads, n_tokens, head_dim]
            values: [num_heads, n_tokens, head_dim]
        """
        cache    = self.seq_caches[seq_id]
        n_tokens = cache.n_tokens
        if n_tokens == 0:
            shape = (self.num_heads, 0, self.head_dim)
            return (
                torch.empty(shape, dtype=self.dtype, device=self.device),
                torch.empty(shape, dtype=self.dtype, device=self.device),
            )

        # Gather blocks from page table
        block_ids    = cache.page_table
        gathered_k   = self.key_cache[block_ids]    # [n_blocks, num_heads, block_size, head_dim]
        gathered_v   = self.value_cache[block_ids]

        # Reshape: [n_blocks, num_heads, block_size, head_dim]
        #       → [num_heads, n_blocks * block_size, head_dim]
        n_blocks = len(block_ids)
        keys   = gathered_k.permute(1, 0, 2, 3).reshape(
            self.num_heads, n_blocks * self.block_size, self.head_dim
        )
        values = gathered_v.permute(1, 0, 2, 3).reshape(
            self.num_heads, n_blocks * self.block_size, self.head_dim
        )

        # Trim to actual token count (last block may be partially filled)
        return keys[:, :n_tokens, :], values[:, :n_tokens, :]

    def get_stats(self) -> dict:
        """Return memory utilization statistics."""
        return {
            'num_blocks':        self.num_blocks,
            'free_blocks':       self.n_free_blocks,
            'used_blocks':       self.n_used_blocks,
            'utilization':       self.utilization,
            'n_sequences':       len(self.seq_caches),
            'total_tokens_cached': sum(c.n_tokens for c in self.seq_caches.values()),
        }


# ─── Paged Attention ─────────────────────────────────────────────────────────

class PagedAttention:
    """
    Multi-head attention using PagedAttention KV cache.

    Replaces the standard attention mechanism in transformer blocks.
    Uses the BlockManager for KV storage and retrieval.

    This is a Python/PyTorch reference implementation of the algorithm.
    Production use (vLLM) implements this with custom Triton/CUDA kernels
    for the block-gather and attention operations.
    """

    def __init__(
        self,
        block_manager: BlockManager,
        num_heads:     int,
        head_dim:      int,
        scale:         Optional[float] = None,
    ):
        self.block_manager = block_manager
        self.num_heads     = num_heads
        self.head_dim      = head_dim
        self.scale         = scale or (head_dim ** -0.5)

    def forward(
        self,
        query:       torch.Tensor,    # [batch, num_heads, 1, head_dim] (single new token)
        key_new:     torch.Tensor,    # [batch, num_heads, 1, head_dim]
        value_new:   torch.Tensor,    # [batch, num_heads, 1, head_dim]
        seq_ids:     List[int],       # which sequences in this batch
    ) -> torch.Tensor:
        """
        Compute attention for a batch of sequences, each adding one new token.

        For each sequence:
          1. Append new KV to PagedAttention cache
          2. Gather all historical KV from blocks
          3. Compute attention over full history

        Returns:
            output: [batch, num_heads, 1, head_dim]
        """
        outputs = []
        B = query.shape[0]

        for b, seq_id in enumerate(seq_ids):
            q = query[b]       # [num_heads, 1, head_dim]
            k = key_new[b, :, 0, :]    # [num_heads, head_dim]
            v = value_new[b, :, 0, :]  # [num_heads, head_dim]

            # Append this token's KV to the paged cache
            self.block_manager.append_token_kv(seq_id, k, v)

            # Gather all KV (including the new token)
            k_all, v_all = self.block_manager.gather_kv(seq_id)
            # k_all: [num_heads, n_tokens, head_dim]

            # Standard scaled dot-product attention
            # q:     [num_heads, 1,        head_dim]
            # k_all: [num_heads, n_tokens, head_dim]
            attn_weights = torch.einsum(
                'hqd,hkd->hqk', q, k_all
            ) * self.scale  # [num_heads, 1, n_tokens]

            attn_weights = F.softmax(attn_weights, dim=-1)

            out = torch.einsum(
                'hqk,hkd->hqd', attn_weights, v_all
            )  # [num_heads, 1, head_dim]

            outputs.append(out)

        return torch.stack(outputs, dim=0)  # [B, num_heads, 1, head_dim]


# ─── Memory Simulator ─────────────────────────────────────────────────────────

class KVCacheSimulator:
    """
    Simulates KV cache memory usage under different allocation strategies.
    Used for benchmarking and capacity planning.

    Compares:
      1. Naive: pre-allocate max_seq_len per request
      2. PagedAttention: allocate on demand in blocks
    """

    def __init__(self, block_size: int = 16, num_heads: int = 12, head_dim: int = 64):
        self.block_size = block_size
        self.num_heads  = num_heads
        self.head_dim   = head_dim
        # Bytes per token KV pair (K + V, FP16)
        self.bytes_per_token = 2 * num_heads * head_dim * 2

    def bytes_per_block(self) -> int:
        return self.block_size * self.bytes_per_token

    def simulate_naive(
        self,
        request_lengths: List[int],
        max_seq_len:     int = 2048,
    ) -> dict:
        """
        Simulate naive pre-allocation strategy.
        Every request pre-allocates max_seq_len regardless of actual length.
        """
        total_allocated = len(request_lengths) * max_seq_len * self.bytes_per_token
        total_used      = sum(request_lengths) * self.bytes_per_token
        waste           = total_allocated - total_used
        return {
            'strategy':         'naive',
            'allocated_gb':     total_allocated / 1e9,
            'used_gb':          total_used / 1e9,
            'wasted_gb':        waste / 1e9,
            'utilization':      total_used / total_allocated,
        }

    def simulate_paged(
        self,
        request_lengths: List[int],
    ) -> dict:
        """
        Simulate PagedAttention block allocation.
        Allocates exactly the blocks needed (rounded up to block_size).
        """
        total_blocks = sum(
            math.ceil(n / self.block_size)
            for n in request_lengths
        )
        total_allocated = total_blocks * self.bytes_per_block()
        total_used      = sum(request_lengths) * self.bytes_per_token
        waste           = total_allocated - total_used   # only last-block waste

        return {
            'strategy':         'paged_attention',
            'allocated_gb':     total_allocated / 1e9,
            'used_gb':          total_used / 1e9,
            'wasted_gb':        waste / 1e9,
            'utilization':      total_used / total_allocated,
            'n_blocks':         total_blocks,
        }

    def compare(
        self,
        request_lengths: List[int],
        max_seq_len:     int = 2048,
    ) -> dict:
        """Compare naive vs PagedAttention for a set of request lengths."""
        naive = self.simulate_naive(request_lengths, max_seq_len)
        paged = self.simulate_paged(request_lengths)
        return {
            'naive':  naive,
            'paged':  paged,
            'memory_savings_gb': naive['allocated_gb'] - paged['allocated_gb'],
            'throughput_improvement': naive['allocated_gb'] / paged['allocated_gb'],
            'n_requests': len(request_lengths),
            'mean_length': sum(request_lengths) / len(request_lengths),
        }
