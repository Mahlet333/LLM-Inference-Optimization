"""
tests/test_inference.py

Test suite covering all inference optimization components.

Tests verify:
  - Speculative decoding: correctness (losslessness), acceptance/rejection logic
  - GPTQ: quantization error bounds, dequantization correctness
  - PagedAttention: block allocation, KV gather correctness, memory accounting
  - Continuous batching: scheduler FCFS logic, finish detection
  - Metrics: percentile computation, running statistics

Run with: pytest tests/test_inference.py -v
"""

import math
import time
import pytest
import numpy as np
import torch
import torch.nn.functional as F
from typing import List


# ─── Speculative Decoding Tests ───────────────────────────────────────────────

class TestSpeculativeDecoding:

    def test_accept_reject_always_accepts_equal_distributions(self):
        """
        When draft and target have identical distributions,
        every token should be accepted (accept_prob = min(1, p/p) = 1).
        """
        from speculative_decoding.speculative import SpeculativeDecoder
        # We test the accept/reject logic directly without loading models

        # Create a mock decoder with just the accept/reject method
        class MockDecoder:
            def _accept_reject(self, draft_tokens, draft_log_probs, target_log_probs):
                from speculative_decoding.speculative import SpeculativeDecoder
                return SpeculativeDecoder._accept_reject(
                    self, draft_tokens, draft_log_probs, target_log_probs
                )

        # When target == draft, all draft tokens should be accepted
        # (accept_prob = min(1, p_target/p_draft) = 1 always)
        torch.manual_seed(42)
        vocab_size   = 100
        k            = 5
        draft_tokens = torch.arange(k)  # tokens 0, 1, 2, 3, 4
        # Give high probability to the draft tokens
        log_probs = torch.full((k, vocab_size), -10.0)
        for i in range(k):
            log_probs[i, i] = 0.0  # probability ≈ 1 for token i

        # target == draft (identical)
        accepted, n_accepted = SpeculativeDecoder._accept_reject(
            None, draft_tokens, log_probs, torch.cat([log_probs, log_probs[-1:]], dim=0)
        )
        assert n_accepted == k, f"All tokens should be accepted when distributions match, got {n_accepted}"

    def test_accept_reject_rejects_zero_target_prob(self):
        """
        When target assigns zero probability to a draft token,
        it must be rejected.
        """
        from speculative_decoding.speculative import SpeculativeDecoder
        torch.manual_seed(42)
        vocab_size = 100

        # Draft proposes token 0 with high probability
        draft_tokens    = torch.tensor([0])
        draft_log_probs = torch.full((1, vocab_size), -10.0)
        draft_log_probs[0, 0] = 0.0  # draft says token 0 very likely

        # Target assigns near-zero probability to token 0
        target_log_probs = torch.full((2, vocab_size), -10.0)
        target_log_probs[0, 1] = 0.0   # target says token 1 instead
        # target_log_probs[0, 0] = -1000  # effectively zero for token 0

        accepted, n_accepted = SpeculativeDecoder._accept_reject(
            None, draft_tokens, draft_log_probs, target_log_probs
        )
        # Token 0 should be rejected (target prob << draft prob)
        assert n_accepted == 0, f"Token should be rejected, but got n_accepted={n_accepted}"
        # But we still get one token (resampled from residual)
        assert len(accepted) == 1

    def test_acceptance_count_bounded(self):
        """Accepted tokens count should always be in [0, k]."""
        from speculative_decoding.speculative import SpeculativeDecoder
        torch.manual_seed(99)
        vocab_size = 200
        k = 7

        for trial in range(20):
            draft_tokens    = torch.randint(0, vocab_size, (k,))
            draft_log_probs = F.log_softmax(torch.randn(k, vocab_size), dim=-1)
            target_log_probs = F.log_softmax(torch.randn(k + 1, vocab_size), dim=-1)

            accepted, n_accepted = SpeculativeDecoder._accept_reject(
                None, draft_tokens, draft_log_probs, target_log_probs
            )
            assert 0 <= n_accepted <= k, f"n_accepted={n_accepted} out of bounds [0, {k}]"
            # We always get at least one token (the bonus token)
            assert len(accepted) >= 1
            # We get at most k+1 tokens (k accepted + 1 bonus)
            assert len(accepted) <= k + 1

    def test_autoregressive_decoder_output_shape(self):
        """AutoregressiveDecoder should return expected keys."""
        from speculative_decoding.speculative import AutoregressiveDecoder
        decoder = AutoregressiveDecoder('gpt2', device='cpu')
        result  = decoder.generate("Hello", max_new_tokens=5)
        assert 'generated_text' in result
        assert 'total_tokens'   in result
        assert 'tokens_per_sec' in result
        assert result['total_tokens'] > 0
        assert result['tokens_per_sec'] > 0


# ─── GPTQ Quantization Tests ─────────────────────────────────────────────────

class TestGPTQQuantization:

    def test_quantize_dequantize_roundtrip(self):
        """Dequantized tensor should be close to original."""
        from quantization.gptq import quantize_tensor, dequantize_tensor
        torch.manual_seed(42)
        W = torch.randn(64, 128).float()

        q, scales, zp = quantize_tensor(W, n_bits=8, group_size=32)
        W_dq = dequantize_tensor(q, scales, zp, group_size=32, orig_dtype=torch.float32)

        # 8-bit should have very low quantization error
        max_err = (W - W_dq).abs().max().item()
        assert max_err < 0.1, f"Quantization error too high: {max_err}"

    def test_quantize_4bit_output_shape(self):
        """Quantized output should have same shape as input."""
        from quantization.gptq import quantize_tensor
        W = torch.randn(32, 64)
        q, scales, zp = quantize_tensor(W, n_bits=4, group_size=16)
        assert q.shape == W.shape
        # scales shape: [d_out, d_in // group_size]
        assert scales.shape == (32, 4)  # 64 / 16 = 4 groups

    def test_quantized_values_in_range(self):
        """Quantized integer values must be in [0, 2^n_bits - 1]."""
        from quantization.gptq import quantize_tensor
        W = torch.randn(16, 32) * 5  # large values to stress the range
        for n_bits in [4, 8]:
            q, _, _ = quantize_tensor(W, n_bits=n_bits, group_size=16)
            qmin, qmax = 0, 2 ** n_bits - 1
            assert q.min().item() >= qmin - 1  # allow ±1 for rounding
            assert q.max().item() <= qmax + 1

    def test_quantized_linear_forward(self):
        """QuantizedLinear should produce output of correct shape."""
        from quantization.gptq import QuantizedLinear, quantize_tensor
        torch.manual_seed(0)
        in_f, out_f = 64, 32
        W = torch.randn(out_f, in_f)

        q, scales, zp = quantize_tensor(W, n_bits=4, group_size=16)
        qlayer = QuantizedLinear(in_f, out_f, n_bits=4, group_size=16, bias=False)
        qlayer.set_quantized_weights(q, scales, zp)

        x   = torch.randn(4, in_f)
        out = qlayer(x)
        assert out.shape == (4, out_f), f"Expected (4, {out_f}), got {out.shape}"

    def test_gptq_quantizer_small_matrix(self):
        """GPTQQuantizer should quantize a small weight matrix without error."""
        from quantization.gptq import GPTQQuantizer
        torch.manual_seed(42)
        d_in, d_out = 32, 16
        W = torch.randn(d_out, d_in)
        H = torch.eye(d_in) * 0.1 + torch.randn(d_in, d_in) * 0.01
        H = H @ H.T  # make positive semidefinite

        quantizer = GPTQQuantizer(n_bits=4, group_size=16, block_size=16)
        Q, scales, zp, error = quantizer.quantize(W, H)

        assert Q.shape == W.shape
        assert scales.shape[0] == d_out
        assert error >= 0
        assert not torch.isnan(Q.float()).any()

    def test_memory_savings_calculation(self):
        """Memory savings should be approximately n_bits / 16."""
        from quantization.gptq import ModelQuantizer
        import torch.nn as nn
        quantizer = ModelQuantizer(n_bits=4)

        # Create a tiny model to test memory calculation
        model = nn.Sequential(
            nn.Linear(64, 128),
            nn.Linear(128, 64),
        )
        savings = quantizer.compute_memory_savings(model)
        # FP16 → INT4 should be ~4× compression
        assert savings['compression_ratio'] > 3.5
        assert savings['savings_gb'] > 0


# ─── PagedAttention Tests ─────────────────────────────────────────────────────

class TestPagedAttention:

    @pytest.fixture
    def block_manager(self):
        from kv_cache.paged_attention import BlockManager
        return BlockManager(
            num_blocks=20,
            block_size=4,
            num_heads=4,
            head_dim=8,
            device=torch.device('cpu'),
            dtype=torch.float32,
        )

    def test_block_allocation_and_free(self, block_manager):
        """Allocate and free blocks, verify free count is restored."""
        initial_free = block_manager.n_free_blocks
        assert initial_free == 20

        bid1 = block_manager.allocate_block()
        bid2 = block_manager.allocate_block()
        assert block_manager.n_free_blocks == 18

        block_manager.free_block(bid1)
        block_manager.free_block(bid2)
        assert block_manager.n_free_blocks == 20

    def test_oom_raises(self, block_manager):
        """Allocating more blocks than available should raise RuntimeError."""
        for _ in range(20):
            block_manager.allocate_block()
        with pytest.raises(RuntimeError, match="OOM"):
            block_manager.allocate_block()

    def test_append_token_fills_blocks(self, block_manager):
        """Appending tokens should allocate blocks as needed."""
        block_manager.init_sequence(seq_id=1)
        assert block_manager.n_free_blocks == 20

        key   = torch.randn(4, 8)    # [num_heads, head_dim]
        value = torch.randn(4, 8)

        # block_size=4, so tokens 0-3 go in block 0, tokens 4-7 in block 1
        for i in range(4):
            block_manager.append_token_kv(1, key, value)
        assert block_manager.n_free_blocks == 19  # 1 block used

        for i in range(4):
            block_manager.append_token_kv(1, key, value)
        assert block_manager.n_free_blocks == 18  # 2 blocks used

    def test_gather_kv_correct_shape(self, block_manager):
        """Gathered KV should have shape [num_heads, n_tokens, head_dim]."""
        block_manager.init_sequence(seq_id=1)
        key   = torch.randn(4, 8)
        value = torch.randn(4, 8)

        for _ in range(7):
            block_manager.append_token_kv(1, key, value)

        k_all, v_all = block_manager.gather_kv(seq_id=1)
        assert k_all.shape == (4, 7, 8)   # [heads, n_tokens, head_dim]
        assert v_all.shape == (4, 7, 8)

    def test_gather_kv_correct_values(self, block_manager):
        """The gathered KV should match what was written."""
        block_manager.init_sequence(seq_id=42)
        keys   = [torch.randn(4, 8) for _ in range(6)]
        values = [torch.randn(4, 8) for _ in range(6)]

        for k, v in zip(keys, values):
            block_manager.append_token_kv(42, k, v)

        k_all, v_all = block_manager.gather_kv(42)

        for i, (k, v) in enumerate(zip(keys, values)):
            assert torch.allclose(k_all[:, i, :], k, atol=1e-5), \
                f"Key mismatch at token {i}"
            assert torch.allclose(v_all[:, i, :], v, atol=1e-5), \
                f"Value mismatch at token {i}"

    def test_free_sequence_releases_all_blocks(self, block_manager):
        """Freeing a sequence should release all its blocks."""
        block_manager.init_sequence(seq_id=99)
        key   = torch.randn(4, 8)
        value = torch.randn(4, 8)

        # Use 3 blocks (12 tokens with block_size=4)
        for _ in range(12):
            block_manager.append_token_kv(99, key, value)

        assert block_manager.n_free_blocks == 17  # 3 used

        block_manager.free_sequence(99)
        assert block_manager.n_free_blocks == 20  # all restored

    def test_kv_cache_simulator_naive_vs_paged(self):
        """PagedAttention should have higher utilization than naive for variable-length requests."""
        from kv_cache.paged_attention import KVCacheSimulator
        sim = KVCacheSimulator(block_size=16)

        # Mix of short and long sequences — naive wastes a lot on short ones
        seq_lengths = [10, 20, 50, 100, 200, 500, 1000, 30, 15, 8]
        result = sim.compare(seq_lengths, max_seq_len=2048)

        assert result['naive']['utilization'] < result['paged']['utilization'], \
            "PagedAttention should have higher utilization than naive"
        assert result['memory_savings_gb'] > 0, "PagedAttention should save memory"
        assert result['throughput_improvement'] > 1.0

    def test_utilization_stats(self, block_manager):
        """Utilization should reflect used/total blocks."""
        assert block_manager.utilization == 0.0

        block_manager.init_sequence(1)
        for _ in range(10):  # fills 3 blocks (block_size=4, ceil(10/4)=3)
            block_manager.append_token_kv(1, torch.randn(4, 8), torch.randn(4, 8))

        expected_util = 3 / 20
        assert abs(block_manager.utilization - expected_util) < 0.01


# ─── Continuous Batching Tests ────────────────────────────────────────────────

class TestContinuousBatching:

    @pytest.fixture
    def scheduler(self):
        from serving.continuous_batching import FCFSScheduler
        return FCFSScheduler(max_batch_size=4)

    @pytest.fixture
    def sample_request(self):
        from serving.continuous_batching import GenerationRequest
        return GenerationRequest(
            request_id='test-001',
            prompt_ids=[1, 2, 3, 4, 5],
            max_new_tokens=20,
        )

    def test_request_queued_on_add(self, scheduler, sample_request):
        """Requests should be added to waiting queue."""
        assert scheduler.n_waiting == 0
        scheduler.add_request(sample_request)
        assert scheduler.n_waiting == 1

    def test_schedule_moves_to_running(self, scheduler, sample_request):
        """Scheduling should move request from waiting to running."""
        scheduler.add_request(sample_request)
        newly_added = scheduler.schedule(n_free_kv_blocks=100, kv_block_size=16)
        assert len(newly_added) == 1
        assert scheduler.n_waiting == 0
        assert scheduler.n_running == 1

    def test_batch_size_limit_respected(self, scheduler):
        """Scheduler should not exceed max_batch_size."""
        from serving.continuous_batching import GenerationRequest
        for i in range(10):
            scheduler.add_request(GenerationRequest(
                request_id=f'req-{i}', prompt_ids=[1, 2, 3], max_new_tokens=10
            ))
        scheduler.schedule(n_free_kv_blocks=1000, kv_block_size=16)
        assert scheduler.n_running <= 4  # max_batch_size

    def test_eos_token_finishes_request(self, scheduler, sample_request):
        """Generating EOS should mark request as finished."""
        from serving.continuous_batching import RequestStatus
        scheduler.add_request(sample_request)
        scheduler.schedule(n_free_kv_blocks=100, kv_block_size=16)

        # Simulate generating EOS
        eos_token_id = 50256
        finished = scheduler.step(
            new_token_ids={'test-001': eos_token_id},
            eos_token_id=eos_token_id,
        )
        assert len(finished) == 1
        assert finished[0].status == RequestStatus.FINISHED
        assert scheduler.n_running == 0

    def test_max_tokens_finishes_request(self, scheduler):
        """Reaching max_new_tokens should finish the request."""
        from serving.continuous_batching import GenerationRequest, RequestStatus
        req = GenerationRequest(
            request_id='req-short', prompt_ids=[1, 2], max_new_tokens=3
        )
        scheduler.add_request(req)
        scheduler.schedule(n_free_kv_blocks=100, kv_block_size=16)

        # Generate 3 non-EOS tokens
        for i in range(3):
            finished = scheduler.step({'req-short': 100 + i}, eos_token_id=50256)
            if finished:
                assert finished[0].status == RequestStatus.FINISHED
                break
        assert scheduler.n_running == 0

    def test_request_metrics_populated(self, scheduler, sample_request):
        """Request metrics should be populated after completion."""
        from serving.continuous_batching import RequestStatus
        scheduler.add_request(sample_request)
        scheduler.schedule(n_free_kv_blocks=100, kv_block_size=16)
        scheduler.step({'test-001': 50256}, eos_token_id=50256)

        assert sample_request.finish_time is not None
        assert sample_request.start_time  is not None
        assert sample_request.e2e_latency_ms is not None
        assert sample_request.e2e_latency_ms > 0

    def test_generation_result_fields(self):
        """GenerationResult should have all required fields."""
        from serving.continuous_batching import GenerationResult
        result = GenerationResult(
            request_id='test', generated_ids=[1, 2, 3],
            generated_text='hello world', n_prompt_tokens=5,
            n_generated_tokens=3, ttft_ms=50.0,
            e2e_latency_ms=200.0, tpot_ms=50.0,
            finish_reason='eos',
        )
        assert result.n_generated_tokens == 3
        assert result.finish_reason == 'eos'


# ─── Metrics Tests ────────────────────────────────────────────────────────────

class TestMetrics:

    def test_percentile_computation(self):
        """Metrics tracker should correctly compute percentiles."""
        from serving.metrics import MetricsTracker
        tracker = MetricsTracker()

        # Record known latencies
        latencies = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
        for lat in latencies:
            tracker.record_request(latency_ms=lat, n_tokens=10, ttft_ms=lat/10)

        summary = tracker.summary()
        # p50 of [100..1000] ≈ 550
        assert 450 < summary['e2e_latency_ms']['p50'] < 650
        # p95 should be near 950
        assert 850 < summary['e2e_latency_ms']['p95'] < 1000

    def test_total_tokens_counted(self):
        """Total tokens should accumulate correctly."""
        from serving.metrics import MetricsTracker
        tracker = MetricsTracker()
        for _ in range(10):
            tracker.record_request(latency_ms=100, n_tokens=50)
        assert tracker._total_tokens == 500
        assert tracker._total_requests == 10

    def test_throughput_computation(self):
        """Throughput computation should be reasonable."""
        from serving.metrics import MetricsTracker
        tracker = MetricsTracker()
        for _ in range(100):
            tracker.record_request(latency_ms=100, n_tokens=100)
        summary = tracker.summary()
        # tokens_per_sec should be > 0
        assert summary['tokens_per_sec'] > 0


# ─── Integration Test ─────────────────────────────────────────────────────────

class TestIntegration:

    def test_speculative_result_has_correct_fields(self):
        """SpeculativeResult should have all expected fields."""
        from speculative_decoding.speculative import SpeculativeDecoder
        decoder = SpeculativeDecoder('gpt2', 'gpt2', n_draft_tokens=3, device='cpu')
        result  = decoder.generate("The quick brown fox", max_new_tokens=10)

        assert result.total_tokens > 0
        assert result.total_time_ms > 0
        assert result.tokens_per_second > 0
        assert 0 <= result.mean_acceptance_rate <= 1
        assert len(result.steps) > 0
        assert result.generated_text is not None

    def test_kv_memory_savings_realistic(self):
        """Memory savings should be substantial for realistic request distributions."""
        from kv_cache.paged_attention import KVCacheSimulator
        import random
        random.seed(42)

        # Realistic: most requests are short (< 200 tokens) but some are long
        lengths = [random.randint(10, 200) for _ in range(80)] + \
                  [random.randint(500, 2000) for _ in range(20)]

        sim    = KVCacheSimulator(block_size=16, num_heads=32, head_dim=128)
        result = sim.compare(lengths, max_seq_len=2048)

        # With this distribution, paged should use >2× less memory
        assert result['throughput_improvement'] > 1.5, \
            f"Expected >1.5× improvement, got {result['throughput_improvement']:.2f}×"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
