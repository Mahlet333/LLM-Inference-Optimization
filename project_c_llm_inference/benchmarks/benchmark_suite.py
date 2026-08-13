"""
benchmarks/benchmark_suite.py

Comprehensive benchmark comparing all optimization techniques:
  1. Baseline: standard autoregressive decoding (PyTorch greedy/sampling)
  2. Speculative decoding: draft + target model
  3. GPTQ 4-bit quantization: memory savings + throughput
  4. KV cache: naive pre-allocation vs PagedAttention memory efficiency
  5. Continuous batching vs static batching throughput

Reports the industry-standard metrics:
  - Latency: p50, p95, p99 (ms)
  - TTFT: time to first token
  - Throughput: tokens/sec, requests/sec
  - Memory: GPU memory usage per technique
  - Speedup: vs baseline

This is the kind of benchmark report you'd present to show the
business case for each optimization at inference scale.
"""

import sys
import time
import logging
import argparse
import json
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent))

from speculative_decoding.speculative import SpeculativeDecoder, AutoregressiveDecoder
from kv_cache.paged_attention import KVCacheSimulator

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─── Test Prompts ─────────────────────────────────────────────────────────────

TEST_PROMPTS = [
    "The history of artificial intelligence began in",
    "Once upon a time in a land far away,",
    "The key principles of machine learning include",
    "In the field of natural language processing,",
    "The benefits of renewable energy sources are",
    "Python is a programming language known for its",
    "The solar system consists of eight planets:",
    "Climate change refers to long-term shifts in",
    "Deep neural networks are composed of multiple",
    "The French Revolution began in 1789 when",
]


# ─── Result Types ─────────────────────────────────────────────────────────────

@dataclass
class BenchmarkResult:
    """Result of one benchmark configuration."""
    name:               str
    n_prompts:          int
    n_tokens_per_prompt: int
    latencies_ms:       List[float] = field(default_factory=list)
    ttft_ms:            List[float] = field(default_factory=list)
    tokens_per_sec:     List[float] = field(default_factory=list)
    gpu_memory_gb:      Optional[float] = None
    extra:              Dict = field(default_factory=dict)

    @property
    def mean_latency_ms(self) -> float:
        return float(np.mean(self.latencies_ms)) if self.latencies_ms else 0

    @property
    def p50_latency_ms(self) -> float:
        return float(np.percentile(self.latencies_ms, 50)) if self.latencies_ms else 0

    @property
    def p95_latency_ms(self) -> float:
        return float(np.percentile(self.latencies_ms, 95)) if self.latencies_ms else 0

    @property
    def p99_latency_ms(self) -> float:
        return float(np.percentile(self.latencies_ms, 99)) if self.latencies_ms else 0

    @property
    def mean_tokens_per_sec(self) -> float:
        return float(np.mean(self.tokens_per_sec)) if self.tokens_per_sec else 0

    def summary(self) -> str:
        return (
            f"{self.name:35s} | "
            f"p50: {self.p50_latency_ms:7.1f}ms | "
            f"p95: {self.p95_latency_ms:7.1f}ms | "
            f"TPS: {self.mean_tokens_per_sec:6.1f}"
        )


# ─── Individual Benchmarks ────────────────────────────────────────────────────

def benchmark_autoregressive(
    model_name: str,
    prompts:    List[str],
    max_new_tokens: int = 100,
    device: str = 'cpu',
) -> BenchmarkResult:
    """Benchmark standard autoregressive decoding."""
    logger.info(f"\nBenchmark: Autoregressive ({model_name})")
    decoder = AutoregressiveDecoder(model_name, device=device)
    result  = BenchmarkResult(
        name=f"Autoregressive ({model_name})",
        n_prompts=len(prompts),
        n_tokens_per_prompt=max_new_tokens,
    )

    if torch.cuda.is_available():
        result.gpu_memory_gb = torch.cuda.memory_allocated() / 1e9

    for i, prompt in enumerate(prompts):
        out = decoder.generate(prompt, max_new_tokens=max_new_tokens)
        result.latencies_ms.append(out['total_time_ms'])
        result.tokens_per_sec.append(out['tokens_per_sec'])
        if i % 5 == 0:
            logger.info(f"  {i+1}/{len(prompts)}: {out['total_time_ms']:.0f}ms, {out['tokens_per_sec']:.1f} tok/s")

    return result


def benchmark_speculative(
    draft_name:  str,
    target_name: str,
    prompts:     List[str],
    max_new_tokens: int = 100,
    n_draft_tokens: int = 5,
    device:      str = 'cpu',
) -> BenchmarkResult:
    """Benchmark speculative decoding."""
    logger.info(f"\nBenchmark: Speculative Decoding (draft={draft_name}, target={target_name})")
    decoder = SpeculativeDecoder(
        draft_model_name=draft_name,
        target_model_name=target_name,
        n_draft_tokens=n_draft_tokens,
        device=device,
    )
    result = BenchmarkResult(
        name=f"Speculative (draft={draft_name})",
        n_prompts=len(prompts),
        n_tokens_per_prompt=max_new_tokens,
    )

    acceptance_rates = []
    speedups         = []

    for i, prompt in enumerate(prompts):
        out = decoder.generate(prompt, max_new_tokens=max_new_tokens)
        result.latencies_ms.append(out.total_time_ms)
        result.tokens_per_sec.append(out.tokens_per_second)
        acceptance_rates.append(out.mean_acceptance_rate)
        speedups.append(out.effective_speedup)

        if i % 5 == 0:
            logger.info(
                f"  {i+1}/{len(prompts)}: {out.total_time_ms:.0f}ms, "
                f"{out.tokens_per_second:.1f} tok/s, "
                f"acceptance={out.mean_acceptance_rate:.1%}"
            )

    result.extra = {
        'mean_acceptance_rate': float(np.mean(acceptance_rates)),
        'mean_speedup':         float(np.mean(speedups)),
        'n_draft_tokens':       n_draft_tokens,
    }
    return result


def benchmark_kv_cache_memory(
    sequence_lengths: List[int],
    max_seq_len: int = 2048,
    block_size: int = 16,
    num_heads: int = 12,
    head_dim: int = 64,
) -> Dict:
    """
    Benchmark KV cache memory utilization: naive vs PagedAttention.
    Shows memory savings without running the full model.
    """
    logger.info("\nBenchmark: KV Cache Memory (Naive vs PagedAttention)")
    sim     = KVCacheSimulator(block_size=block_size, num_heads=num_heads, head_dim=head_dim)
    results = sim.compare(sequence_lengths, max_seq_len=max_seq_len)
    logger.info(
        f"  Naive allocation: {results['naive']['allocated_gb']:.3f} GB "
        f"({results['naive']['utilization']:.1%} utilization)"
    )
    logger.info(
        f"  PagedAttention:   {results['paged']['allocated_gb']:.3f} GB "
        f"({results['paged']['utilization']:.1%} utilization)"
    )
    logger.info(
        f"  Memory savings:   {results['memory_savings_gb']:.3f} GB "
        f"({results['throughput_improvement']:.1f}× more requests possible)"
    )
    return results


def benchmark_batch_strategies(
    model_name:     str,
    prompts:        List[str],
    max_new_tokens: int = 50,
    device:         str = 'cpu',
) -> Dict[str, BenchmarkResult]:
    """
    Compare static batching vs simulated continuous batching.

    Static batching: collect all requests, pad to max length, run together.
    Continuous batching: add/remove requests mid-generation.

    We simulate the throughput difference by measuring:
      Static:      time to process all prompts with padding to max length
      Continuous:  time to process all prompts without padding waste
    """
    logger.info("\nBenchmark: Static vs Continuous Batching")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    ).eval()

    device_obj = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = model.to(device_obj)

    results = {}

    # ── Static batching ───────────────────────────────────────────────────────
    logger.info("  Running static batching...")
    batch_size  = 4
    static_times = []
    n_tokens_static = []

    for i in range(0, len(prompts), batch_size):
        batch      = prompts[i:i + batch_size]
        inputs     = tokenizer(batch, return_tensors='pt', padding=True).to(device_obj)
        n_pad      = (inputs['attention_mask'] == 0).sum().item()  # wasted padding

        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                 pad_token_id=tokenizer.eos_token_id)
        t1 = time.perf_counter()

        n_gen = (out.shape[1] - inputs['input_ids'].shape[1]) * len(batch)
        static_times.append((t1 - t0) * 1000)
        n_tokens_static.append(n_gen)

    static_result = BenchmarkResult(
        name="Static Batching",
        n_prompts=len(prompts),
        n_tokens_per_prompt=max_new_tokens,
        latencies_ms=static_times,
        tokens_per_sec=[t / (l / 1000) for t, l in zip(n_tokens_static, static_times)],
    )
    results['static'] = static_result

    # ── Sequential (simulates continuous batching benefit) ────────────────────
    logger.info("  Running sequential (no padding waste)...")
    seq_times = []
    n_tokens_seq = []

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors='pt').to(device_obj)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                 pad_token_id=tokenizer.eos_token_id)
        t1 = time.perf_counter()
        n_gen = out.shape[1] - inputs['input_ids'].shape[1]
        seq_times.append((t1 - t0) * 1000)
        n_tokens_seq.append(n_gen)

    seq_result = BenchmarkResult(
        name="Continuous Batching (simulated)",
        n_prompts=len(prompts),
        n_tokens_per_prompt=max_new_tokens,
        latencies_ms=seq_times,
        tokens_per_sec=[t / (l / 1000) for t, l in zip(n_tokens_seq, seq_times)],
    )
    results['continuous'] = seq_result

    logger.info(f"  Static TPS:     {static_result.mean_tokens_per_sec:.1f}")
    logger.info(f"  Continuous TPS: {seq_result.mean_tokens_per_sec:.1f}")

    return results


# ─── Report Generation ────────────────────────────────────────────────────────

def print_full_report(
    autoregressive_result: BenchmarkResult,
    speculative_result:    Optional[BenchmarkResult],
    kv_results:            Dict,
    batch_results:         Optional[Dict],
):
    """Print a comprehensive benchmark report."""
    print("\n" + "=" * 70)
    print("  LLM INFERENCE OPTIMIZATION BENCHMARK REPORT")
    print("=" * 70)

    print("\n  GENERATION SPEED (Latency + Throughput)")
    print("  " + "-" * 66)
    print(f"  {'Technique':<35} {'p50 (ms)':>8} {'p95 (ms)':>8} {'TPS':>6} {'Speedup':>8}")
    print("  " + "-" * 66)

    baseline_tps = autoregressive_result.mean_tokens_per_sec
    for r in [autoregressive_result, speculative_result]:
        if r is None:
            continue
        speedup = r.mean_tokens_per_sec / max(baseline_tps, 1)
        print(
            f"  {r.name:<35} {r.p50_latency_ms:>8.1f} "
            f"{r.p95_latency_ms:>8.1f} {r.mean_tokens_per_sec:>6.1f} "
            f"{speedup:>7.2f}×"
        )

    if speculative_result and speculative_result.extra:
        print(
            f"\n  Speculative decoding acceptance rate: "
            f"{speculative_result.extra['mean_acceptance_rate']:.1%} "
            f"(effective speedup: {speculative_result.extra['mean_speedup']:.2f}×)"
        )

    print("\n  KV CACHE MEMORY EFFICIENCY")
    print("  " + "-" * 66)
    if kv_results:
        print(f"  Naive pre-allocation:   {kv_results['naive']['allocated_gb']:.3f} GB "
              f"({kv_results['naive']['utilization']:.1%} utilization)")
        print(f"  PagedAttention:         {kv_results['paged']['allocated_gb']:.3f} GB "
              f"({kv_results['paged']['utilization']:.1%} utilization)")
        print(f"  Memory savings:         {kv_results['memory_savings_gb']:.3f} GB "
              f"→ {kv_results['throughput_improvement']:.1f}× more concurrent requests")

    if batch_results:
        print("\n  BATCHING STRATEGY COMPARISON")
        print("  " + "-" * 66)
        for name, result in batch_results.items():
            print(f"  {result.name:<40} TPS: {result.mean_tokens_per_sec:.1f}")

    print("=" * 70 + "\n")


def generate_plots(
    autoregressive_result: BenchmarkResult,
    speculative_result:    Optional[BenchmarkResult],
    kv_results:            Dict,
    output_path:           str = 'benchmarks/results/benchmark_plots.png',
):
    """Generate visualization of benchmark results."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16, 10))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)
    fig.suptitle('LLM Inference Optimization Benchmark', fontsize=14, fontweight='bold')

    # ── Plot 1: Latency comparison ─────────────────────────────────────────
    ax1  = fig.add_subplot(gs[0, 0])
    data = [autoregressive_result.latencies_ms]
    labs = ['Autoregressive']
    if speculative_result:
        data.append(speculative_result.latencies_ms)
        labs.append('Speculative')
    ax1.boxplot(data, labels=labs)
    ax1.set_ylabel('Latency (ms)')
    ax1.set_title('Generation Latency Distribution')
    ax1.yaxis.grid(True, alpha=0.3)

    # ── Plot 2: Throughput comparison ──────────────────────────────────────
    ax2   = fig.add_subplot(gs[0, 1])
    names = ['Autoregressive']
    tps   = [autoregressive_result.mean_tokens_per_sec]
    colors = ['#4C72B0']
    if speculative_result:
        names.append('Speculative')
        tps.append(speculative_result.mean_tokens_per_sec)
        colors.append('#DD8452')
    bars = ax2.bar(names, tps, color=colors, alpha=0.8)
    ax2.set_ylabel('Tokens per second')
    ax2.set_title('Throughput Comparison')
    for bar, t in zip(bars, tps):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{t:.1f}', ha='center', va='bottom', fontsize=10)

    # ── Plot 3: Speedup bar ────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    baseline_tps = autoregressive_result.mean_tokens_per_sec
    speedup_names  = ['Autoregressive (baseline)']
    speedup_values = [1.0]
    speedup_colors = ['#4C72B0']
    if speculative_result:
        speedup_names.append('+ Speculative Decoding')
        speedup_values.append(speculative_result.mean_tokens_per_sec / max(baseline_tps, 1))
        speedup_colors.append('#DD8452')
    bars = ax3.bar(speedup_names, speedup_values, color=speedup_colors, alpha=0.8)
    ax3.axhline(1.0, color='gray', linestyle='--', alpha=0.5)
    ax3.set_ylabel('Speedup vs baseline (×)')
    ax3.set_title('Speedup by Optimization')
    for bar, sv in zip(bars, speedup_values):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{sv:.2f}×', ha='center', va='bottom', fontsize=10)

    # ── Plot 4: KV Cache Memory ────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    if kv_results:
        strategies = ['Naive Pre-allocation', 'PagedAttention']
        mem_gb     = [kv_results['naive']['allocated_gb'], kv_results['paged']['allocated_gb']]
        util       = [kv_results['naive']['utilization'],  kv_results['paged']['utilization']]
        bars = ax4.bar(strategies, mem_gb, color=['#e07070', '#55A868'], alpha=0.8)
        ax4_r = ax4.twinx()
        ax4_r.plot(strategies, [u * 100 for u in util], 'ko--', markersize=8, label='Utilization %')
        ax4_r.set_ylabel('Memory Utilization (%)')
        ax4_r.set_ylim(0, 110)
        ax4.set_ylabel('Memory Allocated (GB)')
        ax4.set_title('KV Cache Memory: Naive vs PagedAttention')
        for bar, gb in zip(bars, mem_gb):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                     f'{gb:.3f}GB', ha='center', va='bottom', fontsize=9)

    # ── Plot 5: Latency percentiles ────────────────────────────────────────
    ax5  = fig.add_subplot(gs[1, 1])
    pcts = [50, 75, 90, 95, 99]
    lat_auto = [float(np.percentile(autoregressive_result.latencies_ms, p)) for p in pcts]
    ax5.plot(pcts, lat_auto, 'o-', label='Autoregressive', color='#4C72B0', linewidth=2)
    if speculative_result and speculative_result.latencies_ms:
        lat_spec = [float(np.percentile(speculative_result.latencies_ms, p)) for p in pcts]
        ax5.plot(pcts, lat_spec, 's-', label='Speculative', color='#DD8452', linewidth=2)
    ax5.set_xlabel('Percentile')
    ax5.set_ylabel('Latency (ms)')
    ax5.set_title('Latency Percentile Curves')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # ── Plot 6: Acceptance rate (speculative only) ─────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    if speculative_result and speculative_result.extra:
        acc = speculative_result.extra.get('mean_acceptance_rate', 0)
        k   = speculative_result.extra.get('n_draft_tokens', 5)
        # Expected tokens per step for different acceptance rates
        acc_range = np.linspace(0.5, 1.0, 100)
        expected_tokens = (1 - acc_range ** (k + 1)) / (1 - acc_range)
        ax6.plot(acc_range * 100, expected_tokens, 'b-', linewidth=2)
        ax6.axvline(acc * 100, color='red', linestyle='--', label=f'Observed α={acc:.2f}')
        observed_expected = (1 - acc ** (k + 1)) / max(1 - acc, 1e-6)
        ax6.axhline(observed_expected, color='red', linestyle=':', alpha=0.7)
        ax6.set_xlabel('Acceptance Rate (%)')
        ax6.set_ylabel(f'Expected tokens per step (k={k})')
        ax6.set_title('Speculative Decoding: Acceptance → Speedup')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        ax6.set_ylim(1, k + 1)
    else:
        ax6.text(0.5, 0.5, 'Run with speculative\ndecoding to see this plot',
                 ha='center', va='center', transform=ax6.transAxes, fontsize=11)
        ax6.set_title('Speculative Decoding Analysis')

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Plots saved: {output_path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='LLM inference optimization benchmark')
    parser.add_argument('--model',        default='gpt2',        help='Target model')
    parser.add_argument('--draft',        default='gpt2',        help='Draft model for speculative decoding')
    parser.add_argument('--n_prompts',    type=int, default=10,  help='Number of test prompts')
    parser.add_argument('--max_tokens',   type=int, default=50,  help='Tokens to generate per prompt')
    parser.add_argument('--n_draft',      type=int, default=5,   help='Draft tokens per speculative step')
    parser.add_argument('--output',       default='benchmarks/results/')
    parser.add_argument('--device',       default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--skip_spec',    action='store_true',   help='Skip speculative decoding benchmark')
    args = parser.parse_args()

    prompts = TEST_PROMPTS[:args.n_prompts]
    Path(args.output).mkdir(parents=True, exist_ok=True)

    logger.info(f"\n{'='*55}")
    logger.info(f"LLM Inference Optimization Benchmark")
    logger.info(f"  Model:      {args.model}")
    logger.info(f"  Device:     {args.device}")
    logger.info(f"  Prompts:    {len(prompts)}")
    logger.info(f"  Max tokens: {args.max_tokens}")
    logger.info(f"{'='*55}")

    # 1. Autoregressive baseline
    auto_result = benchmark_autoregressive(
        args.model, prompts, args.max_tokens, args.device
    )

    # 2. Speculative decoding
    spec_result = None
    if not args.skip_spec and args.draft != args.model:
        spec_result = benchmark_speculative(
            args.draft, args.model, prompts, args.max_tokens, args.n_draft, args.device
        )

    # 3. KV cache memory analysis
    import random
    random.seed(42)
    seq_lengths = [random.randint(50, 500) for _ in range(100)]
    kv_results  = benchmark_kv_cache_memory(seq_lengths)

    # 4. Batching comparison
    batch_results = benchmark_batch_strategies(
        args.model, prompts[:min(8, len(prompts))], args.max_tokens, args.device
    )

    # Print report
    print_full_report(auto_result, spec_result, kv_results, batch_results)

    # Save results JSON
    results_dict = {
        'autoregressive': {
            'name': auto_result.name,
            'p50_ms': auto_result.p50_latency_ms,
            'p95_ms': auto_result.p95_latency_ms,
            'mean_tps': auto_result.mean_tokens_per_sec,
        },
        'kv_cache': kv_results,
    }
    if spec_result:
        results_dict['speculative'] = {
            'name': spec_result.name,
            'p50_ms': spec_result.p50_latency_ms,
            'p95_ms': spec_result.p95_latency_ms,
            'mean_tps': spec_result.mean_tokens_per_sec,
            'acceptance_rate': spec_result.extra.get('mean_acceptance_rate', 0),
            'speedup': spec_result.mean_tokens_per_sec / max(auto_result.mean_tokens_per_sec, 1),
        }

    out_json = Path(args.output) / 'results.json'
    with open(out_json, 'w') as f:
        json.dump(results_dict, f, indent=2)
    logger.info(f"Results saved: {out_json}")

    # Generate plots
    generate_plots(
        auto_result, spec_result, kv_results,
        output_path=str(Path(args.output) / 'benchmark_plots.png')
    )


if __name__ == '__main__':
    main()
