"""
scripts/run_benchmarks.py

Master script: runs all benchmarks and produces final report.
"""

import sys
import argparse
import logging
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    parser = argparse.ArgumentParser(description='Run LLM inference benchmarks')
    parser.add_argument('--model',      default='gpt2',
                        help='Model to benchmark (e.g. gpt2, gpt2-medium, facebook/opt-125m)')
    parser.add_argument('--draft',      default=None,
                        help='Draft model for speculative decoding (smaller than --model)')
    parser.add_argument('--n_prompts',  type=int, default=10)
    parser.add_argument('--max_tokens', type=int, default=50)
    parser.add_argument('--output',     default='benchmarks/results/')
    parser.add_argument('--device',     default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    from benchmarks.benchmark_suite import (
        TEST_PROMPTS,
        benchmark_autoregressive,
        benchmark_speculative,
        benchmark_kv_cache_memory,
        benchmark_batch_strategies,
        print_full_report,
        generate_plots,
    )

    import random, json
    random.seed(42)

    prompts = TEST_PROMPTS[:args.n_prompts]

    # 1. Autoregressive baseline
    auto = benchmark_autoregressive(args.model, prompts, args.max_tokens, args.device)

    # 2. Speculative decoding (if draft model specified)
    spec = None
    if args.draft:
        spec = benchmark_speculative(
            args.draft, args.model, prompts, args.max_tokens, device=args.device
        )

    # 3. KV cache memory
    lengths = [random.randint(20, 800) for _ in range(100)]
    kv = benchmark_kv_cache_memory(lengths)

    # 4. Batching
    batch = benchmark_batch_strategies(args.model, prompts[:8], args.max_tokens, args.device)

    # Report + plots
    print_full_report(auto, spec, kv, batch)
    generate_plots(auto, spec, kv, output_path=f'{args.output}/benchmark_plots.png')

    logger.info(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
