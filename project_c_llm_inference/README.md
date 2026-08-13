# Project C: LLM Inference Optimization System

Production-grade LLM serving infrastructure implementing the core techniques
that make large-scale LLM deployment economically viable.

## What This Implements

```
┌─────────────────────────────────────────────────────────────────────┐
│                    INFERENCE OPTIMIZATION STACK                      │
│                                                                      │
│  ┌─────────────────────┐  ┌──────────────────────────────────────┐  │
│  │ SPECULATIVE DECODING │  │         KV CACHE MANAGEMENT          │  │
│  │                      │  │                                      │  │
│  │  Small draft model   │  │  PagedAttention: non-contiguous      │  │
│  │  proposes k tokens   │  │  KV blocks → eliminates memory       │  │
│  │  Large verifier      │  │  fragmentation, 2× throughput        │  │
│  │  accepts/rejects     │  │                                      │  │
│  │  in ONE forward pass │  │  KV quantization: INT8 KV cache      │  │
│  │  → 2-3× speedup      │  │  → 50% memory reduction              │  │
│  └─────────────────────┘  └──────────────────────────────────────┘  │
│                                                                      │
│  ┌─────────────────────┐  ┌──────────────────────────────────────┐  │
│  │   QUANTIZATION       │  │       CONTINUOUS BATCHING            │  │
│  │                      │  │                                      │  │
│  │  GPTQ: post-training │  │  Requests join/leave mid-batch       │  │
│  │  4-bit weight quant  │  │  → no padding waste                  │  │
│  │  Activation-aware    │  │  → 3-5× throughput vs static batch   │  │
│  │  → 4× memory saving  │  │                                      │  │
│  │  → 2× throughput     │  │  Per-request latency tracking:       │  │
│  │                      │  │  TTFT, TPOT, E2E latency            │  │
│  └─────────────────────┘  └──────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────▼──────────────┐
                    │    FastAPI Serving Layer       │
                    │  /generate, /generate/stream  │
                    │  /metrics (Prometheus)         │
                    │  continuous batching engine    │
                    └──────────────────────────────┘
```

## Why These Techniques Matter

| Problem | Technique | Gain |
|---|---|---|
| Autoregressive decoding is sequential (slow) | Speculative decoding | 2-3× throughput |
| Model weights don't fit in GPU memory | GPTQ 4-bit quantization | 4× memory reduction |
| KV cache grows unboundedly with sequence length | PagedAttention | 2× throughput, no OOM |
| GPU idle while waiting for new requests | Continuous batching | 3-5× throughput |

## What Companies Look For

This implements what **vLLM**, **TGI (HuggingFace)**, **TensorRT-LLM**,
and **DeepSpeed-FastGen** do internally. Understanding these systems from
first principles is what separates ML infrastructure engineers at
NVIDIA, Google, Meta, Anthropic, and Microsoft from ML practitioners.

## Quick Start

```bash
pip install -r requirements.txt

# Run full benchmark (compares all optimization techniques)
python scripts/run_benchmarks.py --model gpt2 --output benchmarks/results/

# Start optimized serving API
python serving/server.py --model gpt2 --port 8000

# Run speculative decoding demo
python speculative_decoding/demo.py --draft gpt2 --target gpt2-medium

# Run quantization pipeline
python quantization/quantize.py --model gpt2-medium --bits 4

# Run tests
pytest tests/ -v
```

## Project Structure

```
project_c_llm_inference/
├── speculative_decoding/
│   ├── speculative.py         # Core speculative decoding algorithm
│   └── demo.py                # Interactive demo + acceptance rate analysis
├── quantization/
│   ├── gptq.py                # GPTQ 4-bit quantization from scratch
│   └── quantize.py            # Quantization pipeline script
├── kv_cache/
│   ├── paged_attention.py     # PagedAttention KV cache manager
│   └── kv_quantization.py     # INT8 KV cache quantization
├── serving/
│   ├── continuous_batching.py # Continuous batching scheduler
│   ├── server.py              # FastAPI serving layer
│   └── metrics.py             # Prometheus metrics + latency tracking
├── benchmarks/
│   ├── benchmark_suite.py     # Full benchmark harness
│   └── profiler.py            # Per-kernel GPU profiling
├── configs/
│   └── serving_config.yaml    # Server configuration
├── utils/
│   └── common.py              # Shared utilities
├── tests/
│   └── test_inference.py      # Test suite
└── scripts/
    └── run_benchmarks.py      # Master benchmark script
```
