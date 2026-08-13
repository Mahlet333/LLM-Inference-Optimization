"""
serving/metrics.py

Latency tracking and Prometheus metrics for the LLM inference server.

Tracks the key LLM serving metrics:
  TTFT  — Time to First Token:  how long before the user sees ANY output
  TPOT  — Time Per Output Token: average generation speed (the "streaming" speed)
  E2E   — End-to-end latency:    total request time
  TPS   — Tokens per second:     throughput metric
  RPS   — Requests per second:   request-level throughput

These are the industry-standard metrics for evaluating LLM serving systems.
Companies like Anyscale, Together AI, and Fireworks publish these benchmarks.

Why separate TTFT from TPOT?
  They have different UX implications:
  - TTFT is the "perceived responsiveness" — how long user waits to see ANYTHING
  - TPOT is the "perceived generation speed" — how fast text appears after first token
  
  A system with 2s TTFT but 50ms TPOT feels fast (streaming is smooth).
  A system with 50ms TTFT but 200ms TPOT feels slow (the tokens trickle out).
  
  Optimizing for streaming UX: prioritize TTFT (speculative decoding helps).
  Optimizing for batch throughput: prioritize tokens/sec (continuous batching helps).
"""

import time
import logging
import collections
from typing import List, Optional, Dict
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

# Try to import Prometheus client
try:
    from prometheus_client import Counter, Histogram, Gauge, Summary

    REQUEST_COUNT = Counter(
        'llm_requests_total', 'Total inference requests', ['status']
    )
    REQUEST_LATENCY = Histogram(
        'llm_request_latency_ms', 'Request latency in milliseconds',
        buckets=[50, 100, 250, 500, 1000, 2000, 5000, 10000]
    )
    TTFT_HISTOGRAM = Histogram(
        'llm_ttft_ms', 'Time to first token in milliseconds',
        buckets=[10, 25, 50, 100, 250, 500, 1000, 2500]
    )
    TPOT_HISTOGRAM = Histogram(
        'llm_tpot_ms', 'Time per output token in milliseconds',
        buckets=[1, 5, 10, 25, 50, 100, 250]
    )
    TOKENS_GENERATED = Counter(
        'llm_tokens_generated_total', 'Total tokens generated'
    )
    BATCH_SIZE_GAUGE = Gauge(
        'llm_active_batch_size', 'Current number of active requests'
    )
    QUEUE_DEPTH_GAUGE = Gauge(
        'llm_queue_depth', 'Number of waiting requests'
    )
    KV_UTILIZATION_GAUGE = Gauge(
        'llm_kv_cache_utilization', 'KV cache utilization [0-1]'
    )
    TOKENS_PER_SEC_GAUGE = Gauge(
        'llm_tokens_per_second', 'Token generation throughput'
    )
    PROMETHEUS_AVAILABLE = True

except ImportError:
    PROMETHEUS_AVAILABLE = False
    logger.warning("prometheus_client not installed. Metrics will be tracked in-memory only.")


@dataclass
class RequestMetrics:
    """Metrics for a single request."""
    request_id:    str
    prompt_tokens: int
    output_tokens: int
    ttft_ms:       Optional[float]
    e2e_latency_ms: float
    tpot_ms:       Optional[float]
    tokens_per_sec: Optional[float]
    timestamp:     float = field(default_factory=time.time)


class MetricsTracker:
    """
    Tracks serving metrics with rolling windows and percentile computation.

    Uses a deque with maxlen for efficient rolling window statistics.
    Computes p50/p95/p99 latencies — the standard reporting format
    for LLM serving benchmarks.
    """

    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        # Rolling windows
        self._latencies_ms:  collections.deque = collections.deque(maxlen=window_size)
        self._ttft_ms:       collections.deque = collections.deque(maxlen=window_size)
        self._tpot_ms:       collections.deque = collections.deque(maxlen=window_size)
        self._tokens_per_sec: collections.deque = collections.deque(maxlen=window_size)
        self._output_tokens: collections.deque = collections.deque(maxlen=window_size)

        # Cumulative counters
        self._total_requests  = 0
        self._total_tokens    = 0
        self._start_time      = time.time()

    def record_request(
        self,
        latency_ms:    float,
        n_tokens:      int,
        ttft_ms:       Optional[float] = None,
        tpot_ms:       Optional[float] = None,
        tokens_per_sec: Optional[float] = None,
        status:        str = "success",
    ):
        """Record metrics for a completed request."""
        self._latencies_ms.append(latency_ms)
        self._output_tokens.append(n_tokens)
        self._total_requests += 1
        self._total_tokens   += n_tokens

        if ttft_ms is not None:
            self._ttft_ms.append(ttft_ms)
        if tpot_ms is not None:
            self._tpot_ms.append(tpot_ms)
        if tokens_per_sec is not None:
            self._tokens_per_sec.append(tokens_per_sec)

        # Update Prometheus metrics
        if PROMETHEUS_AVAILABLE:
            REQUEST_COUNT.labels(status=status).inc()
            REQUEST_LATENCY.observe(latency_ms)
            TOKENS_GENERATED.inc(n_tokens)
            if ttft_ms is not None:
                TTFT_HISTOGRAM.observe(ttft_ms)
            if tpot_ms is not None:
                TPOT_HISTOGRAM.observe(tpot_ms)

    def update_server_stats(
        self,
        batch_size:      int,
        queue_depth:     int,
        kv_utilization:  float,
        tokens_per_sec:  float,
    ):
        """Update live server gauges (called each iteration)."""
        if PROMETHEUS_AVAILABLE:
            BATCH_SIZE_GAUGE.set(batch_size)
            QUEUE_DEPTH_GAUGE.set(queue_depth)
            KV_UTILIZATION_GAUGE.set(kv_utilization)
            TOKENS_PER_SEC_GAUGE.set(tokens_per_sec)

    def _percentiles(self, data: collections.deque, pcts: List[float]) -> Dict[str, float]:
        """Compute percentiles from a deque."""
        if not data:
            return {f'p{int(p)}': 0.0 for p in pcts}
        arr = np.array(list(data))
        return {f'p{int(p)}': float(np.percentile(arr, p)) for p in pcts}

    def summary(self) -> dict:
        """Return comprehensive metrics summary."""
        elapsed = time.time() - self._start_time
        pcts    = [50, 95, 99]

        return {
            # Throughput
            'total_requests':    self._total_requests,
            'total_tokens':      self._total_tokens,
            'elapsed_s':         elapsed,
            'requests_per_sec':  self._total_requests / max(elapsed, 1),
            'tokens_per_sec':    self._total_tokens / max(elapsed, 1),

            # Latency (rolling window)
            'e2e_latency_ms':    self._percentiles(self._latencies_ms, pcts),
            'ttft_ms':           self._percentiles(self._ttft_ms, pcts),
            'tpot_ms':           self._percentiles(self._tpot_ms, pcts),
            'tokens_per_second': self._percentiles(self._tokens_per_sec, pcts),

            # Window info
            'window_size':       self.window_size,
            'window_n_requests': len(self._latencies_ms),
        }

    def print_report(self):
        """Pretty-print a metrics report to console."""
        s = self.summary()
        print("\n" + "=" * 60)
        print("  LLM SERVING METRICS REPORT")
        print("=" * 60)
        print(f"  Total requests:  {s['total_requests']:,}")
        print(f"  Total tokens:    {s['total_tokens']:,}")
        print(f"  Throughput:      {s['requests_per_sec']:.1f} req/s  |  {s['tokens_per_sec']:.0f} tok/s")
        print()
        print(f"  {'Metric':<25} {'p50':>8} {'p95':>8} {'p99':>8}")
        print("  " + "-" * 51)
        for metric_name, metric_key in [
            ('E2E Latency (ms)',    'e2e_latency_ms'),
            ('TTFT (ms)',           'ttft_ms'),
            ('TPOT (ms)',           'tpot_ms'),
            ('Tokens/sec',         'tokens_per_second'),
        ]:
            d = s[metric_key]
            print(f"  {metric_name:<25} {d.get('p50',0):>8.1f} {d.get('p95',0):>8.1f} {d.get('p99',0):>8.1f}")
        print("=" * 60 + "\n")
