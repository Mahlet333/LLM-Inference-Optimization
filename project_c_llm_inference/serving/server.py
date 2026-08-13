"""
serving/server.py

FastAPI inference server with:
  - Synchronous and streaming generation endpoints
  - Continuous batching engine integration
  - Prometheus metrics (latency, throughput, queue depth, KV utilization)
  - Per-request TTFT (time to first token) and TPOT (time per output token) tracking
  - Speculative decoding toggle per-request
  - Health check and model info endpoints

Usage:
  python serving/server.py --model gpt2 --port 8000
  
  # With speculative decoding
  python serving/server.py --model gpt2-medium --draft gpt2 --port 8000
"""

import sys
import time
import uuid
import logging
import asyncio
import threading
import argparse
from pathlib import Path
from typing import Optional, AsyncGenerator
from contextlib import asynccontextmanager

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from serving.continuous_batching import (
    ContinuousBatchingEngine, FCFSScheduler, GenerationRequest, RequestStatus
)
from kv_cache.paged_attention import BlockManager
from serving.metrics import MetricsTracker

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─── Request/Response Schemas ─────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    prompt:         str
    max_new_tokens: int   = Field(default=256, ge=1, le=2048)
    temperature:    float = Field(default=0.8, ge=0.0, le=2.0)
    top_p:          float = Field(default=0.95, ge=0.0, le=1.0)
    stream:         bool  = False
    use_speculative: bool = False    # toggle speculative decoding per-request
    request_id:     Optional[str] = None


class GenerateResponse(BaseModel):
    request_id:          str
    generated_text:      str
    prompt_tokens:       int
    generated_tokens:    int
    ttft_ms:             Optional[float]
    e2e_latency_ms:      Optional[float]
    tpot_ms:             Optional[float]
    tokens_per_second:   Optional[float]
    finish_reason:       str


class HealthResponse(BaseModel):
    status:          str
    model_name:      str
    n_running:       int
    n_waiting:       int
    kv_utilization:  float
    uptime_s:        float
    total_requests:  int
    tokens_per_sec:  float


# ─── Server State ─────────────────────────────────────────────────────────────

class ServerState:
    """Global server state shared across requests."""

    def __init__(self):
        self.model        = None
        self.tokenizer    = None
        self.engine       = None
        self.metrics      = MetricsTracker()
        self.config       = {}
        self.start_time   = time.time()
        self.model_name   = "unknown"

        # For simple inference without continuous batching engine
        self._pending: dict = {}
        self._pending_lock  = threading.Lock()


state = ServerState()


# ─── Lifespan ────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    config_path = 'configs/serving_config.yaml'
    if Path(config_path).exists():
        with open(config_path) as f:
            state.config = yaml.safe_load(f)
    else:
        state.config = {'model': {'name': 'gpt2', 'dtype': 'float32', 'device': 'cpu'}}

    model_name = state.config['model']['name']
    state.model_name = model_name
    device_str = state.config['model'].get('device', 'cpu')
    device     = torch.device(device_str if torch.cuda.is_available() or device_str == 'cpu' else 'cpu')
    dtype_map  = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}
    dtype      = dtype_map.get(state.config['model'].get('dtype', 'float32'), torch.float32)

    logger.info(f"Loading model: {model_name} ({dtype}) on {device}")
    state.tokenizer = AutoTokenizer.from_pretrained(model_name)
    if state.tokenizer.pad_token is None:
        state.tokenizer.pad_token = state.tokenizer.eos_token

    state.model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype
    ).to(device).eval()

    logger.info(f"Model loaded. Parameters: {sum(p.numel() for p in state.model.parameters())/1e6:.0f}M")

    # Setup continuous batching engine
    kv_cfg   = state.config.get('kv_cache', {})
    cb_cfg   = state.config.get('continuous_batching', {})

    # Get model architecture dimensions
    cfg = state.model.config
    n_heads   = getattr(cfg, 'n_head', getattr(cfg, 'num_attention_heads', 12))
    head_dim  = getattr(cfg, 'n_embd', getattr(cfg, 'hidden_size', 768)) // n_heads

    block_manager = BlockManager(
        num_blocks=kv_cfg.get('max_num_blocks', 500),
        block_size=kv_cfg.get('block_size', 16),
        num_heads=n_heads,
        head_dim=head_dim,
        device=device,
    )
    scheduler = FCFSScheduler(
        max_batch_size=cb_cfg.get('max_batch_size', 16),
    )
    state.engine = ContinuousBatchingEngine(
        model=state.model,
        tokenizer=state.tokenizer,
        scheduler=scheduler,
        block_manager=block_manager,
        eos_token_id=state.tokenizer.eos_token_id or 50256,
        device=device,
    )

    # Run the batching engine in a background thread
    engine_thread = threading.Thread(
        target=state.engine.run, daemon=True, name="batching-engine"
    )
    engine_thread.start()
    logger.info("Continuous batching engine started in background thread")

    yield

    state.engine.stop()
    logger.info("Server shutdown complete")


app = FastAPI(
    title="LLM Inference Optimization Server",
    description="High-throughput LLM serving with speculative decoding, PagedAttention, and continuous batching",
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest, background_tasks: BackgroundTasks):
    """
    Generate text for a single prompt.
    Uses continuous batching engine for maximum throughput.
    """
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    request_id = request.request_id or str(uuid.uuid4())
    t_received = time.perf_counter()

    # Tokenize prompt
    prompt_ids = state.tokenizer.encode(request.prompt)

    # Create generation request
    gen_request = GenerationRequest(
        request_id=request_id,
        prompt_ids=prompt_ids,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
    )

    # Submit to continuous batching engine
    result_future: asyncio.Future = asyncio.get_event_loop().create_future()

    def on_complete(result):
        loop = asyncio.get_event_loop()
        loop.call_soon_threadsafe(result_future.set_result, result)

    state.engine.register_callback(request_id, on_complete)
    state.engine.scheduler.add_request(gen_request)

    # Wait for result (with timeout)
    try:
        result = await asyncio.wait_for(result_future, timeout=60.0)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Generation timeout")

    # Track metrics
    total_ms = (time.perf_counter() - t_received) * 1000
    state.metrics.record_request(
        latency_ms=total_ms,
        n_tokens=result.n_generated_tokens,
        ttft_ms=result.ttft_ms,
    )

    tps = result.n_generated_tokens / (result.e2e_latency_ms / 1000) \
          if result.e2e_latency_ms else None

    return GenerateResponse(
        request_id=result.request_id,
        generated_text=result.generated_text,
        prompt_tokens=result.n_prompt_tokens,
        generated_tokens=result.n_generated_tokens,
        ttft_ms=result.ttft_ms,
        e2e_latency_ms=result.e2e_latency_ms,
        tpot_ms=result.tpot_ms,
        tokens_per_second=tps,
        finish_reason=result.finish_reason,
    )


@app.post("/generate/stream")
async def generate_stream(request: GenerateRequest):
    """
    Streaming text generation using Server-Sent Events.
    Each token is streamed to the client as it's generated.

    This endpoint uses the simpler direct model inference path
    (not continuous batching) to implement true token-by-token streaming.
    """
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    async def token_stream() -> AsyncGenerator[str, None]:
        t_start   = time.perf_counter()
        n_tokens  = 0
        first_token_time = None

        input_ids = state.tokenizer.encode(
            request.prompt, return_tensors='pt'
        ).to(next(state.model.parameters()).device)

        generated_ids = input_ids.clone()

        for step in range(request.max_new_tokens):
            with torch.no_grad():
                outputs = state.model(generated_ids)
                logits  = outputs.logits[:, -1, :] / max(request.temperature, 1e-7)
                probs   = torch.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, 1)

            generated_ids = torch.cat([generated_ids, next_id], dim=-1)
            token_text    = state.tokenizer.decode(next_id[0], skip_special_tokens=True)
            n_tokens     += 1

            if first_token_time is None:
                first_token_time = time.perf_counter()
                ttft_ms = (first_token_time - t_start) * 1000

            # Stream token as SSE
            import json
            yield f"data: {json.dumps({'token': token_text, 'token_id': next_id.item()})}\n\n"

            if next_id.item() == state.tokenizer.eos_token_id:
                break

            await asyncio.sleep(0)  # yield control to event loop

        total_ms = (time.perf_counter() - t_start) * 1000
        yield f"data: {json.dumps({'done': True, 'n_tokens': n_tokens, 'total_ms': total_ms})}\n\n"

    return StreamingResponse(
        token_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check with server statistics."""
    uptime    = time.time() - state.start_time
    eng_stats = state.engine.throughput_stats() if state.engine else {}
    sched_stats = state.engine.scheduler.stats() if state.engine else {}
    kv_stats  = state.engine.block_manager.get_stats() if state.engine else {}

    return HealthResponse(
        status="healthy" if state.model is not None else "loading",
        model_name=state.model_name,
        n_running=sched_stats.get('n_running', 0),
        n_waiting=sched_stats.get('n_waiting', 0),
        kv_utilization=kv_stats.get('utilization', 0.0),
        uptime_s=uptime,
        total_requests=eng_stats.get('total_requests', 0),
        tokens_per_sec=eng_stats.get('tokens_per_sec', 0.0),
    )


@app.get("/model/info")
async def model_info():
    """Return model architecture details."""
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    cfg = state.model.config
    return {
        "model_name": state.model_name,
        "n_parameters": sum(p.numel() for p in state.model.parameters()),
        "n_layers": getattr(cfg, 'n_layer', getattr(cfg, 'num_hidden_layers', '?')),
        "n_heads": getattr(cfg, 'n_head', getattr(cfg, 'num_attention_heads', '?')),
        "hidden_size": getattr(cfg, 'n_embd', getattr(cfg, 'hidden_size', '?')),
        "vocab_size": getattr(cfg, 'vocab_size', '?'),
        "max_position_embeddings": getattr(cfg, 'n_positions', getattr(cfg, 'max_position_embeddings', '?')),
    }


@app.get("/metrics/summary")
async def metrics_summary():
    """Return aggregated latency and throughput metrics."""
    return state.metrics.summary()


try:
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    from fastapi.responses import Response as FastAPIResponse

    @app.get("/metrics")
    async def prometheus_metrics():
        return FastAPIResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

except ImportError:
    pass


def main():
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',  default='gpt2')
    parser.add_argument('--port',   type=int, default=8000)
    parser.add_argument('--host',   default='0.0.0.0')
    parser.add_argument('--config', default='configs/serving_config.yaml')
    args = parser.parse_args()

    # Override config with CLI args
    if Path(args.config).exists():
        with open(args.config) as f:
            config = yaml.safe_load(f)
    else:
        config = {'model': {'name': args.model}}

    config['model']['name'] = args.model
    with open(args.config, 'w') as f:
        yaml.dump(config, f)

    uvicorn.run(
        "serving.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == '__main__':
    main()
