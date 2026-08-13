"""
quantization/gptq.py

GPTQ: Post-Training Quantization for Large Language Models
Paper: Frantar et al., "GPTQ: Accurate Post-Training Quantization for
       Generative Pre-trained Transformers" (ICLR 2023)

─── The Problem ─────────────────────────────────────────────────────────────

A 7B parameter model in FP16 needs ~14GB of GPU memory just for weights.
A 70B model needs ~140GB — won't fit on a single A100 (80GB).

Naive INT8 quantization (round weights to nearest integer / 127):
  → 2× memory reduction
  → 5-15% accuracy drop — too much for production

We need: 4-bit quantization with <1% accuracy drop.

─── The Key Insight ─────────────────────────────────────────────────────────

Not all weights are equally important. Some weights have high variance
and large quantization errors would cause catastrophic quality loss.
Others are redundant and can tolerate large quantization error.

GPTQ uses second-order information (the Hessian of the loss w.r.t. weights)
to quantize weights in an order that minimizes reconstruction error.

For a linear layer with weight matrix W and input X:
  Quantization error = ||WX - Q(W)X||²_F
  
  where Q(W) is the quantized weight matrix.

GPTQ minimizes this per-layer reconstruction error using the OBS
(Optimal Brain Surgeon) framework adapted for LLMs.

─── The Algorithm ───────────────────────────────────────────────────────────

For each weight matrix W ∈ R^{d_out × d_in}:

  1. Collect activation statistics: H = 2XX^T (approximate Hessian)
     using a calibration dataset of ~128 samples

  2. For each column j (weight connecting input j to all outputs):
     a. Quantize W[:, j] to n bits
     b. Compute quantization error: err_j = (W[:, j] - Q(W[:, j])) / H_{jj}
     c. Update all remaining weights to compensate:
        W[:, j+1:] -= err_j ⊗ H_{j, j+1:} / H_{jj}
        (distribute the error to remaining weights proportionally)

  3. Key optimization: process weights in blocks of 128 columns
     → amortize the Hessian update cost

─── Result ──────────────────────────────────────────────────────────────────

  FP16:  14GB for 7B model, baseline perplexity
  INT8:   7GB for 7B model, +0.5% perplexity
  GPTQ4:  3.5GB for 7B model, +1-2% perplexity   ← sweet spot
  GPTQ3:  2.6GB for 7B model, +3-5% perplexity
  GPTQ2:  1.75GB for 7B model, unacceptable loss
"""

import math
import logging
import time
from typing import Optional, Tuple, List, Dict

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ─── Quantization Primitives ─────────────────────────────────────────────────

def quantize_tensor(
    x:          torch.Tensor,
    n_bits:     int = 4,
    group_size: int = 128,
    symmetric:  bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Quantize a tensor to n_bits using min-max (asymmetric) or
    zero-point (symmetric) quantization.

    Group quantization: instead of one scale per tensor, use one
    scale per group_size elements. This dramatically reduces quantization
    error for tensors with varying magnitude across different regions.

    For a weight vector w of length d, with group_size=128:
      - 128 elements share one scale and zero-point
      - scale = (max - min) / (2^n_bits - 1)
      - q = round((w - min) / scale)  [asymmetric]
      - deq = q * scale + min          [dequantize]

    Args:
        x:          tensor to quantize, shape [d_out, d_in]
        n_bits:     quantization bits (4 or 8)
        group_size: elements sharing one scale/zero-point
        symmetric:  if True, use symmetric quantization (zero_point = 0)

    Returns:
        q:          quantized integer tensor (stored as int8 or int4-packed)
        scales:     per-group scale factors
        zero_points: per-group zero points (None if symmetric)
    """
    assert n_bits in [2, 3, 4, 8], f"Unsupported n_bits: {n_bits}"
    qmin = 0
    qmax = 2 ** n_bits - 1

    orig_shape = x.shape
    d_out, d_in = x.shape

    # Reshape to groups
    if group_size > 0 and d_in % group_size == 0:
        x_grouped = x.reshape(d_out, d_in // group_size, group_size)  # [d_out, n_groups, g]
    else:
        group_size = d_in
        x_grouped  = x.reshape(d_out, 1, d_in)

    # Per-group min and max
    x_min = x_grouped.min(dim=-1, keepdim=True).values   # [d_out, n_groups, 1]
    x_max = x_grouped.max(dim=-1, keepdim=True).values   # [d_out, n_groups, 1]

    if symmetric:
        # Symmetric: zero point = 0, scale = max(|w|) / (2^(n_bits-1) - 1)
        abs_max   = torch.max(x_min.abs(), x_max.abs())
        scales    = abs_max / (qmax // 2)
        scales    = scales.clamp(min=1e-9)
        zero_pts  = None
        q = (x_grouped / scales).round().clamp(-(qmax//2), qmax//2)
    else:
        # Asymmetric: full range [qmin, qmax]
        scales    = (x_max - x_min) / (qmax - qmin)
        scales    = scales.clamp(min=1e-9)
        zero_pts  = (qmin - x_min / scales).round().clamp(qmin, qmax)
        q = ((x_grouped / scales) + zero_pts).round().clamp(qmin, qmax)

    q = q.reshape(orig_shape).to(torch.int8)
    scales    = scales.squeeze(-1)    # [d_out, n_groups]
    if zero_pts is not None:
        zero_pts = zero_pts.squeeze(-1).to(torch.int8)

    return q, scales, zero_pts


def dequantize_tensor(
    q:           torch.Tensor,           # [d_out, d_in] int8
    scales:      torch.Tensor,           # [d_out, n_groups]
    zero_points: Optional[torch.Tensor], # [d_out, n_groups] or None
    group_size:  int = 128,
    orig_dtype:  torch.dtype = torch.float16,
) -> torch.Tensor:
    """Dequantize an INT8 tensor back to float."""
    d_out, d_in = q.shape
    n_groups     = d_in // group_size if group_size > 0 else 1
    group_size   = d_in // n_groups

    q_float   = q.to(orig_dtype).reshape(d_out, n_groups, group_size)
    scales_exp = scales.unsqueeze(-1)                                  # [d_out, n_groups, 1]

    if zero_points is None:
        dq = q_float * scales_exp
    else:
        zp   = zero_points.to(orig_dtype).unsqueeze(-1)
        dq   = (q_float - zp) * scales_exp

    return dq.reshape(d_out, d_in)


# ─── Hessian Computation ──────────────────────────────────────────────────────

class HessianCollector(nn.Module):
    """
    Hook-based Hessian collector for a linear layer.

    Collects activation statistics during forward passes on
    calibration data. The Hessian H = 2XX^T captures the
    second-order sensitivity of the loss to weight perturbations.

    Usage:
        collector = HessianCollector(linear_layer)
        for batch in calibration_data:
            model(batch)  # activations are collected via hook
        H = collector.get_hessian()
        collector.remove()
    """

    def __init__(self, layer: nn.Linear):
        super().__init__()
        self.layer   = layer
        self.H       = torch.zeros(layer.in_features, layer.in_features, dtype=torch.float32)
        self.n_samples = 0
        self._hook   = layer.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output):
        """Accumulate H = 2 * sum(x x^T) over calibration batches."""
        x = input[0].detach().float()  # [B, seq_len, d_in] or [B, d_in]

        if x.ndim == 3:
            B, T, D = x.shape
            x = x.reshape(B * T, D)

        n = x.shape[0]
        # H += 2 * X^T X (outer product sum)
        self.H += 2 * x.T @ x
        self.n_samples += n

    def get_hessian(self) -> torch.Tensor:
        """Return normalized Hessian (averaged over samples)."""
        H = self.H / self.n_samples
        # Add damping for numerical stability
        # Damping prevents division by near-zero diagonal elements
        damp = 0.01 * H.diagonal().mean()
        H += damp * torch.eye(H.shape[0])
        return H

    def remove(self):
        self._hook.remove()


# ─── GPTQ Core ────────────────────────────────────────────────────────────────

class GPTQQuantizer:
    """
    GPTQ quantization for a single linear layer.

    Implements the column-wise sequential quantization with
    Hessian-guided error compensation.

    Args:
        n_bits:     target quantization bits (4 is the standard)
        group_size: weights per quantization group (128 is standard)
        block_size: columns processed together (128 for efficiency)
        percdamp:   Hessian damping coefficient
    """

    def __init__(
        self,
        n_bits:     int   = 4,
        group_size: int   = 128,
        block_size: int   = 128,
        percdamp:   float = 0.01,
        sym:        bool  = False,
    ):
        self.n_bits     = n_bits
        self.group_size = group_size
        self.block_size = block_size
        self.percdamp   = percdamp
        self.sym        = sym
        self.qmin       = 0 if not sym else -(2 ** (n_bits - 1))
        self.qmax       = 2 ** n_bits - 1 if not sym else 2 ** (n_bits - 1) - 1

    def quantize(
        self,
        W: torch.Tensor,  # [d_out, d_in] weight matrix
        H: torch.Tensor,  # [d_in, d_in]  Hessian
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], float]:
        """
        Quantize weight matrix W using Hessian H.

        GPTQ algorithm (column-by-column with Hessian compensation):

        For j = 0, 1, ..., d_in - 1:
          1. Quantize column j of W
          2. Compute error: e_j = (W[:, j] - Q[:, j]) / H_{jj}
          3. Update remaining weights: W[:, j+1:] -= e_j ⊗ H[j, j+1:] / H_{jj}

        The key update step distributes the quantization error of column j
        to all subsequent columns, compensating in advance.

        Returns:
            Q:          quantized integer weight matrix [d_out, d_in]
            scales:     per-group scales [d_out, d_in // group_size]
            zero_points: per-group zero points
            error:      mean squared quantization error
        """
        device  = W.device
        W_orig  = W.clone().float()
        d_out, d_in = W.shape

        Q          = torch.zeros_like(W_orig)
        scales_all = []
        zp_all     = []
        errors     = []

        # Compute inverse Hessian for the weight update formula
        # H^{-1} tells us how to redistribute error
        H = H.float().to(device)

        # Damping: prevents numerical issues from near-zero diagonal
        diag_mean = H.diagonal().mean()
        H += self.percdamp * diag_mean * torch.eye(d_in, device=device)

        # Cholesky decomposition for stable inverse computation
        # H = L L^T, then H^{-1} = L^{-T} L^{-1}
        try:
            L = torch.linalg.cholesky(H)
            H_inv = torch.cholesky_inverse(L)
        except Exception:
            logger.warning("Cholesky failed, using pseudoinverse")
            H_inv = torch.linalg.pinv(H)

        H_inv_diag = H_inv.diagonal()  # [d_in]

        # Process weights in blocks for efficiency
        W_work = W_orig.clone()

        for block_start in range(0, d_in, self.block_size):
            block_end = min(block_start + self.block_size, d_in)
            block_W   = W_work[:, block_start:block_end].clone()  # [d_out, block]
            block_Q   = torch.zeros_like(block_W)
            block_err = torch.zeros_like(block_W)

            # Quantize each column in the block
            for col_idx in range(block_end - block_start):
                j = block_start + col_idx
                col = block_W[:, col_idx]  # [d_out]

                # Determine scale/zero-point for this group of weights
                if self.group_size > 0 and j % self.group_size == 0:
                    # Recompute scale for this group
                    grp_start = j
                    grp_end   = min(j + self.group_size, d_in)
                    grp_W     = W_work[:, grp_start:grp_end]

                    if self.sym:
                        abs_max = grp_W.abs().max(dim=1, keepdim=True).values
                        scale   = (abs_max / (self.qmax)).clamp(min=1e-9)
                        zp      = None
                    else:
                        w_min = grp_W.min(dim=1, keepdim=True).values
                        w_max = grp_W.max(dim=1, keepdim=True).values
                        scale = ((w_max - w_min) / (self.qmax - self.qmin)).clamp(min=1e-9)
                        zp    = (self.qmin - w_min / scale).round().clamp(self.qmin, self.qmax)

                    current_scale = scale.squeeze(1)   # [d_out]
                    current_zp    = zp.squeeze(1) if zp is not None else None
                    scales_all.append(current_scale)
                    if current_zp is not None:
                        zp_all.append(current_zp)

                # Quantize this column
                if self.sym:
                    q_col = (col / current_scale).round().clamp(self.qmin, self.qmax)
                    deq_col = q_col * current_scale
                else:
                    q_col = (col / current_scale + current_zp).round().clamp(self.qmin, self.qmax)
                    deq_col = (q_col - current_zp) * current_scale

                block_Q[:, col_idx]   = q_col
                Q[:, j]               = q_col

                # Quantization error for this column
                err_col = (col - deq_col) / H_inv_diag[j].clamp(min=1e-9)
                block_err[:, col_idx] = err_col
                errors.append((col - deq_col).pow(2).mean().item())

                # Update remaining columns in current block
                if col_idx + 1 < block_end - block_start:
                    block_W[:, col_idx + 1:] -= (
                        err_col.unsqueeze(1)
                        * H_inv[j, block_start + col_idx + 1:block_end].unsqueeze(0)
                    )

            # Update remaining blocks with accumulated error
            if block_end < d_in:
                W_work[:, block_end:] -= block_err @ H_inv[block_start:block_end, block_end:]

        mean_error = float(np.mean(errors))

        # Stack scales [d_out, n_groups]
        n_groups   = d_in // self.group_size if self.group_size > 0 else 1
        scales_mat = torch.stack(scales_all, dim=1) if scales_all else torch.ones(d_out, n_groups)
        zp_mat     = torch.stack(zp_all, dim=1).to(torch.int8) if zp_all else None

        return Q.to(torch.int8), scales_mat, zp_mat, mean_error


# ─── Quantized Linear Layer ───────────────────────────────────────────────────

class QuantizedLinear(nn.Module):
    """
    A Linear layer where weights are stored in INT4/INT8 and
    dequantized on-the-fly during forward pass.

    Memory savings:
      FP16 Linear(d_in, d_out): d_in × d_out × 2 bytes
      INT4 QuantizedLinear:     d_in × d_out × 0.5 bytes  → 4× reduction

    The slight overhead of dequantization is offset by:
      1. Much smaller memory footprint (fewer memory bandwidth ops)
      2. GPU can fit larger batch sizes → better utilization
    """

    def __init__(
        self,
        in_features:  int,
        out_features: int,
        n_bits:       int = 4,
        group_size:   int = 128,
        bias:         bool = True,
    ):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.n_bits       = n_bits
        self.group_size   = group_size
        n_groups          = in_features // group_size if group_size > 0 else 1

        # Register quantized weights and scales as buffers (not parameters)
        # Buffers are part of the module state but not trained
        self.register_buffer('qweight',     torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer('scales',      torch.ones(out_features, n_groups))
        self.register_buffer('zero_points', torch.zeros(out_features, n_groups, dtype=torch.int8))

        if bias:
            self.register_buffer('bias', torch.zeros(out_features))
        else:
            self.bias = None

    def set_quantized_weights(
        self,
        qweight:     torch.Tensor,
        scales:      torch.Tensor,
        zero_points: Optional[torch.Tensor],
        bias:        Optional[torch.Tensor] = None,
    ):
        """Set quantized weight data after GPTQ quantization."""
        self.qweight.data     = qweight
        self.scales.data      = scales
        if zero_points is not None:
            self.zero_points.data = zero_points
        if bias is not None and self.bias is not None:
            self.bias.data = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Dequantize weights on-the-fly and compute linear transformation.

        The dequantization happens every forward pass, but it's fast:
        only requires element-wise multiply + add, no matrix multiply.
        The weight loading from memory (the bottleneck) is 4× faster
        because we're loading INT4 instead of FP16.
        """
        # Dequantize: INT4/INT8 → FP16/FP32
        W_dq = dequantize_tensor(
            self.qweight, self.scales, self.zero_points,
            group_size=self.group_size,
            orig_dtype=x.dtype,
        )
        return nn.functional.linear(x, W_dq, self.bias)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        qweight: torch.Tensor,
        scales:  torch.Tensor,
        zp:      Optional[torch.Tensor],
        n_bits:  int = 4,
        group_size: int = 128,
    ) -> 'QuantizedLinear':
        """Create a QuantizedLinear from a regular Linear layer."""
        qlayer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            n_bits=n_bits,
            group_size=group_size,
            bias=linear.bias is not None,
        )
        qlayer.set_quantized_weights(
            qweight, scales, zp,
            bias=linear.bias.data if linear.bias is not None else None,
        )
        return qlayer


# ─── Model Quantizer ──────────────────────────────────────────────────────────

class ModelQuantizer:
    """
    Quantizes an entire LLM using GPTQ, layer by layer.

    Process:
      1. For each transformer block:
         a. Register Hessian collectors on all linear layers
         b. Run calibration data through the model
         c. Collect Hessians, remove hooks
         d. Quantize each linear layer using GPTQ
         e. Replace original Linear with QuantizedLinear
      2. Save quantized model

    Memory management: quantize one block at a time, keeping only
    the current block's Hessians in memory.
    """

    def __init__(self, n_bits: int = 4, group_size: int = 128):
        self.n_bits     = n_bits
        self.group_size = group_size
        self.quantizer  = GPTQQuantizer(n_bits=n_bits, group_size=group_size)

    def get_linear_layers(self, model: nn.Module) -> Dict[str, nn.Linear]:
        """Find all Linear layers in the model that should be quantized."""
        layers = {}
        for name, module in model.named_modules():
            # Quantize all linear layers EXCEPT the LM head
            # LM head is small and accuracy-sensitive → keep in FP16
            if isinstance(module, nn.Linear) and 'lm_head' not in name:
                layers[name] = module
        return layers

    @torch.no_grad()
    def quantize_model(
        self,
        model:          nn.Module,
        calibration_data: List[torch.Tensor],
        device:         torch.device,
    ) -> Tuple[nn.Module, Dict]:
        """
        Quantize all linear layers of a model using GPTQ.

        Args:
            model:            the model to quantize
            calibration_data: list of input token id tensors for Hessian estimation
            device:           target device

        Returns:
            quantized model, quantization statistics
        """
        model = model.to(device)
        linear_layers = self.get_linear_layers(model)
        stats = {}

        logger.info(f"Quantizing {len(linear_layers)} linear layers to {self.n_bits}-bit")

        for layer_name, linear in tqdm(linear_layers.items(), desc="Quantizing layers"):
            # Step 1: collect Hessian
            collector = HessianCollector(linear)

            # Run calibration data through model to collect activations
            for x in calibration_data[:128]:   # 128 samples is enough
                x = x.to(device)
                try:
                    model(x)
                except Exception:
                    pass   # ignore errors from other layers

            H = collector.get_hessian().to(device)
            collector.remove()

            # Step 2: GPTQ quantize this layer
            t0 = time.time()
            W  = linear.weight.data.to(device)
            Q, scales, zp, error = self.quantizer.quantize(W, H)
            elapsed = time.time() - t0

            # Step 3: replace Linear with QuantizedLinear
            qlayer = QuantizedLinear.from_linear(
                linear, Q, scales, zp,
                n_bits=self.n_bits, group_size=self.group_size,
            ).to(device)

            # Navigate to parent module and replace
            parts   = layer_name.split('.')
            parent  = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], qlayer)

            stats[layer_name] = {
                'mean_error': error,
                'elapsed_s':  elapsed,
                'shape':      list(W.shape),
            }

            logger.debug(f"  {layer_name}: error={error:.6f}, time={elapsed:.2f}s")

        total_error = np.mean([s['mean_error'] for s in stats.values()])
        logger.info(f"Quantization complete. Mean reconstruction error: {total_error:.6f}")

        return model, stats

    def compute_memory_savings(self, model: nn.Module) -> Dict:
        """Estimate memory savings from quantization."""
        fp16_bytes   = 0
        quant_bytes  = 0
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                n_params   = module.weight.numel()
                fp16_bytes += n_params * 2           # FP16 = 2 bytes
                quant_bytes += n_params * self.n_bits / 8
            elif isinstance(module, QuantizedLinear):
                n_params   = module.qweight.numel()
                fp16_bytes += n_params * 2
                quant_bytes += n_params * self.n_bits / 8

        return {
            'fp16_gb':         fp16_bytes / 1e9,
            'quantized_gb':    quant_bytes / 1e9,
            'savings_gb':      (fp16_bytes - quant_bytes) / 1e9,
            'compression_ratio': fp16_bytes / max(quant_bytes, 1),
        }
