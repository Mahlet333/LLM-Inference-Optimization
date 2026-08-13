"""
quantization/quantize.py

CLI for running GPTQ quantization on a model.

Usage:
    python quantization/quantize.py --model gpt2-medium --bits 4
    python quantization/quantize.py --model facebook/opt-125m --bits 4 --group_size 64
"""

import sys
import logging
import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent.parent))
from quantization.gptq import ModelQuantizer

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def get_calibration_data(tokenizer, n_samples: int = 128, seq_len: int = 512):
    """Load calibration data for Hessian estimation."""
    try:
        logger.info("Loading calibration data (wikitext-2)...")
        dataset = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
        texts   = [ex['text'] for ex in dataset if len(ex['text']) > 100][:n_samples * 2]
    except Exception:
        logger.warning("Could not load wikitext. Using random calibration data.")
        return [torch.randint(0, tokenizer.vocab_size, (1, seq_len)) for _ in range(n_samples)]

    calibration = []
    for text in texts[:n_samples]:
        ids = tokenizer.encode(text, return_tensors='pt')
        if ids.shape[1] >= seq_len:
            calibration.append(ids[:, :seq_len])

    logger.info(f"Calibration data: {len(calibration)} sequences × {seq_len} tokens")
    return calibration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',      default='gpt2')
    parser.add_argument('--bits',       type=int, default=4, choices=[2, 3, 4, 8])
    parser.add_argument('--group_size', type=int, default=128)
    parser.add_argument('--n_calib',    type=int, default=128, help='Calibration samples')
    parser.add_argument('--output',     default='checkpoints/gptq_4bit/')
    parser.add_argument('--device',     default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    logger.info(f"Quantizing {args.model} to {args.bits}-bit (group_size={args.group_size})")

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32,
    )

    fp16_params = sum(p.numel() for p in model.parameters())
    fp16_gb     = fp16_params * 2 / 1e9
    logger.info(f"Model: {fp16_params/1e6:.0f}M parameters, {fp16_gb:.2f} GB (FP16)")

    # Calibration data
    cal_data = get_calibration_data(tokenizer, n_samples=args.n_calib)

    # Quantize
    quantizer = ModelQuantizer(n_bits=args.bits, group_size=args.group_size)
    q_model, stats = quantizer.quantize_model(model, cal_data, device)

    # Memory savings
    savings = quantizer.compute_memory_savings(q_model)
    logger.info(f"\nMemory: {savings['fp16_gb']:.2f} GB → {savings['quantized_gb']:.2f} GB")
    logger.info(f"Compression: {savings['compression_ratio']:.1f}×")
    logger.info(f"Savings: {savings['savings_gb']:.2f} GB")

    # Save quantized model
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(q_model.state_dict(), output / 'quantized_model.pt')
    tokenizer.save_pretrained(str(output))
    logger.info(f"\nQuantized model saved to: {output}")


if __name__ == '__main__':
    main()
