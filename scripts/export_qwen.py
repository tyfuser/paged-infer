#!/usr/bin/env python3
"""Export HuggingFace Qwen2/Qwen2.5 safetensors checkpoint to paged-infer (.pinfer) binary format.

Supports:
  --quant fp32  (full float32 weights for exact PyTorch parity checks)
  --quant q8_0  (group-32 symmetric int8 quantization, ~2x smaller & faster CPU inference)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import time
import numpy as np
import torch
from safetensors import safe_open


GROUP_SIZE = 32


def write_matrix(f, tensor: torch.Tensor, quant: str) -> None:
    arr = tensor.to(torch.float32).contiguous().numpy()
    if quant == "fp32":
        f.write(arr.tobytes())
        return

    rows, cols = arr.shape
    if cols % GROUP_SIZE != 0:
        raise ValueError(f"cols ({cols}) must be divisible by GROUP_SIZE ({GROUP_SIZE})")
    grouped = arr.reshape(rows, cols // GROUP_SIZE, GROUP_SIZE)
    max_abs = np.max(np.abs(grouped), axis=-1)

    if quant == "q8_0":
        scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(grouped / scales[..., None]), -127, 127).astype(np.int8)
        f.write(scales.tobytes())
        f.write(q.tobytes())
        return

    # Q4_0 symmetric per-group-32 4-bit quantization: pack two offset-8 nibbles [0..15] per uint8
    scales = np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(grouped / scales[..., None]), -8, 7).astype(np.int16) + 8
    q_flat = q.reshape(rows, cols // 2, 2).astype(np.uint8)
    packed = (q_flat[..., 0] & 0x0F) | ((q_flat[..., 1] & 0x0F) << 4)
    f.write(scales.tobytes())
    f.write(packed.tobytes())


def write_vec_fp32(f, tensor: torch.Tensor) -> None:
    arr = tensor.to(torch.float32).contiguous().numpy()
    f.write(arr.tobytes())


def export_model(model_dir: Path, out_path: Path, quant: str) -> None:
    t0 = time.perf_counter()
    with open(model_dir / "config.json", "r", encoding="utf-8") as cf:
        cfg = json.load(cf)

    hidden_size = int(cfg["hidden_size"])
    intermediate_size = int(cfg["intermediate_size"])
    num_layers = int(cfg["num_hidden_layers"])
    num_q_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = hidden_size // num_q_heads
    vocab_size = int(cfg["vocab_size"])
    tie_emb = 1 if cfg.get("tie_word_embeddings", True) else 0
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 1000000.0))
    quant_id = {"fp32": 0, "q8_0": 1, "q4_0": 2}[quant]
    # Keep embed_tokens / lm_head in Q8_0 when exporting Q4_0 (mixed-precision, matching llama.cpp practice)
    embed_quant = "q8_0" if quant == "q4_0" else quant
    embed_quant_encoded = {"fp32": 1, "q8_0": 2, "q4_0": 3}[embed_quant]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with safe_open(model_dir / "model.safetensors", framework="pt") as sf, open(out_path, "wb") as f:
        header = struct.pack(
            "<4siiiiiiiiiiffiii",
            b"PINF",
            1,  # version
            quant_id,
            hidden_size,
            intermediate_size,
            num_layers,
            num_q_heads,
            num_kv_heads,
            head_dim,
            vocab_size,
            tie_emb,
            rms_eps,
            rope_theta,
            embed_quant_encoded,
            0,
            0,
        )
        assert len(header) == 64
        f.write(header)

        write_matrix(f, sf.get_tensor("model.embed_tokens.weight"), embed_quant)

        for layer in range(num_layers):
            p = f"model.layers.{layer}"
            write_vec_fp32(f, sf.get_tensor(f"{p}.input_layernorm.weight"))
            write_matrix(f, sf.get_tensor(f"{p}.self_attn.q_proj.weight"), quant)
            write_vec_fp32(f, sf.get_tensor(f"{p}.self_attn.q_proj.bias"))
            write_matrix(f, sf.get_tensor(f"{p}.self_attn.k_proj.weight"), quant)
            write_vec_fp32(f, sf.get_tensor(f"{p}.self_attn.k_proj.bias"))
            write_matrix(f, sf.get_tensor(f"{p}.self_attn.v_proj.weight"), quant)
            write_vec_fp32(f, sf.get_tensor(f"{p}.self_attn.v_proj.bias"))
            write_matrix(f, sf.get_tensor(f"{p}.self_attn.o_proj.weight"), quant)
            write_vec_fp32(f, sf.get_tensor(f"{p}.post_attention_layernorm.weight"))
            write_matrix(f, sf.get_tensor(f"{p}.mlp.gate_proj.weight"), quant)
            write_matrix(f, sf.get_tensor(f"{p}.mlp.up_proj.weight"), quant)
            write_matrix(f, sf.get_tensor(f"{p}.mlp.down_proj.weight"), quant)

        write_vec_fp32(f, sf.get_tensor("model.norm.weight"))
        if not tie_emb:
            write_matrix(f, sf.get_tensor("lm_head.weight"), embed_quant)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported {out_path} ({quant}, {size_mb:.1f} MiB) in {time.perf_counter() - t0:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quant", choices=["fp32", "q8_0", "q4_0"], default="q8_0")
    args = parser.parse_args()
    export_model(args.model_dir, args.out, args.quant)


if __name__ == "__main__":
    main()
