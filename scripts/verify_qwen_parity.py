#!/usr/bin/env python3
"""Verify C++17 QwenPagedEngine numerical parity against pure PyTorch reference
and benchmark real wall-clock Prefix Caching TTFT speedup on Qwen2.5-0.5B-Instruct.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from paged_infer.qwen import QwenEngine, SimpleQwenTokenizer


def pytorch_qwen_forward(model_dir: Path, token_ids: list[int]) -> np.ndarray:
    """Reference Qwen2.5 forward pass directly from HuggingFace safetensors (no transformers needed)."""
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    hidden = cfg["hidden_size"]
    n_layers = cfg["num_hidden_layers"]
    n_q = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = hidden // n_q
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    seq_len = len(token_ids)

    def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    pos = torch.arange(seq_len, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs)[None, :, None, :]  # [1, T, 1, D/2]
    sin = torch.sin(freqs)[None, :, None, :]

    def rope(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2 :]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    with safe_open(model_dir / "model.safetensors", framework="pt") as sf:
        emb = sf.get_tensor("model.embed_tokens.weight").float()
        x = emb[token_ids].unsqueeze(0)  # [1, T, H]

        causal_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)

        for l in range(n_layers):
            p = f"model.layers.{l}"
            h = rms_norm(x, sf.get_tensor(f"{p}.input_layernorm.weight").float())
            q = F.linear(h, sf.get_tensor(f"{p}.self_attn.q_proj.weight").float(), sf.get_tensor(f"{p}.self_attn.q_proj.bias").float())
            k = F.linear(h, sf.get_tensor(f"{p}.self_attn.k_proj.weight").float(), sf.get_tensor(f"{p}.self_attn.k_proj.bias").float())
            v = F.linear(h, sf.get_tensor(f"{p}.self_attn.v_proj.weight").float(), sf.get_tensor(f"{p}.self_attn.v_proj.bias").float())

            q = rope(q.view(1, seq_len, n_q, head_dim))
            k = rope(k.view(1, seq_len, n_kv, head_dim))
            v = v.view(1, seq_len, n_kv, head_dim)

            # Expand GQA KV heads
            rep = n_q // n_kv
            k_exp = k.repeat_interleave(rep, dim=2).transpose(1, 2)  # [1, n_q, T, D]
            v_exp = v.repeat_interleave(rep, dim=2).transpose(1, 2)
            q_t = q.transpose(1, 2)

            scores = (q_t @ k_exp.transpose(-2, -1)) / math.sqrt(head_dim) + causal_mask
            probs = F.softmax(scores, dim=-1)
            attn = (probs @ v_exp).transpose(1, 2).contiguous().view(1, seq_len, hidden)
            x = x + F.linear(attn, sf.get_tensor(f"{p}.self_attn.o_proj.weight").float())

            h2 = rms_norm(x, sf.get_tensor(f"{p}.post_attention_layernorm.weight").float())
            g = F.silu(F.linear(h2, sf.get_tensor(f"{p}.mlp.gate_proj.weight").float()))
            u = F.linear(h2, sf.get_tensor(f"{p}.mlp.up_proj.weight").float())
            x = x + F.linear(g * u, sf.get_tensor(f"{p}.mlp.down_proj.weight").float())

        x = rms_norm(x, sf.get_tensor("model.norm.weight").float())
        logits = F.linear(x[:, -1, :], emb)  # tied lm_head
        return logits.squeeze(0).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--pinfer-q8", type=Path, required=True)
    args = parser.parse_args()

    tok = SimpleQwenTokenizer(args.model_dir / "tokenizer.json")
    system_prompt = (
        "You are a concise AI infrastructure engineer. Explain LLM serving concepts clearly in two sentences. "
        "Focus on memory layout, KV cache block allocation, prefix sharing, and batching latency trade-offs."
    )
    prompt_ids = tok.encode_chat(system_prompt, "What is PagedAttention?")
    print(f"Prompt tokens: {len(prompt_ids)}")

    # 1. PyTorch Reference vs C++17 Q8_0 PagedAttention Logits Parity
    ref_logits = pytorch_qwen_forward(args.model_dir, prompt_ids)
    engine = QwenEngine(args.pinfer_q8, args.model_dir / "tokenizer.json", enable_prefix_cache=True)
    cpp_logits = np.array(engine.prefill_logits(prompt_ids), dtype=np.float32)

    cos_sim = float(np.dot(ref_logits, cpp_logits) / (np.linalg.norm(ref_logits) * np.linalg.norm(cpp_logits)))
    ref_top1 = int(np.argmax(ref_logits))
    cpp_top1 = int(np.argmax(cpp_logits))
    print(f"\n=== 1. PyTorch FP32 vs C++17 Q8_0 PagedAttention Parity ===")
    print(f"Logits cosine similarity: {cos_sim:.6f}")
    print(f"Top-1 token match: {ref_top1 == cpp_top1} (PyTorch={ref_top1} {tok.decode([ref_top1])!r}, C++={cpp_top1} {tok.decode([cpp_top1])!r})")

    # 2. Real Wall-Clock Automatic Prefix Caching Benchmark (Cold vs Warm)
    print(f"\n=== 2. Real Qwen2.5-0.5B-Instruct Generation & Prefix Caching Stopwatch ===")
    engine_apc = QwenEngine(args.pinfer_q8, args.model_dir / "tokenizer.json", enable_prefix_cache=True)
    cold = engine_apc.chat(system_prompt, "What is PagedAttention?", max_new_tokens=40)
    warm = engine_apc.chat(system_prompt, "What is Continuous Batching?", max_new_tokens=40)

    print(f"[Cold Prefill] prompt={cold.prompt_tokens}, cached={cold.cached_prefix_tokens}, TTFT={cold.ttft_ms:.1f} ms, decode={cold.decode_tok_per_s:.2f} tok/s")
    print(f"  Output: {cold.text.strip()}")
    print(f"[Warm APC Hit] prompt={warm.prompt_tokens}, cached={warm.cached_prefix_tokens}, TTFT={warm.ttft_ms:.1f} ms, decode={warm.decode_tok_per_s:.2f} tok/s")
    print(f"  Output: {warm.text.strip()}")
    if warm.ttft_ms > 0:
        print(f"Real TTFT Speedup (Warm vs Cold): {cold.ttft_ms / warm.ttft_ms:.2f}x")


if __name__ == "__main__":
    main()
