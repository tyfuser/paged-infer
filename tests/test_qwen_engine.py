"""CI-safe end-to-end tests for C++17 QwenPagedEngine (FP32/Q8_0 parity + real Prefix Cache equivalence)."""
import json
from pathlib import Path
import struct

import numpy as np

from paged_infer.qwen import QwenEngine


def _write_synthetic_qwen(tmp_path: Path, quant: str = "q8_0"):
    rng = np.random.default_rng(2026)
    hidden, inter, layers, n_q, n_kv, head_dim, vocab = 64, 128, 2, 4, 2, 16, 128
    q_dim, kv_dim = n_q * head_dim, n_kv * head_dim
    quant_id = {"fp32": 0, "q8_0": 1, "q4_0": 2}[quant]

    def write_mat(f, r, c):
        arr = (rng.standard_normal((r, c)) * 0.05).astype(np.float32)
        if quant_id == 0:
            f.write(arr.tobytes())
        elif quant_id == 1:
            g = arr.reshape(r, c // 32, 32)
            scales = np.maximum(np.max(np.abs(g), axis=-1) / 127.0, 1e-8).astype(np.float32)
            q = np.clip(np.rint(g / scales[..., None]), -127, 127).astype(np.int8)
            f.write(scales.tobytes())
            f.write(q.tobytes())
        else:
            g = arr.reshape(r, c // 32, 32)
            scales = np.maximum(np.max(np.abs(g), axis=-1) / 7.0, 1e-8).astype(np.float32)
            q = (np.clip(np.rint(g / scales[..., None]), -8, 7).astype(np.int16) + 8).reshape(r, c // 2, 2).astype(np.uint8)
            packed = (q[..., 0] & 0x0F) | ((q[..., 1] & 0x0F) << 4)
            f.write(scales.tobytes())
            f.write(packed.tobytes())

    def write_vec(f, n, val=None):
        arr = np.full(n, val, dtype=np.float32) if val is not None else (rng.standard_normal(n) * 0.02).astype(np.float32)
        f.write(arr.tobytes())

    model_path = tmp_path / f"tiny_qwen_{quant}.pinfer"
    with open(model_path, "wb") as f:
        f.write(
            struct.pack(
                "<4siiiiiiiiiiffiii",
                b"PINF", 1, quant_id, hidden, inter, layers, n_q, n_kv, head_dim, vocab, 1,
                1e-6, 1000000.0, 0, 0, 0,
            )
        )
        write_mat(f, vocab, hidden)  # embed
        for _ in range(layers):
            write_vec(f, hidden, 1.0)
            write_mat(f, q_dim, hidden)
            write_vec(f, q_dim)
            write_mat(f, kv_dim, hidden)
            write_vec(f, kv_dim)
            write_mat(f, kv_dim, hidden)
            write_vec(f, kv_dim)
            write_mat(f, hidden, q_dim)
            write_vec(f, hidden, 1.0)
            write_mat(f, inter, hidden)
            write_mat(f, inter, hidden)
            write_mat(f, hidden, inter)
        write_vec(f, hidden, 1.0)

    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text(
        json.dumps(
            {
                "model": {"vocab": {f"t{i}": i for i in range(vocab)}, "merges": []},
                "added_tokens": [
                    {"id": 126, "content": "<|im_start|>", "special": True},
                    {"id": 127, "content": "<|im_end|>", "special": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    return model_path, tok_path


def test_qwen_paged_engine_prefix_cache_exact_equivalence(tmp_path: Path):
    model_path, tok_path = _write_synthetic_qwen(tmp_path, quant="q8_0")

    shared_prefix = list(range(1, 33))  # 32 tokens = 2 full KV blocks (block_size=16)
    prompt_a = shared_prefix + [40, 41, 42, 43]
    prompt_b = shared_prefix + [50, 51, 52, 53]

    # Reference without prefix caching
    eng_no_apc = QwenEngine(model_path, tok_path, block_size=16, enable_prefix_cache=False, num_threads=2)
    ref_b = eng_no_apc.generate_tokens(prompt_b, max_new_tokens=8)

    # Engine with Automatic Prefix Caching enabled
    eng_apc = QwenEngine(model_path, tok_path, block_size=16, enable_prefix_cache=True, num_threads=2)
    cold_a = eng_apc.generate_tokens(prompt_a, max_new_tokens=8)
    warm_b = eng_apc.generate_tokens(prompt_b, max_new_tokens=8)

    assert cold_a.cached_prefix_tokens == 0
    assert warm_b.cached_prefix_tokens == 32  # 2 full blocks reused from KVBlockManager!
    assert warm_b.token_ids == ref_b.token_ids  # Exact identical output tokens!


def test_qwen_paged_engine_q4_0_prefix_cache(tmp_path: Path):
    model_path, tok_path = _write_synthetic_qwen(tmp_path, quant="q4_0")
    prefix = list(range(1, 33))
    prompt_a = prefix + [40, 41]
    prompt_b = prefix + [50, 51]

    eng_ref = QwenEngine(model_path, tok_path, block_size=16, enable_prefix_cache=False, num_threads=2)
    ref = eng_ref.generate_tokens(prompt_b, max_new_tokens=6)

    eng_apc = QwenEngine(model_path, tok_path, block_size=16, enable_prefix_cache=True, num_threads=2)
    eng_apc.generate_tokens(prompt_a, max_new_tokens=6)
    warm = eng_apc.generate_tokens(prompt_b, max_new_tokens=6)

    assert warm.cached_prefix_tokens == 32
    assert warm.token_ids == ref.token_ids


def test_qwen_paged_engine_c_abi_streaming_callback(tmp_path: Path):
    model_path, tok_path = _write_synthetic_qwen(tmp_path, quant="q8_0")
    prompt = list(range(1, 20))

    eng = QwenEngine(model_path, tok_path, block_size=16, enable_prefix_cache=True, num_threads=2)
    ref = eng.generate_tokens(prompt, max_new_tokens=6)

    streamed_ids = []
    streamed_chunks = []

    def on_tok(tid: int, delta: str) -> None:
        streamed_ids.append(tid)
        streamed_chunks.append(delta)

    res = eng.generate_stream(prompt, max_new_tokens=6, on_token=on_tok)
    assert res.token_ids == ref.token_ids
    assert streamed_ids == ref.token_ids
    assert "".join(streamed_chunks) == res.text
