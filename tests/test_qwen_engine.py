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


def test_qwen_paged_engine_exact_block_aligned_cow_equivalence(tmp_path: Path):
    """Exact block_size-aligned prefix sharing + divergence at pos == block_size must match non-APC reference."""
    model_path, tok_path = _write_synthetic_qwen(tmp_path, quant="q8_0")
    block_size = 16
    aligned_prefix = list(range(1, block_size + 1))  # exact 16-token boundary
    diverged_a = aligned_prefix + [42]
    diverged_b = aligned_prefix + [77]

    eng_ref = QwenEngine(model_path, tok_path, block_size=block_size, enable_prefix_cache=False, num_threads=2)
    ref_exact = eng_ref.generate_tokens(aligned_prefix, max_new_tokens=8)
    ref_div_a = eng_ref.generate_tokens(diverged_a, max_new_tokens=8)
    ref_div_b = eng_ref.generate_tokens(diverged_b, max_new_tokens=8)

    eng_apc = QwenEngine(model_path, tok_path, block_size=block_size, enable_prefix_cache=True, num_threads=2)
    # 1. Populate exact block-aligned prefix in APC cache
    cold_exact = eng_apc.generate_tokens(aligned_prefix, max_new_tokens=8)
    assert cold_exact.token_ids == ref_exact.token_ids

    # 2. Re-run exact block-aligned prompt (hits cached full block at pos = block_size - 1)
    warm_exact = eng_apc.generate_tokens(aligned_prefix, max_new_tokens=8)
    assert warm_exact.cached_prefix_tokens == block_size - 1
    assert warm_exact.token_ids == ref_exact.token_ids

    # 3. Diverge immediately at pos = block_size for two distinct prompts
    warm_div_a = eng_apc.generate_tokens(diverged_a, max_new_tokens=8)
    warm_div_b = eng_apc.generate_tokens(diverged_b, max_new_tokens=8)
    assert warm_div_a.cached_prefix_tokens == block_size
    assert warm_div_b.cached_prefix_tokens == block_size
    assert warm_div_a.token_ids == ref_div_a.token_ids
    assert warm_div_b.token_ids == ref_div_b.token_ids

    kv_st = eng_apc.stats()
    assert kv_st.total_blocks > 0
    assert kv_st.prefix_cache_hits >= 3
    assert 0.0 < kv_st.utilization <= 1.0
    assert 0.0 < kv_st.peak_utilization <= 1.0


def test_simple_qwen_tokenizer_regex_pretokenization(tmp_path: Path):
    from paged_infer.qwen import SimpleQwenTokenizer, _QWEN_PRETOKENIZE_RE, _bytes_to_unicode

    b2u = _bytes_to_unicode()
    vocab = {ch: i for i, ch in enumerate(b2u.values())}
    tok_path = tmp_path / "byte_tok.json"
    tok_path.write_text(
        json.dumps({"model": {"vocab": vocab, "merges": []}, "added_tokens": []}),
        encoding="utf-8",
    )
    tok = SimpleQwenTokenizer(tok_path)

    # Verify regex splits contractions, single digits, code identifiers, and punctuation cleanly
    assert _QWEN_PRETOKENIZE_RE.findall("don't") == ["don", "'t"]
    assert _QWEN_PRETOKENIZE_RE.findall("x = 123 + 45") == ["x", " =", " ", "1", "2", "3", " +", " ", "4", "5"]
    assert _QWEN_PRETOKENIZE_RE.findall("def foo_bar(x): return x + 42") == [
        "def",
        " foo",
        "_bar",
        "(x",
        "):",
        " return",
        " x",
        " +",
        " ",
        "4",
        "2",
    ]

    # Verify lossless round-trip encode -> decode across code, math, contractions, and Unicode
    for sample in [
        "I'm testing don't/they've contractions!",
        "def fib(n):\n    return 1 if n <= 1 else fib(n - 1) + fib(n - 2)\n",
        "3.14159 * (2 + 42) == 138.23",
    ]:
        ids = tok.encode(sample)
        assert len(ids) > 0
        assert tok.decode(ids) == sample
