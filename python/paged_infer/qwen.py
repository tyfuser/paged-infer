"""Python wrapper for the real C++17 Qwen2/Qwen2.5 PagedAttention inference engine."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .engine import _load_library

_TOKEN_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_int32, ctypes.c_void_p)

# Qwen2 / cl100k-style regex pre-tokenizer (stdlib `re`, zero external dependencies):
# splits contractions, optional non-alnum prefix + Unicode letters, single digits,
# punctuation/symbol runs, and whitespace/newline boundaries cleanly.
_QWEN_PRETOKENIZE_RE = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|(?:[^\r\n\w]|_)?[^\W\d_]+"
    r"|\d"
    r"| ?(?:[^\s\w]|_)+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


@dataclass(frozen=True)
class GenerationMetrics:
    token_ids: List[int]
    text: str
    prompt_tokens: int
    cached_prefix_tokens: int
    ttft_ms: float
    total_ms: float
    decode_tok_per_s: float


@dataclass(frozen=True)
class KVStats:
    total_blocks: int
    active_blocks: int
    cached_free_blocks: int
    free_blocks: int
    prefix_cache_hits: int
    prefix_cache_misses: int
    cow_copies: int
    evictions: int
    utilization: float
    peak_utilization: float
    prefix_hit_rate: float


class _CGenStats(ctypes.Structure):
    _fields_ = [
        ("num_generated", ctypes.c_int32),
        ("prompt_tokens", ctypes.c_int32),
        ("cached_prefix_tokens", ctypes.c_int32),
        ("ttft_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
        ("decode_tok_per_s", ctypes.c_double),
    ]


class _CKVStats(ctypes.Structure):
    _fields_ = [
        ("total_blocks", ctypes.c_int32),
        ("active_blocks", ctypes.c_int32),
        ("cached_free_blocks", ctypes.c_int32),
        ("free_blocks", ctypes.c_int32),
        ("prefix_cache_hits", ctypes.c_uint64),
        ("prefix_cache_misses", ctypes.c_uint64),
        ("cow_copies", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("utilization", ctypes.c_double),
        ("peak_utilization", ctypes.c_double),
        ("prefix_hit_rate", ctypes.c_double),
    ]


def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class SimpleQwenTokenizer:
    """Zero-dependency HuggingFace tokenizer.json BPE encoder/decoder for Qwen2/Qwen2.5."""

    def __init__(self, tokenizer_json_path: str | Path) -> None:
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.vocab: Dict[str, int] = dict(data["model"]["vocab"])
        self.special_tokens: Dict[str, int] = {}
        for tok in data.get("added_tokens", []):
            self.vocab[tok["content"]] = tok["id"]
            if tok.get("special"):
                self.special_tokens[tok["content"]] = tok["id"]
        self.id_to_token: Dict[int, str] = {v: k for k, v in self.vocab.items()}

        merges = data["model"]["merges"]
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(merges):
            pair = tuple(m.split(" ")) if isinstance(m, str) else (m[0], m[1])
            self.bpe_ranks[pair] = rank

        self._byte_encoder = _bytes_to_unicode()
        self._byte_decoder = {v: k for k, v in self._byte_encoder.items()}

        self.eos_ids = [
            tid
            for tok, tid in self.special_tokens.items()
            if tok in ("<|im_end|>", "<|endoftext|>")
        ] or [151645, 151643]

    def _bpe(self, token: str) -> List[str]:
        word = list(token)
        if len(word) <= 1:
            return word
        while True:
            best_pair = None
            best_rank = 10**9
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
            if len(word) == 1:
                break
        return word

    def encode_chat(self, system: str, user: str) -> List[int]:
        """Format a Qwen2.5 ChatML prompt and encode to token IDs."""
        im_start = self.special_tokens.get("<|im_start|>", 151644)
        im_end = self.special_tokens.get("<|im_end|>", 151645)
        nl = self.encode("\n")
        ids: List[int] = []
        ids.extend([im_start] + self.encode(f"system\n{system}") + [im_end] + nl)
        ids.extend([im_start] + self.encode(f"user\n{user}") + [im_end] + nl)
        ids.extend([im_start] + self.encode("assistant\n"))
        return ids

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        chunks = _QWEN_PRETOKENIZE_RE.findall(text)

        ids: List[int] = []
        for chunk in chunks:
            bpe_in = "".join(self._byte_encoder[b] for b in chunk.encode("utf-8"))
            for piece in self._bpe(bpe_in):
                tid = self.vocab.get(piece)
                if tid is not None:
                    ids.append(tid)
        return ids

    def decode(self, token_ids: Sequence[int]) -> str:
        buf = bytearray()
        out_parts: List[str] = []
        for tid in token_ids:
            tok = self.id_to_token.get(int(tid), "")
            if tok in self.special_tokens:
                if buf:
                    out_parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                continue
            for ch in tok:
                b = self._byte_decoder.get(ch)
                if b is not None:
                    buf.append(b)
        if buf:
            out_parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)


def _configure_qwen_api(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.pi_qwen_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.pi_qwen_create.restype = ctypes.c_void_p

    lib.pi_qwen_destroy.argtypes = [ctypes.c_void_p]
    lib.pi_qwen_destroy.restype = None

    lib.pi_qwen_vocab_size.argtypes = [ctypes.c_void_p]
    lib.pi_qwen_vocab_size.restype = ctypes.c_int32

    lib.pi_qwen_kv_stats.argtypes = [ctypes.c_void_p]
    lib.pi_qwen_kv_stats.restype = _CKVStats

    lib.pi_qwen_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.pi_qwen_generate.restype = _CGenStats

    lib.pi_qwen_generate_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        _TOKEN_CALLBACK,
        ctypes.c_void_p,
    ]
    lib.pi_qwen_generate_stream.restype = _CGenStats

    lib.pi_qwen_prefill_logits.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.pi_qwen_prefill_logits.restype = None
    return lib


class QwenEngine:
    """High-level wrapper over the native C++17 QwenPagedEngine."""

    def __init__(
        self,
        model_path: str | Path,
        tokenizer_json_path: str | Path,
        *,
        num_kv_blocks: int = 256,
        block_size: int = 16,
        enable_prefix_cache: bool = True,
        num_threads: int = 0,
    ) -> None:
        self._lib = _configure_qwen_api(_load_library())
        self.tokenizer = SimpleQwenTokenizer(tokenizer_json_path)
        self._handle = self._lib.pi_qwen_create(
            str(model_path).encode("utf-8"),
            num_kv_blocks,
            block_size,
            1 if enable_prefix_cache else 0,
            num_threads,
        )
        if not self._handle:
            raise RuntimeError(f"Failed to load QwenPagedEngine from {model_path}")
        self.vocab_size = int(self._lib.pi_qwen_vocab_size(self._handle))

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.pi_qwen_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def stats(self) -> KVStats:
        """Query live KVBlockManager utilization and prefix-cache stats via the C-ABI."""
        if not getattr(self, "_handle", None):
            return KVStats(0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0)
        st = self._lib.pi_qwen_kv_stats(self._handle)
        return KVStats(
            total_blocks=int(st.total_blocks),
            active_blocks=int(st.active_blocks),
            cached_free_blocks=int(st.cached_free_blocks),
            free_blocks=int(st.free_blocks),
            prefix_cache_hits=int(st.prefix_cache_hits),
            prefix_cache_misses=int(st.prefix_cache_misses),
            cow_copies=int(st.cow_copies),
            evictions=int(st.evictions),
            utilization=float(st.utilization),
            peak_utilization=float(st.peak_utilization),
            prefix_hit_rate=float(st.prefix_hit_rate),
        )

    def prefill_logits(self, prompt_tokens: Sequence[int]) -> List[float]:
        n = len(prompt_tokens)
        p_arr = (ctypes.c_int32 * n)(*prompt_tokens)
        out = (ctypes.c_float * self.vocab_size)()
        self._lib.pi_qwen_prefill_logits(self._handle, p_arr, n, out)
        return list(out)

    def generate_tokens(
        self, prompt_tokens: Sequence[int], max_new_tokens: int = 64
    ) -> GenerationMetrics:
        n = len(prompt_tokens)
        p_arr = (ctypes.c_int32 * n)(*prompt_tokens)
        eos = self.tokenizer.eos_ids
        eos_arr = (ctypes.c_int32 * len(eos))(*eos)
        out_arr = (ctypes.c_int32 * max_new_tokens)()

        st = self._lib.pi_qwen_generate(
            self._handle, p_arr, n, max_new_tokens, eos_arr, len(eos), out_arr
        )
        gen_ids = [int(out_arr[i]) for i in range(st.num_generated)]
        return GenerationMetrics(
            token_ids=gen_ids,
            text=self.tokenizer.decode(gen_ids),
            prompt_tokens=st.prompt_tokens,
            cached_prefix_tokens=st.cached_prefix_tokens,
            ttft_ms=st.ttft_ms,
            total_ms=st.total_ms,
            decode_tok_per_s=st.decode_tok_per_s,
        )

    def generate_stream(
        self,
        prompt_tokens: Sequence[int],
        max_new_tokens: int = 64,
        on_token: Optional[Callable[[int, str], None]] = None,
    ) -> GenerationMetrics:
        """Stream tokens incrementally via C-ABI callback as each token is sampled."""
        n = len(prompt_tokens)
        p_arr = (ctypes.c_int32 * n)(*prompt_tokens)
        eos = self.tokenizer.eos_ids
        eos_arr = (ctypes.c_int32 * len(eos))(*eos)
        out_arr = (ctypes.c_int32 * max_new_tokens)()

        streamed_ids: List[int] = []
        emitted_text = ""
        cb_error: List[BaseException] = []

        def _cb(tok_id: int, _user_data: ctypes.c_void_p) -> None:
            nonlocal emitted_text
            if cb_error:
                return
            try:
                tid = int(tok_id)
                streamed_ids.append(tid)
                if on_token is not None:
                    full = self.tokenizer.decode(streamed_ids)
                    delta = full[len(emitted_text) :]
                    if delta:
                        emitted_text = full
                        on_token(tid, delta)
            except BaseException as exc:  # noqa: BLE001
                cb_error.append(exc)

        c_cb = _TOKEN_CALLBACK(_cb) if on_token is not None else _TOKEN_CALLBACK()
        st = self._lib.pi_qwen_generate_stream(
            self._handle,
            p_arr,
            n,
            max_new_tokens,
            eos_arr,
            len(eos),
            out_arr,
            c_cb,
            None,
        )
        if cb_error:
            raise cb_error[0]

        gen_ids = [int(out_arr[i]) for i in range(max(0, st.num_generated))]
        return GenerationMetrics(
            token_ids=gen_ids,
            text=self.tokenizer.decode(gen_ids),
            prompt_tokens=st.prompt_tokens,
            cached_prefix_tokens=st.cached_prefix_tokens,
            ttft_ms=st.ttft_ms,
            total_ms=st.total_ms,
            decode_tok_per_s=st.decode_tok_per_s,
        )

    def chat(self, system: str, user: str, max_new_tokens: int = 64) -> GenerationMetrics:
        prompt_ids = self.tokenizer.encode_chat(system, user)
        return self.generate_tokens(prompt_ids, max_new_tokens=max_new_tokens)

    def chat_stream(
        self,
        system: str,
        user: str,
        max_new_tokens: int = 64,
        on_token: Optional[Callable[[int, str], None]] = None,
    ) -> GenerationMetrics:
        prompt_ids = self.tokenizer.encode_chat(system, user)
        return self.generate_stream(prompt_ids, max_new_tokens=max_new_tokens, on_token=on_token)
