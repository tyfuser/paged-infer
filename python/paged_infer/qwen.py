"""Python wrapper for the real C++17 Qwen2/Qwen2.5 PagedAttention inference engine."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .engine import _load_library


@dataclass(frozen=True)
class GenerationMetrics:
    token_ids: List[int]
    text: str
    prompt_tokens: int
    cached_prefix_tokens: int
    ttft_ms: float
    total_ms: float
    decode_tok_per_s: float


class _CGenStats(ctypes.Structure):
    _fields_ = [
        ("num_generated", ctypes.c_int32),
        ("prompt_tokens", ctypes.c_int32),
        ("cached_prefix_tokens", ctypes.c_int32),
        ("ttft_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
        ("decode_tok_per_s", ctypes.c_double),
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
        # Split on whitespace boundaries (keeping leading space attached to next word)
        chunks: List[str] = []
        cur = ""
        for ch in text:
            if ch in (" ", "\n", "\t") and cur and cur[-1] not in (" ", "\n", "\t"):
                chunks.append(cur)
                cur = ch
            else:
                cur += ch
        if cur:
            chunks.append(cur)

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

    def chat(self, system: str, user: str, max_new_tokens: int = 64) -> GenerationMetrics:
        prompt_ids = self.tokenizer.encode_chat(system, user)
        return self.generate_tokens(prompt_ids, max_new_tokens=max_new_tokens)
