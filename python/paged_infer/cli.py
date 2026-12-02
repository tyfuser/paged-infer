"""Interactive & benchmark CLI for real Qwen2.5-0.5B inference on paged-infer C++17 engine."""
from __future__ import annotations

import argparse
from pathlib import Path

from .qwen import QwenEngine


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m paged_infer.cli",
        description="Run real Qwen2/Qwen2.5 inference on the C++17 paged-infer engine.",
    )
    parser.add_argument("--model", type=Path, required=True, help="Path to .pinfer checkpoint")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Path to HuggingFace tokenizer.json")
    parser.add_argument("--system", type=str, default="You are a concise AI infrastructure engineer.")
    parser.add_argument("--prompt", type=str, required=True, help="User prompt")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--no-prefix-cache", action="store_true")
    args = parser.parse_args()

    engine = QwenEngine(
        args.model,
        args.tokenizer,
        enable_prefix_cache=not args.no_prefix_cache,
        num_threads=args.threads,
    )
    res = engine.chat(args.system, args.prompt, max_new_tokens=args.max_tokens)
    print(res.text.strip())
    print(
        f"\n[paged-infer] prompt={res.prompt_tokens} tok "
        f"(cached={res.cached_prefix_tokens}) | generated={len(res.token_ids)} tok | "
        f"TTFT={res.ttft_ms:.1f} ms | decode={res.decode_tok_per_s:.2f} tok/s"
    )


if __name__ == "__main__":
    main()
