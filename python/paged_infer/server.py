"""Zero-dependency OpenAI-compatible SSE Streaming Server & Prometheus /metrics endpoint for paged-infer."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, Optional, Tuple

from .engine import Policy, SimulationRequest, run_simulation
from .qwen import QwenEngine

_WEB_INDEX = Path(__file__).resolve().parents[2] / "web" / "index.html"


class MetricsState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.requests_running = 0
        self.requests_waiting = 0
        self.preemptions_total = 0
        self.tokens_generated_total = 0
        self.last_throughput_tok_s = 0.0
        self.last_ttft_p95_ms = 0.0
        self.last_kv_util = 0.0
        self.last_prefix_hit_rate = 0.0

    def enter_waiting(self) -> None:
        with self._lock:
            self.requests_waiting += 1

    def start_running(self) -> None:
        with self._lock:
            self.requests_waiting = max(0, self.requests_waiting - 1)
            self.requests_running += 1

    def finish_running(self) -> None:
        with self._lock:
            self.requests_running = max(0, self.requests_running - 1)

    def cancel_waiting(self) -> None:
        with self._lock:
            self.requests_waiting = max(0, self.requests_waiting - 1)

    def record(
        self,
        generated_tokens: int,
        throughput: float,
        ttft_p95: float,
        kv_util: float,
        hit_rate: float,
        preemptions: int = 0,
    ) -> None:
        with self._lock:
            self.requests_total += 1
            self.tokens_generated_total += generated_tokens
            self.preemptions_total += max(0, int(preemptions))
            self.last_throughput_tok_s = throughput
            self.last_ttft_p95_ms = ttft_p95
            self.last_kv_util = min(1.0, max(0.0, float(kv_util)))
            self.last_prefix_hit_rate = min(1.0, max(0.0, float(hit_rate)))

    def render_prometheus(self) -> str:
        with self._lock:
            return "\n".join(
                [
                    "# HELP paged_infer_requests_total Total chat completion requests served.",
                    "# TYPE paged_infer_requests_total counter",
                    f"paged_infer_requests_total {self.requests_total}",
                    "# HELP paged_infer_requests_running Number of chat completion requests currently executing.",
                    "# TYPE paged_infer_requests_running gauge",
                    f"paged_infer_requests_running {self.requests_running}",
                    "# HELP paged_infer_requests_waiting Number of chat completion requests waiting for execution.",
                    "# TYPE paged_infer_requests_waiting gauge",
                    f"paged_infer_requests_waiting {self.requests_waiting}",
                    "# HELP paged_infer_preemptions_total Total KV-cache sequence preemptions.",
                    "# TYPE paged_infer_preemptions_total counter",
                    f"paged_infer_preemptions_total {self.preemptions_total}",
                    "# HELP paged_infer_tokens_generated_total Total tokens generated.",
                    "# TYPE paged_infer_tokens_generated_total counter",
                    f"paged_infer_tokens_generated_total {self.tokens_generated_total}",
                    "# HELP paged_infer_throughput_tok_per_sec Latest C++17 scheduler throughput.",
                    "# TYPE paged_infer_throughput_tok_per_sec gauge",
                    f"paged_infer_throughput_tok_per_sec {self.last_throughput_tok_s:.2f}",
                    "# HELP paged_infer_ttft_p95_ms Latest p95 time-to-first-token in milliseconds.",
                    "# TYPE paged_infer_ttft_p95_ms gauge",
                    f"paged_infer_ttft_p95_ms {self.last_ttft_p95_ms:.2f}",
                    "# HELP paged_infer_kv_cache_utilization Latest KV-cache block utilization ratio (0.0..1.0).",
                    "# TYPE paged_infer_kv_cache_utilization gauge",
                    f"paged_infer_kv_cache_utilization {self.last_kv_util:.4f}",
                    "# HELP paged_infer_prefix_cache_hit_ratio Latest automatic prefix cache hit ratio (0.0..1.0).",
                    "# TYPE paged_infer_prefix_cache_hit_ratio gauge",
                    f"paged_infer_prefix_cache_hit_ratio {self.last_prefix_hit_rate:.4f}",
                    "",
                ]
            )


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    qwen_engine: Optional[QwenEngine] = None,
) -> Tuple[ThreadingHTTPServer, MetricsState]:
    metrics = MetricsState()
    engine_lock = threading.Lock()
    if qwen_engine is None:
        m_path = os.getenv("PAGED_INFER_MODEL")
        t_path = os.getenv("PAGED_INFER_TOKENIZER")
        if m_path and t_path:
            qwen_engine = QwenEngine(m_path, t_path, enable_prefix_cache=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html") and _WEB_INDEX.exists():
                body = _WEB_INDEX.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/health":
                mode = "native_qwen" if qwen_engine is not None else "simulation"
                self._send_json(200, {"status": "ok", "engine": "paged-infer-cpp17", "mode": mode})
                return
            if self.path == "/v1/models":
                mode = "native_qwen" if qwen_engine is not None else "simulation"
                model_id = "paged-infer-qwen" if qwen_engine is not None else "paged-infer-sim"
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "mode": mode,
                        "data": [{"id": model_id, "object": "model", "owned_by": "tyfuser", "mode": mode}],
                    },
                )
                return
            if self.path == "/metrics":
                body = metrics.render_prometheus().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not_found"})
                return

            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(400, {"error": "invalid_content_length"})
                return
            if length < 0 or length > 1_048_576:
                self._send_json(413, {"error": "payload_too_large"})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
                if not isinstance(req, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"})
                return
            messages = req.get("messages", [])
            max_tokens = min(int(req.get("max_tokens", 64)), 256)
            stream = bool(req.get("stream", False))

            created = int(time.time())
            completion_id = f"chatcmpl-pi-{created}"
            model_name = req.get("model", "paged-infer-qwen" if qwen_engine is not None else "paged-infer-sim")

            if qwen_engine is not None:
                sys_msg = next((m.get("content", "") for m in messages if m.get("role") == "system"), "You are a helpful assistant.")
                usr_msg = " ".join(m.get("content", "") for m in messages if m.get("role") == "user")
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()

                    def _emit_token(_tok_id: int, delta_text: str) -> None:
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"content": delta_text}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()

                    metrics.enter_waiting()
                    running = False
                    try:
                        with engine_lock:
                            metrics.start_running()
                            running = True
                            gen = qwen_engine.chat_stream(
                                sys_msg, usr_msg, max_new_tokens=max_tokens, on_token=_emit_token
                            )
                            kv_stats = qwen_engine.stats()
                    finally:
                        if running:
                            metrics.finish_running()
                        else:
                            metrics.cancel_waiting()
                    kv_util = max(kv_stats.utilization, kv_stats.peak_utilization)
                    hit_ratio = (
                        kv_stats.prefix_hit_rate
                        if (kv_stats.prefix_cache_hits + kv_stats.prefix_cache_misses) > 0
                        else (gen.cached_prefix_tokens / max(gen.prompt_tokens, 1))
                    )
                    metrics.record(
                        generated_tokens=len(gen.token_ids),
                        throughput=gen.decode_tok_per_s,
                        ttft_p95=gen.ttft_ms,
                        kv_util=kv_util,
                        hit_rate=hit_ratio,
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                metrics.enter_waiting()
                running = False
                try:
                    with engine_lock:
                        metrics.start_running()
                        running = True
                        gen = qwen_engine.chat(sys_msg, usr_msg, max_new_tokens=max_tokens)
                        kv_stats = qwen_engine.stats()
                finally:
                    if running:
                        metrics.finish_running()
                    else:
                        metrics.cancel_waiting()
                kv_util = max(kv_stats.utilization, kv_stats.peak_utilization)
                hit_ratio = (
                    kv_stats.prefix_hit_rate
                    if (kv_stats.prefix_cache_hits + kv_stats.prefix_cache_misses) > 0
                    else (gen.cached_prefix_tokens / max(gen.prompt_tokens, 1))
                )
                metrics.record(
                    generated_tokens=len(gen.token_ids),
                    throughput=gen.decode_tok_per_s,
                    ttft_p95=gen.ttft_ms,
                    kv_util=kv_util,
                    hit_rate=hit_ratio,
                )
                self._send_json(
                    200,
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": gen.text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": gen.prompt_tokens,
                            "completion_tokens": len(gen.token_ids),
                            "total_tokens": gen.prompt_tokens + len(gen.token_ids),
                        },
                    },
                )
                return

            prompt_text = " ".join(m.get("content", "") for m in messages)
            prompt_len = max(16, len(prompt_text.split()) * 2)
            metrics.enter_waiting()
            metrics.start_running()
            try:
                sim = run_simulation(
                    [SimulationRequest(0.0, prompt_len, max_tokens, shared_prefix_len=min(16, prompt_len))],
                    policy=Policy.CHUNKED_PREFILL,
                    enable_prefix_cache=True,
                )
            finally:
                metrics.finish_running()
            metrics.record(
                generated_tokens=sim.total_generated_tokens,
                throughput=sim.throughput_tok_per_s,
                ttft_p95=sim.ttft_p95_ms,
                kv_util=sim.peak_kv_utilization,
                hit_rate=sim.prefix_cache_hit_rate,
                preemptions=sim.total_preemptions,
            )
            tokens = [
                "[paged-infer] ",
                f"scheduled {prompt_len} prompt tokens ",
                f"-> {sim.total_generated_tokens} decode tokens ",
                f"(throughput={sim.throughput_tok_per_s:.1f} tok/s, ",
                f"ttft_p95={sim.ttft_p95_ms:.1f} ms).",
            ]
            prompt_tok_count = sim.total_prompt_tokens
            gen_tok_count = sim.total_generated_tokens

            if not stream:
                self._send_json(
                    200,
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "".join(tokens)},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tok_count,
                            "completion_tokens": gen_tok_count,
                            "total_tokens": prompt_tok_count + gen_tok_count,
                        },
                    },
                )
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for tok in tokens:
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return ThreadingHTTPServer((host, port), Handler), metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="paged-infer OpenAI-compatible SSE server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    args = parser.parse_args()
    srv, _ = create_server(args.host, args.port)
    print(f"paged-infer OpenAI-compatible server listening on http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
