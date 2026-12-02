"""Zero-dependency OpenAI-compatible SSE Streaming Server & Prometheus /metrics endpoint for paged-infer."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any, Dict, Tuple

from .engine import Policy, SimulationRequest, run_simulation


class MetricsState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.tokens_generated_total = 0
        self.last_throughput_tok_s = 0.0
        self.last_ttft_p95_ms = 0.0
        self.last_kv_util = 0.0
        self.last_prefix_hit_rate = 0.0

    def record(self, generated_tokens: int, throughput: float, ttft_p95: float, kv_util: float, hit_rate: float) -> None:
        with self._lock:
            self.requests_total += 1
            self.tokens_generated_total += generated_tokens
            self.last_throughput_tok_s = throughput
            self.last_ttft_p95_ms = ttft_p95
            self.last_kv_util = kv_util
            self.last_prefix_hit_rate = hit_rate

    def render_prometheus(self) -> str:
        with self._lock:
            return "\n".join(
                [
                    "# HELP paged_infer_requests_total Total chat completion requests served.",
                    "# TYPE paged_infer_requests_total counter",
                    f"paged_infer_requests_total {self.requests_total}",
                    "# HELP paged_infer_tokens_generated_total Total tokens generated.",
                    "# TYPE paged_infer_tokens_generated_total counter",
                    f"paged_infer_tokens_generated_total {self.tokens_generated_total}",
                    "# HELP paged_infer_throughput_tok_per_sec Latest C++17 scheduler throughput.",
                    "# TYPE paged_infer_throughput_tok_per_sec gauge",
                    f"paged_infer_throughput_tok_per_sec {self.last_throughput_tok_s:.2f}",
                    "# HELP paged_infer_ttft_p95_ms Latest p95 time-to-first-token in milliseconds.",
                    "# TYPE paged_infer_ttft_p95_ms gauge",
                    f"paged_infer_ttft_p95_ms {self.last_ttft_p95_ms:.2f}",
                    "# HELP paged_infer_kv_utilization_ratio Latest peak KV-cache utilization ratio.",
                    "# TYPE paged_infer_kv_utilization_ratio gauge",
                    f"paged_infer_kv_utilization_ratio {self.last_kv_util:.4f}",
                    "# HELP paged_infer_prefix_cache_hit_ratio Latest automatic prefix cache hit ratio.",
                    "# TYPE paged_infer_prefix_cache_hit_ratio gauge",
                    f"paged_infer_prefix_cache_hit_ratio {self.last_prefix_hit_rate:.4f}",
                    "",
                ]
            )


def create_server(host: str = "127.0.0.1", port: int = 8080) -> Tuple[ThreadingHTTPServer, MetricsState]:
    metrics = MetricsState()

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
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "engine": "paged-infer-cpp17"})
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": "paged-infer-sim", "object": "model", "owned_by": "tyfuser"}],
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

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            messages = req.get("messages", [])
            prompt_text = " ".join(m.get("content", "") for m in messages)
            prompt_len = max(16, len(prompt_text.split()) * 2)
            max_tokens = min(int(req.get("max_tokens", 16)), 128)
            stream = bool(req.get("stream", False))

            sim = run_simulation(
                [SimulationRequest(0.0, prompt_len, max_tokens, shared_prefix_len=min(16, prompt_len))],
                policy=Policy.CHUNKED_PREFILL,
                enable_prefix_cache=True,
            )
            metrics.record(
                generated_tokens=sim.total_generated_tokens,
                throughput=sim.throughput_tok_per_s,
                ttft_p95=sim.ttft_p95_ms,
                kv_util=sim.peak_kv_utilization,
                hit_rate=sim.prefix_cache_hit_rate,
            )

            tokens = [
                f"[paged-infer] ",
                f"scheduled {prompt_len} prompt tokens ",
                f"-> {sim.total_generated_tokens} decode tokens ",
                f"(throughput={sim.throughput_tok_per_s:.1f} tok/s, ",
                f"ttft_p95={sim.ttft_p95_ms:.1f} ms).",
            ]
            created = int(time.time())
            completion_id = f"chatcmpl-pi-{created}"

            if not stream:
                self._send_json(
                    200,
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": req.get("model", "paged-infer-sim"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "".join(tokens)},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": sim.total_prompt_tokens,
                            "completion_tokens": sim.total_generated_tokens,
                            "total_tokens": sim.total_prompt_tokens + sim.total_generated_tokens,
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
                    "model": req.get("model", "paged-infer-sim"),
                    "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return ThreadingHTTPServer((host, port), Handler), metrics


if __name__ == "__main__":
    srv, _ = create_server("0.0.0.0", 8080)
    print("paged-infer OpenAI-compatible server listening on http://0.0.0.0:8080")
    srv.serve_forever()
