"""End-to-end tests for OpenAI-compatible SSE server and Prometheus /metrics."""
import json
import threading
from urllib.request import Request, urlopen

from paged_infer.server import create_server


def test_openai_compatible_sse_and_prometheus_metrics():
    server, _ = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 0. Built-in Live Web Console
        with urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "paged-infer" in html and "Stream Completion" in html

        # 1. Health check & models list report simulation mode honestly
        with urlopen(f"http://127.0.0.1:{port}/health") as resp:
            assert resp.status == 200
            health = json.loads(resp.read())
            assert health["engine"] == "paged-infer-cpp17"
            assert health["mode"] == "simulation"

        with urlopen(f"http://127.0.0.1:{port}/v1/models") as resp:
            assert resp.status == 200
            models = json.loads(resp.read())
            assert models["mode"] == "simulation"

        # 2. Streaming SSE completion
        body = json.dumps(
            {
                "model": "paged-infer-sim",
                "messages": [{"role": "user", "content": "Explain PagedAttention and Chunked Prefill"}],
                "max_tokens": 24,
                "stream": True,
            }
        ).encode("utf-8")
        req = Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            assert resp.status == 200
            sse_text = resp.read().decode("utf-8")
            assert "data: [DONE]" in sse_text
            assert "paged-infer" in sse_text

        # 3. Prometheus metrics reflect the served request and match kvtop contract
        with urlopen(f"http://127.0.0.1:{port}/metrics") as resp:
            assert resp.status == 200
            prom = resp.read().decode("utf-8")
            assert "paged_infer_requests_total 1" in prom
            assert "paged_infer_requests_running 0" in prom
            assert "paged_infer_requests_waiting 0" in prom
            assert "paged_infer_preemptions_total " in prom
            assert "paged_infer_kv_cache_utilization " in prom
            assert "paged_infer_prefix_cache_hit_ratio " in prom
            assert "paged_infer_tokens_generated_total 24" in prom
    finally:
        server.shutdown()
        server.server_close()


def test_native_qwen_server_mode_and_sse_streaming(tmp_path):
    from paged_infer.qwen import QwenEngine
    from test_qwen_engine import _write_synthetic_qwen

    model_path, tok_path = _write_synthetic_qwen(tmp_path, quant="q8_0")
    # Map printable ASCII single-byte tokens so encode_chat() produces non-special tokens
    vocab = {chr(33 + i): i for i in range(90)}
    vocab.update({f"t{i}": i for i in range(90, 127) if i != 124})
    tok_path.write_text(
        json.dumps(
            {
                "model": {"vocab": vocab, "merges": []},
                "added_tokens": [
                    {"id": 124, "content": "<|im_start|>", "special": True},
                    {"id": 127, "content": "<|im_end|>", "special": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    eng = QwenEngine(model_path, tok_path, block_size=16, enable_prefix_cache=True, num_threads=2)
    server, _ = create_server("127.0.0.1", 0, qwen_engine=eng)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/health") as resp:
            health = json.loads(resp.read())
            assert health["mode"] == "native_qwen"

        body = json.dumps(
            {
                "model": "paged-infer-qwen",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 5,
                "stream": True,
            }
        ).encode("utf-8")
        req = Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            assert resp.status == 200
            sse_text = resp.read().decode("utf-8")
            assert "chat.completion.chunk" in sse_text
            assert "data: [DONE]" in sse_text

        # Second request reuses cached system-prompt prefix blocks
        with urlopen(req) as resp:
            assert resp.status == 200
            assert "data: [DONE]" in resp.read().decode("utf-8")

        # Prometheus /metrics must report real kv_manager utilization & prefix hit ratio (not hardcoded 0.0)
        with urlopen(f"http://127.0.0.1:{port}/metrics") as resp:
            assert resp.status == 200
            prom = resp.read().decode("utf-8")
            metrics_map = {}
            for line in prom.splitlines():
                if line and not line.startswith("#"):
                    k, v = line.split(" ", 1)
                    metrics_map[k] = float(v)
            assert metrics_map["paged_infer_requests_total"] == 2.0
            assert metrics_map["paged_infer_requests_running"] == 0.0
            assert metrics_map["paged_infer_requests_waiting"] == 0.0
            assert metrics_map["paged_infer_preemptions_total"] == 0.0
            assert 0.0 < metrics_map["paged_infer_kv_cache_utilization"] <= 1.0
            assert 0.0 < metrics_map["paged_infer_prefix_cache_hit_ratio"] <= 1.0
    finally:
        server.shutdown()
        server.server_close()
        eng.close()
