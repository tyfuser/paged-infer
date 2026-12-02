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

        # 1. Health check
        with urlopen(f"http://127.0.0.1:{port}/health") as resp:
            assert resp.status == 200
            assert json.loads(resp.read())["engine"] == "paged-infer-cpp17"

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

        # 3. Prometheus metrics reflect the served request
        with urlopen(f"http://127.0.0.1:{port}/metrics") as resp:
            assert resp.status == 200
            prom = resp.read().decode("utf-8")
            assert "paged_infer_requests_total 1" in prom
            assert "paged_infer_tokens_generated_total 24" in prom
    finally:
        server.shutdown()
        server.server_close()
