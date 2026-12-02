"""Integration tests for Python <-> C++17 native paged-infer bindings."""
from paged_infer import Policy, SimulationRequest, run_simulation


def _build_requests():
    return [
        SimulationRequest(
            arrival_time_ms=i * 10.0,
            prompt_len=256 + (i % 4) * 32,
            max_new_tokens=24 + (i % 3) * 24,
            shared_prefix_len=192,
        )
        for i in range(32)
    ]


def test_chunked_prefill_with_prefix_cache_beats_static_batching():
    reqs = _build_requests()
    static_res = run_simulation(
        reqs, policy=Policy.STATIC_BATCHING, enable_prefix_cache=False
    )
    chunked_res = run_simulation(
        reqs, policy=Policy.CHUNKED_PREFILL, enable_prefix_cache=True
    )

    assert static_res.completed_requests == 32
    assert chunked_res.completed_requests == 32
    assert chunked_res.throughput_tok_per_s > static_res.throughput_tok_per_s
    assert chunked_res.ttft_p95_ms < static_res.ttft_p95_ms
    assert chunked_res.prefix_cache_hit_rate > 0.5
