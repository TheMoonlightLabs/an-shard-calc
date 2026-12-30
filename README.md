# ShardCalc

Distributed LLM & Edge Sharding Latency, Throughput, and Capacity Calculator built as a zero-dependency Cloudflare Worker.

## Endpoints
- `GET /` — Responsive dark/light web UI with Edge Swarm and GPU Cluster presets.
- `GET /health` — Returns `{"ok":true}`.
- `POST /api/calculate` — Computes per-shard RAM (weights + KV cache), memory-bound vs. network-bound decode latency, TTFT, aggregate tokens/sec, bottleneck classification, and a 1x–16x shard scaling curve.