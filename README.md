# HerLive LLM Gateway

Standalone Python reference gateway and open wire specification for [**Live Responses Extension v1** (`live-responses/v1`)](docs/live-responses-v1.md) — a minimal, vendor-neutral extension to the OpenAI Responses API (`POST /v1/responses`) for real-time multimodal, voice, and computer-use agents.

---

## 1. Architecture at a Glance

`herlive-gateway` runs as a **lightweight sidecar process on the same host as your inference engine**. It intercepts and holds frozen-prefix state at the edge, then reconstructs the byte-identical prompt locally over `127.0.0.1` loopback (`< 0.3 ms`, zero WAN re-upload) against any standard local inference server:

```text
Real-Time Agent Client (e.g. HerLive on macOS / Windows / Linux)
  │
  │  WAN / LAN: POST /v1/responses (gzip + delta-only input + previous_response_id)
  │             GET  /v1/capabilities
  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  herlive-gateway (standalone Python process, e.g. 0.0.0.0:8080)         │
│  · Holds immutable frozen-prefix LRU + SHA-256 deduplicated image pool  │
│  · Reconstructs byte-identical full prompt locally                      │
│  · Translates Responses <-> Chat Completions & thinking dialects        │
└─────────────────────────────────────────────────────────────────────────┘
  │
  │  127.0.0.1 loopback (uncompressed, zero WAN overhead)
  ├─ --backend sglang / vllm / openai_chat  ──▶ POST /v1/chat/completions
  │    (reuses RadixAttention / APC + Multimodal Processor Cache natively)
  │
  └─ --backend strata / openai_responses    ──▶ POST /v1/responses
       (Strata additionally consumes prefix boundary & kv_compression)
```

> **For Inference Engines & Cloud LLM Providers**: If your engine or API gateway implements `live-responses/v1` natively, clients can talk to your `/v1/responses` endpoint **directly without running this sidecar**.

---

## 2. Exactly What `Live Responses Extension v1` Adds to OpenAI `/v1/responses`

Without these additive fields, a compliant server behaves **100% identically to standard OpenAI `/v1/responses`**. The extension adds only **3 surfaces**:

| Surface | Location | Purpose | Required Level |
| :--- | :--- | :--- | :--- |
| **1. Capability Discovery** | `GET /v1/capabilities` + Header `X-Live-Responses-Spec: 1` | Advertises which optional levels are supported so clients never send unsupported fields | Level 1 |
| **2. `prompt_cache`** | Top-level object in `POST /v1/responses` body | Marks the frozen prefix boundary (`prefix_items`) and restricts `store: true` snapshots to `prefix_only` (excluding volatile L3 tail & model `output`) | Level 1 (edge store) / Level 2 (engine KV pin) |
| **3. `kv_compression`** | Top-level object in `POST /v1/responses` body | Engine-agnostic intent for server-side visual/sliding-window KV eviction (`policy`, `keep_recent_images`, `keep_recent_tokens`, `retain_ratio`, `preserve_coherence`) | Level 3 (optional) |

### Wire Example: Turn 1 (Root) → Turn 2 (Delta)

**Turn 1 — Freeze `instructions + tools + input[0..1)` (exclude volatile `input[1]` and model `output`):**

```json
POST /v1/responses
{
  "model": "qwen4-35b-a3b",
  "store": true,
  "instructions": "Static L1 system prompt...",
  "tools": [ { "type": "function", "name": "click", "parameters": { ... } } ],
  "input": [
    { "type": "message", "role": "user", "content": [
      { "type": "input_text", "text": "Frame 1" },
      { "type": "input_image", "image_url": "data:image/jpeg;base64,..." }
    ]},
    { "type": "message", "role": "user", "content": "<system-reminder>Volatile L3</system-reminder>" }
  ],
  "prompt_cache": {
    "key": "session-01",
    "prefix_items": 1,
    "store_scope": "prefix_only"
  }
}
```

**Turn 2 — Send only delta items (omit `instructions` & `tools`, zero historical image re-upload):**

```json
POST /v1/responses
Content-Encoding: gzip
{
  "model": "qwen4-35b-a3b",
  "store": true,
  "previous_response_id": "resp_turn1_id",
  "input": [
    { "type": "message", "role": "user", "content": "Newly committed item" },
    { "type": "message", "role": "user", "content": "<system-reminder>Volatile L3-2</system-reminder>" }
  ],
  "prompt_cache": {
    "prefix_items": 1,
    "store_scope": "prefix_only"
  }
}
```

- On Turn 2, the server reconstructs `parent.frozen_items + delta_input`, inherits `instructions` & `tools` verbatim, advances the immutable snapshot to `abs_cut = len(parent.frozen_items) + 1`, and leaves `resp_turn1_id` intact so clients can branch/fork from earlier anchors on cancellation.
- If `previous_response_id` expired or was evicted, the server returns HTTP `404` with `error.code = "previous_response_not_found"`, and the client transparently falls back to a full cold root turn.

### Optional Level 3: Semantic `kv_compression`

Only sent when `GET /v1/capabilities` reports `"kv_compression": true`:

```json
"kv_compression": {
  "policy": "visual_priority",
  "keep_recent_images": 1,
  "keep_recent_tokens": 2048,
  "retain_ratio": 0.15,
  "preserve_coherence": true
}
```

- Engines map `policy` (`"off" | "sliding_window" | "visual_priority"`) to their own internal KV compression kernels without leaking vendor-specific algorithm names into the wire protocol.
- Legacy Strata fields (`strata_prefix`, `strata_evict`) remain accepted as fallback aliases.

---

## 3. Vendor Adoption Ladder

Providers and inference engines can adopt `live-responses/v1` incrementally:

1. **Level 1 (HTTP edge only, ~1 day)**: Implement `GET /v1/capabilities`, `store_scope: "prefix_only"` snapshot storage, `previous_response_id` delta reconstruction with omitted preamble inheritance, and `Content-Encoding: gzip`. Unlocks 95%+ WAN bandwidth reduction with zero model/kernel changes.
2. **Level 2 (KV cache boundary)**: Relocate engine KV checkpoints to `prompt_cache.prefix_items` so volatile L3 tails never pollute cached prefix trees.
3. **Level 3 (KV compression)**: Implement `kv_compression` (`visual_priority` / `sliding_window`) and set `capabilities.kv_compression = true`.

Any implementation can verify compliance in one command with `herlive-gateway check`.

---

## 4. Quick Start

> **Placement rule**: Always run `herlive-gateway` on the **same host** (`127.0.0.1` loopback) or a **same-LAN / same-VPC (`< 1 ms`)** node next to your inference engine. Running the gateway on your laptop over WAN defeats delta prefix caching because full historical images would still cross the network.

### Option A: Prebuilt Public Docker Image (Recommended — No Login Required)

```bash
# Linux GPU host (--network host gives zero-overhead 127.0.0.1 loopback; also works with same-LAN internal IPs)
docker run -d --name herlive-gateway --restart unless-stopped \
  --network host \
  -e HERLIVE_GATEWAY_HOST=127.0.0.1 \
  -e HERLIVE_GATEWAY_PORT=8080 \
  -e HERLIVE_GATEWAY_BACKEND=sglang \
  -e HERLIVE_GATEWAY_UPSTREAM_URL=http://127.0.0.1:30000/v1 \
  -e HERLIVE_GATEWAY_MODEL=qwen4-35b-a3b \
  -e HERLIVE_GATEWAY_VRAM_TIER=32gb+ \
  -e HERLIVE_GATEWAY_API_KEY="$(openssl rand -hex 24)" \
  ghcr.io/herlive/herlive-llm-gateway:latest
```

> On Docker Desktop (macOS/Windows) where `--network host` is unavailable, replace `--network host` with `-p 127.0.0.1:8080:8080` and point `HERLIVE_GATEWAY_UPSTREAM_URL` to `http://host.docker.internal:<port>/v1`.

### Option B: Python Sidecar (`uv` / `venv`)

```bash
# SGLang (default local port 30000)
uv run herlive-gateway serve \
  --host 127.0.0.1 \
  --port 8080 \
  --backend sglang \
  --upstream-url http://127.0.0.1:30000/v1 \
  --model qwen4-35b-a3b \
  --vram-tier 32gb+ \
  --api-key "$HERLIVE_GATEWAY_API_KEY"

# vLLM (default local port 8000)
uv run herlive-gateway serve \
  --host 127.0.0.1 \
  --port 8080 \
  --backend vllm \
  --upstream-url http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b \
  --vram-tier 24gb

# Strata (local /v1/responses passthrough; use port 8081 if Strata listens on 8080)
uv run herlive-gateway serve \
  --host 127.0.0.1 \
  --port 8081 \
  --backend strata \
  --upstream-url http://127.0.0.1:8080/v1 \
  --model qwen4-35b-a3b
```

Supported `--backend` values: `sglang`, `vllm`, `strata`, `openai_chat`, `openai_responses`.

### Upstream Engine Prerequisites & Dialect Controls

- **SGLang**: keep RadixAttention enabled (do not pass `--disable-radix-cache`); configure `--tool-call-parser` and `--reasoning-parser` matching your model.
- **vLLM**: enable `--enable-prefix-caching`, `--enable-auto-tool-choice`, `--tool-call-parser`, and `--reasoning-parser` (and keep Multimodal Processor Cache enabled).
- **Port & Auth**: pick a free port (avoid colliding with upstream or JupyterLab `8888`), keep `HERLIVE_GATEWAY_API_KEY` separate from `HERLIVE_GATEWAY_UPSTREAM_API_KEY`, and run under `systemd`/`tmux` on remote hosts.
- **Optional Dialect Overrides** (all configurable via env vars or CLI flags):
  - `HERLIVE_GATEWAY_THINKING_DIALECT`: `auto` (default), `qwen` (`chat_template_kwargs.enable_thinking`), `hybrid` (`enable_thinking` + `reasoning_effort` on thinking turns — preserves `low`/`medium`/`high` without sending invalid `none` to strict enums), `openai_effort`, `glm` (`thinking.type`), or `none`.
  - `HERLIVE_GATEWAY_TOOL_CHOICE_WHEN_THINKING`: `preserve` (default) or `auto` (downgrades `tool_choice="required"` to `"auto"` on thinking turns when vLLM/SGLang constrained decoding conflicts with `<think>`).
  - `HERLIVE_GATEWAY_TOOL_IMAGE_MODE`: `inline` (default for modern vLLM/SGLang) or `user_followup` (splits tool-result images into a follow-up `user` message after the tool batch for strict Chat Completions servers).
  - `HERLIVE_GATEWAY_UPSTREAM_EXTRA_JSON`: optional JSON object deep-merged into upstream payloads (e.g. `'{"chat_template_kwargs":{"thinking_budget":512}}'`).

### Run the Built-In Conformance & Latency Checker

```bash
uv run herlive-gateway check \
  --url http://127.0.0.1:8080/v1 \
  --model qwen4-35b-a3b \
  --api-key "$HERLIVE_GATEWAY_API_KEY"
```

Verifies all 7 checks (`capabilities`, `root_prefix_store`, `tool_call_vision`, `delta_gzip_chain`, `slow_reasoning_delta`, `multi_anchor_fork`, `stale_anchor_404`), upstream `cached_tokens` hits, and fast (`<= 1000 ms`) / slow (`<= 3000 ms`) latencies.

---

## 5. Documentation

- [Full Specification: Live Responses Extension v1 (`docs/live-responses-v1.md`)](docs/live-responses-v1.md)
- [Docker Sidecar Example (`docker-compose.example.yml`)](docker-compose.example.yml)
