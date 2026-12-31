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

### Run in Front of Local SGLang / vLLM / Strata

```bash
# SGLang (default local port 30000)
uv run herlive-gateway serve \
  --backend sglang \
  --upstream-url http://127.0.0.1:30000/v1 \
  --model qwen4-35b-a3b \
  --vram-tier 32gb+ \
  --api-key "$HERLIVE_GATEWAY_API_KEY" \
  --port 8080

# vLLM (default local port 8000)
uv run herlive-gateway serve \
  --backend vllm \
  --upstream-url http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b \
  --vram-tier 24gb \
  --port 8080

# Strata (local /v1/responses passthrough with kv_compression)
uv run herlive-gateway serve \
  --backend strata \
  --upstream-url http://127.0.0.1:8081/v1 \
  --model qwen4-35b-a3b \
  --port 8080
```

Supported `--backend` values: `sglang`, `vllm`, `strata`, `openai_chat`, `openai_responses`.

### Run the Built-In Conformance & Latency Checker

```bash
uv run herlive-gateway check \
  --url http://127.0.0.1:8080/v1 \
  --model qwen4-35b-a3b \
  --api-key "$HERLIVE_GATEWAY_API_KEY"
```

---

## 5. Documentation

- [Full Specification: Live Responses Extension v1 (`docs/live-responses-v1.md`)](docs/live-responses-v1.md)
- [Docker Sidecar Example (`docker-compose.example.yml`)](docker-compose.example.yml)
