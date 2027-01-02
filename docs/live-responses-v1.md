# Live Responses Extension v1 (`live-responses/v1`)

An open, vendor-neutral extension to the OpenAI Responses API (`POST /v1/responses`) designed for real-time multimodal, voice, and computer-use agents.

---

## 1. Motivation

Real-time interactive agents (continuous vision, full-duplex voice, desktop automation, live IDE copilots) share a structural prompt layout that standard stateless chat APIs and full-turn stateful APIs handle poorly:

```text
[ L1 Static System + Tools ] + [ L2 Frozen History (Images, Turns, Tool Calls) ] + [ L3 Volatile Context ]
|<-------------------------- Stable Prefix (0..prefix_items) ------------------->|<-- Ephemeral / Mutating -->|
```

1. **Volatile tails pollute caches**: Standard `store: true` snapshots the entire `input` plus generated `output`. In real-time agents, trailing items carry ephemeral live state (timestamps, cursor coordinates, open ASR partials, speculative frames) and generated turns may be preempted or cancelled before committing.
2. **Re-uploading historical images dominates latency**: Re-sending 10–30 historical screenshots over WAN on every 500 ms decision cycle creates multi-megabyte uploads and jitter even when the inference engine has KV-cache hits.
3. **Engine-specific knobs fragment clients**: Different inference engines expose incompatible cache, thinking, and KV-compression fields.

**Live Responses Extension v1** solves all three with minimal, strictly additive extensions to `POST /v1/responses` plus a read-only `GET /v1/capabilities` discovery endpoint. Without these fields, a compliant server retains 100% standard OpenAI Responses API behavior.

---

## 2. Adoption Levels

Servers and gateways may implement the specification incrementally and advertise supported capabilities via `GET /v1/capabilities`:

| Level | Capabilities | What It Unlocks |
| :--- | :--- | :--- |
| **Level 1 — Prefix-Anchored Delta Transport** | `prefix_only_store`, `omit_inherited_preamble`, `request_gzip` | Pure HTTP/gateway layer; zero inference engine changes required. Eliminates WAN re-upload of historical images and preamble while preserving byte-identical prefixes for SGLang RadixAttention and vLLM APC. |
| **Level 2 — Engine Prefix Boundary Hint** | `prefix_boundary_hint` | Inference engine relocates its KV/GDN checkpoint to `prompt_cache.prefix_items` and suppresses volatile tail checkpoints. |
| **Level 3 — Engine KV Compression** | `kv_compression` | Engine performs server-side visual-priority or sliding-window KV eviction/coherence restoration (`policy`, `keep_recent_images`, `keep_recent_tokens`, `retain_ratio`, `preserve_coherence`). |

---

## 3. Capability Discovery (`GET /v1/capabilities`)

Compliant servers SHOULD expose `GET /v1/capabilities` (using the same authentication policy as `GET /v1/models`) and SHOULD emit the response header `X-Live-Responses-Spec: 1` on `/v1/capabilities` and `/v1/responses`. Servers that accept gzip-compressed request bodies SHOULD also advertise `Accept-Encoding: gzip` (RFC 7694).

### Response Schema

```json
{
  "spec": "live-responses/v1",
  "endpoint": "/v1/responses",
  "capabilities": {
    "prefix_only_store": true,
    "prefix_boundary_hint": false,
    "request_gzip": true,
    "kv_compression": false,
    "omit_inherited_preamble": true
  },
  "reasoning_efforts": ["none", "low", "medium", "high"],
  "backend": {
    "engine": "sglang",
    "model": "qwen4-35b-a3b",
    "vram_tier": "32gb+"
  },
  "recommended_context": {
    "eviction_mode": "client_compaction",
    "max_l2_images": 16,
    "max_live_image_dim": 1920
  }
}
```

- `spec`: MUST equal `"live-responses/v1"`.
- `endpoint`: Canonical Responses endpoint path (default `"/v1/responses"`).
- `capabilities`: Boolean feature map. Clients MUST NOT send `kv_compression` unless `capabilities.kv_compression` is `true` (or explicitly configured by the user).
- `reasoning_efforts`: Supported `reasoning.effort` values.
- `backend` and `recommended_context`: Optional advisory metadata for automatic client sizing.

---

## 4. Request Extensions (`POST /v1/responses`)

### 4.1 `prompt_cache`

```json
{
  "model": "qwen4-35b-a3b",
  "store": true,
  "previous_response_id": "resp_abc123",
  "input": [ "...delta frozen items...", "...volatile L3 items..." ],
  "prompt_cache": {
    "key": "session-01",
    "prefix_items": 2,
    "store_scope": "prefix_only",
    "retention": "in_memory"
  }
}
```

| Field | Type | Default | Semantics |
| :--- | :--- | :--- | :--- |
| `key` | `string` (max 64 chars) | omitted | Optional sticky routing / session cache affinity key. |
| `prefix_items` | `integer >= 0` | omitted | Number of leading items in `input` belonging to the frozen prefix. Must satisfy `0 <= prefix_items < len(input)` (at least one trailing volatile item MUST remain). On Turn 1 with non-empty `instructions`, `prefix_items: 0` freezes `instructions + tools` before `input[0]`. |
| `store_scope` | `"full" \| "prefix_only"` | `"full"` | `"full"` preserves standard OpenAI `input + output` storage. `"prefix_only"` restricts the stored snapshot for `store: true` strictly to `instructions + tools + reconstructed_input[0..abs_prefix_items)`, excluding volatile tail items and model `output`. |
| `retention` | `"in_memory" \| "24h"` | `"in_memory"` | Advisory retention hint for the server's prefix snapshot store. |

#### Delta Chaining (`previous_response_id` + `store_scope: "prefix_only"`)

1. **Parent Reconstruction**: When `previous_response_id` is present, the server resolves the stored `PrefixSnapshot` (`parent`) and reconstructs `full_input = parent.frozen_items + delta_input`.
2. **Relative Boundary**: On delta requests, `prompt_cache.prefix_items` is **relative to `delta_input`** (`0 <= rel_cut < len(delta_input)`). The absolute frozen boundary on `full_input` is `abs_cut = len(parent.frozen_items) + rel_cut`.
3. **Preamble Inheritance**: On delta requests, `instructions` and `tools` MAY be omitted (or `null`) to inherit `parent.instructions` and `parent.tools` verbatim. If supplied, they MUST match the parent snapshot or fail with HTTP `400`.
4. **Snapshot Creation**: When `store: true` and `store_scope == "prefix_only"`, the server stores a new immutable snapshot `(instructions, tools, full_input[0..abs_cut])` under the response's `id` and returns `"store": true`. If storage is disabled or the snapshot exceeds server memory limits, the server MUST return `"store": false`.
5. **Multi-Anchor Forking**: Stored snapshots MUST be immutable and non-destructive on read so a client can maintain an LRU set of ancestor `response_id` anchors and cleanly branch from an earlier parent if an optimistic turn is cancelled or invalidated.
6. **Error Codes**:
   - Unknown, evicted, expired, or model-mismatched `previous_response_id`: HTTP `404` with `error.code = "previous_response_not_found"`, `error.param = "previous_response_id"`.
   - `previous_response_id` sent to a stateless server: HTTP `400` with `error.code = "unsupported_parameter"`, `error.param = "previous_response_id"`.
   - Invalid `prompt_cache` shape or out-of-range `prefix_items`: HTTP `400` with `error.type = "invalid_request_error"`.

### 4.2 `kv_compression`

```json
"kv_compression": {
  "policy": "visual_priority",
  "keep_recent_images": 1,
  "keep_recent_tokens": 2048,
  "retain_ratio": 0.15,
  "preserve_coherence": true,
  "engine_options": {}
}
```

| Field | Type | Bounds | Semantics |
| :--- | :--- | :--- | :--- |
| `policy` | `"off" \| "sliding_window" \| "visual_priority"` | required | Compression strategy intent. `"off"` disables eviction; `"sliding_window"` retains sink + recent tokens; `"visual_priority"` aggressively compresses older visual KV blocks while preserving text and recent frames. |
| `keep_recent_images` | `integer` | `0..32` | Number of most recent visual frames protected from eviction. |
| `keep_recent_tokens` | `integer` | `64..262144` | Trailing token window protected from eviction. |
| `retain_ratio` | `number` | `0.0..1.0` | Target fraction of evictable KV blocks retained. |
| `preserve_coherence` | `boolean` | optional | Requests boundary/seam coherence restoration after eviction (e.g., ReSink in Strata). |
| `engine_options` | `object` | optional | Engine-specific experimental pass-through options; unknown keys MUST be ignored by other engines. |

---

## 5. Response Metadata

In `response.completed`, `response.incomplete`, and non-streaming `POST /v1/responses` JSON bodies, servers supporting `live-responses/v1` MAY include `prompt_cache_status`:

```json
"prompt_cache_status": {
  "store_scope": "prefix_only",
  "stored_prefix_items": 28,
  "inherited_items": 26,
  "kv_compression_applied": false
}
```

Standard `usage.input_tokens_details.cached_tokens` SHOULD accurately report KV/prefix cache hits from the underlying engine.

---

## 6. Compression & Prewarming

- **Request Compression**: Clients MAY send `Content-Encoding: gzip` on `POST /v1/responses` once the server advertises `Accept-Encoding: gzip` or `capabilities.request_gzip: true`. Servers MUST enforce a decompressed payload size ceiling (HTTP `413` on overflow) and reject malformed streams with HTTP `400`.
- **Protocol-Uniform Prewarming**: Clients prewarm a new frozen prefix epoch by sending `[...frozen_items, {"role": "user", "content": "."}]` with `prompt_cache: {"prefix_items": len(frozen_items), "store_scope": "prefix_only"}` and `max_output_tokens: 1`. No custom prewarm endpoint is required.

---

## 7. Legacy Compatibility Aliases

Servers transitioning from earlier Strata-specific HerLive deployments SHOULD accept legacy fields when their canonical counterparts are absent:

| Legacy Field | Canonical `live-responses/v1` Equivalent |
| :--- | :--- |
| `strata_prefix: {"input_items": K}` or `{"messages": K}` | `prompt_cache: {"prefix_items": K, "store_scope": "prefix_only"}` |
| `strata_evict: {"mode": "vis_qsa_snap" \| "vis_snapkv", "keep_vis": V, "window_tokens": W, "keep_ratio": R, "resink": B}` | `kv_compression: {"policy": "visual_priority", "keep_recent_images": V, "keep_recent_tokens": W, "retain_ratio": R, "preserve_coherence": B}` |
| `strata_evict: {"mode": "window", ...}` | `kv_compression: {"policy": "sliding_window", ...}` |

If both a canonical field and its legacy alias are present, the canonical field takes precedence.
