"""Bounded LRU+TTL frozen-prefix snapshot store with content-addressed image interning."""

from __future__ import annotations

import collections
import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from herlive_gateway.protocol import (
    PromptCacheSpec,
    ResponsesError,
    new_id,
    normalize_input_items,
    parse_prompt_cache,
)

DEFAULT_MAX_ENTRIES = 256
DEFAULT_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_TTL_S = 1800.0


def _approx_non_image_bytes(obj: Any, interned_ids: set[int]) -> int:
    """Estimate memory footprint excluding already-interned data URL strings."""
    total = 0
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            if id(cur) not in interned_ids:
                total += len(cur)
        elif isinstance(cur, (bytes, bytearray)):
            total += len(cur)
        elif isinstance(cur, dict):
            total += 32 * len(cur)
            for k, v in cur.items():
                stack.append(k)
                stack.append(v)
        elif isinstance(cur, (list, tuple)):
            total += 8 * len(cur)
            stack.extend(cur)
        else:
            total += 16
    return total


def _intern_item_images(
    item: dict[str, Any],
    intern_fn: Callable[[str], tuple[str, str]],
) -> tuple[dict[str, Any], set[str]]:
    """Return a shallow-cloned item whose `data:` image URLs are interned by SHA-256."""
    hashes: set[str] = set()
    cloned = dict(item)
    for field_name in ("content", "output"):
        parts = cloned.get(field_name)
        if not isinstance(parts, list):
            continue
        new_parts: list[Any] = []
        changed = False
        for part in parts:
            if not isinstance(part, dict) or part.get("type") not in ("input_image", "image_url"):
                new_parts.append(part)
                continue
            url = part.get("image_url")
            if isinstance(url, str) and url.startswith("data:"):
                canonical_url, digest = intern_fn(url)
                hashes.add(digest)
                new_part = dict(part)
                new_part["image_url"] = canonical_url
                new_parts.append(new_part)
                changed = True
            elif (
                isinstance(url, dict)
                and isinstance(url.get("url"), str)
                and url["url"].startswith("data:")
            ):
                canonical_url, digest = intern_fn(url["url"])
                hashes.add(digest)
                new_part = dict(part)
                new_url_dict = dict(url)
                new_url_dict["url"] = canonical_url
                new_part["image_url"] = new_url_dict
                new_parts.append(new_part)
                changed = True
            else:
                new_parts.append(part)
        if changed:
            cloned[field_name] = new_parts
    return cloned, hashes


@dataclass(frozen=True)
class PrefixSnapshot:
    """Immutable frozen-prefix anchor (never includes volatile L3 items or assistant output)."""

    response_id: str
    model: str
    instructions: Any
    tools: tuple[dict[str, Any], ...]
    frozen_items: tuple[dict[str, Any], ...]
    image_hashes: frozenset[str]
    created_at: float
    meta_bytes: int


@dataclass(frozen=True)
class PrefixResolution:
    """Resolved request after expanding `previous_response_id` and computing frozen cut."""

    req: dict[str, Any]
    prompt_cache: PromptCacheSpec | None
    parent_id: str | None
    parent_snapshot: PrefixSnapshot | None
    inherited_items: int
    abs_prefix_items: int | None
    delta_frozen_items: tuple[dict[str, Any], ...]
    wants_store: bool


class PrefixSnapshotStore:
    """Thread-safe LRU+TTL frozen-prefix store with content-addressed image deduplication."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_bytes: int = DEFAULT_MAX_BYTES,
        ttl_s: float = DEFAULT_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.enabled = enabled
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1024, int(max_bytes))
        self.ttl_s = max(1.0, float(ttl_s))
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: collections.OrderedDict[str, tuple[PrefixSnapshot, float]] = (
            collections.OrderedDict()
        )
        # digest -> [canonical_data_url_str, refcount, byte_len]
        self._blobs: dict[str, list[Any]] = {}
        self._meta_bytes = 0
        self._blob_bytes = 0

    def now(self) -> float:
        return self._clock()

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._meta_bytes + self._blob_bytes

    @property
    def blob_count(self) -> int:
        with self._lock:
            return len(self._blobs)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _intern_blob_locked(self, data_url: str) -> tuple[str, str]:
        digest = hashlib.sha256(data_url.encode("ascii", errors="ignore")).hexdigest()
        existing = self._blobs.get(digest)
        if existing is not None:
            return existing[0], digest
        return data_url, digest

    def _evict_expired_locked(self, now: float) -> None:
        expired = [rid for rid, (_, exp) in self._entries.items() if exp <= now]
        for rid in expired:
            self._remove_locked(rid)

    def _remove_locked(self, response_id: str) -> None:
        removed = self._entries.pop(response_id, None)
        if removed is None:
            return
        snap, _ = removed
        self._meta_bytes -= snap.meta_bytes
        for digest in snap.image_hashes:
            entry = self._blobs.get(digest)
            if entry is None:
                continue
            entry[1] -= 1
            if entry[1] <= 0:
                self._blob_bytes -= entry[2]
                del self._blobs[digest]

    def get(self, response_id: str, *, model: str) -> PrefixSnapshot:
        with self._lock:
            now = self.now()
            self._evict_expired_locked(now)
            record = self._entries.get(response_id)
            if record is None:
                raise ResponsesError(
                    f"previous_response_id '{response_id}' was not found or expired",
                    "previous_response_id",
                    "previous_response_not_found",
                    status=404,
                )
            snap, _ = record
            if model and snap.model and snap.model != model:
                raise ResponsesError(
                    f"previous_response_id '{response_id}' belongs to model "
                    f"'{snap.model}', not '{model}'",
                    "previous_response_id",
                    "previous_response_not_found",
                    status=404,
                )
            # Refresh LRU position and sliding TTL without mutating the snapshot.
            self._entries.move_to_end(response_id)
            self._entries[response_id] = (snap, now + self.ttl_s)
            return snap

    def prepare_snapshot(
        self,
        *,
        model: str,
        instructions: Any,
        tools: tuple[dict[str, Any], ...],
        parent: PrefixSnapshot | None,
        delta_frozen_items: tuple[dict[str, Any], ...],
    ) -> tuple[PrefixSnapshot, dict[str, str]] | None:
        """Construct an immutable snapshot candidate and collect any newly seen image blobs."""
        if not self.enabled:
            return None
        new_blobs: dict[str, str] = {}
        interned_ids: set[int] = set()
        frozen_list: list[dict[str, Any]] = list(parent.frozen_items) if parent else []
        all_hashes: set[str] = set(parent.image_hashes) if parent else set()

        with self._lock:

            def _intern(url: str) -> tuple[str, str]:
                canonical, digest = self._intern_blob_locked(url)
                if digest not in self._blobs and digest not in new_blobs:
                    new_blobs[digest] = canonical
                interned_ids.add(id(canonical))
                return canonical, digest

            cloned_delta: list[dict[str, Any]] = []
            for item in delta_frozen_items:
                cloned, item_hashes = _intern_item_images(item, _intern)
                cloned_delta.append(cloned)
                frozen_list.append(cloned)
                all_hashes.update(item_hashes)

            # Account only incremental metadata bytes for delta items + preamble.
            meta_bytes = (
                _approx_non_image_bytes(cloned_delta, interned_ids)
                if parent is not None
                else _approx_non_image_bytes((instructions, tools, cloned_delta), interned_ids)
            )
            added_blob_bytes = sum(len(v) for v in new_blobs.values())
            if meta_bytes + added_blob_bytes > self.max_bytes:
                return None

            snap = PrefixSnapshot(
                response_id=new_id("resp"),
                model=model,
                instructions=parent.instructions if parent is not None else instructions,
                tools=parent.tools if parent is not None else tools,
                frozen_items=tuple(frozen_list),
                image_hashes=frozenset(all_hashes),
                created_at=self.now(),
                meta_bytes=meta_bytes,
            )
            return snap, new_blobs

    def put(
        self,
        snap: PrefixSnapshot,
        new_blobs: dict[str, str],
        *,
        keep_id: str | None = None,
    ) -> bool:
        """Commit a prepared snapshot into the LRU cache, protecting `keep_id` if possible."""
        if not self.enabled:
            return False
        with self._lock:
            now = self.now()
            self._evict_expired_locked(now)
            for digest, url in new_blobs.items():
                if digest not in self._blobs:
                    self._blobs[digest] = [url, 0, len(url)]
                    self._blob_bytes += len(url)
            for digest in snap.image_hashes:
                entry = self._blobs.get(digest)
                if entry is not None:
                    entry[1] += 1
            self._entries[snap.response_id] = (snap, now + self.ttl_s)
            self._entries.move_to_end(snap.response_id)
            self._meta_bytes += snap.meta_bytes

            protected = {snap.response_id}
            if keep_id:
                protected.add(keep_id)
            while len(self._entries) > self.max_entries or (
                self._meta_bytes + self._blob_bytes > self.max_bytes and len(self._entries) > 1
            ):
                victim = next((rid for rid in self._entries if rid not in protected), None)
                if victim is None:
                    victim = next((rid for rid in self._entries if rid != snap.response_id), None)
                if victim is None:
                    break
                self._remove_locked(victim)
            return True


def resolve_prefix_request(
    req: dict[str, Any],
    store: PrefixSnapshotStore,
    model: str,
) -> PrefixResolution:
    """Resolve `previous_response_id` + `prompt_cache` into a full logical Responses request."""
    pc = parse_prompt_cache(req)
    prev_id = req.get("previous_response_id")
    wants_store = req.get("store") is True and store.enabled

    if isinstance(prev_id, str) and prev_id:
        if not store.enabled:
            raise ResponsesError(
                "this gateway has prefix storage disabled (stateless): send full input",
                "previous_response_id",
                "unsupported_parameter",
            )
        parent = store.get(prev_id, model=model)

        # Delta requests may omit instructions/tools to inherit verbatim from parent.
        if "instructions" in req and req["instructions"] is not None:
            if req["instructions"] != parent.instructions:
                raise ResponsesError(
                    "instructions must match the stored prefix snapshot (or be omitted to inherit)",
                    "instructions",
                )
        eff_instructions = parent.instructions

        if "tools" in req and req["tools"] is not None:
            if list(req["tools"]) != list(parent.tools):
                raise ResponsesError(
                    "tools must match the stored prefix snapshot (or be omitted to inherit)",
                    "tools",
                )
        eff_tools = list(parent.tools)

        delta_items = normalize_input_items(req)
        if not delta_items:
            raise ResponsesError(
                "input must contain at least one item when using previous_response_id",
                "input",
            )

        if pc is None or pc.prefix_items is None:
            if wants_store:
                raise ResponsesError(
                    'prompt_cache: {"prefix_items": K, "store_scope": "prefix_only"} is required '
                    "with store=true and previous_response_id",
                    "prompt_cache",
                )
            rel_cut = 0
        else:
            if wants_store and pc.store_scope != "prefix_only":
                raise ResponsesError(
                    'prompt_cache.store_scope must be "prefix_only" when chaining with store=true',
                    "prompt_cache.store_scope",
                )
            rel_cut = pc.prefix_items
            if rel_cut >= len(delta_items):
                raise ResponsesError(
                    f"prompt_cache.prefix_items={rel_cut} must be less than delta input length "
                    f"({len(delta_items)})",
                    "prompt_cache.prefix_items",
                )

        full_input = list(parent.frozen_items) + delta_items
        abs_cut = len(parent.frozen_items) + rel_cut
        effective_pc = (
            pc.to_canonical_dict(prefix_items_override=abs_cut)
            if pc is not None
            else {"prefix_items": abs_cut, "store_scope": "prefix_only"}
        )
        effective_req = {
            **req,
            "instructions": eff_instructions,
            "tools": eff_tools,
            "input": full_input,
            "prompt_cache": effective_pc,
        }
        effective_req.pop("strata_prefix", None)
        delta_frozen = tuple(delta_items[:rel_cut]) if (wants_store and rel_cut > 0) else ()
        return PrefixResolution(
            req=effective_req,
            prompt_cache=pc,
            parent_id=prev_id,
            parent_snapshot=parent,
            inherited_items=len(parent.frozen_items),
            abs_prefix_items=abs_cut,
            delta_frozen_items=delta_frozen,
            wants_store=wants_store,
        )

    items = normalize_input_items(req)
    if pc is not None and pc.prefix_items is not None:
        if pc.prefix_items >= len(items):
            raise ResponsesError(
                f"prompt_cache.prefix_items={pc.prefix_items} must be less than input length "
                f"({len(items)})",
                "prompt_cache.prefix_items",
            )
        if wants_store and pc.store_scope == "prefix_only":
            return PrefixResolution(
                req={**req, "input": items},
                prompt_cache=pc,
                parent_id=None,
                parent_snapshot=None,
                inherited_items=0,
                abs_prefix_items=pc.prefix_items,
                delta_frozen_items=tuple(items[: pc.prefix_items]),
                wants_store=True,
            )
        return PrefixResolution(
            req={**req, "input": items},
            prompt_cache=pc,
            parent_id=None,
            parent_snapshot=None,
            inherited_items=0,
            abs_prefix_items=pc.prefix_items,
            delta_frozen_items=(),
            wants_store=False,
        )

    return PrefixResolution(
        req={**req, "input": items},
        prompt_cache=pc,
        parent_id=None,
        parent_snapshot=None,
        inherited_items=0,
        abs_prefix_items=None,
        delta_frozen_items=(),
        wants_store=False,
    )
