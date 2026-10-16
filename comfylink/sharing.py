"""Owner-published workflow snapshots and fail-closed shared execution checks."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
from pathlib import Path

from .config import _state_path

MAX_CATALOG_BYTES = 16 * 1024 * 1024
_TEXT_NODES = {"CLIPTextEncode", "CLIPTextEncodeSDXL", "CLIPTextEncodeSDXLRefiner"}


def _catalog_path(backend_id: str) -> Path:
    name = hashlib.sha256((_state_path().name+"\0"+backend_id).encode()).hexdigest()
    return _state_path().parent / "shared_workflows" / (name + ".json")


def save_catalog(backend_id: str, manifest: dict, blobs: dict) -> None:
    """Commit only after all remote uploads succeeded; never trust an App graph."""
    ready = {x.get("id") for x in manifest.get("workflows", [])
             if isinstance(x, dict) and x.get("status") == "ready"}
    data = json.dumps({key: value for key, value in blobs.items() if key in ready}).encode()
    if len(data) > MAX_CATALOG_BYTES:
        raise ValueError("shared workflow catalog too large")
    target = _catalog_path(backend_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_bytes(data)
    os.chmod(temporary, 0o600)
    temporary.replace(target)


def read_catalog(backend_id: str) -> dict:
    try:
        with _catalog_path(backend_id).open("rb") as handle:
            data = handle.read(MAX_CATALOG_BYTES + 1)
        if len(data) > MAX_CATALOG_BYTES:
            return {}
        value = json.loads(data)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def matches_template(prompt: dict, template: dict, object_info: dict,
                     input_slots: set[tuple[str, str]]) -> bool:
    if not isinstance(template, dict) or prompt.keys() != template.keys():
        return False
    for node_id, node in prompt.items():
        base = template[node_id]
        if not isinstance(node, dict) or not isinstance(base, dict):
            return False
        cls = base.get("class_type")
        if node.get("class_type") != cls or set(node) - {"class_type", "inputs", "_meta"}:
            return False
        values, original = node.get("inputs"), base.get("inputs")
        if not isinstance(values, dict) or not isinstance(original, dict) or values.keys() != original.keys():
            return False
        info = object_info.get(cls, {}).get("input", {})
        specs = {**info.get("required", {}), **info.get("optional", {})}
        for field, value in values.items():
            old = original[field]
            if value == old and type(value) is type(old):
                continue
            # Connections and structured widgets are immutable. Uploaded images
            # are substituted later from relay-issued signed URLs only.
            if isinstance(old, (list, dict)):
                return False
            if (node_id, field) in input_slots and cls == "LoadImage" and field == "image":
                continue
            spec = specs.get(field, [])
            kind = spec[0] if isinstance(spec, (list, tuple)) and spec else None
            config = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if isinstance(kind, list):
                if value not in kind:
                    return False
            elif kind in ("INT", "FLOAT"):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    return False
                if kind == "INT" and value != int(value):
                    return False
                if value < config.get("min", -1e18) or value > config.get("max", 1e20):
                    return False
            elif kind == "BOOLEAN":
                if not isinstance(value, bool):
                    return False
            elif kind == "STRING" and cls in _TEXT_NODES and field in {"text", "text_g", "text_l"}:
                if not isinstance(value, str) or len(value) > 16000:
                    return False
            else:
                return False
    return True


def validate_shared_prompt(job: dict, object_info: dict) -> None:
    prompt = job.get("api_prompt")
    if not isinstance(prompt, dict) or not prompt:
        raise ValueError("shared_workflow_unavailable")
    slots = set()
    for entry in job.get("inputs") or []:
        node, field = str(entry.get("node", "")), entry.get("field", "")
        if node not in prompt or prompt[node].get("class_type") != "LoadImage" or field != "image":
            raise ValueError("shared_workflow_changed")
        slots.add((node, field))
    catalog = read_catalog(job.get("backend_id", ""))
    if not catalog:
        raise ValueError("shared_workflow_sync_required")
    if not any(matches_template(prompt, template, object_info, slots) for template in catalog.values()):
        raise ValueError("shared_workflow_changed")


async def refresh_shared_catalog(relay, backend_id: str) -> None:
    """Read the current owner-published catalog, including removals, before use."""
    url = await relay.shared_workflow_url(backend_id)
    raw = await relay.get_object(url, max_bytes=MAX_CATALOG_BYTES)
    if len(raw) > MAX_CATALOG_BYTES:
        raise ValueError("shared_workflow_unavailable")
    manifest = json.loads(raw)
    entries = manifest.get("workflows", [])
    if not isinstance(entries, list) or len(entries) > 100:
        raise ValueError("shared_workflow_unavailable")
    slots = asyncio.Semaphore(4)
    total_bytes = len(raw)

    async def fetch(entry):
        nonlocal total_bytes
        if not isinstance(entry, dict) or entry.get("status") != "ready":
            return None
        ident = entry.get("id", "")
        if not isinstance(ident, str) or not ident or len(ident) > 128 or any(c not in "0123456789abcdefABCDEF" for c in ident):
            raise ValueError("shared_workflow_unavailable")
        async with slots:
            url = await relay.shared_workflow_url(backend_id, ident)
            data = await relay.get_object(url, max_bytes=MAX_CATALOG_BYTES)
            total_bytes += len(data)
            if total_bytes > MAX_CATALOG_BYTES:
                raise ValueError("shared_workflow_unavailable")
            return ident, json.loads(data)

    tasks = [asyncio.create_task(fetch(entry)) for entry in entries]
    try:
        rows = await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    save_catalog(backend_id, manifest, dict(row for row in rows if row is not None))
