"""Backend tasks: the generic app → plugin mailbox (R-1.0.18-07/08).

The app asks this machine to do one small, bounded thing to one model file;
the relay queues a row ``{id, backend_id, kind, payload}``; this module is
handed the claimed row (see worker._task_loop) and drives it to exactly one
terminal report: ``ok: true`` with a ``result``, or ``ok: false`` with an
``error_code`` the app has a sentence for.

WHY A GENERIC MAILBOX. The two existing app → plugin channels are both
special-purpose (generation jobs, model downloads). Every new "please do X on
that machine" would otherwise grow its own table, endpoints and loop. Here the
relay knows only a ``kind`` allowlist and a bounded JSON ``payload``; what a
kind MEANS lives in ``HANDLERS`` below. Adding a task is one entry in that
table — the wire contract, the loop and the reporting do not change.

THE PLUGIN DOES NOT KNOW SITES. Both first kinds are site-neutral primitives:
hash a file, write a provenance sidecar beside it. Which site the provenance
points at, and how it was looked up, is the app's business (same discipline
as downloads.py).

⛔ PATH DISCIPLINE. A payload names a file as ``{folder, name}`` in exactly the
inventory's terms: ``folder`` is a model kind ComfyUI's ``folder_paths`` knows,
``name`` is a string out of ``folder_paths.get_filename_list(folder)``. The
absolute path comes back out of ``folder_paths.get_full_path`` and from nowhere
else — no client-supplied path component is ever joined, so ``..``, absolute
paths and names ComfyUI does not enumerate cannot reach the disk.

⛔ NEVER on the heartbeat path and never under ``job_lock``: a hash of a
multi-GB file is seconds of disk I/O in a thread, unrelated to the GPU. One
task runs at a time per process (``LOCK``).

Error codes (the app has copy for each): ``unsupported_kind`` (this build has
no handler), ``invalid_payload``, ``folder_unknown``, ``not_found``,
``io_error``. A handler that raises anything unexpected is reported as
``io_error`` WITH its traceback logged — the row must always reach a terminal
state, or the app waits for the relay's reaper.
"""

from __future__ import annotations

import asyncio
import os
import re
from typing import Awaitable, Callable, Optional

from . import downloads, loras
from .log import log

# ── error codes ──────────────────────────────────────────────────────────────

UNSUPPORTED_KIND = "unsupported_kind"
INVALID_PAYLOAD = "invalid_payload"
FOLDER_UNKNOWN = "folder_unknown"
NOT_FOUND = "not_found"
IO_ERROR = "io_error"

# One task at a time, process-wide (every pairing's loop shares it).
LOCK = asyncio.Lock()

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class TaskFailed(Exception):
    """A handler's terminal failure: ``code`` is one of the error codes above,
    ``str(self)`` the human-readable detail that travels as ``error``."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# ── shared: resolve {folder, name} to a path, the inventory's way ────────────

def _require_str(payload: dict, key: str) -> str:
    v = payload.get(key)
    if not isinstance(v, str) or not v.strip():
        raise TaskFailed(INVALID_PAYLOAD, f"payload.{key} must be a non-empty string")
    return v


def resolve_model(payload: dict) -> str:
    """Absolute path for ``payload["folder"]`` / ``payload["name"]`` — or raise.

    ``folder`` must be a kind ComfyUI has configured (``folder_unknown``);
    ``name`` must be one of the strings ComfyUI enumerates for it — the SAME
    call whose result is the inventory's ``name`` key and the node widget's
    enum (``not_found``); and the file must exist (``not_found``). The path is
    whatever ``folder_paths.get_full_path`` says, so a multi-root install
    resolves exactly as ComfyUI itself would.
    """
    folder = _require_str(payload, "folder")
    name = _require_str(payload, "name")
    fp = loras._folder_paths()
    if fp is None:
        raise TaskFailed(FOLDER_UNKNOWN, "ComfyUI folder_paths is not available")
    try:
        known = folder in fp.folder_names_and_paths
    except Exception as e:  # noqa: BLE001 - treat any surprise as "unknown"
        log.debug("task: cannot check folder %r: %s", folder, e)
        known = False
    if not known:
        raise TaskFailed(FOLDER_UNKNOWN, f"ComfyUI has no model folder {folder!r}")
    if name not in loras.list_model_names(folder):
        raise TaskFailed(NOT_FOUND, f"no model {name!r} in {folder!r}")
    path = loras.model_path(folder, name)
    if not path or not os.path.isfile(path):
        raise TaskFailed(NOT_FOUND, f"no model {name!r} in {folder!r}")
    return path


# ── kind: model_hash ─────────────────────────────────────────────────────────

async def model_hash(payload: dict) -> dict:
    """``{folder, name}`` → ``{sha256, size_bytes}``. Streaming digest in a
    thread (downloads.file_sha256: 1 MiB chunks), so the event loop — shared
    with the heartbeat and the claim loop — never blocks on a multi-GB read."""
    path = resolve_model(payload)
    try:
        size = os.stat(path).st_size
        digest = await asyncio.to_thread(downloads.file_sha256, path)
    except OSError as e:
        raise TaskFailed(IO_ERROR, f"cannot read the file: {e.strerror or e}") from e
    return {"sha256": digest, "size_bytes": int(size)}


# ── kind: model_sidecar_write ────────────────────────────────────────────────

async def model_sidecar_write(payload: dict) -> dict:
    """``{folder, name, sidecar}`` → ``{ok: true}``; writes the sidecar.

    ``sidecar`` is the generic provenance shape ``{source, source_ref, name,
    version, type, base_model, trigger_words[], page_url, sha256?, extra{}}``.
    It is sanitised by the SAME allowlist the download pipeline applies to a
    row's ``meta`` (downloads.sidecar_fields / bounded_extra), and the document
    is downloads.sidecar_document's schema-1 shape with ``downloaded_at: null``
    and ``linked_at`` set — see that function. ``file_name`` and ``size_bytes``
    are the file's own; ``sha256`` is the payload's (validated hex) or "". An
    existing sidecar is overwritten: the user linking a file is the user
    choosing its provenance.
    """
    path = resolve_model(payload)
    sidecar = payload.get("sidecar")
    if not isinstance(sidecar, dict):
        raise TaskFailed(INVALID_PAYLOAD, "payload.sidecar must be an object")
    _require_str(sidecar, "source")
    _require_str(sidecar, "source_ref")
    sha = sidecar.get("sha256")
    if sha is None or sha == "":
        sha = ""
    elif isinstance(sha, str) and _SHA256_RE.match(sha.strip().lower()):
        sha = sha.strip().lower()
    else:
        raise TaskFailed(INVALID_PAYLOAD, "payload.sidecar.sha256 must be 64 hex chars")
    fields = downloads.sidecar_fields(sidecar)
    try:
        size = os.stat(path).st_size
        doc = downloads.sidecar_document(
            sidecar, fields, os.path.basename(path), sha, size,
            linked_at=downloads.utc_now_iso())
        await asyncio.to_thread(downloads.write_sidecar_file, path, doc)
    except OSError as e:
        raise TaskFailed(IO_ERROR, f"cannot write the sidecar: {e.strerror or e}") from e
    return {"ok": True}


# ── registry ─────────────────────────────────────────────────────────────────

Handler = Callable[[dict], Awaitable[dict]]

# kind → handler. The relay's allowlist must name every key here (and may name
# more: a kind this build lacks is reported as ``unsupported_kind``, the app's
# cue that the plugin needs an update).
HANDLERS: dict[str, Handler] = {
    "model_hash": model_hash,
    "model_sidecar_write": model_sidecar_write,
}

# Kinds whose success changes what the inventory / object_info would report —
# the worker re-scans right after one of these (worker._after_download).
CHANGES_MODELS = frozenset({"model_sidecar_write"})


async def _report(relay, task_id: str, ok: bool, result: Optional[dict] = None,
                  error: str = "", error_code: str = "") -> None:
    """Post the terminal state; never raises (a lost report is the relay's
    reaper's problem, and the loop must go on to the next row)."""
    try:
        await relay.post_task_result(task_id, ok, result=result,
                                     error=error, error_code=error_code)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001 - logged; reaper fails the row
        log.warning("task %s: result not delivered: %s", task_id, e)


async def run_task(relay, task: dict) -> Optional[str]:
    """Run one claimed row to its terminal report. Returns the ``kind`` when
    the handler succeeded (so the caller can decide on a re-scan), else None.

    Never raises (except CancelledError): an unknown kind, a bad payload, a
    handler's TaskFailed and a handler's unexpected exception all become a
    ``ok: false`` report with a code — the last one logged with its traceback,
    because a coding error dressed up as ``io_error`` must still be findable.
    """
    task_id = str(task.get("id") or "")
    kind = str(task.get("kind") or "")
    payload = task.get("payload")
    handler = HANDLERS.get(kind)
    if handler is None:
        log.warning("task %s: unsupported kind %r", task_id, kind)
        await _report(relay, task_id, False,
                      error=f"this plugin has no handler for {kind!r}",
                      error_code=UNSUPPORTED_KIND)
        return None
    if not isinstance(payload, dict):
        await _report(relay, task_id, False, error="payload must be an object",
                      error_code=INVALID_PAYLOAD)
        return None
    try:
        result = await handler(payload)
    except TaskFailed as e:
        log.info("task %s (%s) failed: %s: %s", task_id, kind, e.code, e)
        await _report(relay, task_id, False, error=str(e), error_code=e.code)
        return None
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001 - must still reach a terminal state
        log.exception("task %s (%s) crashed", task_id, kind)
        await _report(relay, task_id, False,
                      error=f"{type(e).__name__}: {e}"[:400], error_code=IO_ERROR)
        return None
    log.info("task %s (%s) done", task_id, kind)
    await _report(relay, task_id, True, result=result)
    return kind
