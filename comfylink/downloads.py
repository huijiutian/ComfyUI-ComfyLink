"""Model downloads: fetch a model file from a model site into this machine's
ComfyUI models dir.

The app asks for a model; the relay queues a row; this module is the plugin's
half of that row — it is handed one claimed row (see worker._download_loop) and
drives it to exactly one terminal report:

  resolve the target folder → check disk → GET the file (following the site's
  signed-URL redirect) → stream to ``<target>.part`` while hashing → compare
  the digest → rename into place → write the sidecar → report ``done``.

THE PIPELINE DOES NOT KNOW SITES. A row names its ``source`` (``civitai`` is
the first; the relay keeps the matching rule table) and an opaque
``source_ref`` the plugin never parses. All this module knows per source is
which hosts the first hop may point at (``SOURCE_HOSTS``). Adding a site is one
entry in that table; the download contract, the sidecar and the manifest do not
change. A ``source`` this build has no entry for is reported as
``source_unsupported`` — the app's cue that the plugin needs an update.

Everything that can go wrong maps onto ONE of the relay's error codes
(``auth_expired`` / ``not_found`` / ``disk_full`` / ``hash_mismatch`` /
``folder_unknown`` / ``source_unsupported`` / ``network`` / ``canceled``),
because the app has a sentence for each of those and nothing for a raw
traceback. What does NOT map is reported as ``unknown`` and logged WITH its
traceback — see kb 06-pitfalls P-11: a wide ``except Exception → "network"``
would dress a coding error up as a flaky connection and nobody would ever look
for it.

WHERE FILES GO. ``<folder root>/ComfyLink/<safe name>`` — a subdirectory of
ComfyUI's own folder for that model kind (``folder_paths.get_folder_paths``),
so the file shows up in ``/object_info`` and in the inventory with the name
``ComfyLink/<safe name>`` and no restart (ComfyUI's file-list cache is keyed on
directory mtime). The subdirectory keeps everything this plugin wrote
recognisable, both for the user and for the inventory's sidecar lookup.

⛔ NEVER on the heartbeat path and never under ``job_lock``: a download is
minutes of network I/O that has nothing to do with the GPU, so a generation may
run alongside it. Only ONE download runs at a time per process (``LOCK``), for
the disk's sake and so the relay's progress rows mean something.

⛔ The sidecar carries provenance only. No token, no URL — those are secrets
and the file sits in a directory the user may share or back up.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import os
import re
import shutil
import time
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urljoin, urlsplit

import aiohttp

from . import loras
from .log import log
from .relay import RelayError
from .version import __version__

# ── constants ────────────────────────────────────────────────────────────────

SUBDIR = loras.DOWNLOAD_SUBDIR
SIDECAR_SUFFIX = loras.SIDECAR_SUFFIX
PART_SUFFIX = ".part"
SIDECAR_SCHEMA = 1

# Model sites sit behind Cloudflare, which 403s (error 1010) the default
# ``Python-urllib/*`` agent string. aiohttp's own default is let through today,
# but we do not rely on that: an explicit product UA is what the design calls
# for on every outbound request (see the design review, §5).
USER_AGENT = f"ComfyLink-Plugin/{__version__}"

# Per ``source``: the hosts the FIRST hop (the row's ``download_url``) may point
# at. The relay enforces its own prefix rule when the row is created, so a
# mismatch here is a relay bug or a forged row — not something to retry. The
# signed URL a site redirects to lives on another host (``b2.civitai.com``
# today) and only needs to be https; the Authorization header is dropped on
# that hop regardless. A subdomain of a listed host is accepted.
SOURCE_HOSTS: dict[str, tuple[str, ...]] = {
    "civitai": ("civitai.com",),
}
MAX_REDIRECTS = 5

# Free space the download must leave behind on the target volume, on top of
# the file's own size. ComfyUI writes temp files and outputs on the same disk.
DISK_HEADROOM_BYTES = 512 * 1024 * 1024

# How often progress goes to the relay while streaming. The relay reaps a row
# whose updated_at stopped AND whose backend heartbeat stopped, so this is a
# UI cadence, not a liveness one — 5s keeps the app's bar moving without
# turning a 20-minute checkpoint into thousands of requests.
PROGRESS_INTERVAL = 5.0
CHUNK_BYTES = 1024 * 1024

# No total timeout — a checkpoint is gigabytes on a home uplink. Only a stall
# (nothing readable for this long) ends the request.
STREAM_TIMEOUT = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=120)

# Error codes (the relay → app contract; the app has copy for each).
AUTH_EXPIRED = "auth_expired"
NOT_FOUND = "not_found"
DISK_FULL = "disk_full"
HASH_MISMATCH = "hash_mismatch"
FOLDER_UNKNOWN = "folder_unknown"
SOURCE_UNSUPPORTED = "source_unsupported"  # this build has no entry for the source
NETWORK = "network"
CANCELED = "canceled"
UNKNOWN = "unknown"  # a coding/local error we refuse to disguise (P-11)

# The sidecar's generic provenance fields, lifted out of the row's ``meta`` by
# the SAME snake_case key (the app writes ``meta`` in this shape for every
# source; a site's private fields go under ``meta.extra``, never at the top).
# ``source`` / ``source_ref`` come from the row itself, not from ``meta``.
_META_STR_FIELDS = ("name", "version", "type", "base_model")
_MAX_WORDS = 50
_MAX_STR = 256
_MAX_URL = 512
_MAX_NAME = 200
_MAX_REF_TAG = 40

# Bounds on ``meta.extra`` as copied into the sidecar: a flat object of scalars
# and short string lists. Anything else is dropped, not coerced — the sidecar is
# on the user's disk and must stay small and boring.
_MAX_EXTRA_KEYS = 32
_MAX_EXTRA_KEY = 64
_MAX_EXTRA_LIST = 50

# One download at a time, process-wide (every pairing's loop shares it).
LOCK = asyncio.Lock()

# errno values that mean "the volume is full". EDQUOT is POSIX-only, hence getattr.
_DISK_FULL_ERRNOS = frozenset(
    n for n in (errno.ENOSPC, getattr(errno, "EDQUOT", None)) if n is not None)


# ── outcomes ─────────────────────────────────────────────────────────────────

class DownloadFailed(Exception):
    """A classified failure: ``code`` is one of the relay's error codes."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


class DownloadCanceled(Exception):
    """The relay answered a progress beat with ``cancel: true``."""


class RowTerminal(Exception):
    """The relay answered a progress beat with 409: the row already reached a
    terminal state (reaped, canceled from the app while we were not looking).
    Stop everything and report NOTHING more — the relay would refuse it."""


# ── pure helpers ─────────────────────────────────────────────────────────────

def safe_file_name(name) -> str:
    """One path component, printable, non-empty — whatever the row sent.

    The relay already copies ``file_name`` from the site, but it is still a
    string from the network that ends up in a filesystem call: strip every path
    component (both separators), control and Windows-reserved characters,
    leading/trailing dots and whitespace; fall back to a fixed name.
    """
    s = str(name or "").replace("\\", "/").rsplit("/", 1)[-1]
    s = "".join(ch for ch in s if ch.isprintable() and ch not in '<>:"|?*')
    s = s.strip().strip(".").strip()
    if not s:
        return "model.bin"
    return s[:_MAX_NAME]


def url_allowed(url, source) -> bool:
    """https and a host ``SOURCE_HOSTS`` lists for ``source`` — the only shape
    the relay may hand us as a first hop. Unknown source ⇒ False."""
    hosts = SOURCE_HOSTS.get(str(source or ""))
    if not hosts:
        return False
    try:
        parts = urlsplit(str(url or ""))
    except ValueError:
        return False
    host = (parts.hostname or "").lower().rstrip(".")
    if parts.scheme.lower() != "https" or not host:
        return False
    return any(host == h or host.endswith("." + h) for h in hosts)


def _clean_str(v, limit: int = _MAX_STR) -> Optional[str]:
    """A non-empty, stripped, truncated string out of a scalar; None otherwise.
    Containers are refused rather than JSON-dumped: a top-level field is text."""
    if v is None or isinstance(v, (bool, dict, list, tuple)):
        return None
    s = str(v).strip()[:limit]
    return s or None


def _https_url(v) -> Optional[str]:
    """``v`` if it is an https URL (bounded); None otherwise. The sidecar may
    carry a link back to the model's page, but only a web one."""
    s = _clean_str(v, _MAX_URL)
    if s is None:
        return None
    try:
        parts = urlsplit(s)
    except ValueError:
        return None
    if parts.scheme.lower() != "https" or not parts.hostname:
        return None
    return s


def _str_list(v, limit: int, each: int = _MAX_STR) -> list[str]:
    """Up to ``limit`` non-empty strings out of a list; non-strings dropped."""
    if not isinstance(v, (list, tuple)):
        return []
    out: list[str] = []
    for w in v:
        if len(out) >= limit:
            break
        if isinstance(w, str):
            s = w.strip()[:each]
            if s:
                out.append(s)
    return out


def bounded_extra(v) -> dict:
    """``meta.extra`` cut down to what the sidecar will hold.

    Object only (anything else ⇒ ``{}``); at most ``_MAX_EXTRA_KEYS`` keys in
    arrival order; a value survives only as a str (truncated), int, float, bool,
    None, or a list of ≤ ``_MAX_EXTRA_LIST`` strs. Nested objects, lists of
    objects/numbers and everything else are dropped. Site-private fields live
    here (Civitai: model_id / version_id / file_id) and the plugin never reads
    them back — this is storage, not an interface.
    """
    if not isinstance(v, dict):
        return {}
    out: dict = {}
    for k, val in v.items():
        if len(out) >= _MAX_EXTRA_KEYS:
            break
        key = _clean_str(k, _MAX_EXTRA_KEY)
        if key is None:
            continue
        if val is None or isinstance(val, (bool, int, float)):
            out[key] = val
        elif isinstance(val, str):
            out[key] = val[:_MAX_STR]
        elif isinstance(val, (list, tuple)):
            if all(isinstance(w, str) for w in val):
                out[key] = [w[:_MAX_STR] for w in val[:_MAX_EXTRA_LIST]]
        # dict / other types: dropped
    return out


def sidecar_fields(meta) -> dict:
    """The generic provenance fields out of a row's ``meta``, by the same
    snake_case key: ``name, version, type, base_model, trigger_words,
    page_url, extra``. Absent or malformed ⇒ left out (the writer fills the
    full shape with nulls).

    ⛔ An allowlist, and nothing that is not on it survives — in particular no
    ``auth_token`` and no ``download_url`` can ever reach the sidecar, whatever
    the relay puts in ``meta``.
    """
    meta = meta if isinstance(meta, dict) else {}
    out: dict = {}
    for k in _META_STR_FIELDS:
        s = _clean_str(meta.get(k))
        if s is not None:
            out[k] = s
    words = _str_list(meta.get("trigger_words"), _MAX_WORDS)
    if words:
        out["trigger_words"] = words
    page = _https_url(meta.get("page_url"))
    if page is not None:
        out["page_url"] = page
    extra = bounded_extra(meta.get("extra"))
    if extra:
        out["extra"] = extra
    return out


def ref_tag(job: dict) -> str:
    """What to append to a colliding file name, derived from ``source_ref``.

    The ref is opaque and may hold ``/`` ``:`` ``@`` ``+``; everything outside
    ``[A-Za-z0-9._-]`` becomes ``-`` so it is one safe path component, then it
    is trimmed and truncated. An empty ref (should not happen — the relay
    requires one) falls back to the expected digest's first characters, then
    to the row id, so the suffixed name is still unique to this download.
    """
    ref = str(job.get("source_ref") or "")
    tag = re.sub(r"[^A-Za-z0-9._-]+", "-", ref).strip("-.")[:_MAX_REF_TAG].strip("-.")
    if tag:
        return tag
    expected = str(job.get("sha256") or "").strip().lower()
    if expected:
        return expected[:12]
    return str(job.get("id") or "x")[:8]


def _folder_root(folder: str) -> Optional[str]:
    """First root ComfyUI has for ``folder``; None if it is not a known kind."""
    fp = loras._folder_paths()
    if fp is None or not folder:
        return None
    try:
        if folder not in fp.folder_names_and_paths:
            return None
        roots = fp.get_folder_paths(folder)
    except Exception as e:  # noqa: BLE001 - treat any surprise as "unknown"
        log.debug("download: cannot resolve folder %r: %s", folder, e)
        return None
    if not roots:
        return None
    return str(roots[0])


def file_sha256(path: str) -> str:
    """Whole-file digest, blocking — call via ``asyncio.to_thread``.

    Only ever used on a SINGLE file the user (or a download) singled out: here,
    on a file that collides by name with a download, to decide whether it is
    already the file the user asked for; in tasks.py, on the one file the app
    asked to have hashed. This is not the inventory and must never become it
    (see loras.py on why digests left).
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def _existing_sha256(path: str) -> str:
    """Digest of a file already at ``path``: the sidecar's word if it has one,
    else computed. Blocking."""
    sidecar = loras.read_sidecar(path + SIDECAR_SUFFIX)
    if sidecar:
        s = str(sidecar.get("sha256") or "").strip().lower()
        if len(s) == 64:
            return s
    return file_sha256(path)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sidecar_document(job: dict, fields: dict, file_name: str, sha256: str,
                     size: int, linked_at: Optional[str] = None) -> dict:
    """The full sidecar shape (schema 1), every key present, in this order:

      schema, source, source_ref, name, version, type, base_model,
      trigger_words[], page_url, file_name, sha256, size_bytes,
      downloaded_at (ISO 8601 UTC), extra{}

    ``source`` / ``source_ref`` are the row's own; ``sha256`` is the digest we
    computed (not the row's claim), ``file_name`` the name the file ended up
    with (after sanitising / suffixing). Nothing site-specific at the top level.

    ``linked_at`` is the OTHER way a sidecar comes to exist (tasks.py): the user
    pointed the app at a file already on disk and asked for its provenance to
    be recorded. Such a document carries ``downloaded_at: null`` — we never
    fetched it — and one extra trailing key, ``linked_at`` (ISO 8601 UTC).
    Everything else is the same shape, so the inventory reads both alike.
    """
    doc = {
        "schema": SIDECAR_SCHEMA,
        "source": _clean_str(job.get("source"), 32),
        "source_ref": _clean_str(job.get("source_ref"), _MAX_STR),
        "name": fields.get("name"),
        "version": fields.get("version"),
        "type": fields.get("type"),
        "base_model": fields.get("base_model"),
        "trigger_words": list(fields.get("trigger_words") or []),
        "page_url": fields.get("page_url"),
        "file_name": file_name,
        "sha256": sha256,
        "size_bytes": int(size),
        "downloaded_at": None if linked_at else utc_now_iso(),
        "extra": dict(fields.get("extra") or {}),
    }
    if linked_at:
        doc["linked_at"] = linked_at
    return doc


def write_sidecar_file(target: str, data: dict) -> None:
    """Put ``data`` at ``<target> + SIDECAR_SUFFIX`` atomically: a temp file in
    the same directory, then ``os.replace``, so a crash mid-write leaves either
    the old sidecar or the new one, never a torn file. Blocking; overwrites."""
    path = target + SIDECAR_SUFFIX
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _write_sidecar(target: str, job: dict, fields: dict, sha256: str,
                   size: int) -> None:
    write_sidecar_file(
        target, sidecar_document(job, fields, os.path.basename(target), sha256, size))


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        log.debug("download: could not remove %s: %s", path, e)


def cleanup_parts() -> int:
    """Delete every ``ComfyLink/*.part`` under every known model folder.

    Run once at plugin start: a ``.part`` can only be left by a previous process
    that died mid-download. We do not resume (the relay's reaper has already
    failed that row, and the app lets the user ask again), so the partial file
    is just wasted disk. Returns how many were removed. Never raises.
    """
    fp = loras._folder_paths()
    if fp is None:
        return 0
    removed = 0
    try:
        folders = list(fp.folder_names_and_paths)
    except Exception:  # noqa: BLE001
        return 0
    for folder in folders:
        try:
            roots = fp.get_folder_paths(folder) or []
        except Exception:  # noqa: BLE001
            continue
        for root in roots:
            d = os.path.join(str(root), SUBDIR)
            try:
                names = os.listdir(d)
            except OSError:
                continue
            for n in names:
                if n.endswith(PART_SUFFIX):
                    p = os.path.join(d, n)
                    try:
                        os.remove(p)
                        removed += 1
                        log.info("removed stale partial download %s", p)
                    except OSError as e:
                        log.debug("download: could not remove %s: %s", p, e)
    return removed


# ── the HTTP side ────────────────────────────────────────────────────────────

async def _open_stream(session: aiohttp.ClientSession, url: str, token: str):
    """GET ``url`` and return the 2xx response to stream from.

    Redirects are followed BY HAND (``allow_redirects=False``) so the bearer
    token goes to the first hop only: the 307 target is a signed storage URL on
    another host, and forwarding an API token there is exactly what we must not
    do. ``token`` may be empty (a public file): then no Authorization header at
    all — and if the site wants one after all, it answers 401/403, bounces to a
    login page, or serves a web page, all of which are ``auth_expired`` so the
    app knows to send a token.
    """
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for _hop in range(MAX_REDIRECTS + 1):
        r = await session.get(url, headers=headers, allow_redirects=False,
                              timeout=STREAM_TIMEOUT)
        status = int(r.status)
        if 300 <= status < 400:
            location = r.headers.get("Location") or ""
            r.close()
            if not location:
                raise DownloadFailed(NETWORK, f"redirect ({status}) without a Location")
            url = urljoin(url, location)
            parts = urlsplit(url)
            if parts.scheme.lower() != "https":
                raise DownloadFailed(NETWORK, "redirected to a non-https URL")
            if parts.path.rstrip("/").endswith("/login"):
                # Sites bounce an unauthenticated download of a gated model to
                # their login page instead of answering 401.
                raise DownloadFailed(AUTH_EXPIRED, "the site asked for a login")
            headers = {"User-Agent": USER_AGENT}  # ⛔ no token past the first hop
            continue
        if status in (401, 403):
            r.close()
            raise DownloadFailed(AUTH_EXPIRED, f"the site refused the request ({status})")
        if status == 404:
            r.close()
            raise DownloadFailed(NOT_FOUND, "file not found on the site (404)")
        if not 200 <= status < 300:
            r.close()
            raise DownloadFailed(NETWORK, f"unexpected HTTP {status} from download host")
        ctype = str(r.headers.get("Content-Type") or "").lower()
        if ctype.startswith("text/html"):
            # A 200 that is a web page is never the model: it is a login wall
            # or a "sign in to download" page, so it goes the same way as a
            # 401. Without this check a missing sha256 would let HTML be saved
            # as a .safetensors.
            r.close()
            raise DownloadFailed(AUTH_EXPIRED,
                                 "the site answered with a web page instead of the file")
        return r
    raise DownloadFailed(NETWORK, "too many redirects")


def _write_and_hash(f, h, chunk: bytes) -> None:
    f.write(chunk)
    h.update(chunk)


async def _progress(relay, download_id: str, done: int, total: int) -> None:
    """One progress beat. cancel ⇒ DownloadCanceled; 409 ⇒ RowTerminal; any
    other failure is a blip the next beat retries (never fails the download)."""
    try:
        resp = await relay.download_progress(download_id, done, total)
    except RelayError as e:
        if e.status == 409:
            raise RowTerminal() from e
        log.debug("download %s: progress beat failed: %s", download_id, e)
        return
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001 - a beat is best-effort
        log.debug("download %s: progress beat failed: %s", download_id, e)
        return
    if isinstance(resp, dict) and resp.get("cancel"):
        raise DownloadCanceled()


async def _stream_to_part(relay, session, job: dict, part: str,
                          expected_size: int) -> tuple[str, int]:
    """Download into ``part``; returns ``(sha256, bytes)``. Raises on anything."""
    download_id = str(job.get("id") or "")
    r = await _open_stream(session, str(job.get("download_url") or ""),
                           str(job.get("auth_token") or ""))
    try:
        total = expected_size
        clen = getattr(r, "content_length", None)
        if isinstance(clen, int) and clen > 0:
            total = clen
        h = hashlib.sha256()
        done = 0
        next_beat = 0.0  # first beat goes out immediately (row → running)
        with open(part, "wb") as f:
            async for chunk in r.content.iter_chunked(CHUNK_BYTES):
                if not chunk:
                    continue
                await asyncio.to_thread(_write_and_hash, f, h, chunk)
                done += len(chunk)
                now = time.monotonic()
                if now >= next_beat:
                    await _progress(relay, download_id, done, total)
                    next_beat = now + PROGRESS_INTERVAL
        return h.hexdigest(), done
    finally:
        r.close()


# ── one download, start to terminal report ───────────────────────────────────

async def _execute(relay, session, job: dict) -> tuple[str, str]:
    """The happy path with every classified failure raised as DownloadFailed.

    Returns ``(final_name, sha256)`` where ``final_name`` is the folder-relative
    name ComfyUI will enumerate — spelled with the OS separator on purpose
    (``ComfyLink/<file>`` on POSIX, ``ComfyLink\\<file>`` on Windows), because
    ComfyUI's ``folder_paths`` builds those names with ``os.path.relpath`` and the
    app matches this string against ``/object_info`` enums verbatim.
    """
    source = str(job.get("source") or "")
    if source not in SOURCE_HOSTS:
        raise DownloadFailed(SOURCE_UNSUPPORTED,
                             f"this plugin does not know the source {source!r}")
    folder = str(job.get("folder") or "")
    root = _folder_root(folder)
    if root is None:
        raise DownloadFailed(FOLDER_UNKNOWN, f"ComfyUI has no model folder {folder!r}")
    fields = sidecar_fields(job.get("meta"))
    expected = str(job.get("sha256") or "").strip().lower()
    try:
        size = int(job.get("size_bytes") or 0)
    except (TypeError, ValueError):
        size = 0

    target_dir = os.path.join(root, SUBDIR)
    os.makedirs(target_dir, exist_ok=True)
    name = safe_file_name(job.get("file_name"))
    target = os.path.join(target_dir, name)

    if os.path.exists(target):
        have = await asyncio.to_thread(_existing_sha256, target)
        if expected and have == expected:
            log.info("download %s: %s already present with the expected digest",
                     job.get("id"), target)
            return os.path.join(SUBDIR, name), have
        # Same name, different file (an older version, a user's own file):
        # keep theirs, suffix ours with a tag derived from the source ref.
        stem, ext = os.path.splitext(name)
        name = f"{stem}-{ref_tag(job)}{ext}"
        target = os.path.join(target_dir, name)
        if os.path.exists(target):
            have = await asyncio.to_thread(_existing_sha256, target)
            if expected and have == expected:
                return os.path.join(SUBDIR, name), have
            # The suffixed name is OUR namespace; a stale/corrupt one there is
            # replaced by the fresh download (os.replace at the end).

    free = shutil.disk_usage(root).free
    if free < size + DISK_HEADROOM_BYTES:
        raise DownloadFailed(
            DISK_FULL,
            f"need {size + DISK_HEADROOM_BYTES} bytes free on {root}, have {free}")

    if not url_allowed(job.get("download_url"), source):
        raise DownloadFailed(
            NOT_FOUND, f"download URL is not an https URL on a host allowed for {source!r}")

    part = target + PART_SUFFIX
    try:
        digest, received = await _stream_to_part(relay, session, job, part, size)
    except BaseException:
        _remove_quietly(part)
        raise
    # No expected digest on the row ⇒ nothing to compare against; the sidecar
    # records the digest we computed either way.
    if expected and digest != expected:
        _remove_quietly(part)
        raise DownloadFailed(
            HASH_MISMATCH, f"sha256 {digest[:12]}… does not match the expected {expected[:12]}…")
    try:
        os.replace(part, target)
        _write_sidecar(target, job, fields, digest, received)
    except BaseException:
        _remove_quietly(part)
        raise
    log.info("download %s: saved %s (%d bytes)", job.get("id"), target, received)
    return os.path.join(SUBDIR, name), digest


def classify(e: BaseException) -> tuple[str, str]:
    """Map an escaped exception onto ``(error_code, message)``.

    Deliberately NARROW (kb P-11): only transport shapes become ``network`` and
    only a full disk becomes ``disk_full``. A TypeError/KeyError/AttributeError
    — i.e. our own bug — is ``unknown``, so it shows up as what it is.
    """
    if isinstance(e, DownloadFailed):
        return e.code, e.message
    if isinstance(e, OSError) and e.errno in _DISK_FULL_ERRNOS:
        return DISK_FULL, f"disk full: {e}"
    if isinstance(e, OSError) and not isinstance(e, aiohttp.ClientError):
        return UNKNOWN, f"local I/O error: {e}"
    if isinstance(e, (aiohttp.ClientError, asyncio.TimeoutError)):
        return NETWORK, f"{type(e).__name__}: {e}"
    return UNKNOWN, f"{type(e).__name__}: {e}"


async def run_download(relay, session, job: dict) -> str:
    """Drive ONE claimed row to its terminal report. NEVER raises (except for
    asyncio cancellation, which it lets through after removing its ``.part``).

    Returns the status reported: ``"done"`` / ``"failed"`` / ``"canceled"``, or
    ``"terminal"`` when the relay said the row was already over (nothing sent).
    """
    download_id = str(job.get("id") or "") if isinstance(job, dict) else ""
    if not download_id:
        log.warning("download: claim response without an id — ignored")
        return "failed"
    log.info("download %s: starting %r → %r", download_id,
             job.get("file_name"), job.get("folder"))
    try:
        final_name, digest = await _execute(relay, session, job)
    except asyncio.CancelledError:
        raise
    except DownloadCanceled:
        status, kwargs = "canceled", {"error": "canceled", "error_code": CANCELED}
        log.info("download %s: canceled by the app", download_id)
    except RowTerminal:
        log.info("download %s: relay says the row is already terminal — stopping",
                 download_id)
        return "terminal"
    except Exception as e:  # noqa: BLE001 - classified below, never swallowed silently
        code, message = classify(e)
        if code == UNKNOWN:
            log.exception("download %s: unexpected error", download_id)
        else:
            log.warning("download %s: failed (%s): %s", download_id, code, message)
        status, kwargs = "failed", {"error": message[:400], "error_code": code}
    else:
        status, kwargs = "done", {"final_name": final_name, "sha256": digest}
    try:
        await relay.download_result(download_id, status, **kwargs)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001 - the reaper reconciles an unreported row
        log.warning("download %s: could not report %s: %s", download_id, status, e)
    return status
