"""Tests for the model download pipeline (comfylink/downloads.py + worker wiring).

Every fixture here is invented: file names, tokens, digests, refs and ids are
made up for the test and match nothing real.

What these pin:

  * THE PIPELINE IS SOURCE-AGNOSTIC. ``source`` picks a host allowlist and
    nothing else; an unknown source is ``source_unsupported``; ``source_ref``
    is opaque and only ever used to derive a file-name suffix.
  * CLASSIFICATION. Each failure lands on exactly the relay error code the app
    has copy for — and a coding error is ``unknown``, never ``network`` (P-11).
    Everything that smells like "log in first" (401/403, a login redirect, a
    200 that is HTML) is ``auth_expired``.
  * THE TOKEN GOES TO THE FIRST HOP ONLY, and only when there is one. The
    redirect hop is followed by hand and the Authorization header is dropped;
    the explicit User-Agent stays.
  * DISK HYGIENE. A failed/cancelled transfer leaves no ``.part``; a same-name
    file with the right digest is not re-downloaded; a different one is kept
    and ours gets a ``-<ref tag>`` suffix. No expected digest ⇒ no comparison.
  * THE SIDECAR IS PROVENANCE ONLY — the generic schema-1 shape, allowlisted
    and bounded (``extra`` included), never the token/URL.
  * CANCEL + TERMINAL. ``cancel: true`` on a progress beat aborts; a 409 stops
    the transfer AND the reporting.
  * DISPATCH. ``_maybe_run_downloads`` is synchronous, idempotent while a loop
    runs, and inert for an old relay (no field) or an unsupported one (404).

Run:  python -m unittest discover -s tests
"""

import asyncio
import hashlib
import json
import os
import sys
import tempfile
import unittest
from collections import namedtuple
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import aiohttp  # noqa: E402

from comfylink import downloads, loras, worker  # noqa: E402
from comfylink.relay import RelayClient, RelayError  # noqa: E402

# ── fixtures ──────────────────────────────────────────────────────────────────

_BODY = b"not-a-real-model-" * 4096          # ~68 KB of fake "weights"
_SHA = hashlib.sha256(_BODY).hexdigest()
_CDN = "https://b2.civitai.example/signed/0000?sig=fake"
_URL = "https://civitai.com/api/download/models/4242?type=Model&format=SafeTensor"


_PAGE = "https://civitai.example/models/11?modelVersionId=4242"
_SIDECAR = loras.SIDECAR_SUFFIX
_SIDECAR_KEYS = {"schema", "source", "source_ref", "name", "version", "type",
                 "base_model", "trigger_words", "page_url", "file_name", "sha256",
                 "size_bytes", "downloaded_at", "extra"}


def _job(**over) -> dict:
    j = {
        "id": "dl-0001", "backend_id": "b1", "source": "civitai",
        "source_ref": "4242/77", "download_url": _URL, "auth_token": "tok-test",
        "auth_expires_at": "2030-01-01T00:00:00Z",
        "file_name": "example-lora.safetensors", "size_bytes": len(_BODY),
        "sha256": _SHA, "folder": "loras",
        "meta": {"name": "Example Model", "version": "v1", "type": "LORA",
                 "base_model": "Example Base", "trigger_words": ["examplestyle"],
                 "page_url": _PAGE,
                 "extra": {"model_id": 11, "version_id": 4242, "file_id": 77}},
    }
    j.update(over)
    return j


class _Resp:
    """A streaming aiohttp response stand-in (status + headers + chunks)."""

    def __init__(self, status, headers=None, body=b"", chunks=None):
        self.status = status
        self.headers = dict(headers or {})
        self._chunks = list(chunks) if chunks is not None else [body]
        self.content_length = sum(len(c) for c in self._chunks) or None
        self.content = self
        self.closed = False

    async def iter_chunked(self, n):
        for c in self._chunks:
            yield c

    def close(self):
        self.closed = True


class _Session:
    """Scripted ``session.get``: hands out responses in order, records calls."""

    def __init__(self, responses=()):
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def get(self, url, headers=None, allow_redirects=True, timeout=None):
        self.calls.append({"url": url, "headers": dict(headers or {}),
                           "allow_redirects": allow_redirects})
        if not self.responses:
            raise AssertionError("unexpected HTTP request: %s" % url)
        return self.responses.pop(0)


def _ok(body=_BODY, ctype="application/octet-stream"):
    return _Resp(200, {"Content-Type": ctype}, body=body)


def _redirect(to=_CDN):
    return _Resp(307, {"Location": to})


class _FP:
    """folder_paths stand-in with the two attributes downloads.py reads."""

    def __init__(self, roots: dict):
        self.folder_names_and_paths = {
            k: ([v], {".safetensors"}) for k, v in roots.items()}

    def get_folder_paths(self, folder):
        return list(self.folder_names_and_paths[folder][0])


def _relay(cancel=False):
    relay = mock.AsyncMock()
    relay.download_progress.return_value = {"cancel": cancel}
    return relay


_Usage = namedtuple("usage", "total used free")


class _Base(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        sys.modules["folder_paths"] = _FP({"loras": self.root})
        self.addCleanup(sys.modules.pop, "folder_paths", None)
        self.addCleanup(self._tmp.cleanup)
        p = mock.patch.object(downloads.shutil, "disk_usage",
                              return_value=_Usage(10**12, 0, 10**12))
        p.start()
        self.addCleanup(p.stop)

    def target(self, name="example-lora.safetensors"):
        return os.path.join(self.root, "ComfyLink", name)

    def reported(self, relay):
        """(status, kwargs) of the single result the relay received."""
        self.assertEqual(relay.download_result.await_count, 1)
        c = relay.download_result.await_args
        return c.args[1], c.kwargs

    def assert_no_part(self):
        d = os.path.join(self.root, "ComfyLink")
        leftovers = [n for n in os.listdir(d)] if os.path.isdir(d) else []
        self.assertEqual([n for n in leftovers if n.endswith(".part")], [])


# ── happy path + headers ──────────────────────────────────────────────────────

class TestHappyPath(_Base):
    async def test_redirect_is_followed_without_the_token(self):
        relay = _relay()
        session = _Session([_redirect(), _ok()])
        status = await downloads.run_download(relay, session, _job())

        self.assertEqual(status, "done")
        first, second = session.calls
        self.assertEqual(first["url"], _URL)
        self.assertEqual(first["headers"]["Authorization"], "Bearer tok-test")
        self.assertFalse(first["allow_redirects"])
        self.assertEqual(second["url"], _CDN)
        self.assertNotIn("Authorization", second["headers"],
                         "token must not go past the first hop")
        for c in session.calls:
            self.assertEqual(c["headers"]["User-Agent"], downloads.USER_AGENT)
        self.assertTrue(downloads.USER_AGENT.startswith("ComfyLink-Plugin/"))

        with open(self.target(), "rb") as f:
            self.assertEqual(f.read(), _BODY)
        self.assert_no_part()
        st, kw = self.reported(relay)
        self.assertEqual(st, "done")
        self.assertEqual(kw, {"final_name": "ComfyLink/example-lora.safetensors",
                              "sha256": _SHA})
        # Progress went out at least once, with ints.
        self.assertGreaterEqual(relay.download_progress.await_count, 1)
        _id, done, total = relay.download_progress.await_args.args
        self.assertEqual((_id, done, total), ("dl-0001", len(_BODY), len(_BODY)))

    async def test_no_token_sends_no_auth_header(self):
        for token in ("", None):
            with self.subTest(token=token):
                job = _job(auth_token=token, auth_expires_at=None)
                session = _Session([_redirect(), _ok()])
                relay = _relay()
                status = await downloads.run_download(relay, session, job)
                self.assertEqual(status, "done")
                for c in session.calls:
                    self.assertNotIn("Authorization", c["headers"])
                    self.assertEqual(c["headers"]["User-Agent"], downloads.USER_AGENT)
                os.remove(self.target())

    async def test_no_token_key_at_all_is_fine(self):
        job = _job()
        del job["auth_token"]
        session = _Session([_ok()])
        self.assertEqual(await downloads.run_download(_relay(), session, job), "done")
        self.assertNotIn("Authorization", session.calls[0]["headers"])

    async def test_sidecar_is_the_generic_schema_1_shape(self):
        job = _job()
        job["meta"].update({"auth_token": "leak-me", "download_url": _URL,
                            "something_else": "x", "model_id": 11})
        await downloads.run_download(_relay(), _Session([_ok()]), job)
        with open(self.target() + _SIDECAR, encoding="utf-8") as f:
            raw = f.read()
        side = json.loads(raw)
        self.assertEqual(set(side), _SIDECAR_KEYS)
        self.assertEqual(side["schema"], 1)
        self.assertEqual(side["source"], "civitai")
        self.assertEqual(side["source_ref"], "4242/77")
        self.assertEqual(side["name"], "Example Model")
        self.assertEqual(side["version"], "v1")
        self.assertEqual(side["type"], "LORA")
        self.assertEqual(side["base_model"], "Example Base")
        self.assertEqual(side["trigger_words"], ["examplestyle"])
        self.assertEqual(side["page_url"], _PAGE)
        self.assertEqual(side["file_name"], "example-lora.safetensors")
        self.assertEqual(side["sha256"], _SHA)
        self.assertEqual(side["size_bytes"], len(_BODY))
        self.assertEqual(side["extra"], {"model_id": 11, "version_id": 4242, "file_id": 77})
        # ISO 8601 UTC, parseable, recent.
        self.assertRegex(side["downloaded_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertNotIn("tok-test", raw)
        self.assertNotIn("leak-me", raw)
        self.assertNotIn("civitai.com/api", raw)
        self.assertNotIn("something_else", raw)
        self.assertNotIn("Civitai", raw)  # no site name anywhere but `source`

    async def test_sidecar_source_is_the_rows_source(self):
        with mock.patch.dict(downloads.SOURCE_HOSTS, {"othersite": ("example.org",)}):
            job = _job(source="othersite", source_ref="abc:1",
                       download_url="https://dl.example.org/f/1")
            await downloads.run_download(_relay(), _Session([_ok()]), job)
        with open(self.target() + _SIDECAR, encoding="utf-8") as f:
            side = json.load(f)
        self.assertEqual((side["source"], side["source_ref"]), ("othersite", "abc:1"))

    async def test_sidecar_absent_meta_is_nulls_not_missing_keys(self):
        await downloads.run_download(_relay(), _Session([_ok()]), _job(meta=None))
        with open(self.target() + _SIDECAR, encoding="utf-8") as f:
            side = json.load(f)
        self.assertEqual(set(side), _SIDECAR_KEYS)
        self.assertIsNone(side["name"])
        self.assertIsNone(side["page_url"])
        self.assertEqual(side["trigger_words"], [])
        self.assertEqual(side["extra"], {})

    def test_sidecar_fields_take_snake_case_only_and_drop_junk(self):
        f = downloads.sidecar_fields({
            "modelName": "camel is ignored", "name": " N ", "version": 3,
            "type": ["not", "text"], "base_model": True,
            "trigger_words": ["a", 3, "", " b "] + ["w"] * 100,
            "page_url": "http://insecure.example/x",
            "auth_token": "x", "download_url": "y", "model_id": 1})
        self.assertEqual(f["name"], "N")
        self.assertEqual(f["version"], "3")
        self.assertNotIn("type", f)
        self.assertNotIn("base_model", f)
        self.assertEqual(f["trigger_words"][:2], ["a", "b"])
        self.assertEqual(len(f["trigger_words"]), 50)
        self.assertNotIn("page_url", f)
        self.assertEqual(set(f), {"name", "version", "trigger_words"})
        self.assertEqual(downloads.sidecar_fields(None), {})
        self.assertEqual(downloads.sidecar_fields({"name": "x" * 1000})["name"], "x" * 256)
        self.assertEqual(downloads.sidecar_fields({"page_url": "https://a.example/p"}),
                         {"page_url": "https://a.example/p"})

    def test_extra_is_bounded(self):
        # Non-object ⇒ {}.
        for junk in (None, "s", 1, ["a"], True):
            with self.subTest(junk=junk):
                self.assertEqual(downloads.bounded_extra(junk), {})
        # Value types: scalars and str lists survive; the rest is dropped.
        e = downloads.bounded_extra({
            "s": "x" * 1000, "i": 7, "f": 1.5, "b": False, "n": None,
            "l": ["a", "b"] + ["c"] * 100, "lm": ["a", 1], "d": {"k": "v"},
            "t": ("a",), "": "empty key", 5: "int key"})
        self.assertEqual(e["s"], "x" * 256)
        self.assertEqual((e["i"], e["f"], e["b"], e["n"]), (7, 1.5, False, None))
        self.assertEqual(len(e["l"]), 50)
        self.assertEqual(e["t"], ["a"])
        self.assertNotIn("lm", e)  # mixed list dropped whole
        self.assertNotIn("d", e)   # nested object dropped
        self.assertNotIn("", e)
        self.assertEqual(e["5"], "int key")
        # Key cap: 32, in arrival order.
        many = {f"k{i:03d}": i for i in range(100)}
        e = downloads.bounded_extra(many)
        self.assertEqual(len(e), 32)
        self.assertEqual(sorted(e), [f"k{i:03d}" for i in range(32)])
        # Through sidecar_fields, the same bound applies and an empty extra is
        # left out (the writer puts {} back).
        f = downloads.sidecar_fields({"extra": many})
        self.assertEqual(len(f["extra"]), 32)
        self.assertNotIn("extra", downloads.sidecar_fields({"extra": {"d": {}}}))

    async def test_no_expected_hash_skips_the_comparison(self):
        # Row without sha256: whatever arrives is accepted, never hash_mismatch,
        # and the sidecar records the digest we computed.
        other = b"a different body than the fixture"
        for empty in ("", None):
            with self.subTest(sha256=empty):
                relay = _relay()
                job = _job(sha256=empty, file_name=f"nohash-{len(str(empty))}.safetensors")
                status = await downloads.run_download(relay, _Session([_ok(other)]), job)
                self.assertEqual(status, "done")
                st, kw = self.reported(relay)
                self.assertEqual(st, "done")
                self.assertEqual(kw["sha256"], hashlib.sha256(other).hexdigest())
                with open(self.target(job["file_name"]) + _SIDECAR, encoding="utf-8") as f:
                    self.assertEqual(json.load(f)["sha256"], kw["sha256"])
        self.assert_no_part()


# ── classified failures ───────────────────────────────────────────────────────

class TestFailures(_Base):
    async def _run(self, job=None, responses=(), relay=None):
        relay = relay or _relay()
        session = _Session(responses)
        status = await downloads.run_download(relay, session, job or _job())
        return status, relay, session

    async def test_unknown_folder(self):
        status, relay, session = await self._run(_job(folder="not-a-folder"))
        self.assertEqual(status, "failed")
        self.assertEqual(self.reported(relay)[1]["error_code"], "folder_unknown")
        self.assertEqual(session.calls, [])

    async def test_disk_full(self):
        with mock.patch.object(downloads.shutil, "disk_usage",
                               return_value=_Usage(10**12, 0, len(_BODY) + 1)):
            status, relay, session = await self._run()
        self.assertEqual(self.reported(relay)[1]["error_code"], "disk_full")
        self.assertEqual(session.calls, [])

    async def test_enospc_while_writing_is_disk_full(self):
        def boom(f, h, chunk):
            raise OSError(28, "No space left on device")

        with mock.patch.object(downloads, "_write_and_hash", boom):
            status, relay, _ = await self._run(responses=[_ok()])
        self.assertEqual(self.reported(relay)[1]["error_code"], "disk_full")
        self.assert_no_part()

    async def test_url_must_be_https_on_a_host_of_the_source(self):
        for url in ("http://civitai.com/api/download/models/1",
                    "https://evil.example/civitai.com/x",
                    "https://notcivitai.com/api/download/models/1",
                    "", None):
            with self.subTest(url=url):
                status, relay, session = await self._run(_job(download_url=url))
                self.assertEqual(self.reported(relay)[1]["error_code"], "not_found")
                self.assertEqual(session.calls, [])
        self.assertTrue(downloads.url_allowed("https://civitai.com/api/x", "civitai"))
        self.assertTrue(downloads.url_allowed("https://api.civitai.com/x", "civitai"))
        # The allowlist is PER SOURCE: a civitai URL is not valid for another one.
        self.assertFalse(downloads.url_allowed("https://civitai.com/api/x", "othersite"))
        self.assertFalse(downloads.url_allowed("https://civitai.com/api/x", ""))
        self.assertFalse(downloads.url_allowed("https://civitai.com/api/x", None))

    async def test_unknown_source_is_source_unsupported(self):
        for source in ("hf", "", None, "CIVITAI"):
            with self.subTest(source=source):
                status, relay, session = await self._run(_job(source=source))
                self.assertEqual(status, "failed")
                kw = self.reported(relay)[1]
                self.assertEqual(kw["error_code"], "source_unsupported")
                self.assertEqual(kw["error_code"], downloads.SOURCE_UNSUPPORTED)
                self.assertEqual(session.calls, [])  # nothing fetched
        self.assertFalse(os.path.exists(self.target()))

    async def test_a_source_added_to_the_table_just_works(self):
        with mock.patch.dict(downloads.SOURCE_HOSTS, {"othersite": ("example.org",)}):
            status, relay, session = await self._run(
                _job(source="othersite", download_url="https://cdn.example.org/m/1"),
                responses=[_ok()])
        self.assertEqual(status, "done")
        self.assertEqual(session.calls[0]["url"], "https://cdn.example.org/m/1")

    async def test_401_and_403_are_auth_expired(self):
        for status in (401, 403):
            for token in ("tok-test", ""):
                with self.subTest(status=status, token=token):
                    _, relay, _ = await self._run(_job(auth_token=token),
                                                  responses=[_Resp(status)])
                    kw = self.reported(relay)[1]
                    self.assertEqual(kw["error_code"], "auth_expired")
                    self.assertNotIn("Civitai", kw["error"])
        self.assert_no_part()

    async def test_redirect_to_login_is_auth_expired(self):
        _, relay, session = await self._run(
            responses=[_redirect("https://civitai.com/login?returnUrl=%2Fx")])
        self.assertEqual(self.reported(relay)[1]["error_code"], "auth_expired")
        self.assertEqual(len(session.calls), 1)

    async def test_404_is_not_found(self):
        _, relay, _ = await self._run(responses=[_Resp(404)])
        self.assertEqual(self.reported(relay)[1]["error_code"], "not_found")

    async def test_html_200_is_auth_expired_and_never_saved(self):
        # A 200 whose body is a web page is a login wall, not the model: the app
        # re-sends a token. Even with no expected digest nothing gets written.
        for sha in (_SHA, ""):
            with self.subTest(sha256=sha):
                _, relay, _ = await self._run(
                    _job(sha256=sha),
                    responses=[_ok(b"<html>login</html>", ctype="text/html; charset=utf-8")])
                self.assertEqual(self.reported(relay)[1]["error_code"], "auth_expired")
        self.assertFalse(os.path.exists(self.target()))
        self.assert_no_part()

    async def test_5xx_and_connection_errors_are_network(self):
        _, relay, _ = await self._run(responses=[_Resp(503)])
        self.assertEqual(self.reported(relay)[1]["error_code"], "network")

        async def refused(*a, **k):
            raise aiohttp.ClientConnectionError("connection refused")

        with mock.patch.object(downloads, "_open_stream", refused):
            _, relay, _ = await self._run()
        self.assertEqual(self.reported(relay)[1]["error_code"], "network")
        self.assert_no_part()

    async def test_coding_error_is_unknown_not_network(self):
        # P-11: a TypeError in our own code must not be reported as the user's
        # network acting up. It is `unknown`, and logged with its traceback.
        async def bug(*a, **k):
            raise TypeError("wrong arity")

        with mock.patch.object(downloads, "_stream_to_part", bug), \
                self.assertLogs("comfylink", level="ERROR") as logs:
            status, relay, _ = await self._run(responses=[])
        self.assertEqual(status, "failed")
        kw = self.reported(relay)[1]
        self.assertEqual(kw["error_code"], "unknown")
        self.assertIn("TypeError", kw["error"])
        self.assertTrue(any("Traceback" in line for line in logs.output))

    async def test_hash_mismatch_deletes_the_part(self):
        _, relay, _ = await self._run(_job(sha256="ab" * 32), responses=[_ok()])
        self.assertEqual(self.reported(relay)[1]["error_code"], "hash_mismatch")
        self.assert_no_part()
        self.assertFalse(os.path.exists(self.target()))
        self.assertFalse(os.path.exists(self.target() + _SIDECAR))

    async def test_expected_hash_is_case_insensitive(self):
        _, relay, _ = await self._run(_job(sha256=_SHA.upper()), responses=[_ok()])
        self.assertEqual(self.reported(relay)[0], "done")

    async def test_too_many_redirects(self):
        _, relay, _ = await self._run(
            responses=[_redirect() for _ in range(downloads.MAX_REDIRECTS + 1)])
        self.assertEqual(self.reported(relay)[1]["error_code"], "network")

    async def test_result_report_failure_does_not_raise(self):
        relay = _relay()
        relay.download_result.side_effect = RuntimeError("relay down")
        status = await downloads.run_download(relay, _Session([_ok()]), _job())
        self.assertEqual(status, "done")  # the file is there; the reaper reconciles

    async def test_claim_without_id_is_ignored(self):
        relay = _relay()
        self.assertEqual(await downloads.run_download(relay, _Session(), {}), "failed")
        relay.download_result.assert_not_awaited()


# ── same-name files ───────────────────────────────────────────────────────────

class TestExistingFiles(_Base):
    def _plant(self, name, data):
        os.makedirs(os.path.join(self.root, "ComfyLink"), exist_ok=True)
        with open(self.target(name), "wb") as f:
            f.write(data)

    async def test_same_name_same_hash_is_not_redownloaded(self):
        self._plant("example-lora.safetensors", _BODY)
        relay = _relay()
        session = _Session([])  # any request would raise
        status = await downloads.run_download(relay, session, _job())
        self.assertEqual(status, "done")
        self.assertEqual(session.calls, [])
        st, kw = self.reported(relay)
        self.assertEqual((st, kw["final_name"], kw["sha256"]),
                         ("done", "ComfyLink/example-lora.safetensors", _SHA))

    async def test_sidecar_digest_short_circuits_the_hashing(self):
        # With a sidecar we trust its digest and never read the (huge) file.
        self._plant("example-lora.safetensors", b"anything")
        with open(self.target() + _SIDECAR, "w") as f:
            json.dump({"schema": 1, "sha256": _SHA}, f)
        with mock.patch.object(downloads, "file_sha256",
                               side_effect=AssertionError("must not hash")):
            status = await downloads.run_download(_relay(), _Session([]), _job())
        self.assertEqual(status, "done")

    async def test_same_name_different_hash_gets_a_ref_suffix(self):
        self._plant("example-lora.safetensors", b"the user's own file")
        relay = _relay()
        status = await downloads.run_download(relay, _Session([_ok()]), _job())
        self.assertEqual(status, "done")
        # Theirs untouched, ours beside it, suffixed from source_ref "4242/77".
        with open(self.target(), "rb") as f:
            self.assertEqual(f.read(), b"the user's own file")
        ours = self.target("example-lora-4242-77.safetensors")
        with open(ours, "rb") as f:
            self.assertEqual(f.read(), _BODY)
        self.assertTrue(os.path.exists(ours + _SIDECAR))
        with open(ours + _SIDECAR, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["file_name"], "example-lora-4242-77.safetensors")
        self.assertEqual(self.reported(relay)[1]["final_name"],
                         "ComfyLink/example-lora-4242-77.safetensors")

    async def test_suffix_without_a_ref_falls_back_to_the_digest(self):
        self._plant("example-lora.safetensors", b"the user's own file")
        relay = _relay()
        await downloads.run_download(relay, _Session([_ok()]), _job(source_ref=""))
        self.assertEqual(self.reported(relay)[1]["final_name"],
                         f"ComfyLink/example-lora-{_SHA[:12]}.safetensors")

    def test_ref_tag_derivation(self):
        cases = {
            "4242/77": "4242-77",
            "4242": "4242",
            "org/repo@main:file.safetensors": "org-repo-main-file.safetensors",
            "a+b": "a-b",
            "/leading/and/trailing/": "leading-and-trailing",
            "..": "",              # nothing usable ⇒ falls through
            "x" * 300: "x" * 40,
            "名字/1": "1",
        }
        for ref, want in cases.items():
            with self.subTest(ref=ref):
                got = downloads.ref_tag({"source_ref": ref, "sha256": "", "id": ""})
                if want:
                    self.assertEqual(got, want)
                else:
                    self.assertEqual(got, "x")  # the last-resort fallback
                self.assertRegex(got, r"^[A-Za-z0-9._-]+$")
        self.assertEqual(downloads.ref_tag({"source_ref": "", "sha256": "ab" * 32}),
                         "ab" * 6)
        self.assertEqual(downloads.ref_tag({"source_ref": None, "id": "dl-0001"}), "dl-0001")

    async def test_file_name_is_sanitised(self):
        job = _job(file_name="../../..\\evil\x00name?.safetensors")
        status = await downloads.run_download(_relay(), _Session([_ok()]), job)
        self.assertEqual(status, "done")
        self.assertTrue(os.path.exists(self.target("evilname.safetensors")))

    def test_safe_file_name_cases(self):
        cases = {
            "plain.safetensors": "plain.safetensors",
            "dir/sub/x.safetensors": "x.safetensors",
            "C:\\models\\y.safetensors": "y.safetensors",
            "..": "model.bin",
            "": "model.bin",
            None: "model.bin",
            " .hidden ": "hidden",
            "a\tb\nc.pt": "abc.pt",
            "x" * 500: "x" * 200,
        }
        for raw, want in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(downloads.safe_file_name(raw), want)


# ── cancel / terminal ─────────────────────────────────────────────────────────

class TestCancelAndTerminal(_Base):
    async def test_cancel_receipt_aborts_and_reports_canceled(self):
        relay = _relay(cancel=True)
        status = await downloads.run_download(relay, _Session([_ok()]), _job())
        self.assertEqual(status, "canceled")
        self.assert_no_part()
        self.assertFalse(os.path.exists(self.target()))
        st, kw = self.reported(relay)
        self.assertEqual((st, kw["error_code"]), ("canceled", "canceled"))

    async def test_progress_409_stops_without_reporting(self):
        relay = _relay()
        relay.download_progress.side_effect = RelayError("terminal", 409)
        status = await downloads.run_download(relay, _Session([_ok()]), _job())
        self.assertEqual(status, "terminal")
        relay.download_result.assert_not_awaited()
        self.assert_no_part()

    async def test_progress_blip_does_not_fail_the_download(self):
        relay = _relay()
        relay.download_progress.side_effect = RelayError("503", 503)
        status = await downloads.run_download(relay, _Session([_ok()]), _job())
        self.assertEqual(status, "done")

    async def test_task_cancellation_removes_the_part(self):
        # Pairing torn down mid-transfer (shutdown / unpair): the .part goes.
        entered = asyncio.Event()

        class _Slow(_Resp):
            async def iter_chunked(self, n):
                yield b"x"
                entered.set()
                await asyncio.sleep(60)

        relay = _relay()
        session = _Session([_Slow(200, {"Content-Type": "application/octet-stream"})])
        task = asyncio.create_task(downloads.run_download(relay, session, _job()))
        await asyncio.wait_for(entered.wait(), 1)
        self.assertTrue(os.path.exists(self.target() + ".part"))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assert_no_part()
        relay.download_result.assert_not_awaited()


# ── startup cleanup ───────────────────────────────────────────────────────────

class TestCleanupParts(unittest.TestCase):
    def test_removes_only_parts_under_comfylink(self):
        with tempfile.TemporaryDirectory() as d:
            loras_root = os.path.join(d, "loras")
            ckpt_root = os.path.join(d, "checkpoints")
            os.makedirs(os.path.join(loras_root, "ComfyLink"))
            os.makedirs(ckpt_root)  # no ComfyLink subdir: must be tolerated
            part = os.path.join(loras_root, "ComfyLink", "a.safetensors.part")
            keep = os.path.join(loras_root, "ComfyLink", "b.safetensors")
            other = os.path.join(loras_root, "elsewhere.part")
            for p in (part, keep, other):
                with open(p, "wb") as f:
                    f.write(b"x")
            sys.modules["folder_paths"] = _FP({"loras": loras_root,
                                               "checkpoints": ckpt_root})
            try:
                self.assertEqual(downloads.cleanup_parts(), 1)
            finally:
                sys.modules.pop("folder_paths", None)
            self.assertFalse(os.path.exists(part))
            self.assertTrue(os.path.exists(keep))
            self.assertTrue(os.path.exists(other), "only ComfyLink/ is ours to sweep")

    def test_outside_comfyui_is_a_noop(self):
        sys.modules.pop("folder_paths", None)
        self.assertEqual(downloads.cleanup_parts(), 0)


# ── worker: dispatch + loop ───────────────────────────────────────────────────

class _FakePairing:
    def __init__(self, backend_id="b1"):
        self.backend_id = backend_id
        self.loras_hash = ""
        self.loras_synced_at = 0.0
        self.account = ""
        self.object_info_hash = ""
        self.object_info_synced_at = 0.0


class TestDownloadsPending(unittest.TestCase):
    def test_parsing(self):
        self.assertEqual(worker._downloads_pending({}), 0)
        self.assertEqual(worker._downloads_pending({"downloads_pending": 3}), 3)
        self.assertEqual(worker._downloads_pending({"downloads_pending": "2"}), 2)
        for junk in (None, "", "soon", -1, True, [], {}):
            with self.subTest(junk=junk):
                self.assertEqual(worker._downloads_pending({"downloads_pending": junk}), 0)
        self.assertEqual(worker._downloads_pending(None), 0)


class TestMaybeRunDownloads(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.started = []

        async def fake_loop(relay, pairing, comfy=None):
            self.started.append(pairing.backend_id)
            await asyncio.sleep(0)

        p = mock.patch.object(worker, "_download_loop", fake_loop)
        p.start()
        self.addCleanup(p.stop)

    def test_dispatch_is_synchronous(self):
        self.assertFalse(asyncio.iscoroutinefunction(worker._maybe_run_downloads))

    async def test_no_field_or_zero_starts_nothing(self):
        for body in ({}, {"downloads_pending": 0}, {"other": 1}):
            self.assertIsNone(worker._maybe_run_downloads(
                mock.AsyncMock(), _FakePairing(), body, None))
        self.assertEqual(self.started, [])

    async def test_a_positive_count_starts_one_loop(self):
        task = worker._maybe_run_downloads(
            mock.AsyncMock(), _FakePairing(), {"downloads_pending": 2}, None)
        self.assertIsNotNone(task)
        await task
        self.assertEqual(self.started, ["b1"])

    async def test_a_running_loop_is_not_duplicated(self):
        release = asyncio.Event()

        async def slow_loop(relay, pairing, comfy=None):
            self.started.append(pairing.backend_id)
            await release.wait()

        with mock.patch.object(worker, "_download_loop", slow_loop):
            task = worker._maybe_run_downloads(
                mock.AsyncMock(), _FakePairing(), {"downloads_pending": 1}, None)
            await asyncio.sleep(0)
            for _ in range(5):
                same = worker._maybe_run_downloads(
                    mock.AsyncMock(), _FakePairing(), {"downloads_pending": 1}, task)
                self.assertIs(same, task)
            release.set()
            await task
        self.assertEqual(self.started, ["b1"])

    async def test_finished_loop_is_restarted_on_the_next_signal(self):
        task = worker._maybe_run_downloads(
            mock.AsyncMock(), _FakePairing(), {"downloads_pending": 1}, None)
        await task
        again = worker._maybe_run_downloads(
            mock.AsyncMock(), _FakePairing(), {"downloads_pending": 1}, task)
        self.assertIsNot(again, task)
        await again
        self.assertEqual(self.started, ["b1", "b1"])

    async def test_unsupported_relay_is_inert(self):
        with mock.patch.object(worker, "_downloads_unsupported", True):
            self.assertIsNone(worker._maybe_run_downloads(
                mock.AsyncMock(), _FakePairing(), {"downloads_pending": 5}, None))
        self.assertEqual(self.started, [])


class TestDownloadLoop(unittest.IsolatedAsyncioTestCase):
    async def test_claims_until_204_and_refreshes_after_each_success(self):
        relay = mock.AsyncMock()
        relay.claim_download.side_effect = [_job(id="a"), _job(id="b"), None]
        ran, after = [], []

        async def fake_run(relay_, session_, job):
            ran.append(job["id"])
            return "done"

        async def fake_after(relay_, comfy_, pairing_):
            after.append(pairing_.backend_id)

        with mock.patch.object(downloads, "run_download", fake_run), \
                mock.patch.object(worker, "_after_download", fake_after):
            await worker._download_loop(relay, _FakePairing(), None)
        self.assertEqual(ran, ["a", "b"])
        self.assertEqual(after, ["b1", "b1"])
        self.assertEqual(relay.claim_download.await_count, 3)

    async def test_failed_download_does_not_refresh(self):
        relay = mock.AsyncMock()
        relay.claim_download.side_effect = [_job(), None]
        after = mock.AsyncMock()
        with mock.patch.object(downloads, "run_download",
                               mock.AsyncMock(return_value="failed")), \
                mock.patch.object(worker, "_after_download", after):
            await worker._download_loop(relay, _FakePairing(), None)
        after.assert_not_awaited()

    async def test_claim_404_disables_downloads_for_the_process(self):
        relay = mock.AsyncMock()
        relay.claim_download.side_effect = RelayError("no route", 404)
        with mock.patch.object(worker, "_downloads_unsupported", False):
            await worker._download_loop(relay, _FakePairing(), None)
            self.assertTrue(worker._downloads_unsupported)

    async def test_other_claim_errors_end_the_loop_quietly(self):
        relay = mock.AsyncMock()
        relay.claim_download.side_effect = RuntimeError("blip")
        with mock.patch.object(worker, "_downloads_unsupported", False):
            await worker._download_loop(relay, _FakePairing(), None)
            self.assertFalse(worker._downloads_unsupported)

    async def test_after_download_bypasses_the_watermarks(self):
        relay = mock.AsyncMock()
        comfy = mock.AsyncMock()
        refresh = mock.AsyncMock()
        scan = mock.AsyncMock()
        pairing = _FakePairing()
        with mock.patch.object(worker, "_refresh_object_info", refresh), \
                mock.patch.object(worker, "_scan_and_report", scan):
            await worker._after_download(relay, comfy, pairing)
        self.assertEqual(refresh.await_args.args[:3], (relay, comfy, pairing))
        self.assertGreater(refresh.await_args.args[3], 1_700_000_000)
        self.assertGreater(scan.await_args.args[2], 1_700_000_000)

    async def test_one_download_at_a_time_across_pairings(self):
        overlap = {"now": 0, "max": 0}
        relay = mock.AsyncMock()
        relay.claim_download.side_effect = [_job(), None, _job(), None]

        async def fake_run(relay_, session_, job):
            overlap["now"] += 1
            overlap["max"] = max(overlap["max"], overlap["now"])
            await asyncio.sleep(0.02)
            overlap["now"] -= 1
            return "failed"

        with mock.patch.object(downloads, "run_download", fake_run):
            await asyncio.gather(worker._download_loop(relay, _FakePairing("b1")),
                                 worker._download_loop(relay, _FakePairing("b2")))
        self.assertEqual(overlap["max"], 1)


class TestHeartbeatWiring(unittest.IsolatedAsyncioTestCase):
    async def test_download_task_is_cancelled_with_the_pairing(self):
        pairing = _FakePairing()
        relay = mock.AsyncMock()
        relay.heartbeat.return_value = {"downloads_pending": 1}
        entered = asyncio.Event()
        cancelled = []

        async def slow_loop(relay_, pairing_, comfy_=None):
            entered.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        state = mock.Mock()
        state.get_pairing.return_value = pairing
        with mock.patch.object(worker, "STATE", state), \
                mock.patch.object(worker, "HEARTBEAT_INTERVAL", 0.01), \
                mock.patch.object(worker, "_download_loop", slow_loop):
            hb = asyncio.create_task(worker._heartbeat_loop(relay, pairing, None))
            await asyncio.wait_for(entered.wait(), 1)
            hb.cancel()
            try:
                await hb
            except asyncio.CancelledError:
                pass
        self.assertEqual(cancelled, [True])


# ── relay client endpoints ────────────────────────────────────────────────────

class _Auth:
    async def token(self):
        return "device-token-fake"


def _client():
    relay = RelayClient.__new__(RelayClient)
    relay._session = mock.MagicMock()
    relay._base = "https://relay.example"
    relay._auth = _Auth()
    return relay


def _get_ctx(resp):
    ctx = mock.MagicMock()
    ctx.__aenter__ = mock.AsyncMock(return_value=resp)
    ctx.__aexit__ = mock.AsyncMock(return_value=False)
    return ctx


class TestRelayDownloadEndpoints(unittest.IsolatedAsyncioTestCase):
    async def test_claim_204_is_none(self):
        relay = _client()
        relay._session.get = mock.MagicMock(return_value=_get_ctx(mock.MagicMock(status=204)))
        self.assertIsNone(await relay.claim_download("b1"))
        kw = relay._session.get.call_args.kwargs
        self.assertEqual(relay._session.get.call_args.args[0],
                         "https://relay.example/v1/downloads/claim")
        self.assertEqual(kw["params"], {"backend_id": "b1"})
        self.assertEqual(kw["headers"]["Authorization"], "Bearer device-token-fake")

    async def test_claim_200_returns_the_row(self):
        relay = _client()
        resp = mock.MagicMock(status=200)
        resp.json = mock.AsyncMock(return_value={"id": "dl-1"})
        relay._session.get = mock.MagicMock(return_value=_get_ctx(resp))
        self.assertEqual(await relay.claim_download("b1"), {"id": "dl-1"})

    async def test_claim_404_propagates(self):
        relay = _client()
        resp = mock.MagicMock(status=404)
        resp.text = mock.AsyncMock(return_value="not found")
        relay._session.get = mock.MagicMock(return_value=_get_ctx(resp))
        with self.assertRaises(RelayError) as cm:
            await relay.claim_download("b1")
        self.assertEqual(cm.exception.status, 404)

    async def test_progress_body_and_path(self):
        relay = _client()
        calls = []

        async def fake_json(method, path, body, **kw):
            calls.append((method, path, body))
            return {"cancel": True}

        relay._json = fake_json
        self.assertEqual(await relay.download_progress("dl-1", 5.0, 10.0), {"cancel": True})
        self.assertEqual(calls, [("POST", "/v1/downloads/dl-1/progress",
                                  {"bytes": 5, "total": 10, "status": "running"})])
        self.assertIsInstance(calls[0][2]["bytes"], int)

    async def test_result_is_delivery_critical(self):
        relay = _client()
        calls, delivered = [], []

        async def fake_json(method, path, body, **kw):
            calls.append((method, path, body))
            return {}

        async def fake_deliver(what, thunk):
            delivered.append(what)
            return await thunk()

        relay._json = fake_json
        relay._deliver = fake_deliver
        await relay.download_result("dl-1", "done", final_name="ComfyLink/x.safetensors",
                                    sha256="00" * 32)
        self.assertEqual(delivered, ["download_result[dl-1]"])
        self.assertEqual(calls, [("POST", "/v1/downloads/dl-1/result",
                                  {"status": "done", "error": "", "error_code": "",
                                   "final_name": "ComfyLink/x.safetensors",
                                   "sha256": "00" * 32})])

    def test_session_property_exposes_the_shared_session(self):
        relay = _client()
        self.assertIs(relay.session, relay._session)


class TestManifestReadsSidecar(unittest.TestCase):
    """The inventory half: a ComfyLink/ entry carries meta.origin."""

    def test_origin_manifest_meta_is_bounded(self):
        meta = loras.origin_manifest_meta({
            "source": "civitai", "source_ref": 4242, "name": "x" * 1000,
            "trigger_words": ["a", 3, " b "] + ["w"] * 100, "type": "",
            "sha256": "no", "base_model": True, "version": ["v"],
            "page_url": "http://insecure.example/x", "file_name": "f",
            "extra": {"model_id": 1}, "downloaded_at": "2026-01-01T00:00:00Z"})
        self.assertEqual(meta["source"], "civitai")
        self.assertEqual(meta["source_ref"], "4242")
        self.assertEqual(len(meta["name"]), loras.META_VALUE_MAX)
        self.assertEqual(meta["trigger_words"][:2], ["a", "b"])
        self.assertEqual(len(meta["trigger_words"]), loras._ORIGIN_MAX_WORDS)
        self.assertEqual(set(meta), {"source", "source_ref", "name", "trigger_words"})
        self.assertEqual(loras.origin_manifest_meta(None), {})
        self.assertEqual(loras.origin_manifest_meta({"page_url": "https://a.example/p"}),
                         {"page_url": "https://a.example/p"})

    def test_written_sidecar_round_trips_into_origin(self):
        # What downloads.py writes is exactly what loras.py lifts, minus extra
        # and the file facts.
        doc = downloads.sidecar_document(_job(), downloads.sidecar_fields(_job()["meta"]),
                                         "example-lora.safetensors", _SHA, len(_BODY))
        self.assertEqual(loras.origin_manifest_meta(doc), {
            "source": "civitai", "source_ref": "4242/77", "name": "Example Model",
            "version": "v1", "type": "LORA", "base_model": "Example Base",
            "trigger_words": ["examplestyle"], "page_url": _PAGE})

    def test_is_downloaded_name(self):
        self.assertTrue(loras.is_downloaded_name("ComfyLink/a.safetensors"))
        self.assertTrue(loras.is_downloaded_name("ComfyLink\\a.safetensors"))
        self.assertFalse(loras.is_downloaded_name("ComfyLinkX/a.safetensors"))
        self.assertFalse(loras.is_downloaded_name("a.safetensors"))
        self.assertFalse(loras.is_downloaded_name("style/ComfyLink/a.safetensors"))


if __name__ == "__main__":
    unittest.main()
