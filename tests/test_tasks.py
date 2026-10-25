"""Tests for the backend-task mailbox (comfylink/tasks.py + worker wiring +
relay client endpoints).

Every fixture here is invented: file names, digests, refs, ids and folder
layouts are made up for the test and match nothing real.

What these pin:

  * DISPATCH BY KIND. ``HANDLERS`` is the registry; an unknown kind, a bad
    payload, a handler's ``TaskFailed`` and a handler's crash each become ONE
    ``ok: false`` report with the right code — ``run_task`` never raises.
  * PATH DISCIPLINE. A file is named as ``{folder, name}`` in the inventory's
    terms and resolved through ``folder_paths`` only: an unknown folder is
    ``folder_unknown``; a ``name`` ComfyUI does not enumerate is ``not_found``
    EVEN IF a file by that name exists on disk.
  * ``model_hash`` streams the digest off the event loop and reports
    ``{sha256, size_bytes}``.
  * ``model_sidecar_write`` writes the schema-1 document in the download
    pipeline's key order, ``downloaded_at: null`` + ``linked_at``, through the
    same allowlist (no stray keys, no secrets), atomically, and overwrites.
  * WORKER. ``_maybe_run_tasks`` is synchronous, idempotent while a loop runs,
    inert for an old relay (no field) or an unsupported one (404); the loop
    claims until 204 and re-scans only after a kind that changed the models.
  * RELAY. ``claim_task`` is a plain GET (204 ⇒ None, 404 propagates);
    ``post_task_result`` is delivery-critical and sends ``{ok, result?,
    error, error_code}``.

Run:  python -m unittest discover -s tests
"""

import asyncio
import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from comfylink import downloads, loras, tasks, worker  # noqa: E402
from comfylink.relay import RelayClient, RelayError  # noqa: E402


# ── fixtures ──────────────────────────────────────────────────────────────────

_BODY = b"not-a-real-model-" * 4096          # ~68 KB of fake "weights"
_SHA = hashlib.sha256(_BODY).hexdigest()
_PAGE = "https://models.example/pages/11?v=22"

_LINKED_KEYS = ["schema", "source", "source_ref", "name", "version", "type",
                "base_model", "trigger_words", "page_url", "file_name", "sha256",
                "size_bytes", "downloaded_at", "extra", "linked_at"]


class _FP:
    """folder_paths stand-in with the three attributes tasks.py reaches
    (through loras.py): ``folder_names_and_paths`` (is the kind configured),
    ``get_filename_list`` (the names ComfyUI enumerates) and
    ``get_full_path`` (the only way back to an absolute path)."""

    def __init__(self, folders: dict):
        self.folders = folders          # folder -> {relative name: absolute path}
        self.folder_names_and_paths = {
            k: ([os.sep + k], {".safetensors"}) for k in folders}

    def get_filename_list(self, folder):
        return list(self.folders.get(folder) or {})

    def get_full_path(self, folder, name):
        return (self.folders.get(folder) or {}).get(name)


def _sidecar(**over) -> dict:
    s = {
        "source": "examplesite", "source_ref": "11/22/33",
        "name": "Example Model", "version": "v2", "type": "LORA",
        "base_model": "Example Base", "trigger_words": ["examplestyle"],
        "page_url": _PAGE,
        "extra": {"model_id": 11, "version_id": 22, "file_id": 33},
    }
    s.update(over)
    return s


def _task(kind="model_hash", payload=None, **over) -> dict:
    t = {"id": "bt-0001", "backend_id": "b1", "kind": kind,
         "payload": payload if payload is not None else {"folder": "loras",
                                                         "name": "example-lora.safetensors"}}
    t.update(over)
    return t


class _FakePairing:
    def __init__(self, backend_id="b1"):
        self.backend_id = backend_id
        self.loras_hash = ""
        self.loras_synced_at = 0.0
        self.account = ""
        self.object_info_hash = ""
        self.object_info_synced_at = 0.0


class _Base(unittest.IsolatedAsyncioTestCase):
    """A temp ``loras`` root with one enumerated file and one stray file that
    is on disk but NOT enumerated (the path-discipline probe)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self.root, "example-lora.safetensors")
        with open(self.path, "wb") as f:
            f.write(_BODY)
        self.stray = os.path.join(self.root, "stray.safetensors")
        with open(self.stray, "wb") as f:
            f.write(b"stray")
        sub = os.path.join(self.root, "style")
        os.makedirs(sub)
        self.nested = os.path.join(sub, "nested.safetensors")
        with open(self.nested, "wb") as f:
            f.write(_BODY)
        self.fp = _FP({"loras": {"example-lora.safetensors": self.path,
                                 "style/nested.safetensors": self.nested,
                                 "ghost.safetensors": os.path.join(self.root, "ghost.safetensors")},
                       "checkpoints": {}})
        sys.modules["folder_paths"] = self.fp
        self.addCleanup(sys.modules.pop, "folder_paths", None)

    def sidecar_path(self, path=None):
        return (path or self.path) + loras.SIDECAR_SUFFIX

    def read_sidecar(self, path=None):
        with open(self.sidecar_path(path), encoding="utf-8") as f:
            return json.load(f)

    async def run_row(self, relay, **task):
        return await tasks.run_task(relay, _task(**task))

    def reported(self, relay):
        """(task_id, ok, kwargs) of the single result the relay received."""
        self.assertEqual(relay.post_task_result.await_count, 1)
        c = relay.post_task_result.await_args
        return c.args[0], c.args[1], c.kwargs


# ── registry / dispatch ───────────────────────────────────────────────────────

class TestDispatch(_Base):
    def test_registry_names_the_two_kinds(self):
        self.assertEqual(set(tasks.HANDLERS), {"model_hash", "model_sidecar_write"})
        self.assertEqual(tasks.CHANGES_MODELS, {"model_sidecar_write"})
        for h in tasks.HANDLERS.values():
            self.assertTrue(asyncio.iscoroutinefunction(h))

    async def test_unknown_kind_is_reported_not_raised(self):
        relay = mock.AsyncMock()
        self.assertIsNone(await self.run_row(relay, kind="model_delete"))
        tid, ok, kw = self.reported(relay)
        self.assertEqual(tid, "bt-0001")
        self.assertFalse(ok)
        self.assertEqual(kw["error_code"], "unsupported_kind")
        self.assertIsNone(kw["result"])
        self.assertIn("model_delete", kw["error"])

    async def test_non_object_payload_is_invalid(self):
        for payload in ("x", 3, [], None):
            with self.subTest(payload=payload):
                relay = mock.AsyncMock()
                row = dict(_task(), payload=payload)      # bypass the fixture default
                self.assertIsNone(await tasks.run_task(relay, row))
                self.assertEqual(self.reported(relay)[2]["error_code"], "invalid_payload")

    async def test_handler_crash_becomes_io_error_with_traceback(self):
        async def boom(payload):
            raise RuntimeError("coding error")

        relay = mock.AsyncMock()
        with mock.patch.dict(tasks.HANDLERS, {"model_hash": boom}), \
                self.assertLogs("comfylink", level="ERROR") as logs:
            self.assertIsNone(await self.run_row(relay))
        _tid, ok, kw = self.reported(relay)
        self.assertFalse(ok)
        self.assertEqual(kw["error_code"], "io_error")
        self.assertIn("RuntimeError", kw["error"])
        self.assertTrue(any("Traceback" in line for line in logs.output))

    async def test_success_returns_the_kind_and_posts_the_result(self):
        relay = mock.AsyncMock()
        self.assertEqual(await self.run_row(relay), "model_hash")
        _tid, ok, kw = self.reported(relay)
        self.assertTrue(ok)
        self.assertEqual(kw["result"], {"sha256": _SHA, "size_bytes": len(_BODY)})
        self.assertEqual(kw["error"], "")
        self.assertEqual(kw["error_code"], "")

    async def test_undelivered_report_does_not_raise(self):
        relay = mock.AsyncMock()
        relay.post_task_result.side_effect = RelayError("down", 409)
        self.assertEqual(await self.run_row(relay), "model_hash")

    async def test_cancellation_propagates(self):
        async def hang(payload):
            await asyncio.sleep(60)

        relay = mock.AsyncMock()
        with mock.patch.dict(tasks.HANDLERS, {"model_hash": hang}):
            t = asyncio.create_task(self.run_row(relay))
            await asyncio.sleep(0)
            t.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t
        relay.post_task_result.assert_not_awaited()


# ── model_hash ────────────────────────────────────────────────────────────────

class TestModelHash(_Base):
    async def test_happy_path_streams_off_the_loop(self):
        seen = []
        real = downloads.file_sha256

        def spy(path):
            seen.append(threading.current_thread().name)
            return real(path)

        with mock.patch.object(downloads, "file_sha256", spy):
            out = await tasks.model_hash({"folder": "loras", "name": "example-lora.safetensors"})
        self.assertEqual(out, {"sha256": _SHA, "size_bytes": len(_BODY)})
        self.assertEqual(len(seen), 1)
        self.assertNotIn(threading.current_thread().name, seen)

    async def test_subdirectory_name_resolves(self):
        out = await tasks.model_hash({"folder": "loras", "name": "style/nested.safetensors"})
        self.assertEqual(out["sha256"], _SHA)

    async def test_invalid_payload(self):
        for payload in ({}, {"folder": "loras"}, {"name": "x"},
                        {"folder": "loras", "name": ""}, {"folder": "loras", "name": 3},
                        {"folder": ["loras"], "name": "example-lora.safetensors"}):
            with self.subTest(payload=payload), self.assertRaises(tasks.TaskFailed) as cm:
                await tasks.model_hash(payload)
            self.assertEqual(cm.exception.code, "invalid_payload")

    async def test_folder_unknown(self):
        with self.assertRaises(tasks.TaskFailed) as cm:
            await tasks.model_hash({"folder": "embeddings", "name": "example-lora.safetensors"})
        self.assertEqual(cm.exception.code, "folder_unknown")

    async def test_folder_unknown_without_folder_paths(self):
        sys.modules.pop("folder_paths", None)
        with mock.patch.object(loras, "_folder_paths", return_value=None), \
                self.assertRaises(tasks.TaskFailed) as cm:
            await tasks.model_hash({"folder": "loras", "name": "example-lora.safetensors"})
        self.assertEqual(cm.exception.code, "folder_unknown")

    async def test_not_found_for_a_name_comfyui_does_not_enumerate(self):
        # On disk, but not in get_filename_list ⇒ it does not exist to us.
        self.assertTrue(os.path.isfile(self.stray))
        for name in ("stray.safetensors", "../stray.safetensors", self.stray,
                     "example-lora.safetensors/../stray.safetensors"):
            with self.subTest(name=name), self.assertRaises(tasks.TaskFailed) as cm:
                await tasks.model_hash({"folder": "loras", "name": name})
            self.assertEqual(cm.exception.code, "not_found")

    async def test_not_found_for_an_enumerated_name_that_is_gone(self):
        with self.assertRaises(tasks.TaskFailed) as cm:
            await tasks.model_hash({"folder": "loras", "name": "ghost.safetensors"})
        self.assertEqual(cm.exception.code, "not_found")

    async def test_folder_namespaces_do_not_cross(self):
        with self.assertRaises(tasks.TaskFailed) as cm:
            await tasks.model_hash({"folder": "checkpoints", "name": "example-lora.safetensors"})
        self.assertEqual(cm.exception.code, "not_found")

    async def test_read_failure_is_io_error(self):
        with mock.patch.object(downloads, "file_sha256",
                               side_effect=OSError(5, "Input/output error")), \
                self.assertRaises(tasks.TaskFailed) as cm:
            await tasks.model_hash({"folder": "loras", "name": "example-lora.safetensors"})
        self.assertEqual(cm.exception.code, "io_error")
        self.assertIn("Input/output error", str(cm.exception))

    async def test_through_run_task_each_code_reaches_the_relay(self):
        for payload, code in (({"folder": "nope", "name": "x"}, "folder_unknown"),
                              ({"folder": "loras", "name": "stray.safetensors"}, "not_found"),
                              ({"folder": "loras"}, "invalid_payload")):
            with self.subTest(code=code):
                relay = mock.AsyncMock()
                self.assertIsNone(await self.run_row(relay, payload=payload))
                _tid, ok, kw = self.reported(relay)
                self.assertFalse(ok)
                self.assertEqual(kw["error_code"], code)


# ── model_sidecar_write ───────────────────────────────────────────────────────

class TestModelSidecarWrite(_Base):
    def payload(self, name="example-lora.safetensors", **over):
        return {"folder": "loras", "name": name, "sidecar": _sidecar(**over)}

    async def test_happy_path_document_shape(self):
        out = await tasks.model_sidecar_write(self.payload(sha256=_SHA.upper()))
        self.assertEqual(out, {"ok": True})
        doc = self.read_sidecar()
        self.assertEqual(list(doc), _LINKED_KEYS)       # order, not just the set
        self.assertEqual(doc["schema"], 1)
        self.assertEqual(doc["source"], "examplesite")
        self.assertEqual(doc["source_ref"], "11/22/33")
        self.assertEqual(doc["name"], "Example Model")
        self.assertEqual(doc["version"], "v2")
        self.assertEqual(doc["type"], "LORA")
        self.assertEqual(doc["base_model"], "Example Base")
        self.assertEqual(doc["trigger_words"], ["examplestyle"])
        self.assertEqual(doc["page_url"], _PAGE)
        self.assertEqual(doc["file_name"], "example-lora.safetensors")
        self.assertEqual(doc["sha256"], _SHA)           # lower-cased
        self.assertEqual(doc["size_bytes"], len(_BODY))
        self.assertIsNone(doc["downloaded_at"])
        self.assertEqual(doc["extra"], {"model_id": 11, "version_id": 22, "file_id": 33})
        self.assertRegex(doc["linked_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        # Atomic write: nothing half-written left behind.
        self.assertFalse(os.path.exists(self.sidecar_path() + ".tmp"))

    async def test_without_sha256_the_field_is_empty(self):
        for missing in ({}, {"sha256": None}, {"sha256": ""}):
            with self.subTest(missing=missing):
                await tasks.model_sidecar_write(self.payload(**missing))
                self.assertEqual(self.read_sidecar()["sha256"], "")

    async def test_nulls_for_absent_optional_fields(self):
        await tasks.model_sidecar_write({
            "folder": "loras", "name": "example-lora.safetensors",
            "sidecar": {"source": "examplesite", "source_ref": "9"}})
        doc = self.read_sidecar()
        self.assertEqual(list(doc), _LINKED_KEYS)
        for k in ("name", "version", "type", "base_model", "page_url"):
            self.assertIsNone(doc[k])
        self.assertEqual(doc["trigger_words"], [])
        self.assertEqual(doc["extra"], {})

    async def test_same_allowlist_as_the_download_pipeline(self):
        # Stray top-level keys (incl. anything secret-shaped) never land; a
        # non-https page_url and an oversized extra are cut the same way.
        await tasks.model_sidecar_write(self.payload(
            auth_token="leak-me", download_url="https://x.example/dl",
            page_url="http://insecure.example/p",
            extra={"nested": {"a": 1}, "ok": "fine", "list": ["a", "b"]}))
        raw = open(self.sidecar_path(), encoding="utf-8").read()
        self.assertNotIn("leak-me", raw)
        self.assertNotIn("x.example/dl", raw)
        doc = json.loads(raw)
        self.assertIsNone(doc["page_url"])
        self.assertEqual(doc["extra"], {"ok": "fine", "list": ["a", "b"]})
        self.assertEqual(list(doc), _LINKED_KEYS)

    async def test_existing_sidecar_is_overwritten(self):
        with open(self.sidecar_path(), "w", encoding="utf-8") as f:
            json.dump({"schema": 1, "source": "old", "source_ref": "1",
                       "downloaded_at": "2026-01-01T00:00:00Z"}, f)
        await tasks.model_sidecar_write(self.payload(source_ref="new-ref"))
        doc = self.read_sidecar()
        self.assertEqual(doc["source_ref"], "new-ref")
        self.assertIsNone(doc["downloaded_at"])

    async def test_nested_name_writes_beside_the_nested_file(self):
        await tasks.model_sidecar_write(self.payload(name="style/nested.safetensors"))
        doc = self.read_sidecar(self.nested)
        self.assertEqual(doc["file_name"], "nested.safetensors")
        self.assertFalse(os.path.exists(self.sidecar_path()))

    async def test_written_sidecar_is_what_the_inventory_lifts(self):
        await tasks.model_sidecar_write(self.payload())
        with mock.patch.object(loras, "read_safetensors_metadata", return_value={}):
            manifest = loras.build_manifest()
        by_name = {e["name"]: e for e in manifest["loras"]}
        self.assertEqual(by_name["example-lora.safetensors"]["meta"]["origin"], {
            "source": "examplesite", "source_ref": "11/22/33", "name": "Example Model",
            "version": "v2", "type": "LORA", "base_model": "Example Base",
            "trigger_words": ["examplestyle"], "page_url": _PAGE})
        self.assertNotIn("origin", by_name["style/nested.safetensors"]["meta"])

    async def test_invalid_payload(self):
        bad = [
            {"folder": "loras", "name": "example-lora.safetensors"},                   # no sidecar
            {"folder": "loras", "name": "example-lora.safetensors", "sidecar": "x"},
            {"folder": "loras", "name": "example-lora.safetensors", "sidecar": []},
            self.payload(source=""),
            self.payload(source=None),
            self.payload(source_ref=""),
            self.payload(sha256="not-a-digest"),
            self.payload(sha256=_SHA[:-1]),
            self.payload(sha256=123),
        ]
        for payload in bad:
            with self.subTest(payload=payload), self.assertRaises(tasks.TaskFailed) as cm:
                await tasks.model_sidecar_write(payload)
            self.assertEqual(cm.exception.code, "invalid_payload")
        self.assertFalse(os.path.exists(self.sidecar_path()))

    async def test_path_discipline_name_must_be_enumerated(self):
        # The stray file exists; ComfyUI does not list it ⇒ nothing is written.
        for name in ("stray.safetensors", "../stray.safetensors", self.stray):
            with self.subTest(name=name), self.assertRaises(tasks.TaskFailed) as cm:
                await tasks.model_sidecar_write(self.payload(name=name))
            self.assertEqual(cm.exception.code, "not_found")
        self.assertFalse(os.path.exists(self.sidecar_path(self.stray)))
        with self.assertRaises(tasks.TaskFailed) as cm:
            await tasks.model_sidecar_write(
                {"folder": "nope", "name": "example-lora.safetensors", "sidecar": _sidecar()})
        self.assertEqual(cm.exception.code, "folder_unknown")

    async def test_write_failure_is_io_error(self):
        with mock.patch.object(downloads, "write_sidecar_file",
                               side_effect=OSError(28, "No space left on device")), \
                self.assertRaises(tasks.TaskFailed) as cm:
            await tasks.model_sidecar_write(self.payload())
        self.assertEqual(cm.exception.code, "io_error")

    async def test_through_run_task_success_is_a_models_change(self):
        relay = mock.AsyncMock()
        self.assertEqual(await self.run_row(relay, kind="model_sidecar_write",
                                        payload=self.payload()), "model_sidecar_write")
        _tid, ok, kw = self.reported(relay)
        self.assertTrue(ok)
        self.assertEqual(kw["result"], {"ok": True})
        self.assertIn("model_sidecar_write", tasks.CHANGES_MODELS)

    def test_module_is_site_neutral(self):
        src = open(tasks.__file__, encoding="utf-8").read().lower()
        self.assertNotIn("civitai", src)


# ── worker: heartbeat gating + loop ───────────────────────────────────────────

class TestTasksPending(unittest.TestCase):
    def test_parsing(self):
        self.assertEqual(worker._tasks_pending({}), 0)
        self.assertEqual(worker._tasks_pending({"tasks_pending": 3}), 3)
        self.assertEqual(worker._tasks_pending({"tasks_pending": "2"}), 2)
        for junk in (None, "", "soon", -1, True, [], {}):
            with self.subTest(junk=junk):
                self.assertEqual(worker._tasks_pending({"tasks_pending": junk}), 0)
        self.assertEqual(worker._tasks_pending(None), 0)
        # Its own key: a download count never starts the task loop.
        self.assertEqual(worker._tasks_pending({"downloads_pending": 3}), 0)


class TestMaybeRunTasks(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.started = []

        async def fake_loop(relay, pairing, comfy=None):
            self.started.append(pairing.backend_id)
            await asyncio.sleep(0)

        p = mock.patch.object(worker, "_task_loop", fake_loop)
        p.start()
        self.addCleanup(p.stop)

    def test_dispatch_is_synchronous(self):
        self.assertFalse(asyncio.iscoroutinefunction(worker._maybe_run_tasks))

    async def test_no_field_or_zero_starts_nothing(self):
        for body in ({}, {"tasks_pending": 0}, {"downloads_pending": 2}):
            self.assertIsNone(worker._maybe_run_tasks(
                mock.AsyncMock(), _FakePairing(), body, None))
        self.assertEqual(self.started, [])

    async def test_a_positive_count_starts_one_loop(self):
        task = worker._maybe_run_tasks(
            mock.AsyncMock(), _FakePairing(), {"tasks_pending": 2}, None)
        self.assertIsNotNone(task)
        await task
        self.assertEqual(self.started, ["b1"])

    async def test_a_running_loop_is_not_duplicated(self):
        release = asyncio.Event()

        async def slow_loop(relay, pairing, comfy=None):
            self.started.append(pairing.backend_id)
            await release.wait()

        with mock.patch.object(worker, "_task_loop", slow_loop):
            task = worker._maybe_run_tasks(
                mock.AsyncMock(), _FakePairing(), {"tasks_pending": 1}, None)
            await asyncio.sleep(0)
            for _ in range(5):
                same = worker._maybe_run_tasks(
                    mock.AsyncMock(), _FakePairing(), {"tasks_pending": 1}, task)
                self.assertIs(same, task)
            release.set()
            await task
        self.assertEqual(self.started, ["b1"])

    async def test_finished_loop_is_restarted_on_the_next_signal(self):
        task = worker._maybe_run_tasks(
            mock.AsyncMock(), _FakePairing(), {"tasks_pending": 1}, None)
        await task
        again = worker._maybe_run_tasks(
            mock.AsyncMock(), _FakePairing(), {"tasks_pending": 1}, task)
        self.assertIsNot(again, task)
        await again
        self.assertEqual(self.started, ["b1", "b1"])

    async def test_unsupported_relay_is_inert(self):
        with mock.patch.object(worker, "_tasks_unsupported", True):
            self.assertIsNone(worker._maybe_run_tasks(
                mock.AsyncMock(), _FakePairing(), {"tasks_pending": 5}, None))
        self.assertEqual(self.started, [])


class TestTaskLoop(unittest.IsolatedAsyncioTestCase):
    async def test_claims_until_204_and_rescans_only_after_a_models_change(self):
        relay = mock.AsyncMock()
        relay.claim_task.side_effect = [_task(id="a", kind="model_hash"),
                                        _task(id="b", kind="model_sidecar_write"),
                                        _task(id="c", kind="model_sidecar_write"),
                                        None]
        ran, after = [], []

        async def fake_run(relay_, row):
            ran.append(row["id"])
            return row["kind"] if row["id"] != "c" else None   # c failed

        async def fake_after(relay_, comfy_, pairing_):
            after.append(pairing_.backend_id)

        with mock.patch.object(tasks, "run_task", fake_run), \
                mock.patch.object(worker, "_after_download", fake_after):
            await worker._task_loop(relay, _FakePairing(), None)
        self.assertEqual(ran, ["a", "b", "c"])
        self.assertEqual(after, ["b1"])
        self.assertEqual(relay.claim_task.await_count, 4)

    async def test_claim_404_disables_tasks_for_the_process(self):
        relay = mock.AsyncMock()
        relay.claim_task.side_effect = RelayError("no route", 404)
        with mock.patch.object(worker, "_tasks_unsupported", False):
            await worker._task_loop(relay, _FakePairing(), None)
            self.assertTrue(worker._tasks_unsupported)
        # ...and the download latch is untouched: separate endpoints.
        self.assertFalse(worker._downloads_unsupported)

    async def test_other_claim_errors_end_the_loop_quietly(self):
        for err in (RelayError("boom", 503), RuntimeError("blip")):
            with self.subTest(err=err):
                relay = mock.AsyncMock()
                relay.claim_task.side_effect = err
                with mock.patch.object(worker, "_tasks_unsupported", False):
                    await worker._task_loop(relay, _FakePairing(), None)
                    self.assertFalse(worker._tasks_unsupported)

    async def test_one_task_at_a_time_across_pairings(self):
        overlap = {"now": 0, "max": 0}
        relay = mock.AsyncMock()
        relay.claim_task.side_effect = [_task(), None, _task(), None]

        async def fake_run(relay_, row):
            overlap["now"] += 1
            overlap["max"] = max(overlap["max"], overlap["now"])
            await asyncio.sleep(0.02)
            overlap["now"] -= 1
            return None

        with mock.patch.object(tasks, "run_task", fake_run):
            await asyncio.gather(worker._task_loop(relay, _FakePairing("b1")),
                                 worker._task_loop(relay, _FakePairing("b2")))
        self.assertEqual(overlap["max"], 1)

    async def test_heartbeat_dispatches_and_cancels_with_the_pairing(self):
        pairing = _FakePairing()
        relay = mock.AsyncMock()
        relay.heartbeat.return_value = {"tasks_pending": 1}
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
                mock.patch.object(worker, "_task_loop", slow_loop):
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


class TestRelayTaskEndpoints(unittest.IsolatedAsyncioTestCase):
    async def test_claim_204_is_none(self):
        relay = _client()
        relay._session.get = mock.MagicMock(return_value=_get_ctx(mock.MagicMock(status=204)))
        self.assertIsNone(await relay.claim_task("b1"))
        kw = relay._session.get.call_args.kwargs
        self.assertEqual(relay._session.get.call_args.args[0],
                         "https://relay.example/v1/backend-tasks/claim")
        self.assertEqual(kw["params"], {"backend_id": "b1"})
        self.assertEqual(kw["headers"]["Authorization"], "Bearer device-token-fake")

    async def test_claim_200_returns_the_row(self):
        relay = _client()
        resp = mock.MagicMock(status=200)
        resp.json = mock.AsyncMock(return_value=_task())
        relay._session.get = mock.MagicMock(return_value=_get_ctx(resp))
        self.assertEqual(await relay.claim_task("b1"), _task())

    async def test_claim_404_propagates(self):
        relay = _client()
        resp = mock.MagicMock(status=404)
        resp.text = mock.AsyncMock(return_value="not found")
        relay._session.get = mock.MagicMock(return_value=_get_ctx(resp))
        with self.assertRaises(RelayError) as cm:
            await relay.claim_task("b1")
        self.assertEqual(cm.exception.status, 404)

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
        await relay.post_task_result("bt-1", True, result={"sha256": "00" * 32, "size_bytes": 1})
        await relay.post_task_result("bt-2", False, error="gone", error_code="not_found")
        self.assertEqual(delivered, ["task_result[bt-1]", "task_result[bt-2]"])
        self.assertEqual(calls, [
            ("POST", "/v1/backend-tasks/bt-1/result",
             {"ok": True, "error": "", "error_code": "",
              "result": {"sha256": "00" * 32, "size_bytes": 1}}),
            ("POST", "/v1/backend-tasks/bt-2/result",
             {"ok": False, "error": "gone", "error_code": "not_found"}),
        ])


if __name__ == "__main__":
    unittest.main()
