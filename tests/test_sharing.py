"""A recipient may edit declared parameters, never submit a new execution graph."""
import asyncio
import json
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from comfylink.sharing import matches_template, read_catalog, save_catalog, validate_shared_prompt


class SharingTests(unittest.TestCase):
    def setUp(self):
        self.base = {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "cat", "clip": ["2", 0]}},
                     "2": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "a.safetensors"}}}
        self.info = {"CLIPTextEncode": {"input": {"required": {"text": ["STRING"]}}},
                     "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["a.safetensors", "b.safetensors"]]}}}}

    def test_text_and_model_choices_allowed(self):
        prompt = copy.deepcopy(self.base)
        prompt["1"]["inputs"]["text"] = "a woman walking in the rain"
        prompt["2"]["inputs"]["ckpt_name"] = "b.safetensors"
        self.assertTrue(matches_template(prompt, self.base, self.info, set()))

    def test_structure_path_and_unknown_input_rejected(self):
        for mutate in [
            lambda p: p["1"].update(class_type="ExecutePython"),
            lambda p: p["1"]["inputs"].update(clip=["2", 1]),
            lambda p: p["1"]["inputs"].update(script="unsafe"),
            lambda p: p["2"]["inputs"].update(ckpt_name="../../secret"),
            lambda p: p.update({"3": {"class_type": "NewNode", "inputs": {}}}),
        ]:
            prompt = copy.deepcopy(self.base)
            mutate(prompt)
            self.assertFalse(matches_template(prompt, self.base, self.info, set()))

    def test_catalog_survives_restart_and_removes_deleted_workflows(self):
        with tempfile.TemporaryDirectory() as folder, patch("comfylink.sharing._state_path", return_value=Path(folder)/"state.json"):
            manifest = {"workflows": [{"id": "abc", "status": "ready"}]}
            save_catalog("backend", manifest, {"abc": self.base})
            job = {"backend_id": "backend", "api_prompt": self.base}
            validate_shared_prompt(job, self.info)
            self.assertEqual(read_catalog("other-backend"), {})
            save_catalog("backend", {"workflows": []}, {})
            with self.assertRaisesRegex(ValueError, "sync_required"):
                validate_shared_prompt(job, self.info)

    def test_reference_image_cannot_override_other_node_field(self):
        with tempfile.TemporaryDirectory() as folder, patch("comfylink.sharing._state_path", return_value=Path(folder)/"state.json"):
            save_catalog("backend", {"workflows": [{"id": "abc", "status": "ready"}]}, {"abc": self.base})
            with self.assertRaisesRegex(ValueError, "changed"):
                validate_shared_prompt({"backend_id": "backend", "api_prompt": self.base,
                                        "inputs": [{"node": "1", "field": "text", "r2_key": "key"}]}, self.info)


class SharedExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_catalog_read_and_start_use_authenticated_protocol(self):
        from comfylink.relay import RelayClient
        relay = RelayClient.__new__(RelayClient)
        relay._json = AsyncMock(return_value={"url": "https://storage.example/blob"})
        self.assertEqual(await relay.shared_workflow_url("backend", "abc"), "https://storage.example/blob")
        relay._json.assert_awaited_with("GET", "/v1/backends/backend/shared-workflows/abc", {})
        await relay.start_shared_job("job")
        relay._json.assert_awaited_with("POST", "/v1/jobs/job/shared-start", {})

    async def test_refresh_reads_current_owner_catalog_and_removals(self):
        from comfylink.sharing import refresh_shared_catalog
        relay = AsyncMock()
        relay.shared_workflow_url.side_effect = ["manifest", "blob", "manifest"]
        relay.get_object.side_effect = [json.dumps({"workflows": [{"id": "abc", "status": "ready"}]}).encode(),
                                        b'{"1":{"class_type":"Test","inputs":{}}}', b'{"workflows":[]}']
        with tempfile.TemporaryDirectory() as folder, patch("comfylink.sharing._state_path", return_value=Path(folder)/"state.json"):
            await refresh_shared_catalog(relay, "backend")
            self.assertIn("abc", read_catalog("backend"))
            await refresh_shared_catalog(relay, "backend")
            self.assertEqual(read_catalog("backend"), {})

    async def test_waits_for_desktop_then_validates_before_start(self):
        from comfylink.worker import Worker
        relay, comfy = AsyncMock(), AsyncMock()
        comfy.queue.side_effect = [{"queue_running": [["desktop"]]}, {"queue_running": [], "queue_pending": []}]
        worker = Worker(relay, comfy)
        events = []

        async def heartbeat(*args, **kwargs):
            await asyncio.Event().wait()

        async def pause(_):
            self.assertEqual(relay.start_shared_job.await_count, 0)
            events.append("wait")

        async def refresh(*args):
            self.assertEqual(comfy.queue.await_count, 2)
            events.append("validate")

        async def run(*args):
            relay.start_shared_job.assert_awaited_once_with("job")
            events.append("run")
            return "prompt"

        worker._job_heartbeat = heartbeat
        worker._stage_inputs = AsyncMock()
        worker._run_prompt = run
        worker._collect_outputs = AsyncMock(return_value=([], 0))
        worker._upload_outputs = AsyncMock(return_value=[])
        with patch("comfylink.worker.asyncio.sleep", pause), patch("comfylink.worker.refresh_shared_catalog", refresh), patch("comfylink.worker.validate_shared_prompt"):
            status = await worker.handle_job({"id": "job", "share_id": "share", "backend_id": "backend", "api_prompt": {}})
        self.assertEqual(status, "done")
        self.assertEqual(events, ["wait", "validate", "run"])

    async def test_changed_graph_never_starts_or_submits(self):
        from comfylink.worker import Worker
        relay, comfy = AsyncMock(), AsyncMock()
        comfy.queue.return_value = {}
        worker = Worker(relay, comfy)
        worker._run_prompt = AsyncMock()
        with patch("comfylink.worker.refresh_shared_catalog", AsyncMock()), patch("comfylink.worker.validate_shared_prompt", side_effect=ValueError("changed")):
            status = await worker.handle_job({"id": "job", "share_id": "share", "backend_id": "backend"})
        self.assertEqual(status, "failed")
        relay.start_shared_job.assert_not_awaited()
        worker._run_prompt.assert_not_awaited()
