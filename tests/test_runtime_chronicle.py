"""Runtime Chronicle connection tests use a local HTTP server only."""
from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from neurocore.core.runtime import NeuroCore
from neurocore.cognition.cycle import CognitiveCycleError
from neurocore.llm.ollama import ProviderUnavailableError


class ChronicleCatalogHandler(BaseHTTPRequestHandler):
    get_count = 0
    model_names = ["chronicle:latest", "qwen-local:7b"]
    catalog_status = 200

    def log_message(self, *_args):
        return

    def do_GET(self):
        type(self).get_count += 1
        if self.path != "/api/tags":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({
            "models": [{"name": name} for name in type(self).model_names]
        }).encode("utf-8")
        self.send_response(type(self).catalog_status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class RuntimeChronicleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), ChronicleCatalogHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.endpoint = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        ChronicleCatalogHandler.get_count = 0
        ChronicleCatalogHandler.model_names = ["chronicle:latest", "qwen-local:7b"]
        ChronicleCatalogHandler.catalog_status = 200
        self.temp_dir = TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp_dir.name))

    def tearDown(self):
        self.runtime.close()
        self.temp_dir.cleanup()

    def test_runtime_startup_is_offline_and_cycle_stays_stopped(self):
        self.assertFalse(self.runtime.chronicle_connected)
        self.assertFalse(self.runtime.chronicle_provider.config.enabled)
        self.assertEqual(ChronicleCatalogHandler.get_count, 0)
        self.assertEqual(self.runtime.cognitive_cycle.snapshot()["state"], "stopped")
        with self.assertRaises(CognitiveCycleError):
            self.runtime.cognitive_cycle.start()

    def test_model_discovery_and_explicit_connection(self):
        models = self.runtime.discover_chronicle_models(endpoint=self.endpoint)
        self.assertEqual(models, ("chronicle:latest", "qwen-local:7b"))
        health = self.runtime.connect_chronicle(
            "chronicle:latest", endpoint=self.endpoint,
        )
        self.assertTrue(health.available)
        self.assertTrue(self.runtime.chronicle_connected)
        self.assertTrue(self.runtime.chronicle_provider.config.enabled)
        self.assertIs(self.runtime.chronicle_provider.config.think, False)
        self.assertIs(self.runtime.llm.provider, self.runtime.chronicle_provider)
        self.assertIs(self.runtime.conversation_llm.provider, self.runtime.chronicle_provider)
        self.assertIs(self.runtime.agent_llm.provider, self.runtime.chronicle_provider)
        self.runtime.disconnect_chronicle()
        self.assertFalse(self.runtime.chronicle_connected)
        self.assertFalse(self.runtime.chronicle_provider.config.enabled)
        self.assertIs(self.runtime.conversation_llm.provider, self.runtime.chronicle_provider)
        self.assertIs(self.runtime.agent_llm.provider, self.runtime.chronicle_provider)

    def test_runtime_exposes_explicit_thinking_mode(self):
        health = self.runtime.connect_chronicle(
            "chronicle:latest", endpoint=self.endpoint, think=True,
        )
        self.assertTrue(health.available)
        self.assertIs(self.runtime.chronicle_provider.config.think, True)

    def test_missing_model_does_not_change_runtime_connection_state(self):
        with self.assertRaises(ProviderUnavailableError):
            self.runtime.connect_chronicle(
                "not-installed:latest", endpoint=self.endpoint,
            )
        self.assertFalse(self.runtime.chronicle_connected)
        self.assertFalse(self.runtime.chronicle_provider.config.enabled)

    def test_catalog_server_error_does_not_partially_connect_runtime(self):
        ChronicleCatalogHandler.catalog_status = 503
        with self.assertRaises(ProviderUnavailableError):
            self.runtime.connect_chronicle("chronicle:latest", endpoint=self.endpoint)
        self.assertFalse(self.runtime.chronicle_connected)
        self.assertFalse(self.runtime.chronicle_provider.config.enabled)
        self.assertIs(self.runtime.llm.provider, self.runtime.chronicle_provider)

    def test_runtime_restarts_with_chronicle_disabled(self):
        self.runtime.connect_chronicle("chronicle:latest", endpoint=self.endpoint)
        self.runtime.close()
        self.runtime = NeuroCore(Path(self.temp_dir.name))
        self.assertFalse(self.runtime.chronicle_connected)
        self.assertFalse(self.runtime.chronicle_provider.config.enabled)
        self.assertEqual(self.runtime.cognitive_cycle.snapshot()["state"], "stopped")

    def test_llm_and_cycle_are_real_registered_components(self):
        ids = {item.component_id for item in self.runtime.registry.all()}
        self.assertTrue({
            "llm.ollama_provider",
            "llm.cognitive_context_builder",
            "llm.llm_service",
            "cognition.cycle_service",
            "conversation.service",
            "llm.conversation_service",
            "llm.agent_proposal_service",
            "agent.controller",
        }.issubset(ids))
        self.runtime.registry.validate_dependencies()


if __name__ == "__main__":
    unittest.main()
