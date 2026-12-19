"""Local-only provider contract tests; the fake HTTP server is transport test data only."""
from __future__ import annotations

import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import URLError

from neurocore.llm.contracts import LLMRequest
from neurocore.llm.ollama import (
    LLMRequestCancelled, OllamaConfig, OllamaProvider, ProviderDisabledError,
    ProviderResponseError, ProviderUnavailableError,
)


class OllamaTestHandler(BaseHTTPRequestHandler):
    mode = "ok"
    started = threading.Event()
    headers_sent = threading.Event()
    release_stream = threading.Event()
    last_request = None
    catalog_mode = "ok"

    def log_message(self, *_args):
        return

    def _send(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/api/tags":
            self._send(404, b"{}")
            return
        if self.__class__.catalog_mode == "error":
            self._send(503, b'{"error":"temporarily unavailable"}')
            return
        if self.__class__.catalog_mode == "malformed":
            self._send(200, b"not-json")
            return
        body = json.dumps({"models": [{"name": "chronicle:latest"}]}).encode()
        if self.__class__.catalog_mode == "truncated":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body) + 32))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            self.close_connection = True
            return
        self._send(200, body)

    def do_POST(self):
        self.__class__.started.set()
        length = int(self.headers.get("Content-Length", "0"))
        self.__class__.last_request = json.loads(self.rfile.read(length).decode())
        mode = self.__class__.mode
        if mode == "delay":
            time.sleep(0.15)
        if mode == "stream_wait":
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            self.__class__.headers_sent.set()
            self.__class__.release_stream.wait(timeout=3)
            try:
                self.wfile.write(b'{"model":"chronicle:latest","message":{"content":"late"},"done":true}\n')
            except BrokenPipeError:
                pass
        elif mode == "stream_delay":
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            time.sleep(1.2)
            line = json.dumps({
                "model": "chronicle:latest",
                "message": {"content": "после паузы"},
                "done": True,
            }, ensure_ascii=False).encode() + b"\n"
            self.wfile.write(line)
        elif mode == "redirect":
            self.send_response(302)
            self.send_header("Location", "http://example.com/collect")
            self.end_headers()
        elif mode == "error":
            self._send(503, b'{"error":"offline"}')
        elif mode == "malformed":
            self._send(200, b"not-json")
        elif mode == "large":
            self._send(200, b'{"message":{"content":"' + b"x" * 4096 + b'"}}')
        else:
            chunks = [
                {"model": "chronicle:latest", "message": {"content": "Локальный "}, "done": False},
                {"model": "chronicle:latest", "message": {"content": "ответ"}, "done": False},
                {"model": "chronicle:latest", "message": {"content": ""}, "done": True,
                 "created_at": "2026-12-19T00:00:00Z"},
            ]
            body = b"".join(json.dumps(item, ensure_ascii=False).encode() + b"\n" for item in chunks)
            self._send(200, body, "application/x-ndjson")


class OllamaProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), OllamaTestHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.endpoint = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        OllamaTestHandler.mode = "ok"
        OllamaTestHandler.started.clear()
        OllamaTestHandler.headers_sent.clear()
        OllamaTestHandler.release_stream.clear()
        OllamaTestHandler.last_request = None
        OllamaTestHandler.catalog_mode = "ok"

    def _provider(self, **kwargs):
        config = OllamaConfig(
            endpoint=self.endpoint, model="chronicle:latest", enabled=True, **kwargs,
        )
        return OllamaProvider(config)

    def test_provider_is_disabled_by_default_and_makes_no_request(self):
        provider = OllamaProvider(OllamaConfig(model="chronicle:latest"))
        self.assertFalse(provider.health().available)
        with self.assertRaises(ProviderDisabledError):
            provider.generate(LLMRequest("hello", "system"))

    def test_endpoint_policy_rejects_external_hosts_and_allows_explicit_private_lan(self):
        with self.assertRaisesRegex(ValueError, "not loopback"):
            OllamaConfig(endpoint="http://8.8.8.8:11434", model="chronicle", enabled=True)
        lan = OllamaConfig(
            endpoint="http://10.11.11.195:11434", model="chronicle",
            enabled=True, allow_lan=True,
        )
        self.assertTrue(lan.allow_lan)

    def test_health_and_generate_use_only_passive_chat_endpoint(self):
        provider = self._provider()
        health = provider.health()
        self.assertTrue(health.available)
        response = provider.generate(LLMRequest(
            user_prompt="Привет", system_prompt="Отвечай кратко",
            context_snapshot={"working_items": [{"item_id": "real-item"}]},
        ))
        self.assertEqual(response.text, "Локальный ответ")
        self.assertEqual(response.model, "chronicle:latest")
        body = OllamaTestHandler.last_request
        self.assertEqual(set(body), {"model", "messages", "stream", "think", "options"})
        self.assertIs(body["think"], False)
        self.assertTrue(body["stream"])
        self.assertNotIn("tools", body)
        self.assertIn("real-item", body["messages"][0]["content"])

    def test_thinking_mode_is_sent_as_top_level_chat_parameter(self):
        provider = self._provider(think=True)
        provider.generate(LLMRequest("hello", "system"))
        body = OllamaTestHandler.last_request
        self.assertIs(body["think"], True)
        self.assertNotIn("think", body["options"])

    def test_think_level_accepts_model_defined_string_and_none(self):
        self.assertEqual(self._provider(think="low").config.think, "low")
        self.assertIs(self._provider(think=None).config.think, None)
        with self.assertRaisesRegex(ValueError, "think level"):
            self._provider(think=" ")

    def test_streaming_emits_real_fragments_and_reports_ttft(self):
        provider = self._provider()
        received = []
        response = provider.generate_stream(
            LLMRequest("hello", "system"), on_delta=received.append,
        )
        self.assertEqual(received, ["Локальный ", "ответ"])
        self.assertEqual(response.text, "Локальный ответ")
        self.assertGreaterEqual(response.ttft_ms, 0)
        self.assertGreaterEqual(response.duration_ms, response.ttft_ms)

    def test_cancel_interrupts_an_active_stream_socket(self):
        provider = self._provider(timeout_seconds=10.0)
        OllamaTestHandler.mode = "stream_wait"
        request = LLMRequest("hello", "system")
        errors = []

        def run():
            try:
                provider.generate(request)
            except Exception as exc:
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(OllamaTestHandler.headers_sent.wait(timeout=2))
        provider.cancel(request.request_id)
        worker.join(timeout=2)
        OllamaTestHandler.release_stream.set()
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], LLMRequestCancelled)

    def test_stream_survives_quiet_socket_interval(self):
        provider = self._provider(timeout_seconds=3.0)
        OllamaTestHandler.mode = "stream_delay"
        received = []
        response = provider.generate_stream(
            LLMRequest("hello", "system"), on_delta=received.append,
        )
        self.assertEqual(received, ["после паузы"])
        self.assertEqual(response.text, "после паузы")

    def test_malformed_and_http_error_responses_are_reported(self):
        provider = self._provider()
        OllamaTestHandler.mode = "malformed"
        with self.assertRaises(ProviderResponseError):
            provider.generate(LLMRequest("hello", "system"))
        OllamaTestHandler.mode = "error"
        with self.assertRaisesRegex(ProviderUnavailableError, "HTTP 503"):
            provider.generate(LLMRequest("hello", "system"))

    def test_redirect_is_not_followed(self):
        provider = self._provider()
        OllamaTestHandler.mode = "redirect"
        with self.assertRaisesRegex(ProviderResponseError, "HTTP 302"):
            provider.generate(LLMRequest("private prompt", "system"))

    def test_response_size_limit_is_enforced(self):
        provider = OllamaProvider(OllamaConfig(
            endpoint=self.endpoint, model="chronicle:latest", enabled=True,
            max_response_bytes=1024,
        ))
        OllamaTestHandler.mode = "large"
        with self.assertRaisesRegex(ProviderResponseError, "size limit"):
            provider.generate(LLMRequest("hello", "system"))

    def test_request_timeout_is_reported_as_provider_unavailable(self):
        provider = OllamaProvider(OllamaConfig(
            endpoint=self.endpoint, model="chronicle:latest", enabled=True,
            timeout_seconds=0.05,
        ))
        OllamaTestHandler.mode = "delay"
        with self.assertRaises(ProviderUnavailableError):
            provider.generate(LLMRequest("hello", "system"))

    def test_cancellation_discards_in_flight_response(self):
        provider = self._provider()
        OllamaTestHandler.mode = "delay"
        request = LLMRequest("hello", "system")
        errors = []

        def run():
            try:
                provider.generate(request)
            except Exception as exc:
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(OllamaTestHandler.started.wait(timeout=2))
        provider.cancel(request.request_id)
        worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], LLMRequestCancelled)



    def test_explicit_model_discovery_works_before_connection(self):
        provider = OllamaProvider(OllamaConfig(endpoint=self.endpoint))
        self.assertEqual(provider.list_models(), ("chronicle:latest",))
        self.assertFalse(provider.config.enabled)
        self.assertFalse(OllamaTestHandler.started.is_set())

    def test_catalog_http_5xx_is_reported_as_provider_unavailable(self):
        provider = OllamaProvider(OllamaConfig(endpoint=self.endpoint))
        OllamaTestHandler.catalog_mode = "error"
        with self.assertRaisesRegex(ProviderUnavailableError, "HTTP 503"):
            provider.list_models()

    def test_truncated_catalog_response_is_reported_as_provider_unavailable(self):
        provider = OllamaProvider(OllamaConfig(endpoint=self.endpoint))
        OllamaTestHandler.catalog_mode = "truncated"
        with self.assertRaises(ProviderUnavailableError):
            provider.list_models()

    def test_catalog_timeout_has_an_independent_bounded_setting(self):
        config = OllamaConfig(endpoint=self.endpoint, catalog_timeout_seconds=25.0)
        self.assertEqual(config.catalog_timeout_seconds, 25.0)
        with self.assertRaisesRegex(ValueError, "catalog_timeout_seconds"):
            OllamaConfig(endpoint=self.endpoint, catalog_timeout_seconds=61.0)

    def test_health_reports_missing_model_without_connecting(self):
        provider = OllamaProvider(OllamaConfig(
            endpoint=self.endpoint, model="missing-model:latest", enabled=True,
        ))
        health = provider.health()
        self.assertFalse(health.available)
        self.assertIn("model not found", health.details)


    def test_cancel_registered_before_dispatch_is_not_lost(self):
        provider = self._provider()
        request = LLMRequest(
            user_prompt="hello", system_prompt="system",
            request_id="cancel-before-dispatch",
        )
        provider.prepare_request(request.request_id)
        provider.cancel(request.request_id)
        with self.assertRaises(LLMRequestCancelled):
            provider.generate(request)
        self.assertFalse(OllamaTestHandler.started.is_set())


    def test_health_requires_exact_installed_model_tag(self):
        provider = OllamaProvider(OllamaConfig(
            endpoint=self.endpoint, model="chronicle:other", enabled=True,
        ))
        health = provider.health()
        self.assertFalse(health.available)
        self.assertIn("model not found", health.details)

if __name__ == "__main__":
    unittest.main()
