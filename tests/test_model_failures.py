"""Offline regression tests. Fake SDKs never send requests or read real keys."""

import asyncio
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from cli import build_verifier_from_env
from core.verifier import DualVerifier, Verdict
from models.caller import ModelCaller, ModelConfig


class OfflineTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {}, clear=True))
        self.stack.enter_context(patch.dict(sys.modules, {"openai": None, "anthropic": None}))

    def verifier(self, provider_a="openai", provider_b="anthropic"):
        return DualVerifier(ModelConfig(provider_a, "a"), ModelConfig(provider_b, "b"))

    def fake_openai(self, content="A supported answer"):
        create = AsyncMock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        factory = Mock(return_value=client)
        self.stack.enter_context(patch.dict(sys.modules, {"openai": SimpleNamespace(AsyncOpenAI=factory)}))
        return factory, create

    def fake_anthropic(self, blocks=None):
        if blocks is None:
            blocks = [SimpleNamespace(type="text", text="A supported answer")]
        create = AsyncMock(return_value=SimpleNamespace(content=blocks))
        factory = Mock(return_value=SimpleNamespace(messages=SimpleNamespace(create=create)))
        self.stack.enter_context(patch.dict(sys.modules, {"anthropic": SimpleNamespace(AsyncAnthropic=factory)}))
        return factory, create

    async def test_missing_sdk_is_error_for_every_real_provider(self):
        for provider in ("openai", "anthropic", "ollama", "custom"):
            with self.subTest(provider=provider):
                config = ModelConfig(provider, "a", base_url="https://example.invalid/v1")
                verifier = DualVerifier(config, config)
                result = await verifier.verify("What is 1+1?")
                self.assertEqual(result.verdict, Verdict.ERROR)
                self.assertEqual(result.confidence, 0.0)
                self.assertEqual(result.consistency_score, 0.0)
                self.assertNotIn("[MOCK]", result.model_a_output)

    async def test_constructor_failure_becomes_error_without_secret_details(self):
        factory = Mock(side_effect=RuntimeError("sensitive-test-secret"))
        with patch.dict(sys.modules, {"openai": SimpleNamespace(AsyncOpenAI=factory)}):
            result = await self.verifier("openai", "openai").verify("question")
        self.assertEqual(result.verdict, Verdict.ERROR)
        self.assertNotIn("sensitive-test-secret", repr(result))

    async def test_invalid_provider_does_not_initialize_custom_client(self):
        factory, create = self.fake_openai()
        result = await self.verifier("opneai", "opneai").verify("question")
        self.assertEqual(result.verdict, Verdict.ERROR)
        factory.assert_not_called()
        create.assert_not_called()

    async def test_custom_provider_requires_explicit_endpoint(self):
        factory, _ = self.fake_openai()
        result = await self.verifier("custom", "custom").verify("question")
        self.assertEqual(result.verdict, Verdict.ERROR)
        factory.assert_not_called()

    async def test_explicit_mock_is_labeled_and_unscored(self):
        result = await self.verifier("mock", "MOCK").verify("question")
        self.assertEqual(result.verdict, Verdict.MOCK)
        self.assertEqual(result.confidence, 0.0)
        self.assertEqual(result.consistency_score, 0.0)
        self.assertEqual(result.metadata["mock"], True)
        self.assertTrue(result.model_a_output.startswith("[MOCK]"))

    async def test_one_mock_cannot_be_reported_as_real_verification(self):
        self.fake_openai()
        result = await self.verifier("openai", "mock").verify("question")
        self.assertEqual(result.verdict, Verdict.MOCK)
        self.assertEqual(result.confidence, 0.0)

    async def test_error_takes_precedence_over_mock(self):
        result = await self.verifier("openai", "mock").verify("question")
        self.assertEqual(result.verdict, Verdict.ERROR)

    async def test_valid_real_provider_outputs_still_compare(self):
        self.fake_openai()
        self.fake_anthropic()
        result = await self.verifier().verify("question")
        self.assertEqual(result.verdict, Verdict.CONSISTENT)
        self.assertEqual(result.consistency_score, 1.0)
        self.assertEqual(result.model_a_output, "A supported answer")

    async def test_empty_openai_response_is_error(self):
        for text in ("", "  \n\t", None):
            with self.subTest(text=text):
                self.fake_openai(text)
                result = await self.verifier("openai", "openai").verify("question")
                self.assertEqual(result.verdict, Verdict.ERROR)
                self.assertEqual(result.confidence, 0.0)

    async def test_anthropic_non_text_only_response_is_error(self):
        self.fake_anthropic([SimpleNamespace(type="tool_use")])
        result = await self.verifier("anthropic", "anthropic").verify("question")
        self.assertEqual(result.verdict, Verdict.ERROR)

    async def test_one_empty_response_is_error(self):
        self.fake_openai("")
        self.fake_anthropic()
        result = await self.verifier().verify("question")
        self.assertEqual(result.verdict, Verdict.ERROR)
        self.assertEqual(result.model_b_output, "A supported answer")

    async def test_invalid_response_type_is_error(self):
        verifier = self.verifier()
        verifier.caller_a.call = AsyncMock(return_value=["not text"])
        verifier.caller_b.call = AsyncMock(return_value="valid")
        result = await verifier.verify("question")
        self.assertEqual(result.verdict, Verdict.ERROR)

    async def test_request_exception_is_error(self):
        _, create = self.fake_openai()
        create.side_effect = RuntimeError("provider is unavailable: sensitive-test-secret")
        result = await self.verifier("openai", "openai").verify("question")
        self.assertEqual(result.verdict, Verdict.ERROR)
        self.assertEqual(result.confidence, 0.0)
        self.assertNotIn("sensitive-test-secret", repr(result))

    async def test_child_cancellation_propagates(self):
        verifier = self.verifier()
        verifier.caller_a.call = AsyncMock(side_effect=asyncio.CancelledError)
        verifier.caller_b.call = AsyncMock(return_value="valid")
        with self.assertRaises(asyncio.CancelledError):
            await verifier.verify("question")

    async def test_request_cancellation_propagates(self):
        started = asyncio.Event()
        async def pending(*args, **kwargs):
            started.set()
            await asyncio.Future()
        verifier = self.verifier()
        verifier.caller_a.call = pending
        verifier.caller_b.call = pending
        task = asyncio.create_task(verifier.verify("question"))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_child_cancellation_cleans_up_pending_sibling(self):
        started = asyncio.Event()
        cleaned_up = asyncio.Event()
        async def pending(*args, **kwargs):
            started.set()
            try:
                await asyncio.Future()
            finally:
                cleaned_up.set()
        async def cancelled(*args, **kwargs):
            await started.wait()
            raise asyncio.CancelledError
        verifier = self.verifier()
        verifier.caller_a.call = cancelled
        verifier.caller_b.call = pending
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(verifier.verify("question"), timeout=1)
        self.assertTrue(cleaned_up.is_set())

    async def test_anthropic_text_blocks_are_joined(self):
        self.fake_anthropic([SimpleNamespace(type="text", text="one"),
                            SimpleNamespace(type="tool_use"),
                            SimpleNamespace(type="text", text="two")])
        caller = ModelCaller(ModelConfig("anthropic", "test"))
        self.assertEqual(await caller.call("question"), "one\ntwo")

    async def test_ollama_uses_local_default(self):
        factory, create = self.fake_openai()
        caller = ModelCaller(ModelConfig("ollama", "test"))
        await caller.call("question")
        self.assertEqual(factory.call_args.kwargs["base_url"], "http://localhost:11434/v1")
        self.assertEqual(factory.call_args.kwargs["api_key"], "ollama")
        self.assertEqual(create.await_count, 1)

    async def test_custom_endpoint_is_preserved(self):
        factory, _ = self.fake_openai()
        caller = ModelCaller(ModelConfig("custom", "test", base_url="https://example.invalid/v1"))
        await caller.call("question")
        self.assertEqual(factory.call_args.kwargs["base_url"], "https://example.invalid/v1")

    async def test_cli_selects_credentials_for_each_provider(self):
        openai, _ = self.fake_openai()
        anthropic, _ = self.fake_anthropic()
        with patch.dict(os.environ, {"DV_MODEL_B_PROVIDER": "anthropic",
                                    "OPENAI_API_KEY": "openai-test-key",
                                    "ANTHROPIC_API_KEY": "anthropic-test-key"}):
            build_verifier_from_env()
        self.assertEqual(openai.call_args.kwargs["api_key"], "openai-test-key")
        self.assertEqual(anthropic.call_args.kwargs["api_key"], "anthropic-test-key")

    async def test_cli_provider_specific_key_overrides_environment(self):
        anthropic, _ = self.fake_anthropic()
        with patch.dict(os.environ, {"DV_MODEL_A_PROVIDER": "anthropic", "DV_MODEL_A_KEY": "override",
                                    "ANTHROPIC_API_KEY": "generic"}):
            build_verifier_from_env()
        self.assertEqual(anthropic.call_args.kwargs["api_key"], "override")


class CliTest(unittest.TestCase):
    def run_cli(self, *args):
        root = Path(__file__).resolve().parents[1]
        script = (
            "import runpy, sys; "
            f"sys.path.insert(0, {str(root)!r}); "
            "sys.modules['openai'] = None; sys.modules['anthropic'] = None; "
            f"sys.argv = ['cli.py', *{list(args)!r}]; "
            f"runpy.run_path({str(root / 'cli.py')!r}, run_name='__main__')"
        )
        return subprocess.run([sys.executable, "-I", "-c", script], env={},
                              text=True, capture_output=True, timeout=10)

    def test_missing_sdks_exit_nonzero_and_emit_json_error(self):
        process = self.run_cli("--json", "question")
        self.assertEqual(process.returncode, 1, process.stderr)
        result = json.loads(process.stdout)
        self.assertEqual(result["verdict"], "error")
        self.assertEqual(result["confidence"], 0.0)
        self.assertNotIn("[MOCK]", result["model_a_output"])

    def test_explicit_mock_exit_zero_and_emit_json_demo(self):
        process = self.run_cli("--mock", "--json", "question")
        self.assertEqual(process.returncode, 0, process.stderr)
        result = json.loads(process.stdout)
        self.assertEqual(result["verdict"], "mock")
        self.assertEqual(result["confidence"], 0.0)
        self.assertTrue(result["metadata"]["mock"])

    def test_explicit_mock_text_is_labeled(self):
        process = self.run_cli("--mock", "question")
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("MOCK", process.stdout)
        self.assertIn("演示模式", process.stdout)
        self.assertNotIn("结果可信", process.stdout)


if __name__ == "__main__":
    unittest.main()
