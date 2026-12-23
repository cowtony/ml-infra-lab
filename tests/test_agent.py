import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.workspace = Path(self.temp.name) / "workspace"
        self.workspace.mkdir()
        env = {
            "AGENT_WORKSPACE": str(self.workspace),
            "LLM_API_BASE": "http://model-service:8080/v1/",
            "LLM_MODEL": "provider/model",
            "LLM_API_KEY": "env-test-key",
            "LLM_MAX_TOKENS": "128",
            "LLM_REQUEST_TIMEOUT": "20",
        }
        self.env_patch = patch.dict(os.environ, env)
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        spec = importlib.util.spec_from_file_location("lab_agent", ROOT / "agent/agent.py")
        self.agent = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.agent)
        self.agent.API_KEY_FILE = Path(self.temp.name) / "api-key"

    def test_environment_config_can_call_a_model_without_local_weights_or_key_file(self):
        message = {"role": "assistant", "content": "Test reply"}
        response = io.BytesIO(json.dumps({"choices": [{"message": message}]}).encode())
        with patch.object(self.agent.urllib.request, "urlopen", return_value=response) as call:
            self.assertEqual(self.agent.request_model([]), message)
        request = call.call_args.args[0]
        self.assertEqual(request.full_url, "http://model-service:8080/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer env-test-key")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "provider/model")
        self.assertEqual(payload["max_tokens"], 128)
        self.assertEqual(call.call_args.kwargs["timeout"], 20)

    def test_tool_loop_returns_tool_results_to_the_model(self):
        responses = [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "tool-1", "type": "function", "function": {
                    "name": "write_file",
                    "arguments": json.dumps({"path": "notes.txt", "content": "learning"}),
                }}
            ]},
            {"role": "assistant", "content": "File created"},
        ]
        messages = []
        with patch.object(self.agent, "request_model", side_effect=responses) as call:
            self.assertEqual(self.agent.run_agent(messages, "Write a note"), "File created")
        self.assertEqual(call.call_count, 2)
        self.assertEqual((self.workspace / "notes.txt").read_text(), "learning")
        tool_message = next(message for message in messages if message["role"] == "tool")
        self.assertEqual(tool_message["tool_call_id"], "tool-1")
        self.assertTrue(json.loads(tool_message["content"])["ok"])

    def test_tools_reject_paths_outside_the_workspace(self):
        result = json.loads(self.agent.execute_tool(
            "write_file", {"path": "../outside.txt", "content": "not allowed"}
        ))
        self.assertFalse(result["ok"])
        self.assertFalse((self.workspace.parent / "outside.txt").exists())

    def test_invalid_output_limit_fails_before_http_request(self):
        with patch.dict(os.environ, {"LLM_MAX_TOKENS": "0"}):
            with patch.object(self.agent.urllib.request, "urlopen") as call:
                with self.assertRaises(ValueError):
                    self.agent.request_model([])
                call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
