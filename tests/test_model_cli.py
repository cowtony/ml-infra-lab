import json
import os
import platform
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APPLE_SILICON = sys.platform == "darwin" and platform.machine() == "arm64"
MODELS = {
    "qwen38": (
        "mlx-community/Qwen3.8-Flash-Next-4bit",
        "07b5dc6c54600a359b87f1e53e7adf6351c72a2c",
    ),
    "qwen35": (
        "mlx-community/Qwen3.5-122B-A10B-4bit",
        "e9c67b08899964be5fdd069bb1b4bc8907fe68f5",
    ),
    "qwen38-27b": (
        "mlx-community/Qwen3.8-27B-8bit",
        "815b83c0df8ffd1d1b5244cf75fd6ef14fca9ef9",
    ),
}


class ModelCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.project = self.base / "project"
        self.project.mkdir()
        self.script = self.project / "model.sh"
        shutil.copy2(ROOT / "model.sh", self.script)
        shutil.copy2(ROOT / "start-server.sh", self.project / "start-server.sh")
        shutil.copy2(ROOT / "call-api.sh", self.project / "call-api.sh")
        for name in ("run-agent.sh", "chat-qwen.sh", "analyze-image.sh"):
            shutil.copy2(ROOT / name, self.project / name)
        shutil.copytree(ROOT / "scripts", self.project / "scripts")
        self.cache = self.base / "cache with spaces"
        self.bin = self.base / "bin with spaces"
        self.bin.mkdir()
        self.env = os.environ.copy()
        for name in (
            "LLM_MAX_TOKENS", "LLM_PREFILL_STEP_SIZE", "LLM_MODEL",
            "LLM_HOST", "LLM_PORT",
            "LLM_API_KEY", "TEST_PORT_OCCUPIED", "TEST_SERVER_RUNNING",
            "LLM_IMAGE_PATH", "AGENT_WORKSPACE",
        ):
            self.env.pop(name, None)
        self.env.update(
            HF_HOME=str(self.cache.parent),
            HF_HUB_CACHE=str(self.cache),
            MLX_VLM_BIN_DIR=str(self.bin),
            PATH=str(self.bin) + os.pathsep + self.env.get("PATH", ""),
        )
        self.snapshots = {}
        for alias, (repository, revision) in MODELS.items():
            snapshot = (
                self.cache / ("models--" + repository.replace("/", "--"))
                / "snapshots" / revision
            )
            snapshot.mkdir(parents=True)
            for name in (
                "config.json", "tokenizer.json", "tokenizer_config.json",
                "chat_template.jinja",
            ):
                (snapshot / name).write_text("{}", encoding="utf-8")
            header = json.dumps(
                {"test": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}
            ).encode()
            (snapshot / "model.safetensors").write_bytes(
                struct.pack("<Q", len(header)) + header + b"\x00"
            )
            (snapshot / "model.safetensors.index.json").write_text(
                json.dumps(
                    {"metadata": {"total_size": 1},
                     "weight_map": {"test": "model.safetensors"}}
                ),
                encoding="utf-8",
            )
            self.snapshots[alias] = snapshot
        for tool in ("generate", "chat", "server"):
            path = self.bin / ("mlx_vlm." + tool)
            path.write_text(
                "#!/bin/sh\nexec " + shlex.quote(sys.executable)
                + " -c 'import json,os,sys; print(json.dumps({"
                + "\"args\": sys.argv[1:],"
                + "\"offline\": os.environ.get(\"HF_HUB_OFFLINE\"),"
                + "\"transformers_offline\": os.environ.get(\"TRANSFORMERS_OFFLINE\")"
                + ",\"server_key\": os.environ.get(\"MLX_VLM_SERVER_API_KEY\")"
                + "}))' \"$@\"\n",
                encoding="utf-8",
            )
            path.chmod(0o700)
        for name, variable in (
            ("lsof", "TEST_PORT_OCCUPIED"),
            ("pgrep", "TEST_SERVER_RUNNING"),
        ):
            path = self.bin / name
            path.write_text(
                '#!/bin/sh\nif [ "${' + variable
                + ':-0}" = 1 ]; then exit 0; fi\nexit 1\n',
                encoding="utf-8",
            )
            path.chmod(0o700)

    def run_cli(self, *args):
        return subprocess.run(
            ["bash", str(self.script), *args],
            env=self.env, capture_output=True, text=True, timeout=15,
        )

    def runtime_output(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(
            next(line for line in result.stdout.splitlines() if line.startswith("{"))
        )

    def test_help_does_not_launch_model(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0)
        self.assertIn("Usage:", result.stdout)
        self.assertIn("never downloads", result.stdout)
        self.assertIn("See README.md", result.stdout)

    def test_list_validates_both_cached_models(self):
        result = self.run_cli("list")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.count("cached (headers/sizes checked)"), len(MODELS))

    def test_path_resolves_pinned_snapshot_without_extra_output(self):
        for alias in MODELS:
            with self.subTest(alias=alias):
                result = self.run_cli("path", alias)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), str(self.snapshots[alias]))

    def test_missing_weight_fails_without_launching_tool(self):
        (self.snapshots["qwen38"] / "model.safetensors").unlink()
        result = self.run_cli("test", "qwen38")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing model.safetensors", result.stderr)
        self.assertIn("No download started", result.stderr)
        self.assertNotIn('"args"', result.stdout)

    def test_truncated_weight_fails_before_launch(self):
        with (self.snapshots["qwen38"] / "model.safetensors").open("ab") as stream:
            stream.write(b"x")
        result = self.run_cli("test", "qwen38")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("incomplete or invalid", result.stderr)
        self.assertNotIn('"args"', result.stdout)

    def test_wrong_index_total_fails_before_launch(self):
        index_path = self.snapshots["qwen38"] / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        index["metadata"]["total_size"] = 2
        index_path.write_text(json.dumps(index), encoding="utf-8")
        result = self.run_cli("test", "qwen38")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("do not match the index", result.stderr)

    def test_unknown_model_is_rejected(self):
        result = self.run_cli("test", "qwen39")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Unknown model", result.stderr)

    def test_non_prompt_action_rejects_extra_argument(self):
        result = self.run_cli("chat", "qwen38", "unexpected")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Only test and call", result.stderr)

    def test_missing_alias_is_rejected(self):
        result = self.run_cli("test")
        self.assertEqual(result.returncode, 2)

    def test_list_rejects_extra_arguments(self):
        result = self.run_cli("list", "qwen38")
        self.assertEqual(result.returncode, 2)

    def test_list_reports_missing_cache(self):
        (self.snapshots["qwen38"] / "config.json").unlink()
        result = self.run_cli("list")
        self.assertEqual(result.returncode, 0)
        self.assertIn("not cached or incomplete", result.stdout)
        self.assertEqual(result.stdout.count("cached (headers/sizes checked)"), len(MODELS) - 1)

    def test_unsafe_index_path_is_rejected(self):
        index_path = self.snapshots["qwen38"] / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        index["weight_map"]["test"] = "../model.safetensors"
        index_path.write_text(json.dumps(index), encoding="utf-8")
        result = self.run_cli("test", "qwen38")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unsafe weight path", result.stderr)

    def test_bad_token_limit_is_rejected(self):
        self.env["LLM_MAX_TOKENS"] = "-1"
        result = self.run_cli("test", "qwen38")
        self.assertEqual(result.returncode, 2)
        self.assertIn("positive integers", result.stderr)
        self.assertNotIn('"args"', result.stdout)

    @unittest.skipUnless(APPLE_SILICON, "inference wrapper requires Apple Silicon")
    def test_smoke_parameters_and_offline_mode(self):
        prompt = 'A prompt with "quotes" and $shell; characters'
        output = self.runtime_output(self.run_cli("test", "qwen38", prompt))
        args = output["args"]
        self.assertEqual(args[args.index("--model") + 1], str(self.snapshots["qwen38"]))
        self.assertEqual(args[args.index("--prompt") + 1], prompt)
        self.assertEqual(args[args.index("--max-tokens") + 1], "64")
        self.assertEqual(args[args.index("--prefill-step-size") + 1], "128")
        self.assertEqual(args[args.index("--thinking-mode") + 1], "disabled")
        self.assertIn("--verbose", args)
        self.assertEqual(output["offline"], "1")
        self.assertEqual(output["transformers_offline"], "1")

    @unittest.skipUnless(APPLE_SILICON, "inference wrapper requires Apple Silicon")
    def test_chat_selects_old_model_and_bounded_output(self):
        output = self.runtime_output(self.run_cli("chat", "qwen35"))
        args = output["args"]
        self.assertEqual(args[args.index("--model") + 1], str(self.snapshots["qwen35"]))
        self.assertEqual(args[args.index("--max-tokens") + 1], "256")
        self.assertEqual(output["offline"], "1")

    @unittest.skipUnless(APPLE_SILICON, "inference wrapper requires Apple Silicon")
    def test_token_and_prefill_overrides(self):
        self.env["LLM_MAX_TOKENS"] = "32"
        self.env["LLM_PREFILL_STEP_SIZE"] = "64"
        args = self.runtime_output(self.run_cli("test", "qwen38"))["args"]
        self.assertEqual(args[args.index("--max-tokens") + 1], "32")
        self.assertEqual(args[args.index("--prefill-step-size") + 1], "64")

    @unittest.skipUnless(APPLE_SILICON, "inference wrapper requires Apple Silicon")
    def test_missing_mlx_tool_does_not_install_anything(self):
        (self.bin / "mlx_vlm.generate").unlink()
        result = self.run_cli("test", "qwen38")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no installation started", result.stderr)

    @unittest.skipUnless(APPLE_SILICON, "inference wrapper requires Apple Silicon")
    def test_serve_requires_existing_key(self):
        result = self.run_cli("serve", "qwen38")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("API key not found", result.stderr)
        self.assertNotIn('"args"', result.stdout)

    @unittest.skipUnless(APPLE_SILICON, "inference wrapper requires Apple Silicon")
    def test_serve_defaults_to_loopback_and_single_sequence(self):
        config = self.project / "config"
        config.mkdir()
        (config / "api-key").write_text("unit-test-key\n", encoding="utf-8")
        output = self.runtime_output(self.run_cli("serve", "qwen38"))
        args = output["args"]
        self.assertEqual(args[args.index("--model") + 1], str(self.snapshots["qwen38"]))
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertEqual(args[args.index("--port") + 1], "8080")
        self.assertEqual(args[args.index("--max-num-seqs") + 1], "1")
        self.assertNotIn("--api-key", args)
        self.assertEqual(output["server_key"], "unit-test-key")

    @unittest.skipUnless(APPLE_SILICON, "inference wrapper requires Apple Silicon")
    def test_serve_rejects_an_occupied_port_before_loading(self):
        self.env["TEST_PORT_OCCUPIED"] = "1"
        result = self.run_cli("serve", "qwen38")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No additional model", result.stderr)
        self.assertNotIn('"args"', result.stdout)

    @unittest.skipUnless(APPLE_SILICON, "inference wrapper requires Apple Silicon")
    def test_serve_rejects_an_existing_server_during_preload(self):
        self.env["TEST_SERVER_RUNNING"] = "1"
        result = self.run_cli("serve", "qwen38")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No additional model", result.stderr)
        self.assertNotIn('"args"', result.stdout)

    @unittest.skipUnless(APPLE_SILICON, "inference wrapper requires Apple Silicon")
    def test_test_and_chat_reject_duplicate_model_loading(self):
        self.env["TEST_SERVER_RUNNING"] = "1"
        for action in ("test", "chat"):
            with self.subTest(action=action):
                result = self.run_cli(action, "qwen38")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Use model.sh call", result.stderr)
                self.assertNotIn('"args"', result.stdout)

    def make_call_stub(self):
        call_script = self.project / "scripts" / "http-request.sh"
        call_script.write_text(
            "#!/bin/sh\nexec " + shlex.quote(sys.executable)
            + " -c 'import json,os,sys; print(json.dumps({"
            + "\"model\": os.environ.get(\"LLM_MODEL\"),"
            + "\"args\": sys.argv[1:],"
            + "\"image\": os.environ.get(\"LLM_IMAGE_PATH\")"
            + "}))' \"$@\"\n",
            encoding="utf-8",
        )

    def test_call_uses_matching_snapshot_in_client(self):
        self.make_call_stub()
        output = self.runtime_output(self.run_cli("call", "qwen38", "Test API"))
        self.assertEqual(output["model"], str(self.snapshots["qwen38"]))
        self.assertEqual(output["args"], ["Test API"])

    def test_call_does_not_need_local_model_weights(self):
        self.make_call_stub()
        shutil.rmtree(self.cache)
        output = self.runtime_output(self.run_cli("call", "qwen38", "Test API"))
        self.assertEqual(output["model"], str(self.snapshots["qwen38"]))

    def test_call_is_independent_of_the_runtime_and_mlx_tools(self):
        self.make_call_stub()
        (self.project / "scripts/model-runtime.sh").unlink()
        (self.project / "scripts/check-model.py").unlink()
        shutil.rmtree(self.cache)
        shutil.rmtree(self.bin)
        result = subprocess.run(
            ["bash", str(self.project / "call-api.sh"), "qwen38", "Test API"],
            env=self.env, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(self.runtime_output(result)["args"], ["Test API"])

    def test_call_accepts_the_remote_served_model_path(self):
        self.make_call_stub()
        self.env["LLM_MODEL"] = "/remote/cache/pinned-model"
        output = self.runtime_output(self.run_cli("call", "qwen38", "Test API"))
        self.assertEqual(output["model"], "/remote/cache/pinned-model")

    @unittest.skipUnless(APPLE_SILICON, "inference wrapper requires Apple Silicon")
    def test_short_server_entry_selects_model(self):
        config = self.project / "config"
        config.mkdir()
        (config / "api-key").write_text("unit-test-key\n", encoding="utf-8")
        for alias in MODELS:
            with self.subTest(alias=alias):
                result = subprocess.run(
                    ["bash", str(self.project / "start-server.sh"), alias],
                    env=self.env, capture_output=True, text=True, timeout=15,
                )
                args = self.runtime_output(result)["args"]
                self.assertEqual(args[args.index("--model") + 1], str(self.snapshots[alias]))

    @unittest.skipUnless(APPLE_SILICON, "inference wrapper requires Apple Silicon")
    def test_server_accepts_environment_key_without_a_key_file(self):
        self.env["LLM_API_KEY"] = "env-test-key"
        output = self.runtime_output(self.run_cli("serve", "qwen38"))
        self.assertEqual(output["server_key"], "env-test-key")

    @unittest.skipUnless(APPLE_SILICON, "inference wrapper requires Apple Silicon")
    def test_server_rejects_invalid_ports_without_launching(self):
        for port in ("0", "65536", "0080", "not-a-port"):
            with self.subTest(port=port):
                self.env["LLM_PORT"] = port
                result = self.run_cli("serve", "qwen38")
                self.assertEqual(result.returncode, 2)
                self.assertNotIn('"args"', result.stdout)

    def test_short_request_entry_selects_model_and_keeps_prompt_only_usage(self):
        self.make_call_stub()
        for args, alias in (
            (["qwen38", "Test request"], "qwen38"),
            (["qwen35", "Test request"], "qwen35"),
            (["qwen38-27b", "Test request"], "qwen38-27b"),
            (["Test request"], "qwen38"),
        ):
            with self.subTest(args=args):
                result = subprocess.run(
                    ["bash", str(self.project / "call-api.sh"), *args],
                    env=self.env, capture_output=True, text=True, timeout=15,
                )
                output = self.runtime_output(result)
                self.assertEqual(output["model"], str(self.snapshots[alias]))
                self.assertEqual(output["args"], ["Test request"])

    def test_new_alias_is_shared_without_editing_root_entry_points(self):
        self.make_call_stub()
        config = self.project / "scripts" / "model-config.sh"
        text = config.read_text().replace("model_aliases=(", "model_aliases=(small ")
        config.write_text(text.replace("qwen35)", "qwen35|small)"), encoding="utf-8")
        result = subprocess.run(
            ["bash", str(self.project / "call-api.sh"), "small", "Test request"],
            env=self.env, capture_output=True, text=True, timeout=15,
        )
        output = self.runtime_output(result)
        self.assertEqual(output["model"], str(self.snapshots["qwen35"]))
        self.assertEqual(output["args"], ["Test request"])
        self.assertIn("small", self.run_cli("list").stdout)

    def test_image_entry_selects_model_without_loading_weights(self):
        self.make_call_stub()
        shutil.rmtree(self.cache)
        for args, alias in (
            (["qwen35", "image.png", "Read this image"], "qwen35"),
            (["image.png", "Read this image"], "qwen38"),
        ):
            with self.subTest(args=args):
                result = subprocess.run(
                    ["bash", str(self.project / "analyze-image.sh"), *args],
                    env=self.env, capture_output=True, text=True, timeout=15,
                )
                output = self.runtime_output(result)
                self.assertEqual(output["model"], str(self.snapshots[alias]))
                self.assertEqual(output["image"], "image.png")
                self.assertEqual(output["args"], ["Read this image"])

    def test_agent_entry_selects_model_without_loading_weights(self):
        agent = self.project / "agent"
        agent.mkdir()
        (agent / "agent.py").write_text(
            "import json,os,sys\nprint(json.dumps({"
            "'model': os.environ['LLM_MODEL'], 'args': sys.argv[1:],"
            "'workspace': os.environ['AGENT_WORKSPACE']}))\n",
            encoding="utf-8",
        )
        shutil.rmtree(self.cache)
        for args, alias in (
            (["qwen35", "List files"], "qwen35"),
            (["List files"], "qwen38"),
        ):
            with self.subTest(args=args):
                result = subprocess.run(
                    ["bash", str(self.project / "run-agent.sh"), *args],
                    env=self.env, capture_output=True, text=True, timeout=15,
                )
                output = self.runtime_output(result)
                self.assertEqual(output["model"], str(self.snapshots[alias]))
                self.assertEqual(output["args"], ["List files"])
                self.assertEqual(output["workspace"], str(self.project / "agent-workspace"))

    @unittest.skipUnless(APPLE_SILICON, "inference wrapper requires Apple Silicon")
    def test_chat_entry_uses_the_same_model_and_duplicate_loading_guard(self):
        for alias in MODELS:
            result = subprocess.run(
                ["bash", str(self.project / "chat-qwen.sh"), alias],
                env=self.env, capture_output=True, text=True, timeout=15,
            )
            args = self.runtime_output(result)["args"]
            self.assertEqual(args[args.index("--model") + 1], str(self.snapshots[alias]))
        self.env["TEST_SERVER_RUNNING"] = "1"
        result = subprocess.run(
            ["bash", str(self.project / "chat-qwen.sh")],
            env=self.env, capture_output=True, text=True, timeout=15,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No additional model", result.stderr)


if __name__ == "__main__":
    unittest.main()
