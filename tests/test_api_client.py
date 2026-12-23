import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ApiClientTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.script = self.root / "scripts" / "http-request.sh"
        self.script.parent.mkdir()
        shutil.copy2(ROOT / "scripts" / "http-request.sh", self.script)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        curl = self.bin / "curl"
        curl.write_text(
            "#!/bin/sh\nexec " + shlex.quote(sys.executable)
            + " -c 'import json,sys; args=sys.argv[1:]; "
            + "args[args.index(\"--data-binary\")+1]=sys.stdin.read(); "
            + "print(json.dumps(args))' \"$@\"\n",
            encoding="utf-8",
        )
        curl.chmod(0o700)
        self.env = os.environ.copy()
        for name in (
            "LLM_API_BASE", "LLM_API_KEY", "LLM_MODEL", "LLM_MAX_TOKENS",
            "LLM_PORT", "LLM_REQUEST_TIMEOUT",
            "LLM_IMAGE_PATH",
        ):
            self.env.pop(name, None)
        self.env.update(
            LLM_API_KEY="unit-test-key",
            PATH=str(self.bin) + os.pathsep + self.env.get("PATH", ""),
        )

    def run_client(self, prompt="Test request"):
        return subprocess.run(
            ["bash", str(self.script), prompt], env=self.env,
            capture_output=True, text=True, timeout=10,
        )

    def capture_request(self, prompt="Test request"):
        result = self.run_client(prompt)
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        return args, json.loads(args[args.index("--data-binary") + 1])

    def test_client_needs_no_weights_and_accepts_remote_settings(self):
        self.env["LLM_API_BASE"] = "http://remote-host:8080"
        self.env["LLM_MODEL"] = "/remote/cache/model"
        args, body = self.capture_request()
        self.assertIn("http://remote-host:8080/v1/chat/completions", args)
        self.assertIn("Authorization: Bearer unit-test-key", args)
        self.assertEqual(body["model"], "/remote/cache/model")
        self.assertEqual(body["max_tokens"], 512)

    def test_versioned_base_url_does_not_duplicate_v1(self):
        for base in ("http://remote-host:8080/v1", "http://remote-host:8080/v1/"):
            with self.subTest(base=base):
                self.env["LLM_API_BASE"] = base
                args, _ = self.capture_request()
                self.assertIn("http://remote-host:8080/v1/chat/completions", args)
                self.assertFalse(any("/v1/v1/" in arg for arg in args))

    def test_output_limit_and_prompt_are_forwarded(self):
        self.env["LLM_MAX_TOKENS"] = "256"
        prompt = 'A request with "quotes" and $shell; characters'
        _, body = self.capture_request(prompt)
        self.assertEqual(body["max_tokens"], 256)
        self.assertEqual(body["messages"][0]["content"], prompt)

    def test_existing_key_file_is_supported(self):
        self.env.pop("LLM_API_KEY")
        config = self.root / "config"
        config.mkdir()
        (config / "api-key").write_text("file-test-key\n", encoding="utf-8")
        args, _ = self.capture_request()
        self.assertIn("Authorization: Bearer file-test-key", args)

    def test_missing_key_fails_before_sending(self):
        self.env.pop("LLM_API_KEY")
        result = self.run_client()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("Set LLM_API_KEY", result.stderr)

    def test_invalid_token_limit_fails_before_sending(self):
        self.env["LLM_MAX_TOKENS"] = "0"
        result = self.run_client()
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")

    def test_request_timeouts_are_bounded(self):
        self.env["LLM_REQUEST_TIMEOUT"] = "30"
        args, _ = self.capture_request()
        self.assertEqual(args[args.index("--connect-timeout") + 1], "10")
        self.assertEqual(args[args.index("--max-time") + 1], "30")

    def test_image_and_question_are_encoded_in_one_http_request(self):
        image = self.root / "example.png"
        image.write_bytes(b"example image")
        self.env["LLM_IMAGE_PATH"] = str(image)
        _, body = self.capture_request("What is in this picture?")
        content = body["messages"][0]["content"]
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(content[1], {"type": "text", "text": "What is in this picture?"})

    def test_missing_image_fails_before_sending(self):
        self.env["LLM_IMAGE_PATH"] = str(self.root / "missing.png")
        result = self.run_client()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("Image not found", result.stderr)

    def test_large_image_uses_stdin_instead_of_shell_arguments(self):
        image = self.root / "large.png"
        image.write_bytes(b"x" * (2 * 1024 * 1024))
        self.env["LLM_IMAGE_PATH"] = str(image)
        _, body = self.capture_request()
        self.assertGreater(len(body["messages"][0]["content"][0]["image_url"]["url"]), 2 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
