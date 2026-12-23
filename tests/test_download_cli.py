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


class DownloadCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.script = self.root / "download-model.sh"
        shutil.copy2(ROOT / "download-model.sh", self.script)
        self.hf = self.root / "fake hf"
        self.hf.write_text(
            "#!/bin/sh\nexec " + shlex.quote(sys.executable)
            + " -c 'import json,os,sys; print(json.dumps({"
            + "\"args\": sys.argv[1:], \"xet\": os.environ[\"HF_HUB_DISABLE_XET\"],"
            + "\"offline\": os.environ[\"HF_HUB_OFFLINE\"]}))' \"$@\"\n",
            encoding="utf-8",
        )
        self.hf.chmod(0o700)
        self.env = os.environ.copy()
        for name in ("HF_HOME", "HF_HUB_CACHE", "HF_HUB_DISABLE_XET", "HF_DOWNLOAD_WORKERS"):
            self.env.pop(name, None)
        self.env["HF_CLI"] = str(self.hf)
        self.env["HF_HUB_OFFLINE"] = "1"

    def run_cli(self, *args):
        return subprocess.run(
            ["bash", str(self.script), *args], env=self.env,
            capture_output=True, text=True, timeout=10,
        )

    def test_missing_repo_displays_usage(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("Usage:", result.stderr)

    def test_help_does_not_require_or_run_hugging_face(self):
        self.hf.unlink()
        for flag in ("-h", "--help"):
            result = self.run_cli(flag)
            self.assertEqual(result.returncode, 0)
            self.assertIn("Usage:", result.stderr)

    def test_missing_cli_fails_without_installing(self):
        self.hf.unlink()
        result = self.run_cli("owner/model")
        self.assertEqual(result.returncode, 1)
        self.assertIn("CLI not found", result.stderr)

    @unittest.skipUnless(sys.platform == "darwin", "uses macOS caffeinate")
    def test_download_is_online_without_xet_and_uses_project_cache(self):
        result = self.run_cli("owner/model", "--revision", "pinned")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output["xet"], "1")
        self.assertEqual(output["offline"], "0")
        args = output["args"]
        self.assertEqual(args[:4], ["download", "owner/model", "--revision", "pinned"])
        self.assertEqual(args[args.index("--cache-dir") + 1], str(self.root / "models/huggingface/hub"))
        self.assertEqual(args[args.index("--max-workers") + 1], "1")

    @unittest.skipUnless(sys.platform == "darwin", "uses macOS caffeinate")
    def test_explicit_cache_workers_and_file_selection(self):
        self.env["HF_HUB_CACHE"] = str(self.root / "custom cache")
        self.env["HF_DOWNLOAD_WORKERS"] = "2"
        result = self.run_cli("owner/model", "tokenizer.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)["args"]
        self.assertEqual(args[:3], ["download", "owner/model", "tokenizer.json"])
        self.assertEqual(args[args.index("--cache-dir") + 1], str(self.root / "custom cache"))
        self.assertEqual(args[args.index("--max-workers") + 1], "2")


if __name__ == "__main__":
    unittest.main()
