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


class VideoCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.script = self.root / "generate-video.sh"
        shutil.copy2(ROOT / "generate-video.sh", self.script)
        self.cache = self.root / "cache"
        self.model = (
            self.cache / "models--Anes1032--Wan2.2-TI2V-5B-mlx-q8" / "snapshots"
            / "9624723c94ddf509832555c45e223a035baa7d1c"
        )
        self.model.mkdir(parents=True)
        for name in ("model.safetensors", "t5_encoder.safetensors", "vae.safetensors"):
            (self.model / name).write_bytes(b"fixture")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.python = self.bin / "video-python"
        self.python.write_text(
            "#!/bin/sh\nexec " + shlex.quote(sys.executable)
            + " -c 'import json,os,sys; print(json.dumps({"
            + "\"args\": sys.argv[1:], \"offline\": os.environ[\"HF_HUB_OFFLINE\"]}))' \"$@\"\n",
            encoding="utf-8",
        )
        self.python.chmod(0o700)
        pgrep = self.bin / "pgrep"
        pgrep.write_text('#!/bin/sh\n[ "${VIDEO_TEST_BUSY:-0}" = 1 ]\n', encoding="utf-8")
        pgrep.chmod(0o700)
        self.env = os.environ.copy()
        for name in (
            "VIDEO_WIDTH", "VIDEO_HEIGHT", "VIDEO_FRAMES", "VIDEO_STEPS",
            "VIDEO_SEED", "VIDEO_TEST_BUSY", "HF_HOME",
        ):
            self.env.pop(name, None)
        self.env.update(
            VIDEO_PYTHON=str(self.python),
            HF_HUB_CACHE=str(self.cache),
            PATH=str(self.bin) + os.pathsep + self.env.get("PATH", ""),
        )

    def run_cli(self, *args):
        return subprocess.run(
            ["bash", str(self.script), *args], env=self.env,
            capture_output=True, text=True, timeout=15,
        )

    def test_help_does_not_load_or_install_anything(self):
        self.python.unlink()
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("VIDEO_FRAMES=49", result.stdout)

    def test_missing_weights_fail_without_downloading(self):
        (self.model / "vae.safetensors").unlink()
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no download started", result.stderr)

    def test_existing_model_prevents_duplicate_loading(self):
        self.env["VIDEO_TEST_BUSY"] = "1"
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Another model", result.stderr)

    @unittest.skipUnless(sys.platform == "darwin", "uses macOS time/caffeinate")
    def test_default_demo_parameters_are_offline(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        args = output["args"]
        self.assertEqual(args[:2], ["-m", "mlx_video.models.wan_2.generate"])
        self.assertEqual(args[args.index("--model-dir") + 1], str(self.model))
        self.assertEqual(args[args.index("--width") + 1], "512")
        self.assertEqual(args[args.index("--height") + 1], "320")
        self.assertEqual(args[args.index("--num-frames") + 1], "49")
        self.assertEqual(output["offline"], "1")

    @unittest.skipUnless(sys.platform == "darwin", "uses macOS time/caffeinate")
    def test_prompt_output_and_settings_are_forwarded(self):
        self.env["VIDEO_STEPS"] = "10"
        self.env["VIDEO_FRAMES"] = "33"
        video = self.root / "output with spaces" / "sample.mp4"
        result = self.run_cli('A cat with "orange fur"', str(video))
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)["args"]
        self.assertEqual(args[args.index("--prompt") + 1], 'A cat with "orange fur"')
        self.assertEqual(args[args.index("--output-path") + 1], str(video))
        self.assertEqual(args[args.index("--steps") + 1], "10")
        self.assertEqual(args[args.index("--num-frames") + 1], "33")


if __name__ == "__main__":
    unittest.main()
