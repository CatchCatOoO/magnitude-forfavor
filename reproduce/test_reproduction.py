"""Offline CLI regressions. Run with python3 -B reproduce/test_reproduction.py."""
import io
import json
import os
from pathlib import Path
import runpy
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent
MODEL = "local:sample"
CAP = 63_959_998_464
DRAFT_SIZE = 2_786_568_256


class LaunchTests(unittest.TestCase):
    """Small local fixtures, simulated file sizes, Linux cgroups and devices."""

    def setUp(self):
        self.main = runpy.run_path(str(ROOT / "serve.py"))["main"]
        self.profile = json.loads((ROOT / "profile.json").read_text())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.state = self.base / "state"
        self.icn = self.base / "icn"
        self.binary = self.icn / "bin" / "magnitude-inference"
        self.cli = self.base / "magnitude"
        self.draft = self.base / self.profile["draft"]
        self.weights = self.base / "weights"
        for folder in ("runtime", "catalog", "bin"):
            (self.icn / folder).mkdir(parents=True)
        self.cli.touch()
        self.binary.touch()
        self.draft.write_bytes(b"GGUF")
        self.weights.mkdir()
        self.sizes = {self.draft: DRAFT_SIZE}
        for name, size in self.profile["shards"].items():
            shard = self.weights / name
            shard.write_bytes(b"GGUF")
            self.sizes[shard] = size
        self.manifest = self.icn / "installation.json"
        self.manifest.write_text(json.dumps({"nativeBuild": "demo", "schemaVersion": 1}))
        self.set_limits(2, CAP)
        self.launch = Mock()
        self.version = Mock(return_value=b'{"native_build":"demo"}')
        self.gpu_clients = Mock(return_value="")

    def set_limits(self, version, limit, swap=0):
        mount = self.base / "sys/fs/cgroup"
        if version == 2:
            folder = mount / "demo"
            fields = {"memory.max": limit, "memory.swap.max": swap}
            line = "0::/demo"
        else:
            folder = mount / "memory/demo"
            fields = {"memory.limit_in_bytes": limit, "memory.swappiness": swap,
                      "memory.memsw.limit_in_bytes": limit}
            line = "1:memory:/demo"
        folder.mkdir(parents=True, exist_ok=True)
        for key, value in fields.items():
            (folder / key).write_text(str(value))
        (self.base / "group").write_text(line)

    def run_cli(self, check=False):
        args = ["serve.py", "--cli", str(self.cli), "--state", str(self.state),
                "--icn", str(self.icn), "--model-id", MODEL, "--weights", str(self.weights),
                "--draft", str(self.draft), "--gpus", "2,3"]
        if check:
            args.append("--check")

        def path(value):
            if str(value) == "/proc/self/cgroup":
                return self.base / "group"
            if str(value).startswith("/sys/fs/cgroup"):
                return self.base / str(value).lstrip("/")
            return Path(value)

        def output(command, **kwargs):
            if command[0] == "nvidia-smi":
                if command[1].startswith("--query-gpu="):
                    return "2, GPU-a, RTX 4090, 1, 0\n3, GPU-b, RTX 4090, 2, 0\n"
                self.assertEqual(command[1], "--query-compute-apps=gpu_uuid")
                return self.gpu_clients()
            self.assertEqual(command, [str(self.binary), "version", "--json"])
            return self.version()

        original = Path.stat

        def file_stat(file, *args, **kwargs):
            info = original(file, *args, **kwargs)
            if file in self.sizes:
                return SimpleNamespace(st_mode=info.st_mode, st_size=self.sizes[file])
            if file == self.state:
                return SimpleNamespace(st_uid=1000, st_mode=stat.S_IFDIR | 0o700)
            return info

        with (
            patch.dict(self.main.__globals__, Path=path, sys=SimpleNamespace(platform="linux")),
            patch.object(sys, "argv", args), patch.object(sys, "stdout", io.StringIO()),
            patch.object(Path, "stat", file_stat), patch.object(os, "umask"),
            patch.object(os, "geteuid", return_value=1000, create=True),
            patch.object(os, "access", side_effect=lambda p, mode: p.is_file()),
            patch.object(os, "execve", self.launch),
            patch("subprocess.check_output", side_effect=output),
        ):
            self.main()

    def reject(self, check=True):
        with self.assertRaises(SystemExit) as failure:
            self.run_cli(check)
        self.assertNotIn(failure.exception.code, (0, None))
        self.launch.assert_not_called()

    def test_valid_preflight_checks_binary_without_launch_or_state(self):
        self.run_cli(check=True)
        self.version.assert_called_once()
        self.launch.assert_not_called()
        self.assertFalse(self.state.exists())

    def test_mismatched_icn_is_rejected_in_both_modes(self):
        self.version.return_value = b'{"native_build":"mismatch"}'
        for check in (True, False):
            with self.subTest(check=check):
                self.reject(check)

    def test_zero_byte_drafter_is_rejected_in_both_modes(self):
        self.draft.write_bytes(b"")
        self.sizes[self.draft] = 0
        for check in (True, False):
            with self.subTest(check=check):
                self.reject(check)

    def test_drafter_bad_magic(self):
        self.draft.write_bytes(b"junk")
        self.reject()

    def test_truncated_drafter(self):
        self.sizes[self.draft] -= 1
        self.reject()

    def test_private_empty_state_and_repeat_launch(self):
        self.state.mkdir(mode=0o700)
        self.run_cli(check=True)
        self.assertEqual(list(self.state.iterdir()), [])
        self.run_cli()
        cfg = json.loads((self.state / "config.json").read_text())
        self.assertEqual(cfg["models"]["contexts"], {MODEL: 131072})
        self.assertEqual(cfg["models"]["drafters"], {MODEL: str(self.draft)})
        self.assertEqual(cfg["devices"]["deviceIds"], ["cuda:a", "cuda:b"])
        self.assertFalse(cfg["network"]["enabled"])
        self.assertEqual(cfg["memoryLimits"]["host"]["maxBytes"], 60_000_000_000)
        self.assertEqual((self.state / ".branch").read_text().strip(), "R45")
        self.assertEqual(self.launch.call_args.args[2]["CUDA_VISIBLE_DEVICES"], "GPU-a,GPU-b")
        self.run_cli()
        self.assertEqual(self.launch.call_count, 2)

    def test_unrelated_files_left_alone(self):
        self.state.mkdir(mode=0o700)
        marker = self.state / "other"
        marker.write_text("keep")
        self.reject(False)
        self.assertEqual(list(self.state.iterdir()), [marker])
        self.assertEqual(marker.read_text(), "keep")

    def test_cap_and_swap_guards(self):
        for version in (1, 2):
            self.set_limits(version, CAP)
            self.run_cli(check=True)
            for limit, swap in [(512 * 1024**2, 0), (CAP + 4096, 0), (CAP, 1)]:
                with self.subTest(version=version, limit=limit, swap=swap):
                    self.set_limits(version, limit, swap)
                    self.reject()

    def test_second_gpu_check_catches_new_client(self):
        self.gpu_clients.side_effect = ["", "GPU-b\n"]
        self.reject(False)
        self.assertEqual(self.gpu_clients.call_count, 2)


def response(data):
    stream = io.BytesIO(data)
    stream.status = 200
    return stream


STEPS = "".join(f"\n{i}. Review the plan for room {i}." for i in range(1, 19))


class WarmupTests(unittest.TestCase):
    def check(self, text, finish="stop", done=True, error=False):
        events = [{"choices": [{"delta": {"reasoning_content": "43 books"}}]}]
        for section in (text[:1], text[1:10], text[10:]):
            events.append({"choices": [{"delta": {"content": section}}]})
        if finish is not None:
            events.append({"choices": [{"delta": {}, "finish_reason": finish}]})
        if error:
            events.append({"error": {"message": "fixture"}})
        events.append({"choices": [], "usage": {"completion_tokens": 250}})
        stream = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
        if done:
            stream += "data: [DONE]\n\n"
        models = {"data": [{"id": MODEL, "context_length": 131072}]}
        args = ["check.py", "--model-id", MODEL, "--warmup"]
        with (
            patch.object(sys, "argv", args), patch.object(sys, "stdout", io.StringIO()),
            patch("http.client.HTTPConnection") as http,
        ):
            http.return_value.getresponse.side_effect = [
                response(json.dumps(models).encode()), response(stream.encode())]
            runpy.run_path(str(ROOT / "check.py"), run_name="__main__")
            self.assertEqual(http.return_value.request.call_count, 2)

    def reject(self, *args, **kwargs):
        with self.assertRaises(SystemExit) as failure:
            self.check(*args, **kwargs)
        self.assertNotIn(failure.exception.code, (0, None))

    def test_complete_split_response(self):
        self.check("43 books" + STEPS)
        self.check("43 books.\n" + STEPS.replace(". Review", ") Review"))

    def test_wrong_total_even_with_complete_steps(self):
        self.reject("143 books" + STEPS)

    def test_missing_steps(self):
        self.reject("43 books")

    def test_bad_numbering_and_empty_steps(self):
        for bad in (STEPS.replace("17.", "16."), STEPS.rsplit("\n", 1)[0],
                    STEPS + "\n19. Extra.", STEPS.replace("Review the plan for room 9.", "")):
            with self.subTest(steps=bad):
                self.reject("43 books" + bad)

    def test_stream_must_finish_normally(self):
        for options in (dict(finish="length"), dict(finish=None), dict(done=False), dict(error=True)):
            with self.subTest(options=options):
                self.reject("43 books" + STEPS, **options)


if __name__ == "__main__":
    unittest.main()
