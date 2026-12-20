import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vla_adapt.cli import main
from vla_adapt.provenance import verify_upstream


class PreflightTests(unittest.TestCase):
    def test_doctor_cli_records_inventory_without_gpu_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "doctor.json"
            result = subprocess.run(
                [sys.executable, "-m", "vla_adapt.cli", "doctor", "--output", str(output)],
                capture_output=True, text=True, timeout=50,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(output.read_text())
            self.assertEqual(report["status"], "inventory_only")
            self.assertEqual(report["gpu_feasibility"], "not_tested")
            self.assertIn("nvidia_smi", report)

    def test_required_gpu_failure_is_saved_and_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "vla_adapt.doctor.probe", return_value={"status": "missing"}
        ):
            output = Path(directory) / "doctor.json"
            self.assertEqual(main(["doctor", "--require-gpu", "--output", str(output)]), 1)
            self.assertEqual(json.loads(output.read_text())["status"], "blocked")

    def test_upstream_verification_uses_real_git_and_rejects_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "rlinf" / "__init__.py"
            source.parent.mkdir()
            source.write_text("# fixture, not an RLinf runtime\n")
            env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)

            def git(*args):
                return subprocess.check_output(
                    ["git", "-C", directory, *args], text=True, env=env,
                    stderr=subprocess.DEVNULL,
                ).strip()

            git("init", "-q")
            git("add", "rlinf")
            git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
            revision = git("rev-parse", "HEAD")
            lock = {"rlinf": {"commit": revision, "url": "fixture"}}
            self.assertEqual(verify_upstream(root, lock)["commit"], revision)
            with self.assertRaisesRegex(ValueError, "differs"):
                verify_upstream(root, {"rlinf": {"commit": "0" * 40}})
            source.write_text("# changed\n")
            with self.assertRaisesRegex(ValueError, "must be audited"):
                verify_upstream(root, lock)
