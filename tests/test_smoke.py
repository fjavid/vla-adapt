import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vla_adapt.smoke import checkpoint_files, rollout_steps, run_bounded, validate_assets


ROOT = Path(__file__).resolve().parents[1]


class SmokeTests(unittest.TestCase):
    def test_dry_run_needs_no_runtime_and_creates_no_run_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            result = subprocess.run([
                sys.executable, "-m", "vla_adapt.cli", "smoke", "--stage", "simulator",
                "--rlinf", "/not-installed/RLinf", "--asset-root", "/not-installed/assets",
                "--lock-file", str(ROOT / "upstream.lock.json"),
                "--output", str(output), "--dry-run",
            ], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["status"], "dry_run")
            self.assertEqual(report["gpu_feasibility"], "not_tested")
            self.assertEqual(report["asset_validation"], "not_run")
            self.assertFalse(output.exists())

    def test_terminal_and_budget_stop_inside_chunks(self):
        class Environment:
            def __init__(self, terminal_at):
                self.actions = []
                self.terminal_at = terminal_at

            def step(self, action, auto_reset):
                self.actions.append(action)
                done = len(self.actions) == self.terminal_at
                return None, 1.0, done, False, {"success": done}

        for terminal_at, cap, expected_ticks, reason in (
            (2, 20, 2, "terminated"), (100, 3, 3, "interaction_cap"),
        ):
            with self.subTest(reason=reason):
                env = Environment(terminal_at)
                trace = []
                result = rollout_steps(
                    env, None, lambda obs: list(range(10)), max_ticks=cap,
                    record_step=lambda *args: trace.append(args),
                )
                self.assertEqual(result["control_ticks"], expected_ticks)
                self.assertEqual(result["policy_calls"], 1)
                self.assertEqual(result["stop_reason"], reason)
                self.assertEqual(len(env.actions), expected_ticks)
                self.assertEqual(len(trace), expected_ticks)
                self.assertEqual(result["reward_sum"], expected_ticks)

    def test_worker_timeout_is_nonzero_and_normal_completion_succeeds(self):
        with tempfile.TemporaryDirectory() as directory:
            for code, seconds, expected in (
                ("print('done')", 5, 0), ("import time; time.sleep(60)", 0.1, 124),
            ):
                result = run_bounded(
                    [sys.executable, "-c", code], seconds=seconds,
                    log_path=Path(directory) / "worker.log", environment=dict(os.environ),
                )
                self.assertEqual(result, expected)

    def test_assets_enforce_stage1_weights_and_joint_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            physx = root / ".sapien/physx/105.1-physx-5.3.1.patch0"
            physx.mkdir(parents=True)
            (physx / "libPhysXGpu_64.so").write_text("fixture, not a runtime")
            tokenizer = root / ".cache/openpi/big_vision/paligemma_tokenizer.model"
            tokenizer.parent.mkdir(parents=True)
            tokenizer.write_text("fixture")
            checkpoint = root / "actor"
            checkpoint.mkdir()
            (checkpoint / "model.safetensors").write_text("fixture")
            with self.assertRaisesRegex(ValueError, "full_weights"):
                checkpoint_files(checkpoint, "stage1")
            (checkpoint / "full_weights.pt").write_text("fixture")
            stats = {name: {field: [1.0] * size for field in ("mean", "std", "q01", "q99")}
                     for name, size in (("state", 9), ("actions", 8))}
            norm = root / "norm_stats.json"
            norm.write_text(json.dumps({"norm_stats": stats}))
            request = {"asset_root": directory, "stage": "model", "checkpoint": str(checkpoint),
                       "checkpoint_kind": "stage1", "norm_stats": str(norm)}
            with patch("vla_adapt.smoke.Path.home", return_value=root):
                self.assertEqual(validate_assets(request), [checkpoint / "full_weights.pt"])
            stats["actions"]["mean"].pop()
            norm.write_text(json.dumps({"norm_stats": stats}))
            with patch("vla_adapt.smoke.Path.home", return_value=root), self.assertRaisesRegex(ValueError, "Expected 8"):
                validate_assets(request)

    def test_physx_must_be_visible_through_sapiens_native_home_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assets = root / "assets"
            native_home = root / "home"
            relative = Path(".sapien/physx/105.1-physx-5.3.1.patch0")
            (assets / relative).mkdir(parents=True)
            (assets / relative / "libPhysXGpu_64.so").write_text("fixture")
            request = {"asset_root": str(assets), "stage": "simulator"}
            with patch("vla_adapt.smoke.Path.home", return_value=native_home):
                with self.assertRaisesRegex(FileNotFoundError, "native cache"):
                    validate_assets(request)
                (native_home / relative).parent.mkdir(parents=True)
                (native_home / relative).symlink_to(assets / relative, target_is_directory=True)
                self.assertEqual(validate_assets(request), [])

    def test_indexed_base_requires_every_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"a": "part1.safetensors", "b": "part2.safetensors"}
            }))
            (root / "part1.safetensors").write_text("fixture")
            with self.assertRaises(FileNotFoundError):
                checkpoint_files(root, "base")
