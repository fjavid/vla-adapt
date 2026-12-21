import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from vla_adapt.cli import main
from vla_adapt.demonstrations import episode_splits, training_statistics, validate_dataset
from vla_adapt.provenance import file_digest, write_json


class SplitTests(unittest.TestCase):
    def test_deterministic_disjoint_complete_episodes(self):
        ids = list(range(400))
        split = episode_splits(ids)
        self.assertEqual(split, episode_splits(list(reversed(ids))))
        self.assertEqual([len(v) for v in split.values()], [320, 40, 40])
        flattened = [i for group in split.values() for i in group]
        self.assertEqual(sorted(flattened), ids)
        self.assertNotEqual(split, episode_splits(ids, seed=1))


HAS_DATA_PACKAGES = all(importlib.util.find_spec(name) is not None
                        for name in ("numpy", "polars", "PIL"))


@unittest.skipUnless(HAS_DATA_PACKAGES, "Run in the Narval inference runtime for dataset tests")
class DatasetTests(unittest.TestCase):
    def make_dataset(self, root, duplicate=False):
        import polars as pl
        from PIL import Image

        features = {"state": {"shape": [9], "dtype": "float32"},
                    "actions": {"shape": [8], "dtype": "float32"},
                    "image": {"shape": [384, 384, 3], "dtype": "image"},
                    "wrist_image": {"shape": [384, 384, 3], "dtype": "image"}}
        for key in ("episode_index", "frame_index", "index", "timestamp", "task_index"):
            features[key] = {"shape": [1], "dtype": "float32" if key == "timestamp" else "int64"}
        info = {"codebase_version": "v2.1", "robot_type": "panda", "fps": 10,
                "total_videos": 0, "total_tasks": 1, "total_episodes": 10,
                "total_frames": 20, "chunks_size": 1000, "features": features,
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"}
        write_json(root / "meta/info.json", info)
        task = "insert the peg in the hole"
        (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": task}) + "\n")
        episodes = []
        for i in range(10):
            value = 0 if duplicate else i
            image = io.BytesIO()
            Image.new("RGB", (384, 384), (value, 2, 3)).save(image, format="PNG")
            data = {"image": [{"bytes": image.getvalue(), "path": None}] * 2,
                    "wrist_image": [{"bytes": image.getvalue(), "path": None}] * 2,
                    "state": [[value / 10] * 9] * 2, "actions": [[value / 10] * 8] * 2,
                    "timestamp": [0., .1], "episode_index": [i] * 2,
                    "frame_index": [0, 1], "index": [2 * i, 2 * i + 1], "task_index": [0, 0]}
            table = pl.DataFrame(data, schema_overrides={"state": pl.Array(pl.Float32, 9),
                                 "actions": pl.Array(pl.Float32, 8), "timestamp": pl.Float32})
            path = root / info["data_path"].format(episode_chunk=0, episode_index=i)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.write_parquet(path)
            episodes.append({"episode_index": i, "length": 2, "tasks": [task]})
        (root / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
        files = []
        for path in sorted(root.rglob("*")):
            if path.is_file():
                entry = {"path": path.relative_to(root).as_posix(), "size": path.stat().st_size}
                if path.suffix == ".parquet":
                    entry["sha256"] = file_digest(path)
                else:
                    entry["git_blob_sha1"] = hashlib.sha1(
                        f"blob {entry['size']}\0".encode() + path.read_bytes()).hexdigest()
                files.append(entry)
        manifest = root.parent / "source.json"
        write_json(manifest, {"repo_id": "synthetic", "revision": "test", "files": files})
        return manifest

    def test_full_validation_cli_and_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            manifest = self.make_dataset(base / "data")
            output = base / "output"
            self.assertEqual(main(["validate-data", "--dataset", str(base / "data"),
                                   "--manifest", str(manifest), "--output", str(output)]), 0)
            report = json.loads((output / "validation.json").read_text())
            self.assertEqual((report["episodes"], report["frames"], report["images_decoded"]), (10, 20, 40))
            splits = json.loads((output / "splits.json").read_text())
            stats = json.loads((output / "norm_stats.json").read_text())["norm_stats"]
            self.assertAlmostEqual(stats["actions"]["mean"][0], sum(splits["episodes"]["train"]) / 80)
            self.assertEqual(report["norm_stats_sha256"], file_digest(output / "norm_stats.json"))

    def test_training_statistics_ignore_heldout_extremes(self):
        import numpy as np

        episodes = {0: {"state": np.array([[0.], [2.]]), "actions": np.array([[2.], [4.]])},
                    1: {"state": np.array([[1e9]]), "actions": np.array([[-1e9]])}}
        stats = training_statistics(episodes, [0])["norm_stats"]
        self.assertEqual(stats["state"]["mean"], [1.])
        self.assertEqual(stats["state"]["std"], [1.])
        self.assertAlmostEqual(stats["actions"]["q01"][0], 2.02)
        self.assertAlmostEqual(stats["actions"]["q99"][0], 3.98)
        episodes[1]["state"] *= -1
        self.assertEqual(stats, training_statistics(episodes, [0])["norm_stats"])

    def test_duplicate_content_cannot_cross_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            manifest = self.make_dataset(base / "data", duplicate=True)
            with self.assertRaisesRegex(AssertionError, "Duplicate episodes"):
                validate_dataset(base / "data", manifest, base / "output")
            self.assertFalse((base / "output/validation.json").exists())


if __name__ == "__main__":
    unittest.main()
