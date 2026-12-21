"""Pinned LeRobot v2.1 insertion data: integrity, episode splits, train statistics."""

import hashlib
import io
import json
from pathlib import Path
import platform
import time

from .provenance import file_digest, write_json


def verify_source_file(path, entry):
    path = Path(path)
    assert path.stat().st_size == entry["size"], f"Size mismatch: {path}"
    if "sha256" in entry:
        actual = file_digest(path)
        expected = entry["sha256"]
    else:
        digest = hashlib.sha1(f"blob {entry['size']}\0".encode())
        digest.update(path.read_bytes())
        actual = digest.hexdigest()
        expected = entry["git_blob_sha1"]
    assert actual == expected, f"Source digest mismatch: {path}"


def episode_splits(episode_ids, seed=0):
    # A stable hash ordering avoids dependency on an RNG/library version.
    ranked = sorted(episode_ids, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).digest())
    train_end = len(ranked) * 8 // 10
    validation_end = len(ranked) * 9 // 10
    return {"train": sorted(ranked[:train_end]),
            "validation": sorted(ranked[train_end:validation_end]),
            "test": sorted(ranked[validation_end:])}


def training_statistics(episodes, train_ids):
    import numpy as np

    stats = {}
    for key in ("state", "actions"):
        values = np.concatenate([episodes[i][key] for i in train_ids]).astype(np.float64)
        stats[key] = {"mean": values.mean(axis=0).tolist(),
                      "std": values.std(axis=0).tolist(),
                      "q01": np.quantile(values, 0.01, axis=0).tolist(),
                      "q99": np.quantile(values, 0.99, axis=0).tolist()}
    return {"norm_stats": stats}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_dataset(root, manifest_path, output):
    import numpy as np
    import polars as pl
    from PIL import Image, __version__ as pillow_version

    started = time.monotonic()
    root, manifest_path, output = Path(root), Path(manifest_path), Path(output)
    assert not output.exists(), f"Use a new output directory: {output}"
    source = json.loads(manifest_path.read_text())
    for entry in source["files"]:
        verify_source_file(root / entry["path"], entry)
    info = json.loads((root / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1" and info["robot_type"] == "panda"
    assert info["fps"] == 10 and info["total_videos"] == 0 and info["total_tasks"] == 1
    features = info["features"]
    for key, shape in (("state", [9]), ("actions", [8]),
                       ("image", [384, 384, 3]), ("wrist_image", [384, 384, 3])):
        assert features[key]["shape"] == shape, f"Unexpected {key} metadata"
        assert features[key]["dtype"] == ("image" if "image" in key else "float32")
    metadata = read_jsonl(root / "meta/episodes.jsonl")
    ids = [e["episode_index"] for e in metadata]
    assert ids == list(range(info["total_episodes"])), "Missing/reordered episode metadata"
    tasks = read_jsonl(root / "meta/tasks.jsonl")
    assert tasks == [{"task_index": 0, "task": "insert the peg in the hole"}]
    splits = episode_splits(ids)
    expected_paths = {info["data_path"].format(episode_index=i,
                      episode_chunk=i // info["chunks_size"]) for i in ids}
    assert expected_paths == {p.relative_to(root).as_posix() for p in root.glob("data/**/*.parquet")}
    assert expected_paths == {e["path"] for e in source["files"] if e["path"].endswith(".parquet")}

    episodes, records, fingerprints = {}, [], {}
    frame_count = 0
    action_min, action_max = np.full(8, np.inf), np.full(8, -np.inf)
    for episode in metadata:
        i, length = episode["episode_index"], episode["length"]
        assert length > 0 and episode["tasks"] == [tasks[0]["task"]]
        relative = info["data_path"].format(episode_index=i, episode_chunk=i // info["chunks_size"])
        table = pl.read_parquet(root / relative)
        assert table.height == length and set(table.columns) == set(features), f"Episode {i}: schema/length"
        for key, expected in (("episode_index", np.full(length, i)),
                              ("frame_index", np.arange(length)),
                              ("index", np.arange(frame_count, frame_count + length)),
                              ("task_index", np.zeros(length, dtype=np.int64))):
            assert table.schema[key] == pl.Int64, f"Episode {i}: {key} dtype"
            assert np.array_equal(table[key].to_numpy(), expected), f"Episode {i}: {key}"
        assert table.schema["timestamp"] == pl.Float32
        assert np.allclose(table["timestamp"].to_numpy(), np.arange(length) / info["fps"],
                           atol=1e-5, rtol=0), f"Episode {i}: timestamps"
        arrays = {}
        fingerprint = hashlib.sha256()
        for key, width in (("state", 9), ("actions", 8)):
            assert table.schema[key] == pl.Array(pl.Float32, width), f"Episode {i}: {key} dtype"
            values = table[key].to_numpy()
            assert values.shape == (length, width) and np.isfinite(values).all(), f"Episode {i}: {key}"
            fingerprint.update(values.astype("<f4").tobytes())
            arrays[key] = values
        assert np.abs(arrays["actions"]).max() <= 1 + 1e-6, f"Episode {i}: controller bounds"
        action_min = np.minimum(action_min, arrays["actions"].min(axis=0))
        action_max = np.maximum(action_max, arrays["actions"].max(axis=0))
        for key in ("image", "wrist_image"):
            for frame, value in enumerate(table[key].to_list()):
                assert value["bytes"], f"Episode {i}, {key}, frame {frame}: missing embedded image"
                with Image.open(io.BytesIO(value["bytes"])) as image:
                    image.load()
                    assert image.mode == "RGB" and image.size == (384, 384), f"Episode {i}: {key} image"
                    fingerprint.update(image.tobytes())
        content_hash = fingerprint.hexdigest()
        assert content_hash not in fingerprints, f"Duplicate episodes: {fingerprints.get(content_hash)}, {i}"
        fingerprints[content_hash] = i
        episodes[i] = arrays
        records.append({"episode_index": i, "frames": length, "content_sha256": content_hash})
        frame_count += length
        if (i + 1) % 20 == 0:
            print(f"Validated {i + 1}/{len(ids)} episodes, {frame_count} frames", flush=True)
    assert frame_count == info["total_frames"], "Total frame count differs"

    # No output is marked passed until the entire dataset has been checked.
    output.mkdir(parents=True)
    split_record = {"source_manifest_sha256": file_digest(manifest_path),
                    "seed": 0, "method": "sha256(seed:episode_id), 80/10/10 by episode",
                    "episodes": splits,
                    "frames": {key: sum(len(episodes[i]["state"]) for i in group)
                               for key, group in splits.items()}}
    write_json(output / "splits.json", split_record)
    write_json(output / "norm_stats.json", training_statistics(episodes, splits["train"]))
    report = {"status": "passed", "scope": "stored data integrity and episode partitioning",
              "source_repo": source["repo_id"], "source_revision": source["revision"],
              "source_manifest_sha256": file_digest(manifest_path),
              "source_files_verified": len(source["files"]),
              "source_bytes_verified": sum(e["size"] for e in source["files"]),
              "episodes": len(ids), "frames": frame_count, "images_decoded": frame_count * 2,
              "duplicate_episodes": 0, "episode_records": records,
              "action_min": action_min.tolist(), "action_max": action_max.tolist(),
              "splits_sha256": file_digest(output / "splits.json"),
              "norm_stats_sha256": file_digest(output / "norm_stats.json"),
              "normalization": "training frames only; each stored tick once; float64 mean, population std, exact linear q01/q99; no padding/window weighting",
              "limitations": ["No reset seeds or scene/dynamics IDs: no layout-disjointness claim",
                              "No rewards, terminal flags, final next observation: success/replay unverified",
                              "No native training-loader or physical action-contract parity check"],
              "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                          "polars": pl.__version__, "pillow": pillow_version},
              "elapsed_seconds": time.monotonic() - started}
    write_json(output / "validation.json", report)
    return report
