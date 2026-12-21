"""Stage the pinned official JAX base on an internet-enabled login node."""

import argparse
import base64
import concurrent.futures
import hashlib
import json
from pathlib import Path, PurePosixPath
import urllib.parse
import urllib.request

import google_crc32c


def download_one(item, manifest, destination):
    prefix = manifest["prefix"]
    assert item["name"].startswith(prefix)
    relative = PurePosixPath(item["name"][len(prefix):])
    assert not relative.is_absolute() and ".." not in relative.parts
    path = destination / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    url = (
        "https://storage.googleapis.com/" + manifest["bucket"] + "/"
        + urllib.parse.quote(item["name"], safe="/")
        + "?generation=" + item["generation"]
    )
    # Existing complete files are verified again; interrupted files are replaced.
    if not path.exists():
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as target:
            while block := response.read(8 * 1024 * 1024):
                target.write(block)
    source = path if path.exists() else partial
    sha256 = hashlib.sha256()
    crc32c = google_crc32c.Checksum()
    with source.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            sha256.update(block)
            crc32c.update(block)
    assert source.stat().st_size == int(item["size"]), f"Size mismatch: {source}"
    assert base64.b64encode(crc32c.digest()).decode() == item["crc32c"], f"CRC32C mismatch: {source}"
    if source == partial:
        partial.rename(path)
    print(f"Verified {relative}: {item['size']} bytes", flush=True)
    return {**item, "relative_path": str(relative), "sha256": sha256.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert manifest["bucket"] == "openpi-assets"
    assert manifest["prefix"] == "checkpoints/pi05_base/"
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(
            lambda item: download_one(item, manifest, args.destination), manifest["files"]
        ))
    record = {**manifest, "files": files}
    (args.destination / "source_manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Verified all {len(files)} source files", flush=True)


if __name__ == "__main__":
    main()
