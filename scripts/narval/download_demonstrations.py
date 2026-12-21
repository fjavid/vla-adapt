"""Stage the pinned insertion dataset; completed source files are never rewritten."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

from vla_adapt.demonstrations import verify_source_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path,
                        default=Path("manifests/insertion_demonstrations_source.json"))
    args = parser.parse_args()
    source = json.loads(args.manifest.read_text())
    base = (f"https://huggingface.co/datasets/{source['repo_id']}/resolve/"
            f"{source['revision']}")

    def download(entry):
        path = args.output / entry["path"]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".partial")
            with urlopen(f"{base}/{entry['path']}", timeout=120) as response:
                with partial.open("wb") as stream:
                    shutil.copyfileobj(response, stream, length=1024 * 1024)
            verify_source_file(partial, entry)
            partial.rename(path)
        verify_source_file(path, entry)
        return entry["path"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        for count, path in enumerate(pool.map(download, source["files"]), 1):
            print(f"{count}/{len(source['files'])} verified {path}", flush=True)


if __name__ == "__main__":
    main()
