"""Small, explicit provenance records for the feasibility run."""

import hashlib
import json
import subprocess
from pathlib import Path


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_lock(path):
    return json.loads(Path(path).read_text())


def verify_upstream(directory, lock):
    directory = Path(directory).expanduser().resolve()

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(directory), *args], text=True, timeout=30
        ).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != directory:
        raise ValueError("--rlinf must point to the root of the RLinf checkout")
    revision = git("rev-parse", "HEAD")
    if revision != lock["rlinf"]["commit"]:
        raise ValueError(f"RLinf revision {revision} differs from the audited lock")
    changes = git("status", "--porcelain", "--untracked-files=all", "--", "rlinf", "examples")
    if changes:
        raise ValueError(f"RLinf source/config changes must be audited first:\n{changes}")
    return {
        "path": str(directory),
        "commit": revision,
        "url": lock["rlinf"]["url"],
        # The upstream installer can modify pyproject.toml/uv.lock.
        "other_tracked_changes": git("status", "--porcelain", "--untracked-files=no"),
    }
