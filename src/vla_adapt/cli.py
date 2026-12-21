"""Run from the project root with PYTHONPATH=src python -m vla_adapt.cli."""

import argparse
import json
from pathlib import Path

from .doctor import inventory
from .provenance import read_lock, verify_upstream, write_json
from .smoke import add_arguments, run_smoke


def main(argv=None):
    parser = argparse.ArgumentParser(description="VLA adaptation feasibility tools")
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser("doctor", help="Record hardware and dependency availability")
    doctor.add_argument("--profile", choices=["smoke"], default="smoke")
    doctor.add_argument("--require-gpu", action="store_true")
    doctor.add_argument("--output", type=Path, default=Path("artifacts/doctor.json"))

    lock = commands.add_parser("lock-upstream", help="Verify an existing pinned RLinf checkout")
    lock.add_argument("--rlinf", type=Path, required=True)
    lock.add_argument("--lock-file", type=Path, default=Path("upstream.lock.json"))
    lock.add_argument("--output", type=Path, default=Path("artifacts/upstream.json"))

    smoke = commands.add_parser("smoke", help="Run one bounded simulator/model check")
    add_arguments(smoke)

    data = commands.add_parser("validate-data", help="Validate insertion demos and freeze episode splits")
    data.add_argument("--task", choices=["insertion"], default="insertion")
    data.add_argument("--dataset", type=Path, required=True)
    data.add_argument("--manifest", type=Path,
                      default=Path("manifests/insertion_demonstrations_source.json"))
    data.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "validate-data":
        from .demonstrations import validate_dataset
        report = validate_dataset(args.dataset, args.manifest, args.output)
        print(json.dumps({"status": report["status"], "episodes": report["episodes"],
                          "frames": report["frames"], "output": str(args.output)}))
        return 0
    if args.command == "smoke":
        return run_smoke(args)
    if args.command == "doctor":
        report = inventory(require_gpu=args.require_gpu)
        write_json(args.output, report)
        print(json.dumps({"status": report["status"], "report": str(args.output)}))
        return 1 if report["status"] == "blocked" else 0
    report = verify_upstream(args.rlinf, read_lock(args.lock_file))
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
