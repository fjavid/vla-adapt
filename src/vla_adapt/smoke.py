"""Launch a bounded worker; keep planning and local checks free of GPU imports."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .provenance import read_lock, verify_upstream, write_json


def positive_int(value):
    value = int(value)
    if value < 1:
        raise ValueError("budget must be positive")
    return value


def add_arguments(parser):
    parser.add_argument("--task", choices=["insertion"], default="insertion")
    parser.add_argument("--method", choices=["frozen"], default="frozen")
    parser.add_argument("--stage", choices=["simulator", "model"], default="model")
    parser.add_argument("--rlinf", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-kind", choices=["base", "stage1"])
    parser.add_argument("--norm-stats", type=Path)
    parser.add_argument("--lock-file", type=Path, default=Path("upstream.lock.json"))
    parser.add_argument("--max-control-ticks", type=positive_int, default=20)
    parser.add_argument("--max-wall-seconds", type=positive_int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("artifacts/smoke"))
    parser.add_argument("--dry-run", action="store_true")


def checkpoint_files(directory, kind):
    directory = Path(directory)
    full = [directory / name for name in (
        "actor/model_state_dict/full_weights.pt", "model_state_dict/full_weights.pt", "full_weights.pt"
    )]
    present = [path for path in full if path.is_file()]
    if kind == "stage1":
        if len(present) != 1:
            raise ValueError("Stage-1 needs exactly one full_weights.pt, including its RLT module")
        files = present
    else:
        if present:
            raise ValueError("A full-weight checkpoint must be explicitly selected as stage1")
        single = directory / "model.safetensors"
        index = directory / "model.safetensors.index.json"
        if single.is_file() and index.is_file():
            raise ValueError("Choose a single unambiguous base checkpoint")
        if index.is_file():
            shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
            if not shards:
                raise ValueError("Checkpoint shard index is empty")
            files = [index] + [directory / shard for shard in shards]
        else:
            files = [single]
    for path in files:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty checkpoint file: {path}")
    return files


def validate_assets(request):
    root = Path(request["asset_root"])
    physx = root / ".sapien/physx/105.1-physx-5.3.1.patch0"
    library = physx / "libPhysXGpu_64.so"
    if not library.is_file():
        raise FileNotFoundError(f"Stage the SAPIEN PhysX libraries before the job: {physx}")
    # SAPIEN 3.0.1 ignores PHYSX_DIR and otherwise attempts an online download.
    native_library = Path.home() / ".sapien/physx/105.1-physx-5.3.1.patch0/libPhysXGpu_64.so"
    if not native_library.is_file() or not native_library.samefile(library):
        raise FileNotFoundError(
            f"Link SAPIEN's native cache {native_library.parent} to {physx} before the job"
        )
    if request["stage"] == "simulator":
        return []
    tokenizer = root / ".cache/openpi/big_vision/paligemma_tokenizer.model"
    if not tokenizer.is_file():
        raise FileNotFoundError(f"Stage the OpenPI tokenizer before the job: {tokenizer}")
    norm_path = Path(request["norm_stats"])
    stats = json.loads(norm_path.read_text())["norm_stats"]
    for name, size in (("state", 9), ("actions", 8)):
        for field in ("mean", "std", "q01", "q99"):
            if len(stats[name][field]) != size:
                raise ValueError(f"Expected {size} values in norm_stats.{name}.{field}")
    return checkpoint_files(request["checkpoint"], request["checkpoint_kind"])


def run_bounded(command, *, seconds, log_path, environment):
    """The cap includes imports, asset hashing, model loading, and GPU work."""
    with Path(log_path).open("w") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=environment,
            start_new_session=True,
        )
        try:
            return process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            return 124


def run_smoke(args):
    if args.stage == "model" and not all((args.checkpoint, args.checkpoint_kind, args.norm_stats)):
        raise ValueError("Model smoke requires --checkpoint, --checkpoint-kind, and --norm-stats")
    if args.stage == "simulator" and any((args.checkpoint, args.checkpoint_kind, args.norm_stats)):
        raise ValueError("Simulator-only checks do not load model assets")
    request = {
        key: str(value.expanduser().resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items() if key not in ("command", "dry_run")
    }
    request["lock"] = read_lock(args.lock_file)
    output = Path(request["output"])
    command = [sys.executable, "-m", "vla_adapt.gpu_smoke", str(output / "request.json")]
    if args.dry_run:
        print(json.dumps({
            "status": "dry_run", "request": request, "worker_command": command,
            "asset_validation": "not_run", "gpu_feasibility": "not_tested",
        }, indent=2))
        return 0
    request["upstream"] = verify_upstream(args.rlinf, request["lock"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "request.json", request)
    environment = dict(os.environ)
    source = str(Path(__file__).resolve().parents[1])
    environment["PYTHONPATH"] = os.pathsep.join((source, request["rlinf"]))
    environment.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled",
        "JAX_PLATFORMS": "cpu", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "MS_ASSET_DIR": str(Path(request["asset_root"]) / ".maniskill"),
        "OPENPI_DATA_HOME": str(Path(request["asset_root"]) / ".cache/openpi"),
    })
    started = time.monotonic()
    code = run_bounded(command, seconds=args.max_wall_seconds,
                       log_path=output / "worker.log", environment=environment)
    report = {
        "status": "completed" if code == 0 else "timeout" if code == 124 else "failed",
        "worker_exit_code": code,
        "wall_seconds": time.monotonic() - started,
        "worker_log": str(output / "worker.log"),
        "result": str(output / "result.json"),
    }
    if code == 0 and not (output / "result.json").is_file():
        report["status"] = "failed"
        report["error"] = "Worker exited without a result"
        code = 1
    write_json(output / "run.json", report)
    print(json.dumps(report, indent=2))
    return code if code >= 0 else 1


def bound_actions(actions, low, high):
    """Apply controller limits to decoded torch actions, without renormalizing."""
    return actions.maximum(low).minimum(high)


def rollout_steps(env, observation, propose, *, max_ticks, record_step):
    """One environment, one episode; never execute a chunk tail after done."""
    ticks = 0
    calls = 0
    total_reward = 0.0
    while ticks < max_ticks:
        actions = propose(observation)
        calls += 1
        if len(actions) == 0:
            raise ValueError("The policy returned an empty action chunk")
        for action in actions:
            observation, reward, terminated, truncated, info = env.step(action, auto_reset=False)
            ticks += 1
            total_reward += float(reward)
            record_step(ticks, action, reward, terminated, truncated, info)
            if bool(terminated) or bool(truncated) or ticks == max_ticks:
                return {
                    "control_ticks": ticks, "policy_calls": calls, "reward_sum": total_reward,
                    "stop_reason": "terminated" if bool(terminated) else "truncated" if bool(truncated) else "interaction_cap",
                    "success": bool(info.get("success", False)),
                }
