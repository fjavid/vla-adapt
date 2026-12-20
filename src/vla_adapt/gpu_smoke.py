"""Real GPU integration. Launched only inside the wall-budgeted subprocess."""

import importlib.metadata
import json
import os
import statistics
import sys
import time
from pathlib import Path

from .provenance import file_digest, write_json
from .smoke import rollout_steps, validate_assets


def build_configs(request):
    """Resolve the audited upstream recipes before constructing GPU objects."""
    from omegaconf import OmegaConf

    upstream = Path(request["rlinf"])
    cfg = OmegaConf.load(upstream / "examples/embodiment/config/env/maniskill_rlt.yaml")
    cfg.init_params.max_episode_steps = 500
    cfg.init_params.num_envs = 1
    cfg.total_num_envs = 1
    cfg.video_cfg.video_base_dir = str(Path(request["output"]) / "video")
    cfg.seed = request["seed"]
    cfg.rlt_policy_switch.enable = False
    cfg.rlt_policy_switch.expert_takeover.enable = False
    cfg.init_params.sim_backend = "cuda:0"
    cfg.init_params.render_backend = "cuda:0"
    model_cfg = None
    if request["stage"] == "model":
        stage1 = OmegaConf.load(upstream / "examples/sft/config/maniskill_rlt_stage1_sft_openpi_pi05.yaml")
        model_cfg = OmegaConf.create(OmegaConf.to_container(stage1.actor.model, resolve=True))
        model_cfg.model_path = request["checkpoint"]
        model_cfg.precision = "bf16"
        model_cfg.openpi.task = "eval"
        model_cfg.openpi.torch_compile = False
        model_cfg.openpi.sample_compile = False
        model_cfg.openpi.eval_seed = request["seed"]
        model_cfg.openpi.use_rlt = request["checkpoint_kind"] == "stage1"
        model_cfg.prefix.pool = "rlt_token" if model_cfg.openpi.use_rlt else "masked_mean"
        model_cfg.openpi_data.norm_stats_path = request["norm_stats"]
    return cfg, model_cfg


def run(request):
    if sys.version_info < (3, 10):
        raise RuntimeError("The GPU runtime needs Python >=3.10; use the planned Python 3.11 environment")
    if sys.platform != "linux":
        raise RuntimeError("This smoke worker targets the Linux NVIDIA runtime")
    output = Path(request["output"])
    files = validate_assets(request)
    assets = {
        "physx_library": str((Path.home() / ".sapien/physx/105.1-physx-5.3.1.patch0/libPhysXGpu_64.so").resolve()),
        "checkpoint_kind": request["checkpoint_kind"],
        "weights": [{"path": str(path), "sha256": file_digest(path), "bytes": path.stat().st_size} for path in files],
        "norm_stats_sha256": file_digest(request["norm_stats"]) if request["norm_stats"] else None,
    }
    write_json(output / "assets.json", assets)
    write_json(output / "packages.json", {
        dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
    })

    import torch
    from omegaconf import OmegaConf
    from PIL import Image
    from rlinf.envs.sim.maniskill.maniskill_rlt_env import ManiskillRLTEnv

    if not torch.cuda.is_available():
        raise RuntimeError("A real CUDA GPU is required")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    torch.manual_seed(request["seed"])
    torch.cuda.reset_peak_memory_stats()
    cfg, model_cfg = build_configs(request)
    write_json(output / "env_config.json", OmegaConf.to_container(cfg, resolve=True))
    started = time.monotonic()
    env = ManiskillRLTEnv(cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None)
    try:
        observation, _ = env.reset(seed=request["seed"])
        torch.cuda.synchronize()
        env_seconds = time.monotonic() - started
        assert tuple(observation["states"].shape) == (1, 9), "Expected nine Panda joint positions"
        assert torch.isfinite(observation["states"]).all(), "Non-finite joint state"
        for key in ("main_images", "wrist_images"):
            frame = observation[key]
            assert tuple(frame.shape) == (1, 384, 384, 3), (key, frame.shape)
            assert frame.dtype == torch.uint8, (key, frame.dtype)
            Image.fromarray(frame[0].cpu().numpy()).save(output / f"{key}.png")
        assert observation["task_descriptions"] == ["insert the peg in the hole"]
        space = env.env.unwrapped.single_action_space
        assert space.shape == (8,), space.shape
        low = torch.as_tensor(space.low, device=env.device)
        high = torch.as_tensor(space.high, device=env.device)
        model = None
        model_seconds = None
        if request["stage"] == "model":
            from rlinf.models.embodiment.openpi import get_model

            write_json(output / "model_config.json", OmegaConf.to_container(model_cfg, resolve=True))
            started = time.monotonic()
            model = get_model(model_cfg).eval().requires_grad_(False).to("cuda:0")
            torch.cuda.synchronize()
            model_seconds = time.monotonic() - started

        inference_seconds = []
        clipped_values = 0

        def propose(obs):
            nonlocal clipped_values
            if model is None:
                # Simulator plumbing check only: zero controller input, no learned policy.
                chunk = torch.zeros((1, 10, 8), device=env.device)
            else:
                torch.cuda.synchronize()
                started = time.monotonic()
                with torch.inference_mode():
                    chunk, _ = model.predict_action_batch(obs, mode="eval")
                torch.cuda.synchronize()
                inference_seconds.append(time.monotonic() - started)
            assert tuple(chunk.shape) == (1, 10, 8), chunk.shape
            assert torch.isfinite(chunk).all(), "Non-finite model action"
            # Native output is already in environment units. Apply controller bounds once.
            chunk = chunk.to(env.device)
            clipped = torch.maximum(torch.minimum(chunk, high), low)
            clipped_values += int((clipped != chunk).sum().item())
            return [clipped[:, index, :] for index in range(10)]

        with (output / "steps.jsonl").open("w") as trace:
            def record_step(tick, action, reward, terminated, truncated, info):
                trace.write(json.dumps({
                    "control_tick": tick, "issued_action": action.cpu().tolist(),
                    "reward": float(reward), "terminated": bool(terminated),
                    "truncated": bool(truncated), "success": bool(info.get("success", False)),
                    "action_owner": "frozen_vla" if model is not None else "simulator_check_zero_input",
                }) + "\n")
                trace.flush()

            started = time.monotonic()
            result = rollout_steps(env, observation, propose, max_ticks=request["max_control_ticks"], record_step=record_step)
            torch.cuda.synchronize()
            result["rollout_seconds"] = time.monotonic() - started

        result.update({
            "status": "smoke_completed",
            "evidence": "simulator_only" if model is None else "base_model_compatibility" if request["checkpoint_kind"] == "base" else "stage1_model_rollout",
            "research_performance_estimate": False,
            "requested_task": cfg.init_params.id,
            "resolved_task": env.env.spec.id,
            "robot": env.env.unwrapped.agent.uid,
            "control_mode": cfg.init_params.control_mode,
            "action_dim": 8, "proprio_dim": 9, "execution_chunk": 10,
            "upstream": request["upstream"],
            "env_reset_seconds": env_seconds, "model_load_seconds": model_seconds,
            "inference_seconds": inference_seconds,
            "median_inference_seconds": statistics.median(inference_seconds) if inference_seconds else None,
            "clipped_values_in_proposed_chunks": clipped_values,
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "memory_scope": "PyTorch only; excludes external renderer/PhysX allocations",
        })
        write_json(output / "result.json", result)
        print(json.dumps(result, indent=2))
    finally:
        env.env.close()


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()))
