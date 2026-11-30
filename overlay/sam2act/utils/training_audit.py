"""Optional pilot-run auditing, without changing the policy or its losses."""
import json
from pathlib import Path

import numpy as np
import torch


def initialize_weights(agent, checkpoint_path, log_dir, expand_memory_and_auxiliary=False):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = getattr(agent._network, "module", agent._network)
    state = checkpoint["model_state"]
    migration = None
    if expand_memory_and_auxiliary:
        from sam2act.utils.policy_state import expanded_checkpoint_state
        state, migration = expanded_checkpoint_state(state, model.state_dict())
    result = model.load_state_dict(state, strict=True)
    report = {"checkpoint": checkpoint_path, "source_epoch": checkpoint["epoch"],
              "strict": True, "missing_keys": result.missing_keys,
              "unexpected_keys": result.unexpected_keys,
              "optimizer_restored": False, "start_epoch": 0}
    if migration is not None:
        report['approved_migration'] = migration
    report["initial_amp_scale"] = agent.scaler.get_scale()
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        Path(log_dir, "initialization.json").write_text(json.dumps(report, indent=2))
    # Track a trainable tensor that participates in the current training stage.
    candidates = [(n, p) for n, p in model.named_parameters()
                  if p.requires_grad and ("up0" in n or "lora" in n.lower())]
    name, param = candidates[0] if candidates else next(
        (n, p) for n, p in model.named_parameters() if p.requires_grad)
    agent._audit_probe = (name, param, param.detach().clone())
    print("Strict weight initialization:", report, flush=True)


def record_update(agent, raw_batch, losses, step):
    path = getattr(agent, "_training_audit_path", None)
    if path is None:
        return
    row = {"step": step, **{k: v for k, v in losses.items()
                           if v is None or isinstance(v, (float, int))}}
    for key in ("episode_idx", "keypoint_idx", "initial_frame", "sample_frame"):
        if key in raw_batch:
            value = raw_batch[key]
            row[key] = value.detach().cpu().reshape(-1).tolist() if torch.is_tensor(value) else np.asarray(value).reshape(-1).tolist()
    row["gpu_peak_allocated_mib"] = torch.cuda.max_memory_allocated(agent._device) / 2**20
    row["amp_scale"] = agent.scaler.get_scale()
    if hasattr(agent, "_audit_probe"):
        name, param, before = agent._audit_probe
        row["probe_parameter"] = name
        row["probe_max_change_from_init"] = float((param.detach() - before).abs().max())
        row["probe_gradient_finite"] = None if param.grad is None else bool(torch.isfinite(param.grad).all())
    with open(path, "a") as fp:
        fp.write(json.dumps(row) + "\n")
