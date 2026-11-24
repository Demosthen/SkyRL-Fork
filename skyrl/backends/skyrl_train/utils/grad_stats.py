"""Worker-side gradient snapshots and inner products, for gradient diagnostics.

A *slot* is a snapshot of a model's accumulated gradient: a list with one entry per
trainable parameter (the local shard under FSDP2, ``None`` if the parameter had no
gradient). ``gram_matrix`` returns all pairwise inner products between slots. It
computes them shard-locally in float64, then all-reduces along the mesh dimensions
where the gradients are sharded (replicated dimensions are not summed). Only a
K x K matrix leaves the workers.
"""

import re
import zlib
from typing import Iterable, Optional

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

GradSlot = list[Optional[torch.Tensor]]


def snapshot_grads(params: Iterable[torch.nn.Parameter]) -> GradSlot:
    """Copy the current ``.grad`` of each parameter (None stays None)."""
    return [None if p.grad is None else p.grad.detach().clone() for p in params]


def _local_and_shard_groups(t: torch.Tensor) -> tuple[torch.Tensor, tuple]:
    """Local tensor, and the process groups to sum over to get a global inner product."""
    if not isinstance(t, DTensor):
        return t, ()
    groups = []
    for dim, placement in enumerate(t.placements):
        if placement.is_shard():
            groups.append(t.device_mesh.get_group(dim))
        elif placement.is_partial():
            raise ValueError("gradients with Partial placement are not supported")
    return t.to_local(), tuple(groups)


def gram_matrix(slots: list[GradSlot]) -> torch.Tensor:
    """G[i, j] = <slot_i, slot_j> over all parameters, as a float64 CPU tensor.

    Collective: every rank holding a shard must call this with the same slots.
    """
    k = len(slots)
    n = len(slots[0]) if slots else 0
    if any(len(s) != n for s in slots):
        raise ValueError("slots were taken from different parameter lists")
    partial_by_groups: dict[tuple, torch.Tensor] = {}
    for i in range(n):
        entries = [s[i] for s in slots]
        ref = next((e for e in entries if e is not None), None)
        if ref is None:
            continue
        ref_local, groups = _local_and_shard_groups(ref)
        rows = [
            (
                torch.zeros(ref_local.numel(), dtype=torch.float64, device=ref_local.device)
                if e is None
                else _local_and_shard_groups(e)[0].reshape(-1).to(torch.float64)
            )
            for e in entries
        ]
        m = torch.stack(rows)
        acc = partial_by_groups.get(groups)
        partial_by_groups[groups] = m @ m.T if acc is None else acc + m @ m.T
    gram = torch.zeros(k, k, dtype=torch.float64)
    for groups, part in partial_by_groups.items():
        for group in groups:
            dist.all_reduce(part, op=dist.ReduceOp.SUM, group=group)
        gram += part.cpu()
    return gram


# ---------------------------------------------------------------- grouped / weighted Gram matrices
_LAYER = re.compile(r"layers\.(\d+)\.")
_MODULE = re.compile(r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.")
_LORA = re.compile(r"lora_(A|B)")


def param_groups(name: str) -> list[str]:
    """Group labels of a parameter, e.g. ["layer:12", "module:down_proj", "lora:A"]."""
    out = []
    for prefix, pattern in (("layer", _LAYER), ("module", _MODULE), ("lora", _LORA)):
        m = pattern.search(name)
        out.append(f"{prefix}:{m.group(1) if m else 'other'}")
    return out


def gram_matrices(
    slots: list[GradSlot],
    labels: Optional[list[list[str]]] = None,
    weights: Optional[dict[str, list[Optional[torch.Tensor]]]] = None,
) -> dict[str, torch.Tensor]:
    """Gram matrices of ``slots`` in several metrics, total and per parameter group.

    ``weights[metric][i]`` is a non-negative tensor shaped like parameter i's gradient (local
    shard; None = parameter skipped in that metric): the metric's inner product is
    sum_i <a_i * w_i, b_i>. The plain inner product is always returned as metric "raw".
    ``labels[i]`` lists parameter i's group labels (``param_groups``).
    Keys: "<metric>" (all parameters) and "<metric>|<label>". float64 CPU tensors.
    Collective, like ``gram_matrix``.
    """
    k = len(slots)
    n = len(slots[0]) if slots else 0
    if any(len(s) != n for s in slots):
        raise ValueError("slots were taken from different parameter lists")
    metrics = {"raw": None, **(weights or {})}
    keys = [m for m in metrics] + [f"{m}|{g}" for m in metrics for g in sorted({g for ls in (labels or []) for g in ls})]
    index = {key: j for j, key in enumerate(keys)}
    partial_by_groups: dict[tuple, torch.Tensor] = {}
    for i in range(n):
        entries = [s[i] for s in slots]
        ref = next((e for e in entries if e is not None), None)
        if ref is None:
            continue
        ref_local, groups = _local_and_shard_groups(ref)
        m = torch.stack(
            [
                (
                    torch.zeros(ref_local.numel(), dtype=torch.float64, device=ref_local.device)
                    if e is None
                    else _local_and_shard_groups(e)[0].reshape(-1).to(torch.float64)
                )
                for e in entries
            ]
        )
        acc = partial_by_groups.get(groups)
        if acc is None:
            acc = partial_by_groups[groups] = torch.zeros(len(keys), k, k, dtype=torch.float64, device=m.device)
        for metric, w in metrics.items():
            if w is None and metric != "raw":
                continue
            if metric == "raw":
                part = m @ m.T
            else:
                if w[i] is None:
                    continue
                wl = _local_and_shard_groups(w[i])[0] if isinstance(w[i], DTensor) else w[i]
                part = (m * wl.reshape(1, -1).to(device=m.device, dtype=torch.float64)) @ m.T
            acc[index[metric]] += part
            for label in labels[i] if labels else []:
                acc[index[f"{metric}|{label}"]] += part
    out = torch.zeros(len(keys), k, k, dtype=torch.float64)
    for groups, part in partial_by_groups.items():
        for group in groups:
            dist.all_reduce(part, op=dist.ReduceOp.SUM, group=group)
        out += part.cpu()
    return {key: out[j] for key, j in index.items()}


def adam_preconditioner(optimizer, params, power: float = 1.0) -> list[Optional[torch.Tensor]]:
    """Per-parameter (1 / (sqrt(v_hat) + eps)) ** power from Adam's state (None if no state).

    v_hat is the bias-corrected second moment (a global factor, so cosines do not depend on it,
    but it fixes the scale relative to eps exactly as in the update). power=1: first-order effect
    of an Adam step built from one gradient on another objective (<a, D b>); power=2: inner
    product of two Adam update directions (<D a, D b>).
    """
    out: list[Optional[torch.Tensor]] = []
    for p in params:
        state = optimizer.state.get(p, {}) if optimizer is not None else {}
        v = state.get("exp_avg_sq")
        if v is None:
            out.append(None)
            continue
        group = next(g for g in optimizer.param_groups if any(q is p for q in g["params"]))
        step = float(state["step"]) if "step" in state else 1.0
        bias = 1.0 - group["betas"][1] ** max(step, 1.0)
        local = _local_and_shard_groups(v)[0] if isinstance(v, DTensor) else v
        out.append((1.0 / (torch.sqrt(local.float() / bias) + group["eps"])) ** power)
    return out


# ---------------------------------------------------------------- coordinate-subsample dumps
def coordinate_subsample(name: str, numel: int, frac: float, seed: int, rank: int) -> torch.Tensor:
    """Fixed sorted random subset of a local shard's flat coordinates (same for every slot,
    job and checkpoint with the same parameter name, shard size, rank and seed)."""
    count = max(1, int(round(frac * numel)))
    g = torch.Generator().manual_seed((zlib.crc32(name.encode()) ^ (seed * 1000003) ^ (rank * 7919)) & 0x7FFFFFFF)
    return torch.randperm(numel, generator=g)[:count].sort().values


def dump_slots(
    path: str,
    tag: str,
    slots: list[GradSlot],
    names: list[str],
    frac: float,
    seed: int,
    extra: Optional[dict[str, list[Optional[torch.Tensor]]]] = None,
) -> dict:
    """Write each slot's subsampled local coordinates as one float32 array
    ``<path>/<tag>.rank<r>.npy`` of shape (len(slots), n_coords); ``extra`` tensors (e.g. the
    Adam preconditioner) go to ``<path>/<tag>.<key>.rank<r>.npy`` (1, n_coords). The first call
    for a path also writes ``index.rank<r>.json`` (parameter names, labels, local sizes,
    coordinate counts) so the columns can be grouped later. Not collective."""
    import json
    import os

    import numpy as np

    rank = dist.get_rank() if dist.is_initialized() else 0
    os.makedirs(path, exist_ok=True)
    cols, meta = [], []
    for i, name in enumerate(names):
        ref = next((s[i] for s in slots if s[i] is not None), None)
        if ref is None and extra:
            ref = next((x[i] for x in extra.values() if x[i] is not None), None)
        if ref is None:
            meta.append({"name": name, "numel": 0, "count": 0, "groups": param_groups(name)})
            continue
        local = _local_and_shard_groups(ref)[0] if isinstance(ref, DTensor) else ref
        idx = coordinate_subsample(name, local.numel(), frac, seed, rank)
        cols.append((i, idx))
        meta.append({"name": name, "numel": local.numel(), "count": len(idx), "groups": param_groups(name)})

    def gather(vec: list[Optional[torch.Tensor]]) -> np.ndarray:
        parts = []
        for i, idx in cols:
            e = vec[i]
            if e is None:
                parts.append(torch.zeros(len(idx), dtype=torch.float32))
            else:
                loc = _local_and_shard_groups(e)[0] if isinstance(e, DTensor) else e
                parts.append(loc.reshape(-1)[idx.to(loc.device)].float().cpu())
        return torch.cat(parts).numpy() if parts else np.zeros(0, np.float32)

    index_file = os.path.join(path, f"index.rank{rank}.json")
    if not os.path.exists(index_file):
        with open(index_file, "w") as f:
            json.dump({"frac": frac, "seed": seed, "rank": rank, "params": meta}, f)
    if slots:
        np.save(os.path.join(path, f"{tag}.rank{rank}.npy"), np.stack([gather(s) for s in slots]))
    for key, vec in (extra or {}).items():
        np.save(os.path.join(path, f"{tag}.{key}.rank{rank}.npy"), gather(vec)[None])
    return {"rank": rank, "n_coords": int(sum(len(idx) for _, idx in cols)), "n_slots": len(slots)}
