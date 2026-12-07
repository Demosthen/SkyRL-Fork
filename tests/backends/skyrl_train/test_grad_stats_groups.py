"""CPU tests for grouped / Adam-weighted Gram matrices and coordinate dumps (grad_stats).

uv run --isolated --extra dev pytest tests/backends/skyrl_train/test_grad_stats_groups.py
"""

import json
import os
import socket

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from skyrl.backends.skyrl_train.utils.grad_stats import (
    adam_preconditioner,
    coordinate_subsample,
    dump_slots,
    gram_matrices,
    gram_matrix,
    param_groups,
)

NAMES = [
    "model.layers.0.self_attn.q_proj.lora_A.default.weight",
    "model.layers.0.self_attn.q_proj.lora_B.default.weight",
    "model.layers.1.mlp.down_proj.lora_A.default.weight",
]
SHAPES = [(7, 5), (4,), (1, 3)]
K = 3


def _vectors(seed=0):
    g = torch.Generator().manual_seed(seed)
    return [[torch.randn(s, generator=g, dtype=torch.float64) for s in SHAPES] for _ in range(K)]


def _flat(v, idx=None):
    return torch.cat([t.reshape(-1) for i, t in enumerate(v) if idx is None or i in idx])


def test_param_groups():
    assert param_groups(NAMES[2]) == ["layer:1", "module:down_proj", "lora:A"]
    assert param_groups("lm_head.weight") == ["layer:other", "module:other", "lora:other"]


def test_grouped_and_weighted_grams_match_dense():
    vecs = _vectors()
    w = [torch.rand(s, dtype=torch.float64) + 0.1 for s in SHAPES]
    labels = [param_groups(n) for n in NAMES]
    g = gram_matrices(vecs, labels=labels, weights={"adam": w})
    torch.testing.assert_close(g["raw"], gram_matrix(vecs))
    F = torch.stack([_flat(v) for v in vecs])
    W = _flat(w)
    torch.testing.assert_close(g["adam"], (F * W) @ F.T)
    layer0 = torch.stack([_flat(v, {0, 1}) for v in vecs])
    torch.testing.assert_close(g["raw|layer:0"], layer0 @ layer0.T)
    torch.testing.assert_close(g["raw|layer:0"] + g["raw|layer:1"], g["raw"])
    loraA = torch.stack([_flat(v, {0, 2}) for v in vecs])
    torch.testing.assert_close(g["raw|lora:A"], loraA @ loraA.T)


def test_adam_preconditioner_matches_update_scaling():
    p = torch.nn.Parameter(torch.zeros(5))
    opt = torch.optim.AdamW([p], lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
    for _ in range(3):
        p.grad = torch.randn(5)
        opt.step()
    v = opt.state[p]["exp_avg_sq"]
    bias = 1 - 0.95**3
    expected = 1.0 / (torch.sqrt(v / bias) + 1e-8)
    torch.testing.assert_close(adam_preconditioner(opt, [p])[0], expected)
    torch.testing.assert_close(adam_preconditioner(opt, [p], power=2.0)[0], expected**2)
    q = torch.nn.Parameter(torch.zeros(2))  # no state yet
    assert adam_preconditioner(opt, [q])[0] is None


def test_dump_writes_deterministic_subsample(tmp_path):
    vecs = [[t.float() for t in v] for v in _vectors()]
    out = dump_slots(str(tmp_path), "b0", vecs, NAMES, frac=0.5, seed=3, extra={"adam": [torch.ones(s) for s in SHAPES]})
    arr = np.load(tmp_path / "b0.rank0.npy")
    meta = json.loads((tmp_path / "index.rank0.json").read_text())
    assert arr.shape == (K, out["n_coords"]) == (K, sum(p["count"] for p in meta["params"]))
    idx0 = coordinate_subsample(NAMES[0], 35, 0.5, 3, 0)
    np.testing.assert_allclose(arr[1, : len(idx0)], vecs[1][0].reshape(-1)[idx0].numpy())
    assert np.all(np.load(tmp_path / "b0.adam.rank0.npy") == 1.0)
    # same coordinates on a second call (another batch)
    dump_slots(str(tmp_path), "b1", vecs[:1], NAMES, frac=0.5, seed=3)
    np.testing.assert_array_equal(np.load(tmp_path / "b1.rank0.npy")[0], arr[0])


def _worker(rank, world, port, q):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    mesh = init_device_mesh("cpu", (world,))
    vecs = _vectors()
    w = [torch.rand(s, generator=torch.Generator().manual_seed(9), dtype=torch.float64) for s in SHAPES]
    sh = [[distribute_tensor(t, mesh, [Shard(0)]) for t in v] for v in vecs]
    wsh = [distribute_tensor(t, mesh, [Shard(0)]) for t in w]
    g = gram_matrices(sh, labels=[param_groups(n) for n in NAMES], weights={"adam": wsh})
    q.put((rank, g["adam"].numpy(), g["raw|layer:1"].numpy()))
    dist.destroy_process_group()


def test_grouped_weighted_gram_dtensor():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    procs = [ctx.Process(target=_worker, args=(r, 2, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    res = [q.get(timeout=120) for _ in procs]
    for p in procs:
        p.join(timeout=60)
    vecs = _vectors()
    w = [torch.rand(s, generator=torch.Generator().manual_seed(9), dtype=torch.float64) for s in SHAPES]
    F = torch.stack([_flat(v) for v in vecs])
    L1 = torch.stack([_flat(v, {2}) for v in vecs])
    for _, adam, layer1 in res:
        torch.testing.assert_close(torch.from_numpy(adam), (F * _flat(w)) @ F.T)
        torch.testing.assert_close(torch.from_numpy(layer1), L1 @ L1.T)


def test_worker_param_snapshot_and_delta():
    from types import SimpleNamespace

    from skyrl.backends.skyrl_train.workers.worker import PolicyWorkerBase

    model = torch.nn.Linear(3, 2)
    w = SimpleNamespace(model=model, optimizer=None)
    PolicyWorkerBase.grad_stats(w, op="save_params", slot="t0")
    with torch.no_grad():
        model.weight.add_(0.5)
    PolicyWorkerBase.grad_stats(w, op="param_delta", slot="d", slots=["t0"])
    d = w._grad_slots["d"]
    torch.testing.assert_close(d[0], torch.full((2, 3), 0.5))
    torch.testing.assert_close(d[1], torch.zeros(2))
    g = PolicyWorkerBase.grad_stats(w, op="gram", slots=["d"])["gram"]
    assert abs(g[0][0] - 6 * 0.25) < 1e-9


def test_worker_param_axpy_moves_toward_snapshot():
    from types import SimpleNamespace

    from skyrl.backends.skyrl_train.workers.worker import PolicyWorkerBase

    model = torch.nn.Linear(3, 2)
    w = SimpleNamespace(model=model, optimizer=None)
    target = [p.detach().clone() + 1.0 for p in model.parameters()]
    PolicyWorkerBase.grad_stats(w, op="save_params", slot="here")
    with torch.no_grad():  # pretend we loaded the target state
        for p, t in zip(model.parameters(), target):
            p.copy_(t)
    PolicyWorkerBase.grad_stats(w, op="param_delta", slot="to_target", slots=["here"])
    with torch.no_grad():  # back to the start
        for p, h in zip(model.parameters(), w._grad_slots["here"]):
            p.copy_(h)
    PolicyWorkerBase.grad_stats(w, op="param_axpy", slots=["to_target"], scale=0.25)
    for p, h, t in zip(model.parameters(), w._grad_slots["here"], target):
        torch.testing.assert_close(p.detach(), h + 0.25 * (t - h))


def test_worker_drop_keeps_other_slots():
    from types import SimpleNamespace

    from skyrl.backends.skyrl_train.workers.worker import PolicyWorkerBase

    w = SimpleNamespace(model=torch.nn.Linear(3, 2), optimizer=None)
    for s in ("a", "b", "c"):
        PolicyWorkerBase.grad_stats(w, op="save_params", slot=s)
    PolicyWorkerBase.grad_stats(w, op="drop", slots=["a", "c"])
    assert sorted(w._grad_slots) == ["b"]


def test_worker_state_mem_roundtrip_and_set_grad():
    from types import SimpleNamespace

    from skyrl.backends.skyrl_train.workers.worker import PolicyWorkerBase

    torch.manual_seed(0)
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.Adam(model.parameters(), lr=0.1)
    w = SimpleNamespace(model=model, optimizer=opt)
    model(torch.randn(4, 3)).sum().backward()
    opt.step()
    PolicyWorkerBase.grad_stats(w, op="save_state_mem", slot="s")
    p0 = [p.detach().clone() for p in model.parameters()]
    m0 = [opt.state[p]["exp_avg"].clone() for p in model.parameters()]
    # store two gradients as slots, step on 2*a - b, then restore
    for k, x in (("a", torch.randn(4, 3)), ("b", torch.randn(4, 3))):
        model(x).pow(2).sum().backward()
        PolicyWorkerBase.grad_stats(w, op="save", slot=k)
    ga, gb = w._grad_slots["a"], w._grad_slots["b"]
    PolicyWorkerBase.grad_stats(w, op="set_grad", slots=["a", "b"], coeffs=[2.0, -1.0])
    for p, a, b in zip(model.parameters(), ga, gb):
        torch.testing.assert_close(p.grad, 2 * a - b)
    opt.step()
    assert any(not torch.equal(p, q) for p, q in zip(model.parameters(), p0))
    PolicyWorkerBase.grad_stats(w, op="load_state_mem", slot="s")
    for p, q, m in zip(model.parameters(), p0, m0):
        torch.testing.assert_close(p.detach(), q)
        torch.testing.assert_close(opt.state[p]["exp_avg"], m)
        assert int(opt.state[p]["step"]) == 1
