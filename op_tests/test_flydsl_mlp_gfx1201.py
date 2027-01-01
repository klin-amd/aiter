# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Test packed BF16 MLP layers, partial tiles and the gfx1201 row limits."""

import argparse
from functools import partial

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest


def _supported():
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    # On mixed APU/dGPU hosts native detection may return the first physical
    # adapter even when HIP_VISIBLE_DEVICES selects a different GPU.
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = getattr(props, "gcnArchName", None)
    return (arch.split(":")[0] if arch else get_gfx_runtime()) == "gfx1201"


pytestmark = pytest.mark.skipif(not _supported(), reason="requires gfx1201")
_CASES = {
    "text": (551, 643, 1024, 2047, 2048, 2049, 2688, 4095, 4096, 4097, 5631, 5632),
    "vision": (256, 257, 2048, 2049, 8160, 29759, 29760),
}


def _case(kind, rows):
    from aiter.ops.flydsl.mlp_gfx1201 import gelu_table, pack_mlp_weight

    gate = kind == "text"
    n, k = (12288, 2048) if gate else (4096, 1024)
    rng = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=rng)

    x = rand(rows, k)
    weight = rand(n, k) * (k**-0.5)
    bias = None if gate else rand(n)
    table = None if gate else gelu_table(x.device)
    ref = F.linear(x, weight, bias)
    if gate:
        g, u = ref.float().chunk(2, dim=-1)
        ref = (F.silu(g) * u).bfloat16()
    else:
        ref = F.gelu(ref)
    return (x, pack_mlp_weight(weight), bias, table), ref


def _check(fn, args, ref):
    guard = ref.new_full((len(ref) + 1, ref.shape[1]), float("nan"))
    out = guard[:-1]
    assert fn(*args, out=out) is out
    assert torch.isnan(guard[-1]).all()
    assert torch.isfinite(out).all()
    rel = (out.float() - ref.float()).norm() / ref.float().norm()
    assert rel < 0.001, rel
    return out


@pytest.mark.parametrize("kind,rows", [(k, m) for k, ms in _CASES.items() for m in ms])
def test_mlp_projection(kind, rows):
    from aiter.ops.flydsl.mlp_gfx1201 import mlp_projection

    args, ref = _case(kind, rows)
    out = _check(mlp_projection, args, ref)
    assert torch.equal(mlp_projection(*args), out)


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 2, 1),
        (65, 510, 65),
        (577, 12160, 2048),
        (1025, 1058, 130),
        (1244, 12288, 2056),
        (2048, 18432, 2560),
    ],
)
def test_gate_up_dimensions(m, n, k):
    from aiter.ops.flydsl.mlp_gfx1201 import mlp_projection, pack_projection_weight

    rng = torch.Generator(device="cuda").manual_seed(123)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=rng)
    w = torch.randn(n, k, device=x.device, dtype=x.dtype, generator=rng) * k**-0.5
    g, u = (x.float() @ w.float().T).bfloat16().float().chunk(2, -1)
    ref = (F.silu(g) * u).bfloat16()
    packed = pack_projection_weight(w, gate=True)
    y = _check(mlp_projection, (x, packed), ref)
    assert checkAllclose(ref.float(), y.float(), rtol=0.02, atol=0.002) <= 0.001
    assert torch.equal(y, mlp_projection(x, packed, block_n=256))
    assert mlp_projection(x, packed, block_n=128) is None
    assert mlp_projection(x, packed._replace(k=k + 1)) is None
    with pytest.raises(ValueError):
        pack_projection_weight(w[:-1], gate=True)


@pytest.mark.parametrize(
    "m,n,k", [(1, 1, 1), (257, 257, 129), (1025, 4104, 1024), (2049, 3072, 768)]
)
def test_gelu_dimensions(m, n, k):
    from aiter.ops.flydsl.mlp_gfx1201 import (
        gelu_table,
        mlp_projection,
        pack_projection_weight,
    )

    rng = torch.Generator(device="cuda").manual_seed(123)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=rng)
    w = torch.randn(n, k, device=x.device, dtype=x.dtype, generator=rng) * k**-0.5
    b = torch.randn(n, device=x.device, dtype=x.dtype, generator=rng)
    table = gelu_table(x.device)
    packed = pack_projection_weight(w, gate=False)
    ref = F.gelu((x.float() @ w.float().T + b.float()).bfloat16())
    y = _check(mlp_projection, (x, packed, b, table), ref)
    assert checkAllclose(ref.float(), y.float(), rtol=0.02, atol=0.002) <= 0.001
    assert torch.equal(
        y, mlp_projection(x, packed, b, table, block_n=256 if m <= 2048 else 128)
    )
    assert mlp_projection(x, packed, b, table, block_n=512) is None


def test_gate_and_vision_same_shape():
    from aiter.ops.flydsl.mlp_gfx1201 import (
        gelu_table,
        mlp_projection,
        pack_mlp_weight,
        pack_projection_weight,
    )

    rng = torch.Generator(device="cuda").manual_seed(123)
    x = torch.randn(768, 1024, device="cuda", dtype=torch.bfloat16, generator=rng)
    w = torch.randn(4096, 1024, device=x.device, dtype=x.dtype, generator=rng) / 32
    bias = torch.randn(4096, device=x.device, dtype=x.dtype, generator=rng)
    table = gelu_table(x.device)
    vision, gate = pack_mlp_weight(w), pack_projection_weight(w, gate=True)
    assert mlp_projection(x, gate, bias, table) is None
    assert mlp_projection(x, vision) is None
    g, u = F.linear(x, w).float().chunk(2, -1)
    ref = (F.silu(g) * u).bfloat16()
    _check(mlp_projection, (x, vision, bias, table), F.gelu(F.linear(x, w, bias)))
    _check(mlp_projection, (x, gate), ref)
    _check(mlp_projection, (x, vision, bias, table), F.gelu(F.linear(x, w, bias)))


@pytest.mark.parametrize("kind", _CASES)
def test_mlp_projection_fallback(kind):
    from aiter.ops.flydsl.mlp_gfx1201 import mlp_projection, pack_mlp_weight

    (x, w, b, t), ref = _case(kind, _CASES[kind][0])
    assert mlp_projection(x[:-1], w, b, t) is None
    assert (
        mlp_projection(x.new_empty((_CASES[kind][-1] + 1, x.shape[1])), w, b, t) is None
    )
    assert mlp_projection(x, w[:-1], b, t) is None
    assert mlp_projection(x.half(), w, b, t) is None
    assert (
        mlp_projection(x, w, b, t, out=w.view(-1)[: ref.numel()].view_as(ref)) is None
    )
    assert (
        mlp_projection(x, w, b, t, out=ref.new_empty(ref.numel() + 1)[1:].view_as(ref))
        is None
    )
    with pytest.raises(ValueError):
        pack_mlp_weight(x)
    if t is not None:
        assert mlp_projection(x, w, b, None) is None
        assert mlp_projection(x, w, None, t) is None


@benchmark()
def bench_mlp(kind, rows):
    from aiter.ops.flydsl.mlp_gfx1201 import mlp_projection

    args, ref = _case(kind, rows)
    x, w, b, _ = args
    ret = {}
    for name, fn in {"FlyDSL": mlp_projection}.items():
        out = _check(fn, args, ref)
        err = checkAllclose(ref.float(), out.float(), rtol=0.01, atol=0.01, msg=name)
        assert err < 0.01
        _, us = run_perftest(partial(fn, *args, out=out))
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = 2 * rows * w.numel() / (us * 1e6)
        ret[f"{name} TB/s"] = (
            x.nbytes + w.nbytes + out.nbytes + (0 if b is None else b.nbytes)
        ) / (us * 1e6)
        ret[f"{name} err"] = err
    return ret


_FC2_CASES = {
    "text": (551, 643, 1024, 2047, 2048, 2049, 2688, 4095, 4096, 4097, 5631, 5632),
    "vision": (
        256,
        257,
        2048,
        2049,
        4608,
        5376,
        8160,
        8192,
        8193,
        11904,
        16384,
        22528,
        22529,
        29759,
        29760,
    ),
}


def _fc2_case(kind, rows):
    from aiter.ops.flydsl.fc2_gfx1201 import pack_fc2_weight

    text = kind == "text"
    n, k = (2048, 6144) if text else (1024, 4096)
    rng = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=rng)

    x, weight = rand(rows, k), rand(n, k) * (k**-0.5)
    residual = rand(rows, n)
    bias = None if text else rand(n)
    ref = x.float() @ weight.float().T
    if bias is not None:
        ref += bias.float()
    ref += residual.float()
    return (x, pack_fc2_weight(weight), residual, bias), ref


def _check_fc2(fn, args, ref):
    out = fn(*args)
    assert out is not None and out.dtype == torch.bfloat16
    assert out.shape == ref.shape and torch.isfinite(out).all()
    error = checkAllclose(
        ref, out.float(), rtol=0.005, atol=0.0005, tol_err_ratio=0, msg="FC2"
    )
    assert error == 0
    rel = (out.float() - ref).norm() / ref.norm()
    assert rel < 0.005
    return out, rel.item()


@pytest.mark.parametrize(
    "kind,rows", [(k, m) for k, ms in _FC2_CASES.items() for m in ms]
)
def test_fc2_residual(kind, rows):
    from aiter.ops.flydsl.fc2_gfx1201 import fc2_residual

    args, ref = _fc2_case(kind, rows)
    residual = args[2].clone()
    out, _ = _check_fc2(fc2_residual, args, ref)
    assert torch.equal(args[2], residual)
    assert torch.equal(fc2_residual(*args), out)


@pytest.mark.parametrize("kind", _CASES)
def test_fc2_fallback(kind, monkeypatch):
    from aiter.ops.flydsl import fc2_gfx1201 as fc2

    (x, w, r, b), _ = _fc2_case(kind, _CASES[kind][0])
    fn = fc2.fc2_residual
    assert fn(x[:-1], w, r[:-1], b) is None
    rows = _FC2_CASES[kind][-1] + 1
    assert fn(x.new_empty(rows, x.size(1)), w, r.new_empty(rows, r.size(1)), b) is None
    assert fn(x, w[:-1], r, b) is None
    assert fn(x, w, r[:-1], b) is None
    assert fn(x, w, r.half(), b) is None
    assert fn(x, w, r, r[0] if b is None else None) is None
    assert fn(x, w, r.T.contiguous().T, b) is None
    assert fn(x, w, r.new_empty(r.numel() + 1)[1:].view_as(r), b) is None
    with pytest.raises(ValueError):
        fc2.pack_fc2_weight(x)
    monkeypatch.setattr(fc2, "get_gfx_runtime", lambda: "gfx1151")
    assert fn(x, w, r, b) is None


@pytest.mark.parametrize("lo,hi", [(4481, 4704), (5185, 5376), (8193, 22528)])
def test_fc2_vision_ranges(lo, hi):
    from aiter.ops.flydsl.fc2_gfx1201 import _waves_for_rows

    assert [_waves_for_rows(m, True) for m in (lo - 1, lo, hi, hi + 1)] == [4, 8, 8, 4]


@pytest.mark.parametrize(
    "kind,rows",
    [
        ("text", 551),
        ("text", 2048),
        ("text", 4096),
        ("text", 5632),
        ("vision", 257),
        ("vision", 4608),
        ("vision", 12288),
    ],
)
def test_fc2_side_stream_graph(kind, rows):
    from aiter.ops.flydsl.fc2_gfx1201 import fc2_residual

    args, ref = _fc2_case(kind, rows)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        expected, _ = _check_fc2(fc2_residual, args, ref)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            out = fc2_residual(*args)
        out.fill_(float("nan"))
        graph.replay()
    torch.cuda.current_stream().wait_stream(side)
    assert torch.equal(out, expected)


@benchmark()
def bench_fc2(kind, rows):
    from aiter.ops.flydsl.fc2_gfx1201 import fc2_residual

    args, ref = _fc2_case(kind, rows)
    ret = {}
    for name, fn in {"FlyDSL": fc2_residual}.items():
        out, rel = _check_fc2(fn, args, ref)
        _, us = run_perftest(partial(fn, *args))
        nbytes = out.nbytes + sum(t.nbytes for t in args if t is not None)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = 2 * rows * args[1].numel() / (us * 1e6)
        ret[f"{name} TB/s"] = nbytes / (us * 1e6)
        ret[f"{name} rel L2"] = rel
    return ret


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=list(_CASES), nargs="+", default=list(_CASES))
    args = parser.parse_args()
    if _supported():
        df = pd.DataFrame([bench_mlp(k, m) for k in args.kind for m in _CASES[k]])
        aiter.logger.info("MLP projections\n%s", df.to_string(index=False))
        fc2 = pd.DataFrame([bench_fc2(k, m) for k in args.kind for m in _FC2_CASES[k]])
        try:
            summary = fc2.to_markdown(index=False)
        except ImportError:  # pandas uses the optional tabulate package.
            summary = fc2.to_string(index=False)
        aiter.logger.info("FC2 with residual\n%s", summary)


if __name__ == "__main__":
    main()
