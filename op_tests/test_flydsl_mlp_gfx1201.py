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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=list(_CASES), nargs="+", default=list(_CASES))
    args = parser.parse_args()
    if _supported():
        df = pd.DataFrame([bench_mlp(k, m) for k in args.kind for m in _CASES[k]])
        aiter.logger.info("MLP projections\n%s", df.to_string(index=False))


if __name__ == "__main__":
    main()
