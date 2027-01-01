# SPDX-License-Identifier: MIT
# Copyright (C) 2027, Advanced Micro Devices, Inc. All rights reserved.

"""Packed gfx1201 GDN triangular solve and WY reconstruction."""

from functools import partial
from itertools import pairwise

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest


def _supported():
    return torch.cuda.is_available() and get_gfx_runtime() == "gfx1201"


pytestmark = pytest.mark.skipif(not _supported(), reason="requires gfx1201")
_ROWS = (2048, 4096, 4097, 5632, 5633)


def _case(rows):
    from aiter.ops.flydsl.gdn_gfx1201 import gdn_prefix_kkt

    rng = torch.Generator(device="cuda").manual_seed(rows)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, device="cuda")

    k = F.normalize(rand(1, rows, 16, 128), dim=-1).bfloat16()
    v = rand(*k.shape).bfloat16()
    g = -0.05 * rand(1, rows, 16).sigmoid()
    beta = rand(*g.shape).sigmoid()
    lengths = (65, rows - 65)
    cu = torch.tensor([0, 65, rows], device="cuda", dtype=torch.int32)
    ci = torch.tensor(
        [(s, j) for s, n in enumerate(lengths) for j in range((n + 63) // 64)],
        device="cuda",
        dtype=torch.int32,
    )
    prefix, a = gdn_prefix_kkt(k, g, beta, cu, ci)
    return a, k, v, prefix, beta, cu, ci


def _reference(args):
    # Each 64-row chunk is an independent unit lower triangular system.
    a, k, v, prefix, beta, cu, _ = args
    rhs = torch.cat((k.float() * prefix.exp().unsqueeze(-1), v.float()), -1)
    rhs = rhs * beta.unsqueeze(-1)
    outputs = []
    offsets = cu.tolist()
    for start, end in pairwise(offsets):

        def chunks(x, start=start, end=end):
            padded = F.pad(x[0, start:end], (0, 0, 0, 0, 0, (start - end) % 64))
            return padded.view(-1, 64, 16, x.size(-1)).transpose(1, 2)

        y = torch.linalg.solve_triangular(
            chunks(a), chunks(rhs), upper=False, unitriangular=True
        )
        outputs.append(y.transpose(1, 2).reshape(-1, 16, 256)[: end - start])
    return torch.cat(outputs).unsqueeze(0).chunk(2, dim=-1)


def _check(fn, args):
    ref = _reference(args)
    out = fn(*args)
    assert out is not None
    errors = []
    for expected, actual in zip(ref, out, strict=True):
        assert actual.shape == expected.shape and actual.dtype == torch.bfloat16
        err = checkAllclose(
            expected, actual.float(), atol=0.01, rtol=0.02, printLog=False
        )
        assert err < 0.005
        assert (actual.float() - expected).norm() < 0.008 * expected.norm()
        errors.append(err)
    return out, max(errors)


@pytest.mark.parametrize("rows", _ROWS)
def test_wy(rows, monkeypatch):
    from aiter.ops.flydsl import gdn_gfx1201 as gdn

    args = _case(rows)
    build = gdn._build_wy
    routes = []

    def record(device, long_step=False):
        routes.append(long_step)
        return build(device, long_step)

    monkeypatch.setattr(gdn, "_build_wy", record)
    expected, _ = _check(gdn.gdn_solve_wy, args)
    assert routes == [4096 < rows <= 5632]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = gdn.gdn_solve_wy(*args)
    for t in result:
        t.fill_(float("nan"))
    graph.replay()
    assert all(torch.equal(x, y) for x, y in zip(expected, result, strict=True))


@benchmark()
def bench_wy(rows):
    from aiter.ops.flydsl.gdn_gfx1201 import gdn_solve_wy

    args = _case(rows)
    ret = {}
    for name, fn in {"FlyDSL": gdn_solve_wy}.items():
        out, err = _check(fn, args)
        _, us = run_perftest(partial(fn, *args))
        # Effective FLOPs for two unit triangular solves with 128 RHS per head.
        ops = sum(
            n * (n - 1)
            for length in (65, rows - 65)
            for i in range(0, length, 64)
            for n in [min(64, length - i)]
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = ops * 16 * 256 / (us * 1e6)
        ret[f"{name} TB/s"] = sum(t.nbytes for t in (*args, *out)) / (us * 1e6)
        ret[f"{name} err"] = err
    return ret


if __name__ == "__main__" and _supported():
    table = pd.DataFrame([bench_wy(m) for m in _ROWS])
    aiter.logger.info("Packed WY\n%s", table.to_markdown(index=False))
