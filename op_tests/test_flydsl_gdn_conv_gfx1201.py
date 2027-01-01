# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Exercise packed decode rows, prefill tails and strided convolution pages."""

import argparse
from itertools import accumulate

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

import aiter
from aiter.test_common import benchmark, checkAllclose, run_perftest


def _supported():
    return (
        torch.cuda.is_available()
        and getattr(
            torch.cuda.get_device_properties(torch.cuda.current_device()),
            "gcnArchName",
            "",
        ).split(":")[0]
        == "gfx1201"
    )


pytestmark = pytest.mark.skipif(not _supported(), reason="requires gfx1201")


def _inputs(batch, history=True, rows=2048):
    rng = torch.Generator(device="cuda").manual_seed(1234 + batch)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=rng)

    def meta(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    lengths = [1, 1, 2, 3, 7, 8, 9, 64, 65, 17, 31, 5][: batch - 1]
    lengths.append(rows - sum(lengths))
    chunks = [
        (i, j) for i, length in enumerate(lengths) for j in range((length + 7) // 8)
    ]
    seq, idx = zip(*chunks)
    storage = rand(batch + 2, 96, 6144)
    state = storage[:, :3].transpose(1, 2)
    gates = rand(rows, 32)
    return (
        rand(rows, 8192)[:, :6144],
        rand(6144, 4),
        state,
        meta(list(accumulate(lengths, initial=0))),
        meta(list(range(batch, 0, -1))),
        torch.full((batch,), history, device="cuda", dtype=torch.bool),
        meta(seq),
        meta(idx),
        gates[:, :16],
        gates[:, 16:],
        rand(16).float(),
        rand(16),
        2,
    ), storage


def run_torch(args, storage):
    x, weight, _, cu, ids, history, _, _, a, b, log, bias, d = args
    expected = storage.clone()
    rows = []
    offsets = cu.tolist()
    for i, page in enumerate(ids.tolist()):
        initial = (
            storage[page, :3] if history[i] else torch.zeros_like(storage[page, :3])
        )
        tokens = torch.cat((initial, x[offsets[i] : offsets[i + 1]]))
        expected[page, :3].copy_(tokens[-3:])
        # Preserve BF16 rounding of each product before summing in FP32.
        acc = sum(
            (tokens[j : j + tokens.size(0) - 3] * weight[:, j]).float()
            for j in range(4)
        )
        rows.append(F.silu(acc).bfloat16())
    y = torch.cat(rows)
    q, k, v = y[d:].reshape(-1, 3, 16, 128).unbind(1)

    def normalize(t):
        return (
            t.float() * torch.rsqrt(t.float().square().sum(-1, keepdim=True) + 1e-6)
        ).bfloat16()

    gate = -log.exp() * F.softplus(a[d:].float() + bias.float())
    return (
        y[:d],
        normalize(q),
        normalize(k),
        v,
        gate,
        b[d:].float().sigmoid(),
    ), expected


def _check(op, args, storage):
    ref, state = run_torch(args, storage)
    outputs = op(*args)
    assert outputs is not None
    torch.testing.assert_close(storage, state, atol=0, rtol=0)
    errors = []
    for i, (actual, expected) in enumerate(zip(outputs, ref, strict=True)):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        atol, rtol = (2e-6, 2e-6) if i >= 4 else (0.0001, 0.008)
        errors.append(
            checkAllclose(
                expected.float(), actual.float(), atol=atol, rtol=rtol, printLog=False
            )
        )
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    return max(errors), sum(t.nbytes for t in outputs)


@pytest.mark.parametrize(
    "batch,history",
    [(3, True), (6, False), (10, True), (10, False), (11, True), (12, False)],
)
@pytest.mark.parametrize("rows", [1024, 2048, 2673, 4096, 4097, 5632])
def test_mixed(batch, history, rows):
    from aiter.ops.flydsl.gdn_gfx1201 import gdn_conv_prep

    err, _ = _check(gdn_conv_prep, *_inputs(batch, history, rows))
    assert err == 0


@pytest.mark.parametrize("batch,rows", [(3, 1023), (12, 5633), (13, 4096)])
def test_reject_size(batch, rows):
    from aiter.ops.flydsl.gdn_gfx1201 import gdn_conv_prep

    args, storage = _inputs(batch, rows=rows)
    before = storage.clone()
    assert gdn_conv_prep(*args) is None
    assert torch.equal(storage, before)


@pytest.mark.parametrize("rows", [1024, 2048, 2673, 4096, 4097, 5632])
def test_reject_before_update(rows):
    from aiter.ops.flydsl.gdn_gfx1201 import gdn_conv_prep

    args, storage = _inputs(6, rows=rows)
    before = storage.clone()
    for index, value in (
        (0, args[0][:-1]),
        (8, args[8][:-1]),
        (0, args[0].contiguous()),
        (2, args[2].contiguous()),
        (3, args[3].long()),
        (6, args[6][:-1]),
        (8, args[8].contiguous()),
        (12, 0),
        (12, 6),
    ):
        invalid = list(args)
        invalid[index] = value
        assert gdn_conv_prep(*invalid) is None
    torch.testing.assert_close(storage, before, atol=0, rtol=0)


@benchmark()
def bench_conv(batch):
    from aiter.ops.flydsl.gdn_gfx1201 import gdn_conv_prep

    # With history off, repetitions overwrite the same pages without reading them.
    args, storage = _inputs(batch, False)
    ret = {}
    for name, op in {"FlyDSL": gdn_conv_prep}.items():
        err, output_bytes = _check(op, args, storage)
        _, us = run_perftest(op, *args)
        # Count only convolution FMAs and logical I/O including history writes.
        nbytes = sum(t.nbytes for t in args[:-1]) + output_bytes - 2 * 3 * 6144 * 2
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = 2048 * 6144 * 8 / (us * 1e6)
        ret[f"{name} TB/s"] = nbytes / (us * 1e6)
        ret[f"{name} err"] = err
    return ret


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-b",
        "--batch",
        type=int,
        nargs="+",
        choices=range(3, 11),
        default=list(range(3, 11)),
    )
    args = parser.parse_args()
    if _supported():
        df = pd.DataFrame([bench_conv(b) for b in args.batch])
        aiter.logger.info(
            "GDN convolution and preparation\n%s", df.to_markdown(index=False)
        )


if __name__ == "__main__":
    main()
