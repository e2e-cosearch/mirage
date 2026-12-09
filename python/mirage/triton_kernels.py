"""Triton kernels called by generated Mirage kernel-graph launchers."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._triton_ops.matmul import matmul as _ops_matmul


@triton.jit
def _offset(index, shape: tl.constexpr, strides: tl.constexpr):
    """Map a flat logical index to an offset in a strided tensor."""
    offset = tl.full(index.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        offset += (index % shape[axis]).to(tl.int64) * strides[axis]
        index = index // shape[axis]
    return offset


def matmul(a, b, out=None):
    result = _ops_matmul(a, b)
    if out is None:
        return result
    # Previously generated launchers pass an explicit destination.
    out.copy_(result)


@triton.jit
def _axis_indices(lanes, axis: tl.constexpr, rank: tl.constexpr):
    for dim in tl.static_range(rank):
        if dim != axis:
            lanes = tl.expand_dims(lanes, dim)
    return lanes


@triton.jit
def _resize_axis(x, axis: tl.constexpr, extent: tl.constexpr, valid: tl.constexpr):
    if x.shape[axis] == extent and valid == extent:
        return x
    else:
        before: tl.constexpr = x.shape[:axis]
        after: tl.constexpr = x.shape[axis + 1 :]
        size: tl.constexpr = x.shape[axis]
        if extent > size:
            repeated = tl.broadcast_to(
                tl.expand_dims(x, axis), before + (extent // size, size) + after
            )
            x = tl.reshape(repeated, before + (extent,) + after)
        elif extent < size:
            pieces = tl.reshape(x, before + (size // extent, extent) + after)
            piece_id = _axis_indices(
                tl.arange(0, size // extent), axis, len(pieces.shape)
            )
            x = tl.sum(tl.where(piece_id == 0, pieces, 0.0), axis)
        lanes = _axis_indices(tl.arange(0, extent), axis, len(x.shape))
        return tl.where(lanes < valid, x, 0.0)


@triton.jit
def threadblock_dot(a, b, m: tl.constexpr, n: tl.constexpr, k: tl.constexpr):
    # Keep the original Mirage FP32 casts and Triton's default dot precision.
    # Only tl.dot needs a minimum tile extent. Its consumers use logical tiles.
    row: tl.constexpr = len(a.shape) - 2
    col: tl.constexpr = row + 1
    rows: tl.constexpr = a.shape[row]
    cols: tl.constexpr = b.shape[col]
    inner: tl.constexpr = max(16, a.shape[col])
    a = _resize_axis(a.to(tl.float32), row, max(16, rows), m)
    a = _resize_axis(a, col, inner, k)
    b = _resize_axis(b.to(tl.float32), row, inner, k)
    b = _resize_axis(b, col, max(16, cols), n)
    value = tl.dot(a, b)
    value = _resize_axis(value, row, rows, m)
    return _resize_axis(value, col, cols, n)


@triton.jit
def grouped_sum(x, axis: tl.constexpr, count: tl.constexpr, groups: tl.constexpr):
    # Mirage sums input positions g, g + groups, ... into output position g.
    width: tl.constexpr = triton.next_power_of_2(groups)
    rounds: tl.constexpr = triton.next_power_of_2(count // groups)
    if width == groups:
        shape: tl.constexpr = x.shape[:axis] + (rounds, width) + x.shape[axis + 1 :]
        return tl.sum(tl.reshape(x, shape), axis)
    else:
        src = _axis_indices(tl.arange(0, x.shape[axis]), axis, len(x.shape))
        dst = _axis_indices(tl.arange(0, width), axis, len(x.shape))
        shape: tl.constexpr = x.shape[:axis] + (width,) + x.shape[axis + 1 :]
        out = tl.full(shape, 0, tl.float32)
        for group in range(groups):
            part = tl.sum(
                tl.where((src < count) & (src % groups == group), x, 0.0),
                axis,
                keep_dims=True,
            )
            out = tl.where(dst == group, part, out)
        return out


@triton.jit
def _pointwise(
    x,
    y,
    out,
    size,
    shape: tl.constexpr,
    sx: tl.constexpr,
    sy: tl.constexpr,
    so: tl.constexpr,
    op: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + _offset(idx, shape, sx), idx < size, other=0).to(tl.float32)
    if op >= 1200:
        b = tl.load(y + _offset(idx, shape, sy), idx < size, other=0).to(tl.float32)
    if op == 1100:
        value = tl.exp(a)
    elif op == 1101:
        value = a * a
    elif op == 1102:
        value = tl.sqrt(a)
    elif op == 1104:
        value = a * tl.sigmoid(a)
    elif op == 1150:
        value = tl.maximum(a, 0)
    elif op == 1200:
        value = a + b
    elif op == 1201:
        value = a * b
    elif op == 1202:
        value = a / b
    elif op == 1203:
        value = libdevice.pow(a, b)
    else:
        tl.static_assert(False, "Unsupported Mirage pointwise operation")
    tl.store(out + _offset(idx, shape, so), value, idx < size)


def pointwise(op, out, x, y=None):
    # expand() gives broadcast dimensions a zero stride without copying.
    x = x.expand(out.shape)
    y = x if y is None else y.expand(out.shape)
    block = 128  # Width of Mirage's original elementwise kernels.
    _pointwise[(triton.cdiv(out.numel(), block),)](
        x,
        y,
        out,
        out.numel(),
        tuple(out.shape),
        x.stride(),
        y.stride(),
        out.stride(),
        op,
        block,
    )


@triton.jit
def _reduce_sum(
    x,
    out,
    shape: tl.constexpr,
    sx: tl.constexpr,
    so: tl.constexpr,
    step: tl.constexpr,
    count: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0)
    x += _offset(idx, shape, sx)
    lanes = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for block in range(tl.cdiv(count, BLOCK)):
        k = block * BLOCK + lanes
        acc += tl.load(x + k.to(tl.int64) * step, k < count, other=0).to(tl.float32)
    tl.store(out + _offset(idx, shape, so), tl.sum(acc, axis=0))


def reduce_sum(x, out, axis):
    count = x.shape[axis] // out.shape[axis]
    step = out.shape[axis] * x.stride(axis)
    _reduce_sum[(out.numel(),)](
        x,
        out,
        tuple(out.shape),
        x.stride(),
        out.stride(),
        step,
        count,
        min(1024, triton.next_power_of_2(count)),
    )
