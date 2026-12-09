import runpy

import pytest
import torch

import mirage as mi

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_generated_batched_graph(tmp_path, dtype):
    torch.manual_seed(42)
    # Tail tiles, a transposed operand, a broadcast and two output buffers.
    a = torch.randn(2, 17, 35, device="cuda", dtype=dtype)
    b = torch.randn(2, 19, 35, device="cuda", dtype=dtype).transpose(-1, -2)
    if dtype == torch.float32:
        # Make these values exactly representable in TF32. Triton 3.1 ops
        # delegates dot precision to Triton, while PyTorch may use IEEE FP32.
        a = a.half().float()
        b = b.half().float()
    g = mi.new_kernel_graph()
    x, y = [
        g.new_input(tuple(t.shape), t.stride(), mi.convert_torch_type_to_dtype(dtype))
        for t in (a, b)
    ]
    product = g.matmul(x, y)
    reduced = g.reduction(product, 2)
    g.mark_output(product)
    g.mark_output(g.add(product, reduced))

    major, minor = torch.cuda.get_device_capability()
    program = mi.generate_triton_program(g.cygraph, target_cc=10 * major + minor)
    path = tmp_path / "generated.py"
    path.write_text(program["code"])
    assert "triton.ops" not in program["code"]
    execute = runpy.run_path(str(path))["execute_mugraph"]
    outputs = [
        torch.empty(shape, device="cuda", dtype=dtype)
        for shape in program["output_shapes"]
    ]
    execute(a, b, *outputs)
    expected = a @ b
    torch.testing.assert_close(outputs[0], expected)
    torch.testing.assert_close(outputs[1], expected + expected.sum(-1, keepdim=True))


def test_matmul_autotunes_by_shape(monkeypatch):
    from mirage._triton_ops.matmul import _kernel
    from mirage.triton_kernels import matmul

    monkeypatch.setattr(_kernel, "cache", {})
    assert len(_kernel.configs) == 418
    for m, n, k in ((32, 48, 32), (64, 32, 64)):
        a = torch.ones((m, k), device="cuda", dtype=torch.float16)
        b = torch.ones((k, n), device="cuda", dtype=torch.float16)
        torch.testing.assert_close(matmul(a, b), a @ b)
        assert len(_kernel.configs_timings) == 10
        assert _kernel.best_config in _kernel.configs_timings
        timings = _kernel.configs_timings
        matmul(a, b)
        assert _kernel.configs_timings is timings
    assert len(_kernel.cache) == 2


def test_split_k_clears_output_on_replay(monkeypatch):
    from mirage._triton_ops.matmul import _kernel
    from mirage.triton_kernels import matmul

    config = next(c for c in _kernel.configs if c.kwargs["SPLIT_K"] == 4)
    monkeypatch.setattr(_kernel, "configs", [config])
    a = torch.ones((16, 256), device="cuda", dtype=torch.float16)
    b = torch.ones((256, 32), device="cuda", dtype=torch.float16)
    out = torch.empty((16, 32), device="cuda", dtype=torch.float16)
    matmul(a, b, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        matmul(a, b, out)
    for value in (2, 3):
        a.fill_(value)
        graph.replay()
        torch.testing.assert_close(out, a @ b, atol=0, rtol=0)


@pytest.mark.parametrize("rows", [4, 16])
def test_custom_rmsnorm(tmp_path, rows):
    # One row per block exercises a masked load. A full 16x32 tile uses no mask.
    x = torch.randn((rows, 32), device="cuda", dtype=torch.float16)
    grid = (rows, 1, 1) if rows < 16 else (1, 1, 1)
    mapping = (0, -1, -1)
    g = mi.new_kernel_graph()
    inp = g.new_input(tuple(x.shape))
    tb = mi.new_threadblock_graph(grid, (128, 1, 1), 1, 32)
    tile = tb.new_input(inp, input_map=mapping, forloop_dim=-1)
    tb.new_output(tb.forloop_accum(tb.rms_norm(tile)), output_map=mapping)
    g.mark_output(g.customized([inp], tb)[0])
    major, minor = torch.cuda.get_device_capability()
    program = mi.generate_triton_program(g.cygraph, target_cc=10 * major + minor)
    path = tmp_path / "rms.py"
    path.write_text(program["code"])
    out = torch.empty_like(x)
    runpy.run_path(str(path))["execute_mugraph"](x, out)
    expected = x.float() * x.float().square().mean(-1, keepdim=True).rsqrt()
    torch.testing.assert_close(out, expected.half())


def test_superoptimize_triton(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    g = mi.new_kernel_graph()
    a = g.new_input((16, 16))
    b = g.new_input((16, 16))
    g.mark_output(g.matmul(a, b))
    best = g.superoptimize(
        backend="triton",
        imaps=[(-1, -1, -1)],
        omaps=[(-1, -1, -1)],
        griddims=[(1, 1, 1)],
        fmaps=[-1],
        franges=[1],
        warmup_iters=1,
        profile_iters=2,
        use_graph_dataset=False,
        use_cached_graphs=False,
    )
    assert best.backend == "triton"
    for _ in range(2):
        x, y = torch.randn((2, 16, 16), dtype=torch.float16, device="cuda")
        torch.testing.assert_close(best(inputs=[x, y])[0], x @ y)


def load_generated_graph(graph, path):
    major, minor = torch.cuda.get_device_capability()
    program = mi.generate_triton_program(graph.cygraph, target_cc=10 * major + minor)
    path.write_text(program["code"])
    module = runpy.run_path(str(path))
    graph.run = module["execute_mugraph"]
    graph._cached_results = {"allocate_outputs": module["allocate_outputs"]}
    graph.backend = "triton"
    return graph


def test_output_layout_and_aliases(tmp_path):
    graph = mi.new_kernel_graph()
    x = torch.randn(3, 8, device="cuda", dtype=torch.float16).T
    y = torch.randn(4, 8, device="cuda", dtype=torch.float32)
    a = graph.new_input(tuple(x.shape), x.stride(), mi.float16)
    b = graph.new_input(tuple(y.shape), y.stride(), mi.float32)
    intermediate = graph.square(a)
    block = mi.new_threadblock_graph((1, 1, 1), (128, 1, 1), 1, 1)
    mapping = (-1, -1, -1)
    tile = block.new_input(intermediate, input_map=mapping, forloop_dim=-1)
    block.new_output(block.forloop_accum(tile), output_map=mapping)
    result = graph.customized([intermediate], block)[0]
    graph.mark_output(result, strides=(1, x.shape[0]))
    graph.mark_output(result)
    graph.mark_output(b)
    graph.mark_output(a)
    outputs = load_generated_graph(graph, tmp_path / "layout.py")(inputs=[x, y])
    for actual, expected in zip(outputs, (x.square(), x.square(), y, x), strict=True):
        torch.testing.assert_close(actual, expected)
    assert outputs[0].stride() == x.stride()
    assert outputs[1].is_contiguous()
    assert outputs[0].data_ptr() != outputs[1].data_ptr()


@pytest.mark.parametrize("width,groups", [(32, 8), (30, 6)])
def test_grouped_threadblock_reduction(tmp_path, width, groups):
    graph = mi.new_kernel_graph()
    x = torch.arange(2 * width, device="cuda", dtype=torch.float32).reshape(2, width)
    a = graph.new_input(tuple(x.shape), x.stride(), mi.float32)
    block = mi.new_threadblock_graph((1, 1, 1), (128, 1, 1), 1, groups)
    mapping = (-1, -1, -1)
    tile = block.new_input(a, input_map=mapping, forloop_dim=-1)
    sums = block.forloop_accum(tile, "sum_todimx")
    block.new_output(block.mul_scalar(sums, 0.25), output_map=mapping)
    graph.mark_output(graph.customized([a], block)[0])
    (out,) = load_generated_graph(graph, tmp_path / "grouped.py")(inputs=[x])
    torch.testing.assert_close(out, 0.25 * x.reshape(2, -1, groups).sum(1))


def test_small_threadblock_dot_with_padded_exp(tmp_path):
    graph = mi.new_kernel_graph()
    a = graph.new_input((2, 3))
    b = graph.new_input((3, 5))
    block = mi.new_threadblock_graph((1, 1, 1), (128, 1, 1), 1, 1)
    mapping = (-1, -1, -1)
    left, right = [
        block.new_input(t, input_map=mapping, forloop_dim=-1) for t in (a, b)
    ]
    product = block.matmul(block.exp(left), block.exp(right))
    block.new_output(block.forloop_accum(product), output_map=mapping)
    graph.mark_output(graph.customized([a, b], block)[0])
    inputs = [torch.zeros(t.shape, device="cuda", dtype=torch.float16) for t in (a, b)]
    (out,) = load_generated_graph(graph, tmp_path / "dot.py")(inputs=inputs)
    torch.testing.assert_close(out, torch.full_like(out, 3), atol=0, rtol=0)


def test_threadblock_dot_matches_original_precision(tmp_path):
    import triton
    import triton.language as tl

    @triton.jit
    def original(a, b, out):
        lanes = tl.arange(0, 16)
        offsets = lanes[:, None] * 16 + lanes[None, :]
        lhs = tl.load(a + offsets).to(tl.float32)
        rhs = tl.load(b + offsets).to(tl.float32)
        tl.store(out + offsets, tl.dot(lhs, rhs))

    graph = mi.new_kernel_graph()
    a, b = [graph.new_input((16, 16), dtype=mi.float32) for _ in range(2)]
    block = mi.new_threadblock_graph((1, 1, 1), (128, 1, 1), 1, 1)
    mapping = (-1, -1, -1)
    x, y = [block.new_input(t, input_map=mapping, forloop_dim=-1) for t in (a, b)]
    block.new_output(block.forloop_accum(block.matmul(x, y)), output_map=mapping)
    graph.mark_output(graph.customized([a, b], block)[0])
    generator = torch.Generator(device="cuda").manual_seed(1234)
    inputs = torch.randn(
        2, 16, 16, device="cuda", dtype=torch.float32, generator=generator
    )
    expected = torch.empty_like(inputs[0])
    original[(1,)](*inputs, expected)
    (out,) = load_generated_graph(graph, tmp_path / "precision.py")(inputs=list(inputs))
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def test_strided_kernel_graph_reductions(tmp_path):
    x = torch.randn(3, 1029, 2, device="cuda", dtype=torch.float32).transpose(0, 2)
    graph = mi.new_kernel_graph()
    a = graph.new_input(tuple(x.shape), x.stride(), mi.float32)
    for axis in range(x.ndim):
        graph.mark_output(graph.reduction(a, axis))
    outputs = load_generated_graph(graph, tmp_path / "reduce.py")(inputs=[x])
    for axis, out in enumerate(outputs):
        torch.testing.assert_close(out, x.sum(axis, keepdim=True), atol=3e-5, rtol=1e-5)
