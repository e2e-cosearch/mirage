"""Exercise the ordinary Mirage CUDA backend on an SM120 GPU.

Run from the repository root with:
    python -m unittest discover -s tests/python -p test_sm120_cuda.py -v
"""

import subprocess
import sys
import tempfile
import textwrap
import unittest

import mirage as mi
import torch


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (12, 0),
    "requires an SM120 GPU",
)
class SM120CudaTests(unittest.TestCase):
    def test_customized_matmul(self):
        """Cover layouts, pipelined K loops, and both supported 16-bit types."""
        for dtype in (torch.float16, torch.bfloat16):
            for transpose_b in (False, True):
                with self.subTest(dtype=dtype, transpose_b=transpose_b):
                    torch.manual_seed(0)
                    a = torch.randn(32, 64, device="cuda", dtype=dtype) * 0.2
                    b = torch.randn(64, 64, device="cuda", dtype=dtype) * 0.2
                    if transpose_b:
                        b = b.T
                    graph = mi.new_kernel_graph()
                    mi_dtype = mi.float16 if dtype == torch.float16 else mi.bfloat16
                    x = graph.new_input(tuple(a.shape), a.stride(), mi_dtype)
                    w = graph.new_input(tuple(b.shape), b.stride(), mi_dtype)
                    tb = mi.new_threadblock_graph((2, 2, 1), (128, 1, 1), 4, 64)
                    tx = tb.new_input(x, (0, -1, -1), 1)
                    tw = tb.new_input(w, (-1, 1, -1), 0)
                    out = tb.forloop_accum(tb.matmul(tx, tw))
                    tb.new_output(out, (0, 1, -1))
                    y, = graph.customized([x, w], tb)
                    graph.mark_output(y)
                    for _ in range(2):
                        actual, = graph(inputs=[a, b])
                        torch.testing.assert_close(
                            actual, a @ b, rtol=0.03, atol=0.005
                        )
                        # A second invocation must use the new inputs.
                        a.mul_(0.5)
                    self.assertTrue(graph.valid_kernels())

    def test_fused_matmul_and_reduction(self):
        """Check activation and sum outputs using the searcher's accumulators."""
        torch.manual_seed(1)
        a = torch.randn(32, 64, device="cuda", dtype=torch.float16) * 0.2
        b = torch.randn(64, 64, device="cuda", dtype=torch.float16) * 0.2
        graph = mi.new_kernel_graph()
        x = graph.new_input(tuple(a.shape))
        w = graph.new_input(tuple(b.shape))
        tb = mi.new_threadblock_graph((2, 1, 1), (128, 1, 1), 4, 64)
        tx = tb.new_input(x, (0, -1, -1), 1)
        tw = tb.new_input(w, (-1, -1, -1), 0)
        product = tb.matmul(tx, tw)
        out = tb.relu(tb.forloop_accum(product))
        total = tb.forloop_accum(product, "sum")
        tb.new_output(out, (0, -1, -1))
        tb.new_output(total, (0, -1, -1))
        for y in graph.customized([x, w], tb):
            graph.mark_output(y)
        actual, summed = graph(inputs=[a, b])
        reference = a @ b
        torch.testing.assert_close(actual, reference.relu(), rtol=0.03, atol=0.005)
        torch.testing.assert_close(
            summed, reference.sum(dim=1, keepdim=True), rtol=0.03, atol=0.01
        )

    def test_search_compile_profile_and_execute(self):
        """Run a real, bounded search without reusing a cached candidate."""
        script = textwrap.dedent("""\
            import mirage as mi
            import torch

            graph = mi.new_kernel_graph()
            x = graph.new_input((16, 16), dtype=mi.float16)
            w = graph.new_input((16, 16), dtype=mi.float16)
            graph.mark_output(graph.matmul(x, w))
            optimized = graph.superoptimize(
                imaps=[(-1, -1, -1)],
                omaps=[(-1, -1, -1)],
                griddims=[(1, 1, 1)],
                fmaps=[-1],
                franges=[1],
                warmup_iters=2,
                profile_iters=5,
                use_graph_dataset=False,
                use_cached_graphs=False,
            )
            assert optimized is not None and optimized.valid_kernels()
            torch.manual_seed(2)
            a = torch.randn(16, 16, device='cuda', dtype=torch.float16) * 0.2
            b = torch.randn(16, 16, device='cuda', dtype=torch.float16) * 0.2
            actual, = optimized(inputs=[a, b])
            torch.testing.assert_close(actual, a @ b, rtol=0.03, atol=0.005)
            print('SM120 search, compile, profile, execute: OK')
        """)
        # Search writes a checkpoint. Keep it out of the source tree and put
        # a time limit around native search and its compiler subprocesses.
        with tempfile.TemporaryDirectory() as scratch:
            result = subprocess.run(
                [sys.executable, "-X", "faulthandler", "-c", script],
                cwd=scratch,
                capture_output=True,
                text=True,
                timeout=180,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
