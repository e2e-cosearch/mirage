import os
import runpy
import tempfile
import subprocess
import sys
from pathlib import Path
from typing import List

import torch
from tqdm import tqdm

from .core import generate_triton_program


class TritonProfiler:
    def __init__(
        self,
        warmup_iters: int = 16,
        profile_iters: int = 1000,
        debug: bool = False,
        save_codes: bool = False,
    ):
        self.warmup_iters = warmup_iters
        self.profile_iters = profile_iters
        self.debug = debug
        self.success_num = 0
        self.fail_num = 0
        self.cnt = 0
        self.save_codes = save_codes

    def _generate_profile_code_file(self, graph, target_cc):
        result = generate_triton_program(graph.cygraph, target_cc=target_cc)
        code = result["code"]
        with tempfile.NamedTemporaryFile(suffix=".py", delete=False, mode="w") as f:
            f.write(code)
        if self.save_codes:
            directory = Path("generated_codes")
            directory.mkdir(exist_ok=True)
            (directory / f"generated_code_{self.cnt}.py").write_text(code)
        if self.debug:
            Path(f"generated_debug_code_{self.cnt}.py").write_text(code)
        return f.name, result["output_shapes"]

    def _run_profile(self, module_path: str) -> float:
        # Load the same generated entry point the selected graph will call.
        try:
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "mirage.triton_profiler",
                    module_path,
                    str(self.warmup_iters),
                    str(self.profile_iters),
                    str(torch.cuda.current_device()),
                ],
                capture_output=True,
                text=True,
                check=True,
            )

            # Parse the average time from the output
            for line in process.stdout.splitlines():
                if "Average time per iteration" in line:
                    self.success_num += 1
                    return float(line.split(":")[-1].strip().split(" ")[0])

            raise RuntimeError("Failed to extract timing from output")

        except subprocess.CalledProcessError as e:
            tqdm.write("\nError Details:")
            tqdm.write(f"Return code: {e.returncode}")
            tqdm.write(f"Output: {e.output}")
            tqdm.write(f"Stdout: {e.stdout}")
            tqdm.write(f"Stderr: {e.stderr}")
            self.fail_num += 1
            return -1

    def profile_graphs(self, graphs: List, target_cc: int = 10):
        """Return the fastest executable graph, its module path and output shapes."""
        best_graph = None
        best_perf = float("inf")
        best_file_path = None
        best_output_shapes = None

        print(f"Profiling {len(graphs)} candidate graphs...")

        with tqdm(total=len(graphs), desc="Processing graphs", position=0) as pbar:
            for idx, g in enumerate(graphs):
                try:
                    code_path, output_shapes = self._generate_profile_code_file(
                        g, target_cc
                    )

                    # Profile the graph with progress description
                    perf = self._run_profile(code_path)

                    tqdm.write(f"Graph {idx}: {perf:.3f} ms")

                    if perf < best_perf and perf > 0:
                        if best_file_path is not None:
                            os.unlink(best_file_path)
                        best_graph = g
                        best_perf = perf
                        best_file_path = code_path
                        best_output_shapes = output_shapes
                        tqdm.write(f"New best performance: {perf:.3f} ms")
                    else:
                        os.unlink(code_path)

                except Exception as e:
                    tqdm.write(f"Error profiling graph {idx}: {str(e)}")
                    continue

                finally:
                    self.cnt += 1
                    pbar.update(1)

        print(f"\nBest performance: {best_perf:.3f} ms")
        print(f"Successes: {self.success_num}, Failures: {self.fail_num}")
        if best_graph is None:
            raise RuntimeError("No Mirage candidate successfully profiled with Triton")
        return best_graph, best_file_path, best_output_shapes


def profile_and_select_best_graph(
    graphs: List,
    target_cc: int = 10,
    warmup_iters: int = 16,
    profile_iters: int = 1000,
    debug_mode: bool = False,
    save_codes: bool = False,
) -> object:
    """Helper function to profile graphs and select the best one"""
    profiler = TritonProfiler(warmup_iters, profile_iters, debug_mode, save_codes)
    best_graph, best_file_path, best_output_shapes = profiler.profile_graphs(
        graphs, target_cc
    )
    return best_graph, best_file_path, best_output_shapes


def _profile_module(path, warmup_iters, profile_iters, device):
    torch.cuda.set_device(device)
    program = runpy.run_path(path)
    execute = program["execute_mugraph"]
    args = program["make_example_tensors"]()
    for _ in range(warmup_iters):
        execute(*args)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(profile_iters):
        execute(*args)
    end.record()
    end.synchronize()
    print("Average time per iteration:", start.elapsed_time(end) / profile_iters, "ms")


if __name__ == "__main__":
    _profile_module(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
