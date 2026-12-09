# Mirage Installation

The quickest way to try Mirage is installing the latest stable release from Pypi:
```bash
pip install mirage-project
```

Mirage can also be built from source code using the following instructions.

## Intall from pre-built wheel
We provide some pre-built binary wheels in [Release Page](https://github.com/mirage-project/mirage/releases/latest). For example, to install mirage 0.2.2 compiled with CUDA 12.2 for python 3.10, using the following command:
```bash
pip install https://github.com/mirage-project/mirage/releases/download/v0.2.2/mirage_project-0.2.2+cu122-cp310-cp310-linux_x86_64.whl
```

## Install from source code

### Prerequisties

* CMAKE 3.24 or higher
* Cython 0.28 or higher
* CUDA 11.0 or higher and CUDNN 8.0 or higher

### Install the Mirage python package from source code
To get started, you can clone the Mirage source code from github.
```bash
git clone --recursive https://www.github.com/mirage-project/mirage
cd mirage
```

Then, you can simple build the Mirage runtime library from source code using the following command line
```bash
pip install -e . -v 
```
All dependenices will be automatically installed.

### Check your installation
Just try to import mirage in Python. If there is no output, then Mirage and all dependencies have been successfully installed.
```bash
python -c 'import mirage'
```

### SM120 CUDA backend

Source builds with CUDA 12.8 or newer include native SM120 code for Blackwell
workstation and GeForce GPUs. The ordinary `KNGraph` CUDA backend uses the
existing warp-level MMA and `cp.async` implementation on SM120, with a 99 KiB
per-block shared-memory limit. Custom kernels are compiled with `-arch=sm_120`.
The search rules are unchanged; Hopper/SM100 warp-group tuning is only used
by those backends. This port does not add MPK or FP8/FP4 kernel support.

For comparisons, identify this checkout as **Mirage 0.2.4 with the SM120
warp-MMA port**, and record the patch, CUDA version, dtype, and search settings.
It is not an SM120-specific performance-tuned backend.

The tested reduction path is `forloop_accum(..., "sum")`, which the searcher
uses. The existing standalone `TBGraph.reduction()` sum operation is still
missing from graph reconstruction and can crash during code generation; this
port does not fix that separate limitation.

Run the GPU checks, including FP16/BF16 matmul, fused activation/reduction, and
an uncached search/compile/profile/execute cycle, with:

```bash
python -m unittest discover -s tests/python -p test_sm120_cuda.py -v
```

## Triton backend on SM120

This checkout was tested on an RTX PRO 6000 Blackwell with Python 3.12,
CUDA toolkit 13.2, PyTorch 2.12.1+cu132 and Triton 3.7.1. From the root
of the co-search repository, build the editable package in its own environment.
The CUDA toolkit and Rust toolchain must be on PATH for the native build.

```bash
cd related_works/mirage
uv venv --seed --python 3.12 venv
source venv/bin/activate
export PATH="/usr/local/cuda/bin:/usr/lib/rust-1.91/bin:$PATH"
python -m pip install 'torch==2.12.1+cu132' --index-url https://download.pytorch.org/whl/cu132
python -m pip install 'cmake>=3.24,<4' 'setuptools<82' wheel -r requirements.txt
CUDAARCHS=120 PYO3_PYTHON="$VIRTUAL_ENV/bin/python" python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
```

PyTorch selects the matching Triton compiler. Ordinary kernel-graph matmul
uses the bundled Triton 3.1.0 `ops.matmul` kernel and performance model.
The original tuner prunes 418 configurations and benchmarks up to ten for a
given matrix shape. These include split-K and different warp and pipeline-stage
counts. FP32 inputs use the active compiler's default dot precision.
[Upstream matmul](https://github.com/triton-lang/triton/blob/v3.1.0/python/triton/ops/matmul.py)
and [performance model](https://github.com/triton-lang/triton/blob/v3.1.0/python/triton/ops/matmul_perf_model.py).

The upstream operation takes two matrices. For Mirage batched graphs, the
launcher schedules the same tiles across the leading dimensions and includes
the batch shape in the tuning key. Generated threadblock matmuls use the tiles
specified by their Mirage graph and cast both operands to FP32 before `tl.dot`,
as in the original Mirage emitter. Padding for `tl.dot` is local to the
instruction, so a logical extent of one still broadcasts in subsequent ops.
Kernel-graph pointwise ops use 128 lanes per program. Kernel-graph sum uses
one program per output element and reduces in chunks of up to 1024 lanes.
The following tests cover code generation,
autotuning, numerical correctness and the public search/profile/execute API.

```bash
python -m pip install pytest
python -m pytest -q tests/python/test_triton_backend.py
```

## Build Standalone C++ library
If you want to build standalone c++ library, you can follow the steps below.
Given that MIRAGE_ROOT points to top-level mirage project folder.
* Build the Z3 from source.
```bash
cd $MIRAGE_ROOT/deps/z3
mkdir build; cd build
cmake ..
make -j
```
* Export Z3 build directory.
```bash
export Z3_DIR=$MIRAGE_ROOT/deps/z3/build
```
* Build mirage from source.
```bash
cd $MIRAGE_ROOT
mkdir build; cd build
cmake ..
make -j
make install
```
By default, mirage build process will generate a static library. To install mirage in your directory of choice
specify -CMAKE_INSTALL_PREFIX=path/to/your/directory as a cmake option.

## Docker images

We require [docker](https://docs.docker.com/engine/installation/) and [nvidia-docker](https://github.com/NVIDIA/nvidia-docker/) to run the Mirage [docker images](https://hub.docker.com/r/mlso/mirage).

* First, clone the Mirage gitpub repository to obtain necessary scripts.
```bash
git clone --recursive https://www.github.com/mirage-project/mirage
```

* Second, use the following command to run a Mirage docker image. The default CUDA version is 12.4.
```bash
/path-to-mirage/docker/run_docker.sh mlso/mirage
```

* You are ready to use Mirage now. Try some of our demos to superoptimize DNNs.
```python
python demo/demo_group_query_attention_spec_decode.py --checkpoint demo/checkpoint_group_query_attn_spec_decode.json
```

## Modal

[Modal](https://modal.com) provides GPUs to try MPK with minimal setup.

```
pip install modal
modal setup
modal run demo/qwen3/demo_modal.py
```

