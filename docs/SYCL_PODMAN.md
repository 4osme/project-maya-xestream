# Native Intel Arc SYCL/XMX on Podman

This development image builds Maya's native Ling-3.2-air text engine and XMX
tests with Intel oneAPI `icpx` and the Level Zero GPU backend. It does not
contain CUDA, llama.cpp, or model weights. See [LING_SYCL.md](LING_SYCL.md)
for native model packing and inference.

## Build

Run from the repository root on a Linux x86-64 host with rootless Podman. The
build needs network access to Docker Hub and the Ubuntu, Intel oneAPI, and
graphics PPA package repositories. It does not need a GPU.

```bash
mkdir -p build-sycl-podman/tmp
export TMPDIR="$PWD/build-sycl-podman/tmp"
maya_podman=(podman --root "$PWD/build-sycl-podman/storage" --runroot "$PWD/build-sycl-podman/run")
"${maya_podman[@]}" build --layers --ignorefile docker/sycl.containerignore \
  -f docker/Containerfile.sycl -t localhost/project-maya:sycl .
"${maya_podman[@]}" image inspect localhost/project-maya:sycl --format '{{.Id}}'
```

The image and build cache stay in `build-sycl-podman/`, separate from the
default Podman store. Use the same `--root` and `--runroot` options to find the
image in a later shell.

## Verify on an Intel Arc GPU

Find your Arc render node with `ls -l /dev/dri/by-path`, then substitute it for
`/dev/dri/renderD129` below. Pass only the node you want to test. The host needs
a working kernel graphics driver and your user must have access to the node.
If access is granted via a supplementary group, rootless Podman with `crun`
can preserve it with `--group-add keep-groups`.

```bash
"${maya_podman[@]}" run --rm --device /dev/dri/renderD129 localhost/project-maya:sycl
```

The test reports the GPU name and compares all 128 results of a signed `int8`
`joint_matrix_mad` tile with a CPU reference. A mismatch, missing Level Zero
GPU, or kernel failure returns a nonzero exit status. This is a smoke test,
not a benchmark or a test of fused `int2`/`int4` dequantization.

To run the fused `int2`/`int4`/`int8` GEMM tests and kernel microbenchmark:

```bash
"${maya_podman[@]}" run --rm --device /dev/dri/renderD129 localhost/project-maya:sycl \
  /opt/maya/build/maya-xmx-quant-test --bench
```

To build the same target without Podman, use oneAPI `icpx` 2026.2, the Level Zero
graphics runtime, CMake 3.24 or newer, and Ninja. Load your oneAPI environment
first (for a default installation, `source /opt/intel/oneapi/setvars.sh`):

```bash
cmake -S . -B build-sycl -G Ninja -DCMAKE_CXX_COMPILER=icpx -DMAYA_ENABLE_SYCL=ON
cmake --build build-sycl
ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build-sycl/maya-xmx-smoke
```
