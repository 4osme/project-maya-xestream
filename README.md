# Project Maya — Intel Arc Battlemage Native XMX Fork (`intel-arc-xmx`)

This repository is a specialized fork of [mw00/project-maya](https://github.com/mw00/project-maya) tuned specifically for **Intel Arc Battlemage (Xe2)** GPUs — **Arc Pro B70 (32GB, `bmg-g31`)** and **Arc B580 (12GB, `bmg-g21`)** — running **Qwen4-35B-A3B** (35B MoE, 3B active, 1M context, Vision + MTP + N-gram PLE) through a native **SYCL / ESIMD XMX integer DPAS** inference engine (`maya-qwen4-sycl`).

> **Upstream Documentation**: All upstream `project-maya` features (GGUF engine, WebUI, CUDA/HIP/Metal backends, and standard OpenAI server) are preserved unchanged on top of upstream v1.2.1. See [README_UPSTREAM.md](./README_UPSTREAM.md) for upstream documentation.

---

## Pre-Packed HuggingFace Models (`4osme`)

Pre-packed native Xe2 XMX weight packs (including BF16 Vision, PLE N-gram table, calibrated `hot_experts.json`, and self-contained `mtp_bf16` / `mtp_w8` / `mtp_w4` sidecars):

| Model Pack | Quantization | Weight Size | 4-Bench Quality (vs W8A8) | Target Hardware | HuggingFace |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **W8A8** | All 35B INT8 (Near-Lossless) | 34 GiB | **84.89%** (100% baseline) | 2GPU B70+B580 (128K ctx) / B70×2 (1M ctx) | [4osme/qwen4-35b-a3b-xmx-w8a8](https://huggingface.co/4osme/qwen4-35b-a3b-xmx-w8a8) |
| **W4W8A8** | Top-25% Hot Experts INT8 / 75% INT4 / Non-Routed INT8 | 23 GiB | **84.07%** (**99.03%**) | 2GPU B70+B580 (**1M ctx**) / B580 12GB RAM offload | [4osme/qwen4-35b-a3b-xmx-w4w8a8](https://huggingface.co/4osme/qwen4-35b-a3b-xmx-w4w8a8) |
| **W4A8** | All Routed Experts INT4 (MSE-clipped) / Non-Routed INT8 | 19 GiB | **83.50%** (**98.36%**) | Single B70 32GB (**512K ctx**) / Single B580 12GB RAM offload | [4osme/qwen4-35b-a3b-xmx-w4a8](https://huggingface.co/4osme/qwen4-35b-a3b-xmx-w4a8) |

---

## Optimization Architecture (Why This Fork Is Fast on Battlemage)

Unlike generic SYCL/GGUF paths that dequantize weights to FP16 in shared memory and use FP16 matrix instructions, `maya-qwen4-sycl` (`src/sycl/`) targets Xe2 hardware directly:

1. **Native Xe2 ESIMD XMX Subbyte Integer DPAS (`src/sycl/xmx_quant.cpp`)**
   - Uses hardware `s8 × s4 → s32`, `s8 × s8 → s32` (and `s8 × s2 → s32`) DPAS instructions directly on packed tile layouts (`tile_n=16, group_k=128`) with 64×128 SLM cooperative tiling and auto-large-GRF mode (`-ze-intel-enable-auto-large-GRF-mode`).
   - **AOT-compiled** via `intel-ocloc` directly for `bmg-g21` (B580) and `bmg-g31` (B70) during container build, eliminating JIT compilation overhead at startup.
2. **Kernel Fusion Across the Qwen4-35B-A3B Graph (`src/sycl/qwen4_ops.cpp`)**
   - **Fused Gate + Up + SwiGLU + Dynamic Int8 Quantization** for MoE experts, feeding directly into Down projection without intermediate FP32 VRAM round-trips.
   - **Fused Hyper-Connection (HC) Epilogue**: merges `hc_up + pre_mix + int8 quantization` in a single kernel.
   - **Chunked WY ESIMD XMX Gated DeltaNet (GDN)** for the 30 linear-attention layers, and **8-row SLM Cooperative ESIMD XMX QSA** + parallel GPU exact Top-512 block selection for 1M-context Sparse Attention (10 layers).
3. **Zero-D2H GPU Routing & Multi-Step Quantized MTP (`src/sycl/qwen4_mtp.cpp`)**
   - Decode-time MoE routing builds expert dispatch descriptors directly in GPU USM (zero host synchronization).
   - Multi-step speculative decoding (`--mtp-steps 1..3`) with selectable BF16, **W8** (`-744 MiB`, identical acceptance), or **W4** (`-1,128 MiB`) MTP sidecars using zero-D2H GPU-routed XMX experts.
4. **Multi-GPU LayerSplit & BF16 Boundary Compression (`src/sycl/qwen4_engine.cpp`)**
   - Contiguous layer splitting (`--layers-per-gpu 34,6` or `31,9`) across heterogeneous Battlemage GPUs (e.g., B70 32GB + B580 12GB) over Level Zero PCIe peer access, compressing prefill boundary activations FP32→BF16 (halving PCIe transfer bytes with zero extra VRAM).
5. **N-gram PLE SSD Streaming & DRAM `mmap` (`--ple-ram`)**
   - Streams the 39 GB BF16 N-gram embedding table (`ple_ngram.bin`) on demand via multi-threaded `pread` from NVMe SSD, or maps it directly into host DRAM (`--ple-ram`, zero syscalls) on high-RAM hosts.
6. **12GB GPU RAM Offload + CPU AVX-VNNI Auto Cost Model (`src/sycl/cpu_cold_moe.cpp`)**
   - Auto-loads `hot_experts.json` to pin hot experts in VRAM and automatically reserves VRAM headroom for Vision/MTP/runtime.
   - On startup, `--cpu-cold-experts auto` benchmarks PCIe H2D bandwidth vs multi-threaded **CPU AVX-VNNI (`vpdpbusd`)** throughput on packed INT4/INT8 experts. On narrow-PCIe GPUs (e.g., B580 Gen4 x4), Decode cold experts execute concurrently on CPU AVX-VNNI (sending only 8 KB results to GPU, **3–4× faster**) while Prefill streams to GPU XMX; on fast PCIe (B70 Gen5 x16), it automatically selects GPU DMA.

---

## Added CLI Options

### `maya-qwen4-sycl` (Native SYCL/XMX Engine)

| Option | Default | Description |
| :--- | :--- | :--- |
| `--pack DIR` | *(required)* | Native XMX pack directory (`weights.bin`, `index.txt`, sidecars) |
| `--gpus ID,ID` | all | Level Zero GPU indices (e.g. `0,1` for B70 + B580) |
| `--layers-per-gpu N,N` | auto | Contiguous layer split summing to 40 (e.g. `34,6` for W4W8A8, `31,9` for W8A8) |
| `--vram-mib N,N` | auto | Optional per-GPU VRAM cap in MiB |
| `--context N` | `4096` | Max context length up to `1048576` (1M tokens) |
| `--prefill-batch N` | `256` | Prefill chunk width (`1..4096`; `2048` recommended for peak throughput) |
| `--xmx-dot MODE` | `subbyte` | `subbyte` (native int2/int4/int8 DPAS), `integer`, or `bf16` |
| `--mtp` / `--no-mtp` | `--mtp` | Enable/disable MTP speculative decoding |
| `--mtp-quant MODE` | `bf16` | MTP sidecar precision: `bf16`, `w8`, `w4`, or `auto` |
| `--mtp-steps N` | `2` | Autoregressive MTP draft steps per verify (`1..3`) |
| `--no-vision` | enabled | Disable loading `vision_bf16` sidecar |
| `--ple-path DIR` | `--pack` | Override directory containing `ple_ngram.{bin,json}` |
| `--ple-ram` | off | `mmap` + `MADV_WILLNEED` `ple_ngram.bin` into host DRAM (zero `pread` syscalls) |
| `--allow-ram-offload` | off | Stream cold experts from pinned host RAM (e.g. single 12GB B580) |
| `--cpu-cold-experts MODE` | `auto` | Cold expert placement: `auto` (PCIe vs CPU AVX-VNNI cost model), `on`, or `off` |
| `--hot-profile FILE` | auto | Explicit hot-expert profile (`hot_experts.json` is auto-loaded from `--pack`) |
| `--boundary-fp32` | off | Disable BF16 compression on multi-GPU prefill boundary transfers |
| `--eval-stdin` | off | Persistent stdin/stdout mode (`CHOICE`, `GEN`, `SAMPLE`) used by API server & eval scripts |
| `--profile` | off | Print per-phase GPU timing breakdown (Prefill & Decode) |

### `serve/qwen4_sycl_server.py` (OpenAI-Compatible API Wrapper)

Wraps `maya-qwen4-sycl --eval-stdin` with `/v1/models`, `/v1/chat/completions` (SSE streaming, `n>=1`, full Qwen4 `reasoning_effort`: `xhigh` / `high` / `low` / `off` + `<think>` separation into `reasoning_content`), and `/v1/completions`.

---

## Verified Hardware & Benchmark Summary

### Test Workstation
- **GPU 0**: Intel Arc Pro B70 32GB (`bmg-g31`, PCIe Gen5 x16)
- **GPU 1**: Intel Arc B580 12GB (`bmg-g21`, PCIe Gen4 x4)
- **CPU**: Intel Core Ultra 5 225 (10 cores, AVX2 + AVX-VNNI)
- **RAM**: DDR5 6800 MT/s 96GB
- **Storage**: NVMe Gen4 SSD 1TB

### Measured Throughput (Vision Encoder BF16 Enabled)

| Configuration | Model | Context | MTP | Prefill (tok/s) | Decode (tok/s) |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **B70 Single GPU** + `--ple-ram` | W4A8 | **512K** | `w8` (K=2) / `w4` (K=3) | **4,912.3** (4K) | **102.9** (4K) / **144.7** (Chat) |
| **2GPU B70+B580 (`34,6`)** + `--ple-ram` | W4W8A8 | **1M** | `w4` (K=2 / K=3) | **4,103.9** (4K) | **118.9** (4K) / **137.1** (Chat) |
| **2GPU B70+B580 (`31,9`)** + `--ple-ram` | W8A8 | **128K** | `w8` (K=2 / K=3) | **3,732.7** (4K) | **109.6** (4K) / **134.1** (Chat) |
| **B580 12GB Single** + RAM offload (`auto` AVX-VNNI) | W4A8 | **32K** | `w4` (K=2) | **441.2** (256-tok) | **81.4** (Chat) / **56.6** (`--no-mtp`) |
| **B580 12GB Single** + RAM offload (`auto` AVX-VNNI) | W4W8A8 | **32K** | `w4` (K=2) | **281.9** (256-tok) | **67.9** (Chat) / **48.3** (256-tok) |

---

## Podman Container Build (with Battlemage AOT)

`Containerfile.sycl` installs the Intel oneAPI DPC++ compiler (`icpx`), Level Zero runtime, and `intel-ocloc`, then compiles `maya-qwen4-sycl` **Ahead-of-Time (AOT)** directly for Intel Arc Battlemage (`-DMAYA_SYCL_BMG_AOT=ON`, targeting `bmg-g21,bmg-g31` with large-GRF mode). Because AOT binaries are baked into the image, container startup skips SPIR-V JIT compilation.

### Build the Container Image
```bash
podman build \
  -f Containerfile.sycl \
  --ignorefile sycl.containerignore \
  -t localhost/maya-arc-xmx:latest \
  .
```

*(To customize target devices, pass `--build-arg` or override `-DMAYA_SYCL_BMG_DEVICES=bmg-g21,bmg-g31` in CMake.)*

### Quick CLI Smoke Run
```bash
podman run --rm \
  --device /dev/dri \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
  -v /models/qwen4-35b-a3b-xmx-w4w8a8:/pack:ro \
  localhost/maya-arc-xmx:latest \
  /opt/maya/build/maya-qwen4-sycl \
    --pack /pack --gpus 0,1 --layers-per-gpu 34,6 \
    --context 1048576 --prefill-batch 2048 \
    --xmx-dot subbyte --mtp --mtp-quant w4 --mtp-steps 2 \
    --tokens 151644,872,198,3838,374,279,6722,315,7459,30,151645,198,151644,77091,198 \
    --generate 64
```

### `compose.yml` Template (`compose.sycl.yml`)

A ready-to-use Compose template is included at [compose.sycl.yml](./compose.sycl.yml):

```yaml
services:
  maya-qwen4-xmx:
    image: localhost/maya-arc-xmx:latest
    container_name: maya-qwen4-xmx
    restart: unless-stopped
    devices:
      - /dev/dri:/dev/dri
    group_add:
      - video
      - render
    ipc: host
    ports:
      - "127.0.0.1:8080:8080"
    environment:
      # Use level_zero:gpu for 2GPU (B70+B580) or level_zero:0 for single B70
      ONEAPI_DEVICE_SELECTOR: "level_zero:gpu"
      MAYA_PLE_THREADS: "16"
    volumes:
      # Mount your chosen pack (w4a8 / w4w8a8 / w8a8) read-only
      - /models/qwen4-35b-a3b-xmx-w4w8a8:/pack:ro
      - ./serve:/opt/maya/serve:ro
    # Example: run OpenAI-compatible server (requires python3 + tiktoken in container or host)
    command:
      - /opt/maya/build/maya-qwen4-sycl
      - --pack
      - /pack
      - --gpus
      - "0,1"
      - --layers-per-gpu
      - "34,6"
      - --context
      - "1048576"
      - --prefill-batch
      - "2048"
      - --xmx-dot
      - subbyte
      - --mtp
      - --mtp-quant
      - w4
      - --mtp-steps
      - "2"
      - --ple-ram
      - --eval-stdin
```

To expose the OpenAI-compatible HTTP endpoint from the host (using your host Python environment with `tiktoken`) backed by the AOT container:
```bash
python3 serve/qwen4_sycl_server.py \
  --pack /models/qwen4-35b-a3b-xmx-w4w8a8 \
  --model-name qwen4-35b-a3b-w4w8a8 \
  --host 0.0.0.0 --port 8080 \
  --context 1048576 --prefill-batch 2048 \
  --default-reasoning-effort xhigh \
  --device-selector level_zero:gpu \
  --podman-image localhost/maya-arc-xmx:latest \
  --binary /opt/maya/build/maya-qwen4-sycl \
  --extra-args "--gpus 0,1 --layers-per-gpu 34,6 --ple-ram --mtp --mtp-quant w4 --mtp-steps 2"
```
