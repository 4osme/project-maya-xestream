# Project Maya — Intel Arc Battlemage Native `XeStream` Fork (`intel-arc-xmx`)

This repository is a specialized fork of [mw00/project-maya](https://github.com/mw00/project-maya) tuned specifically for **Intel Arc Battlemage (Xe2)** GPUs — **Arc Pro B70 (32GB, `bmg-g31`)** and **Arc B580 (12GB, `bmg-g21`)** — running **Qwen4-35B-A3B** (35B MoE, 3B active, 1M context, Vision + MTP + N-gram PLE) through the native **`XeStream`** SYCL / ESIMD XMX integer DPAS + BF16 residual-stream inference engine (`maya-qwen4-sycl`).

> **Upstream Documentation**: All upstream `project-maya` features (GGUF engine, WebUI, CUDA/HIP/Metal backends, and standard OpenAI server) are preserved unchanged on top of upstream v1.2.1. See [README_UPSTREAM.md](./README_UPSTREAM.md) for upstream documentation.

---

## `XeStream` Quantization Series (`LINGPACK 2` / `xmx-hadamard-v2`)

Native Xe2 Per-Channel Hadamard (`xmx-hadamard-v2`) weight packs (including BF16 Vision, PLE N-gram table, calibrated `hot_experts.json`, and self-contained `mtp_bf16` / `mtp_w8` / `mtp_w4` sidecars):

| Model Pack | Quantization | Weight Size (`weights.bin`) | AIME25 (`avg@10`) | 4-Bench (1,470Q) | Target Hardware |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`XeStream-M`** *(Primary)* | All Routed INT4 / All Non-Routed INT8 (`--mse-clip`) | **17.86 GiB** | **95.33%** *(100.0% of Base)* | **84.42%** | **Recommended default** — Single B70 32GB, B580 12GB CPUMoE, 2GPU B70+B580 |
| **`XeStream-S`** *(Speed)* | All Routed INT4 + GDN `qkv/z/o` & Shared INT4 / QSA, HC, Head INT8 (`--selective-nr-w4 --hessian-dir --mse-clip`) | **17.33 GiB** | **93.67%** *(98.3% of Base)* | — | Max throughput tier — B70 32GB & B580 12GB CPUMoE (+24% B580 MTP) |
| **`XeStream-L`** | Top-25% Hot Experts INT8 / 75% INT4 / All Non-Routed INT8 (`--hot-per-layer 64 --mse-clip`) | **21.61 GiB** | *TBD* | **84.04%** | 2GPU B70+B580 (**1M ctx**) / Single B70 32GB |

*(Legacy `LINGPACK 1` packs — [w8a8](https://huggingface.co/4osme/qwen4-35b-a3b-xmx-w8a8), [w4w8a8](https://huggingface.co/4osme/qwen4-35b-a3b-xmx-w4w8a8), [w4a8](https://huggingface.co/4osme/qwen4-35b-a3b-xmx-w4a8) — remain 100% backward compatible.)*

### AIME25 Quality Retention (`reasoning_effort=xhigh`, `avg@10`)

![AIME25 Quality Retention](./docs/xestream_m_vs_base_aime25.svg)

- **`XeStream-M` (`17.86 GiB`)** achieves **95.33% (`286/300`)** on AIME25 (`temperature=1.0`, `top_p=1.0`, `max_new_tokens=128000`, `xhigh`, with updated 1207 MTP `w4 s2`), matching the **Base BF16 (`69.06 GB`, `95.33%`)** score with **0/290** length cutoffs across 29 of 30 problems (only 4/10 cutoffs on AIME I #15).
- **`XeStream-S` (`17.33 GiB`, Hadamard-GPTQ)** achieves **93.67% (`281/300`, 98.3% of Base BF16)** — a **+2.67 pp** recovery over uncalibrated RTN (`91.00%`) using Hadamard-space GPTQ (`tools/qwen4_sycl_pack.py --hessian-dir`), reaching **96.67% (`145/150`)** on AIME25 Part II with zero runtime overhead.

---

## `XeStream` Optimization Architecture

`maya-qwen4-sycl` (`src/sycl/`) maps each execution path directly to Intel Arc Battlemage (Xe2) hardware:

1. **Per-Channel Hadamard + Native Xe2 ESIMD XMX Integer DPAS (`src/sycl/xmx_quant.cpp`)**
   - Applies offline Walsh-Hadamard rotation (`H_512 / H_2048 / H_4096`) with group-less per-channel quantization (`LINGPACK 2`), allowing Prefill `s8 × s4 → s32` / `s8 × s8 → s32` XMX DPAS loops to run uninterrupted in INT32 across the full K dimension with 64×256 SLM cooperative tiling (`K_UNROLL=2`) and auto-large-GRF mode.
   - Decode ($M \le 4$) switches to **ESIMD `dp4a` + 256B LSC block-load GEMV** (`multi4` single-launch attention projections, fused `shared_expert` Gate+Up+SwiGLU, fused `lm_head` argmax, and 4-stream parallel HC `dp4a`), saturating Battlemage GDDR6 bandwidth.
   - **AOT-compiled** via `intel-ocloc` directly for `bmg-g21` (B580) and `bmg-g31` (B70), eliminating JIT compilation overhead at startup.
2. **BF16 Residual Stream & Kernel Fusion (`src/sycl/qwen4_ops.cpp`, `src/sycl/qwen4_engine.cpp`)**
   - **BF16 Residual Stream (`rows >= 64`)**: keeps the 4-stream Hyper-Connection residual state in native BF16 during single-GPU Prefill with FP32 accumulation inside RMSNorm/HC mix, halving HC residual DRAM traffic with zero accuracy loss on 1,470-question eval.
   - **Fused Hyper-Connection (HC) Epilogue**: 2-N-tile (`NR=2`, 64B cache-line aligned) `hc_up + pre_mix` and 256B LSC `hc_post + rmsnorm + quantize`.
   - **100% GPU-Side Prefill MoE Routing & Fused Decode MoE**: flat 64-row tile planning and 2-level SLM/global atomic scatter on GPU (zero D2H stall) for Prefill; fused `router + shared_gate_dot`, fused `select_experts + build_multi`, and merged routed+shared FWHT quantization for Decode.
   - **Chunked WY ESIMD XMX Gated DeltaNet (GDN)** (paired K/Q-head `wy_prep` with 2×2 block 16×16 FP32 inversion + SLM `b_tile`-cached 2-thread recurrence) for the 30 linear-attention layers, and **8-row SLM Cooperative ESIMD XMX QSA** + parallel GPU exact Top-512 block selection for 1M-context Sparse Attention (10 layers).
3. **Multi-Step Quantized MTP (`src/sycl/qwen4_mtp.cpp`)**
   - Multi-step speculative decoding (`--mtp-steps 1..3`) with selectable BF16, **W8**, or **W4** (`620 MiB`) MTP sidecars using zero-D2H GPU-routed ESIMD `dp4a` experts, `run_hc_fused`, and draft-only on-GPU INT4 `lm_head` (target verification stays INT8 lossless).
4. **Multi-GPU LayerSplit & BF16 Boundary Compression (`src/sycl/qwen4_engine.cpp`)**
   - Contiguous layer splitting (`--layers-per-gpu 28,12` / `34,6`) across heterogeneous Battlemage GPUs (e.g., B70 32GB + B580 12GB) over Level Zero PCIe peer access, compressing prefill boundary activations FP32→BF16 (halving PCIe transfer bytes with zero extra VRAM).
5. **N-gram PLE SSD Streaming & DRAM `mmap` (`--ple-ram`)**
   - Streams the 39 GB BF16 N-gram embedding table (`ple_ngram.bin`) on demand via multi-threaded `pread` from NVMe SSD, or maps it directly into host DRAM (`--ple-ram`, zero syscalls) on high-RAM hosts.
6. **12GB GPU RAM Offload + Hybrid CPU AVX-VNNI (`src/sycl/cpu_cold_moe.cpp`)**
   - Auto-loads `hot_experts.json` to pin hot experts in VRAM and automatically reserves VRAM headroom for Vision/MTP/runtime.
   - Supports **Per-Channel Hadamard AVX2 FWHT + AVX-VNNI (`vpdpbusd`)** for both **Decode** (3.5–3.9× speedup on narrow-PCIe B580 Gen4 x4) and **Hybrid Prefill** (4-row AVX-VNNI GEMM running light cold experts concurrently on CPU while GPU processes Hot + heavy Cold experts, cutting PCIe DMA by ~40% and lifting B580 Prefill by +32%).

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
| `--kv-quant MODE` | `i8` | QSA KV cache precision: `i8` (default) or `i4` (50% KV VRAM) |
| `--emb-host` | off | Keep INT8 embedding table (~500 MiB) in host RAM |
| `--ple-path DIR` | `--pack` | Override directory containing `ple_ngram.{bin,json}` |
| `--ple-ram` | off | `mmap` + `MADV_WILLNEED` `ple_ngram.bin` into host DRAM (zero `pread` syscalls) |
| `--allow-ram-offload` | off | Stream cold experts from pinned host RAM (e.g. single 12GB B580) |
| `--cpu-cold-experts MODE` | `auto` | Cold expert placement: `auto` (PCIe vs CPU AVX-VNNI cost model), `on`, or `off` |
| `--hot-profile FILE` | auto | Explicit hot-expert profile (`hot_experts.json` is auto-loaded from `--pack`) |
| `--boundary-fp32` | off | Disable BF16 compression on multi-GPU prefill boundary transfers |
| `--eval-stdin` | off | Persistent stdin/stdout mode (`CHOICE`, `GEN`, `SAMPLE`) used by API server & eval scripts |
| `--profile` | off | Print per-phase GPU timing breakdown (Prefill & Decode) |

### `serve/qwen4_sycl_server.py` (OpenAI-Compatible API Wrapper)

Wraps `maya-qwen4-sycl --eval-stdin` with `/v1/models`, `/v1/chat/completions` (SSE streaming, `n>=1`, full Qwen4 `reasoning_effort`: `xhigh` / `high` / `low` / `off`, `<think>` separation into `reasoning_content`, and optional `--thinking-temperature` dual-temperature decoding), and `/v1/completions`.

---

## Verified Hardware & Benchmark Summary

### Test Workstation
- **GPU 0**: Intel Arc Pro B70 32GB (`bmg-g31`, PCIe Gen5 x16)
- **GPU 1**: Intel Arc B580 12GB (`bmg-g21`, PCIe Gen4 x4)
- **CPU**: Intel Core Ultra 5 225 (10 cores, AVX2 + AVX-VNNI)
- **RAM**: DDR5 6800 MT/s 96GB
- **Storage**: NVMe Gen4 SSD 1TB

### Measured Throughput (Vision Encoder BF16 Enabled, Full AOT `build-sycl`)

| Model Name | GPU Name | Option | Model Size (GiB) | 2K Prefill (tok/s) | 4K Prefill (tok/s) | Serial 0K Dec (tok/s) | Serial 8K Dec (tok/s) | MTP Dec (`w4` s1 / s2 / s3; `w8` s1 / s2 / s3) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`XeStream-S`** | Arc Pro B70 32GB | `--gpus 0 --ple-ram` | **17.33** | **6,282.9** | **8,020.6** | **115.7** | **106.2** | `w4`: **177.7** / 163.1 / 168.5; `w8`: 166.0 / **180.8** / 163.0 |
| **`XeStream-S`** | Arc B580 12GB (CPUMoE) | `--gpus 1 --allow-ram-offload --cpu-cold-experts auto` | **17.33** | **1,510.4** | **2,069.7** | **65.1** | **55.3** | `w4`: 77.3 / **105.9** / 31.2; `w8`: **93.7** / 87.2 |
| **`XeStream-M`** | Arc Pro B70 32GB | `--gpus 0 --ple-ram` | **17.86** | **6,206.5** | **7,826.4** | **111.3** | **105.9** | `w4`: **139.8** / **192.8** / 136.2; `w8`: **137.4** / **151.4** / **176.6** |
| **`XeStream-M`** | Arc B580 12GB (CPUMoE) | `--gpus 1 --allow-ram-offload --cpu-cold-experts auto` | **17.86** | **1,436.3** | **1,991.5** | **59.8** | **51.5** | `w4`: **84.0** / **85.5** / 27.1; `w8`: **80.2** / **73.5** |
| **`XeStream-L`** | Arc Pro B70 32GB | `--gpus 0 --ple-ram` | **21.61** | **5,981.6** | **7,491.2** | **120.2** | **100.3** | `w4`: **179.7** / **187.3** / 10.7; `w8`: **179.3** / **205.3** / 49.1 |
| **`XeStream-L`** | Arc B580 12GB (CPUMoE) | `--gpus 1 --allow-ram-offload --cpu-cold-experts auto` | **21.61** | **1,401.5** | **2,001.9** | **53.2** | **47.9** | `w4`: **73.6** / **80.4** / 63.8; `w8`: **72.5** / 23.8 / 70.0 |

*(Notes: Model Size is `weights.bin` on disk; Vision BF16 sidecar (`860.5 MiB`) is loaded in all runs. `4K Prefill` uses `--prefill-batch 4096` (8K prompt on B70, 4K prompt on B580). Decode rows above use a standardized 57-token Python coding prompt with `<think>` (`--generate 256` on B70, `128` on B580). `--mtp-steps 2` is the recommended speculative setting across all packs and GPUs.)*

#### Peak Decode Reference (Short Prompt, 15 tok → 64 gen, High MTP Acceptance)

| Model Name | GPU Name | Serial Decode | MTP `w4` (`s1` / `s2` / `s3`) | MTP `w8` (`s1` / `s2` / `s3`) |
| :--- | :--- | :---: | :---: | :---: |
| **`XeStream-S`** | Arc Pro B70 32GB | **133.2 tok/s** | 197.0 / 225.1 / **247.1 tok/s** | 204.9 / 237.6 / **260.9 tok/s** |
| **`XeStream-S`** | Arc B580 12GB (CPUMoE) | **68.4 tok/s** | 98.0 / **114.9 tok/s** / — | **99.8 tok/s** / 52.0 / — |
| **`XeStream-M`** | Arc Pro B70 32GB | **126.7 tok/s** | 197.6 / 230.5 / **255.9 tok/s** | 197.5 / 229.8 / **252.7 tok/s** |
| **`XeStream-M`** | Arc B580 12GB (CPUMoE) | **63.3 tok/s** | 93.1 / **107.0 tok/s** / — | 92.3 / **104.6 tok/s** / — |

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
  -v /models/qwen4-35b-xestream-m:/pack:ro \
  localhost/maya-arc-xmx:latest \
  /opt/maya/build/maya-qwen4-sycl \
    --pack /pack --gpus 0 --ple-ram \
    --context 16384 --prefill-batch 4096 \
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
      # Mount your chosen XeStream pack (xestream-s / xestream-m / xestream-l) read-only
      - /models/qwen4-35b-xestream-l:/pack:ro
      - ./serve:/opt/maya/serve:ro
    # Example: run OpenAI-compatible server (requires python3 + tiktoken in container or host)
    command:
      - /opt/maya/build/maya-qwen4-sycl
      - --pack
      - /pack
      - --gpus
      - "0,1"
      - --layers-per-gpu
      - "28,12"
      - --context
      - "1048576"
      - --prefill-batch
      - "4096"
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
  --pack /models/qwen4-35b-xestream-m \
  --model-name qwen4-35b-a3b-xestream-m \
  --host 0.0.0.0 --port 8080 \
  --context 16384 --prefill-batch 4096 \
  --default-reasoning-effort xhigh \
  --device-selector level_zero:0 \
  --podman-image localhost/maya-arc-xmx:latest \
  --binary /opt/maya/build/maya-qwen4-sycl \
  --extra-args "--gpus 0 --ple-ram --mtp --mtp-quant w4 --mtp-steps 2"
```

---

## Generic Intel Arc Xe2 Compose & Environment Guide (`Qwen4-35B-A3B` / `DeepSeek-V4.1-Flash`)

This fork explicitly supports **Qwen4-35B-A3B (`maya-qwen4-sycl`)** and **DeepSeek-V4.1-Flash (`maya-ds4`)** on Intel Arc Xe2 (Battlemage: B570 / B580 / Pro B60 / Pro B70 / multi-GPU). Model- and GPU-agnostic templates and the complete Xe2 SYCL environment variable reference live under `example/`:

- Unified Podman Compose template (`MAYA_ENGINE=qwen4` or `ds4`): [example/compose.yml](./example/compose.yml)
- Configuration guide & `.env` template: [example/example.env](./example/example.env)
- Hardware tuning notes & Xe2 SYCL environment variable reference: [example/README.md](./example/README.md)

---

## Acknowledgements

- **[mw00/project-maya](https://github.com/mw00/project-maya)** upstream for the multi-GPU inference engine and DeepSeek-V4.1 / Qwen4 foundations.
- **[kusuriya-labs/shelf](https://github.com/kusuriya-labs/shelf)** for the EXL3-INT8 (`mul24`) quantization and inference design concept behind the Xe2 EXL3-INT8 backend.
- **[15yen/xolotl-ds41-rtx5090-opt](https://github.com/15yen/xolotl-ds41-rtx5090-opt)** for the asymmetric DSpark VRAM budgeting (`DS4_DRAFT_VRAM`), VRAM routing-prior (`DS4_ROUTE_PRIOR`), and DeepSeek-V4.1-Flash RAM-offload optimization insights.
- **[exllamav3](https://github.com/turboderp-org/exllamav3)** and **[ISTA-DASLab](https://github.com/IST-DASLab)** for the EXL3 / QTIP trellis quantization foundations.
