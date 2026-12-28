# Intel Arc Xe2 (`maya-xe2`) Compose Example & Environment Variable Reference

This directory provides a **model-agnostic, GPU-agnostic** Podman Compose template for running the two explicitly supported Intel Arc Xe2 (Battlemage: Arc B570 / B580 / Pro B60 / Pro B70 / multi-GPU) engines in this fork:

- **`MAYA_ENGINE=qwen4`** — Qwen4-35B-A3B (`maya-qwen4-sycl`)
- **`MAYA_ENGINE=ds4`** — DeepSeek-V4.1-Flash (`maya-ds4`)

## Quick Start (`podman compose`)

```bash
cp example/compose.yml ./compose.yml
cp example/example.env ./.env
# Edit `.env` to select MAYA_ENGINE, local paths, and GPU/RAM options for your machine
podman compose up -d
podman compose logs -f
```

- **WebUI**: `http://127.0.0.1:8080/`
- **OpenAI / Anthropic API**: `http://127.0.0.1:8080/v1`

---

## Hardware Tuning Guide (What to Adjust in `.env`)

Because Xe2 cards span **10 GB (B570)**, **12 GB (B580)**, **24 GB (Pro B60)**, **32 GB (Pro B70)**, and heterogeneous multi-GPU setups, tune the following knobs in `.env` for your system:

### When running `MAYA_ENGINE=qwen4` (Qwen4-35B-A3B)
- **Single 10–12 GB GPU (e.g. Arc B570 / B580)**:
  - Set `MAYA_GPUS=0`, `QWEN4_ALLOW_RAM_OFFLOAD=1`, `QWEN4_CPU_COLD_EXPERTS=auto`, `QWEN4_PLE_RAM=0` (SSD stream PLE), `QWEN4_MTP_QUANT=w4`, and `QWEN4_KV_QUANT=i4` if using long context.
- **Single 24–32 GB GPU (e.g. Arc Pro B60 / B70)**:
  - Model fits 100% in VRAM (`QWEN4_ALLOW_RAM_OFFLOAD=0`). On 64–96 GB RAM hosts, set `QWEN4_PLE_RAM=1` for fastest PLE lookup; set `QWEN4_PLE_RAM=0` to keep host RAM usage low.
- **Multi-GPU (e.g. 24–32 GB + 12 GB)**:
  - Set `MAYA_GPUS=1,0` (or `0,1`) and set `QWEN4_LAYERS_PER_GPU` summing to `40` in proportion to each GPU's VRAM (e.g. `4,36` or `28,12`).

### When running `MAYA_ENGINE=ds4` (DeepSeek-V4.1-Flash EXL3-INT8)
- **Single GPU + System RAM Offload**:
  - Set `MAYA_GPUS=0`, leave `DS4_SPLIT=` empty, set `DS4_EXL3_RAM_PIN=1` and `DS4_EXL3_RAM_GB` to roughly `host_RAM - 12 GB` (leave room for OS, embedding table, and runtime).
  - If your card has tight VRAM (10–24 GB), start with `DS4_DSPARK=none` or cap drafter experts via `DS4_DRAFT_VRAM` (e.g. `80,56,44` uses ~3.8 GB VRAM instead of ~7.4 GB when paired with a 43-layer `expert-profile.bin`).
- **Multi-GPU (e.g. secondary GPU + high-bandwidth streaming GPU)**:
  - Set `MAYA_GPUS` and `DS4_SPLIT` (sum = `40`) so early layers stay 100% resident on the secondary GPU while the high-bandwidth / PCIe Gen5 GPU handles streaming layers and `DS4_DRAFT_GPU`.
  - Keep `DS4_ROUTE_PRIOR=0` for 100% unbiased exact routing (values like `0.3` severely distort expert selection on partial-VRAM setups and can cause grammar degradation or tool-call loops).
- **Narrow PCIe or AVX-512 Host CPU**:
  - If PCIe bandwidth is narrow (e.g. Gen4 x4) or the host has AVX-512, try `DS4_THREADS=on` with `DS4_SYNC_CPU_N=1..2` to offload the lightest streamed experts to the CPU in parallel.
- **Text-only (no Vision downloaded)**:
  - Point `MAYA_PACK` to your `pack-novision` directory and set `MAYA_VISION=0`.

---

## Xe2 SYCL Environment Variables Reference

### 1. Common Intel oneAPI / SYCL Variables

| Variable | Default | Description |
| :--- | :---: | :--- |
| `ONEAPI_DEVICE_SELECTOR` | `level_zero:gpu` | Selects Level Zero GPU device(s) exposed to SYCL (`level_zero:gpu` for all, `level_zero:0` for GPU 0 only). |
| `MAYA_SYCL_MULTI_DEVICE` | `0` (`1` for multi-GPU) | Enables multi-device SYCL runtime initialization across multiple Arc GPUs. |
| `SYCL_CACHE_PERSISTENT` | `1` | Caches compiled IGC/Level Zero kernel binaries across restarts (`MAYA_SYCL_CACHE_DIR`). |

### 2. Qwen4-35B-A3B (`maya-qwen4-sycl`) Variables

| Variable | Default | Description |
| :--- | :---: | :--- |
| `MAYA_PLE_THREADS` | `16` | Worker threads for NVMe SSD `pread` streaming of `ple_ngram.bin` (when `--ple-ram` is off). |

*(All other Qwen4-35B-A3B options are passed as CLI flags by `example/compose.yml` from `QWEN4_*` keys in `.env`; see root [README.md](../README.md#added-cli-options) for the full CLI reference.)*

### 3. DeepSeek-V4.1-Flash (`maya-ds4`) — Xe2 ESIMD / XMX Kernel Toggles (`src/sycl/ds4_sparse_attn_xe2.cpp`)

| Variable | Default | Description |
| :--- | :---: | :--- |
| `DS4_SYCL_XMX_ATTN` | `1` | Native Xe2 ESIMD XMX BF16 Prefill Sparse Attention (with fused inverse-RoPE + FP8 rounding + `c.o16` store when `DS4_PROMPT_FAST=1`). |
| `DS4_SYCL_XMX_ATTN_DEC` | `1` | Native Xe2 ESIMD XMX BF16 Decode Sparse Attention (`T <= 8`). |
| `DS4_SYCL_Q8_ROWS` | `1` | Xe2 ESIMD `Q8_0` row dequantization (`F16` / `BF16`) feeding oneMKL Prefill GEMM. |
| `DS4_SYCL_Q8_QUANT` | `1` | Xe2 ESIMD per-32 `Q8_0` activation quantization for Decode `Q8_0` GEMV. |
| `DS4_SYCL_Q8_MV` | `1` | Xe2 ESIMD `dp4a` `Q8_0` GEMV for Dense projections and `lm_head`. |
| `DS4_SYCL_Q8_GEMM` | `0` | *(Experimental, opt-in)* Direct Xe2 ESIMD `Q8_0` tiled GEMM (`Q8_0` dequant + oneMKL is faster on Prefill). |
| `DS4_SYCL_HC_MSN` | `1` | Xe2 ESIMD fused Hyper-Connection `hc_msn` (`RMSNorm + Sinkhorn + mix + pre-norm + Q8 quant`). |
| `DS4_SYCL_COMB_POST` | `1` | Xe2 ESIMD fused MoE `combine + hc_post` epilogue. |
| `DS4_SYCL_WO_HC_POST` | `1` | Xe2 ESIMD fused `wo_b` `Q8_0` GEMV + `hc_post` epilogue. |
| `DS4_SYCL_SH_GU_Q8` | `1` | Xe2 ESIMD `KS=2` fused Shared Expert `gate + up + SwiGLU + Q8 quant`. |
| `DS4_SYCL_GRAPH` | `0` | *(Experimental, opt-in)* SYCL `command_graph` static capture for Decode subgraphs (kept off by default due to Level Zero graph-boundary wait + `finalize()` overhead on Xe2). |

### 4. DeepSeek-V4.1-Flash (`maya-ds4`) — PCIe Streaming, RAM Pinning & Routing (`src/ds4/ds4_model.cu`)

| Variable | Default | Description |
| :--- | :---: | :--- |
| `DS4_EXL3_RAM_PIN` | `0` | Pre-pin offloaded EXL3 experts in host RAM (prioritizing main-layer experts ahead of cold MTP experts) for zero-repack async H2D DMA. |
| `DS4_EXL3_RAM_GB` | auto | Cap in GB for `DS4_EXL3_RAM_PIN` pinned host RAM chunks (set to roughly `host_RAM - 12 GB`). |
| `DS4_SYNC` | `0` | Synchronous per-layer GPU decode pipeline (enables `DS4_SYNC_PCIE` and Xe2 fused decode paths). |
| `DS4_SYNC_PCIE` | `0` | Enable PCIe ring-buffer streaming and async H2D/compute overlap on the `DS4_SYNC=1` decode path. |
| `DS4_SYNC_CHUNK` | `4` | Number of streamed experts batched per async H2D/compute chunk when `DS4_SYNC_PCIE=1`. |
| `DS4_SYNC_CPU_N` | `0` | Number of lightest offloaded experts per layer run concurrently on the CPU AVX-VNNI/AVX-512 lane alongside `DS4_SYNC_PCIE=1` (`0` = GPU-only streaming). |
| `DS4_SYNC_CPU_MAX_TOK` | `4` | Maximum token multiplicity per expert eligible for `DS4_SYNC_CPU_N` CPU offload. |
| `DS4_SYNC_PROF` | `0` | Print per-phase GPU timing breakdown on the `DS4_SYNC=1` path for profiling. |
| `DS4_FAT_ROWS` | `96` | Prefill row threshold switching EXL3 experts from XMX `mul24` (`M=16`) to fused FP16 dequant (`reconstruct_rows_fused_t`) + oneMKL GEMM. |
| `DS4_SPLIT` | auto | Explicit layer split across `--gpus` (comma-separated layer counts summing to `40`). |
| `DS4_CHUNK_MIN` | `512` | Minimum prompt tokens for 1-pass `layer_chunk` prefill (set `32` to avoid duplicate PCIe streaming on short prompts). |
| `DS4_PROMPT_PICK` | auto | Prefill path selection policy (e.g. `length:32` paired with `DS4_CHUNK_MIN=32`). |
| `DS4_PROMPT_FAST` | `0` | Enable fused `fo` FP16 epilogue inside `sparse_attn_xmx_bf16` during Prefill (reduces FP32 `c.o` DRAM traffic). |
| `DS4_DRAFT_GPU` | auto | GPU ordinal holding DSpark/MTP drafter blocks. |
| `DS4_DRAFT_VRAM` | uncapped | Comma-separated per-block VRAM expert caps for MTP 0..2 (e.g. `80,56,44` to fit DSpark alongside RAM-pinned main experts). |
| `DS4_ROUTE_PRIOR` | `0` | Routing prior favoring VRAM-resident experts during `DS4_SYNC=1` decode (`0` = unbiased exact routing, strongly recommended; values >= `0.1` degrade reasoning/grammar and can induce loops when most experts are offloaded; Prefill always stays unbiased). |
| `DS4_HC_INV_REUSE`, `DS4_EG_RANDOM`, `DS4_FIN_FOLD`, `DS4_KV_ONE`, `DS4_DECODE_TRIM`, `DS4_ROUTE_FUSE` | — | Upstream `maya-ds4` decode fusion / fast-path flags (set `1` / `15` / `2` as shown in `example.env`). |
| `DS4_EG_LATE` | `1` | Overlap each Engram table's reads with the layers before its Engram layer instead of waiting for all tables at chunk start. |
| `DS4_ENGRAM_PREFETCH` | `0` | Prefetch Engram rows ahead of consumption into the row cache (supported on single-GPU and multi-GPU chunk-major prefill). Keep `0` by default: direct late reads + `DS4_ENGRAM_THREADS=64` + cache are faster than prefetch for both FP8 and Q6_K Engram in cold 16K benchmarks. |
| `DS4_ENGRAM_PREFETCH_CHUNKS` | `-1` | Prefetch window in chunks (`-1` auto: whole prompt when it fits the cache budget, else bounded; `0` whole prompt). |
| `DS4_PROMPT_EG_AHEAD` | `1` | Read ahead the next chunk's Engram rows for multi-chunk prompts. |
| `DS4_ENGRAM_THREADS` | `64` | Engram reader threads (Linux queue depth for random row reads; scale with NVMe queue depth). |
| `DS4_ENGRAM_CACHE_MB` | `512` | Engram row-cache budget in MB (`0` disables). |
| `DS4_EG_DEDUP`, `DS4_EG_ZONE_KB`, `DS4_EG_SORT_MODE` | `1`, `1`, auto | Sort/deduplicate Engram reads by file offset; `EG_ZONE_KB` groups nearby rows into one `pread` (keep small, e.g. `1`–`4` KiB, to avoid over-reading sparse tables). |
| `DS4_IO_QD` | `64` | Windows IOCP queue depth for streamed reads (on Linux the Engram reader threads provide the queue depth). |
