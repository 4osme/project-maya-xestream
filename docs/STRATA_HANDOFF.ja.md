# Strata (`Niko1221/Strata`) 比較と採用候補 — Qwen4-35B-A3B / Arc B70

対象: <https://github.com/Niko1221/Strata> `main` (v0.2.28 / engine 0.1.74, MIT)
比較した我々のツリー: `own/qwen4-battlemage` = 0046 (`fed83d35`) + 0047 (本メモと同時に作成)
参照した Strata 側ドキュメント: `docs/INTEL.md`, `docs/INTEL_ARC.md`, `docs/INTEL_INT8_EXPERTS.md`,
`docs/GDN_CONTRACT.md`, `docs/QWEN4_35B.md`, `docs/DETAILS.md`, `docs/QSAROWS.md`,
`engine/sycl/src/prefill/*`

Strata は llama.cpp 系の別エンジン (GGUF pack、prompt path、server を持つ)。コードの移植ではなく
**ロジックの比較**として読んだ。以降の「Strata の数値」はすべて上記ドキュメント内の測定値で、
我々の数値とは環境が違う (混同しないこと)。

---

## 0. まとめ

| 項目 | 判断 | 根拠 |
| --- | --- | --- |
| 融合 int8 DPAS expert (重みをレジスタでデコード) | **既に同等。移植不要** | Strata の `esimd_moe.dp.cpp` と我々の `fused_swiglu_quant_indirect` は同じ構造 (重みデコードを M 行で amortize、16 出力行/thread、SLM に codebook) |
| ragged M-tile / expert 行のグループ化 | **既に同等** | 我々は `rows>4` を 1 バケットにまとめ indirect job list で 1 カーネル。Strata は 16 expert/group で 4 launch |
| prefill chunk を 2048 に | **採用 (実測 +10.8%)** | §2 |
| PLE (n-gram) SSD read の並列化 | **採用・実装済み (0047)** | cold で 6.0× (§3) |
| PLE を layer0 とオーバーラップ | **次に採用** | Strata: 2,184-token prompt 784→825 tok/s (PR #374) |
| HC (hyper-connection) のパス融合 | **採用候補 (最大の残り)** | prefill 23%, decode 34% (§5.1) |
| decode router の host 往復除去 | **採用候補 (decode +10% 以上)** | decode の 12.3% が D2H 同期 (§5.2) |
| int8 expert の「行数クロスオーバー」 | **chunk 4096 を試すときだけ要検証** | §5.3 |
| XMX prompt attention / grouped XMX / GDN_XE | **採用しない (B70 で負け)** | §6 |
| KV int8 (fp16 scale/64) と k8v4/q4_0 | **現状維持 (我々は int8 + fp32 scale/head)** | §5.5 |

---

## 1. 測定の来歴

- GPU: **B70 単体** (`ONEAPI_DEVICE_SELECTOR=level_zero:0`)、layer split なし。
- モデル: `/models/qwen4-35b-xmx` (read-only, `/pack`)、`--xmx-dot subbyte`、`--no-mtp` (decode の項だけ別記)。
- プロンプト: 合成トークン `1..4096`、`--context 8192`、`--generate 32`、`--profile`。
- プロファイル値は `--profile` の per-call 平均 (batch 1024 → 4 calls、batch 2048 → 2 calls)。
  「1024 rows あたり」に正規化して比較している。
- PLE の cold は `posix_fadvise(POSIX_FADV_DONTNEED)` で `ple_ngram.bin` (40.96 GB) のページキャッシュを
  落として再現した (§3 の再現コマンド)。

---

## 2. prefill chunk 2048 (実測 +10.8%)

`--prefill-batch 1024` → `2048` の比較。QSA/GDN の状態は同じで、チャンク幅だけが違う。

| stage (ms / 1024 rows) | chunk 1024 | chunk 2048 | 差 |
| --- | ---: | ---: | ---: |
| moe | 93.18 | 77.69 | −16.6% |
| qsa | 61.06 | 49.42 | −19.1% |
| gdn | 36.94 | 36.54 | −1.1% |
| hc_a | 34.87 | 33.32 | −4.5% |
| hc_m | 31.79 | 30.18 | −5.1% |
| att_proj | 29.57 | 28.03 | −5.2% |
| o_proj | 11.98 | 11.25 | −6.1% |
| ple (warm) | (cold 1705.75 で相殺) | 9.98 | — |
| router | 5.85 | 5.20 | −11% |
| head / embed | 1.11 | 1.46 | — |
| **合計 (PLE 除く)** | **306.36** | **273.20** | **−10.8%** |

- 全体 (PLE warm、ページキャッシュを温めた再測): **3231.8 tok/s (chunk 1024) → 3614.9 tok/s (chunk 2048)、+11.9%**
  (4096-token prompt、`--generate 32 --no-mtp`、全体 1238.25 → 1117.97 ms)。per-call の profile を
  1024 rows に正規化すると 309.56 → 279.49 ms (**−9.7%**)。
  最初の比較で chunk 1024 が 407.7 tok/s だったのは PLE が cold だったためで、chunk 幅の効果ではない。
- 効く理由は 2 つ:
  1. **MoE は expert 重みの帯域律速**。1024 rows × 8 routes = 8192 row-assignment、256 expert で
     32 rows/expert、重みは 1 chunk で 1 回読む。chunk を倍にすると **token あたりの重み転送が半減**する
     (swiglu 実測 0.0477 → 0.0392 ms/row、down 0.0209 → 0.0167)。
  2. **QSA の行あたり効率**。総 attention 仕事量はほぼ同じだが、2048 行/chunk の方がタイル効率が良い
     (−19.1%)。
- VRAM (B70 単体, ctx 8192): `scratch` 716.6 MiB → **1420.0 MiB**、accounted 25.06 → 25.76 GB、
  残り 7.6 → 6.9 GB。chunk 幅のコストは scratch にほぼ比例する。
- 上流の上限は `xmx::max_indirect_rows = 2048` (`src/sycl/xmx_quant.hpp:99`)。`--prefill-batch 4096` は
  現状エラーになる。4096 を試すにはこの定数 + `DeviceRoute` の `static_assert` + scratch サイズの
  見直しが要る (Strata の B70 既定は 4096、24GB 以上なら 8192 borrow)。
- **注意 (parity)**: chunk 幅は 2048 token 以下の prompt では **ビット一致**する (1024-token prompt で
  chunk 16/256/512/1024 のうち WY 経路同士は同一。16 は後述の FP32 GDN 閾値で別経路)。
  2048 token を超えると QSA の sparse selection が効き、`qsa_select_blocks_q8` は rows>4 のとき
  **chunk の最終行 1 本の idx_q で 4-token block を top-512 (2048 token) 選択**し、chunk 内の全行が
  その共通集合を見る (`src/sycl/qwen4_ops.cpp:1922-1966`)。したがって 4096-token prompt の
  chunk 1024 対 2048 は選択 block 集合が変わり、生成列も変わる (実測: 初回 token から相違)。
  Strata の 16K first-token KL 1.1e-2 と同じ種類の差で、速度 A/B としてのみ報告する。
- **既定 chunk を 16 → 256 に変更 (0048)**: `gdn_wy_chunk = 32` なので `--prefill-batch < 32` は GDN が
  FP32 参照経路になり、WY XMX の高速経路に入らない。旧既定 16 は probe (`tests/qwen4_sycl_probe.py`) の
  既定でもあった。1024-token prompt の実測 (B70、`--no-mtp`):
  chunk 16 = 273.9 / 32 = 621.2 / 64 = 1152.3 / 128 = 1908.6 / 256 = 2636.6 / 512 = 3225.5 /
  1024 = 3566.3 tok/s。chunk ごとの routing + submission が支配的なので、16 は 256 の **1/9.6**。
  256 の scratch は 189.0 MiB (1024 rows で 716.6 MiB、2048 rows で 1420.0 MiB) なので、1M KV 用の
  余白をほぼ食わない。2048 を既定にすると scratch 1.4 GB で、B70 に 10.2 GB KV を置く構成では
  足りなくなるため、既定は 256、長文で速度が欲しいときだけ明示的に上げる。

---

## 3. PLE (n-gram) SSD read の並列化 — 0047 で実装

### 何が問題だったか

`PleSsdReader::lookup_batch` (`src/sycl/qwen4_engine.cpp`) は **1 (token, head) ごとに 256 バイトの
`pread` を 1 本のスレッドで直列に発行**していた。1 token = 16 heads = 16 reads、4 KB/ token。
ページキャッシュに乗っていれば 1 read 0.6 µs で済むが、cold では 1 read あたりデバイス latency
(実測 136 µs) をそのまま待つ。さらに 256 B の read が 4 KB ページを 1 枚読むので **16 倍の read
amplification** がある。PLE は layer 1 の直前で同期実行なので、その間 GPU は完全に idle。

### 変更 (0047 / `7e43aece`, patch `0047-qwen4-parallel-ple-ssd-reads.patch`)

- token 連鎖 (`prev1`/`prev2`) だけを直列に計算して全 (r, head) のファイルオフセットを先に作る。
- 読み出しはスレッドに分割 (同じ fd への `pread` は thread-safe)。出力レイアウト・バイト列は不変。
- 既定のスレッド数は `clamp(4 × hardware_concurrency, 8, 32)`、`MAYA_PLE_THREADS` で上書き
  (`1` で旧挙動)。項目数 < 256 (decode の 1 token = 16 reads) ではスレッドを作らない。

### 実測 (chunk 2048、1 call = 2048 rows = 32,768 reads = 8.4 MB)

| threads | PLE cold ms/call | 4096-token prompt 全体 | PLE warm ms/call | warm tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 (旧) | 4461.79 | **407.7 tok/s** (10,032 ms) | 19.70 | 3569.6 |
| 8 | 562.21 | 1824.3 tok/s | 11.09 | 3623.3 |
| 16 | 352.25 | 2242.3 tok/s | 14.06 | 3602.9 |
| 32 | 264.76 | 2491.7 tok/s | 11.97 | 3620.4 |
| 既定 (この host = 32) | 270.52 | 2465.2 tok/s | 11.17 | 3622.8 |

- **cold: 408 → 2465 tok/s (6.0×)**、4096-token prompt が 10.03 s → 1.65 s。
- warm: PLE 19.7 → 11.2 ms/call (+0.8% 程度)。ホスト側の syscall 律速なので伸びは小さい。
- 生成トークン ID は threads=1/8/16/32 と変更前で **md5 完全一致**
  (`8faaf06e51c711801c87593b4f40b56b`)。数値経路は変えていない。

### 再現

```sh
cat > /tmp/ple_evict.c <<'EOF'
#define _GNU_SOURCE
#include <fcntl.h>
#include <unistd.h>
int main(int c, char** v) { int fd = open(v[1], O_RDONLY); return posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); }
EOF
gcc -O2 -o /tmp/ple_evict /tmp/ple_evict.c
/tmp/ple_evict /models/qwen4-35b-xmx/ple_ngram.bin
podman run --rm --device /dev/dri -v $PWD:/work -v /models/qwen4-35b-xmx:/pack:ro -w /work \
  localhost/ds4-arc:latest env ONEAPI_DEVICE_SELECTOR=level_zero:0 MAYA_PLE_THREADS=1 \
  ./build-sycl/maya-qwen4-sycl --pack /pack --tokens "$(seq -s, 1 4096)" --context 8192 \
  --generate 32 --prefill-batch 2048 --xmx-dot subbyte --no-mtp --profile
```

### 残り

- **次 chunk の PLE を現 chunk の計算中に読む** (Strata は「最初の chunk の PLE 行を layer 0 と並走」+
  短い first chunk で 784→825 tok/s)。今は layer 1 の直前で同期するので、cold では 265 ms の間
  GPU が遊ぶ。`run_chunk` の先頭で `std::async` して layer 1 で join すれば、cold でもほぼ隠せる。
- read を 4 KB に揃えて coalesce する / `preadv2` でまとめる余地はあるが、行がランダムなので
  まずは上記の overlap の方が効く。

---

## 4. chunk 2048 でのプロファイル (1024 rows あたり、PLE 除く 273.2 ms)

| stage | ms | 割合 |
| --- | ---: | ---: |
| moe | 77.69 | 28.4% |
| qsa | 49.42 | 18.1% |
| gdn | 36.54 | 13.4% |
| hc_a | 33.32 | 12.2% |
| hc_m | 30.18 | 11.1% |
| att_proj | 28.03 | 10.3% |
| o_proj | 11.25 | 4.1% |
| ple (warm) | 9.98 | 3.7% |
| router | 5.20 | 1.9% |
| head / embed | 1.46 | 0.5% |

decode (1 row/call、40 layers、ctx 4096、no-MTP) は **32.81 ms/call** (printed 29.4 tok/s):

| stage | ms/call | 割合 |
| --- | ---: | ---: |
| hc_a | 5.61 | 17.1% |
| moe | 5.69 | 17.3% |
| hc_m | 5.59 | 17.0% |
| att_proj | 5.06 | 15.4% |
| router | 4.04 | 12.3% |
| o_proj | 2.14 | 6.5% |
| gdn | 1.62 | 4.9% |
| head | 1.48 | 4.5% |
| qsa | 1.38 | 4.2% |

→ prefill の主戦場は MoE、decode の主戦場は **HC (34%) と router (12%)**。Strata の B70 の数字
(40K prompt の GPU timeline: expert dequant 15.7% / expert GEMMs 23.4% / prompt attention 19.2% /
host grouping 6.5% / QSA select 6.8% / DeltaNet 5.8%) と同じく、MoE と attention が上位。

---

## 5. Strata にあって我々に無いロジック

### 5.1 HC (hyper-connection) のパス融合 — prefill 23%、decode 34%

Strata は `engine/sycl/src/prefill/bmg_gdn_residual.hpp::write_norm` で
**post-mix (`x = fma(bo, sc, r)`, `sc = 2·sigmoid(inj/HC)`)、rmsnorm、bf16 hi/lo 書き出しを 1 カーネル**
にまとめている (`gr_write_norm_rs_kernel` と同じ足し順)。

我々の `run_hc_lowrank` + `hc_pre_mix` は 1 ブランチあたり
`rmsnorm_and_quantize → down GEMM → hc_silu_div_bf16 → up GEMM → hc_pre_mix` の 5 カーネルで、
`hc_width = 8192` の fp32 バッファを 3〜4 回読み書きする。

- prefill (1024 rows): 1 branch で概算 210 MB/branch/layer (rmsnorm 59 MB + up 出力 33.5 MB +
  pre_mix の read/write 110 MB)。40 layers × 2 branches で **16.8 GB / 1024 tokens**。
  仮に 600 GB/s で 28 ms が下限、実測は 63.5 ms (chunk 2048 換算 33.3 + 30.2)。
- decode (1 row): 5 launch × 40 layers × 2 branches。1 launch あたり ~28 µs の **launch latency 律速**
  で 11.2 ms。計算量 (4.2 MFLOP/branch/layer) ではない。

筋の良い順:
1. **up GEMM の epilogue に `hc_pre_mix` を融合**する。`hc_delta` (rows×8192 fp32) の write→read を
   消せる。1 branch あたり ~67 MB/1024 rows、両 branch で ~9 ms/1024 rows。
2. decode は **1 row 用の HC チェーンを 1〜2 カーネルにまとめる** (rmsnorm+quant+down を 1 つ、
   silu+up+pre_mix を 1 つ)。Strata の `write_norm` はこの方向。decode が 11.2 ms → 4 ms なら
   **29.4 → 34 tok/s**。
3. `hc_fp` を fp32 で持たず bf16 にするのは数値影響が読めないので最後 (要 KL 比較)。

### 5.2 decode router の host 往復 — decode 12.3%

`select_experts` の直後に `(rows == 1 ? lane.compute : lane.copy).memcpy(host_pick, selection, ...)` を
投げ、`pick_ev.wait_and_throw()` で **毎 layer ホストが待つ** (`qwen4_engine.cpp:1572-1639`)。
この待ちが `router=4.04 ms/call` の実体で、40 layers で 101 µs/layer。GPU 側の router kernel
(256×2048 の matvec + top-8) は本来 10 µs 程度。Wave 構築がホストにあるため。

Strata は decode の plan をデバイス側に持つ (`resident_plan`、decode は residency table を GPU が読む)。
我々も **選択 ID をデバイスに置いたまま wave を組む** (job list を GPU で書く) か、
少なくとも **2〜4 layer 分の選択をまとめて 1 回の D2H で取る** (pipelining) だけで待ちが消える。
見込み: decode +8〜12%。

### 5.3 MoE の int8 / FP16 クロスオーバー (chunk 4096 を試すとき)

Strata の B70 実測: 融合 int8 expert chain は **expert あたり ~130 rows まで** 優位
(60 rows で 1.4〜1.9×、194 rows で 1.03×)。chunk 192 の行数は chunk/8 に比例するので、
chunk 2048 → 64 rows/expert (まだ int8 有利)、chunk 4096 → 128 rows/expert (境界)。
我々が chunk 4096 に上げるときは `--xmx-dot subbyte` と `--xmx-dot bf16` の A/B を同時に取る。

### 5.4 PLE と layer0 のオーバーラップ / short first chunk

§3 の残り。Strata: 「最初の chunk の PLE 行を layer 0 と並走」「PLE reader を 64 threads に」
「cache に全 expert が載るときは最初の chunk を 256 tokens にして GPU を先に動かす」
(2,184-token prompt 784 → 825 tok/s)。我々は PLE が layer 1 固定・同期。

### 5.5 KV / 長文 (Qwen4-35B, 3×V100 の実測)

- Qwen4 は full attention 10 層だけが KV を持つ (2 KV heads × 256)。per token 20,480 B (fp16)、
  10,560 B (int8/fp8、64 値に fp16 scale 1 個)、8,160 B (k8v4)、5,760 B (q4_0)。
- **int8 が prompt processing 最速** (32K で 3,604 対 fp8 2,841 tok/s)。KL (fp16-KV 基準):
  int8 0.0070 / fp8 0.0080 / k8v4 0.0101 / q4_0 0.0113。我々は int8 + fp32 scale/head なので同等以上。
  `AGENTS.md` の「FP8 (Q8_0)」は名前の混線で、ggml の Q8_0 は int8。
- 1M: 1,048,576 cells、pinned K/V 3.09 GiB、1,035,830-token prompt で needle 正解
  (新規 560,694 tokens を 2,883 tok/s、decode 110 tok/s)。我々の 34/6 split + 1M の設計と整合。
- `KV_PREFETCH` (次 layer の prefix upload を別 stream で先行): 32K +5.3%、64K +4.1%。
  VRAM に KV を置く我々には不要だが、`--allow-ram-offload` を併用する構成では参考。

### 5.6 Vision を CPU 常駐にする (VRAM 860 MiB の節約)

Strata は mmproj (0.9 GB, BF16) を **CPU に常駐**させ、916 MB RSS・1.0 s/枚・VRAM 0 で動かしている。
我々は `vision=860.5 MiB` を GPU0 に常駐。1M KV + 34/6 split でマージンを稼ぎたいときに、
vision を CPU 側 (あるいは B580 側) へ移す選択肢はある。`AGENTS.md` の VRAM 台帳を変える判断なので、
速度ベンチの段階で必要になったら。

### 5.7 server: prefill 中の decode 混在 (Strata の既知の弱点)

Strata 自身が「最大の未解決」と書いている: 1 reader + 3 writers で writers が 9〜33 tok/s まで落ちる。
`STRATA_PIPED_CONCURRENT=1` で 29〜47 tok/s まで戻すが、根本は **chunked prefill + decode window**
(SGLang/vLLM 型) が無いこと。我々の API サーバでも同じ現象が出るはずなので、
`--prefill-batch` を大きくするほど「1 リクエストの prefill が他を止める」時間も伸びる。
chunk 2048 を既定にするなら、同時に decode を挟む仕組みか、chunk を小さく切る policy が要る。

---

## 6. B70 で負けたので採用しない

| Strata のスイッチ | B70 実測 | 判断 |
| --- | --- | --- |
| grouped XMX expert launch (`STRATA_PF_XMX=1/2`) | 11〜15% 遅い | 我々の indirect fused の方が良い |
| joint_matrix prompt attention (`STRATA_PROMPT_ATTN_XMX=1`) | 4,095 prompt 1,258 → 952 tok/s (−24%) / `=32` 913 | 触らない |
| prompt GDN sub-group recurrence (`STRATA_GDN_XE=1`) | 1,251 → 1,207 (−3.5%) | 我々は WY 経路 |
| DeltaNet per-key-head (`STRATA_GDN_KEYHEAD=1`) | −8% | 同上 |
| int8 expert group 24/32 | 効果なし | 我々の 1 bucket 方式で十分 |
| DMA batch (`STRATA_DMA_BATCH`) | submission −83%、転送 −1.3%、t/s 変化なし | 不要 (hot expert のみ) |
| prefill head alias | 8 GB カード向け | B70 32 GB では不要 |

参考: `STRATA_ATTN_RS=2` (QSA prompt attention の確率レイアウト、bit-exact な variant) は +0.9%。
我々の QSA のレイアウトを触るときの候補。

---

## 7. GDN 契約の照合 (correctness cross-check)

Strata の `GDN_CONTRACT.md` は CUDA リファレンスを FP64 oracle で監査した契約。我々の
`maya-qwen4-gdn-test` は自前リファレンスとの一致 (rel_O 0.26〜0.41%、rel_S 0.14〜0.36%) を見ているが、
**外部契約との突き合わせ**として以下を確認する価値がある (バグではなく、pack 変換側の規約確認):

- `S=128`, `HK=16`, `HV=48`, `VPK=3`, `C = 2·HK·S + HV·S = 10240`。
- **value head `vh` は key head `vh % HK` を使う** (`vh / 3` ではない。FLA は逆なので adapter が要る)。
- conv は 4 tap、**tap 3 が現在トークン**、`history` は直前 3 個の raw `qkv`。
- `state` は `[S=128][HV=48][S=128]`、`o` は更新後の state を使う、`y16` は fp16 で 6144 列のみ書く
  (pad 64 列は sentinel のまま)。
- 数値 tier: chunked FP32 は「同じ再帰・加算順だけ違う」で floor 2e-3 (出力) / 1e-4 (state)。
  我々の WY 経路もこの枠で比較できる。

---

## 8. 検証コマンド

```sh
# build
podman run --rm -v $PWD:/work -w /work localhost/ds4-arc:latest bash -lc \
  'cmake --build build-sycl --target maya-qwen4-sycl maya-qwen4-gdn-test maya-qwen4-qsa-test maya-xmx-quant-test -j$(nproc)'

# bench (B70 only, chunk 2048)
podman run --rm --device /dev/dri -v $PWD:/work -v /models/qwen4-35b-xmx:/pack:ro -w /work \
  localhost/ds4-arc:latest env ONEAPI_DEVICE_SELECTOR=level_zero:0 \
  ./build-sycl/maya-qwen4-sycl --pack /pack --tokens "$(seq -s, 1 4096)" --context 8192 \
  --generate 32 --prefill-batch 2048 --xmx-dot subbyte --no-mtp --profile

# 参照テスト
podman run --rm --device /dev/dri -v $PWD:/work -w /work localhost/ds4-arc:latest \
  env ONEAPI_DEVICE_SELECTOR=level_zero:0 ./build-sycl/maya-qwen4-gdn-test
podman run --rm --device /dev/dri -v $PWD:/work -w /work localhost/ds4-arc:latest \
  env ONEAPI_DEVICE_SELECTOR=level_zero:0 ./build-sycl/maya-qwen4-qsa-test
podman run --rm --device /dev/dri -v $PWD:/work -w /work localhost/ds4-arc:latest \
  env ONEAPI_DEVICE_SELECTOR=level_zero:0 ./build-sycl/maya-xmx-quant-test --subbyte
```

---

## 9. 次のアクション (優先順)

1. **chunk 既定 256 は実装済み (0048)**。長文でさらに欲しいときは `--prefill-batch 2048` (+11.9% 実測、
   scratch 1.4 GB)。同時に §5.7 の decode 混在を検討。
2. **HC 融合** (§5.1): up GEMM epilogue に pre_mix。見込み −8〜10% (prefill)、decode は launch 集約で
   +10% 前後。128 token の bit 一致を確認しながら進める。
3. **decode router の D2H 除去** (§5.2): 見込み decode +8〜12%。
4. **PLE の次 chunk prefetch** (§5.4): cold の 265 ms を隠す。
5. **chunk 4096 の可否** (§2, §5.3): `max_indirect_rows` / scratch / VRAM を見積もり、int8 対 bf16 を A/B。

---

## 付録: Strata 側の測定値 (環境が違うので参考)

- Qwen4-35B-A3B, 3×V100-PCIE-16GB, Q4_K_M, layer split 12/14/14, `--kv fp16`:
  chat decode 100.6〜104.3 tok/s、4K prompt 2,550〜2,626 tok/s、16K 4,490〜4,756 tok/s。
- MTP (`--spec 4`): acceptance 40.3%、2×V100 で chat +15%、agent +27%、4K prompt −4%、16K −7%
  (「decode 寄りの仕事は勝つ、長い prompt は verify 分だけ数 % 負ける」)。
- 8 slots × 256K (合計 1M) で aggregate decode 200.2 tok/s、per stream 24〜51 tok/s。
- 8 slots × 256K (合計 2M) で 4 streams 145〜181 tok/s (62〜75/stream)。
- vision (CPU 常駐): 0.9 GB mmproj、916 MB RSS、1.0 s/枚、VRAM 0。
