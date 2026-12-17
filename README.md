# Qwen4-35B-A3B on 1× RTX 3090 (24 GB) — Wave 2.5 Reproducible Recipe & Benchmark Hub

![NVIDIA RTX 3090 24 GB — Qwen4-35B-A3B Wave 2.5 Hero](assets/rtx3090-wave2-hero.png)

> **Release:** `Wave 2.5` · **Date:** `2026-12-17` · **Hardware:** 1× NVIDIA GeForce RTX 3090 24 GB (`sm_86`, Ampere GA102, 936 GB/s GDDR6X)
> **Track A (Solo / 256K / GPU Vision):** [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) `v2.1` (`40c0f48d`) + [`patches/qwengine_v21_sm86_opt8.patch`](patches/qwengine_v21_sm86_opt8.patch) on untouched [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4)
> **Track B (8-Slot 32K Production Server):** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.33` (`4f07a6b1`, `STRATA_RTX30_Q4_EXACT=1` + `128K` Shared Paged KV & CoW + `--prefill 4096` + `mlock` PLE) on [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ4_XS`) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`q4sel`)

Reproducible builds, custom `sm_86` CUDA/PTX kernel patches, launch configs, deterministic 41-point intelligence evaluations, and **10,000-client adversarial torture receipts** pushing **Qwen4-35B-A3B** on a **single 24 GB RTX 3090** to:
- **Track A (`qwengine v2.1 sm_86 opt8`):** **`39/41` verified intelligence** (`10/10` Code, `14/16` IQ, `6/6` Tool, `4/4` JSON, `3/3` Vision, `2/2` LongCtx, `0` loops, `9/9` FP64 CUDA unit tests), **`792.1` coding-chat Turn-1 / `487.4` Turn-2**, **`7,374 tok/s` `pp4096`** / **`7,073` `pp16384`** / **`6,373` @ 159K (`24.9s` cold, `119 ms` warm)**, **full 256K `k8v8` context + 61–75 ms GPU Vision** (`opt2` also retained: `422.4` code / `598.2` strict JSON, `830 GB/s = 88.7%` GDDR6X peak).
- **Track B (`Strata v0.2.33` SharedKV 128K + CoW + `pf4096` + `mlock`):** **`5,734.7 tok/s` cold prefill @ 27.7K** (**`+80.5%`** over Wave 2 prod `3,178 tok/s`!), **`307.1 tok/s` solo quick-fire (`131 ms` TTFT, `+10.0%`)**, **`391.0 agg tok/s` @ 16u (`7.86 s`)**, **8 concurrent 32K slots with `10,240/10,240` experts 100% VRAM resident (`833 MiB` free post-sweep)**, **`36/40` (`10/10` Code, `0` loops)**, and **`10,000 / 10,000` chaos + `75/75` jagged (`c=1..32`) + `8/8` greedy bit-exact PASS @ `65.0 °C` max**.

---

## 1. Wave 2.5 vs. Wave 2 vs. Wave 1 — Verified Progression

| Metric | Wave 1 (`Strata v0.2.27`) | Wave 2 (`opt2` / `Strata b8`) | **Wave 2.5 Track A (`qwengine opt8`)** | **Wave 2.5 Track B (`Strata ShKV128K`)** |
|---|---:|---:|---:|---:|
| **Intelligence (`eval_qwen4.py`)** | `37–38/41` (`9–10/10` Code) | `37/41` (`10/10` Code) | **`39/41` (`10/10` Code, `14/16` IQ!)** | **`36/40` (`10/10` Code, 0-ULP exact)** |
| **Coding-Chat Turn-1 / Turn-2** | `451 tok/s` peak | `685.5 / 394.4 tok/s` | **`792.1 / 487.4 tok/s` (`+76%` vs W1)** | — |
| **Code / Strict JSON Decode** | `342.9 / 473.8 tok/s` | **`422.4 / 598.2`** (`opt2`) | `343.0 / 531.3` (`opt8`) · **`422.4/598.2` (`opt2`)** | `363.8 / 508.6 tok/s` |
| **Cold Prefill (`pp4096` / `16K` / `159–163K`)** | `4,324 / — / 3,848` | `7,286 / 6,993 / 6,281` | **`7,374 / 7,073 / 6,373 tok/s`** | **`5,735` (27.7K) / `6,112` (22.5K, `+80.5%`!)** |
| **Warm Cached TTFT** | `139 ms` (165K) | `88 ms` (163K) / `90 ms` (28K) | **`119 ms` (159K) / `88 ms` (`opt2`)** | **`101 ms` (27.7K)** |
| **Max Context (1× 3090 WDDM)** | `196,608` (`192K` int8) | `262,144` (`256K` k8v8) | **`262,144` (`256K` k8v8 VMM)** | **`8 × 32K` (`128K` Shared Paged KV + CoW)** |
| **Vision-3 Multimodal TTFT** | `310–570 ms` (CPU) | `61–76 ms` (GPU BF16) | **`75–86 ms` (`61–76 ms` `opt2`, GPU BF16)** | `652–856 ms` (CPU, `0 MiB` VRAM) |
| **Solo Quick-Fire (1u)** | `248.4 tok/s` | `279.3 tok/s` (`123 ms`) | `—` | **`307.1 tok/s` (`131 ms`, `mlock` PLE!)** |
| **Concurrent Burst (8u / 16u)** | `6` slots (`328.7` @ 16u) | `8` slots (`381.0` / `392.1`) | `1` active + FIFO | **`8` slots (`376.8` @ 8u / `391.0` @ 16u, `833 MiB` free)** |
| **Adversarial Chaos Gate** | Not run in W1 | `10,000/10,000` (`68.8 °C`) | `9/9` FP64 CUDA ctest PASS | **`10,000/10,000 PASS` (`0` 5xx, `65.0 °C` max)** |

---

## 2. Active Rig & Dual-Track Stack Fingerprint

| Component | Configuration |
|---|---|
| **GPU** | 1× NVIDIA GeForce RTX 3090 24 GB (`sm_86`, Ampere GA102, 82 SMs, 6 MB L2, 936 GB/s GDDR6X, 380 W PL, locked `1800 MHz` clocks, `65.0 °C` max under 10k chaos load, `0` thermal/HW throttle events) |
| **Host CPU / RAM** | AMD Ryzen 9 3900X (`12C/24T`, 2 CCXs: CPUs `0–5` on L3 #0, `6–11` on L3 #1 — single-CCX pinned via `taskset -c 0-5`) · `128 GB` DDR4 (`45 GiB` WSL2 cap) |
| **OS / Container Runtime** | Windows Server 2025 + WSL2 Ubuntu 24.04 + Docker + NVIDIA Container Toolkit |
| **Track A Engine (`Solo / 256K / Vision`)** | `satellitedown/qwengine` `v2.1` (`40c0f48d`) + [`patches/qwengine_v21_sm86_opt8.patch`](patches/qwengine_v21_sm86_opt8.patch) (and [`patches/qwengine_v21_sm86_opt2.patch`](patches/qwengine_v21_sm86_opt2.patch)), CUDA `13.4.92` (`dev-sm86`), `Integral-Inference/Qwen4-35B-A3B-NVFP4` (`16.88 GiB` NVFP4 experts + `2.27 GiB` FP8 dense + `0.40 GiB` DFlash2 + `0.83 GiB` GPU Vision + VMM `k8v8` KV) |
| **Track B Engine (`8-Slot Production`)** | `Niko1221/Strata` `v0.2.33` (`4f07a6b1`, `STRATA_RTX30_CUDA=1`), CUDA `12.8.1`, `-DSTRATA_GEOMETRY=q4_lite`, `UD-IQ4_XS` (`10,240/10,240` GPU experts, `--batch 8`, `128K` Shared Paged KV + CoW, `--prefill 4096`, `--ulimit memlock=-1:-1`, `STRATA_RTX30_Q4_EXACT=1`, `STRATA_BATCH_DF2=0`, `STRATA_RTX30_Q4_GREEN_SERVE=0`, Bearer auth + `/metrics`) |

---

## 3. Custom `sm_86` Ampere Kernel & Serving Engineering (Wave 2.5)

### Track A (`patches/qwengine_v21_sm86_opt8.patch`, 7 files in `src/kernels/`, `28.5 KB`)
1. **Upstream `ptxas 13.4` `CCTL.E.RML2` Reordering Fix (`moe_prefill.cu`):**
   - Stock `qwengine v2.1` failed `test_nvfp4_moe` on `sm_86` at `T=1` with `prefill_rel_rmse = 0.074489` (`7.45%` corruption) because `ptxas 13.4` hoisted `CCTL.E.RML2` (`discard.global.L2`) ahead of async `LDG.E.NA.128` loads. Removing the two unsafe `l2::discard_line` calls fixed `ctest --preset dev-sm86` to **`9/9 (100%) PASS`** and cut `prefill_rel_rmse` **`46×`** (`0.0745 → 0.0016`).
2. **Guarded `BK=64` `142-TFLOPS` `FP16-acc` NVFP4 MoE Prefill (`moe_prefill.cu`, `nvfp4_codec.cuh`):**
   - Uses 3-instruction exact `f16x2_from_e4m3x2_div256_sw` + in-place `mma_f16_f16acc` across all 4 `k_step`s (`BK=64`) before folding once into `FP32` (**-75% FP16→FP32 convert & `FADD` instructions** vs per-`k=16` fold), executing strictly on 4-bit routed experts at `T > 128`.
   - **Verified FITQ precision boundary:** Testing `FP16-acc` across dense layers (`opt1`, `opt1b`, `opt4`, `opt5`, `opt6`, `opt7`) proved that **any** `FP16-acc` or `cvt_bf16_to_f16` on dense GDN/GR/QSA/PLE projections drops `Code-10` from `10/10` to `8–9/10` (`34–36/41`). Keeping **100% of dense prefill & `T=1..8` decode on exact `FP32` accumulation** while applying `BK=64` `FP16-acc` exclusively to 4-bit NVFP4 MoE prefill pushed intelligence to **`39/41` (`10/10` Code, `14/16` IQ)** and prefill to **`7,374 tok/s` `pp4096` / `6,373 tok/s` @ 159K**.
3. **L2 Cache-Streaming Weight Loads (`fp8_a16_gemm_mma.cuh`, `n256_k8192.cu`) + 0-ULP `div256` Decode (`fp8_gemv.cuh`, `fp8_simt.cuh`):**
   - `ld.global.cs.v2.u32` streaming weight reads protect GA102's tiny 6 MB L2 so activations stay hot across row tiles, while 3-instruction `div256` E4M3 decode eliminates per-pair `HMUL2(*256.0)` across `T=1..8` with `0`-ULP exactness.

### Track B (`Strata v0.2.33` Shared Paged KV + CoW + `pf4096` + `mlock` PLE)
1. **Unlocking `STRATA_SHARED_KV_POOL=1` + `STRATA_PREFIX_COW=1` (`131,072` cells = `1,320 MiB`):**
   - Removing legacy `--kv-resident 20480` unlocked `Strata v0.2.33`'s 0-ULP shared paged KV arena & cross-slot Copy-on-Write prefix sharing (`0.10 GiB/slot` vs `0.44 GiB/slot`), eliminating host-spilled KV staging during prefill and jumping **live `:8095` cold prefill `+80.5%`** (`3,178 → 5,735 tok/s` @ 27.7K; `6,112 tok/s` @ 22.5K!) while using **`101 MiB` LESS VRAM** (`23,490 MiB` post-quickfire, `833 MiB` free, **`10,240/10,240` experts 100% resident**).
2. **`--ulimit memlock=-1:-1` (RAM-Locked 10.7 GiB PLE Table):**
   - Locking the PLE n-gram table in host RAM lifted solo quick-fire decode **`+10.0%`** (`279.3 → 307.1 tok/s`, `131 ms` TTFT) with zero page-out jitter.
3. **Why `STRATA_BATCH_DF2=0` Still Wins on `UD-IQ4_XS`:**
   - Head-to-head A/B testing (`S1` vs `S2`) proved `STRATA_BATCH_DF2=1` (`cap=4`) regressed `n=2/4` aggregate `-36.6%` / `-26.5%` and cost `+644 MiB` VRAM on `UD-IQ4_XS`; keeping `STRATA_BATCH_DF2=0` retains full solo DFlash2 (`307.1 tok/s`) while maximizing multi-slot throughput (`391.0 agg @ 16u`).

---

## 4. Real GDDR6X Bandwidth, Thermal & 10,000-Client Torture Receipts

### GDDR6X Bandwidth Utilization (`936 GB/s` Physical Bus)
- **Weight-bound `lm_head` (`508.6 MB` FP8 in `612.9 µs`):** **`829.8 GB/s` (`88.7%` of `936 GB/s` physical peak)**.
- **End-to-end `T=8` Verify + DFlash2 CUDA Graph (`~6.02 GB` active dense + ~45 unique NVFP4 experts + state in `8.813 ms`):** **`683 GB/s` (`73.0%` of bus sustained across all 40 layers, GDN, QSA, and 5-layer DFlash2)**.

### Wave 2.5 Adversarial Torture & Invariant Gate (`results/wave25_torture_strata_v0233_shkv128k_pf4096_b8.json`)
Validated on live production Track B (`Strata v0.2.33 --batch 8`, `128K` Shared Paged KV + CoW, `pf4096`, `mlock` PLE, Bearer auth):
- **Greedy Bit-Exact Determinism (`temp=0, seed=42`, 8 tasks × 2):** **`8/8 PASS`** (`greedy_bit_exact=True`, `0` mismatches, `0` corrupt UTF-8, `0` `<think>` leaks).
- **Jagged Non-Bucket Concurrency (`c = 1, 3, 7, 13, 19, 32` mixed prompts w/ unique arithmetic nonces):** **`75/75 PASS`**, **`0` cross-slot KV contamination** (`c=32` burst in `7.985 s`).
- **10,000-Client Chaos Swarm (32 workers, 1,000 hard TCP `SO_LINGER` RSTs, 3,000 malformed JSON/UTF-8, 1,000 bad-auth `401` checks, live JSON + chat bursts):** **`10,000 / 10,000 PASS` in `26.67 s`** (`0` HTTP 5xx, `0` connection errors, post-chaos `/metrics` `running=0, waiting=0`).
- **NVML Continuous Telemetry (84 samples @ 500 ms):** **`65.0 °C` max** (`61.4 °C` mean), `342.3 W` max (`273.4 W` mean), **`0` thermal or HW power-cap throttles**.

---

## 5. Quick Start — Build, Launch & Verify (Wave 2.5)

### Track A: `qwengine v2.1 sm_86 opt8` (Solo / 256K `k8v8` / GPU Vision / `39/41` IQ)

```bash
git clone https://github.com/bonellisystems/Qwen4-35B-A3B-1x-RTX3090.git
cd Qwen4-35B-A3B-1x-RTX3090

# 1. Build patched sm_86 image (CUDA 13.4.92 + patches/qwengine_v21_sm86_opt8.patch)
docker build -f build/Dockerfile.qwengine.sm86 -t qwengine:v21-sm86-opt8 .

# 2. Run all 9 CUDA FP64 oracle unit tests on your RTX 3090
docker run --rm --gpus all qwengine:v21-sm86-opt8 ctest --preset dev-sm86 --output-on-failure

# 3. Download untouched NVFP4 checkpoint (~47 GB)
hf download Integral-Inference/Qwen4-35B-A3B-NVFP4 --local-dir /path/to/Qwen4-35B-A3B-NVFP4

# 4. Launch 256K k8v8 + GPU Vision + DFlash2 server (CCX-pinned)
bash launch/run_wave2_qwengine_256k.sh /path/to/Qwen4-35B-A3B-NVFP4 8097 0-5

# 5. Verify 41-point Intelligence + Speed + Long-Context (~60s)
python3 bench/eval_qwen4.py \
  --base http://127.0.0.1:8097 --model qwen4-35b-a3b \
  --label my_3090_qwengine_opt8 --with-128k --out results/my_qwengine.json
```

### Track B: `Strata v0.2.33 --batch 8` (128K Shared Paged KV + CoW + `pf4096` + `mlock` PLE)

```bash
# 1. Build Strata v0.2.33 sm_86 image (CUDA 12.8.1, STRATA_RTX30_CUDA=1, q4_lite)
git clone https://github.com/Niko1221/Strata.git /tmp/Strata-v0233
git -C /tmp/Strata-v0233 checkout 4f07a6b1
cp build/Dockerfile.strata_v0233.sm86 /tmp/Strata-v0233/Dockerfile.rtx30-sm86
docker build -f /tmp/Strata-v0233/Dockerfile.rtx30-sm86 -t strata:v0233-rtx30-sm86 /tmp/Strata-v0233

# 2. Prepare packed UD-IQ4_XS + DFlash2 q4sel models
bash build/prepare_models.sh /path/to/Qwen4-35B-A3B-Strata

# 3. Launch 8-slot 32K production server (128K Shared KV + CoW, pf4096, mlock PLE, 10,240/10,240 experts resident)
export STRATA_API_KEY="your-secret-key"
bash launch/run_wave2_strata_v0233_b8.sh /path/to/Qwen4-35B-A3B-Strata 8095 0-5

# 4. Run full 10,000-client chaos + jagged c=1..32 + determinism torture gate
python3 bench/wave2_torture_gate.py \
  --url http://127.0.0.1:8095 --model Qwen4-35B-A3B \
  --api-key "$STRATA_API_KEY" --levels 1,3,7,13,19,32 --chaos-n 10000 \
  --chaos-workers 32 --out results/my_torture.json
```

---

## 6. Verified Results Archive (`results/`)

| Artifact | Engine & Profile | IQ Score | Headline Verified Speed |
|---|---|---:|---|
| [`results/wave25_qwengine_opt8_256k_sfx1.json`](results/wave25_qwengine_opt8_256k_sfx1.json) | **`qwengine v2.1 sm_86 opt8`**, **256K `k8v8`**, GPU Vision, `BK=64` MoE TC, 100% FP32 dense | **`39/41`** (`10/10` Code, **`14/16` IQ**) | **`792.1` / `487.4` coding-chat · `7,374` pp4K / `7,073` pp16K / `6,373` @ 159K (`24.9s`)** |
| [`results/wave25_strata_v0233_shkv128k_pf4096_b8.json`](results/wave25_strata_v0233_shkv128k_pf4096_b8.json) | **`Strata v0.2.33`** `--batch 8` Prod (`128K` Shared KV + CoW, `pf4096`, `mlock` PLE, 10,240 GPU) | **`36/40`** (`10/10` Code) | **`5,735` @ 27.7K (`+80.5%`!) · `307.1` solo (`131ms`) · `376.8` @ 8u / `391.0` @ 16u (`833 MiB` free)** |
| [`results/wave25_torture_strata_v0233_shkv128k_pf4096_b8.json`](results/wave25_torture_strata_v0233_shkv128k_pf4096_b8.json) | **`Strata v0.2.33`** Wave 2.5 Adversarial Torture Gate | **`ALL PASS`** | **`8/8` bit-exact · `75/75` jagged (`c=1..32`, `7.98s`) · `10,000/10,000` chaos (`0` 5xx) · `65.0 °C` max** |
| [`results/wave2_qwengine_opt2_256k_sfx1.json`](results/wave2_qwengine_opt2_256k_sfx1.json) | `qwengine v2.1 sm_86 opt2`, **256K `k8v8`**, GPU Vision, `Tile8` T=8 MMA | **`37/41`** (`10/10` Code) | **`422.4` code / `555.9` JSON (`598.2` SFX=0) / `291.5` agentic / `279.8` prose · `6,714` @ 80K / `6,281` @ 163K (`88 ms` warm)** |
| [`results/wave2_qwengine_opt2_192k.json`](results/wave2_qwengine_opt2_192k.json) | `qwengine v2.1 sm_86 opt2`, 192K `k8v8`, GPU Vision, Suffix Cache OFF | **`37/41`** (`10/10` Code) | **`417.3` code / `598.2` JSON / `272.2` agentic · `6,701` @ 80K / `6,252` @ 163K** |
| [`results/wave2_strata_v0233_exact_192k.json`](results/wave2_strata_v0233_exact_192k.json) | `Strata v0.2.33` `STRATA_RTX30_Q4_EXACT=1`, 192K `int8`, DFlash2 `q4sel` | **`37/41`** (`10/10` Code) | **`370.4` code / `491.8` JSON / `271.8` prose · `5,492` @ 81K / `4,964` @ 165K · `22,659 MiB` VRAM** |
| [`results/wave2_strata_v0233_prod_b8_32k.json`](results/wave2_strata_v0233_prod_b8_32k.json) | Wave 2 Archive (`Strata v0.2.33` `--batch 8` `--kv-resident 20480` `pf1024`) | `36/40` (`10/10` Code) | `3,178` @ 27.7K · `381.0` @ 8u / `392.1` @ 16u (`7.84 s`) |
| [`results/tier1_192k_dflash2_q4sel.json`](results/tier1_192k_dflash2_q4sel.json) | Wave 1 Archive (`Strata v0.2.27`, 192K `int8`, DFlash2 `q4sel`) | `37/41` | `342.9` code / `473.8` JSON / `282.1` prose · `4,155` @ 81K / `3,848` @ 165K |

---

## 7. Reporting Guardrails & Credits

- **Single-setup lab receipts:** All metrics were captured verbatim on 1× RTX 3090 24 GB (`sm_86`, 380 W PL, Windows Server 2025 + WSL2 Docker) and saved directly in [`results/`](results/). Bare-metal Linux removes WDDM's ~1.2 GiB VRAM reserve and `/dev/dxg` launch tax for additional headroom.
- **Zero-IQ-loss discipline:** Every rejected lossy mode (`QWENGINE_DENSE_INT8=1` `34/41`, dense `FP16-acc` `opt1/opt1b/opt4/opt5/opt6/opt7` `34–36/41`, `Strata i8pf`/`f16acc` `35/41`, `Looped T=2` `34/40`, `STRATA_VHEAD_BITPLANE=1` WDDM cliff, `STRATA_BATCH_DF2=1` `-36.6%` @ `n=2`, `--batch 16` WDDM cliff) was empirically rejected and excluded from shipped recipes.
- **Upstream credits:** [Qwen4-35B-A3B](https://huggingface.co/Qwen) · [Integral-Inference NVFP4](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [satellitedown/qwengine](https://github.com/satellitedown/qwengine) · [Niko1221/Strata](https://github.com/Niko1221/Strata).
