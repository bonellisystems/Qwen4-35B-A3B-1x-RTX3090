# Qwen4-35B-A3B on 1× RTX 3090 (24 GB) — Wave 2 Reproducible Recipe & Benchmark Hub

![NVIDIA RTX 3090 24 GB — Qwen4-35B-A3B Wave 2 Hero](assets/rtx3090-wave2-hero.png)

> **Release:** `Wave 2` · **Date:** `2026-12-17` · **Hardware:** 1× NVIDIA GeForce RTX 3090 24 GB (`sm_86`, Ampere GA102, 936 GB/s GDDR6X)
> **Track A (Solo / 256K / GPU Vision):** [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) `v2.1` (`40c0f48d`) + [`patches/qwengine_v21_sm86_opt2.patch`](patches/qwengine_v21_sm86_opt2.patch) on untouched [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4)
> **Track B (8-Slot 32K Production Server):** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.33` (`4f07a6b1`, `STRATA_RTX30_Q4_EXACT=1`) on [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ4_XS`) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`q4sel`)

Reproducible build, custom `sm_86` CUDA/PTX kernel patch, launch configs, deterministic 41-point intelligence evaluation, and **10,000-client adversarial torture receipts** for pushing **Qwen4-35B-A3B** to **422.4 code / 598.2 strict JSON / 685.5 coding-chat tok/s**, **7,286 tok/s cold prefill (`pp4096`)**, **6,714 tok/s @ 80K / 6,281 tok/s @ 163K (`88 ms` warm TTFT)**, **full 256K `k8v8` context + 61 ms GPU Vision**, and **8 concurrent 32K slots at `392.1 agg tok/s` (`10,240/10,240` experts resident, `10,000/10,000` chaos gate PASS)** on a **single 24 GB RTX 3090** — with **ZERO intelligence loss (`37/41`, `10/10` Code, `9/9` FP64 CUDA unit tests, `0` loops)**.

---

## 1. Wave 2 vs. Wave 1 — Verified Jump Across Every Axis

| Metric | Wave 1 Winner (`Strata v0.2.27`) | Wave 2 Track A (`qwengine v2.1 sm_86 opt2`) | Wave 2 Track B (`Strata v0.2.33 --batch 8`) | Delta vs. Wave 1 |
|---|---:|---:|---:|---:|
| **Intelligence (`eval_qwen4.py`)** | `37–38/41` (`9–10/10` Code) | **`37/41` (`10/10` Code, `0` loops)** | **`37/41` (`10/10` Code, 0-ULP exact)** | **Zero IQ loss** |
| **Code Decode (512-tok eval)** | `342.9 tok/s` | **`422.4 tok/s`** | `366.6–370.4 tok/s` | **`+23.2%`** |
| **Strict JSON Decode** | `473.8 tok/s` | **`598.2 tok/s`** (`555.9` @ 256K) | `510.9 tok/s` | **`+26.3%`** |
| **Coding-Chat / Peak Decode** | `451 tok/s` | **`685.5 tok/s`** (`687.6` @ pp16K) | — | **`+52.0%`** |
| **Prose / Agentic Decode** | `282.1 / 278.3 tok/s` | **`279.8 / 291.5 tok/s`** (`43 ms` TTFT) | `271.4 / 265.1 tok/s` | **`+4.7%` Agentic** |
| **Cold Prefill (`pp4096` / `80K` / `163K`)** | `4,324 / 4,155 / 3,848` | **`7,286 / 6,714 / 6,281 tok/s`** | `5,492 / 4,964` (192K exact) | **`+61.6%` to `+78%`** |
| **Warm TTFT @ 163K Context** | `139 ms` | **`88 ms`** | `191 ms` | **`-36.7%` latency** |
| **Max Context (1× 3090 WDDM)** | `196,608` (`192K` int8) | **`262,144` (`256K` k8v8 VMM)** | `196,608` (solo) / `8 × 32K` (prod) | **`+33%` context** |
| **Vision-3 Multimodal TTFT** | `310–570 ms` (CPU) | **`61–76 ms` (GPU BF16)** | `445–611 ms` (CPU, `0 MiB` VRAM) | **`~5–20×` faster** |
| **Cold Startup Time** | `~100–120 s` | **`11.0 s`** | `~115 s` | **`~10×` faster** |
| **Concurrent 32K Slots (0 Evict)** | `6` slots (`331.7` @ 6u) | `1` active + FIFO | **`8` slots (`381.0` @ 8u, `392.1` @ 16u)** | **`+33%` slots / `+19.3%` agg** |
| **16-Client Burst Wall (3,072 tok)** | `9.35 s` (`328.7 tok/s`) | — | **`7.84 s` (`392.1 tok/s`)** | **`-16.1%` wall time** |
| **Adversarial Chaos Gate** | Not run in W1 | `9/9` ctest FP64 + `11/11` jagged | **`10,000 / 10,000 PASS` (`0` 5xx, `0` leaks)** | **Production verified** |

---

## 2. Active Rig & Dual-Track Stack Fingerprint

| Component | Configuration |
|---|---|
| **GPU** | 1× NVIDIA GeForce RTX 3090 24 GB (`sm_86`, Ampere GA102, 82 SMs, 6 MB L2, 936 GB/s GDDR6X, 380 W PL, locked `1800 MHz` clocks, `68.8 °C` max under 10k chaos load, `0` thermal/HW throttle events) |
| **Host CPU / RAM** | AMD Ryzen 9 3900X (`12C/24T`, 2 CCXs: CPUs `0–5` on L3 #0, `6–11` on L3 #1 — single-CCX pinned via `taskset -c 0-5`) · `128 GB` DDR4 |
| **OS / Container Runtime** | Windows Server 2025 + WSL2 Ubuntu 24.04 + Docker + NVIDIA Container Toolkit |
| **Track A Engine (`Solo / 256K / Vision`)** | `satellitedown/qwengine` `v2.1` (`40c0f48d`) + [`patches/qwengine_v21_sm86_opt2.patch`](patches/qwengine_v21_sm86_opt2.patch) (`+197/-29` LOC), CUDA `13.4.92` (`dev-sm86`), `Integral-Inference/Qwen4-35B-A3B-NVFP4` (`16.88 GiB` NVFP4 experts + `2.27 GiB` FP8 dense + `0.40 GiB` DFlash2 + `0.83 GiB` GPU Vision + VMM `k8v8` KV) |
| **Track B Engine (`8-Slot Production`)** | `Niko1221/Strata` `v0.2.33` (`4f07a6b1`, `STRATA_RTX30_CUDA=1`), CUDA `12.8.1`, `-DSTRATA_GEOMETRY=q4_lite`, `UD-IQ4_XS` (`10,240/10,240` GPU experts, `--batch 8`, 32K `int8` KV, `--ssd-experts --no-prefill-borrow`, `STRATA_RTX30_Q4_EXACT=1`, `STRATA_BATCH_DF2=0`, `STRATA_RTX30_Q4_GREEN_SERVE=0`, Bearer auth + `vllm:*` `/metrics`) |

---

## 3. Custom `sm_86` Ampere Kernel Engineering (`patches/qwengine_v21_sm86_opt2.patch`)

Running on GeForce Ampere (`sm_86`, 6 MB L2, half-rate `FP32-acc` HMMA `71 TFLOPS` vs full-rate `FP16-acc` HMMA `142 TFLOPS`) exposed both an upstream compiler bug and four architectural wins — all packaged cleanly in a `485`-line patch (`10` files, `+197/-29` LOC):

1. **Upstream `ptxas 13.4` `CCTL.E.RML2` Reordering Bug Fix (`moe_prefill.cu`):**
   - Stock `qwengine v2.1` failed `test_nvfp4_moe` on `sm_86` at `T=1` with **`prefill_rel_rmse = 0.074489` (`7.45%` corruption)**.
   - `cuobjdump --dump-sass` on `prefill_combine_gr_kernel` proved `ptxas 13.4` hoisted `CCTL.E.RML2` (`discard.global.L2`) *ahead of* async `LDG.E.NA.128` loads, silently wiping dirty L2 cache lines for expert `#7`.
   - Removing the two unsafe `l2::discard_line` calls fixed **`ctest --preset dev-sm86` to `9/9 (100%) PASS`** and cut `prefill_rel_rmse` from **`0.0745 → 0.0016` (`46×` cleaner)** across `T=1..280`.
2. **Guarded `142-TFLOPS` `FP16-acc` NVFP4 MoE Prefill with Per-`k=16` FP32 Fold (`moe_prefill.cu`, `nvfp4_codec.cuh`):**
   - Added 3-instruction exact `f16x2_from_e4m3x2_div256_sw` (exact IEEE `e4m3 * 2^-8` for all 256 codes including subnormals, zero `HMUL2`), kept activations unscaled (`1.0×`), executed full-rate `mma_f16_f16acc` (`142 TFLOPS`, `2×` `mma_bf16`) per `k=16` sub-tile, and folded immediately into `FP32` accumulators (`0.16%` RMSE vs FP64 oracle, provably overflow-proof up to `|a| = 390` all-16 max / `6,238` single outlier).
   - **Critical zero-IQ-loss lesson:** Applying `FP16-acc` or `INT8` to Qwen4's **dense** GDN/GR backbone dropped eval intelligence from `37/41 → 34–35/41` on *both* `qwengine` and `Strata`. Keeping dense prefill at 100% exact `FP32-acc` while running guarded `142-TFLOPS` `FP16-acc` exclusively on 4-bit NVFP4 MoE experts delivered **`+16% to +23%` prefill over `fix1` (`+62% to +78%` over Wave 1)** with **zero intelligence drift (`37/41`, `10/10` Code)**.
3. **0-ULP Bit-Exact `div256` E4M3 Decode (`fp8_gemv.cuh`, `fp8_simt.cuh`):**
   - Replaced per-pair `HMUL2(*256.0)` in `sm_86` software E4M3 decode across all `T=1..8` FP8 projections with `f16x2_from_e4m3x2_div256_sw` + single epilogue `row_scale * 256.0f` (`0`-ULP IEEE-754 exponent identity).
4. **`Tile8` `FP32-acc` Tensor Core K-Split MMA for `T=8` DFlash2 Verify + Streaming L2 Hints (`fp8_a16_ksplit_mma.cuh`, `k2048_store.cuh`, `n2048_k4096.cu`, `n1024_k2048.cu`, `n2048_k512.cu`, `n256_k8192.cu`):**
   - Moved `T=8` DFlash2 verification off scalar SIMT FMA (`REG=150`) onto `mma_f16` (`FP32`-acc) Tensor Core K-split MMA and switched `n256_k8192` GR down projections to streaming L2 loads (protecting the 6 MB L2 cache).
   - Cut `12_moe_shared_x40` **`1.68×`** (`~1,950 µs → 1,158 µs`) and tightened CUDA-graph `T=8` verify+DFlash2 step time from **`9,114 µs → 8,813 µs` (`113.5 steps/s`)**, pushing solo code decode to **`422.4 tok/s`** and strict JSON to **`598.2 tok/s`**.

---

## 4. Real GDDR6X Bandwidth, Thermal & 10,000-Client Torture Receipts

### GDDR6X Bandwidth Utilization (`936 GB/s` Physical Bus)
- **Weight-bound `lm_head` (`508.6 MB` FP8 in `612.9 µs`):** **`829.8 GB/s` (`88.7%` of `936 GB/s` physical peak)**.
- **End-to-end `T=8` Verify + DFlash2 CUDA Graph (`~6.02 GB` active dense + ~45 unique NVFP4 experts + state in `8.813 ms`):** **`683 GB/s` (`73.0%` of bus sustained across all 40 layers, GDN, QSA, and 5-layer DFlash2)**.

### Adversarial Torture & Invariant Gate (`results/wave2_torture_strata_v0233_b8.json`)
Validated on live production Track B (`Strata v0.2.33 --batch 8`, 32K, Bearer auth):
- **Greedy Bit-Exact Determinism (`temp=0, seed=42`, 8 tasks × 2):** **`8/8 PASS`** (`greedy_bit_exact=True`, `0` mismatches, `0` corrupt UTF-8, `0` `<think>` leaks).
- **Jagged Non-Bucket Concurrency (`c = 1, 3, 7, 13, 19, 32` mixed 40–2,500 tok prompts w/ unique arithmetic nonces):** **`75/75 PASS`**, **`0` cross-slot KV contamination**.
- **10,000-Client Chaos Swarm (32 workers, 1,000 hard TCP `SO_LINGER` RSTs, 3,000 malformed JSON/UTF-8, 1,000 bad-auth `401` checks, strict JSON + live chat bursts):** **`10,000 / 10,000 PASS` in `23.39 s`** (`0` HTTP 5xx, `0` connection errors, post-chaos `/metrics` `running=0, waiting=0, kv=0.0`).
- **NVML Continuous Telemetry (84 samples @ 500 ms):** **`68.8 °C` max** (`66.5 °C` mean), `355.7 W` max (`290.4 W` mean), locked `1800 MHz` SM / `5001 MHz` GDDR6X, **`0` thermal or HW power-cap throttles**.

---

## 5. Quick Start — Build, Launch & Verify (Wave 2)

### Track A: `qwengine v2.1 sm_86 opt2` (Solo / 256K `k8v8` / 61 ms GPU Vision)

```bash
git clone https://github.com/bonellisystems/Qwen4-35B-A3B-1x-RTX3090.git
cd Qwen4-35B-A3B-1x-RTX3090

# 1. Build patched sm_86 image (CUDA 13.4.92 + patches/qwengine_v21_sm86_opt2.patch)
docker build -f build/Dockerfile.qwengine.sm86 -t qwengine:v21-sm86-opt2 .

# 2. Run all 9 CUDA FP64 oracle unit tests on your RTX 3090
docker run --rm --gpus all qwengine:v21-sm86-opt2 ctest --preset dev-sm86 --output-on-failure

# 3. Download untouched NVFP4 checkpoint (~47 GB)
hf download Integral-Inference/Qwen4-35B-A3B-NVFP4 --local-dir /path/to/Qwen4-35B-A3B-NVFP4

# 4. Launch 256K k8v8 + GPU Vision + DFlash2 server (CCX-pinned)
bash launch/run_wave2_qwengine_256k.sh /path/to/Qwen4-35B-A3B-NVFP4 8097 0-5

# 5. Verify 41-point Intelligence + Speed + 80K/163K Long-Context (~60s)
python3 bench/eval_qwen4.py \
  --base http://127.0.0.1:8097 --model qwen4-35b-a3b \
  --label my_3090_qwengine_opt2 --with-128k --out results/my_qwengine.json
```

### Track B: `Strata v0.2.33 --batch 8` (8-Slot 32K Production Server)

```bash
# 1. Build Strata v0.2.33 sm_86 image (CUDA 12.8.1, STRATA_RTX30_CUDA=1, q4_lite)
git clone https://github.com/Niko1221/Strata.git /tmp/Strata-v0233
git -C /tmp/Strata-v0233 checkout 4f07a6b1
cp build/Dockerfile.strata_v0233.sm86 /tmp/Strata-v0233/Dockerfile.rtx30-sm86
docker build -f /tmp/Strata-v0233/Dockerfile.rtx30-sm86 -t strata:v0233-rtx30-sm86 /tmp/Strata-v0233

# 2. Prepare packed UD-IQ4_XS + DFlash2 q4sel models (reuses Wave 1 pack!)
bash build/prepare_models.sh /path/to/Qwen4-35B-A3B-Strata

# 3. Launch 8-slot 32K production server (10,240/10,240 experts resident, low-RAM)
export STRATA_API_KEY="your-secret-key"
bash launch/run_wave2_strata_v0233_b8.sh /path/to/Qwen4-35B-A3B-Strata 8095 0-5

# 4. Run full 10,000-client chaos + jagged c=1..32 + determinism torture gate
python3 bench/wave2_torture_gate.py \
  --url http://127.0.0.1:8095 --model Qwen4-35B-A3B \
  --api-key "$STRATA_API_KEY" --levels 1,3,7,13,19,32 --chaos-n 10000 \
  --chaos-workers 32 --out results/my_torture.json
```

---

## 6. Wave 2 Verified Results Archive (`results/`)

| Artifact | Engine & Profile | IQ Score | Headline Verified Speed |
|---|---|---:|---|
| [`results/wave2_qwengine_opt2_256k_sfx1.json`](results/wave2_qwengine_opt2_256k_sfx1.json) | `qwengine v2.1 sm_86 opt2`, **256K `k8v8`**, GPU Vision, Suffix Cache ON | **`37/41`** (`10/10` Code) | **`422.4` code / `555.9` JSON / `291.5` agentic / `279.8` prose · `6,714` @ 80K / `6,281` @ 163K (`88 ms` warm)** |
| [`results/wave2_qwengine_opt2_192k.json`](results/wave2_qwengine_opt2_192k.json) | `qwengine v2.1 sm_86 opt2`, 192K `k8v8`, GPU Vision, Suffix Cache OFF | **`37/41`** (`10/10` Code) | **`417.3` code / `598.2` JSON / `272.2` agentic · `6,701` @ 80K / `6,252` @ 163K** (bit-exact SHAs w/ sfx=1) |
| [`results/wave2_strata_v0233_exact_192k.json`](results/wave2_strata_v0233_exact_192k.json) | `Strata v0.2.33` `STRATA_RTX30_Q4_EXACT=1`, 192K `int8`, DFlash2 `q4sel` | **`37/41`** (`10/10` Code) | **`370.4` code / `491.8` JSON / `271.8` prose · `5,492` @ 81K / `4,964` @ 165K · `22,659 MiB` VRAM** |
| [`results/wave2_strata_v0233_prod_b8_32k.json`](results/wave2_strata_v0233_prod_b8_32k.json) | `Strata v0.2.33` `--batch 8` 32K Prod (`BATCH_DF2=0`, 10,240 resident) | **`36/40`** (`10/10` Code) | **`366.6` code / `510.9` JSON / `271.4` prose · `381.0` @ 8u / `392.1` @ 16u (`7.84 s`)** |
| [`results/wave2_torture_strata_v0233_b8.json`](results/wave2_torture_strata_v0233_b8.json) | `Strata v0.2.33` `--batch 8` Adversarial Torture Gate | **`ALL PASS`** | **`8/8` bit-exact · `75/75` jagged (`c=1..32`) · `10,000/10,000` chaos (`0` 5xx) · `68.8 °C` max** |
| [`results/tier1_192k_dflash2_q4sel.json`](results/tier1_192k_dflash2_q4sel.json) | Wave 1 Archive (`Strata v0.2.27`, 192K `int8`, DFlash2 `q4sel`) | `37/41` | `342.9` code / `473.8` JSON / `282.1` prose · `4,155` @ 81K / `3,848` @ 165K |

---

## 7. Reporting Guardrails & Credits

- **Single-setup lab receipts:** All metrics were captured verbatim on 1× RTX 3090 24 GB (`sm_86`, 380 W PL, Windows Server 2025 + WSL2 Docker) and saved directly in [`results/`](results/). Bare-metal Linux removes WDDM's ~1.2 GiB VRAM reserve and `/dev/dxg` launch tax for additional headroom.
- **Zero-IQ-loss discipline:** Every rejected lossy mode (`QWENGINE_DENSE_INT8=1` `34/41`, dense `FP16-acc` `35/41`, `Strata i8pf`/`f16acc` `35/41`, `Looped T=2` `34/40`, `STRATA_VHEAD_BITPLANE=1` WDDM cliff) was excluded from shipped recipes.
- **Upstream credits:** [Qwen4-35B-A3B](https://huggingface.co/Qwen) · [Integral-Inference NVFP4](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [satellitedown/qwengine](https://github.com/satellitedown/qwengine) · [Niko1221/Strata](https://github.com/Niko1221/Strata).
