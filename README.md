# Qwen4-35B-A3B on 1× RTX 3090 (24 GB) — Wave 2.5 Reproducible Recipe & Benchmark Hub

![NVIDIA RTX 3090 24 GB — Qwen4-35B-A3B Wave 2.5 4K Retina Card](assets/rtx3090-wave2-hero.png)

> **Release:** `Wave 2.5` · **Date:** `2026-12-17` · **Hardware:** 1× NVIDIA GeForce RTX 3090 24 GB (`sm_86`, Ampere GA102, 936 GB/s GDDR6X)
> **Track A (Solo / 256K / GPU Vision):** [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) `v2.1` (`40c0f48d`) + [`patches/qwengine_v21_sm86_opt8.patch`](patches/qwengine_v21_sm86_opt8.patch) on untouched [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4)
> **Track B (8-Slot 32K Production Server):** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.33` (`4f07a6b1`, `STRATA_RTX30_Q4_EXACT=1` + `128K` Shared Paged KV & CoW + `--prefill 4096` + `mlock` PLE) on [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ4_XS`) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`q4sel`)
> **Canonical Benchmark Standard:** [`bonellisystems/openllms-bench`](https://github.com/bonellisystems/openllms-bench) (UK AISI `inspect_ai` Tier 2 `1,638` items + Tier 1 `1,108` items + `bench_concurrency.py` + `c1_five_workloads.py` + `tool_audit.py` + [`ciru-ai/voxel-race`](https://github.com/ciru-ai/voxel-race))

---

## Canonical Benchmark Table (Thinking OFF & Effort `low`)

### Speed, Concurrency & Long-Context (`4K → 163K` · `256K` VRAM Ceiling)

| Metric | Thinking OFF | Effort `low` | Notes / Comparison |
|---|---:|---:|---|
| **`c=1` Prose** (`tok/s`) | `212.8` (`279.8` `opt2`) | `232.8` (`247.2` `max`) | `c1_five_workloads.py` 3-rep median (`31.8 ms` TTFT, `9/9` valid, `0` leaks) |
| **`c=1` Code** (`tok/s`) | `379.9` (`422.4` `opt2`) | `285.2` (`248.0` `max`) | `c1_five_workloads.py` 3-rep median (`32.8 ms` warm TTFT, `9/9` valid, `0` leaks) |
| **`c=1` Chat** (`tok/s`) | `289.5` (`792.1` `opt8` T1) | `235.0` (`236.0` `max`) | `c1_five_workloads.py` 3-rep median (`35.1 ms` warm TTFT, `9/9` valid, `0` leaks) |
| **`c=1` JSON** (`tok/s`) | `222.7` wall (`598.2` `opt2`) | `223.9` wall (`6/6` valid) | Strata buffers `json_schema` SSE into 1 final event (`475 tok / 2.13s` OFF; `891 / 3.98s` `low`); `508.6` Strata / `598.2` `opt2` streaming JSON |
| **`c=1` Agentic** (`tok/s`) | `234.5` (`291.5` `opt2`) | `219.5` (`252.5` `max`) | `7,657`-tok repo prompt (`7,650` cached, `64.6 ms` warm TTFT, `9/9` valid tools, `0` leaks) |
| **`c=1` Concurrency** (agg `tok/s`) | `302.8` (`302.81/u`) | `324.1` (`324.12/u`) | `p95` TTFT `0.18s` OFF / `0.16s` `low` (`bench_concurrency.py` `256` tok) |
| **`c=2` Concurrency** (agg `tok/s`) | `236.5` (`118.25/u`) | `250.8` (`125.39/u`) | `p95` TTFT `0.21s` OFF / `0.15s` `low` (DFlash2 solo→batch transition) |
| **`c=4` Concurrency** (agg `tok/s`) | `365.1` (`91.27/u`) | `357.1` (`89.27/u`) | `p95` TTFT `0.36s` OFF / `0.41s` `low` (`0` err, `0` stops) |
| **`c=6` Concurrency** (agg `tok/s`) | `409.4` (`68.24/u`) | `414.9` (`69.15/u`) | `p95` TTFT `0.52s` OFF / `0.45s` `low` (`0` err, `0` stops) |
| **`c=8` Concurrency** (agg `tok/s`) | **`465.9`** (`58.23/u`) | **`459.7`** (`57.46/u`) | **`p95` TTFT `0.47s` OFF / `0.49s` `low` — MAX GOODPUT SLO & PEAK AGG (`8` active slots)** |
| **`c=10` Concurrency** (agg `tok/s`) | `390.6` (`39.06/u`) | — | **`⚠️ EXACT SLO CLIFF`** (`p95 = 4.61s >= 2.0s` queueing past 8 GPU slots) |
| **`c=12` Concurrency** (agg `tok/s`) | `423.5` (`35.29/u`) | `419.5` (`34.96/u`) | `p95` `4.74s` OFF / `4.81s` `low` (`0` err, clean queue drain) |
| **`c=16` Concurrency** (agg `tok/s`) | `437.4` (`27.34/u`) | `441.7` (`27.60/u`) | `p95` `5.35s` OFF / `5.25s` `low` (`0` err, clean queue drain) |
| **`c=32 / 64 / 96 / 128`** | `VRAM-Capped (24 GiB)` | `VRAM-Capped (24 GiB)` | 8 hardware slots (`128K` shared KV + `10,240/10,240` GPU experts); `c=32` jagged passes `32/32` via queue (`7.99s`) |
| **Peak Aggregate** (`tok/s`) | **`465.9`** (`c=8`) | **`459.7`** (`c=8`) | `p95 = 0.47s` OFF / `0.49s` `low` (`0` errors, `0` early stops) |
| **Max Goodput SLO** (`<2s` p95 & `≥15/u`) | **`c=8`** (`465.9` · `58.23/u`) | **`c=8`** (`459.7` · `57.46/u`) | `0` errors, `p95 = 0.47s / 0.49s`, `10,240/10,240` experts 100% in VRAM |
| **Cold Prefill `4K`** (`tok/s`) | **`7,374.3`** (`opt8`) / `3,820.1` (`Strata`) | — | `4,128` BPE (`1.08s` Strata, `553.1` dec, `3/3` RULER) · `pp4096` `opt8` |
| **Cold Prefill `8K`** (`tok/s`) | **`5,518.9`** (`Strata`) | — | `8,148` BPE (`1.48s`, `450.6` dec, `3/3` RULER + exact sum) |
| **Cold Prefill `16K`** (`tok/s`) | **`7,072.8`** (`opt8`) / `5,538.1` (`Strata`) | — | `16,363` BPE (`2.95s` Strata, `414.3` dec, `3/3` RULER) · `pp16384` `opt8` |
| **Cold Prefill `28K / 31K`** (`tok/s`) | **`5,734.7`** (`27.7K`) / `5,504.2` (`31.1K`) | — | Strata `128K` SharedKV+CoW (`+80.5%` vs W2!), `3/3` RULER, **`100.4 ms` warm (`99.9%` hit)** |
| **Cold Prefill `80K`** (`tok/s`) | **`6,714.4`** (`opt2`) / `6,685.6` (`opt8`) | — | `78.3K–80.5K` BPE (`11.72s` `opt8`, `360–388` dec, `3/3` RULER) |
| **Cold Prefill `159K–163K`** (`tok/s`) | **`6,372.6`** (`opt8`) / `6,280.7` (`opt2`) | — | `158.7K–162.9K` BPE (`24.90s` `opt8`, `364–387` dec, **`88–119 ms` warm**, `3/3` RULER) |
| **Cold Prefill `256K / 512K / 1M`** | `256K ctx cap (24 GiB)` | `VRAM-Capped (>256K)` | `262,144` max `k8v8` context in `23.53 GiB` VRAM on Track A (`qwengine opt8`) |

### Intelligence (UK AISI `inspect_ai` · Pure `d=1`, Effort `low`) & Voxel World Building

| Benchmark | Result (`low` / `d=1`) | Notes |
|---|---:|---|
| **OpenLLMs Frontier IQ v2 Composite** (`1,638` items, 10P) | **`73.54 / 100`** | `4.28M` tok (`387.1` comp `t/s` sustained 2h27m) · `0/1/0/0/1` leaks/empty/cut/kill/err |
| **OpenLLMs IQ v1 Composite** (`1,108` items, 7P) | **`77.43 / 100`** | `1.98M` tok · `0/1/0/0/0` leaks/empty/cut/kill/err (**`0` errors!**) |
| **AIME 2025 / AIME 2026** (`30 + 30`) | **`80.00%` / `83.33%`** | Combined **`81.66%` (`49/60`)** (`0` err, `0` cut) |
| **HumanEval-164 Rush** (`164`) | **`90.85%` (`149/164`)** | **`168.0 s` wall (`375.4` comp `tok/s`)** · `0/0/0/0/0` |
| **IFEval Strict** (`200`) | **`83.95%`** | `78.00%` prompt-strict · `84.57%` inst-strict · `84.50%` prompt-loose |
| **GPQA Diamond** (`198`) | **`84.34%` (`167/198`)** | Graduate STEM (`0` err, `0` cut) |
| **APPS-Competition** (`30`) | **`33.33%` (`10/30`)** | Hard algorithmic coding (`effort=low`, `0` err, `0` cut) |
| **MMLU-Pro** (`200` stratified) | **`83.50%` (`167/200`)** | 14 subjects (`100%` Math, Biology, Economics) |
| **BFCL v3 Tools** (`256` stratified) | **`84.38%` (`216/256`)** | **`0` DSML leaks** · **`7/7` `tool_audit.py --thinking-both`** (OpenAI + Anthropic) |
| **BBEH Extra Hard** (`230` v2) | **`49.13%` (`113/230`)** | Frontier IQ v2 (23 tasks, zero saturation, `0` err, `0` cut) |
| **LiveBench** (`150` v2) | **`74.94%`** | Contamination-free 5-domain (`91.9%` Math, `76.7%` Reas, `71.1%` Lang, `68.4%` IF, `66.6%` DA) |
| **MuSR Deductive** (`150` v2) | **`69.33%` (`104/150`)** | `68.0%` Murder Mysteries · `58.0%` Object Placements · `82.0%` Team Allocation |
| **Voxel Race — `8W` (`= MAX SLO`)** (`ciru-ai/voxel-race`) | **`8/8` built · `7/8` rich WebGL** | **`12m 47s` (`767.0s`)**, **`123,457`** exact server-calibrated output tok, **`161.0` wall avg / `459.7` `c=8` SLO pk** (`#3 Medieval Castle` had JS loop `lv<=6; lv--` on line 146) |

---

## 8-World (`= MAX SLO`) Voxel Race Showcase (`ciru-ai/voxel-race`)

![8-World Voxel Race 2K Contact Sheet — 1x RTX 3090](assets/rtx3090-wave25-voxel-8w-contact-sheet-2k.png)

All 8 agents ran simultaneously (`c=8 = MAX Goodput SLO`, `effort=low`) against live `Strata v0.2.33` on a single 24 GB RTX 3090 (`8/8` HTML built in `12m 47s`, `7/8` rich interactive Three.js WebGL scenes — `#1 Mediterranean Harbor`, `#2 Treehouse Village`, `#4 Floating Sky Island`, `#5 Pirate Cove`, `#6 Alpine Village Dusk`, `#7 Jungle Temple`, `#8 Cyberpunk Alley`, with `#3 Medieval Castle` honestly flagged for an emitted `lv<=6; lv--` JS loop on line 146). Output tokens were calibrated directly against Strata's `llamacpp:tokens_predicted_total` server counter (`123,457` exact BPE tokens; `results/openllms_bench/voxel_8w_summary.json`).

---

## 1. Wave 2.5 vs. Wave 2 vs. Wave 1 — Verified Progression

| Metric | Wave 1 (`Strata v0.2.27`) | Wave 2 (`opt2` / `Strata b8`) | **Wave 2.5 Track A (`qwengine opt8`)** | **Wave 2.5 Track B (`Strata ShKV128K`)** |
|---|---:|---:|---:|---:|
| **Canonical IQ (`openllms-bench`)** | Not run in W1 | Not run in W2 | — | **`73.54` Frontier v2 / `77.43` IQ v1 (`1,638` items, `0` leaks)** |
| **Fast Eval (`eval_qwen4.py`)** | `37–38/41` (`9–10/10` Code) | `37/41` (`10/10` Code) | **`39/41` (`10/10` Code, `14/16` IQ!)** | **`36/40` (`10/10` Code, 0-ULP exact)** |
| **Coding-Chat Turn-1 / Turn-2** | `451 tok/s` peak | `685.5 / 394.4 tok/s` | **`792.1 / 487.4 tok/s` (`+76%` vs W1)** | — |
| **Code / Strict JSON Decode** | `342.9 / 473.8 tok/s` | **`422.4 / 598.2`** (`opt2`) | `343.0 / 531.3` (`opt8`) · **`422.4/598.2` (`opt2`)** | **`379.9`** (`c1_5w`) / `508.6` JSON (`eval`) |
| **Cold Prefill (`pp4096` / `16K` / `159–163K`)** | `4,324 / — / 3,848` | `7,286 / 6,993 / 6,281` | **`7,374 / 7,073 / 6,373 tok/s`** | **`5,538` (16K) / `5,735` (27.7K, `+80.5%`!) / `5,504` (31K)** |
| **Warm Cached TTFT** | `139 ms` (165K) | `88 ms` (163K) / `90 ms` (28K) | **`119 ms` (159K) / `88 ms` (`opt2`)** | **`100.4 ms` (31K, `99.9%` hit)** |
| **Max Context (1× 3090 WDDM)** | `196,608` (`192K` int8) | `262,144` (`256K` k8v8) | **`262,144` (`256K` k8v8 VMM)** | **`8 × 32K` (`128K` Shared Paged KV + CoW)** |
| **Vision-3 Multimodal TTFT** | `310–570 ms` (CPU) | `61–76 ms` (GPU BF16) | **`75–86 ms` (`61–76 ms` `opt2`, GPU BF16)** | `652–856 ms` (CPU, `0 MiB` VRAM) |
| **Max Goodput SLO (`bench_concurrency`)** | `6` slots (`328.7` @ 16u) | `8` slots (`381.0` @ 8u) | `1` active + FIFO | **`c=8`: `465.9` OFF (`0.47s`) / `459.7` `low` (`0.49s`)** |
| **Tool Audit & Chaos Gate** | Not run in W1 | `10,000/10,000` (`68.8 °C`) | `9/9` FP64 CUDA ctest PASS | **`7/7` `tool_audit` + `10,000/10,000` Chaos (`65.0 °C` max)** |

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
   - Head-to-head A/B testing (`S1` vs `S2`) proved `STRATA_BATCH_DF2=1` (`cap=4`) regressed `n=2/4` aggregate `-36.6%` / `-26.5%` and cost `+644 MiB` VRAM on `UD-IQ4_XS`; keeping `STRATA_BATCH_DF2=0` retains full solo DFlash2 (`379.9` Code / `307.1` quick-fire) while maximizing multi-slot throughput (`465.9 agg @ c=8`).

---

## 4. Real GDDR6X Bandwidth, Thermal & 10,000-Client Torture Receipts

### GDDR6X Bandwidth Utilization (`936 GB/s` Physical Bus)
- **Weight-bound `lm_head` (`508.6 MB` FP8 in `612.9 µs`):** **`829.8 GB/s` (`88.7%` of `936 GB/s` physical peak)**.
- **End-to-end `T=8` Verify + DFlash2 CUDA Graph (`~6.02 GB` active dense + ~45 unique NVFP4 experts + state in `8.813 ms`):** **`683 GB/s` (`73.0%` of bus sustained across all 40 layers, GDN, QSA, and 5-layer DFlash2)**.

### Wave 2.5 Adversarial Torture & Invariant Gate (`results/wave25_torture_strata_v0233_shkv128k_pf4096_b8.json`)
- **OpenAI + Anthropic Tool Audit (`results/openllms_bench/tool_audit.json`):** **`7 / 7 PASS`** (`--thinking-both`, multi-turn, parallel, forced JSON schema, streaming, Anthropic `/v1/messages`, `0` leaks).
- **Greedy Bit-Exact Determinism (`temp=0, seed=42`, 8 tasks × 2):** **`8/8 PASS`** (`greedy_bit_exact=True`, `0` mismatches, `0` corrupt UTF-8, `0` `<think>` leaks).
- **Jagged Non-Bucket Concurrency (`c = 1, 3, 7, 13, 19, 32` mixed prompts w/ unique arithmetic nonces):** **`75/75 PASS`**, **`0` cross-slot KV contamination** (`c=32` burst in `7.985 s`).
- **10,000-Client Chaos Swarm (32 workers, 1,000 hard TCP `SO_LINGER` RSTs, 3,000 malformed JSON/UTF-8, 1,000 bad-auth `401` checks, live JSON + chat bursts):** **`10,000 / 10,000 PASS` in `26.67 s`** (`0` HTTP 5xx, `0` connection errors, post-chaos `/metrics` `running=0, waiting=0`).
- **NVML Continuous Telemetry (84 samples @ 500 ms):** **`65.0 °C` max** (`61.4 °C` mean), `342.3 W` max (`273.4 W` mean), **`0` thermal or HW power-cap throttles** (`1.70 tok/s/W` at `c=8` `465.9 tok/s` / `273.4 W` mean; `1.36 tok/s/W` at `342 W` peak).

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
| [`results/openllms_bench/iq_frontier_v2_low.json`](results/openllms_bench/iq_frontier_v2_low.json) | **UK AISI `openllms-bench` Tier 2 Frontier IQ v2** (`1,638` items, `effort=low`, `c=8`) | **`73.54 / 100`** (`0` leaks, `0` cut) | **`387.1` comp `tok/s` sustained 2h27m · `90.85%` HumanEval in `168s` (`375.4 t/s`)** |
| [`results/openllms_bench/iq_v1_low.json`](results/openllms_bench/iq_v1_low.json) | **UK AISI `openllms-bench` Tier 1 IQ v1** (`1,108` items, 7 pillars, `effort=low`) | **`77.43 / 100`** (`0` err, `0` leaks) | **`84.38%` BFCL · `84.34%` GPQA · `83.95%` IFEval · `83.50%` MMLU-Pro · `49/60` AIME** |
| [`results/openllms_bench/concurrency_slo_off.json`](results/openllms_bench/concurrency_slo_off.json) / [`concurrency_slo_low.json`](results/openllms_bench/concurrency_slo_low.json) | **Canonical Goodput SLO Ladder** (`c=1..16`, `max_tokens=256`) | **`0` err / `0` stops** | **MAX SLO `c=8`: `465.9` OFF (`58.23/u`, `0.47s` p95) · `459.7` `low` (`57.46/u`, `0.49s` p95)** |
| [`results/openllms_bench/c1_five_workloads.json`](results/openllms_bench/c1_five_workloads.json) / [`tool_audit.json`](results/openllms_bench/tool_audit.json) | **Solo `c=1` 5-Workload & OpenAI+Anthropic Tool Audit** | **`7/7` PASS (`0` leaks)** | **`379.9` Code · `289.5` Chat · `234.5` Agentic (`9/9`) · `222.7` JSON wall · `212.8` Prose** |
| [`results/openllms_bench/prefill_ruler_strata.json`](results/openllms_bench/prefill_ruler_strata.json) | **Cold Prefill `4K→31K` + Warm `31K` + RULER 3-Needle** (`Strata v0.2.33`) | **`12/12` needles (`4/4` sums)** | **`3,820` (4K) · `5,519` (8K) · `5,538` (16K) · `5,504` (31K) · `100.4 ms` warm (`99.9%` hit)** |
| [`results/openllms_bench/voxel_8w_summary.json`](results/openllms_bench/voxel_8w_summary.json) | **`ciru-ai/voxel-race` 8-World (`= MAX SLO`, `effort=low`)** | **`8/8` built · `7/8` 3D WebGL** | **`12m 47s` · `123,457` exact GPU tokens · `161.0` wall avg / `459.7` `c=8` SLO pk** |
| [`results/wave25_qwengine_opt8_256k_sfx1.json`](results/wave25_qwengine_opt8_256k_sfx1.json) | **`qwengine v2.1 sm_86 opt8`**, **256K `k8v8`**, GPU Vision, `BK=64` MoE TC, 100% FP32 dense | **`39/41`** (`10/10` Code, **`14/16` IQ**) | **`792.1` / `487.4` coding-chat · `7,374` pp4K / `7,073` pp16K / `6,373` @ 159K (`24.9s`)** |
| [`results/wave25_strata_v0233_shkv128k_pf4096_b8.json`](results/wave25_strata_v0233_shkv128k_pf4096_b8.json) | **`Strata v0.2.33`** `--batch 8` Prod (`128K` Shared KV + CoW, `pf4096`, `mlock` PLE, 10,240 GPU) | **`36/40`** (`10/10` Code) | **`5,735` @ 27.7K (`+80.5%`!) · `307.1` solo (`131ms`) · `376.8` @ 8u / `391.0` @ 16u (`833 MiB` free)** |
| [`results/wave25_torture_strata_v0233_shkv128k_pf4096_b8.json`](results/wave25_torture_strata_v0233_shkv128k_pf4096_b8.json) | **`Strata v0.2.33`** Wave 2.5 Adversarial Torture Gate | **`ALL PASS`** | **`8/8` bit-exact · `75/75` jagged (`c=1..32`, `7.98s`) · `10,000/10,000` chaos (`0` 5xx) · `65.0 °C` max** |
| [`results/wave2_qwengine_opt2_256k_sfx1.json`](results/wave2_qwengine_opt2_256k_sfx1.json) | `qwengine v2.1 sm_86 opt2`, **256K `k8v8`**, GPU Vision, `Tile8` T=8 MMA | **`37/41`** (`10/10` Code) | **`422.4` code / `598.2` JSON (`SFX=0`) / `291.5` agentic / `279.8` prose · `6,714` @ 80K / `6,281` @ 163K (`88 ms` warm)** |
| [`results/tier1_192k_dflash2_q4sel.json`](results/tier1_192k_dflash2_q4sel.json) | Wave 1 Archive (`Strata v0.2.27`, 192K `int8`, DFlash2 `q4sel`) | `37/41` | `342.9` code / `473.8` JSON / `282.1` prose · `4,155` @ 81K / `3,848` @ 165K |

---

## 7. Reporting Guardrails & Credits

- **Single-setup lab receipts:** All metrics were captured verbatim on 1× RTX 3090 24 GB (`sm_86`, 380 W PL, Windows Server 2025 + WSL2 Docker) and saved directly in [`results/`](results/). Bare-metal Linux removes WDDM's ~1.2 GiB VRAM reserve and `/dev/dxg` launch tax for additional headroom.
- **Zero-IQ-loss discipline:** Every rejected lossy mode (`QWENGINE_DENSE_INT8=1` `34/41`, dense `FP16-acc` `opt1/opt1b/opt4/opt5/opt6/opt7` `34–36/41`, `Strata i8pf`/`f16acc` `35/41`, `Looped T=2` `34/40`, `STRATA_VHEAD_BITPLANE=1` WDDM cliff, `STRATA_BATCH_DF2=1` `-36.6%` @ `n=2`, `--batch 16` WDDM cliff) was empirically rejected and excluded from shipped recipes.
- **Upstream credits:** [Qwen4-35B-A3B](https://huggingface.co/Qwen) · [Integral-Inference NVFP4](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [satellitedown/qwengine](https://github.com/satellitedown/qwengine) · [Niko1221/Strata](https://github.com/Niko1221/Strata) · [bonellisystems/openllms-bench](https://github.com/bonellisystems/openllms-bench) · [ciru-ai/voxel-race](https://github.com/ciru-ai/voxel-race).
