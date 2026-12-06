# Qwen4-35B-A3B on 1× RTX 3090 (24 GB) — Wave 1 Reproducible Recipe & Benchmark Hub

![NVIDIA RTX 3090 24 GB — Qwen4-35B-A3B Wave 1 Hero](assets/rtx3090-wave1-hero.png)

> **Release:** `Wave 1` · **Date:** `2026-12-04` · **Model:** [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ4_XS`) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · **Engine:** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.27` + PRs `#7927`, `#7929`, `#7936`, `#7916`)

Reproducible build, model-packing, Docker launch, and deterministic evaluation recipe for running **Qwen4-35B-A3B** at **282–474 tok/s decode** and **4,155 tok/s cold prefill (80K)** with **192K `int8` KV cache**, **100% GPU-resident MoE experts (`10,240/10,240`)**, **CUDA DFlash2 speculative decoding**, and **CPU Vision (`0 MiB` VRAM)** on a **single 24 GB NVIDIA GeForce RTX 3090 (`sm_86`)** — with zero quantization degradation and full raw benchmark logs included.

---

## 1. Active Machine & Runtime Stack

| Component | Configuration |
|---|---|
| **GPU** | 1× NVIDIA GeForce RTX 3090 24 GB (`sm_86`, Ampere, 936 GB/s GDDR6X, 380 W power limit, locked graphics clocks `1800–2115 MHz`) |
| **Host CPU / RAM** | AMD Ryzen 9 3900X (12C/24T) · 128 GB DDR4 (PLE table locked in host RAM via `--ple-io ram`, 12 CPU threads for `strata-vision`) |
| **OS / Container Runtime** | Windows 11 Host + WSL2 Ubuntu 24.04 + Docker + NVIDIA Container Toolkit (`CUDA 12.8.1`) |
| **Primary Engine (Tier 1 & 2)** | `Niko1221/Strata` `v0.2.27` (`117c554a84`) + PRs `#7927` (Qwen4 CUDA DFlash2), `#7929` (tap span reset), `#7936` (256×8 router), `#7916` (`GRAPH_PRIO`/`LFUSE_PAIR`), compiled with `-DSTRATA_GEOMETRY=q4_lite` for `sm_86` |
| **MTP Engine (Tier 3)** | `alesha-pro/Strata` `qwen4-opt` (`v0.2.25` + `route_and_plan_256x8`), compiled with `-DSTRATA_GEOMETRY=q4_lite` for `sm_86` |
| **Weights & Drafters** | `Qwen4-35B-A3B-UD-IQ4_XS` (`trunk40`, `16.25 GiB` all 10,240 experts in VRAM) · `mmproj-F16.gguf` on CPU (`0 MiB` VRAM) · `RadixArk/Qwen4-35B-A3B-Dflash2` (`q4sel` `212 MiB` / `q4_0` `387 MiB`) · Native Q4_0 MTP + 40.5K EN draft vocab |

---

## 2. Wave 1 Winner Scorecard

All three Wave 1 winners keep **100% of MoE experts resident in VRAM (`10,240/10,240`)**, **`int8` KV cache**, **CPU Vision enabled**, **`--prefill 4096`**, and stay cleanly below the Windows 11 WDDM eviction ceiling (`<= 23,250 MiB`).

| Tier | Role | Drafter & Key Knobs | Context (`int8` KV) | Peak VRAM | 41-pt Intel (`C/I/T/J/V/L`) | Prose / Agentic / Code / JSON (tok/s) | Peak Cold Prefill (80K / 163K) | Cached TTFT (80K / 163K) | Raw Data |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Tier 1** *(Recommended)* | **Max Speed + 192K Context** | CUDA DFlash2 `q4sel` (`212 MiB`), `--spec 8 --draft-conf 0.35`, lossless `Q8_INPLACE` | **`196,608`** | `23,068 MiB` | `37/41`* (`9/13/6/4/3/2`) | **`282.1`** / **`278.3`** / **`342.9`** *(451 peak)* / **`473.8`** | **`4,154.6`** / `3,847.7` | `0.188s` / **`0.139s`** | [`tier1_192k_dflash2_q4sel.json`](results/tier1_192k_dflash2_q4sel.json) |
| **Tier 2** | **Strict 38/41 DFlash2** | CUDA DFlash2 `q4_0` (BF16 selector, `387 MiB`), `--spec 8 --draft-conf 0.35`, `Q8_INPLACE` | `163,840` | `22,862 MiB` | **`38/41`** (`10/13/6/4/3/2`) | `248.5` / **`279.3`** / `332.1` / `451.6` | `4,109.3` / `3,859.9` | `0.186s` / `0.140s` | [`tier2_160k_dflash2_bf16sel.json`](results/tier2_160k_dflash2_bf16sel.json) |
| **Tier 3** | **Bit-Exact 38/41 MTP** | Native Q4_0 MTP + 40.5K EN vocab, `--spec 4 --spec-min-p 0.35` | `163,840` | `23,090 MiB` | **`38/41`** *(SHA-exact)* | `254.5` / `260.8` / `295.1` / `346.1` | **`4,154.8`** / **`3,864.5`** | **`0.108s`** / `0.151s` | [`tier3_160k_mtp_bitexact.json`](results/tier3_160k_mtp_bitexact.json) |

*\*Tier 1 uses the exact same `UD-IQ4_XS` target weights, lossless `int8` KV cache, and lossless target-verified DFlash2 as Tier 2; see Section 4 for the logprob parity proof and single-prompt greedy tie-break note.*

---

## 3. Context Depth Scaling & Prefix Caching (`reasoning_effort="none"`)

Each tier is evaluated on a synthetic 3-needle multi-hop arithmetic retrieval task (`ALPHA=137`, `BETA=249`, `GAMMA=418` → `SUM=804`, followed by a cached turn computing `GAMMA - ALPHA = 281`) at both **~80K** and **~163K** prompt tokens.

| Tier | Depth (~80K Prompt) | Cold Prefill (80K) | Decode @ 80K | Cached TTFT (80K) | Depth (~163K Prompt) | Cold Prefill (163K) | Decode @ 163K | Cached TTFT (163K) | 3-Needle + Follow-up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Tier 1 (`192K` DFlash2 `q4sel`)** | `81,520 tok` | **`4,154.6 tok/s`** (`19.62s`) | **`350.6 tok/s`** | `0.188s` | `165,029 tok` | `3,847.7 tok/s` (`42.89s`) | **`345.2 tok/s`** | **`0.139s`** | **PASS (`6/6` needles + `2/2` sums)** |
| **Tier 2 (`160K` DFlash2 `BF16-sel`)** | `79,406 tok` | `4,109.3 tok/s` (`19.32s`) | `317.8 tok/s` | `0.186s` | `160,801 tok` | `3,859.9 tok/s` (`41.66s`) | **`401.0 tok/s`** | `0.140s` | **PASS (`6/6` needles + `2/2` sums)** |
| **Tier 3 (`160K` MTP Bit-Exact)** | `80,463 tok` | **`4,154.8 tok/s`** (`19.37s`) | `276.4 tok/s` | **`0.108s`** | `162,915 tok` | **`3,864.5 tok/s`** (`42.16s`) | `263.7 tok/s` | `0.151s` | **PASS (`6/6` needles + `2/2` sums)** |

Key scaling takeaway:
- Switching `--prefill` from `512` to `4096` increases long-context prefill throughput by **+53%** (from `2,710` → **`4,155 tok/s`** at 80K, and `2,576` → **`3,865 tok/s`** at 163K), cutting a cold 163K prompt ingest from `~63s` down to **`42s`**.
- Prefix-cached follow-up turns at **163K context** return first token in **`139–151 ms`** while sustaining **`345–401 tok/s`** decode under DFlash2.

---

## 4. Intelligence, Tool Calling, Structured Output, Vision & Stability

Every Wave 1 winner is validated with [`bench/eval_qwen4.py`](bench/eval_qwen4.py) (`temperature=0.0`, `~95s` full wall-clock run) across 6 orthogonal tracks (**41 scored items** + 512-token anti-loop + 64-token logprob probes):

| Tier | `Code-10` (Exec Unit Tests) | `IQ-16` (12 Direct + 4 Low-Reason) | `Tool-6` (OpenAI Fn-Call) | `JSON-4` (Strict Schema) | `Vision-3` (CPU `strata-vision`) | `LongCtx-2` (80K + 163K) | Anti-Loop (`max_12gram`) | Mean Logprob (`lp64` Prose / Code) |
|---|---|---|---|---|---|---|---|---|
| **Tier 1 (`192K` DFlash2 `q4sel`)** | `9/10` | **`13/16`** | **`6/6`** | **`4/4`** | **`3/3`** (`0.33–0.35s`) | **`2/2`** | `1` (**`0` loops**) | `-0.1897` / **`-0.1996`** |
| **Tier 2 (`160K` DFlash2 `BF16-sel`)** | **`10/10`** | **`13/16`** | **`6/6`** | **`4/4`** | **`3/3`** (`0.32–0.57s`) | **`2/2`** | `1` (**`0` loops**) | `-0.2070` / `-0.2006` |
| **Tier 3 (`160K` MTP Bit-Exact)** | **`10/10`** | **`13/16`** | **`6/6`** | **`4/4`** | **`3/3`** (`0.31–0.35s`) | **`2/2`** | `1` (**`0` loops**) | `-0.1810` / `-0.2114` |

**Exactness & Quality Notes:**
- **Zero quantization degradation across all 3 tiers:** All tiers run the exact same `UD-IQ4_XS` target weights, lossless `int8` KV cache, and lossless speculative verification (the target model verifies and accepts/rejects every drafted token). Mean 64-token logprobs on Code are actually slightly higher on Tier 1 (`-0.1996`) than Tier 3 (`-0.2114`).
- **Why Tier 1 scores `37/41` vs Tier 2/3 `38/41`:** Under `temperature=0.0` greedy decoding, wider speculative verify batches (`T=5..8`) execute different CUDA reduction orders than `T=1..4`. On a single tie-break token inside `Code-10/expr_eval`, Tier 1 chooses an inner-function scoping layout that triggers `UnboundLocalError: '_tokenize'`, while passing every other Code, IQ (`13/16`), Tool (`6/6`), JSON (`4/4`), Vision (`3/3`), and Long-Context (`2/2`) check with `0` repetition loops. If your workflow requires strict `10/10` on greedy `Code-10`, use **Tier 2** (`38/41` with DFlash2) or **Tier 3** (`38/41` bit-exact MTP).
- **Per-task peak decode speed (Tier 1 engine telemetry):** Individual algorithmic coding prompts routinely exceed the 512-token synthetic code prompt average (`342.9 tok/s`), reaching **`451.3 tok/s`** (`lru_cache`), **`446.4 tok/s`** (`regex_match`), and **`431.9 tok/s`** (`trie_delete`).

---

## 5. Architecture & Optimization Notes (Why This Fits 24 GB at 282–474 tok/s)

1. **100% GPU-Resident MoE (`10,240/10,240` experts in `16.25 GiB`):** Losing even a handful of experts (`10,219/10,240`) drops Strata off its zero-doorbell device-side CUDA graph hit path. Keeping `--expert-cache 10240` with `--ple-io ram` (20B n-gram PLE table locked in host RAM) and CPU `strata-vision` (`0 MiB` VRAM) preserves full graph capture on every token.
2. **DFlash2 `q4sel` (`212.3 MiB`) = Double Win on 24 GB:** Quantizing only the DFlash2 candidate selector codebooks to Q4_0 (`--q4_0-selector`) cuts drafter VRAM by `174 MiB` vs BF16-selector (`386.6 MiB`) and by **`~285 MiB` vs MTP (`497 MiB`)**. That simultaneously:
   - Reduces selector DRAM bandwidth 4× on every draft step (**`+33.6 tok/s` prose, `+10.8 tok/s` code, `+22.2 tok/s` JSON** vs BF16 selector).
   - Unlocks **`196,608` (`192K`) `int8` KV cache** inside Windows 11's WDDM VRAM budget (`23,068 MiB`).
3. **Lossless `STRATA_Q8_INPLACE=1` + Graph Overlap Controls:**
   - `STRATA_Q8_INPLACE=1`, `STRATA_Q8_INPLACE_MIN_OUT=1`, `STRATA_Q8_SM60_BPS=6` repack 190 dense `Q8_0` matrices in-place (`+0.0 MiB` VRAM, same int8 values and fp16 scales — no requantization) into aligned `qs`/`d` planes, adding **`+21 to +25 tok/s`** across wider DFlash2 verify batches (`T=1..8`).
   - `STRATA_GRAPH_PRIO=1` + `STRATA_LFUSE_PAIR=0` keep the forked shared-expert stream from saturating Ampere SMs against concurrent MoE kernels inside captured verify graphs.
   - `--draft-conf 0.35` trims speculative windows when cumulative selector probability falls below `0.35`, preventing wasted `T=7,8` verify cycles on Ampere (`+10 to +26 tok/s` over lower thresholds).
4. **Windows 11 WDDM vs. Headless Linux Headroom:**
   - On Windows 11 + WSL2, WDDM reserves `~1.2–1.5 GiB` of the 24,576 MiB framebuffer; crossing `~23.5 GiB` triggers WDDM paging and slows decode by ~25%. Setting `--vram-reserve-mib 900` caps usage at `22.8–23.1 GiB` and guarantees zero eviction.
   - On **headless Linux** (no WDDM overhead), edit `launch/tier1_192k_dflash2_q4sel.json` to `--max-context 262144` and `--vram-reserve-mib 64` to unlock full **256K `int8` KV** with all 10,240 experts resident.

---

## 6. Quick Start — Build, Pack, Launch & Verify

### Prerequisites
- NVIDIA RTX 3090 (24 GB, `sm_86`) with recent NVIDIA driver (`>= 570` for CUDA 12.8)
- Linux or Windows 11 + WSL2 with Docker + NVIDIA Container Toolkit
- `>= 32 GB` system RAM (`>= 64 GB` recommended for `--ple-io ram` + conversation cache) and `~60 GB` free NVMe disk
- Hugging Face CLI (`pip install -U huggingface_hub`)

### Step 1: Build the `sm_86` Strata `v0.2.27` + CUDA DFlash2 Docker Image

```bash
git clone https://github.com/bonellisystems/Qwen4-35B-A3B-1x-RTX3090.git
cd Qwen4-35B-A3B-1x-RTX3090

bash build/build_strata_v0227.sh
```

This clones `Niko1221/Strata` at `v0.2.27` (`117c554a84`), merges PRs `#7927`, `#7929`, `#7936`, and `#7916`, and compiles `strata` (`-DSTRATA_GEOMETRY=q4_lite`, `sm_86`) + `strata-vision` into image `strata:v0227-dflash2-sm86`.

### Step 2: Download & Pack Qwen4-35B-A3B + DFlash2 Artifacts

```bash
export MODEL_DIR=/path/to/models/Qwen4-35B-A3B-Strata
bash build/prepare_models.sh "$MODEL_DIR"
```

This downloads `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS` shards 1 & 2, `mtp-Qwen4-35B-A3B-Q8_0.gguf`, `mmproj-F16.gguf`) and `RadixArk/Qwen4-35B-A3B-Dflash2`, splits `trunk40`, builds `pack-trunk40`, generates `expert-profile-40x256.bin`, packs the 40.5K EN draft vocab + Q4_0 MTP runtime, and produces both `qwen4-dflash2-q4_0-q4sel.pack` (`212 MiB`) and `qwen4-dflash2-q4_0.pack` (`387 MiB`).

### Step 3: Launch a Wave 1 Winner Tier

```bash
# Tier 1 (Recommended): 192K int8 KV + CUDA DFlash2 q4sel (282/278/343/474 tok/s, 4,155 @ 80K)
bash launch/run_tier1_192k_dflash2.sh "$MODEL_DIR"

# Tier 2 (Strict 38/41 DFlash2): 160K int8 KV + CUDA DFlash2 BF16 selector
bash launch/run_tier2_160k_dflash2.sh "$MODEL_DIR"

# Tier 3 (Bit-Exact 38/41 MTP): 160K int8 KV + Native Q4_0 MTP
bash launch/run_tier3_160k_mtp.sh "$MODEL_DIR"
```

The OpenAI-compatible (`/v1/chat/completions`) and Anthropic-compatible (`/v1/messages`) API server listens on `http://127.0.0.1:8095`.

### Step 4: Verify on Your Hardware

```bash
# Full 41-point Intelligence + Speed + Vision + 80K & 163K Long-Context eval (~95s)
python3 bench/eval_qwen4.py \
  --base http://127.0.0.1:8095 \
  --model Qwen4-35B-A3B \
  --label my_3090_tier1 \
  --with-128k \
  --out results/my_run.json

# Print Wave 1 scorecard from raw JSON artifacts
python3 bench/summarize_winners.py
```

---

## 7. Wave 1 Achievements & Wave 2 Roadmap

- [x] **DONE** · `Wave 1` · Built `strata:v0227-dflash2-sm86` (`Niko1221/Strata` `v0.2.27` + PRs `#7927`, `#7929`, `#7936`, `#7916`) with `-DSTRATA_GEOMETRY=q4_lite` and CPU `strata-vision` (`0 MiB` VRAM).
- [x] **DONE** · `Wave 1` · Fit **192K `int8` KV + 100% resident MoE (`10,240/10,240`) + CUDA DFlash2 `q4sel` + CPU Vision** cleanly inside Windows 11 WDDM (`23,068 / 24,576 MiB`).
- [x] **DONE** · `Wave 1` · Achieved **`282.1` prose / `278.3` agentic / `342.9` code (`451` peak) / `473.8` JSON** and **`4,155 tok/s` @ 80K / `3,848 tok/s` @ 165K** cold prefill (`0.139s` cached TTFT) with `0` loops and logprob parity.
- [x] **DONE** · `Wave 1` · Verified strict **`38/41`** (`10/10` Code, `13/16` IQ, `6/6` Tool, `4/4` JSON, `3/3` Vision, `2/2` LongCtx) across both DFlash2 (Tier 2) and bit-exact MTP (Tier 3).
- [ ] **NEXT** · `Wave 2` · Bare-metal Linux (`256K int8` KV without WDDM overhead) and native Windows `strata.exe` build (eliminating WSL2 `/dev/dxg` launch overhead).
- [ ] **NEXT** · `Wave 2` · Evaluate higher-bpw `UD-IQ4_NL` with DFlash2 `q4sel` for higher intelligence ceiling.
- [ ] **NEXT** · `Wave 2` · Multi-stream concurrent goodput & full UK AISI `inspect_evals` / extended coding benchmark pass.

---

## 8. Repository Layout

```text
Qwen4-35B-A3B-1x-RTX3090/
├── README.md
├── LICENSE
├── build/
│   ├── Dockerfile.sm86                   # CUDA 12.8 sm_86 q4_lite + strata-vision build
│   ├── build_strata_v0227.sh             # Upstream v0.2.27 + PRs #7927/#7929/#7936/#7916 build script
│   └── prepare_models.sh                 # HF download + trunk40 split/pack + MTP + DFlash2 pack
├── launch/
│   ├── tier1_192k_dflash2_q4sel.json     # Tier 1 config (192K int8 + DFlash2 q4sel)
│   ├── tier2_160k_dflash2_bf16sel.json   # Tier 2 config (160K int8 + DFlash2 BF16 selector)
│   ├── tier3_160k_mtp_bitexact.json      # Tier 3 config (160K int8 + Native MTP)
│   ├── run_tier1_192k_dflash2.sh         # One-command Docker launcher (Tier 1)
│   ├── run_tier2_160k_dflash2.sh         # One-command Docker launcher (Tier 2)
│   └── run_tier3_160k_mtp.sh             # One-command Docker launcher (Tier 3)
├── bench/
│   ├── eval_qwen4.py                     # Deterministic 41-pt Intelligence + Speed + LongCtx + Vision harness
│   └── summarize_winners.py              # Rebuilds Wave 1 summary table from results/*.json
└── results/
    ├── tier1_192k_dflash2_q4sel.json     # Raw measured output (Tier 1)
    ├── tier2_160k_dflash2_bf16sel.json   # Raw measured output (Tier 2)
    └── tier3_160k_mtp_bitexact.json      # Raw measured output (Tier 3)
```

---

## 9. Reporting Guardrails

- **Single-setup lab results:** All numbers reflect this exact hardware, OS/driver stack (Windows 11 + WSL2 Docker, CUDA 12.8, 380 W RTX 3090), engine build, and quantization — do not generalize to all RTX 3090 configurations (e.g., 300 W cards, bare-metal Linux, or PCIe eGPUs will differ).
- **Single-stream measurements:** Wave 1 reports single-stream (`batch=1`) greedy throughput (`temperature=0.0`); multi-user aggregate throughput and concurrent goodput are tracked for Wave 2.
- **Exactness vs. wide-verify transparency:** Bit-exact MTP (`Tier 3`, SHA-identical across runs) is reported separately from wide-batch DFlash2 (`Tier 1` & `Tier 2`), and the single greedy FP-reduction-order difference on Tier 1 is explicitly disclosed rather than hidden.
- **No synthetic extrapolation:** Every throughput, TTFT, logprob, and pass/fail figure in this document is taken verbatim from the raw JSON artifacts committed in [`results/`](results/).

---

## Credits & Upstream Projects

- Model: [Qwen4-35B-A3B](https://huggingface.co/Qwen) · GGUF Quantization: [Unsloth (`unsloth/Qwen4-35B-A3B-GGUF`)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · DFlash2 Drafter: [RadixArk (`RadixArk/Qwen4-35B-A3B-Dflash2`)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- Inference Engine: [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.27` + PRs `#7927`, `#7929`, `#7936`, `#7916`) and [alesha-pro/Strata (`qwen4-opt`)](https://github.com/alesha-pro/Strata)
