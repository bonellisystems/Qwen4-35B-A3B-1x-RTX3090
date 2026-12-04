#!/usr/bin/env python3
"""Summarize Wave 1 winner benchmark JSON files in results/."""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")


def main() -> None:
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json")))
    if not files:
        raise SystemExit(f"No result files found in {RESULTS_DIR}")

    print(
        f"{'Winner Tier':30s} | {'Intel':5s} | {'C/I/T/J/V/L':13s} | "
        f"{'Prose':6s} {'Agent':6s} {'Code':6s} {'JSON':6s} | "
        f"{'lp64 P':7s} {'lp64 C':7s} | {'80K pf':6s} {'163K pf':7s} | {'Cached TTFT':13s}"
    )
    print("-" * 136)
    for path in files:
        name = os.path.basename(path)[:-5]
        d = json.load(open(path, encoding="utf-8"))
        s = d["summary"]
        sp = d["speed"]
        lc = {x["target_k"]: x for x in d.get("long_context", [])}
        bd = f"{s['code_pass']}/{s['iq_pass']}/{s['tool_pass']}/{s['json_pass']}/{s['vision_pass']}/{s['lc_pass']}"
        lpp = sp["prose"].get("mean_logprob_64") or 0.0
        lpc = sp["code"].get("mean_logprob_64") or 0.0
        c80 = lc.get(64, {}).get("cold_prefill_tps", 0.0)
        c163 = lc.get(128, {}).get("cold_prefill_tps", 0.0)
        t80 = lc.get(64, {}).get("cached_ttft_s", 0.0)
        t163 = lc.get(128, {}).get("cached_ttft_s", 0.0)
        print(
            f"{name:30s} | {s['total_pass']:2d}/{s['total_max']:2d} | {bd:13s} | "
            f"{sp['prose']['decode_tps']:6.1f} {sp['agentic']['decode_tps']:6.1f} "
            f"{sp['code']['decode_tps']:6.1f} {sp['json']['decode_tps']:6.1f} | "
            f"{lpp:7.4f} {lpc:7.4f} | {c80:6.1f} {c163:7.1f} | {t80:.3f}s/{t163:.3f}s"
        )

    print("\n--- Per-Tier Verification Details ---")
    for path in files:
        name = os.path.basename(path)[:-5]
        d = json.load(open(path, encoding="utf-8"))
        lc = {x["target_k"]: x for x in d.get("long_context", [])}
        v_ttft = [x["ttft_s"] for x in d.get("vision", [])]
        print(
            f"{name}: wall={d['wall_s']}s loops={d['summary']['loops_detected']} "
            f"vision_ttft={v_ttft} "
            f"lc80k_tok={lc.get(64, {}).get('prompt_tokens')}({lc.get(64, {}).get('cold_ttft_s')}s, dec={lc.get(64, {}).get('cold_decode_tps')}) "
            f"lc163k_tok={lc.get(128, {}).get('prompt_tokens')}({lc.get(128, {}).get('cold_ttft_s')}s, dec={lc.get(128, {}).get('cold_decode_tps')})"
        )


if __name__ == "__main__":
    main()
