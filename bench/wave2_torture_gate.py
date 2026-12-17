#!/usr/bin/env python3
"""Wave 2 Adversarial Torture, Determinism, Jagged Concurrency & Thermal Gate.

Tests:
  1. Greedy Bit-Exact Determinism Gate: runs 8 diverse prompts twice (temp=0, seed=42),
     verifying 100% byte-for-byte identity, 0 NaN/Inf/corrupt UTF-8, 0 unclosed think tags.
  2. Jagged Non-Bucket Concurrency Gate: c = [1, 3, 7, 13, 19, 32] with mixed prompt
     sizes + unique per-client arithmetic/nonce checks (proves 0 cross-slot KV leaks).
  3. Chaotic Client Swarm: N chaotic clients (default 1000, --chaos-n 10000 for full gate)
     mixing abrupt TCP RST/mid-stream drops, malformed UTF-8/JSON, missing auth (401),
     strict JSON schema requests, tool-call bursts, and valid probes.
     Requires 0 HTTP 5xx, 0 crashes, 0 leaked slots, 100% valid probe pass rate.
  4. Continuous NVML Telemetry: polls nvidia-smi every 500ms for core temp, power,
     SM/mem clocks, VRAM MiB, and clocks_throttle_reasons.active.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


class NvmlMonitor:
    def __init__(self, interval_s=0.5):
        self.interval_s = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory,memory.used,clocks_throttle_reasons.active",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, timeout=3).strip().splitlines()[0]
                parts = [p.strip() for p in out.split(",")]
                if len(parts) >= 6:
                    self.samples.append({
                        "t": time.time(),
                        "temp_c": float(parts[0]),
                        "power_w": float(parts[1]),
                        "sm_mhz": int(float(parts[2])),
                        "mem_mhz": int(float(parts[3])),
                        "vram_mib": int(float(parts[4])),
                        "throttle_hex": parts[5],
                    })
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def summary(self):
        if not self.samples:
            return {}
        throttles = sorted(set(s["throttle_hex"] for s in self.samples))
        non_idle_throttles = [
            t for t in throttles
            if t.lower() not in ("0x0000000000000000", "0x0000000000000001", "0x0000000000000004")
        ]
        return {
            "n_samples": len(self.samples),
            "temp_c_max": max(s["temp_c"] for s in self.samples),
            "temp_c_mean": round(statistics.mean(s["temp_c"] for s in self.samples), 1),
            "power_w_max": round(max(s["power_w"] for s in self.samples), 1),
            "power_w_mean": round(statistics.mean(s["power_w"] for s in self.samples), 1),
            "sm_mhz_min": min(s["sm_mhz"] for s in self.samples),
            "sm_mhz_max": max(s["sm_mhz"] for s in self.samples),
            "mem_mhz_min": min(s["mem_mhz"] for s in self.samples),
            "vram_mib_max": max(s["vram_mib"] for s in self.samples),
            "throttle_bitmasks_seen": throttles,
            "thermal_or_hw_throttle": non_idle_throttles,
        }


def make_headers(api_key):
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def stream_chat(base_url, api_key, payload, timeout=180):
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=make_headers(api_key),
    )
    t0 = time.perf_counter()
    tf = None
    prev_t = None
    itls = []
    content = []
    tool_calls = {}
    p_tok = 0
    c_tok = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        status = r.status
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            ev = json.loads(d)
            if ev.get("usage"):
                p_tok = ev["usage"].get("prompt_tokens", p_tok)
                c_tok = ev["usage"].get("completion_tokens", c_tok)
            for ch in ev.get("choices", []):
                delta = ch.get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tc = delta.get("tool_calls") or []
                if c or rc or tc:
                    now = time.perf_counter()
                    if tf is None:
                        tf = now
                    elif prev_t is not None:
                        itls.append(now - prev_t)
                    prev_t = now
                if c:
                    content.append(c)
                for item in tc:
                    idx = item.get("index", 0)
                    cur = tool_calls.setdefault(idx, {"name": "", "arguments": ""})
                    fn = item.get("function") or {}
                    cur["name"] += fn.get("name") or ""
                    cur["arguments"] += fn.get("arguments") or ""
    t1 = time.perf_counter()
    return {
        "status": status,
        "content": "".join(content),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
        "p_tok": p_tok,
        "c_tok": c_tok,
        "ttft_s": (tf - t0) if tf else (t1 - t0),
        "wall_s": t1 - t0,
        "itls": itls,
    }


def run_determinism_gate(base_url, api_key, model):
    prompts = [
        ("math", "Compute 37 * 43 + 19. Reply with ONLY the integer."),
        ("code", "Write a 6-line Python function `fib(n)` returning the n-th Fibonacci number iteratively. Code only."),
        ("json", 'Return ONLY valid minified JSON with keys "id" (int 7), "ok" (bool true), "tags" (list ["a","b"]). No markdown.'),
        ("logic", "If all bloops are razzies and no razzies are lazzies, can any bloop be a lazzie? Answer YES or NO then 1 sentence."),
        ("sql", "Write a single SQL query selecting top 3 users by total_spend from orders(user_id, amount). SQL only."),
        ("algo", "What is the time complexity of heap sort in worst case? Answer in 1 short sentence."),
        ("regex", "Give a regex matching ISO-8601 dates YYYY-MM-DD. Regex only."),
        ("physics", "State Newton's second law as an equation and define each symbol in one line."),
    ]
    mismatches = 0
    bad_tokens = 0
    results = []
    for name, p in prompts:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": p}],
            "max_tokens": 128,
            "temperature": 0.0,
            "seed": 42,
            "reasoning_effort": "none",
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        r1 = stream_chat(base_url, api_key, payload)
        r2 = stream_chat(base_url, api_key, payload)
        exact = r1["content"] == r2["content"]
        if not exact:
            mismatches += 1
        if "\ufffd" in r1["content"] or "<think>" in r1["content"] or "</think>" in r1["content"]:
            bad_tokens += 1
        results.append({
            "name": name,
            "exact": exact,
            "len": len(r1["content"]),
            "h1": hashlib.sha256(r1["content"].encode()).hexdigest()[:12],
            "h2": hashlib.sha256(r2["content"].encode()).hexdigest()[:12],
        })
    return {
        "pass": mismatches == 0 and bad_tokens == 0,
        "greedy_bit_exact": mismatches == 0,
        "mismatches": mismatches,
        "bad_tokens_or_tag_leaks": bad_tokens,
        "cases": results,
    }


def run_jagged_concurrency(base_url, api_key, model, levels):
    filler_unit = "The appellate record confirms jurisdiction under 28 U.S.C. 1291 and timely notice of appeal. "
    report = []
    for c in levels:
        def worker(i):
            a = 100 + (i * 17) % 89
            b = 11 + (i * 7) % 23
            expected = str(a + b)
            nonce = f"NONCE_{c}_{i}_{a}_{b}"
            # Jagged prompt lengths: short (40 tok), med (~600 tok), long (~2500 tok)
            reps = [0, 3, 18, 65][i % 4]
            pad = (filler_unit * reps) if reps else ""
            prompt = f"{pad}Identifier: {nonce}. Compute {a} + {b}. Reply with ONLY '{nonce}={a+b}' and nothing else."
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 64,
                "temperature": 0.0,
                "seed": 42,
                "reasoning_effort": "none",
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            try:
                r = stream_chat(base_url, api_key, payload, timeout=240)
                ok = (nonce in r["content"]) and (expected in r["content"])
                return {
                    "ok": ok,
                    "err": None if ok else f"mismatch: got {r['content'][:80]!r}",
                    "ttft_ms": r["ttft_s"] * 1000.0,
                    "wall_s": r["wall_s"],
                    "p_tok": r["p_tok"],
                    "c_tok": r["c_tok"],
                    "itls_ms": [x * 1000.0 for x in r["itls"]],
                }
            except Exception as e:
                return {"ok": False, "err": str(e), "ttft_ms": 0, "wall_s": 0, "p_tok": 0, "c_tok": 0, "itls_ms": []}

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            rows = list(ex.map(worker, range(c)))
        wall = time.perf_counter() - t0
        ok_n = sum(1 for r in rows if r["ok"])
        ttfts = sorted(r["ttft_ms"] for r in rows if r["ttft_ms"] > 0)
        all_itls = sorted(x for r in rows for x in r["itls_ms"])
        tot_out = sum(r["c_tok"] for r in rows)
        tot_in = sum(r["p_tok"] for r in rows)
        row = {
            "concurrency": c,
            "passed": ok_n,
            "total": c,
            "contamination_or_fail": c - ok_n,
            "wall_s": round(wall, 3),
            "agg_decode_tps": round(tot_out / max(0.001, wall), 1),
            "total_in_tok": tot_in,
            "total_out_tok": tot_out,
            "ttft_p50_ms": round(statistics.median(ttfts), 1) if ttfts else 0,
            "ttft_p95_ms": round(ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))], 1) if ttfts else 0,
            "ttft_p99_ms": round(ttfts[min(len(ttfts) - 1, int(0.99 * len(ttfts)))], 1) if ttfts else 0,
            "itl_p50_ms": round(statistics.median(all_itls), 2) if all_itls else 0,
            "itl_p95_ms": round(all_itls[min(len(all_itls) - 1, int(0.95 * len(all_itls)))], 2) if all_itls else 0,
            "itl_p99_ms": round(all_itls[min(len(all_itls) - 1, int(0.99 * len(all_itls)))], 2) if all_itls else 0,
        }
        report.append(row)
        print(
            f"  [jagged c={c:2d}] pass={ok_n}/{c} wall={row['wall_s']}s agg={row['agg_decode_tps']} tok/s "
            f"ttft p50/p95/p99={row['ttft_p50_ms']}/{row['ttft_p95_ms']}/{row['ttft_p99_ms']}ms "
            f"itl p95={row['itl_p95_ms']}ms",
            flush=True,
        )
    return report


def run_chaos_swarm(base_url, api_key, model, total_clients, workers):
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    stats = {
        "total": total_clients,
        "passed": 0,
        "http_5xx": 0,
        "conn_errors": 0,
        "auth_401_ok": 0,
        "bad_req_4xx_ok": 0,
        "rst_ok": 0,
        "valid_json_ok": 0,
        "valid_chat_ok": 0,
        "failures": [],
    }
    lock = threading.Lock()

    def chaos_one(idx):
        kind = idx % 10
        try:
            if kind in (0, 1, 2):
                # Malformed JSON / broken UTF-8 -> must return 4xx, never 5xx
                raw = b'{"model":"x","messages":[{"role":"user","content":"\xff\xfe\x80broken' if kind == 0 else b"{not valid json"
                req = urllib.request.Request(
                    f"{base_url.rstrip('/')}/v1/chat/completions",
                    data=raw,
                    headers=make_headers(api_key),
                )
                try:
                    with urllib.request.urlopen(req, timeout=15) as r:
                        code = r.status
                except urllib.error.HTTPError as e:
                    code = e.code
                with lock:
                    if 400 <= code < 500:
                        stats["bad_req_4xx_ok"] += 1
                        stats["passed"] += 1
                    elif code >= 500:
                        stats["http_5xx"] += 1
                        if len(stats["failures"]) < 10:
                            stats["failures"].append(f"idx={idx} bad_json got {code}")
                    else:
                        stats["passed"] += 1
            elif kind == 3 and api_key:
                # Missing/wrong auth -> must return 401
                req = urllib.request.Request(
                    f"{base_url.rstrip('/')}/v1/models",
                    headers={"Authorization": "Bearer definitely-wrong-key"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=15) as r:
                        code = r.status
                except urllib.error.HTTPError as e:
                    code = e.code
                with lock:
                    if code == 401:
                        stats["auth_401_ok"] += 1
                        stats["passed"] += 1
                    else:
                        if len(stats["failures"]) < 10:
                            stats["failures"].append(f"idx={idx} bad_auth got {code}")
            elif kind in (4, 5):
                # Health / models probe burst
                url = f"{base_url.rstrip('/')}/health" if kind == 4 else f"{base_url.rstrip('/')}/v1/models"
                req = urllib.request.Request(url, headers=make_headers(api_key))
                with urllib.request.urlopen(req, timeout=15) as r:
                    code = r.status
                with lock:
                    if code == 200:
                        stats["passed"] += 1
                    elif code >= 500:
                        stats["http_5xx"] += 1
            elif kind == 6:
                # Abrupt mid-request TCP RST / early close
                s = socket.create_connection((host, port), timeout=10)
                auth_line = f"Authorization: Bearer {api_key}\r\n" if api_key else ""
                body = json.dumps({
                    "model": model,
                    "messages": [{"role": "user", "content": f"Write a 200-word essay on number {idx}."}],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                    "stream": True,
                }).encode()
                http_req = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: {host}:{port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"{auth_line}"
                    f"Content-Length: {len(body)}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode() + body
                s.sendall(http_req)
                s.settimeout(2.0)
                try:
                    s.recv(64)
                except Exception:
                    pass
                # Send hard RST via SO_LINGER(1, 0)
                import struct as _struct
                s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, _struct.pack("ii", 1, 0))
                s.close()
                with lock:
                    stats["rst_ok"] += 1
                    stats["passed"] += 1
            elif kind == 7:
                # Strict JSON check (1 in 20 full LLM hit to keep 10k chaos fast yet real)
                if (idx // 10) % 25 == 0:
                    payload = {
                        "model": model,
                        "messages": [{"role": "user", "content": f'Return ONLY valid minified JSON: {{"k":{idx},"ok":true}}. No markdown.'}],
                        "max_tokens": 32,
                        "temperature": 0.0,
                        "seed": 42,
                        "reasoning_effort": "none",
                        "stream": True,
                    }
                    r = stream_chat(base_url, api_key, payload, timeout=120)
                    obj = json.loads(r["content"].strip().strip("`").replace("json\n", ""))
                    assert obj.get("k") == idx and obj.get("ok") is True
                    with lock:
                        stats["valid_json_ok"] += 1
                        stats["passed"] += 1
                else:
                    # Invalid HTTP method / unknown path -> 404/405
                    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/does_not_exist_{idx}", headers=make_headers(api_key))
                    try:
                        with urllib.request.urlopen(req, timeout=10) as r:
                            code = r.status
                    except urllib.error.HTTPError as e:
                        code = e.code
                    with lock:
                        if 400 <= code < 500:
                            stats["bad_req_4xx_ok"] += 1
                            stats["passed"] += 1
                        elif code >= 500:
                            stats["http_5xx"] += 1
            else:
                # Kind 8, 9: mix of /health and real LLM chat verification probes
                if (idx // 10) % 20 == 0:
                    a = (idx % 97) + 10
                    payload = {
                        "model": model,
                        "messages": [{"role": "user", "content": f"Compute {a} + 5. Reply with ONLY the integer."}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "seed": 42,
                        "reasoning_effort": "none",
                        "stream": True,
                    }
                    r = stream_chat(base_url, api_key, payload, timeout=120)
                    assert str(a + 5) in r["content"], f"expected {a+5} got {r['content']!r}"
                    with lock:
                        stats["valid_chat_ok"] += 1
                        stats["passed"] += 1
                else:
                    req = urllib.request.Request(f"{base_url.rstrip('/')}/health")
                    with urllib.request.urlopen(req, timeout=10) as r:
                        assert r.status == 200
                    with lock:
                        stats["passed"] += 1
        except Exception as e:
            with lock:
                stats["conn_errors"] += 1
                if len(stats["failures"]) < 10:
                    stats["failures"].append(f"idx={idx} kind={kind} err={e}")

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(chaos_one, range(total_clients)))
    stats["wall_s"] = round(time.perf_counter() - t0, 2)
    stats["pass"] = (stats["passed"] == total_clients and stats["http_5xx"] == 0 and stats["conn_errors"] == 0)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8095")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    ap.add_argument("--levels", default="1,3,7,13,19,32")
    ap.add_argument("--chaos-n", type=int, default=10000)
    ap.add_argument("--chaos-workers", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    mon = NvmlMonitor(interval_s=0.5)
    mon.start()

    print("=== 1. Greedy Bit-Exact Determinism Gate ===", flush=True)
    det = run_determinism_gate(args.url, args.api_key, args.model)
    print(f"  determinism pass={det['pass']} greedy_bit_exact={det['greedy_bit_exact']} mismatches={det['mismatches']}", flush=True)

    print("=== 2. Jagged Non-Bucket Concurrency Gate ===", flush=True)
    jagged = run_jagged_concurrency(args.url, args.api_key, args.model, levels)

    print(f"=== 3. Chaotic Client Swarm ({args.chaos_n} clients, {args.chaos_workers} workers) ===", flush=True)
    chaos = run_chaos_swarm(args.url, args.api_key, args.model, args.chaos_n, args.chaos_workers)
    print(
        f"  chaos pass={chaos['pass']} passed={chaos['passed']}/{chaos['total']} "
        f"5xx={chaos['http_5xx']} conn_err={chaos['conn_errors']} "
        f"rst={chaos['rst_ok']} json_ok={chaos['valid_json_ok']} chat_ok={chaos['valid_chat_ok']} wall={chaos['wall_s']}s",
        flush=True,
    )

    # Post-chaos liveness & slot leak check
    time.sleep(1.5)
    post = stream_chat(
        args.url,
        args.api_key,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Reply with ONLY the word ALIVE."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "stream": True,
        },
    )
    post_ok = "ALIVE" in post["content"].upper()
    print(f"=== 4. Post-Chaos Liveness: ok={post_ok} ({post['content'].strip()!r}) ===", flush=True)

    mon.stop()
    nvml = mon.summary()
    print(f"=== 5. NVML Thermal/Power/VRAM: {json.dumps(nvml)} ===", flush=True)

    out = {
        "url": args.url,
        "model": args.model,
        "determinism": det,
        "jagged_concurrency": jagged,
        "chaos_swarm": chaos,
        "post_chaos_alive": post_ok,
        "nvml": nvml,
        "all_gates_pass": bool(
            det["pass"]
            and all(r["contamination_or_fail"] == 0 for r in jagged)
            and chaos["pass"]
            and post_ok
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.out} | ALL_GATES_PASS={out['all_gates_pass']}", flush=True)
    sys.exit(0 if out["all_gates_pass"] else 1)


if __name__ == "__main__":
    main()
