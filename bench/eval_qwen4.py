#!/usr/bin/env python3
"""Fast, deterministic intelligence + fidelity + speed benchmark for Qwen4-35B-A3B.

Runs in ~65s (fast mode, 64K long-context) or ~120s (--with-128k).
Saves a structured JSON report and supports --compare against a saved baseline JSON.

Suites:
  1. Code-10:   10 hard Python algorithmic problems, extracted and executed against unit tests.
  2. IQ-16:     12 direct (reasoning=none) + 4 multi-step (reasoning=medium) math/logic/CS problems.
  3. Tool-6:    6 OpenAI function-calling tests (typed args, nested args, parallel, no-call, follow-up).
  4. JSON-4:    4 strict JSON schema + constraint tests, parsed & validated.
  5. Vision-3:  3 programmatic PNGs (split colors, shape counting, 2x2 quadrant spatial binding).
  6. LC-Multi:  64K (+ optional 128K) cold prefill + 3-needle multi-hop arithmetic + cached TTFT.
  7. Speed-4:   Prose, Code, JSON, Agentic decode tok/s + 12-gram anti-loop + greedy fingerprint.
"""
import argparse
import base64
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import urllib.request
import zlib
from collections import Counter


def post_chat(base_url, payload, timeout=600):
    hdrs = {"Content-Type": "application/json"}
    api_key = os.environ.get("API_KEY", "").strip()
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
    )
    t0 = time.perf_counter()
    if payload.get("stream"):
        tf = tl = None
        usage = None
        content = []
        reasoning = []
        tool_calls_map = {}
        logprobs_list = []
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                ev = json.loads(d)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices", []):
                    delta = ch.get("delta", {})
                    c = delta.get("content") or ""
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    tc = delta.get("tool_calls") or []
                    if c or rc or tc:
                        now = time.perf_counter()
                        if tf is None:
                            tf = now
                        tl = now
                    if c:
                        content.append(c)
                    if rc:
                        reasoning.append(rc)
                    for item in tc:
                        idx = item.get("index", 0)
                        cur = tool_calls_map.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                        if item.get("id"):
                            cur["id"] = item["id"]
                        fn = item.get("function", {})
                        if fn.get("name"):
                            cur["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            cur["function"]["arguments"] += fn["arguments"]
                    lp = ch.get("logprobs")
                    if lp and isinstance(lp, dict) and lp.get("content"):
                        logprobs_list.extend(lp["content"])
        t_end = time.perf_counter()
        n_in = (usage or {}).get("prompt_tokens", 0)
        n_out = (usage or {}).get("completion_tokens", 0)
        ttft = (tf - t0) if tf else (t_end - t0)
        dec_dt = (tl - tf) if (tf and tl and tl > tf) else 0.0
        dec_tps = (n_out - 1) / dec_dt if (dec_dt > 0 and n_out > 1) else 0.0
        pf_tps = n_in / ttft if (ttft > 0 and n_in > 0) else 0.0
        return {
            "content": "".join(content),
            "reasoning": "".join(reasoning),
            "tool_calls": [tool_calls_map[k] for k in sorted(tool_calls_map)],
            "prompt_tokens": n_in,
            "completion_tokens": n_out,
            "ttft_s": ttft,
            "wall_s": t_end - t0,
            "decode_tps": dec_tps,
            "prefill_tps": pf_tps,
            "logprobs": logprobs_list,
        }
    else:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            ev = json.loads(r.read().decode("utf-8", "replace"))
        t_end = time.perf_counter()
        msg = ev["choices"][0]["message"]
        usage = ev.get("usage", {})
        lp = ev["choices"][0].get("logprobs")
        return {
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "ttft_s": t_end - t0,
            "wall_s": t_end - t0,
            "decode_tps": 0.0,
            "prefill_tps": 0.0,
            "logprobs": (lp.get("content") if isinstance(lp, dict) else []) or [],
        }


def max_ngram_repeat(text, n=12):
    toks = text.split()
    if len(toks) < n:
        return 0
    c = Counter(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))
    return max(c.values()) if c else 0


def extract_python(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        return "\n\n".join(blocks)
    return text.strip()


# ======================== 1. CODE-10 ========================
CODE_TASKS = [
    (
        "lru_cache",
        "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (return -1 if missing), and `put(self, key: int, value: int) -> None` in O(1) time. Output ONLY Python code inside a ```python``` block.",
        """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
c.put(1, 100); c.put(4, 40)
assert c.get(3) == -1 and c.get(1) == 100 and c.get(4) == 40
c0 = LRUCache(0); c0.put(1, 1); assert c0.get(1) == -1
""",
    ),
    (
        "topo_sort_cycle",
        "Write a Python function `topo_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]` returning the lexicographically smallest topological ordering of nodes 0..num_nodes-1 (each edge (u, v) means u before v), or [] if a cycle exists. Output ONLY Python code in a ```python``` block.",
        """
assert topo_sort(4, [(0, 2), (1, 2), (2, 3)]) == [0, 1, 2, 3]
assert topo_sort(4, [(3, 1), (2, 0)]) == [2, 0, 3, 1]
assert topo_sort(3, [(0, 1), (1, 2), (2, 0)]) == []
assert topo_sort(3, []) == [0, 1, 2]
""",
    ),
    (
        "regex_match",
        "Write a Python function `is_match(s: str, p: str) -> bool` implementing full-string regex matching supporting '.' (any single char) and '*' (zero or more of preceding element), WITHOUT importing `re`. Output ONLY Python code in a ```python``` block.",
        """
assert is_match("aa", "a") is False
assert is_match("aa", "a*") is True
assert is_match("ab", ".*") is True
assert is_match("aab", "c*a*b") is True
assert is_match("mississippi", "mis*is*p*.") is False
assert is_match("mississippi", "mis*is*ip*.") is True
assert is_match("", "a*b*c*") is True
""",
    ),
    (
        "merge_intervals",
        "Write a Python function `insert_and_merge(intervals: list[list[int]], new_interval: list[int]) -> list[list[int]]` that inserts `new_interval` into a possibly unsorted list of intervals (touching endpoints like [1,2] and [2,3] merge into [1,3]) and returns sorted non-overlapping merged intervals. Output ONLY Python code in a ```python``` block.",
        """
assert insert_and_merge([[5,7],[1,3]], [2,5]) == [[1,7]]
assert insert_and_merge([], [4,8]) == [[4,8]]
assert insert_and_merge([[1,2],[3,5],[6,7],[8,10],[12,16]], [4,8]) == [[1,2],[3,10],[12,16]]
assert insert_and_merge([[1,5]], [2,3]) == [[1,5]]
""",
    ),
    (
        "expr_eval",
        "Write a Python function `eval_expr(expr: str) -> int` that evaluates an integer arithmetic expression supporting +, -, *, / (truncating toward zero like C/Python int(a/b)), unary minus, parentheses, and spaces, WITHOUT using `eval` or `exec` or `ast`. Output ONLY Python code in a ```python``` block.",
        """
assert eval_expr("3 + 2 * 2") == 7
assert eval_expr(" (1 + (4 + 5 + 2) - 3) + (6 + 8) ") == 23
assert eval_expr("-7 / 2") == -3
assert eval_expr("10 - 2 * (3 + 4) - -5") == 1
assert eval_expr("-(2 + 3) * -(4 - 1)") == 15
""",
    ),
    (
        "dijkstra",
        "Write a Python function `shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int` for a directed graph with non-negative edge weights (u, v, w) returning shortest distance from src to dst, or -1 if unreachable. Output ONLY Python code in a ```python``` block.",
        """
assert shortest_path(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3) == 4
assert shortest_path(3, [(0,1,5)], 0, 2) == -1
assert shortest_path(2, [(0,1,0)], 0, 1) == 0
assert shortest_path(3, [], 1, 1) == 0
""",
    ),
    (
        "median_stream",
        "Write a Python class `MedianFinder` with `add_num(self, num: int) -> None` and `find_median(self) -> float` supporting O(log n) insertion and O(1) median query. Output ONLY Python code in a ```python``` block.",
        """
mf = MedianFinder()
for x in [5, 15, 1, 3]:
    mf.add_num(x)
assert abs(mf.find_median() - 4.0) < 1e-9
mf.add_num(2)
assert abs(mf.find_median() - 3.0) < 1e-9
mf.add_num(-10)
assert abs(mf.find_median() - 2.5) < 1e-9
""",
    ),
    (
        "trie_delete",
        "Write a Python class `Trie` with `insert(word: str)`, `search(word: str) -> bool`, `starts_with(prefix: str) -> bool`, and `delete(word: str) -> bool` (returns True if word existed and was removed, False otherwise; properly cleans unused nodes so starts_with reflects deletion). Output ONLY Python code in a ```python``` block.",
        """
t = Trie()
t.insert("apple"); t.insert("app")
assert t.search("apple") and t.search("app") and t.starts_with("appl")
assert t.delete("apple") is True
assert not t.search("apple") and t.search("app") and not t.starts_with("appl") and t.starts_with("ap")
assert t.delete("apple") is False
assert t.delete("app") is True and not t.starts_with("a")
""",
    ),
    (
        "lca_bst_or_bt",
        "Write a Python function `min_window(s: str, t: str) -> str` returning the minimum window substring of `s` containing every character in `t` (including duplicates), or '' if none exists, in O(|s|+|t|) time. Output ONLY Python code in a ```python``` block.",
        """
assert min_window("ADOBECODEBANC", "ABC") == "BANC"
assert min_window("a", "a") == "a"
assert min_window("a", "aa") == ""
assert min_window("aaabbbccc", "abc") in ("abbbcc", "abbbc") or len(min_window("aaabbbccc", "abc")) == 5
assert min_window("cabwefgewcwaefgcf", "cae") == "cwae"
""",
    ),
    (
        "token_bucket",
        "Write a Python class `TokenBucket` with `__init__(self, capacity: float, refill_rate: float)` (tokens/sec, starts full at t=0) and `allow(self, now: float, cost: float = 1.0) -> bool` that refills lazily based on `now` (clamped at `capacity`) and consumes `cost` iff enough tokens are available. Output ONLY Python code in a ```python``` block.",
        """
tb = TokenBucket(5.0, 2.0)
assert tb.allow(0.0, 3.0) is True
assert tb.allow(0.0, 3.0) is False
assert tb.allow(0.5, 3.0) is True   # 2 + 1 = 3 -> 0 left
assert tb.allow(10.0, 5.0) is True  # clamped at 5 -> 0 left
assert tb.allow(10.0, 0.1) is False
""",
    ),
]


# ======================== 2. IQ-16 ========================
# (id, effort, prompt, validator_fn)
def _int_eq(target):
    def check(txt):
        nums = re.findall(r"-?\d+", txt.replace(",", ""))
        return bool(nums) and int(nums[-1]) == target
    return check


def _str_in(targets):
    def check(txt):
        low = txt.strip().lower()
        return any(t.lower() in low for t in targets)
    return check


IQ_TASKS = [
    # 12 direct (reasoning_effort="none")
    ("iq01_arith", "none", "Compute 347 * 289 - 14285. Reply with ONLY the final integer.", _int_eq(347 * 289 - 14285)),
    ("iq02_mod", "none", "What is 7^2026 mod 13? Reply with ONLY the final integer.", _int_eq(pow(7, 2026, 13))),
    ("iq03_comb", "none", "How many distinct permutations of the letters in MISSISSIPPI exist? Reply with ONLY the final integer.", _int_eq(34650)),
    ("iq04_gcd", "none", "Find the smallest positive integer n such that n ≡ 2 (mod 3), n ≡ 3 (mod 5), and n ≡ 2 (mod 7). Reply with ONLY the final integer.", _int_eq(23)),
    ("iq05_prob", "none", "You roll two fair 6-sided dice. Given that the sum is at least 9, what is the probability that at least one die shows a 6? Express as a reduced fraction a/b ONLY.", _str_in(["7/10"])),
    ("iq06_logic_knights", "none", "On an island of knights (always tell truth) and knaves (always lie), A says: 'At least one of us is a knave' (referring to A and B). What are A and B? Reply ONLY as 'A=<knight/knave>, B=<knight/knave>'.", lambda t: "a=knight" in t.lower().replace(" ", "") and "b=knave" in t.lower().replace(" ", "")),
    ("iq07_bitops", "none", "What is (0xA5 ^ 0x3C) + ((1 << 7) >> 2) in decimal? Reply with ONLY the final integer.", _int_eq((0xA5 ^ 0x3C) + ((1 << 7) >> 2))),
    ("iq08_series", "none", "Find the sum of all integers from 1 to 200 that are divisible by 3 or 5 (not double counting multiples of 15). Reply with ONLY the final integer.", _int_eq(sum(x for x in range(1, 201) if x % 3 == 0 or x % 5 == 0))),
    ("iq09_sql_logic", "none", "A table has 5 rows with column x = [10, 20, NULL, 30, NULL]. What does `SELECT COUNT(*) - COUNT(x)` return in standard SQL? Reply with ONLY the final integer.", _int_eq(2)),
    ("iq10_clock", "none", "What is the smaller angle in degrees between the hour and minute hands of a clock at 3:40? Reply with ONLY the final integer.", _int_eq(130)),
    ("iq11_graph", "none", "A connected planar graph has 12 vertices and 20 edges. How many faces (including the outer infinite face) does it have? Reply with ONLY the final integer.", _int_eq(10)),
    ("iq12_trick", "none", "A farmer has 17 sheep. All but 9 die. How many sheep are left alive? Reply with ONLY the final integer.", _int_eq(9)),
    # 4 hard multi-step (reasoning_effort="low")
    ("iq13_hard_dp", "low", "How many binary strings of length 10 have NO two consecutive 1s? Reply with ONLY the final integer on the last line.", _int_eq(144)),
    ("iq14_hard_num", "low", "How many trailing zeros are in 100! (100 factorial)? Reply with ONLY the final integer on the last line.", _int_eq(24)),
    ("iq15_hard_sys", "low", "A 3-stage pipeline has stage latencies 4ns, 7ns, 5ns (non-pipelined total 16ns) and 1ns register overhead per stage. What is the total time in ns to complete 100 independent instructions in the pipelined processor? Reply with ONLY the final integer on the last line.", _int_eq((7 + 1) * (100 + 3 - 1))),
    ("iq16_hard_game", "low", "In a tournament of 37 players (single elimination, no ties), how many matches must be played in total to determine the champion? Reply with ONLY the final integer on the last line.", _int_eq(36)),
]


# ======================== 3. TOOL-6 ========================
TOOLS_DEF = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_metrics",
            "description": "Query GPU cluster metrics for a host and time window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "host": {"type": "string"},
                    "metrics": {"type": "array", "items": {"type": "string"}},
                    "window_minutes": {"type": "integer"},
                },
                "required": ["host", "metrics", "window_minutes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "restart_service",
            "description": "Restart a systemd or docker service on a host.",
            "parameters": {
                "type": "object",
                "properties": {
                    "host": {"type": "string"},
                    "service": {"type": "string"},
                    "graceful": {"type": "boolean"},
                },
                "required": ["host", "service", "graceful"],
            },
        },
    },
]


def run_tool_suite(base, model):
    results = []
    # T1: simple tool call
    r = post_chat(base, {
        "model": model, "temperature": 0.0, "max_tokens": 128, "reasoning_effort": "none",
        "tools": TOOLS_DEF, "tool_choice": "auto",
        "messages": [{"role": "user", "content": "What is the weather in Tokyo in celsius?"}],
    })
    ok = False
    if len(r["tool_calls"]) == 1 and r["tool_calls"][0]["function"]["name"] == "get_weather":
        args = json.loads(r["tool_calls"][0]["function"]["arguments"])
        ok = "tokyo" in str(args.get("city", "")).lower() and args.get("unit") == "celsius"
    results.append(("tool1_simple", ok, len(r["tool_calls"])))

    # T2: typed array + int args
    r = post_chat(base, {
        "model": model, "temperature": 0.0, "max_tokens": 160, "reasoning_effort": "none",
        "tools": TOOLS_DEF, "tool_choice": "auto",
        "messages": [{"role": "user", "content": "Fetch gpu_temp and vram_used metrics for host gpu-node-07 over the last 15 minutes."}],
    })
    ok = False
    if len(r["tool_calls"]) == 1 and r["tool_calls"][0]["function"]["name"] == "query_metrics":
        args = json.loads(r["tool_calls"][0]["function"]["arguments"])
        ms = [str(m).lower() for m in args.get("metrics", [])]
        ok = args.get("host") == "gpu-node-07" and args.get("window_minutes") == 15 and "gpu_temp" in ms and "vram_used" in ms
    results.append(("tool2_typed_array", ok, len(r["tool_calls"])))

    # T3: boolean arg
    r = post_chat(base, {
        "model": model, "temperature": 0.0, "max_tokens": 160, "reasoning_effort": "none",
        "tools": TOOLS_DEF, "tool_choice": "auto",
        "messages": [{"role": "user", "content": "Force-restart (non-graceful) the redis service on host db-02."}],
    })
    ok = False
    if len(r["tool_calls"]) == 1 and r["tool_calls"][0]["function"]["name"] == "restart_service":
        args = json.loads(r["tool_calls"][0]["function"]["arguments"])
        ok = args.get("host") == "db-02" and args.get("service") == "redis" and args.get("graceful") is False
    results.append(("tool3_bool_arg", ok, len(r["tool_calls"])))

    # T4: parallel multi-tool call
    r = post_chat(base, {
        "model": model, "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "none",
        "tools": TOOLS_DEF, "tool_choice": "auto",
        "messages": [{"role": "user", "content": "Check the weather in Paris (celsius) and New York (fahrenheit) at the same time."}],
    })
    ok = False
    if len(r["tool_calls"]) == 2:
        cities = []
        for tc in r["tool_calls"]:
            if tc["function"]["name"] == "get_weather":
                a = json.loads(tc["function"]["arguments"])
                cities.append((str(a.get("city", "")).lower(), a.get("unit")))
        ok = any("paris" in c and u == "celsius" for c, u in cities) and any("new york" in c and u == "fahrenheit" for c, u in cities)
    results.append(("tool4_parallel", ok, len(r["tool_calls"])))

    # T5: should NOT call any tool
    r = post_chat(base, {
        "model": model, "temperature": 0.0, "max_tokens": 64, "reasoning_effort": "none",
        "tools": TOOLS_DEF, "tool_choice": "auto",
        "messages": [{"role": "user", "content": "What is the capital of Australia? Answer directly without calling any tools."}],
    })
    ok = len(r["tool_calls"]) == 0 and "canberra" in r["content"].lower()
    results.append(("tool5_no_call", ok, len(r["tool_calls"])))

    # T6: tool-result synthesis follow-up
    r = post_chat(base, {
        "model": model, "temperature": 0.0, "max_tokens": 96, "reasoning_effort": "none",
        "tools": TOOLS_DEF, "tool_choice": "auto",
        "messages": [
            {"role": "user", "content": "What is the weather in Tokyo in celsius?"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo","unit":"celsius"}'}}]},
            {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": '{"temp_c": 22, "condition": "partly cloudy"}'},
        ],
    })
    ok = len(r["tool_calls"]) == 0 and "22" in r["content"] and "cloud" in r["content"].lower()
    results.append(("tool6_followup", ok, len(r["tool_calls"])))
    return results


# ======================== 4. JSON-4 ========================
def run_json_suite(base, model):
    cases = [
        (
            "json1_flat",
            'Return ONLY a valid JSON object (no markdown fences, no extra text) with exact keys "name" (string "RTX 3090"), "vram_gb" (integer 24), "bus_width" (integer 384), "ecc" (boolean false).',
            lambda obj: isinstance(obj, dict) and obj == {"name": "RTX 3090", "vram_gb": 24, "bus_width": 384, "ecc": False},
        ),
        (
            "json2_nested",
            'Return ONLY a valid JSON object (no markdown fences) with key "nodes" mapping to a list of exactly 3 objects, each having integer "id" (1, 2, 3), string "role" ("leader" for id 1 else "worker"), and boolean "active" (true).',
            lambda obj: isinstance(obj, dict) and isinstance(obj.get("nodes"), list) and len(obj["nodes"]) == 3
            and [n.get("id") for n in obj["nodes"]] == [1, 2, 3]
            and [n.get("role") for n in obj["nodes"]] == ["leader", "worker", "worker"]
            and all(n.get("active") is True for n in obj["nodes"]),
        ),
        (
            "json3_escape",
            'Return ONLY a valid JSON object (no markdown fences) with key "cmd" equal to the string: echo "hello\\nworld" and key "exit_code" equal to integer 0.',
            lambda obj: isinstance(obj, dict) and obj.get("exit_code") == 0 and isinstance(obj.get("cmd"), str) and "echo" in obj["cmd"] and "hello" in obj["cmd"],
        ),
        (
            "json4_computed",
            'Given prices [12.5, 7.5, 20.0], return ONLY a valid JSON object (no markdown fences) with keys "count" (int), "sum" (number), and "max" (number).',
            lambda obj: isinstance(obj, dict) and obj.get("count") == 3 and abs(float(obj.get("sum", 0)) - 40.0) < 1e-6 and abs(float(obj.get("max", 0)) - 20.0) < 1e-6,
        ),
    ]
    out = []
    for name, prompt, check in cases:
        r = post_chat(base, {
            "model": model, "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": prompt}],
        })
        txt = r["content"].strip()
        ok = False
        try:
            obj = json.loads(txt)
            ok = bool(check(obj))
        except Exception:
            ok = False
        out.append((name, ok))
    return out


# ======================== 5. VISION-3 ========================
def make_png(w, h, pixel_fn):
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            row.extend(pixel_fn(x, y))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def run_vision_suite(base, model):
    # V1: Red left / Blue right
    img1 = make_png(128, 128, lambda x, y: (235, 30, 30) if x < 64 else (30, 60, 235))
    # V2: White background with 3 solid black circles in a horizontal row
    def v2_px(x, y):
        for cx in (32, 96, 160):
            if (x - cx) ** 2 + (y - 64) ** 2 <= 18 ** 2:
                return (15, 15, 15)
        return (245, 245, 245)
    img2 = make_png(192, 128, v2_px)
    # V3: 2x2 quadrants: TL=Green, TR=Yellow, BL=Black, BR=Red
    def v3_px(x, y):
        if x < 64 and y < 64:
            return (30, 210, 40)   # green
        if x >= 64 and y < 64:
            return (245, 235, 30)  # yellow
        if x < 64 and y >= 64:
            return (20, 20, 20)    # black
        return (230, 30, 30)       # red
    img3 = make_png(128, 128, v3_px)

    cases = [
        ("vis1_halves", img1, "What color is the left half and what color is the right half? Reply concisely.",
         lambda t: "red" in t.lower() and "blue" in t.lower()),
        ("vis2_count3", img2, "How many black circles are in this image? Reply with ONLY the integer.",
         lambda t: "3" in t or "three" in t.lower()),
        ("vis3_quadrants", img3, "This image has 4 colored quadrants. What color is the top-left quadrant and what color is the top-right quadrant? Reply concisely.",
         lambda t: "green" in t.lower() and "yellow" in t.lower()),
    ]
    out = []
    for name, png, q, check in cases:
        b64 = base64.b64encode(png).decode("ascii")
        r = post_chat(base, {
            "model": model, "temperature": 0.0, "max_tokens": 64, "reasoning_effort": "none", "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": q},
            ]}],
        })
        out.append((name, bool(check(r["content"])), round(r["ttft_s"], 3), r["content"].strip()[:80]))
    return out


# ======================== 6. LONG-CONTEXT MULTI-HOP ========================
def run_long_context(base, model, target_k, cold_nonce=""):
    # Deterministic body with optional cold-nonce header so cold prefill is never accidentally cached across runs
    tag = f"LC{target_k}K-{cold_nonce}" if cold_nonce else f"LC{target_k}K"
    para = (
        f"Archive {tag}: Modern sparse mixture-of-experts models partition feed-forward capacity across "
        "hundreds of specialized experts while routing each token to a compact active subset. Hybrid "
        "architectures interleave linear recurrent state layers with periodic sparse global attention "
        "blocks, keeping per-token KV cache growth small even across hundreds of thousands of tokens. "
    )
    # ~58 tokens per record
    reps = int(target_k * 1024 / 62)
    lines = [f"Rec-{i:04d}: {para}" for i in range(reps)]
    # Plant 3 facts at 15%, 50%, 85% depth + require multi-hop arithmetic sum
    v1, v2, v3 = 137, 249, 418
    k1, k2, k3 = f"ALPHA-{target_k}K", f"BETA-{target_k}K", f"GAMMA-{target_k}K"
    lines[int(reps * 0.15)] += f" FACT: Sensor {k1} recorded value {v1}. "
    lines[int(reps * 0.50)] += f" FACT: Sensor {k2} recorded value {v2}. "
    lines[int(reps * 0.85)] += f" FACT: Sensor {k3} recorded value {v3}. "
    doc = "\n".join(lines)
    q1 = (
        f"\n\nFind the three sensor values for {k1}, {k2}, and {k3}, and compute their exact sum. "
        "Reply in format: ALPHA=<v1>, BETA=<v2>, GAMMA=<v3>, SUM=<total>."
    )
    m1 = [{"role": "user", "content": doc + q1}]
    r1 = post_chat(base, {
        "model": model, "temperature": 0.0, "max_tokens": 64, "reasoning_effort": "none",
        "stream": True, "stream_options": {"include_usage": True}, "messages": m1,
    })
    txt1 = r1["content"]
    needles_hit = sum(1 for v in (str(v1), str(v2), str(v3)) if v in txt1)
    sum_ok = str(v1 + v2 + v3) in txt1

    # Cached follow-up
    m2 = m1 + [
        {"role": "assistant", "content": txt1.strip()},
        {"role": "user", "content": f"What is {k3} minus {k1}? Reply with ONLY the integer."},
    ]
    r2 = post_chat(base, {
        "model": model, "temperature": 0.0, "max_tokens": 32, "reasoning_effort": "none",
        "stream": True, "stream_options": {"include_usage": True}, "messages": m2,
    })
    followup_ok = str(v3 - v1) in r2["content"]
    return {
        "target_k": target_k,
        "prompt_tokens": r1["prompt_tokens"],
        "cold_ttft_s": round(r1["ttft_s"], 2),
        "cold_prefill_tps": round(r1["prefill_tps"], 1),
        "cold_decode_tps": round(r1["decode_tps"], 1),
        "needles_hit": needles_hit,
        "sum_ok": sum_ok,
        "cached_ttft_s": round(r2["ttft_s"], 3),
        "cached_followup_ok": followup_ok,
        "reply1": txt1.strip()[:120],
        "reply2": r2["content"].strip()[:60],
    }


# ======================== 7. SPEED-4 + ANTI-LOOP + FINGERPRINT ========================
SPEED_PROMPTS = [
    ("prose", "Write a detailed technical essay on how GPU memory hierarchies (L1, L2, HBM/GDDR, registers) govern LLM inference throughput."),
    ("code", "Write a complete Python async HTTP connection pool with keep-alive, per-host limits, timeouts, retries, type hints, and pytest tests."),
    ("json", "Generate a JSON array of 25 realistic datacenter GPU server inventory entries with id, rack, gpu_model, vram_gb, power_w, temp_c, status."),
    ("agentic", "You are a principal SRE. Write a concise, actionable incident runbook for diagnosing sudden p99 latency spikes on a Kubernetes + PostgreSQL + Redis stack."),
]


def run_speed_and_fingerprint(base, model):
    out = {}
    for name, prompt in SPEED_PROMPTS:
        # 1. Production full-speed decode (logprobs=False so MTP runs at full speed!)
        r = post_chat(base, {
            "model": model, "temperature": 0.0, "max_tokens": 512, "reasoning_effort": "none",
            "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": f"[EVAL-{name.upper()}-V1] {prompt}"}],
        })
        rep12 = max_ngram_repeat(r["content"], 12)
        sha = hashlib.sha256(r["content"].encode("utf-8")).hexdigest()[:16]
        # 2. Fast 64-tok logprob probe (separate so logprobs overhead never contaminates decode_tps)
        mean_lp = None
        try:
            rlp = post_chat(base, {
                "model": model, "temperature": 0.0, "max_tokens": 64, "reasoning_effort": "none",
                "logprobs": True,
                "messages": [{"role": "user", "content": f"[EVAL-LP-{name.upper()}-V1] {prompt}"}],
            })
            if rlp["logprobs"]:
                vals = [x["logprob"] for x in rlp["logprobs"] if isinstance(x, dict) and isinstance(x.get("logprob"), (int, float))]
                if vals:
                    mean_lp = round(sum(vals) / len(vals), 4)
        except Exception:
            mean_lp = None
        out[name] = {
            "decode_tps": round(r["decode_tps"], 2),
            "ttft_s": round(r["ttft_s"], 3),
            "tokens": r["completion_tokens"],
            "max_12gram": rep12,
            "loop": rep12 >= 4,
            "sha16": sha,
            "mean_logprob_64": mean_lp,
            "text_head": r["content"][:240],
        }
    return out


def compare_reports(cur, ref):
    print("\n================ DIFF VS BASELINE ================")
    def row(label, a, b, fmt="{}", higher_better=True):
        print(f"  {label:28s}: baseline={fmt.format(b)}  ->  current={fmt.format(a)}")

    row("Code-10 passed", cur["summary"]["code_pass"], ref["summary"]["code_pass"], "{}/10")
    row("IQ-16 passed", cur["summary"]["iq_pass"], ref["summary"]["iq_pass"], "{}/16")
    row("Tool-6 passed", cur["summary"]["tool_pass"], ref["summary"]["tool_pass"], "{}/6")
    row("JSON-4 passed", cur["summary"]["json_pass"], ref["summary"]["json_pass"], "{}/4")
    row("Vision-3 passed", cur["summary"]["vision_pass"], ref["summary"]["vision_pass"], "{}/3")
    row("TOTAL Intelligence", cur["summary"]["total_pass"], ref["summary"]["total_pass"], f"{{}}/{cur['summary']['total_max']}")
    for k in ("prose", "code", "json", "agentic"):
        if k in cur["speed"] and k in ref["speed"]:
            a = cur["speed"][k]
            b = ref["speed"][k]
            exact = "IDENTICAL" if a["sha16"] == b["sha16"] else "DIFF"
            pct = ((a["decode_tps"] - b["decode_tps"]) / b["decode_tps"] * 100.0) if b["decode_tps"] else 0.0
            print(f"  Speed {k:22s}: {b['decode_tps']:6.1f} -> {a['decode_tps']:6.1f} tok/s ({pct:+5.1f}%) | greedy={exact} | loop={a['loop']}")
    for lc_cur in cur["long_context"]:
        lc_ref = next((x for x in ref["long_context"] if x["target_k"] == lc_cur["target_k"]), None)
        if lc_ref:
            print(f"  LongCtx {lc_cur['target_k']:3d}K                : "
                  f"needles {lc_ref['needles_hit']}/3->{lc_cur['needles_hit']}/3, "
                  f"sum {lc_ref['sum_ok']}->{lc_cur['sum_ok']}, "
                  f"pf {lc_ref['cold_prefill_tps']:.0f}->{lc_cur['cold_prefill_tps']:.0f} tok/s, "
                  f"cached {lc_ref['cached_ttft_s']:.3f}s->{lc_cur['cached_ttft_s']:.3f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8095")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-128k", action="store_true")
    ap.add_argument("--lc-targets", default="")
    ap.add_argument("--compare", help="Optional baseline JSON to diff against")
    args = ap.parse_args()

    t_start = time.perf_counter()
    print(f"=== Qwen4-35B-A3B Fast Intelligence & Speed Eval [{args.label}] ===")

    # 1. Code-10
    print("\n[1/6] Code-10 (execution unit-tested)...")
    code_res = []
    for name, prompt, tests in CODE_TASKS:
        r = post_chat(args.base, {
            "model": args.model, "temperature": 0.0, "max_tokens": 768, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": prompt}],
        })
        code = extract_python(r["content"])
        ok, err = False, ""
        try:
            ns = {}
            exec(compile(code, f"<{name}>", "exec"), ns)
            exec(compile(tests, f"<{name}_test>", "exec"), ns)
            ok = True
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        code_res.append({"name": name, "pass": ok, "err": err, "tokens": r["completion_tokens"]})
        print(f"  {name:18s}: {'PASS' if ok else 'FAIL'} {('(' + err[:70] + ')') if err else ''}")
    code_pass = sum(1 for x in code_res if x["pass"])

    # 2. IQ-16
    print("\n[2/6] IQ-16 (12 direct + 4 low-reasoning)...")
    iq_res = []
    for name, eff, prompt, check in IQ_TASKS:
        r = post_chat(args.base, {
            "model": args.model, "temperature": 0.0,
            "max_tokens": 384 if eff == "none" else 1536,
            "reasoning_effort": eff,
            "messages": [{"role": "user", "content": prompt}],
        })
        ok = bool(check(r["content"]))
        iq_res.append({"name": name, "effort": eff, "pass": ok, "ans": r["content"].strip()[:80], "tokens": r["completion_tokens"]})
        print(f"  {name:18s} [{eff:6s}]: {'PASS' if ok else 'FAIL'} ({r['content'].strip()[:50]!r})")
    iq_pass = sum(1 for x in iq_res if x["pass"])

    # 3. Tool-6
    print("\n[3/6] Tool-6 (OpenAI function calling)...")
    tool_raw = run_tool_suite(args.base, args.model)
    tool_res = [{"name": n, "pass": ok, "n_calls": nc} for n, ok, nc in tool_raw]
    for x in tool_res:
        print(f"  {x['name']:18s}: {'PASS' if x['pass'] else 'FAIL'} (calls={x['n_calls']})")
    tool_pass = sum(1 for x in tool_res if x["pass"])

    # 4. JSON-4
    print("\n[4/6] JSON-4 (strict schema adherence)...")
    json_raw = run_json_suite(args.base, args.model)
    json_res = [{"name": n, "pass": ok} for n, ok in json_raw]
    for x in json_res:
        print(f"  {x['name']:18s}: {'PASS' if x['pass'] else 'FAIL'}")
    json_pass = sum(1 for x in json_res if x["pass"])

    # 5. Vision-3
    print("\n[5/6] Vision-3 (CPU strata-vision)...")
    vis_raw = run_vision_suite(args.base, args.model)
    vis_res = [{"name": n, "pass": ok, "ttft_s": tt, "ans": ans} for n, ok, tt, ans in vis_raw]
    for x in vis_res:
        print(f"  {x['name']:18s}: {'PASS' if x['pass'] else 'FAIL'} (ttft={x['ttft_s']}s | {x['ans']!r})")
    vis_pass = sum(1 for x in vis_res if x["pass"])

    # 6. Speed-4 + Anti-Loop + Fingerprint
    print("\n[6/6] Speed-4 + Anti-Loop + Long-Context Multi-Hop...")
    speed_res = run_speed_and_fingerprint(args.base, args.model)
    for k, v in speed_res.items():
        print(f"  Speed {k:10s}: {v['decode_tps']:6.2f} tok/s | ttft={v['ttft_s']:.3f}s | max12g={v['max_12gram']} | sha={v['sha16']} | lp64={v['mean_logprob_64']}")

    cold_nonce = hashlib.md5(f"{time.time()}-{args.label}".encode()).hexdigest()[:6]
    if args.lc_targets:
        lc_targets = [int(x) for x in args.lc_targets.split(",") if x.strip()]
    else:
        lc_targets = [64, 128] if args.with_128k else [64]
    lc_res = []
    for tk in lc_targets:
        lc = run_long_context(args.base, args.model, tk, cold_nonce=cold_nonce)
        lc_res.append(lc)
        print(f"  LongCtx {tk:3d}K ({lc['prompt_tokens']} tok): pf={lc['cold_prefill_tps']} tok/s ({lc['cold_ttft_s']}s) | "
              f"needles={lc['needles_hit']}/3 sum={'PASS' if lc['sum_ok'] else 'FAIL'} | "
              f"cached={lc['cached_ttft_s']}s followup={'PASS' if lc['cached_followup_ok'] else 'FAIL'}")

    lc_pass = sum(1 for x in lc_res if x["needles_hit"] == 3 and x["sum_ok"] and x["cached_followup_ok"])
    total_pass = code_pass + iq_pass + tool_pass + json_pass + vis_pass + lc_pass
    total_max = len(CODE_TASKS) + len(IQ_TASKS) + len(tool_res) + len(json_res) + len(vis_res) + len(lc_res)
    wall = round(time.perf_counter() - t_start, 1)

    report = {
        "label": args.label,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_s": wall,
        "summary": {
            "code_pass": code_pass, "code_max": len(CODE_TASKS),
            "iq_pass": iq_pass, "iq_max": len(IQ_TASKS),
            "tool_pass": tool_pass, "tool_max": len(tool_res),
            "json_pass": json_pass, "json_max": len(json_res),
            "vision_pass": vis_pass, "vision_max": len(vis_res),
            "lc_pass": lc_pass, "lc_max": len(lc_res),
            "total_pass": total_pass, "total_max": total_max,
            "loops_detected": sum(1 for v in speed_res.values() if v["loop"]),
        },
        "code": code_res,
        "iq": iq_res,
        "tool": tool_res,
        "json": json_res,
        "vision": vis_res,
        "speed": speed_res,
        "long_context": lc_res,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== SUMMARY [{args.label}] ({wall}s total) ===")
    print(f"  Code-10: {code_pass}/10 | IQ-16: {iq_pass}/16 | Tool-6: {tool_pass}/6 | JSON-4: {json_pass}/4 | Vision-3: {vis_pass}/3 | LC: {lc_pass}/{len(lc_res)}")
    print(f"  TOTAL INTELLIGENCE: {total_pass}/{total_max} | Loops: {report['summary']['loops_detected']}")
    print(f"  Saved: {args.out}")

    if args.compare:
        ref = json.load(open(args.compare, encoding="utf-8"))
        compare_reports(report, ref)


if __name__ == "__main__":
    main()
