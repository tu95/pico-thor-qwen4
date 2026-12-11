#!/usr/bin/env python3
"""
Comprehensive end-to-end verification suite for pico-thor-qwen4 pure-C++ HTTP/SSE server
and built-in Basalt Web UI (zero third-party Python dependencies).

Usage:
  python3 tests/test_sglang_api.py http://192.168.100.124:8000 [assets/banner.png]
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8000"
IMG_PATH = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parent.parent / "assets" / "banner.png")
MODEL = "qwen4-35b-a3b"


def http_req(method: str, path: str, body=None, headers=None, timeout=60):
    url = BASE + path
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def read_sse_events(method: str, path: str, body=None, max_events=200, timeout=60):
    url = BASE + path
    hdrs = {"Accept": "text/event-stream"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    events = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        assert r.status == 200, f"SSE status {r.status}"
        ev_name = None
        data_lines = []
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith(":"):
                continue
            if line == "":
                if data_lines:
                    events.append((ev_name, "\n".join(data_lines)))
                    ev_name = None
                    data_lines = []
                    if len(events) >= max_events:
                        break
            elif line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
    return events


results = []


def check(name: str, fn):
    t0 = time.perf_counter()
    try:
        info = fn()
        dt = (time.perf_counter() - t0) * 1000
        print(f"  [PASS] {name} ({dt:.0f}ms){f' — {info}' if info else ''}", flush=True)
        results.append((name, True, ""))
    except Exception as e:
        dt = (time.perf_counter() - t0) * 1000
        print(f"  [FAIL] {name} ({dt:.0f}ms): {e}", flush=True)
        results.append((name, False, str(e)))


def main():
    print(f"=== Testing pure-C++ pico-thor-qwen4 at {BASE} ===", flush=True)

    # 1. Static Basalt Web UI
    def t_web_static():
        for p, needle in [
            ("/", b"pico-thor-qwen4"),
            ("/api-monitor", b"monitor.js"),
            ("/monitor", b"monitor.js"),
            ("/web/app.js", b"connectState"),
            ("/web/i18n-zh.js", "预填充速度".encode("utf-8")),
            ("/web/app.css", b"basalt"),
            ("/fonts/geist-latin-wght.woff2", b"wOF2"),
        ]:
            st, _, raw = http_req("GET", p)
            assert st == 200, f"{p} -> HTTP {st}"
            assert needle in raw, f"{p} missing {needle!r}"
        return "7/7 assets + zh i18n + woff2"

    check("1. Basalt Web UI static assets", t_web_static)

    # 2. CORS + Health + SGLang Ops
    def t_sglang_ops():
        st, hdrs, _ = http_req("OPTIONS", "/v1/chat/completions")
        assert st in (200, 204), f"OPTIONS -> {st}"
        assert hdrs.get("Access-Control-Allow-Origin") == "*"

        st, _, raw = http_req("GET", "/health")
        assert st == 200
        h = json.loads(raw)
        assert h["status"] == "ok" and "api_key" in h

        st, _, raw = http_req("GET", "/health_generate")
        assert st == 200
        hg = json.loads(raw)
        assert hg["status"] == "ok" and hg["tokens_generated"] >= 1

        st, _, raw = http_req("GET", "/get_model_info")
        assert st == 200
        mi = json.loads(raw)
        assert mi["is_generation"] is True and mi["max_context_length"] >= 65536

        st, _, raw = http_req("GET", "/get_server_info")
        assert st == 200
        si = json.loads(raw)
        assert si["version"].endswith("-cpp")

        st, _, raw = http_req("POST", "/tokenize", {"prompt": "Hello world, 你好世界!"})
        assert st == 200
        tk = json.loads(raw)
        assert tk["count"] == len(tk["tokens"]) and tk["count"] >= 4

        st, _, raw = http_req("POST", "/detokenize", {"tokens": tk["tokens"]})
        assert st == 200
        assert json.loads(raw)["text"] == "Hello world, 你好世界!"

        st, _, raw = http_req("POST", "/flush_cache", {})
        assert st == 200 and json.loads(raw)["flushed"] is True
        return f"version={si['version']} vocab={mi['vocab_size']}"

    check("2. SGLang ops (/health_generate, /get_*_info, /tokenize, /detokenize, /flush_cache, CORS)", t_sglang_ops)

    # 3. Models
    def t_models():
        st, _, raw = http_req("GET", "/v1/models")
        assert st == 200
        m = json.loads(raw)
        assert m["object"] == "list" and m["data"][0]["id"] == MODEL
        st, _, raw = http_req("GET", f"/v1/models/{MODEL}")
        assert st == 200 and json.loads(raw)["id"] == MODEL
        return f"id={MODEL} max_model_len={m['data'][0]['max_model_len']}"

    check("3. OpenAI /v1/models & /v1/models/{id}", t_models)

    # 4. OpenAI Chat non-stream (thinking off + json_object + stop)
    def t_oai_chat_nonstream():
        st, _, raw = http_req("POST", "/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Return a JSON object with key status set to ok."}],
            "response_format": {"type": "json_object"},
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": 64,
        })
        assert st == 200, raw.decode()
        d = json.loads(raw)
        txt = d["choices"][0]["message"]["content"]
        parsed = json.loads(txt)
        assert "status" in parsed
        assert "cached_tokens" in d["usage"]["prompt_tokens_details"]

        # Test stop string
        st, _, raw = http_req("POST", "/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, ..."}],
            "enable_thinking": False,
            "temperature": 0,
            "stop": ["5"],
            "max_tokens": 64,
        })
        assert st == 200
        d2 = json.loads(raw)
        c2 = d2["choices"][0]["message"]["content"]
        assert "5" not in c2 and "4" in c2, f"stop failed: {c2!r}"
        return f"json={parsed} stop_cut={c2!r}"

    check("4. OpenAI Chat non-stream (json_object + stop string)", t_oai_chat_nonstream)

    # 5. OpenAI Chat stream (thinking ON + include_usage + stop holdback)
    def t_oai_chat_stream():
        evs = read_sse_events("POST", "/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply briefly."}],
            "reasoning_effort": "low",
            "temperature": 0,
            "max_tokens": 256,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        assert evs[-1][1] == "[DONE]"
        chunks = [json.loads(d) for _, d in evs[:-1]]
        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c["choices"])
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        usage_chunks = [c for c in chunks if not c["choices"] and "usage" in c]
        assert usage_chunks, "missing final include_usage chunk"
        assert "391" in content, f"expected 391 in {content!r}"
        return f"think={len(reasoning)}ch ans={content.strip()!r} usage={usage_chunks[-1]['usage']['total_tokens']}tok"

    check("5. OpenAI Chat stream (reasoning_content + include_usage)", t_oai_chat_stream)

    # 6. OpenAI Chat Tool Calling (stream + multi-turn)
    def t_oai_tools():
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]
        evs = read_sse_events("POST", "/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Check the weather in Hangzhou using get_weather."}],
            "tools": tools,
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": 128,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        chunks = [json.loads(d) for _, d in evs[:-1]]
        tcs = []
        fin = None
        for c in chunks:
            if c["choices"]:
                d = c["choices"][0]["delta"]
                if d.get("tool_calls"):
                    tcs.extend(d["tool_calls"])
                if c["choices"][0].get("finish_reason"):
                    fin = c["choices"][0]["finish_reason"]
        assert tcs and tcs[0]["function"]["name"] == "get_weather", f"got tcs={tcs}"
        assert fin == "tool_calls", f"got fin={fin}"

        # Turn 2 with tool result
        tc = tcs[0]
        st, _, raw = http_req("POST", "/v1/chat/completions", {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "Check the weather in Hangzhou using get_weather."},
                {"role": "assistant", "content": "", "tool_calls": [tc]},
                {"role": "tool", "tool_call_id": tc["id"], "content": '{"temp_c": 22, "condition": "sunny"}'},
            ],
            "tools": tools,
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": 96,
        })
        assert st == 200
        d2 = json.loads(raw)
        ans = d2["choices"][0]["message"]["content"]
        assert "22" in ans, f"expected 22 in {ans!r}"
        return f"call={tc['function']['arguments']} -> cached={d2['usage']['prompt_tokens_details']['cached_tokens']}"

    check("6. OpenAI Chat tool calls (stream + multi-turn + prefix cache)", t_oai_tools)

    # 7. OpenAI Legacy /v1/completions
    def t_oai_completions():
        st, _, raw = http_req("POST", "/v1/completions", {
            "model": MODEL,
            "prompt": "1, 2, 3, 4,",
            "max_tokens": 16,
            "temperature": 0,
            "stop": ["7"],
        })
        assert st == 200
        d = json.loads(raw)
        assert d["object"] == "text_completion"
        assert "7" not in d["choices"][0]["text"]
        evs = read_sse_events("POST", "/v1/completions", {
            "model": MODEL,
            "prompt": "Hello ",
            "max_tokens": 8,
            "temperature": 0,
            "stream": True,
        })
        assert evs[-1][1] == "[DONE]"
        return f"text={d['choices'][0]['text']!r}"

    check("7. OpenAI legacy /v1/completions (non-stream + stream)", t_oai_completions)

    # 8. OpenAI Responses API (/v1/responses & /v1/responses/input_tokens)
    def t_oai_responses():
        st, _, raw = http_req("POST", "/v1/responses/input_tokens", {
            "model": MODEL,
            "instructions": "Be brief.",
            "input": "Say hello.",
        })
        assert st == 200 and json.loads(raw)["input_tokens"] > 5

        evs = read_sse_events("POST", "/v1/responses", {
            "model": MODEL,
            "instructions": "Be concise.",
            "input": "What is the capital of France?",
            "reasoning": {"effort": "off"},
            "temperature": 0,
            "max_output_tokens": 64,
            "stream": True,
        })
        ev_types = [ev for ev, _ in evs]
        assert ev_types[0] == "response.created"
        assert ev_types[1] == "response.in_progress"
        assert "response.output_text.delta" in ev_types
        assert ev_types[-1] in ("response.completed", "response.incomplete")
        final = json.loads(evs[-1][1])["response"]
        assert "Paris" in final["output_text"], final["output_text"]
        # Check monotonic sequence numbers
        seqs = [json.loads(d)["sequence_number"] for _, d in evs]
        assert seqs == list(range(len(seqs))), f"non-monotonic seqs: {seqs}"
        return f"events={len(evs)} output={final['output_text'].strip()!r}"

    check("8. OpenAI /v1/responses (SSE sequence + input_tokens)", t_oai_responses)

    # 9. Anthropic Messages API (/v1/messages & /v1/messages/count_tokens)
    def t_anthropic():
        sys_blocks = [{"type": "text", "text": "You are a helpful coding assistant.", "cache_control": {"type": "ephemeral"}}]
        tools = [{
            "name": "read_note",
            "description": "Read a named note",
            "input_schema": {
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
            "cache_control": {"type": "ephemeral"},
        }]
        st, _, raw = http_req("POST", "/v1/messages/count_tokens", {
            "model": MODEL,
            "system": sys_blocks,
            "tools": tools,
            "messages": [{"role": "user", "content": "Read note alpha"}],
        })
        assert st == 200 and json.loads(raw)["input_tokens"] > 20

        # Streaming Anthropic Messages with tool call
        evs = read_sse_events("POST", "/v1/messages", {
            "model": MODEL,
            "system": sys_blocks,
            "tools": tools,
            "tool_choice": {"type": "tool", "name": "read_note"},
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Please call read_note for title 'alpha'."}],
            "max_tokens": 128,
            "temperature": 0,
            "stream": True,
        })
        names = [e for e, _ in evs]
        assert names[0] == "message_start", names
        assert "content_block_start" in names and "content_block_delta" in names and "content_block_stop" in names
        assert names[-2] == "message_delta" and names[-1] == "message_stop", names
        md = json.loads(evs[-2][1])
        assert md["delta"]["stop_reason"] == "tool_use", md

        # Anthropic stop_sequences test
        st, _, raw = http_req("POST", "/v1/messages", {
            "model": MODEL,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "List A, B, C, D, E separated by commas."}],
            "stop_sequences": ["D"],
            "max_tokens": 64,
            "temperature": 0,
        })
        assert st == 200
        resp = json.loads(raw)
        assert resp["stop_reason"] == "stop_sequence" and resp["stop_sequence"] == "D", resp

        # Anthropic error envelope check
        st, _, raw = http_req("POST", "/v1/messages", "not-json")
        # Force invalid JSON raw
        req = urllib.request.Request(BASE + "/v1/messages", data=b"{bad json", headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req, timeout=10)
            assert False, "expected 400"
        except urllib.error.HTTPError as e:
            assert e.code == 400
            eb = json.loads(e.read())
            assert eb.get("type") == "error" and "error" in eb

        return f"sse_events={len(evs)} stop_seq=OK error_envelope=OK"

    check("9. Anthropic /v1/messages (SSE + cache_control + tool_use + stop_sequences + count_tokens)", t_anthropic)

    # 10. Multimodal Vision (OpenAI image_url + Anthropic image base64)
    def t_vision():
        assert os.path.isfile(IMG_PATH), f"missing {IMG_PATH}"
        b64 = base64.b64encode(Path(IMG_PATH).read_bytes()).decode("ascii")
        prompt_txt = "Read the main project title shown in this image in 5 words or less."
        st, _, raw = http_req("POST", "/v1/messages/count_tokens", {
            "model": MODEL,
            "thinking": {"type": "disabled"},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                    {"type": "text", "text": prompt_txt},
                ],
            }],
        })
        assert st == 200
        toks_est = json.loads(raw)["input_tokens"]
        assert toks_est > 1800, f"expected >1800 visual tokens, got {toks_est}"

        st, _, raw = http_req("POST", "/v1/chat/completions", {
            "model": MODEL,
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt_txt},
                ],
            }],
        })
        assert st == 200, raw.decode()
        d = json.loads(raw)
        ans = d["choices"][0]["message"]["content"].strip()
        assert d["usage"]["prompt_tokens"] == toks_est, f"est={toks_est} vs actual={d['usage']['prompt_tokens']}"
        return f"tokens={toks_est} ans={ans!r}"

    check("10. Pure-C++ Vision (banner.png count_tokens + multimodal inference)", t_vision)

    # 11. Prometheus /metrics & Basalt live state / logs / monitor
    def t_metrics_and_basalt():
        st, hdrs, raw = http_req("GET", "/metrics")
        assert st == 200
        txt = raw.decode("utf-8")
        assert "pico_qwen4_info{" in txt
        assert "pico_qwen4_vision_images_total " in txt
        assert "vllm:num_requests_running{" in txt
        assert "vllm:time_to_first_token_seconds_bucket{" in txt

        st, _, _ = http_req("HEAD", "/metrics")
        assert st == 200

        st, _, raw = http_req("GET", "/metrics?format=json")
        assert st == 200
        mj = json.loads(raw)
        assert mj["engine"]["model"] == MODEL and mj["totals"]["requests"] >= 5

        # Basalt SSE state stream
        evs = read_sse_events("GET", "/api/state/stream", max_events=1, timeout=10)
        assert len(evs) == 1
        state = json.loads(evs[0][1])
        gpu0 = state["hardware"]["gpus"][0]
        assert gpu0["mem_total"] > 0 and state["slots"]

        # Basalt logs & monitor
        st, _, raw = http_req("GET", "/api/logs")
        assert st == 200 and len(json.loads(raw)["lines"]) >= 1

        st, _, raw = http_req("GET", "/api/monitor")
        assert st == 200
        mon = json.loads(raw)
        assert len(mon["records"]) >= 5
        rid = mon["records"][0]["id"]
        st, _, raw = http_req("GET", f"/api/monitor?id={rid}")
        assert st == 200 and "input" in json.loads(raw)

        st, _, raw = http_req("POST", "/api/pricing", {"cost_input_per_million": 1.5, "cost_output_per_million": 6.0})
        assert st == 200 and json.loads(raw)["ok"] is True

        st, _, raw = http_req("GET", "/slots")
        assert st == 200 and len(json.loads(raw)) >= 1
        return f"gpu_mem={gpu0['mem_used']/1024**3:.1f}/{gpu0['mem_total']/1024**3:.1f}GiB sm={gpu0.get('sm_clock')}MHz temp={gpu0.get('temp'):.1f}C mon_recs={len(mon['records'])}"

    check("11. Prometheus /metrics + Basalt Web UI APIs (/api/state/stream, /api/logs, /api/monitor, /slots)", t_metrics_and_basalt)

    # 12. Qwen4 Official Anti-Loop Defaults + Server-Side /api/bench (pre-warmed concurrent decode)
    def t_defaults_and_bench():
        st, _, raw = http_req("GET", "/get_server_info")
        assert st == 200
        si = json.loads(raw)
        assert abs(si.get("default_temperature", -1) - 1.0) < 1e-6, si
        assert abs(si.get("default_presence_penalty", -1) - 0.0) < 1e-6, si
        assert abs(si.get("default_dry_multiplier", -1) - 0.0) < 1e-6, si
        assert si.get("default_reasoning_budget", -1) >= 0, si
        assert si.get("default_effort_budget_low", -1) == 6144, si
        assert si.get("default_think_loop_guard") is True, si

        # Default sampling request (omits temperature -> T=1.0, dry=0.0, presence=0.0, loop_guard=True)
        st, _, raw = http_req("POST", "/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
            "enable_thinking": False,
            "max_tokens": 32,
        })
        assert st == 200, raw.decode()
        d = json.loads(raw)
        assert d["choices"][0]["message"]["content"].strip(), d

        # Server-side true-concurrency /api/bench with 4K KV pre-warm
        evs = read_sse_events("POST", "/api/bench", {
            "mode": "decode",
            "concurrency": [1, 2],
            "prompt_type": "code",
            "max_tokens": 64,
            "temperature": 0,
            "thinking": False,
            "start_ctx": 4096,
            "flush_cache": True,
        }, max_events=500, timeout=120)
        res_evs = [json.loads(data) for ev, data in evs if ev == "result"]
        done_evs = [json.loads(data) for ev, data in evs if ev == "done"]
        assert len(res_evs) == 2, f"expected 2 wave results, got {len(res_evs)}"
        assert done_evs and done_evs[-1]["status"] == "completed", done_evs
        for r in res_evs:
            assert r["streamsOk"] == r["concurrency"], r
            assert r["warmed"] is True and r["cachedTokens"] >= 3900, r
            assert r["aggregateDecodeTps"] > 50, r
        return (f"defaults=T:{si['default_temperature']}/pres:{si['default_presence_penalty']} "
                f"bench4K: x1={res_evs[0]['aggregateDecodeTps']} x2={res_evs[1]['aggregateDecodeTps']} tok/s "
                f"(cached={res_evs[1]['cachedTokens']})")

    check("12. Qwen4 anti-loop defaults + server-side /api/bench (4K KV pre-warm)", t_defaults_and_bench)

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n=== RESULT: {passed}/{len(results)} PASSED ===", flush=True)
    if passed != len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
