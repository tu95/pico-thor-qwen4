#!/usr/bin/env python3
"""
Pure-local unit & mock-IPC integration tests for pico-thor-qwen4 Prometheus `/metrics`.

Runs with Python stdlib only (no GPU, no model weights, no tiktoken/Pillow required):
  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Allow importing server.py in test environments where tiktoken is not installed.
if "tiktoken" not in sys.modules:
    fake_tiktoken = types.ModuleType("tiktoken")

    class _DummyEncoding:
        n_vocab = 248320

        def __init__(self, *args, **kwargs):
            pass

        def encode(self, text, **kwargs):
            return [100 + (b % 50) for b in text.encode("utf-8")]

        def decode(self, ids, **kwargs):
            return "".join(chr(65 + (i % 26)) for i in ids)

        def decode_bytes(self, ids):
            return self.decode(ids).encode("utf-8")

        def decode_single_token_bytes(self, tid):
            return chr(65 + (tid % 26)).encode("utf-8")

    fake_tiktoken.Encoding = _DummyEncoding
    sys.modules["tiktoken"] = fake_tiktoken

import metrics as metrics_mod  # noqa: E402
import server as server_mod  # noqa: E402
from vision_preprocess import ProcessedImage, VisionInputError  # noqa: E402


PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)$"
)
LABEL_PAIR_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def parse_prometheus_text(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    """Strict Prometheus text exposition format 0.0.4 parser & validator."""
    assert text.endswith("\n"), "Prometheus exposition must end with a newline"
    seen_help: set[str] = set()
    seen_type: dict[str, str] = {}
    samples: dict[str, list[tuple[dict[str, str], float]]] = {}

    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not raw:
            continue
        if raw.startswith("# HELP "):
            parts = raw.split(" ", 3)
            assert len(parts) >= 4, f"Malformed HELP at line {lineno}: {raw}"
            name = parts[2]
            assert name not in seen_help, f"Duplicate HELP for {name} at line {lineno}"
            seen_help.add(name)
            continue
        if raw.startswith("# TYPE "):
            parts = raw.split(" ")
            assert len(parts) == 4, f"Malformed TYPE at line {lineno}: {raw}"
            name, mtype = parts[2], parts[3]
            assert mtype in ("counter", "gauge", "histogram", "summary", "untyped"), f"Bad TYPE {mtype}"
            assert name not in seen_type, f"Duplicate TYPE for {name} at line {lineno}"
            seen_type[name] = mtype
            continue
        assert not raw.startswith("#"), f"Unexpected comment line {lineno}: {raw}"

        m = PROM_LINE_RE.match(raw)
        assert m is not None, f"Invalid Prometheus sample at line {lineno}: {raw}"
        name, raw_labels, raw_val = m.group(1), m.group(2), m.group(3)
        labels: dict[str, str] = {}
        if raw_labels:
            pos = 0
            for pair in raw_labels.split(","):
                lm = LABEL_PAIR_RE.fullmatch(pair)
                assert lm is not None, f"Invalid label pair {pair!r} at line {lineno}: {raw}"
                labels[lm.group(1)] = lm.group(2)
                pos += 1
            assert pos > 0
        val = float(raw_val)
        samples.setdefault(name, []).append((labels, val))

    # Validate histogram bucket monotonicity and +Inf == _count
    for name, mtype in seen_type.items():
        if mtype == "histogram":
            b_entries = samples.get(f"{name}_bucket", [])
            c_entries = samples.get(f"{name}_count", [])
            s_entries = samples.get(f"{name}_sum", [])
            assert b_entries and c_entries and s_entries, f"Incomplete histogram {name}"
            by_base: dict[tuple[tuple[str, str], ...], list[tuple[str, float]]] = {}
            for lbls, val in b_entries:
                le = lbls["le"]
                base = tuple(sorted((k, v) for k, v in lbls.items() if k != "le"))
                by_base.setdefault(base, []).append((le, val))
            for base, blist in by_base.items():
                assert blist[-1][0] == "+Inf", f"Last bucket of {name} must be +Inf"
                prev = -1.0
                for _, bval in blist:
                    assert bval >= prev, f"Histogram {name} buckets not monotonic: {blist}"
                    prev = bval
                matching_counts = [
                    v for l, v in c_entries if tuple(sorted(l.items())) == base
                ]
                assert len(matching_counts) == 1
                assert blist[-1][1] == matching_counts[0], f"+Inf != _count for {name}"

    return samples


def get_prom_metric_sparkdash(body: str, name: str) -> float | None:
    """Exact mirror of sparkDash LlmProbe._getPromMetric regex."""
    esc = re.escape(name)
    pat = re.compile(rf"^{esc}(?:\{{[^}}]*\}})?\s+([\d.eE+-]+)\s*$", re.M)
    total = 0.0
    found = False
    for m in pat.finditer(body):
        total += float(m.group(1))
        found = True
    return total if found else None


def get_prom_metric_labeled_sparkdash(body: str, name: str, key: str, val: str) -> float | None:
    """Exact mirror of sparkDash LlmProbe._getPromMetricLabeled regex."""
    esc_n, esc_k, esc_v = re.escape(name), re.escape(key), re.escape(val)
    pat = re.compile(rf'^{esc_n}\{{[^}}]*\b{esc_k}="{esc_v}"[^}}]*\}}\s+([\d.eE+-]+)\s*$', re.M)
    total = 0.0
    found = False
    for m in pat.finditer(body):
        total += float(m.group(1))
        found = True
    return total if found else None


class TestMetricsCollectorUnit(unittest.TestCase):
    def test_cached_clamped_and_ratios(self):
        c = metrics_mod.MetricsCollector(model='qwen4-"test"\\a', max_context=262144, max_slots=8, vllm_compat=True)
        t = c.begin_request("/v1/chat/completions", stream=True)
        t.on_engine_start()
        t.on_token(now=t.t0 + 0.12)
        t.on_token(now=t.t0 + 0.14)
        t.on_token(now=t.t0 + 0.16)
        # Simulate engine reporting cached_tokens > prompt_tokens (must clamp!)
        t.record_complete(
            {
                "prompt_tokens": 1000,
                "cached_tokens": 1200,
                "completion_tokens": 4,  # 1 more than streamed -> must reconcile
                "verify_steps": 2,
                "prefill_ms": 50.0,
                "decode_ms": 80.0,
                "finish_reason": "stop",
            },
            prompt_len=1000,
            now=t.t0 + 0.25,
        )
        t.close()
        # Second terminal call must be ignored (no double count)
        t.record_error("server_error")
        t.record_cancelled()

        self.assertEqual(c.prompt_tokens_total, 1000)
        self.assertEqual(c.prompt_tokens_cached_total, 1000)
        self.assertEqual(c.prompt_tokens_computed_total, 0)
        self.assertEqual(c.generation_tokens_total, 4)
        self.assertEqual(c.completed_generation_tokens_total, 4)
        self.assertEqual(c.decode_verify_steps_total, 2)
        self.assertAlmostEqual(c.decode_tokens_per_step_avg, 2.0)
        self.assertAlmostEqual(c.prefix_cache_hit_ratio, 1.0)
        self.assertEqual(c.requests_in_flight, 0)
        self.assertEqual(c.requests_prefilling, 0)
        self.assertEqual(c.requests_decoding, 0)
        self.assertEqual(c.errors_total, {})

        text = c.render_prometheus(engine_up=True)
        parsed = parse_prometheus_text(text)
        self.assertEqual(parsed["pico_qwen4_engine_up"][0][1], 1.0)
        self.assertEqual(parsed["vllm:generation_tokens_total"][0][1], 4.0)
        self.assertEqual(get_prom_metric_sparkdash(text, "vllm:prompt_tokens_total"), 1000.0)
        self.assertEqual(get_prom_metric_sparkdash(text, "vllm:prompt_tokens_cached_total"), 1000.0)
        self.assertEqual(get_prom_metric_labeled_sparkdash(text, "vllm:prompt_tokens_by_source_total", "source", "local_compute"), 0.0)
        self.assertEqual(get_prom_metric_labeled_sparkdash(text, "vllm:prompt_tokens_by_source_total", "source", "local_cache_hit"), 1000.0)
        self.assertEqual(get_prom_metric_sparkdash(text, "vllm:request_prefill_kv_computed_tokens_sum"), 0.0)
        self.assertEqual(get_prom_metric_sparkdash(text, "vllm:request_prefill_time_seconds_count"), 1.0)

    def test_vllm_compat_toggle_and_slot_split(self):
        c = metrics_mod.MetricsCollector(model="qwen4", max_context=65536, max_slots=2, vllm_compat=False)
        trackers = [c.begin_request("/v1/chat/completions", stream=True) for _ in range(3)]
        for t in trackers:
            t.on_engine_start()
        self.assertEqual(c.requests_in_flight, 3)
        self.assertEqual(c.requests_running, 2)
        self.assertEqual(c.requests_waiting, 1)
        self.assertEqual(c.requests_prefilling, 3)
        self.assertEqual(c.requests_decoding, 0)

        trackers[0].on_token()
        self.assertEqual(c.requests_prefilling, 2)
        self.assertEqual(c.requests_decoding, 1)

        text = c.render_prometheus(engine_up=False)
        parsed = parse_prometheus_text(text)
        self.assertNotIn("vllm:num_requests_running", parsed)
        self.assertEqual(parsed["pico_qwen4_engine_up"][0][1], 0.0)
        self.assertEqual(parsed["pico_qwen4_requests_running"][0][1], 2.0)
        self.assertEqual(parsed["pico_qwen4_requests_waiting"][0][1], 1.0)

        for t in trackers:
            t.close()
        self.assertEqual(c.requests_in_flight, 0)
        self.assertEqual(c.requests_running, 0)
        self.assertEqual(c.requests_waiting, 0)
        self.assertEqual(c.requests_prefilling, 0)
        self.assertEqual(c.requests_decoding, 0)


class _FakeTokenizer:
    class _Enc:
        @staticmethod
        def decode_single_token_bytes(tid: int) -> bytes:
            return f"t{tid} ".encode("utf-8")

    enc = _Enc()

    def decode(self, token_ids, **kwargs) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return "".join(f"t{tid} " for tid in token_ids)


class _FakeChatEncoder:
    def __init__(self, tok):
        self.tok = tok

    def render_tokens(self, messages, tools=None, **kwargs) -> list[int]:
        ids = [1, 2, 3, 4]
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        ids.append(server_mod.TOK_IMAGE_PAD)
                    elif isinstance(part, dict) and "text" in part:
                        ids.extend([10] * max(1, len(str(part["text"])) // 4))
            elif isinstance(c, str):
                ids.extend([10] * max(1, len(c) // 4))
        return ids


class _FakeEncMod:
    Qwen4ChatEncoder = _FakeChatEncoder

    @staticmethod
    def parse_assistant_response_ids(gen_ids, tok):
        return {"reasoning_content": None, "content": tok.decode(gen_ids), "tool_calls": []}


class FakePicoEngineDaemon:
    """Mock Unix-socket pico-qwen4 daemon speaking exact PING / BREQ / VREQ / TOK / END / ERR wire protocol."""

    def __init__(self, sock_path: str):
        self.sock_path = sock_path
        self.server: asyncio.AbstractServer | None = None
        self.prefill_gate: asyncio.Event | None = None
        self.mid_decode_gate: asyncio.Event | None = None
        self.mid_decode_reached = asyncio.Event()
        self.next_error: str | None = None
        self.next_cached_tokens: int = 0
        self.next_verify_steps: int = 2
        self.next_prefill_ms: float = 120.0
        self.next_decode_ms: float = 40.0
        self.next_finish_reason: str = "stop"
        self.next_tokens: list[int] = [11, 12, 13, 14]
        self.drop_before_end: bool = False
        self.received_vreq_images: list[int] = []

    async def start(self):
        if os.path.exists(self.sock_path):
            os.unlink(self.sock_path)
        self.server = await asyncio.start_unix_server(self._handle, path=self.sock_path)

    async def stop(self):
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None
        if os.path.exists(self.sock_path):
            os.unlink(self.sock_path)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            hdr_raw = await reader.readline()
            if not hdr_raw:
                return
            hdr = hdr_raw.decode("ascii").strip()
            if hdr == "PING":
                writer.write(b"PONG\n")
                await writer.drain()
                return
            parts = hdr.split()
            cmd = parts[0]
            req_id = parts[1]
            if cmd == "BREQ":
                n_stop, n_prompt = int(parts[10]), int(parts[11])
                await reader.readexactly((n_stop + n_prompt) * 4)
            elif cmd == "VREQ":
                n_stop, n_prompt, n_images = int(parts[10]), int(parts[11]), int(parts[12])
                await reader.readexactly((n_stop + n_prompt) * 4)
                self.received_vreq_images.append(n_images)
                for _ in range(n_images):
                    meta = await reader.readexactly(24)
                    _off, gt, gh, gw, _h = struct.unpack("<iiiiQ", meta)
                    await reader.readexactly(gt * gh * gw * 1536 * 2)
            else:
                writer.write(f"ERR {req_id} unknown_cmd\n".encode("ascii"))
                await writer.drain()
                return

            if self.next_error:
                err = self.next_error
                self.next_error = None
                writer.write(f"ERR {req_id} {err}\n".encode("ascii"))
                await writer.drain()
                return

            if self.prefill_gate is not None:
                await self.prefill_gate.wait()

            toks = list(self.next_tokens)
            for idx, tid in enumerate(toks):
                writer.write(f"TOK {req_id} {tid}\n".encode("ascii"))
                await writer.drain()
                if idx == 1 and self.mid_decode_gate is not None:
                    self.mid_decode_reached.set()
                    await self.mid_decode_gate.wait()
                await asyncio.sleep(0.002)

            if self.drop_before_end:
                self.drop_before_end = False
                return

            end_line = (
                f"END {req_id} {n_prompt} {len(toks)} {self.next_verify_steps} "
                f"{self.next_prefill_ms:.2f} {self.next_decode_ms:.2f} "
                f"{self.next_finish_reason} {self.next_cached_tokens}\n"
            )
            writer.write(end_line.encode("ascii"))
            await writer.drain()
        except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


async def http_request(
    port: int, method: str, path: str, body: dict | bytes | None = None
) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        if isinstance(body, dict):
            raw = json.dumps(body).encode("utf-8")
        elif isinstance(body, bytes):
            raw = body
        else:
            raw = b""
        req = (
            f"{method} {path} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("latin1") + raw
        writer.write(req)
        await writer.drain()

        status_line = (await reader.readline()).decode("latin1").strip()
        status = int(status_line.split()[1])
        headers: dict[str, str] = {}
        while True:
            hl = await reader.readline()
            if not hl or hl in (b"\r\n", b"\n"):
                break
            k, v = hl.decode("latin1").split(":", 1)
            headers[k.strip().lower()] = v.strip()
        payload = await reader.read()
        return status, headers, payload
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


class TestMetricsServerIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.sock_path = os.path.join(self.tmpdir.name, "pico-test.sock")
        self.daemon = FakePicoEngineDaemon(self.sock_path)
        await self.daemon.start()

        with (
            mock.patch.object(server_mod, "LightweightQwen4Tokenizer", return_value=_FakeTokenizer()),
            mock.patch.object(server_mod, "load_encoding_qwen4", return_value=_FakeEncMod),
        ):
            self.http_srv = server_mod.PicoHttpServer(
                model_dir=self.tmpdir.name,
                alias="qwen4-35b-a3b",
                sock_path=self.sock_path,
                max_context=262144,
                max_slots=2,
            )

        self.tcp_server = await asyncio.start_server(self.http_srv.handle_client, "127.0.0.1", 0)
        self.port = self.tcp_server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        self.tcp_server.close()
        await self.tcp_server.wait_closed()
        await self.daemon.stop()
        self.tmpdir.cleanup()

    async def _scrape(self) -> tuple[str, dict[str, list[tuple[dict[str, str], float]]]]:
        status, headers, body = await http_request(self.port, "GET", "/metrics")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("content-type"), metrics_mod.PROMETHEUS_CONTENT_TYPE)
        text = body.decode("utf-8")
        return text, parse_prometheus_text(text)

    async def test_idle_get_and_head_metrics(self):
        text, parsed = await self._scrape()
        self.assertEqual(parsed["pico_qwen4_engine_up"][0][1], 1.0)
        self.assertEqual(parsed["pico_qwen4_max_slots"][0][1], 2.0)
        self.assertEqual(parsed["pico_qwen4_max_context_tokens"][0][1], 262144.0)
        self.assertEqual(parsed["pico_qwen4_requests_in_flight"][0][1], 0.0)
        self.assertEqual(parsed["vllm:num_requests_running"][0][1], 0.0)
        self.assertEqual(parsed["vllm:cache_config_info"][0][0]["kv_cache_size_tokens"], str(2 * 262144))
        # Pre-seeded by_source series for sparkDash
        self.assertEqual(get_prom_metric_labeled_sparkdash(text, "vllm:prompt_tokens_by_source_total", "source", "local_compute"), 0.0)
        self.assertEqual(get_prom_metric_labeled_sparkdash(text, "vllm:prompt_tokens_by_source_total", "source", "local_cache_hit"), 0.0)

        st, hdrs, body = await http_request(self.port, "HEAD", "/metrics")
        self.assertEqual(st, 200)
        self.assertEqual(body, b"")
        self.assertEqual(int(hdrs["content-length"]), len(text.encode("utf-8")))

    async def test_all_inference_and_count_endpoints(self):
        # 1. OpenAI chat streaming with prefix cache hit
        self.daemon.next_cached_tokens = 3
        self.daemon.next_verify_steps = 2
        self.daemon.next_prefill_ms = 250.0
        self.daemon.next_decode_ms = 50.0
        self.daemon.next_tokens = [21, 22, 23, 24]
        st, _, _ = await http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hello world test"}], "stream": True},
        )
        self.assertEqual(st, 200)

        # 2. OpenAI chat non-streaming
        self.daemon.next_cached_tokens = 0
        self.daemon.next_verify_steps = 1
        self.daemon.next_finish_reason = "length"
        st, _, _ = await http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "non stream"}], "stream": False},
        )
        self.assertEqual(st, 200)

        # 3. Anthropic messages streaming & non-streaming
        self.daemon.next_finish_reason = "stop"
        for sflag in (True, False):
            st, _, _ = await http_request(
                self.port,
                "POST",
                "/v1/messages",
                {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi claude"}], "stream": sflag},
            )
            self.assertEqual(st, 200)

        # 4. OpenAI Responses streaming & non-streaming
        for sflag in (True, False):
            st, _, _ = await http_request(
                self.port,
                "POST",
                "/v1/responses",
                {"model": "qwen4-35b-a3b", "input": "hi responses", "stream": sflag},
            )
            self.assertEqual(st, 200)

        # 5. Token counting endpoints
        st1, _, _ = await http_request(
            self.port, "POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "count me"}]}
        )
        st2, _, _ = await http_request(
            self.port, "POST", "/v1/responses/input_tokens", {"input": "count me too"}
        )
        self.assertEqual((st1, st2), (200, 200))

        text, parsed = await self._scrape()
        # 6 completed inference requests * 4 tokens = 24 generated tokens
        self.assertEqual(parsed["pico_qwen4_generation_tokens_total"][0][1], 24.0)
        self.assertEqual(parsed["pico_qwen4_completed_generation_tokens_total"][0][1], 24.0)
        self.assertEqual(parsed["pico_qwen4_request_prefill_seconds_count"][0][1], 6.0)
        self.assertEqual(parsed["pico_qwen4_request_decode_seconds_count"][0][1], 6.0)
        self.assertEqual(parsed["pico_qwen4_time_to_first_token_seconds_count"][0][1], 6.0)
        self.assertEqual(parsed["pico_qwen4_request_duration_seconds_count"][0][1], 6.0)
        # 3 ITL observations per 4-token request * 6 requests = 18
        self.assertEqual(parsed["pico_qwen4_inter_token_latency_seconds_count"][0][1], 18.0)
        self.assertEqual(parsed["pico_qwen4_prompt_tokens_cached_total"][0][1], 3.0)
        self.assertEqual(parsed["pico_qwen4_requests_in_flight"][0][1], 0.0)

        # Verify token count endpoints tracked
        tc_map = {lbls["endpoint"]: val for lbls, val in parsed["pico_qwen4_token_count_requests_total"]}
        self.assertEqual(tc_map["/v1/messages/count_tokens"], 1.0)
        self.assertEqual(tc_map["/v1/responses/input_tokens"], 1.0)

        # Verify sparkDash vllm:* metrics align
        self.assertEqual(get_prom_metric_sparkdash(text, "vllm:generation_tokens_total"), 24.0)
        self.assertEqual(get_prom_metric_sparkdash(text, "vllm:request_prefill_time_seconds_count"), 6.0)
        p_tot = get_prom_metric_sparkdash(text, "vllm:prompt_tokens_total")
        p_cache = get_prom_metric_sparkdash(text, "vllm:prompt_tokens_cached_total")
        p_comp = get_prom_metric_labeled_sparkdash(text, "vllm:prompt_tokens_by_source_total", "source", "local_compute")
        self.assertEqual(p_tot, p_comp + p_cache)
        self.assertEqual(get_prom_metric_sparkdash(text, "vllm:request_prefill_kv_computed_tokens_sum"), p_comp)

    async def test_live_mid_stream_and_slot_waiting_gauges(self):
        # Hold 3 requests in prefill when max_slots=2 -> running=2, waiting=1, prefilling=3
        self.daemon.prefill_gate = asyncio.Event()
        self.daemon.mid_decode_gate = asyncio.Event()

        tasks = [
            asyncio.create_task(
                http_request(
                    self.port,
                    "POST",
                    "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": f"req {i}"}], "stream": True},
                )
            )
            for i in range(3)
        ]

        # Wait until all 3 enter engine
        for _ in range(100):
            if self.http_srv.metrics.requests_in_flight == 3:
                break
            await asyncio.sleep(0.01)

        _, parsed_pf = await self._scrape()
        self.assertEqual(parsed_pf["pico_qwen4_requests_in_flight"][0][1], 3.0)
        self.assertEqual(parsed_pf["pico_qwen4_requests_running"][0][1], 2.0)
        self.assertEqual(parsed_pf["pico_qwen4_requests_waiting"][0][1], 1.0)
        self.assertEqual(parsed_pf["pico_qwen4_requests_prefilling"][0][1], 3.0)
        self.assertEqual(parsed_pf["pico_qwen4_requests_decoding"][0][1], 0.0)
        self.assertEqual(parsed_pf["vllm:num_requests_running"][0][1], 2.0)
        self.assertEqual(parsed_pf["vllm:num_requests_waiting"][0][1], 1.0)

        # Release prefill; pause mid-decode after 2 tokens emitted per request
        self.daemon.prefill_gate.set()
        await asyncio.wait_for(self.daemon.mid_decode_reached.wait(), timeout=2.0)
        await asyncio.sleep(0.03)

        _, parsed_dec = await self._scrape()
        self.assertGreaterEqual(parsed_dec["pico_qwen4_requests_decoding"][0][1], 1.0)
        # Live generation_tokens_total must advance BEFORE requests finish!
        self.assertGreaterEqual(parsed_dec["pico_qwen4_generation_tokens_total"][0][1], 2.0)
        self.assertEqual(parsed_dec["pico_qwen4_completed_generation_tokens_total"][0][1], 0.0)

        self.daemon.mid_decode_gate.set()
        results = await asyncio.gather(*tasks)
        self.assertTrue(all(st == 200 for st, _, _ in results))

        _, parsed_done = await self._scrape()
        self.assertEqual(parsed_done["pico_qwen4_requests_in_flight"][0][1], 0.0)
        self.assertEqual(parsed_done["pico_qwen4_requests_running"][0][1], 0.0)
        self.assertEqual(parsed_done["pico_qwen4_requests_waiting"][0][1], 0.0)
        self.assertEqual(parsed_done["pico_qwen4_requests_prefilling"][0][1], 0.0)
        self.assertEqual(parsed_done["pico_qwen4_requests_decoding"][0][1], 0.0)
        self.assertEqual(parsed_done["pico_qwen4_generation_tokens_total"][0][1], 12.0)
        self.assertEqual(parsed_done["pico_qwen4_completed_generation_tokens_total"][0][1], 12.0)

    async def test_vision_metrics(self):
        fake_img = ProcessedImage(
            token_offset=0,
            grid_t=1,
            grid_h=4,
            grid_w=4,
            content_hash=0x123456789ABCDEF0,
            patches_bf16=b"\x00" * (1 * 4 * 4 * 1536 * 2),
        )
        with mock.patch.object(server_mod, "preprocess_image_spec", return_value=fake_img):
            st, _, _ = await http_request(
                self.port,
                "POST",
                "/v1/chat/completions",
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe"},
                                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                            ],
                        }
                    ],
                    "stream": True,
                },
            )
        self.assertEqual(st, 200)
        self.assertEqual(self.daemon.received_vreq_images, [1])

        _, parsed = await self._scrape()
        self.assertEqual(parsed["pico_qwen4_vision_requests_total"][0][1], 1.0)
        self.assertEqual(parsed["pico_qwen4_vision_images_total"][0][1], 1.0)
        self.assertEqual(parsed["pico_qwen4_vision_image_tokens_total"][0][1], float(fake_img.num_merged_tokens))
        self.assertEqual(parsed["pico_qwen4_vision_preprocess_seconds_count"][0][1], 1.0)
        self.assertEqual(parsed["pico_qwen4_vision_prefill_seconds_count"][0][1], 1.0)

    async def test_cancellation_and_errors_and_engine_down(self):
        # 1. Mid-stream client disconnect -> cancelled, live tokens preserved, gauges reset
        self.daemon.mid_decode_gate = asyncio.Event()
        self.daemon.mid_decode_reached.clear()
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        raw = json.dumps({"messages": [{"role": "user", "content": "cancel me"}], "stream": True}).encode("utf-8")
        writer.write(
            (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{self.port}\r\n"
                f"Content-Length: {len(raw)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("latin1")
            + raw
        )
        await writer.drain()
        await asyncio.wait_for(self.daemon.mid_decode_reached.wait(), timeout=2.0)
        await asyncio.sleep(0.02)
        writer.close()
        await writer.wait_closed()
        self.daemon.mid_decode_gate.set()
        for _ in range(100):
            if self.http_srv.metrics.requests_in_flight == 0:
                break
            await asyncio.sleep(0.01)

        # 2. Invalid JSON -> 500 + invalid_json error counter
        st_json, _, _ = await http_request(self.port, "POST", "/v1/chat/completions", b"{not-json")
        self.assertEqual(st_json, 500)

        # 3. VisionInputError -> 400 + invalid_image error counter
        with mock.patch.object(server_mod, "preprocess_image_spec", side_effect=VisionInputError("bad img")):
            st_vis, _, _ = await http_request(
                self.port,
                "POST",
                "/v1/chat/completions",
                {
                    "messages": [
                        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,bad"}}]}
                    ]
                },
            )
        self.assertEqual(st_vis, 400)

        # 4. ContextLengthError from engine -> 400 + context_length_exceeded error counter
        self.daemon.mid_decode_gate = None
        self.daemon.next_error = "context_length_exceeded"
        st_ctx, _, _ = await http_request(
            self.port, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "too long"}]}
        )
        self.assertEqual(st_ctx, 400)

        # 5. Stop engine -> /metrics still returns 200 with engine_up=0
        await self.daemon.stop()
        self.http_srv.engine._last_alive_ts = 0.0
        _, parsed = await self._scrape()
        self.assertEqual(parsed["pico_qwen4_engine_up"][0][1], 0.0)
        self.assertEqual(parsed["pico_qwen4_requests_in_flight"][0][1], 0.0)
        self.assertGreaterEqual(parsed["pico_qwen4_generation_tokens_total"][0][1], 2.0)
        self.assertEqual(parsed["pico_qwen4_completed_generation_tokens_total"][0][1], 0.0)

        req_statuses = {
            (lbls["endpoint"], lbls["status"]): val for lbls, val in parsed["pico_qwen4_requests_total"]
        }
        self.assertEqual(req_statuses[("/v1/chat/completions", "cancelled")], 1.0)
        self.assertEqual(req_statuses[("/v1/chat/completions", "error")], 3.0)

        err_map = {lbls["error_type"]: val for lbls, val in parsed["pico_qwen4_request_errors_total"]}
        self.assertEqual(err_map["invalid_json"], 1.0)
        self.assertEqual(err_map["invalid_image"], 1.0)
        self.assertEqual(err_map["context_length_exceeded"], 1.0)

    async def test_engine_premature_eof_recorded_as_engine_error(self):
        self.daemon.drop_before_end = True
        st, _, _ = await http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "eof mid stream"}], "stream": True},
        )
        self.assertEqual(st, 200)
        _, parsed = await self._scrape()
        self.assertEqual(parsed["pico_qwen4_request_prefill_seconds_count"][0][1], 0.0)
        self.assertEqual(parsed["pico_qwen4_prompt_tokens_total"][0][1], 0.0)
        self.assertEqual(parsed["pico_qwen4_generation_tokens_total"][0][1], 4.0)
        self.assertEqual(parsed["pico_qwen4_completed_generation_tokens_total"][0][1], 0.0)
        err_map = {lbls["error_type"]: val for lbls, val in parsed["pico_qwen4_request_errors_total"]}
        self.assertEqual(err_map["engine_error"], 1.0)

    async def test_env_max_slots_and_disable_vllm_compat(self):
        with (
            mock.patch.dict(os.environ, {"PICO_MAX_SLOTS": "8", "PICO_METRICS_VLLM_COMPAT": "0"}),
            mock.patch.object(server_mod, "LightweightQwen4Tokenizer", return_value=_FakeTokenizer()),
            mock.patch.object(server_mod, "load_encoding_qwen4", return_value=_FakeEncMod),
        ):
            srv = server_mod.PicoHttpServer(
                model_dir=self.tmpdir.name,
                alias="qwen4-env",
                sock_path=self.sock_path,
                max_context=131072,
            )
            self.assertEqual(srv.max_slots, 8)
            txt = srv.metrics.render_prometheus(engine_up=True)
            parsed = parse_prometheus_text(txt)
            self.assertEqual(parsed["pico_qwen4_max_slots"][0][1], 8.0)
            self.assertNotIn("vllm:num_requests_running", parsed)


if __name__ == "__main__":
    unittest.main()
