#!/usr/bin/env python3
"""
Zero-dependency Prometheus metrics collector for pico-thor-qwen4.

Exposes:
  1. Native `pico_qwen4_*` series covering concurrency/slots, requests, errors,
     prompt/cached/computed/live-generation tokens, prefix-cache hit ratio,
     DFlash2 verify steps & tokens/step, TTFT/prefill/decode/E2E/ITL histograms,
     and multimodal vision preprocessing & prefill stats.
  2. Standard `vllm:*` compatible series (enabled by default; disable with
     PICO_METRICS_VLLM_COMPAT=0) so existing Prometheus/Grafana vLLM dashboards
     and tools like sparkDash work out of the box without configuration changes.
"""

from __future__ import annotations

import bisect
import math
import os
import time
from typing import Any

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

TTFT_BUCKETS = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0)
PREFILL_BUCKETS = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0)
DECODE_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0)
E2E_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0, 300.0)
ITL_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
VISION_PREP_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
VISION_PREFILL_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0)

KNOWN_ENDPOINTS = frozenset(
    {
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/responses",
        "/v1/messages/count_tokens",
        "/v1/responses/input_tokens",
    }
)

KNOWN_ERROR_TYPES = frozenset(
    {
        "context_length_exceeded",
        "invalid_image",
        "invalid_json",
        "engine_error",
        "server_error",
    }
)


def _escape_help(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n")


def _escape_label(val: str) -> str:
    return val.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labels: dict[str, str] | None) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{_escape_label(str(v))}"' for k, v in labels.items())
    return "{" + inner + "}"


def _format_float(val: float) -> str:
    if not math.isfinite(val):
        return "0.000000"
    return f"{val:.6f}"


def _format_le(bound: float) -> str:
    if bound == int(bound):
        return str(int(bound))
    return f"{bound:g}"


def _safe_nonneg_float(val: Any) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(f) or f < 0.0:
        return 0.0
    return f


def _safe_nonneg_int(val: Any) -> int:
    try:
        i = int(val)
    except (TypeError, ValueError):
        return 0
    return i if i > 0 else 0


def normalize_endpoint(path: str) -> str:
    return path if path in KNOWN_ENDPOINTS else "other"


def normalize_error_type(error_type: str) -> str:
    return error_type if error_type in KNOWN_ERROR_TYPES else "server_error"


def normalize_finish_reason(raw: str | None) -> str:
    s = (raw or "").strip().lower()
    if s in ("stop", "end_turn", "completed"):
        return "stop"
    if s in ("length", "max_tokens", "max_output_tokens", "incomplete"):
        return "length"
    if s in ("tool_calls", "tool_use"):
        return "tool_calls"
    return "other"


class PrometheusHistogram:
    """Lightweight cumulative Prometheus histogram (zero external deps)."""

    __slots__ = ("buckets", "counts", "total_count", "total_sum")

    def __init__(self, buckets: tuple[float, ...]):
        self.buckets = tuple(buckets)
        self.counts = [0] * len(self.buckets)
        self.total_count = 0
        self.total_sum = 0.0

    def observe(self, value: float) -> None:
        if not math.isfinite(value):
            return
        if value < 0.0:
            value = 0.0
        idx = bisect.bisect_left(self.buckets, value)
        if idx < len(self.buckets):
            self.counts[idx] += 1
        self.total_count += 1
        self.total_sum += value

    def append_lines(
        self,
        out: list[str],
        name: str,
        help_text: str,
        base_labels: dict[str, str] | None = None,
    ) -> None:
        out.append(f"# HELP {name} {_escape_help(help_text)}")
        out.append(f"# TYPE {name} histogram")
        base_items = list(base_labels.items()) if base_labels else []
        running = 0
        for bound, cnt in zip(self.buckets, self.counts):
            running += cnt
            lbl = _format_labels(dict(base_items + [("le", _format_le(bound))]))
            out.append(f"{name}_bucket{lbl} {running}")
        inf_lbl = _format_labels(dict(base_items + [("le", "+Inf")]))
        out.append(f"{name}_bucket{inf_lbl} {self.total_count}")
        base_lbl = _format_labels(base_labels)
        out.append(f"{name}_sum{base_lbl} {_format_float(self.total_sum)}")
        out.append(f"{name}_count{base_lbl} {self.total_count}")


class RequestMetricsTracker:
    """
    Per-request lifecycle state machine.

    Guarantees that:
      - active gauges (in_flight / prefilling / decoding) never leak or go negative,
      - each request records exactly one terminal outcome (ok / cancelled / error),
      - live generation token increments reconcile cleanly at completion without double-counting.
    """

    __slots__ = (
        "_collector",
        "endpoint",
        "stream",
        "t0",
        "_in_engine",
        "_phase",
        "_first_token_ts",
        "_prev_token_ts",
        "_streamed_tokens",
        "_num_images",
        "_finalized",
    )

    def __init__(self, collector: MetricsCollector, endpoint: str, stream: bool = False):
        self._collector = collector
        self.endpoint = normalize_endpoint(endpoint)
        self.stream = bool(stream)
        self.t0 = time.perf_counter()
        self._in_engine = False
        self._phase: str | None = None  # None | "prefill" | "decode"
        self._first_token_ts: float | None = None
        self._prev_token_ts: float | None = None
        self._streamed_tokens = 0
        self._num_images = 0
        self._finalized = False

    def set_stream(self, stream: bool) -> None:
        self.stream = bool(stream)

    def record_vision_preprocess(self, num_images: int, num_image_tokens: int, duration_sec: float) -> None:
        n_img = _safe_nonneg_int(num_images)
        n_tok = _safe_nonneg_int(num_image_tokens)
        if n_img <= 0:
            return
        self._num_images = n_img
        c = self._collector
        c.vision_images_total += n_img
        c.vision_image_tokens_total += n_tok
        c.vision_preprocess_seconds.observe(_safe_nonneg_float(duration_sec))

    def on_engine_start(self) -> None:
        if self._in_engine:
            return
        self._in_engine = True
        self._phase = "prefill"
        c = self._collector
        c.requests_in_flight += 1
        c.requests_prefilling += 1

    def on_token(self, now: float | None = None) -> None:
        ts = time.perf_counter() if now is None else now
        c = self._collector
        if self._first_token_ts is None:
            self._first_token_ts = ts
            if self._phase == "prefill":
                c.requests_prefilling = max(0, c.requests_prefilling - 1)
                c.requests_decoding += 1
                self._phase = "decode"
        elif self._prev_token_ts is not None:
            c.itl_seconds.observe(max(0.0, ts - self._prev_token_ts))
        self._prev_token_ts = ts
        self._streamed_tokens += 1
        c.generation_tokens_total += 1

    def on_engine_finish(self) -> None:
        if not self._in_engine:
            return
        self._in_engine = False
        c = self._collector
        c.requests_in_flight = max(0, c.requests_in_flight - 1)
        if self._phase == "prefill":
            c.requests_prefilling = max(0, c.requests_prefilling - 1)
        elif self._phase == "decode":
            c.requests_decoding = max(0, c.requests_decoding - 1)
        self._phase = None

    def record_complete(
        self,
        end_stats: dict[str, Any],
        prompt_len: int,
        finish_reason: str | None = None,
        now: float | None = None,
    ) -> None:
        self.on_engine_finish()
        if self._finalized:
            return
        self._finalized = True

        ts = time.perf_counter() if now is None else now
        wall_s = max(0.0, ts - self.t0)
        ttft_s = max(0.0, (self._first_token_ts - self.t0) if self._first_token_ts is not None else wall_s)

        p_toks = _safe_nonneg_int(end_stats.get("prompt_tokens", prompt_len))
        cached_toks = min(_safe_nonneg_int(end_stats.get("cached_tokens", 0)), p_toks)
        computed_toks = p_toks - cached_toks
        c_toks = _safe_nonneg_int(end_stats.get("completion_tokens", self._streamed_tokens))
        verify_steps = _safe_nonneg_int(end_stats.get("verify_steps", 0))
        prefill_s = _safe_nonneg_float(end_stats.get("prefill_ms", 0.0)) / 1000.0
        decode_s = _safe_nonneg_float(end_stats.get("decode_ms", 0.0)) / 1000.0
        fin = normalize_finish_reason(finish_reason if finish_reason is not None else end_stats.get("finish_reason"))

        c = self._collector
        key = (self.endpoint, "true" if self.stream else "false", "ok")
        c.requests_total[key] = c.requests_total.get(key, 0) + 1
        c.finish_reasons[fin] = c.finish_reasons.get(fin, 0) + 1

        c.prompt_tokens_total += p_toks
        c.prompt_tokens_cached_total += cached_toks
        c.prompt_tokens_computed_total += computed_toks

        # Reconcile any gap if engine reported more completion tokens than TOK lines seen
        if c_toks > self._streamed_tokens:
            c.generation_tokens_total += c_toks - self._streamed_tokens
        c.completed_generation_tokens_total += c_toks
        c.decode_verify_steps_total += verify_steps

        c.prefill_kv_computed_tokens_sum += computed_toks
        c.prefill_kv_computed_tokens_count += 1

        c.ttft_seconds.observe(ttft_s)
        c.prefill_seconds.observe(prefill_s)
        c.decode_seconds.observe(decode_s)
        c.e2e_seconds.observe(wall_s)

        if self._num_images > 0:
            c.vision_requests_total += 1
            c.vision_prefill_seconds.observe(prefill_s)

    def record_cancelled(self) -> None:
        self.on_engine_finish()
        if self._finalized:
            return
        self._finalized = True
        c = self._collector
        key = (self.endpoint, "true" if self.stream else "false", "cancelled")
        c.requests_total[key] = c.requests_total.get(key, 0) + 1

    def record_error(self, error_type: str) -> None:
        self.on_engine_finish()
        if self._finalized:
            return
        self._finalized = True
        etype = normalize_error_type(error_type)
        c = self._collector
        key = (self.endpoint, "true" if self.stream else "false", "error")
        c.requests_total[key] = c.requests_total.get(key, 0) + 1
        ekey = (self.endpoint, etype)
        c.errors_total[ekey] = c.errors_total.get(ekey, 0) + 1

    def close(self) -> None:
        self.on_engine_finish()


class MetricsCollector:
    """Process-wide Prometheus metrics registry for PicoHttpServer."""

    def __init__(
        self,
        model: str,
        max_context: int,
        max_slots: int = 0,
        vllm_compat: bool | None = None,
    ):
        self.model = model
        self.max_context = max(0, int(max_context))
        self.max_slots = max(0, int(max_slots))
        if vllm_compat is None:
            raw = os.environ.get("PICO_METRICS_VLLM_COMPAT", "1").strip().lower()
            self.vllm_compat = raw not in ("0", "false", "no", "off")
        else:
            self.vllm_compat = bool(vllm_compat)

        self.start_monotonic = time.monotonic()

        # Live concurrency gauges
        self.requests_in_flight = 0
        self.requests_prefilling = 0
        self.requests_decoding = 0

        # Request & error counters
        self.requests_total: dict[tuple[str, str, str], int] = {}
        self.finish_reasons: dict[str, int] = {}
        self.errors_total: dict[tuple[str, str], int] = {}
        self.token_count_requests: dict[str, int] = {}

        # Token & speculative decoding counters
        self.prompt_tokens_total = 0
        self.prompt_tokens_cached_total = 0
        self.prompt_tokens_computed_total = 0
        self.generation_tokens_total = 0
        self.completed_generation_tokens_total = 0
        self.decode_verify_steps_total = 0

        # Summary aligned 1:1 with prefill_seconds for exact uncached prefill tok/s
        self.prefill_kv_computed_tokens_sum = 0
        self.prefill_kv_computed_tokens_count = 0

        # Latency histograms
        self.ttft_seconds = PrometheusHistogram(TTFT_BUCKETS)
        self.prefill_seconds = PrometheusHistogram(PREFILL_BUCKETS)
        self.decode_seconds = PrometheusHistogram(DECODE_BUCKETS)
        self.e2e_seconds = PrometheusHistogram(E2E_BUCKETS)
        self.itl_seconds = PrometheusHistogram(ITL_BUCKETS)

        # Vision counters & histograms
        self.vision_requests_total = 0
        self.vision_images_total = 0
        self.vision_image_tokens_total = 0
        self.vision_preprocess_seconds = PrometheusHistogram(VISION_PREP_BUCKETS)
        self.vision_prefill_seconds = PrometheusHistogram(VISION_PREFILL_BUCKETS)

    def begin_request(self, endpoint: str, stream: bool = False) -> RequestMetricsTracker:
        return RequestMetricsTracker(self, endpoint=endpoint, stream=stream)

    def record_token_count_request(self, endpoint: str) -> None:
        ep = normalize_endpoint(endpoint)
        self.token_count_requests[ep] = self.token_count_requests.get(ep, 0) + 1

    def record_non_inference_error(self, endpoint: str, error_type: str) -> None:
        ekey = (normalize_endpoint(endpoint), normalize_error_type(error_type))
        self.errors_total[ekey] = self.errors_total.get(ekey, 0) + 1

    @property
    def requests_running(self) -> int:
        if self.max_slots > 0:
            return min(self.requests_in_flight, self.max_slots)
        return self.requests_in_flight

    @property
    def requests_waiting(self) -> int:
        if self.max_slots > 0:
            return max(0, self.requests_in_flight - self.max_slots)
        return 0

    @property
    def prefix_cache_hit_ratio(self) -> float:
        if self.prompt_tokens_total <= 0:
            return 0.0
        return self.prompt_tokens_cached_total / self.prompt_tokens_total

    @property
    def decode_tokens_per_step_avg(self) -> float:
        if self.decode_verify_steps_total <= 0:
            return 0.0
        return self.completed_generation_tokens_total / self.decode_verify_steps_total

    def render_prometheus(self, engine_up: bool = True) -> str:
        lines: list[str] = []
        uptime = max(0.0, time.monotonic() - self.start_monotonic)
        running = self.requests_running
        waiting = self.requests_waiting

        # ---- Native pico_qwen4_* metrics ----
        info_lbl = _format_labels(
            {
                "model": self.model,
                "max_context": str(self.max_context),
                "max_slots": str(self.max_slots),
            }
        )
        lines.append("# HELP pico_qwen4_info Static server configuration metadata.")
        lines.append("# TYPE pico_qwen4_info gauge")
        lines.append(f"pico_qwen4_info{info_lbl} 1")

        lines.append("# HELP pico_qwen4_uptime_seconds HTTP server process uptime in seconds.")
        lines.append("# TYPE pico_qwen4_uptime_seconds gauge")
        lines.append(f"pico_qwen4_uptime_seconds {_format_float(uptime)}")

        lines.append("# HELP pico_qwen4_engine_up Whether the pico-qwen4 Unix IPC engine responded to PING (1=up, 0=down).")
        lines.append("# TYPE pico_qwen4_engine_up gauge")
        lines.append(f"pico_qwen4_engine_up {1 if engine_up else 0}")

        lines.append("# HELP pico_qwen4_max_slots Configured maximum concurrent engine slots (0 if unspecified).")
        lines.append("# TYPE pico_qwen4_max_slots gauge")
        lines.append(f"pico_qwen4_max_slots {self.max_slots}")

        lines.append("# HELP pico_qwen4_max_context_tokens Configured maximum context length per slot in tokens.")
        lines.append("# TYPE pico_qwen4_max_context_tokens gauge")
        lines.append(f"pico_qwen4_max_context_tokens {self.max_context}")

        lines.append("# HELP pico_qwen4_requests_in_flight Total inference requests currently submitted to the engine (running + waiting).")
        lines.append("# TYPE pico_qwen4_requests_in_flight gauge")
        lines.append(f"pico_qwen4_requests_in_flight {self.requests_in_flight}")

        lines.append("# HELP pico_qwen4_requests_running Estimated inference requests actively occupying engine slots.")
        lines.append("# TYPE pico_qwen4_requests_running gauge")
        lines.append(f"pico_qwen4_requests_running {running}")

        lines.append("# HELP pico_qwen4_requests_waiting Estimated inference requests queued waiting for an engine slot.")
        lines.append("# TYPE pico_qwen4_requests_waiting gauge")
        lines.append(f"pico_qwen4_requests_waiting {waiting}")

        lines.append("# HELP pico_qwen4_requests_prefilling In-flight inference requests waiting for their first output token.")
        lines.append("# TYPE pico_qwen4_requests_prefilling gauge")
        lines.append(f"pico_qwen4_requests_prefilling {self.requests_prefilling}")

        lines.append("# HELP pico_qwen4_requests_decoding In-flight inference requests actively streaming output tokens.")
        lines.append("# TYPE pico_qwen4_requests_decoding gauge")
        lines.append(f"pico_qwen4_requests_decoding {self.requests_decoding}")

        lines.append("# HELP pico_qwen4_requests_total Total inference requests by endpoint, stream mode, and terminal status.")
        lines.append("# TYPE pico_qwen4_requests_total counter")
        for (ep, stream_s, status), cnt in sorted(self.requests_total.items()):
            lbl = _format_labels({"endpoint": ep, "stream": stream_s, "status": status})
            lines.append(f"pico_qwen4_requests_total{lbl} {cnt}")

        lines.append("# HELP pico_qwen4_request_finish_reason_total Completed inference requests by normalized finish reason.")
        lines.append("# TYPE pico_qwen4_request_finish_reason_total counter")
        for fin, cnt in sorted(self.finish_reasons.items()):
            lbl = _format_labels({"finish_reason": fin})
            lines.append(f"pico_qwen4_request_finish_reason_total{lbl} {cnt}")

        lines.append("# HELP pico_qwen4_request_errors_total Total failed HTTP requests by endpoint and error type.")
        lines.append("# TYPE pico_qwen4_request_errors_total counter")
        for (ep, etype), cnt in sorted(self.errors_total.items()):
            lbl = _format_labels({"endpoint": ep, "error_type": etype})
            lines.append(f"pico_qwen4_request_errors_total{lbl} {cnt}")

        lines.append("# HELP pico_qwen4_token_count_requests_total Total token-counting API requests by endpoint.")
        lines.append("# TYPE pico_qwen4_token_count_requests_total counter")
        for ep, cnt in sorted(self.token_count_requests.items()):
            lbl = _format_labels({"endpoint": ep})
            lines.append(f"pico_qwen4_token_count_requests_total{lbl} {cnt}")

        lines.append("# HELP pico_qwen4_prompt_tokens_total Cumulative full prompt tokens across completed requests (includes cached prefix).")
        lines.append("# TYPE pico_qwen4_prompt_tokens_total counter")
        lines.append(f"pico_qwen4_prompt_tokens_total {self.prompt_tokens_total}")

        lines.append("# HELP pico_qwen4_prompt_tokens_cached_total Cumulative prompt tokens reused from GPU prefix cache.")
        lines.append("# TYPE pico_qwen4_prompt_tokens_cached_total counter")
        lines.append(f"pico_qwen4_prompt_tokens_cached_total {self.prompt_tokens_cached_total}")

        lines.append("# HELP pico_qwen4_prompt_tokens_computed_total Cumulative uncached prompt tokens actually computed by prefill.")
        lines.append("# TYPE pico_qwen4_prompt_tokens_computed_total counter")
        lines.append(f"pico_qwen4_prompt_tokens_computed_total {self.prompt_tokens_computed_total}")

        lines.append("# HELP pico_qwen4_prefix_cache_hit_ratio Cumulative prompt token prefix-cache hit ratio (0..1).")
        lines.append("# TYPE pico_qwen4_prefix_cache_hit_ratio gauge")
        lines.append(f"pico_qwen4_prefix_cache_hit_ratio {_format_float(self.prefix_cache_hit_ratio)}")

        lines.append("# HELP pico_qwen4_generation_tokens_total Cumulative output tokens generated (incremented live as tokens stream).")
        lines.append("# TYPE pico_qwen4_generation_tokens_total counter")
        lines.append(f"pico_qwen4_generation_tokens_total {self.generation_tokens_total}")

        lines.append("# HELP pico_qwen4_completed_generation_tokens_total Cumulative output tokens over completed requests (aligned with decode_seconds and verify_steps).")
        lines.append("# TYPE pico_qwen4_completed_generation_tokens_total counter")
        lines.append(f"pico_qwen4_completed_generation_tokens_total {self.completed_generation_tokens_total}")

        lines.append("# HELP pico_qwen4_decode_verify_steps_total Cumulative engine decode/DFlash2 verify steps over completed requests.")
        lines.append("# TYPE pico_qwen4_decode_verify_steps_total counter")
        lines.append(f"pico_qwen4_decode_verify_steps_total {self.decode_verify_steps_total}")

        lines.append("# HELP pico_qwen4_decode_tokens_per_step_avg Cumulative average output tokens emitted per verify step (DFlash2 acceptance length).")
        lines.append("# TYPE pico_qwen4_decode_tokens_per_step_avg gauge")
        lines.append(f"pico_qwen4_decode_tokens_per_step_avg {_format_float(self.decode_tokens_per_step_avg)}")

        self.ttft_seconds.append_lines(
            lines,
            "pico_qwen4_time_to_first_token_seconds",
            "End-to-end HTTP time to first token (TTFT) in seconds for completed requests.",
        )
        self.prefill_seconds.append_lines(
            lines,
            "pico_qwen4_request_prefill_seconds",
            "Engine-measured GPU prefill duration in seconds for completed requests.",
        )
        self.decode_seconds.append_lines(
            lines,
            "pico_qwen4_request_decode_seconds",
            "Engine-measured GPU decode duration in seconds for completed requests.",
        )
        self.e2e_seconds.append_lines(
            lines,
            "pico_qwen4_request_duration_seconds",
            "End-to-end HTTP request wall-clock duration in seconds for completed requests.",
        )
        self.itl_seconds.append_lines(
            lines,
            "pico_qwen4_inter_token_latency_seconds",
            "Observed inter-token arrival latency in seconds between consecutive streamed tokens.",
        )

        lines.append("# HELP pico_qwen4_vision_requests_total Completed inference requests containing at least one image.")
        lines.append("# TYPE pico_qwen4_vision_requests_total counter")
        lines.append(f"pico_qwen4_vision_requests_total {self.vision_requests_total}")

        lines.append("# HELP pico_qwen4_vision_images_total Total images preprocessed across multimodal requests.")
        lines.append("# TYPE pico_qwen4_vision_images_total counter")
        lines.append(f"pico_qwen4_vision_images_total {self.vision_images_total}")

        lines.append("# HELP pico_qwen4_vision_image_tokens_total Total merged visual tokens expanded across multimodal requests.")
        lines.append("# TYPE pico_qwen4_vision_image_tokens_total counter")
        lines.append(f"pico_qwen4_vision_image_tokens_total {self.vision_image_tokens_total}")

        self.vision_preprocess_seconds.append_lines(
            lines,
            "pico_qwen4_vision_preprocess_seconds",
            "CPU image decode, smart_resize, and BF16 patchify latency in seconds.",
        )
        self.vision_prefill_seconds.append_lines(
            lines,
            "pico_qwen4_vision_prefill_seconds",
            "Engine-measured GPU prefill duration (including ViT encoding) in seconds for multimodal requests.",
        )

        # ---- vLLM-compatible vllm:* metrics (for sparkDash & Grafana vLLM dashboards) ----
        if self.vllm_compat:
            mlbl_dict = {"model_name": self.model}
            mlbl = _format_labels(mlbl_dict)

            lines.append("# HELP vllm:num_requests_running Number of requests currently running on GPU.")
            lines.append("# TYPE vllm:num_requests_running gauge")
            lines.append(f"vllm:num_requests_running{mlbl} {running}")

            lines.append("# HELP vllm:num_requests_waiting Number of requests waiting to be processed.")
            lines.append("# TYPE vllm:num_requests_waiting gauge")
            lines.append(f"vllm:num_requests_waiting{mlbl} {waiting}")

            lines.append("# HELP vllm:num_preemptions_total Cumulative number of preemptions from the engine.")
            lines.append("# TYPE vllm:num_preemptions_total counter")
            lines.append(f"vllm:num_preemptions_total{mlbl} 0")

            lines.append("# HELP vllm:prompt_tokens_total Number of prefill tokens processed.")
            lines.append("# TYPE vllm:prompt_tokens_total counter")
            lines.append(f"vllm:prompt_tokens_total{mlbl} {self.prompt_tokens_total}")

            lines.append("# HELP vllm:prompt_tokens_cached_total Number of prefill tokens served from prefix cache.")
            lines.append("# TYPE vllm:prompt_tokens_cached_total counter")
            lines.append(f"vllm:prompt_tokens_cached_total{mlbl} {self.prompt_tokens_cached_total}")

            compute_lbl = _format_labels({"model_name": self.model, "source": "local_compute"})
            cache_lbl = _format_labels({"model_name": self.model, "source": "local_cache_hit"})
            lines.append("# HELP vllm:prompt_tokens_by_source_total Number of prefill tokens broken down by compute vs prefix cache hit.")
            lines.append("# TYPE vllm:prompt_tokens_by_source_total counter")
            lines.append(f"vllm:prompt_tokens_by_source_total{compute_lbl} {self.prompt_tokens_computed_total}")
            lines.append(f"vllm:prompt_tokens_by_source_total{cache_lbl} {self.prompt_tokens_cached_total}")

            lines.append("# HELP vllm:generation_tokens_total Number of generation tokens processed.")
            lines.append("# TYPE vllm:generation_tokens_total counter")
            lines.append(f"vllm:generation_tokens_total{mlbl} {self.generation_tokens_total}")

            lines.append("# HELP vllm:prefix_cache_queries_total Number of prefix cache queries in terms of tokens.")
            lines.append("# TYPE vllm:prefix_cache_queries_total counter")
            lines.append(f"vllm:prefix_cache_queries_total{mlbl} {self.prompt_tokens_total}")

            lines.append("# HELP vllm:prefix_cache_hits_total Number of prefix cache hits in terms of tokens.")
            lines.append("# TYPE vllm:prefix_cache_hits_total counter")
            lines.append(f"vllm:prefix_cache_hits_total{mlbl} {self.prompt_tokens_cached_total}")

            lines.append("# HELP vllm:request_success_total Count of successfully processed requests.")
            lines.append("# TYPE vllm:request_success_total counter")
            for fin, cnt in sorted(self.finish_reasons.items()):
                flbl = _format_labels({"model_name": self.model, "finished_reason": fin})
                lines.append(f"vllm:request_success_total{flbl} {cnt}")

            self.ttft_seconds.append_lines(
                lines,
                "vllm:time_to_first_token_seconds",
                "Histogram of time to first token in seconds.",
                base_labels=mlbl_dict,
            )
            self.e2e_seconds.append_lines(
                lines,
                "vllm:e2e_request_latency_seconds",
                "Histogram of end to end request latency in seconds.",
                base_labels=mlbl_dict,
            )
            self.itl_seconds.append_lines(
                lines,
                "vllm:inter_token_latency_seconds",
                "Histogram of inter-token latency in seconds.",
                base_labels=mlbl_dict,
            )
            self.prefill_seconds.append_lines(
                lines,
                "vllm:request_prefill_time_seconds",
                "Histogram of time spent in PREFILL phase for request.",
                base_labels=mlbl_dict,
            )

            lines.append("# HELP vllm:request_prefill_kv_computed_tokens Summary of uncached prompt tokens computed during prefill.")
            lines.append("# TYPE vllm:request_prefill_kv_computed_tokens summary")
            lines.append(f"vllm:request_prefill_kv_computed_tokens_sum{mlbl} {self.prefill_kv_computed_tokens_sum}")
            lines.append(f"vllm:request_prefill_kv_computed_tokens_count{mlbl} {self.prefill_kv_computed_tokens_count}")

            if self.max_slots > 0 and self.max_context > 0:
                cfg_lbl = _format_labels(
                    {
                        "model_name": self.model,
                        "kv_cache_size_tokens": str(self.max_slots * self.max_context),
                    }
                )
                lines.append("# HELP vllm:cache_config_info Information of the KV cache configuration.")
                lines.append("# TYPE vllm:cache_config_info gauge")
                lines.append(f"vllm:cache_config_info{cfg_lbl} 1")

        return "\n".join(lines) + "\n"
