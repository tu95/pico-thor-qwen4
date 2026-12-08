#!/usr/bin/env python3
"""
pico-thor-qwen4 HTTP Server (OpenAI /v1/chat/completions + /v1/responses + Anthropic /v1/messages + /v1/models + /health + /metrics)
Ultra-lightweight (<60 MiB RAM), zero PyTorch/transformers: uses tiktoken + Qwen4's official encoding_qwen4.py!
"""

from __future__ import annotations

import argparse
import array
import asyncio
import base64
import importlib.util
import json
import os
import re
import socket
import struct
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import tiktoken

from metrics import (
    PROMETHEUS_CONTENT_TYPE,
    MetricsCollector,
    RequestMetricsTracker,
)
from vision_preprocess import (
    MAX_IMAGES_PER_REQ,
    ProcessedImage,
    VisionInputError,
    estimate_image_tokens,
    preprocess_image_spec,
)

# Official Qwen4 special token IDs (from tokenizer_config.json)
TOK_ENDOFTEXT    = 248044
TOK_IM_START     = 248045
TOK_IM_END       = 248046
TOK_VISION_START = 248053
TOK_VISION_END   = 248054
TOK_IMAGE_PAD    = 248056
TOK_TOOL_O       = 248058
TOK_TOOL_C       = 248059
TOK_THINK_O      = 248068
TOK_THINK_C      = 248069

QWEN4_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class LightweightQwen4Tokenizer:
    """Satisfies encoding_qwen4.TokenizerProtocol using pure tiktoken (no transformers/torch)."""

    def __init__(self, model_dir: str):
        mdir = Path(model_dir)
        vocab_file = mdir / "tiktoken.model"
        cfg_file = mdir / "tokenizer_config.json"
        if not vocab_file.is_file():
            raise FileNotFoundError(f"missing {vocab_file}")

        known_specials: dict[int, str] = {}
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            for k, v in (cfg.get("added_tokens_decoder") or {}).items():
                known_specials[int(k)] = v["content"] if isinstance(v, dict) else str(v)

        mergeable_ranks = {
            base64.b64decode(tok_b64): int(rank)
            for line in vocab_file.read_bytes().splitlines()
            if line
            for tok_b64, rank in (line.split(),)
        }
        first_special = len(mergeable_ranks)
        final_vocab_size = first_special + 276
        self.special_tokens: dict[str, int] = {
            known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
            for tid in range(first_special, final_vocab_size)
        }
        self.enc = tiktoken.Encoding(
            name="qwen4",
            pat_str=QWEN4_PAT_STR,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        assert self.enc.n_vocab == 248320, f"unexpected vocab {self.enc.n_vocab}"

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not text:
            return []
        if allow_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode(text, disallowed_special=())

    def decode(self, token_ids: int | list[int], **kwargs: Any) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return self.enc.decode(token_ids, errors="replace")

    def decode_bytes(self, token_ids: list[int]) -> bytes:
        return self.enc.decode_bytes(token_ids)


def load_encoding_qwen4(model_dir: str):
    p = Path(model_dir) / "encoding_qwen4.py"
    spec = importlib.util.spec_from_file_location("encoding_qwen4", str(p))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod
    spec.loader.exec_module(mod)
    return mod


class IncrementalUTF8Decoder:
    """Lossless incremental UTF-8 decoder over token IDs (buffers split multi-byte UTF-8 sequences)."""

    def __init__(self, tok: LightweightQwen4Tokenizer):
        self.tok = tok
        self.buf = bytearray()

    def push(self, tid: int) -> str:
        self.buf.extend(self.tok.enc.decode_single_token_bytes(tid))
        # Decode longest valid UTF-8 prefix
        for trim in range(min(4, len(self.buf))):
            end = len(self.buf) - trim
            try:
                s = bytes(self.buf[:end]).decode("utf-8")
                del self.buf[:end]
                return s
            except UnicodeDecodeError:
                continue
        return ""

    def flush(self) -> str:
        if not self.buf:
            return ""
        s = bytes(self.buf).decode("utf-8", errors="replace")
        self.buf.clear()
        return s


class ContextLengthError(ValueError):
    """Raised when prompt length exceeds engine max_context."""


def _opt_float(val: Any, default: float) -> float:
    if val is None:
        return default
    return float(val)


def _opt_int(val: Any, default: int) -> int:
    if val is None:
        return default
    return int(val)


def _pick_seed(raw_seed: Any, temperature: float) -> int:
    if raw_seed is not None:
        try:
            s = int(raw_seed)
            return s if s != 0 else 42
        except (TypeError, ValueError):
            pass
    if temperature > 0.0:
        return (int.from_bytes(os.urandom(8), "little") & ((1 << 63) - 1)) or 1
    return 42


def _default_temperature() -> float:
    raw = os.environ.get("PICO_DEFAULT_TEMP")
    if raw is not None and raw.strip() != "":
        try:
            return float(raw)
        except ValueError:
            pass
    return 1.0  # Official Qwen4 generation_config.json default (avoids greedy thinking loops)


def build_ipc_frames(
    req_id: str,
    prompt_ids: list[int],
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    stop_ids: list[int],
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    images: list[ProcessedImage] | None = None,
    use_ascii: bool = False,
) -> list[bytes]:
    """Build IPC byte frames matching pico-qwen4 REQ / BREQ / VREQ wire formats exactly."""
    if images:
        hdr = (
            f"VREQ {req_id} {max_tokens} {temperature:.6f} {top_p:.6f} {top_k} {seed} "
            f"{presence_penalty:.6f} {frequency_penalty:.6f} {repetition_penalty:.6f} "
            f"{len(stop_ids)} {len(prompt_ids)} {len(images)}\n"
        ).encode("ascii")
        arr = array.array("i", stop_ids)
        arr.extend(prompt_ids)
        if sys.byteorder != "little":
            arr.byteswap()
        frames: list[bytes] = [hdr, arr.tobytes()]
        for img in images:
            frames.append(
                struct.pack("<iiiiQ", img.token_offset, img.grid_t, img.grid_h, img.grid_w, img.content_hash)
            )
            frames.append(img.patches_bf16)
        return frames

    if use_ascii and presence_penalty == 0.0 and frequency_penalty == 0.0 and repetition_penalty == 1.0:
        stop_csv = ",".join(str(x) for x in stop_ids) if stop_ids else "-"
        prompt_csv = ",".join(map(str, prompt_ids))
        return [
            f"REQ {req_id} {max_tokens} {temperature:.6f} {top_p:.6f} {top_k} {seed} {stop_csv} {prompt_csv}\n".encode("ascii")
        ]

    hdr = (
        f"BREQ {req_id} {max_tokens} {temperature:.6f} {top_p:.6f} {top_k} {seed} "
        f"{presence_penalty:.6f} {frequency_penalty:.6f} {repetition_penalty:.6f} "
        f"{len(stop_ids)} {len(prompt_ids)}\n"
    ).encode("ascii")
    arr = array.array("i", stop_ids)
    arr.extend(prompt_ids)
    if sys.byteorder != "little":
        arr.byteswap()
    return [hdr, arr.tobytes()]


class PicoEngineClient:
    """Async client to pico-qwen4 Unix domain socket (true multi-slot continuous batching + instant cancel)."""

    def __init__(self, sock_path: str):
        self.sock_path = sock_path
        self._last_alive_ts: float = 0.0
        self._active_reqs: int = 0

    async def ping(self, timeout: float = 5.0) -> bool:
        now = time.monotonic()
        if os.path.exists(self.sock_path) and (
            (now - self._last_alive_ts) < 5.0
            or (self._active_reqs > 0 and (now - self._last_alive_ts) < 30.0)
        ):
            return True
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(self.sock_path), timeout=timeout)
            writer.write(b"PING\n")
            await asyncio.wait_for(writer.drain(), timeout=timeout)
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            writer.close()
            await writer.wait_closed()
            ok = line.strip() == b"PONG"
            if ok:
                self._last_alive_ts = time.monotonic()
            return ok
        except Exception:
            return False

    async def stream_generate(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        stop_ids: list[int],
        cancel_event: asyncio.Event | None = None,
        keepalive_sec: float = 4.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        images: list[ProcessedImage] | None = None,
    ):
        req_id = uuid.uuid4().hex[:12]
        use_ascii = os.environ.get("PICO_IPC_ASCII", "0") == "1"

        frames = await asyncio.to_thread(
            build_ipc_frames,
            req_id,
            prompt_ids,
            max_tokens,
            temperature,
            top_p,
            top_k,
            seed,
            stop_ids,
            presence_penalty,
            frequency_penalty,
            repetition_penalty,
            images,
            use_ascii,
        )
        if cancel_event is not None and cancel_event.is_set():
            return

        # Open dedicated Unix socket per request for true multi-slot batched scheduling in pico-qwen4!
        reader, writer = await asyncio.open_unix_connection(self.sock_path, limit=64 * 1024 * 1024)
        self._last_alive_ts = time.monotonic()
        self._active_reqs += 1
        cancel_task: asyncio.Task | None = None
        read_task: asyncio.Task | None = None
        try:
            for chunk in frames:
                writer.write(chunk)
            await writer.drain()
            if cancel_event is not None:
                cancel_task = asyncio.create_task(cancel_event.wait())

            while True:
                if cancel_event is not None and cancel_event.is_set():
                    break
                if read_task is None:
                    read_task = asyncio.create_task(reader.readline())
                wait_set = {read_task}
                if cancel_task is not None:
                    wait_set.add(cancel_task)
                done, _ = await asyncio.wait(
                    wait_set,
                    timeout=keepalive_sec if keepalive_sec > 0 else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    yield ("keepalive", None)
                    continue
                if cancel_task is not None and cancel_task in done:
                    break
                raw = read_task.result()
                read_task = None
                if not raw:
                    break
                self._last_alive_ts = time.monotonic()
                line = raw.decode("ascii", errors="replace").strip()
                if line.startswith("TOK "):
                    parts = line.split()
                    yield ("tok", int(parts[2]))
                elif line.startswith("END "):
                    parts = line.split()
                    yield (
                        "end",
                        {
                            "req_id": req_id,
                            "prompt_tokens": int(parts[2]),
                            "completion_tokens": int(parts[3]),
                            "verify_steps": int(parts[4]),
                            "prefill_ms": float(parts[5]),
                            "decode_ms": float(parts[6]),
                            "finish_reason": parts[7] if len(parts) > 7 else "stop",
                            "cached_tokens": int(parts[8]) if len(parts) > 8 else 0,
                        },
                    )
                    break
                elif line.startswith("ERR "):
                    if "context_length_exceeded" in line:
                        raise ContextLengthError(line)
                    if "vision_disabled" in line or "bad_image_payload" in line:
                        raise VisionInputError(line)
                    raise RuntimeError(line)
        finally:
            self._active_reqs = max(0, self._active_reqs - 1)
            if read_task is not None and not read_task.done():
                read_task.cancel()
                try:
                    await read_task
                except BaseException:
                    pass
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                try:
                    await cancel_task
                except BaseException:
                    pass
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


def _is_image_part(blk: Any) -> bool:
    return isinstance(blk, dict) and blk.get("type") in ("image", "image_url", "input_image")


def _to_openai_image_part(blk: dict[str, Any]) -> dict[str, Any]:
    """Normalize Anthropic `image` / Responses `input_image` / OpenAI `image_url` into OpenAI `image_url`."""
    bt = blk.get("type")
    if bt == "image_url":
        iu = blk.get("image_url")
        if isinstance(iu, dict):
            return {"type": "image_url", "image_url": dict(iu)}
        if isinstance(iu, str):
            out_iu: dict[str, Any] = {"url": iu}
            if blk.get("detail"):
                out_iu["detail"] = blk["detail"]
            return {"type": "image_url", "image_url": out_iu}
        return dict(blk)
    if bt == "input_image":
        url = blk.get("image_url") or blk.get("url") or ""
        if isinstance(url, dict):
            out_iu = dict(url)
        else:
            out_iu = {"url": str(url)}
        if blk.get("detail") and "detail" not in out_iu:
            out_iu["detail"] = blk["detail"]
        return {"type": "image_url", "image_url": out_iu}
    if bt == "image":
        src = blk.get("source")
        if isinstance(src, dict):
            stype = (src.get("type") or "").strip().lower()
            if stype == "base64":
                mt = src.get("media_type") or "image/png"
                data = src.get("data") or ""
                out_iu = {"url": f"data:{mt};base64,{data}"}
                if blk.get("detail"):
                    out_iu["detail"] = blk["detail"]
                return {"type": "image_url", "image_url": out_iu}
            if stype == "url":
                out_iu = {"url": src.get("url") or ""}
                if blk.get("detail"):
                    out_iu["detail"] = blk["detail"]
                return {"type": "image_url", "image_url": out_iu}
        val = blk.get("image") or blk.get("url") or blk.get("image_url") or ""
        out_iu = dict(val) if isinstance(val, dict) else {"url": str(val)}
        if blk.get("detail") and "detail" not in out_iu:
            out_iu["detail"] = blk["detail"]
        return {"type": "image_url", "image_url": out_iu}
    return dict(blk)


def normalize_multimodal_messages(
    messages: list[dict[str, Any]],
    tool_supports_images: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Fast scan & normalize multimodal OpenAI messages for Qwen4 encoding_qwen4.py.
    Returns (normalized_messages, ordered_image_specs).
    For pure-text conversations, returns (messages, []) with zero copies.
    """
    has_any_img = False
    for m in messages:
        c = m.get("content")
        if isinstance(c, list) and any(_is_image_part(p) for p in c):
            has_any_img = True
            break
    if not has_any_img:
        return messages, []

    norm_msgs: list[dict[str, Any]] = []
    image_specs: list[dict[str, Any]] = []
    for m in messages:
        c = m.get("content")
        if not (isinstance(c, list) and any(_is_image_part(p) for p in c)):
            norm_msgs.append(m)
            continue

        role = m.get("role", "user")
        norm_parts: list[dict[str, Any]] = []
        tool_text_parts: list[str] = []
        tool_img_parts: list[dict[str, Any]] = []
        for blk in c:
            if _is_image_part(blk):
                img_part = _to_openai_image_part(blk)
                image_specs.append(img_part)
                norm_parts.append(img_part)
                tool_img_parts.append(img_part)
            elif isinstance(blk, dict):
                if blk.get("type") in ("text", "input_text", "output_text") or "text" in blk:
                    txt = str(blk.get("text", ""))
                    norm_parts.append({"type": "text", "text": txt})
                    tool_text_parts.append(txt)
                else:
                    norm_parts.append(blk)
            elif isinstance(blk, str):
                norm_parts.append({"type": "text", "text": blk})
                tool_text_parts.append(blk)

        if role == "tool" and not tool_supports_images:
            # Fallback when encoding_qwen4.py only accepts string content on role="tool":
            # preserve tool text in tool_response and attach images in an adjacent user turn.
            tmsg = dict(m)
            tmsg["content"] = "\n".join(tool_text_parts)
            norm_msgs.append(tmsg)
            norm_msgs.append({"role": "user", "content": tool_img_parts})
        else:
            nm = dict(m)
            nm["content"] = norm_parts
            norm_msgs.append(nm)

    if len(image_specs) > MAX_IMAGES_PER_REQ:
        raise VisionInputError(f"too many images in request ({len(image_specs)} > max {MAX_IMAGES_PER_REQ})")
    return norm_msgs, image_specs


def expand_image_pad_tokens(
    base_ids: list[int],
    merged_counts: list[int],
) -> tuple[list[int], list[int]]:
    """
    Replace each single TOK_IMAGE_PAD (248056) emitted by encoding_qwen4.py with N_merged copies
    of TOK_IMAGE_PAD, returning (expanded_prompt_ids, per_image_token_offsets).
    """
    if not merged_counts:
        return base_ids, []
    expanded: list[int] = []
    offsets: list[int] = []
    img_idx = 0
    n_imgs = len(merged_counts)
    for tid in base_ids:
        if tid == TOK_IMAGE_PAD:
            if img_idx >= n_imgs:
                raise VisionInputError(
                    f"prompt contains more <|image_pad|> tokens than image inputs (expected {n_imgs})"
                )
            cnt = merged_counts[img_idx]
            offsets.append(len(expanded))
            expanded.extend([TOK_IMAGE_PAD] * cnt)
            img_idx += 1
        else:
            expanded.append(tid)
    if img_idx != n_imgs:
        raise VisionInputError(
            f"image placeholder mismatch: rendered {img_idx} <|image_pad|> tokens for {n_imgs} images"
        )
    return expanded, offsets


# ============================================================================
# Anthropic <-> OpenAI Message & Tool Translation
# ============================================================================
def anthropic_to_openai_messages(body: dict[str, Any]) -> tuple[list[dict], list[dict] | None]:
    msgs: list[dict] = []
    sys_val = body.get("system")
    if isinstance(sys_val, str) and sys_val:
        msgs.append({"role": "system", "content": sys_val})
    elif isinstance(sys_val, list):
        sys_txt = "\n".join(b.get("text", "") for b in sys_val if isinstance(b, dict) and b.get("type") == "text")
        if sys_txt:
            msgs.append({"role": "system", "content": sys_txt})

    for m in body.get("messages") or []:
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            msgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            msgs.append({"role": role, "content": str(content or "")})
            continue

        if role == "assistant":
            texts, thinks, tcalls = [], [], []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                bt = blk.get("type")
                if bt == "text":
                    texts.append(blk.get("text", ""))
                elif bt == "thinking":
                    thinks.append(blk.get("thinking", ""))
                elif bt == "tool_use":
                    tcalls.append(
                        {
                            "id": blk.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                            "type": "function",
                            "function": {
                                "name": blk.get("name", ""),
                                "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                            },
                        }
                    )
            entry: dict[str, Any] = {"role": "assistant", "content": "".join(texts)}
            if thinks:
                entry["reasoning_content"] = "\n".join(thinks)
            if tcalls:
                entry["tool_calls"] = tcalls
            msgs.append(entry)
        else:
            # user message may contain text, image, and/or tool_result blocks (which may also contain images!)
            user_parts: list[dict[str, Any]] = []
            user_has_img = False
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                bt = blk.get("type")
                if bt == "tool_result":
                    rc = blk.get("content", "")
                    if isinstance(rc, list):
                        rc_has_img = any(_is_image_part(x) for x in rc)
                        if rc_has_img:
                            rc_parts: list[dict[str, Any]] = []
                            for x in rc:
                                if _is_image_part(x):
                                    rc_parts.append(_to_openai_image_part(x))
                                elif isinstance(x, dict) and x.get("type") == "text":
                                    rc_parts.append({"type": "text", "text": x.get("text", "")})
                            msgs.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": blk.get("tool_use_id", ""),
                                    "content": rc_parts,
                                }
                            )
                        else:
                            rc_str = "\n".join(x.get("text", "") for x in rc if isinstance(x, dict) and x.get("type") == "text")
                            msgs.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": blk.get("tool_use_id", ""),
                                    "content": rc_str,
                                }
                            )
                    else:
                        msgs.append(
                            {
                                "role": "tool",
                                "tool_call_id": blk.get("tool_use_id", ""),
                                "content": str(rc),
                            }
                        )
                elif bt == "text":
                    user_parts.append({"type": "text", "text": blk.get("text", "")})
                elif _is_image_part(blk):
                    user_parts.append(_to_openai_image_part(blk))
                    user_has_img = True
            if user_parts:
                if user_has_img:
                    msgs.append({"role": "user", "content": user_parts})
                else:
                    msgs.append({"role": "user", "content": "".join(p["text"] for p in user_parts)})

    tools_out = None
    if body.get("tools"):
        tools_out = []
        for t in body["tools"]:
            tools_out.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )
    return msgs, tools_out


def responses_input_to_openai_messages(body: dict[str, Any]) -> tuple[list[dict], list[dict] | None]:
    """Convert OpenAI Responses API (/v1/responses & /v1/responses/input_tokens) body to OpenAI chat messages + tools."""
    msgs: list[dict] = []
    instr = body.get("instructions")
    if isinstance(instr, str) and instr:
        msgs.append({"role": "system", "content": instr})

    inp = body.get("input")
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if isinstance(item, str):
                msgs.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            it = item.get("type")
            if it == "function_call":
                msgs.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": item.get("name", ""),
                            "arguments": item.get("arguments") if isinstance(item.get("arguments"), str) else json.dumps(item.get("arguments") or {}, ensure_ascii=False),
                        },
                    }],
                })
            elif it == "function_call_output":
                out_v = item.get("output", "")
                if isinstance(out_v, list) and any(_is_image_part(x) for x in out_v):
                    out_parts: list[dict[str, Any]] = []
                    for x in out_v:
                        if _is_image_part(x):
                            out_parts.append(_to_openai_image_part(x))
                        elif isinstance(x, dict) and "text" in x:
                            out_parts.append({"type": "text", "text": str(x["text"])})
                        elif isinstance(x, str):
                            out_parts.append({"type": "text", "text": x})
                    msgs.append({
                        "role": "tool",
                        "tool_call_id": item.get("call_id", ""),
                        "content": out_parts,
                    })
                else:
                    if not isinstance(out_v, str):
                        out_v = json.dumps(out_v, ensure_ascii=False)
                    msgs.append({
                        "role": "tool",
                        "tool_call_id": item.get("call_id", ""),
                        "content": out_v,
                    })
            else:
                role = item.get("role", "user")
                if role == "developer":
                    role = "system"
                c = item.get("content", "")
                if isinstance(c, list):
                    has_img = any(_is_image_part(blk) for blk in c)
                    if has_img:
                        mm_parts: list[dict[str, Any]] = []
                        for blk in c:
                            if _is_image_part(blk):
                                mm_parts.append(_to_openai_image_part(blk))
                            elif isinstance(blk, dict):
                                if "text" in blk:
                                    mm_parts.append({"type": "text", "text": str(blk["text"])})
                                elif "content" in blk and isinstance(blk["content"], str):
                                    mm_parts.append({"type": "text", "text": blk["content"]})
                            elif isinstance(blk, str):
                                mm_parts.append({"type": "text", "text": blk})
                        msgs.append({"role": role, "content": mm_parts})
                    else:
                        parts = []
                        for blk in c:
                            if isinstance(blk, dict):
                                if "text" in blk:
                                    parts.append(str(blk["text"]))
                                elif "content" in blk and isinstance(blk["content"], str):
                                    parts.append(blk["content"])
                            elif isinstance(blk, str):
                                parts.append(blk)
                        msgs.append({"role": role, "content": "".join(parts)})
                else:
                    if not isinstance(c, str):
                        c = str(c)
                    msgs.append({"role": role, "content": c})

    tools_out = None
    if body.get("tools"):
        tools_out = []
        for t in body["tools"]:
            if not isinstance(t, dict):
                continue
            if t.get("type") == "function" and "function" in t:
                tools_out.append(t)
            elif "name" in t:
                tools_out.append({
                    "type": "function",
                    "function": {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                    },
                })
    return msgs, tools_out


# ============================================================================
# Minimal Async HTTP/1.1 Server (Zero external web-framework deps!)
# ============================================================================
class PicoHttpServer:
    def __init__(
        self,
        model_dir: str,
        alias: str,
        sock_path: str,
        max_context: int = 262144,
        max_slots: int | None = None,
    ):
        self.alias = alias
        self.max_context = max_context
        if max_slots is None:
            try:
                max_slots = int(os.environ.get("PICO_MAX_SLOTS", "0") or 0)
            except ValueError:
                max_slots = 0
        self.max_slots = max(0, int(max_slots))
        self.tok = LightweightQwen4Tokenizer(model_dir)
        self.enc_mod = load_encoding_qwen4(model_dir)
        self.engine = PicoEngineClient(sock_path)
        self.metrics = MetricsCollector(
            model=alias,
            max_context=max_context,
            max_slots=self.max_slots,
        )
        self._tool_supports_images = self._probe_tool_image_support()

    def _probe_tool_image_support(self) -> bool:
        try:
            enc = self.enc_mod.Qwen4ChatEncoder(self.tok)
            probe_msgs = [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "snap", "arguments": "{}"}}],
                },
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "content": [
                        {"type": "text", "text": "ok"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    ],
                },
            ]
            ids = enc.render_tokens(probe_msgs, None, add_generation_prompt=True)
            return TOK_IMAGE_PAD in ids
        except Exception:
            return False

    @staticmethod
    async def _watch_client_eof(reader: asyncio.StreamReader, cancel_event: asyncio.Event):
        try:
            while not cancel_event.is_set():
                chunk = await reader.read(1)
                if not chunk:
                    cancel_event.set()
                    return
        except Exception:
            cancel_event.set()

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        cancel_event = asyncio.Event()
        disc_task: asyncio.Task | None = None
        sse_started = False
        path = ""
        tracker: RequestMetricsTracker | None = None
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=30.0)
            if not req_line:
                return
            parts = req_line.decode("latin1").strip().split()
            if len(parts) < 2:
                return
            method, path = parts[0], parts[1].split("?")[0]

            headers: dict[str, str] = {}
            while True:
                hl = await reader.readline()
                if not hl or hl in (b"\r\n", b"\n"):
                    break
                if b":" in hl:
                    k, v = hl.decode("latin1").split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            clen = int(headers.get("content-length", "0"))
            if "chunked" in headers.get("transfer-encoding", "").lower():
                chunks_buf = bytearray()
                while True:
                    sz_line = await reader.readline()
                    if not sz_line:
                        break
                    sz = int(sz_line.strip().split(b";", 1)[0], 16)
                    if sz == 0:
                        await reader.readline()
                        break
                    chunks_buf.extend(await reader.readexactly(sz))
                    await reader.readexactly(2)
                body_bytes = bytes(chunks_buf)
            else:
                body_bytes = await reader.readexactly(clen) if clen > 0 else b""

            if method == "GET" and path == "/health":
                ok = await self.engine.ping()
                await self.send_json(writer, 200 if ok else 503, {"status": "ok" if ok else "unavailable", "model": self.alias})
            elif method in ("GET", "HEAD") and path == "/metrics":
                ok = await self.engine.ping(timeout=0.5)
                payload = self.metrics.render_prometheus(engine_up=ok)
                await self.send_text(
                    writer,
                    200,
                    payload,
                    content_type=PROMETHEUS_CONTENT_TYPE,
                    head_only=(method == "HEAD"),
                )
            elif method == "GET" and path == "/v1/models":
                await self.send_json(
                    writer,
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": self.alias,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "pico-thor-qwen4",
                            }
                        ],
                    },
                )
            elif method == "POST" and path == "/v1/chat/completions":
                tracker = self.metrics.begin_request(path, stream=False)
                disc_task = asyncio.create_task(self._watch_client_eof(reader, cancel_event))
                body = await asyncio.to_thread(lambda: json.loads(body_bytes.decode("utf-8")))
                if isinstance(body, dict):
                    tracker.set_stream(bool(body.get("stream", False)))
                sse_started = await self.handle_openai_chat(writer, body, cancel_event, tracker=tracker)
            elif method == "POST" and path == "/v1/messages":
                tracker = self.metrics.begin_request(path, stream=False)
                disc_task = asyncio.create_task(self._watch_client_eof(reader, cancel_event))
                body = await asyncio.to_thread(lambda: json.loads(body_bytes.decode("utf-8")))
                if isinstance(body, dict):
                    tracker.set_stream(bool(body.get("stream", False)))
                sse_started = await self.handle_anthropic_messages(writer, body, cancel_event, tracker=tracker)
            elif method == "POST" and path == "/v1/messages/count_tokens":
                body = await asyncio.to_thread(lambda: json.loads(body_bytes.decode("utf-8")))
                messages, tools = anthropic_to_openai_messages(body)
                n_toks = await asyncio.to_thread(self.count_prompt_tokens, messages, tools, body)
                self.metrics.record_token_count_request(path)
                await self.send_json(writer, 200, {"input_tokens": n_toks})
            elif method == "POST" and path == "/v1/responses":
                tracker = self.metrics.begin_request(path, stream=False)
                disc_task = asyncio.create_task(self._watch_client_eof(reader, cancel_event))
                body = await asyncio.to_thread(lambda: json.loads(body_bytes.decode("utf-8")))
                if isinstance(body, dict):
                    tracker.set_stream(bool(body.get("stream", False)))
                sse_started = await self.handle_openai_responses(writer, body, cancel_event, tracker=tracker)
            elif method == "POST" and path == "/v1/responses/input_tokens":
                body = await asyncio.to_thread(lambda: json.loads(body_bytes.decode("utf-8")))
                messages, tools = responses_input_to_openai_messages(body)
                n_toks = await asyncio.to_thread(self.count_prompt_tokens, messages, tools, body)
                self.metrics.record_token_count_request(path)
                await self.send_json(writer, 200, {"object": "response.input_tokens", "input_tokens": n_toks})
            else:
                await self.send_json(writer, 404, {"error": f"not found: {method} {path}"})
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            cancel_event.set()
            if tracker is not None:
                tracker.record_cancelled()
        except ContextLengthError as e:
            if tracker is not None:
                tracker.record_error("context_length_exceeded")
            elif path:
                self.metrics.record_non_inference_error(path, "context_length_exceeded")
            if not sse_started:
                try:
                    await self.send_json(
                        writer,
                        400,
                        {"error": {"message": str(e), "type": "invalid_request_error", "code": "context_length_exceeded"}},
                    )
                except Exception:
                    pass
        except VisionInputError as e:
            if tracker is not None:
                tracker.record_error("invalid_image")
            elif path:
                self.metrics.record_non_inference_error(path, "invalid_image")
            if not sse_started:
                try:
                    await self.send_json(
                        writer,
                        400,
                        {"error": {"message": str(e), "type": "invalid_request_error", "code": "invalid_image"}},
                    )
                except Exception:
                    pass
        except Exception as e:
            if isinstance(e, (json.JSONDecodeError, UnicodeDecodeError)):
                etype = "invalid_json"
            elif isinstance(e, RuntimeError) and str(e).startswith("ERR "):
                etype = "engine_error"
            else:
                etype = "server_error"
            if tracker is not None:
                tracker.record_error(etype)
            elif path in ("/v1/messages/count_tokens", "/v1/responses/input_tokens"):
                self.metrics.record_non_inference_error(path, etype)
            print(f"[pico-qwen4-http] ERROR: {type(e).__name__}: {e}", flush=True)
            if not sse_started:
                try:
                    await self.send_json(writer, 500, {"error": {"message": str(e), "type": "server_error"}})
                except Exception:
                    pass
        finally:
            cancel_event.set()
            if tracker is not None:
                tracker.close()
            if disc_task is not None and not disc_task.done():
                disc_task.cancel()
                try:
                    await disc_task
                except BaseException:
                    pass
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def send_json(self, writer: asyncio.StreamWriter, status: int, obj: Any):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 500: "Internal Server Error", 503: "Service Unavailable"}.get(status, "OK")
        hdr = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(data)}\r\n"
            f"Connection: close\r\n\r\n"
        )
        writer.write(hdr.encode("latin1") + data)
        await writer.drain()

    async def send_text(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        text: str,
        content_type: str = "text/plain; charset=utf-8",
        head_only: bool = False,
    ):
        data = text.encode("utf-8")
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 500: "Internal Server Error", 503: "Service Unavailable"}.get(status, "OK")
        hdr = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Cache-Control: no-cache\r\n"
            f"Content-Length: {len(data)}\r\n"
            f"Connection: close\r\n\r\n"
        )
        writer.write(hdr.encode("latin1") + (b"" if head_only else data))
        await writer.drain()

    async def start_sse(self, writer: asyncio.StreamWriter):
        hdr = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n\r\n"
        )
        writer.write(hdr.encode("latin1"))
        await writer.drain()

    @staticmethod
    def _normalize_effort(raw: Any) -> str | None:
        if raw is None:
            return None
        s = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
        if not s:
            return None
        alias = {
            "off": "off", "none": "off", "disabled": "off", "false": "off", "0": "off",
            "low": "low", "minimal": "low", "min": "low",
            "high": "high", "medium": "high", "med": "high", "default": "high", "auto": "high",
            "xhigh": "xhigh", "x_high": "xhigh", "extra_high": "xhigh", "very_high": "xhigh", "max": "xhigh",
        }
        return alias.get(s)

    @staticmethod
    def _apply_response_format(messages: list[dict], fmt: Any) -> list[dict]:
        if not isinstance(fmt, dict):
            return messages
        ftype = str(fmt.get("type") or "").strip().lower()
        if ftype == "json_object":
            hint = "Respond strictly with a single valid JSON object and no surrounding markdown fences or extra commentary."
        elif ftype == "json_schema":
            js = fmt.get("json_schema") if isinstance(fmt.get("json_schema"), dict) else fmt
            schema = js.get("schema") if isinstance(js, dict) else None
            schema_txt = json.dumps(schema, ensure_ascii=False) if isinstance(schema, dict) else "{}"
            hint = (
                "Respond strictly with a single valid JSON value matching this JSON Schema "
                f"(no markdown fences or extra text): {schema_txt}"
            )
        else:
            return messages
        out = [dict(m) for m in messages]
        if out and out[0].get("role") == "system" and isinstance(out[0].get("content"), str):
            out[0]["content"] = (out[0]["content"] + "\n\n" + hint) if out[0]["content"] else hint
        else:
            out.insert(0, {"role": "system", "content": hint})
        return out

    def render_prompt(self, messages: list[dict], tools: list[dict] | None, body: dict[str, Any]) -> list[int]:
        enable_thinking = body.get("enable_thinking")
        chat_kw = body.get("chat_template_kwargs") or {}
        if enable_thinking is None and "enable_thinking" in chat_kw:
            enable_thinking = chat_kw["enable_thinking"]

        reasoning_obj = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
        out_cfg = body.get("output_config") if isinstance(body.get("output_config"), dict) else {}
        thinking_obj = body.get("thinking") if isinstance(body.get("thinking"), dict) else {}

        raw_effort = (
            body.get("reasoning_effort")
            or reasoning_obj.get("effort")
            or chat_kw.get("reasoning_effort")
            or out_cfg.get("effort")
            or thinking_obj.get("effort")
        )
        eff = self._normalize_effort(raw_effort)

        if thinking_obj:
            tt = str(thinking_obj.get("type") or "").strip().lower()
            if tt == "disabled":
                eff = "off"
            elif tt in ("enabled", "adaptive"):
                if eff is None:
                    bt = thinking_obj.get("budget_tokens")
                    if isinstance(bt, (int, float)):
                        if bt <= 0:
                            eff = "off"
                        elif bt <= 4096:
                            eff = "low"
                        elif bt <= 16384:
                            eff = "high"
                        else:
                            eff = "xhigh"
                    else:
                        enable_thinking = True

        if eff is None and enable_thinking is None:
            eff = self._normalize_effort(os.environ.get("PICO_DEFAULT_EFFORT"))

        if eff == "off":
            enable_thinking = False
            reasoning_effort = "off"
        elif eff in ("low", "high", "xhigh"):
            enable_thinking = True
            reasoning_effort = eff
        elif enable_thinking is False:
            reasoning_effort = "off"
        elif enable_thinking is True:
            reasoning_effort = "high"
        else:
            reasoning_effort = None

        enc = self.enc_mod.Qwen4ChatEncoder(self.tok)
        return enc.render_tokens(
            messages,
            tools,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )

    def render_prompt_multimodal_timed(
        self, messages: list[dict], tools: list[dict] | None, body: dict[str, Any]
    ) -> tuple[list[int], list[ProcessedImage], float]:
        norm_msgs, image_specs = normalize_multimodal_messages(messages, self._tool_supports_images)
        base_ids = self.render_prompt(norm_msgs, tools, body)
        if not image_specs:
            return base_ids, [], 0.0
        t_vp = time.perf_counter()
        processed = [preprocess_image_spec(spec) for spec in image_specs]
        vision_prep_sec = max(0.0, time.perf_counter() - t_vp)
        expanded_ids, offsets = expand_image_pad_tokens(base_ids, [p.num_merged_tokens for p in processed])
        for p, off in zip(processed, offsets):
            p.token_offset = off
        return expanded_ids, processed, vision_prep_sec

    def render_prompt_multimodal(
        self, messages: list[dict], tools: list[dict] | None, body: dict[str, Any]
    ) -> tuple[list[int], list[ProcessedImage]]:
        expanded_ids, processed, _ = self.render_prompt_multimodal_timed(messages, tools, body)
        return expanded_ids, processed

    def count_prompt_tokens(self, messages: list[dict], tools: list[dict] | None, body: dict[str, Any]) -> int:
        norm_msgs, image_specs = normalize_multimodal_messages(messages, self._tool_supports_images)
        base_ids = self.render_prompt(norm_msgs, tools, body)
        if not image_specs:
            return len(base_ids)
        counts = [estimate_image_tokens(spec) for spec in image_specs]
        expanded_ids, _ = expand_image_pad_tokens(base_ids, counts)
        return len(expanded_ids)

    def _validate_prompt_len(self, prompt_ids: list[int]):
        max_prompt = self.max_context - 8
        if not prompt_ids:
            raise ContextLengthError("empty prompt")
        if len(prompt_ids) >= max_prompt:
            raise ContextLengthError(
                f"prompt length ({len(prompt_ids)} tokens) exceeds max_context limit ({max_prompt} tokens)"
            )

    async def _send_sse_keepalive(self, writer: asyncio.StreamWriter):
        writer.write(b": keepalive\n\n")
        await writer.drain()

    async def handle_openai_chat(
        self,
        writer: asyncio.StreamWriter,
        body: dict[str, Any],
        cancel_event: asyncio.Event,
        tracker: RequestMetricsTracker | None = None,
    ) -> bool:
        t0 = time.perf_counter()
        messages = self._apply_response_format(body.get("messages") or [], body.get("response_format"))
        tools = body.get("tools")
        prompt_ids, images, vision_prep_sec = await asyncio.to_thread(
            self.render_prompt_multimodal_timed, messages, tools, body
        )
        if images and tracker is not None:
            tracker.record_vision_preprocess(
                len(images), sum(p.num_merged_tokens for p in images), vision_prep_sec
            )
        self._validate_prompt_len(prompt_ids)
        img_tag = f" imgs={len(images)}" if images else ""

        raw_max = body.get("max_completion_tokens")
        if raw_max is None:
            raw_max = body.get("max_tokens")
        max_tokens = max(1, _opt_int(raw_max, 4096))
        temperature = max(0.0, _opt_float(body.get("temperature"), _default_temperature()))
        top_p = _opt_float(body.get("top_p"), 0.95)
        top_k = _opt_int(body.get("top_k"), 20)
        presence_penalty = _opt_float(body.get("presence_penalty"), 0.0)
        frequency_penalty = _opt_float(body.get("frequency_penalty"), 0.0)
        repetition_penalty = _opt_float(body.get("repetition_penalty"), 1.0)
        seed = _pick_seed(body.get("seed"), temperature)
        stream = bool(body.get("stream", False))
        model_name = body.get("model") or self.alias
        cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        starts_in_think = bool(prompt_ids and prompt_ids[-1] == TOK_THINK_O)

        if stream:
            await self.start_sse(writer)
            in_think = starts_in_think
            in_tool = False
            tool_ids: list[int] = []
            tool_call_index = 0
            had_tool_calls = False
            dec = IncrementalUTF8Decoder(self.tok)
            end_stats: dict[str, Any] = {}

            if tracker is not None:
                tracker.on_engine_start()
            try:
                async for ev, payload in self.engine.stream_generate(
                    prompt_ids, max_tokens, temperature, top_p, top_k, seed, [TOK_IM_END, TOK_ENDOFTEXT],
                    cancel_event=cancel_event, keepalive_sec=4.0,
                    presence_penalty=presence_penalty, frequency_penalty=frequency_penalty,
                    repetition_penalty=repetition_penalty, images=images or None,
                ):
                    if ev == "keepalive":
                        await self._send_sse_keepalive(writer)
                        continue
                    if ev == "tok":
                        if tracker is not None:
                            tracker.on_token()
                        tid = payload
                        if tid == TOK_THINK_O:
                            in_think = True
                            continue
                        if tid == TOK_THINK_C:
                            s = dec.flush()
                            if s:
                                await self._sse_openai_delta(writer, cid, created, model_name, {"reasoning_content": s})
                            in_think = False
                            continue
                        if tid == TOK_TOOL_O:
                            s = dec.flush()
                            if s:
                                key = "reasoning_content" if in_think else "content"
                                await self._sse_openai_delta(writer, cid, created, model_name, {key: s})
                            in_think = False
                            in_tool = True
                            tool_ids = [TOK_TOOL_O]
                            continue
                        if in_tool:
                            tool_ids.append(tid)
                            if tid == TOK_TOOL_C:
                                in_tool = False
                                emitted = await self._emit_openai_tool_calls_sse(
                                    writer, cid, created, model_name, tool_ids, tool_call_index
                                )
                                if emitted > 0:
                                    tool_call_index += emitted
                                    had_tool_calls = True
                                else:
                                    raw_txt = self.tok.decode(tool_ids)
                                    if raw_txt:
                                        await self._sse_openai_delta(writer, cid, created, model_name, {"content": raw_txt})
                                tool_ids = []
                            continue
                        piece = dec.push(tid)
                        if piece:
                            key = "reasoning_content" if in_think else "content"
                            await self._sse_openai_delta(writer, cid, created, model_name, {key: piece})
                    elif ev == "end":
                        end_stats = payload
            finally:
                if tracker is not None:
                    tracker.on_engine_finish()

            if cancel_event.is_set() and not end_stats:
                if tracker is not None:
                    tracker.record_cancelled()
                print(
                    f"[req] path=/v1/chat/completions stream=1 prompt={len(prompt_ids)} CANCELLED after {time.perf_counter()-t0:.2f}s",
                    flush=True,
                )
                return True

            if in_tool and tool_ids:
                raw_txt = self.tok.decode(tool_ids)
                if raw_txt:
                    await self._sse_openai_delta(writer, cid, created, model_name, {"content": raw_txt})

            tail = dec.flush()
            if tail:
                key = "reasoning_content" if in_think else "content"
                await self._sse_openai_delta(writer, cid, created, model_name, {key: tail})

            fin = end_stats.get("finish_reason", "stop")
            if had_tool_calls and fin == "stop":
                fin = "tool_calls"
            p_toks = end_stats.get("prompt_tokens", len(prompt_ids))
            c_toks = end_stats.get("completion_tokens", 0)
            cached_toks = end_stats.get("cached_tokens", 0)
            final_chunk: dict[str, Any] = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": fin}],
                "usage": {
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "total_tokens": p_toks + c_toks,
                    "prompt_tokens_details": {"cached_tokens": cached_toks},
                },
            }
            writer.write(f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            await writer.drain()
            if tracker is not None:
                if end_stats:
                    tracker.record_complete(end_stats, prompt_len=len(prompt_ids), finish_reason=fin)
                else:
                    tracker.record_error("engine_error")
            print(
                f"[req] path=/v1/chat/completions stream=1 prompt={p_toks} cached={cached_toks}{img_tag} comp={c_toks} "
                f"pf={end_stats.get('prefill_ms', 0):.0f}ms dec={end_stats.get('decode_ms', 0):.0f}ms fin={fin} wall={time.perf_counter()-t0:.2f}s",
                flush=True,
            )
            return True

        # Non-streaming OpenAI response
        gen_ids: list[int] = []
        end_stats = {}
        if tracker is not None:
            tracker.on_engine_start()
        try:
            async for ev, payload in self.engine.stream_generate(
                prompt_ids, max_tokens, temperature, top_p, top_k, seed, [TOK_IM_END, TOK_ENDOFTEXT],
                cancel_event=cancel_event, keepalive_sec=0.0,
                presence_penalty=presence_penalty, frequency_penalty=frequency_penalty,
                repetition_penalty=repetition_penalty, images=images or None,
            ):
                if ev == "tok":
                    if tracker is not None:
                        tracker.on_token()
                    gen_ids.append(payload)
                elif ev == "end":
                    end_stats = payload
        finally:
            if tracker is not None:
                tracker.on_engine_finish()

        if cancel_event.is_set() and not end_stats:
            if tracker is not None:
                tracker.record_cancelled()
            print(
                f"[req] path=/v1/chat/completions stream=0 prompt={len(prompt_ids)} CANCELLED after {time.perf_counter()-t0:.2f}s",
                flush=True,
            )
            return False

        parsed = self._safe_parse_assistant(([TOK_THINK_O] + gen_ids) if starts_in_think else gen_ids)
        msg: dict[str, Any] = {"role": "assistant", "content": parsed.get("content") or ""}
        if parsed.get("reasoning_content"):
            msg["reasoning_content"] = parsed["reasoning_content"]
        finish_reason = end_stats.get("finish_reason", "stop")
        if parsed.get("tool_calls"):
            msg["tool_calls"] = [
                {
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                    },
                }
                for tc in parsed["tool_calls"]
            ]
            if finish_reason == "stop":
                finish_reason = "tool_calls"

        p_toks = end_stats.get("prompt_tokens", len(prompt_ids))
        c_toks = end_stats.get("completion_tokens", len(gen_ids))
        cached_toks = end_stats.get("cached_tokens", 0)
        resp = {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "total_tokens": p_toks + c_toks,
                "prompt_tokens_details": {"cached_tokens": cached_toks},
            },
        }
        await self.send_json(writer, 200, resp)
        if tracker is not None:
            if end_stats:
                tracker.record_complete(end_stats, prompt_len=len(prompt_ids), finish_reason=finish_reason)
            else:
                tracker.record_error("engine_error")
        print(
            f"[req] path=/v1/chat/completions stream=0 prompt={p_toks} cached={cached_toks}{img_tag} comp={c_toks} "
            f"pf={end_stats.get('prefill_ms', 0):.0f}ms dec={end_stats.get('decode_ms', 0):.0f}ms fin={finish_reason} wall={time.perf_counter()-t0:.2f}s",
            flush=True,
        )
        return False

    async def _sse_openai_delta(self, writer, cid, created, model, delta):
        chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        writer.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
        await writer.drain()

    async def _emit_openai_tool_calls_sse(
        self, writer, cid, created, model, tool_ids: list[int], start_idx: int = 0
    ) -> int:
        parsed = self._safe_parse_assistant(tool_ids)
        tcs = parsed.get("tool_calls") or []
        for off, tc in enumerate(tcs):
            delta = {
                "tool_calls": [
                    {
                        "index": start_idx + off,
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                        },
                    }
                ]
            }
            await self._sse_openai_delta(writer, cid, created, model, delta)
        return len(tcs)

    def _safe_parse_assistant(self, gen_ids: list[int]) -> dict[str, Any]:
        try:
            return self.enc_mod.parse_assistant_response_ids(gen_ids, self.tok)
        except Exception:
            # Resilient fallback for slightly relaxed whitespace inside <tool_call> blocks
            if TOK_TOOL_O in gen_ids and TOK_TOOL_C in gen_ids:
                txt = self.tok.decode(gen_ids)
                tcalls = []
                for m in re.finditer(r"<function=([^>\r\n]+)>\s*(.*?)\s*</function>", txt, re.DOTALL):
                    fname = m.group(1).strip()
                    fbody = m.group(2)
                    args: dict[str, Any] = {}
                    for pm in re.finditer(r"<parameter=([^>\r\n]+)>\s*(.*?)\s*</parameter>", fbody, re.DOTALL):
                        k, v = pm.group(1).strip(), pm.group(2)
                        try:
                            args[k] = json.loads(v)
                        except Exception:
                            args[k] = v
                    tcalls.append({"name": fname, "arguments": args})
                if tcalls:
                    return {"reasoning_content": None, "content": None, "tool_calls": tcalls}
            if gen_ids and gen_ids[0] == TOK_THINK_O:
                if TOK_THINK_C in gen_ids:
                    ci = gen_ids.index(TOK_THINK_C)
                    return {
                        "reasoning_content": self.tok.decode(gen_ids[1:ci]),
                        "content": self.tok.decode(gen_ids[ci + 1 :]),
                        "tool_calls": [],
                    }
                return {"reasoning_content": self.tok.decode(gen_ids[1:]), "content": "", "tool_calls": []}
            text = self.tok.decode(gen_ids)
            return {"reasoning_content": None, "content": text, "tool_calls": []}

    async def handle_anthropic_messages(
        self,
        writer: asyncio.StreamWriter,
        body: dict[str, Any],
        cancel_event: asyncio.Event,
        tracker: RequestMetricsTracker | None = None,
    ) -> bool:
        t0 = time.perf_counter()
        messages, tools = anthropic_to_openai_messages(body)
        prompt_ids, images, vision_prep_sec = await asyncio.to_thread(
            self.render_prompt_multimodal_timed, messages, tools, body
        )
        if images and tracker is not None:
            tracker.record_vision_preprocess(
                len(images), sum(p.num_merged_tokens for p in images), vision_prep_sec
            )
        self._validate_prompt_len(prompt_ids)
        img_tag = f" imgs={len(images)}" if images else ""

        max_tokens = max(1, _opt_int(body.get("max_tokens"), 4096))
        temperature = max(0.0, _opt_float(body.get("temperature"), _default_temperature()))
        top_p = _opt_float(body.get("top_p"), 0.95)
        top_k = _opt_int(body.get("top_k"), 20)
        presence_penalty = _opt_float(body.get("presence_penalty"), 0.0)
        frequency_penalty = _opt_float(body.get("frequency_penalty"), 0.0)
        repetition_penalty = _opt_float(body.get("repetition_penalty"), 1.0)
        seed = _pick_seed(body.get("seed"), temperature)
        stream = bool(body.get("stream", False))
        model_name = body.get("model") or self.alias
        mid = f"msg_{uuid.uuid4().hex[:16]}"

        starts_in_think = bool(prompt_ids and prompt_ids[-1] == TOK_THINK_O)

        if not stream:
            gen_ids: list[int] = []
            end_stats: dict[str, Any] = {}
            if tracker is not None:
                tracker.on_engine_start()
            try:
                async for ev, payload in self.engine.stream_generate(
                    prompt_ids, max_tokens, temperature, top_p, top_k, seed, [TOK_IM_END, TOK_ENDOFTEXT],
                    cancel_event=cancel_event, keepalive_sec=0.0,
                    presence_penalty=presence_penalty, frequency_penalty=frequency_penalty,
                    repetition_penalty=repetition_penalty, images=images or None,
                ):
                    if ev == "tok":
                        if tracker is not None:
                            tracker.on_token()
                        gen_ids.append(payload)
                    elif ev == "end":
                        end_stats = payload
            finally:
                if tracker is not None:
                    tracker.on_engine_finish()

            if cancel_event.is_set() and not end_stats:
                if tracker is not None:
                    tracker.record_cancelled()
                print(
                    f"[req] path=/v1/messages stream=0 prompt={len(prompt_ids)} CANCELLED after {time.perf_counter()-t0:.2f}s",
                    flush=True,
                )
                return False

            parsed = self._safe_parse_assistant(([TOK_THINK_O] + gen_ids) if starts_in_think else gen_ids)
            content_blocks = []
            if parsed.get("reasoning_content"):
                content_blocks.append({"type": "thinking", "thinking": parsed["reasoning_content"]})
            if parsed.get("content"):
                content_blocks.append({"type": "text", "text": parsed["content"]})
            stop_reason = "end_turn" if end_stats.get("finish_reason") == "stop" else "max_tokens"
            if parsed.get("tool_calls"):
                for tc in parsed["tool_calls"]:
                    content_blocks.append(
                        {
                            "type": "tool_use",
                            "id": f"toolu_{uuid.uuid4().hex[:12]}",
                            "name": tc["name"],
                            "input": tc["arguments"],
                        }
                    )
                stop_reason = "tool_use"
            if not content_blocks:
                content_blocks.append({"type": "text", "text": ""})
            p_toks = end_stats.get("prompt_tokens", len(prompt_ids))
            c_toks = end_stats.get("completion_tokens", len(gen_ids))
            cached_toks = end_stats.get("cached_tokens", 0)
            resp = {
                "id": mid,
                "type": "message",
                "role": "assistant",
                "model": model_name,
                "content": content_blocks,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": max(0, p_toks - cached_toks),
                    "cache_read_input_tokens": cached_toks,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": c_toks,
                },
            }
            await self.send_json(writer, 200, resp)
            if tracker is not None:
                if end_stats:
                    tracker.record_complete(end_stats, prompt_len=len(prompt_ids), finish_reason=stop_reason)
                else:
                    tracker.record_error("engine_error")
            print(
                f"[req] path=/v1/messages stream=0 prompt={p_toks} cached={cached_toks}{img_tag} comp={c_toks} "
                f"pf={end_stats.get('prefill_ms', 0):.0f}ms dec={end_stats.get('decode_ms', 0):.0f}ms fin={stop_reason} wall={time.perf_counter()-t0:.2f}s",
                flush=True,
            )
            return False

        # Anthropic SSE Streaming
        await self.start_sse(writer)

        async def send_ev(name: str, data: dict):
            writer.write(f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8"))
            await writer.drain()

        await send_ev(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": mid,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                },
            },
        )

        blk_idx = -1
        cur_type: str | None = None
        in_think = starts_in_think
        in_tool = False
        tool_ids: list[int] = []
        had_tool = False
        dec = IncrementalUTF8Decoder(self.tok)
        end_stats = {}

        async def open_block(btype: str):
            nonlocal blk_idx, cur_type
            if cur_type == btype:
                return
            if cur_type is not None:
                await send_ev("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
            blk_idx += 1
            cur_type = btype
            blk = {"type": "thinking", "thinking": ""} if btype == "thinking" else {"type": "text", "text": ""}
            await send_ev("content_block_start", {"type": "content_block_start", "index": blk_idx, "content_block": blk})

        if tracker is not None:
            tracker.on_engine_start()
        try:
            async for ev, payload in self.engine.stream_generate(
                prompt_ids, max_tokens, temperature, top_p, top_k, seed, [TOK_IM_END, TOK_ENDOFTEXT],
                cancel_event=cancel_event, keepalive_sec=4.0,
                presence_penalty=presence_penalty, frequency_penalty=frequency_penalty,
                repetition_penalty=repetition_penalty, images=images or None,
            ):
                if ev == "keepalive":
                    await send_ev("ping", {"type": "ping"})
                    continue
                if ev == "tok":
                    if tracker is not None:
                        tracker.on_token()
                    tid = payload
                    if tid == TOK_THINK_O:
                        in_think = True
                        continue
                    if tid == TOK_THINK_C:
                        s = dec.flush()
                        if s:
                            if cur_type is None:
                                await open_block("thinking")
                            await send_ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": s}})
                        if cur_type is not None:
                            await send_ev("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                            cur_type = None
                        in_think = False
                        continue
                    if tid == TOK_TOOL_O:
                        s = dec.flush()
                        if s and cur_type == "text":
                            await send_ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": s}})
                        if cur_type is not None:
                            await send_ev("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                            cur_type = None
                        in_think = False
                        in_tool = True
                        tool_ids = [TOK_TOOL_O]
                        continue
                    if in_tool:
                        tool_ids.append(tid)
                        if tid == TOK_TOOL_C:
                            in_tool = False
                            parsed = self._safe_parse_assistant(tool_ids)
                            tcs = parsed.get("tool_calls") or []
                            if tcs:
                                for tc in tcs:
                                    had_tool = True
                                    blk_idx += 1
                                    await send_ev(
                                        "content_block_start",
                                        {
                                            "type": "content_block_start",
                                            "index": blk_idx,
                                            "content_block": {
                                                "type": "tool_use",
                                                "id": f"toolu_{uuid.uuid4().hex[:12]}",
                                                "name": tc["name"],
                                                "input": {},
                                            },
                                        },
                                    )
                                    await send_ev(
                                        "content_block_delta",
                                        {
                                            "type": "content_block_delta",
                                            "index": blk_idx,
                                            "delta": {"type": "input_json_delta", "partial_json": json.dumps(tc["arguments"], ensure_ascii=False)},
                                        },
                                    )
                                    await send_ev("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                            else:
                                raw_txt = self.tok.decode(tool_ids)
                                if raw_txt:
                                    await open_block("text")
                                    await send_ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": raw_txt}})
                            tool_ids = []
                        continue

                    if cur_type is None:
                        await open_block("thinking" if in_think else "text")
                    piece = dec.push(tid)
                    if piece:
                        if cur_type == "thinking":
                            await send_ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": piece}})
                        else:
                            await send_ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": piece}})
                elif ev == "end":
                    end_stats = payload
        finally:
            if tracker is not None:
                tracker.on_engine_finish()

        if cancel_event.is_set() and not end_stats:
            if tracker is not None:
                tracker.record_cancelled()
            print(
                f"[req] path=/v1/messages stream=1 prompt={len(prompt_ids)} CANCELLED after {time.perf_counter()-t0:.2f}s",
                flush=True,
            )
            return True

        if in_tool and tool_ids:
            raw_txt = self.tok.decode(tool_ids)
            if raw_txt:
                await open_block("text")
                await send_ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": raw_txt}})

        tail = dec.flush()
        if tail and cur_type is not None:
            dtype = "thinking_delta" if cur_type == "thinking" else "text_delta"
            field = "thinking" if cur_type == "thinking" else "text"
            await send_ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": dtype, field: tail}})
        if cur_type is not None:
            await send_ev("content_block_stop", {"type": "content_block_stop", "index": blk_idx})

        stop_reason = "tool_use" if had_tool else ("end_turn" if end_stats.get("finish_reason") == "stop" else "max_tokens")
        p_toks = end_stats.get("prompt_tokens", len(prompt_ids))
        c_toks = end_stats.get("completion_tokens", 0)
        cached_toks = end_stats.get("cached_tokens", 0)
        await send_ev(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {
                    "input_tokens": max(0, p_toks - cached_toks),
                    "cache_read_input_tokens": cached_toks,
                    "output_tokens": c_toks,
                },
            },
        )
        await send_ev("message_stop", {"type": "message_stop"})
        if tracker is not None:
            if end_stats:
                tracker.record_complete(end_stats, prompt_len=len(prompt_ids), finish_reason=stop_reason)
            else:
                tracker.record_error("engine_error")
        print(
            f"[req] path=/v1/messages stream=1 prompt={p_toks} cached={cached_toks}{img_tag} comp={c_toks} "
            f"pf={end_stats.get('prefill_ms', 0):.0f}ms dec={end_stats.get('decode_ms', 0):.0f}ms fin={stop_reason} wall={time.perf_counter()-t0:.2f}s",
            flush=True,
        )
        return True

    async def handle_openai_responses(
        self,
        writer: asyncio.StreamWriter,
        body: dict[str, Any],
        cancel_event: asyncio.Event,
        tracker: RequestMetricsTracker | None = None,
    ) -> bool:
        t0 = time.perf_counter()
        messages, tools = responses_input_to_openai_messages(body)
        text_cfg = body.get("text") if isinstance(body.get("text"), dict) else {}
        fmt = text_cfg.get("format") or body.get("response_format")
        messages = self._apply_response_format(messages, fmt)
        prompt_ids, images, vision_prep_sec = await asyncio.to_thread(
            self.render_prompt_multimodal_timed, messages, tools, body
        )
        if images and tracker is not None:
            tracker.record_vision_preprocess(
                len(images), sum(p.num_merged_tokens for p in images), vision_prep_sec
            )
        self._validate_prompt_len(prompt_ids)
        img_tag = f" imgs={len(images)}" if images else ""

        raw_max = body.get("max_output_tokens")
        if raw_max is None:
            raw_max = body.get("max_tokens")
        max_tokens = max(1, _opt_int(raw_max, 4096))
        temperature = max(0.0, _opt_float(body.get("temperature"), _default_temperature()))
        top_p = _opt_float(body.get("top_p"), 0.95)
        top_k = _opt_int(body.get("top_k"), 20)
        presence_penalty = _opt_float(body.get("presence_penalty"), 0.0)
        frequency_penalty = _opt_float(body.get("frequency_penalty"), 0.0)
        repetition_penalty = _opt_float(body.get("repetition_penalty"), 1.0)
        seed = _pick_seed(body.get("seed"), temperature)
        stream = bool(body.get("stream", False))
        model_name = body.get("model") or self.alias
        resp_id = f"resp_{uuid.uuid4().hex[:16]}"
        created_at = int(time.time())
        starts_in_think = bool(prompt_ids and prompt_ids[-1] == TOK_THINK_O)

        if not stream:
            gen_ids: list[int] = []
            end_stats: dict[str, Any] = {}
            if tracker is not None:
                tracker.on_engine_start()
            try:
                async for ev, payload in self.engine.stream_generate(
                    prompt_ids, max_tokens, temperature, top_p, top_k, seed, [TOK_IM_END, TOK_ENDOFTEXT],
                    cancel_event=cancel_event, keepalive_sec=0.0,
                    presence_penalty=presence_penalty, frequency_penalty=frequency_penalty,
                    repetition_penalty=repetition_penalty, images=images or None,
                ):
                    if ev == "tok":
                        if tracker is not None:
                            tracker.on_token()
                        gen_ids.append(payload)
                    elif ev == "end":
                        end_stats = payload
            finally:
                if tracker is not None:
                    tracker.on_engine_finish()

            if cancel_event.is_set() and not end_stats:
                if tracker is not None:
                    tracker.record_cancelled()
                print(
                    f"[req] path=/v1/responses stream=0 prompt={len(prompt_ids)} CANCELLED after {time.perf_counter()-t0:.2f}s",
                    flush=True,
                )
                return False

            parsed = self._safe_parse_assistant(([TOK_THINK_O] + gen_ids) if starts_in_think else gen_ids)
            output_items: list[dict[str, Any]] = []
            if parsed.get("reasoning_content"):
                output_items.append({
                    "id": f"rs_{uuid.uuid4().hex[:12]}",
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [{"type": "summary_text", "text": parsed["reasoning_content"]}],
                })
            out_text = parsed.get("content") or ""
            if out_text or not parsed.get("tool_calls"):
                output_items.append({
                    "id": f"msg_{uuid.uuid4().hex[:12]}",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": out_text, "annotations": []}],
                })
            for tc in (parsed.get("tool_calls") or []):
                output_items.append({
                    "id": f"fc_{uuid.uuid4().hex[:12]}",
                    "type": "function_call",
                    "status": "completed",
                    "call_id": f"call_{uuid.uuid4().hex[:8]}",
                    "name": tc["name"],
                    "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                })
            fin = end_stats.get("finish_reason", "stop")
            status = "incomplete" if fin == "length" else "completed"
            p_toks = end_stats.get("prompt_tokens", len(prompt_ids))
            c_toks = end_stats.get("completion_tokens", len(gen_ids))
            cached_toks = end_stats.get("cached_tokens", 0)
            resp = {
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": status,
                "model": model_name,
                "output": output_items,
                "output_text": out_text,
                "usage": {
                    "input_tokens": p_toks,
                    "input_tokens_details": {"cached_tokens": cached_toks},
                    "output_tokens": c_toks,
                    "total_tokens": p_toks + c_toks,
                },
            }
            if status == "incomplete":
                resp["incomplete_details"] = {"reason": "max_output_tokens"}
            await self.send_json(writer, 200, resp)
            if tracker is not None:
                if end_stats:
                    eff_fin = "tool_calls" if (parsed.get("tool_calls") and fin == "stop") else fin
                    tracker.record_complete(end_stats, prompt_len=len(prompt_ids), finish_reason=eff_fin)
                else:
                    tracker.record_error("engine_error")
            print(
                f"[req] path=/v1/responses stream=0 prompt={p_toks} cached={cached_toks}{img_tag} comp={c_toks} "
                f"pf={end_stats.get('prefill_ms', 0):.0f}ms dec={end_stats.get('decode_ms', 0):.0f}ms fin={status} wall={time.perf_counter()-t0:.2f}s",
                flush=True,
            )
            return False

        # OpenAI Responses SSE Streaming
        await self.start_sse(writer)
        seq = 0

        async def send_resp_ev(ev_type: str, data: dict[str, Any]):
            nonlocal seq
            payload = dict(data)
            payload["type"] = ev_type
            payload["sequence_number"] = seq
            seq += 1
            writer.write(f"event: {ev_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
            await writer.drain()

        base_resp = {
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": "in_progress",
            "model": model_name,
            "output": [],
        }
        await send_resp_ev("response.created", {"response": base_resp})
        await send_resp_ev("response.in_progress", {"response": base_resp})

        output_items: list[dict[str, Any]] = []
        out_idx = -1
        cur_kind: str | None = None  # "reasoning" | "message"
        cur_item_id = ""
        cur_acc: list[str] = []
        all_text_parts: list[str] = []
        in_think = starts_in_think
        in_tool = False
        tool_ids: list[int] = []
        dec = IncrementalUTF8Decoder(self.tok)
        end_stats: dict[str, Any] = {}

        async def close_cur_item():
            nonlocal cur_kind, cur_item_id, cur_acc
            if cur_kind is None:
                return
            full_s = "".join(cur_acc)
            if cur_kind == "reasoning":
                await send_resp_ev("response.reasoning_summary_text.done", {
                    "item_id": cur_item_id, "output_index": out_idx, "summary_index": 0, "text": full_s,
                })
                done_item = {
                    "id": cur_item_id, "type": "reasoning", "status": "completed",
                    "summary": [{"type": "summary_text", "text": full_s}],
                }
                output_items.append(done_item)
                await send_resp_ev("response.output_item.done", {"output_index": out_idx, "item": done_item})
            elif cur_kind == "message":
                all_text_parts.append(full_s)
                await send_resp_ev("response.output_text.done", {
                    "item_id": cur_item_id, "output_index": out_idx, "content_index": 0, "text": full_s,
                })
                done_part = {"type": "output_text", "text": full_s, "annotations": []}
                await send_resp_ev("response.content_part.done", {
                    "item_id": cur_item_id, "output_index": out_idx, "content_index": 0, "part": done_part,
                })
                done_item = {
                    "id": cur_item_id, "type": "message", "status": "completed",
                    "role": "assistant", "content": [done_part],
                }
                output_items.append(done_item)
                await send_resp_ev("response.output_item.done", {"output_index": out_idx, "item": done_item})
            cur_kind = None
            cur_item_id = ""
            cur_acc = []

        async def ensure_item(kind: str):
            nonlocal out_idx, cur_kind, cur_item_id, cur_acc
            if cur_kind == kind:
                return
            await close_cur_item()
            out_idx += 1
            cur_kind = kind
            cur_acc = []
            if kind == "reasoning":
                cur_item_id = f"rs_{uuid.uuid4().hex[:12]}"
                await send_resp_ev("response.output_item.added", {
                    "output_index": out_idx,
                    "item": {"id": cur_item_id, "type": "reasoning", "status": "in_progress", "summary": []},
                })
            else:
                cur_item_id = f"msg_{uuid.uuid4().hex[:12]}"
                await send_resp_ev("response.output_item.added", {
                    "output_index": out_idx,
                    "item": {"id": cur_item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []},
                })
                await send_resp_ev("response.content_part.added", {
                    "item_id": cur_item_id, "output_index": out_idx, "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                })

        async def emit_text_piece(piece: str, is_think: bool):
            if not piece:
                return
            kind = "reasoning" if is_think else "message"
            await ensure_item(kind)
            cur_acc.append(piece)
            if is_think:
                await send_resp_ev("response.reasoning_summary_text.delta", {
                    "item_id": cur_item_id, "output_index": out_idx, "summary_index": 0, "delta": piece,
                })
            else:
                await send_resp_ev("response.output_text.delta", {
                    "item_id": cur_item_id, "output_index": out_idx, "content_index": 0, "delta": piece,
                })

        if tracker is not None:
            tracker.on_engine_start()
        try:
            async for ev, payload in self.engine.stream_generate(
                prompt_ids, max_tokens, temperature, top_p, top_k, seed, [TOK_IM_END, TOK_ENDOFTEXT],
                cancel_event=cancel_event, keepalive_sec=4.0,
                presence_penalty=presence_penalty, frequency_penalty=frequency_penalty,
                repetition_penalty=repetition_penalty, images=images or None,
            ):
                if ev == "keepalive":
                    await self._send_sse_keepalive(writer)
                    continue
                if ev == "tok":
                    if tracker is not None:
                        tracker.on_token()
                    tid = payload
                    if tid == TOK_THINK_O:
                        in_think = True
                        continue
                    if tid == TOK_THINK_C:
                        await emit_text_piece(dec.flush(), True)
                        await close_cur_item()
                        in_think = False
                        continue
                    if tid == TOK_TOOL_O:
                        await emit_text_piece(dec.flush(), in_think)
                        await close_cur_item()
                        in_think = False
                        in_tool = True
                        tool_ids = [TOK_TOOL_O]
                        continue
                    if in_tool:
                        tool_ids.append(tid)
                        if tid == TOK_TOOL_C:
                            in_tool = False
                            parsed = self._safe_parse_assistant(tool_ids)
                            tcs = parsed.get("tool_calls") or []
                            if tcs:
                                for tc in tcs:
                                    out_idx += 1
                                    fc_id = f"fc_{uuid.uuid4().hex[:12]}"
                                    call_id = f"call_{uuid.uuid4().hex[:8]}"
                                    args_s = json.dumps(tc["arguments"], ensure_ascii=False)
                                    await send_resp_ev("response.output_item.added", {
                                        "output_index": out_idx,
                                        "item": {
                                            "id": fc_id, "type": "function_call", "status": "in_progress",
                                            "call_id": call_id, "name": tc["name"], "arguments": "",
                                        },
                                    })
                                    await send_resp_ev("response.function_call_arguments.delta", {
                                        "item_id": fc_id, "output_index": out_idx, "delta": args_s,
                                    })
                                    await send_resp_ev("response.function_call_arguments.done", {
                                        "item_id": fc_id, "output_index": out_idx, "arguments": args_s,
                                    })
                                    done_fc = {
                                        "id": fc_id, "type": "function_call", "status": "completed",
                                        "call_id": call_id, "name": tc["name"], "arguments": args_s,
                                    }
                                    output_items.append(done_fc)
                                    await send_resp_ev("response.output_item.done", {"output_index": out_idx, "item": done_fc})
                            else:
                                await emit_text_piece(self.tok.decode(tool_ids), False)
                            tool_ids = []
                        continue
                    await emit_text_piece(dec.push(tid), in_think)
                elif ev == "end":
                    end_stats = payload
        finally:
            if tracker is not None:
                tracker.on_engine_finish()

        if cancel_event.is_set() and not end_stats:
            if tracker is not None:
                tracker.record_cancelled()
            print(
                f"[req] path=/v1/responses stream=1 prompt={len(prompt_ids)} CANCELLED after {time.perf_counter()-t0:.2f}s",
                flush=True,
            )
            return True

        if in_tool and tool_ids:
            await emit_text_piece(self.tok.decode(tool_ids), False)
        await emit_text_piece(dec.flush(), in_think)
        await close_cur_item()

        fin = end_stats.get("finish_reason", "stop")
        status = "incomplete" if fin == "length" else "completed"
        p_toks = end_stats.get("prompt_tokens", len(prompt_ids))
        c_toks = end_stats.get("completion_tokens", 0)
        cached_toks = end_stats.get("cached_tokens", 0)
        final_resp: dict[str, Any] = {
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": status,
            "model": model_name,
            "output": output_items,
            "output_text": "".join(all_text_parts),
            "usage": {
                "input_tokens": p_toks,
                "input_tokens_details": {"cached_tokens": cached_toks},
                "output_tokens": c_toks,
                "total_tokens": p_toks + c_toks,
            },
        }
        if status == "incomplete":
            final_resp["incomplete_details"] = {"reason": "max_output_tokens"}
        await send_resp_ev("response.incomplete" if status == "incomplete" else "response.completed", {"response": final_resp})
        if tracker is not None:
            if end_stats:
                had_fc = any(it.get("type") == "function_call" for it in output_items)
                eff_fin = "tool_calls" if (had_fc and fin == "stop") else fin
                tracker.record_complete(end_stats, prompt_len=len(prompt_ids), finish_reason=eff_fin)
            else:
                tracker.record_error("engine_error")
        print(
            f"[req] path=/v1/responses stream=1 prompt={p_toks} cached={cached_toks}{img_tag} comp={c_toks} "
            f"pf={end_stats.get('prefill_ms', 0):.0f}ms dec={end_stats.get('decode_ms', 0):.0f}ms fin={status} wall={time.perf_counter()-t0:.2f}s",
            flush=True,
        )
        return True


async def main_async(args):
    srv = PicoHttpServer(
        args.model,
        args.alias,
        args.sock,
        max_context=args.max_context,
        max_slots=args.max_slots,
    )
    server = await asyncio.start_server(srv.handle_client, args.host, args.port, limit=64 * 1024 * 1024)
    print(
        f"[pico-qwen4-http] Serving '{args.alias}' on http://{args.host}:{args.port} -> {args.sock} "
        f"(max_context={args.max_context}, max_slots={srv.max_slots})",
        flush=True,
    )
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Raw HF Qwen4-35B-A3B-NVFP4 directory (for tiktoken.model + encoding_qwen4.py)")
    ap.add_argument("--alias", default="qwen4-35b-a3b")
    ap.add_argument("--sock", default="/tmp/pico-qwen4.sock")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-context", type=int, default=262144)
    ap.add_argument("--max-slots", type=int, default=None, help="Configured engine max slots (defaults to PICO_MAX_SLOTS env)")
    asyncio.run(main_async(ap.parse_args()))
