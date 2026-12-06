#!/usr/bin/env python3
"""
End-to-end multimodal verification suite for pico-thor-qwen4 HTTP server:
  1. OpenAI /v1/chat/completions single-image code/text screenshot reading
  2. Anthropic /v1/messages streaming (Claude Code pasted base64 image)
  3. Anthropic /v1/messages Prefix Cache HIT (follow-up on same image) + ANTI-COLLISION
     (same-resolution different image must NOT reuse cached image KV!)
  4. Anthropic /v1/messages tool_result image block (Claude Code Read tool) + count_tokens
  5. Multi-image single-turn comparison (per-frame cu_seqlens + multi-image mRoPE)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import urllib.request

from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_badge_png_b64(bg_rgb: tuple[int, int, int], text: str, size: tuple[int, int] = (384, 384)) -> str:
    im = Image.new("RGB", size, bg_rgb)
    draw = ImageDraw.Draw(im)
    # High-contrast white card inside colored border
    m = 48
    draw.rectangle([m, m, size[0] - m, size[1] - m], fill=(255, 255, 255), outline=(0, 0, 0), width=4)
    font = _load_font(44)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((size[0] - tw) // 2, (size[1] - th) // 2), text, fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_code_screenshot_b64() -> str:
    im = Image.new("RGB", (640, 256), (24, 28, 36))
    draw = ImageDraw.Draw(im)
    font = _load_font(26)
    lines = [
        "def compute_total(a, b):",
        "    # BUG: multiplies instead of adding",
        "    return a * b",
        "",
        "print(compute_total(7, 5))  # prints 35",
    ]
    y = 28
    for line in lines:
        draw.text((24, y), line, fill=(230, 238, 248), font=font)
        y += 40
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def post_json(url: str, body: dict) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_sse_anthropic(url: str, body: dict) -> tuple[str, dict]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    text_parts: list[str] = []
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[6:])
            et = ev.get("type")
            if et == "content_block_delta":
                d = ev.get("delta") or {}
                if d.get("type") == "text_delta":
                    text_parts.append(d.get("text", ""))
            elif et == "message_delta":
                usage = ev.get("usage") or {}
    return "".join(text_parts), usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    code_b64 = make_code_screenshot_b64()
    red_b64 = make_badge_png_b64((220, 30, 30), "ALPHA-742")
    blue_b64 = make_badge_png_b64((30, 80, 220), "DELTA-918")

    # 1. OpenAI /v1/chat/completions code screenshot test
    print("=== Test 1: OpenAI /v1/chat/completions (code screenshot) ===", flush=True)
    r1 = post_json(
        f"{base}/v1/chat/completions",
        {
            "model": args.model,
            "temperature": 0.0,
            "max_tokens": 128,
            "enable_thinking": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{code_b64}"}},
                        {"type": "text", "text": "What function name is shown in the screenshot, and what bug does the comment mention? Reply in 1 short sentence."},
                    ],
                }
            ],
        },
    )
    txt1 = r1["choices"][0]["message"]["content"]
    print(f"  reply: {txt1!r} | usage={r1['usage']}", flush=True)
    assert "compute_total" in txt1, f"Test 1 failed to read function name: {txt1}"

    # 2. Anthropic /v1/messages streaming + Turn 1 (Red ALPHA-742)
    print("=== Test 2: Anthropic /v1/messages SSE (Claude Code pasted image) ===", flush=True)
    m_red = [
        {
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": red_b64}},
                {"type": "text", "text": "Read the exact code text inside the white box and state the border color in 1 short sentence."},
            ],
        }
    ]
    txt2, u2 = post_sse_anthropic(
        f"{base}/v1/messages",
        {
            "model": args.model,
            "temperature": 0.0,
            "max_tokens": 96,
            "stream": True,
            "thinking": {"type": "disabled"},
            "messages": m_red,
        },
    )
    print(f"  reply: {txt2!r} | usage={u2}", flush=True)
    assert "ALPHA" in txt2.upper() and "742" in txt2, f"Test 2 failed: {txt2}"

    # 3a. Multi-turn Prefix Cache HIT on SAME image (Red ALPHA-742)
    print("=== Test 3a: Prefix Cache HIT on same image ===", flush=True)
    m_followup = m_red + [
        {"role": "assistant", "content": [{"type": "text", "text": txt2}]},
        {"role": "user", "content": [{"type": "text", "text": "What number followed ALPHA? Reply with just the 3 digits."}]},
    ]
    txt3a, u3a = post_sse_anthropic(
        f"{base}/v1/messages",
        {
            "model": args.model,
            "temperature": 0.0,
            "max_tokens": 32,
            "stream": True,
            "thinking": {"type": "disabled"},
            "messages": m_followup,
        },
    )
    print(f"  reply: {txt3a!r} | usage={u3a}", flush=True)
    assert "742" in txt3a, f"Test 3a wrong answer: {txt3a}"
    assert u3a.get("cache_read_input_tokens", 0) > 100, f"Test 3a expected prefix cache hit, got {u3a}"

    # 3b. Prefix Cache ANTI-COLLISION: same-resolution (384x384) DIFFERENT image (Blue OMEGA-918)
    print("=== Test 3b: Prefix Cache ANTI-COLLISION (same resolution 384x384, different image!) ===", flush=True)
    m_blue = [
        {
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": blue_b64}},
                {"type": "text", "text": "Read the exact code text inside the white box and state the border color in 1 short sentence."},
            ],
        }
    ]
    txt3b, u3b = post_sse_anthropic(
        f"{base}/v1/messages",
        {
            "model": args.model,
            "temperature": 0.0,
            "max_tokens": 96,
            "stream": True,
            "thinking": {"type": "disabled"},
            "messages": m_blue,
        },
    )
    print(f"  reply: {txt3b!r} | usage={u3b}", flush=True)
    assert "DELTA" in txt3b.upper() and "918" in txt3b, f"Test 3b CACHE COLLISION / wrong answer: {txt3b}"
    assert "ALPHA" not in txt3b.upper() and "742" not in txt3b, f"Test 3b leaked previous image: {txt3b}"
    assert u3b.get("cache_read_input_tokens", 0) == 0, f"Test 3b should NOT reuse cached image KV: {u3b}"

    # 4. Anthropic /v1/messages/count_tokens + tool_result image (Claude Code Read tool)
    print("=== Test 4: Anthropic tool_result image + count_tokens ===", flush=True)
    tool_body = {
        "model": args.model,
        "temperature": 0.0,
        "max_tokens": 96,
        "thinking": {"type": "disabled"},
        "tools": [
            {
                "name": "Read",
                "description": "Read a file or image",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            }
        ],
        "messages": [
            {"role": "user", "content": "Read /tmp/badge.png and tell me the text in it."},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_01", "name": "Read", "input": {"path": "/tmp/badge.png"}}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01",
                        "content": [
                            {"type": "text", "text": "Image file loaded:"},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": red_b64}},
                        ],
                    }
                ],
            },
        ],
    }
    cnt = post_json(f"{base}/v1/messages/count_tokens", tool_body)
    print(f"  count_tokens={cnt}", flush=True)
    assert cnt["input_tokens"] > 144, f"count_tokens did not expand image pads: {cnt}"
    r4 = post_json(f"{base}/v1/messages", tool_body)
    txt4 = "".join(b.get("text", "") for b in r4.get("content", []) if b.get("type") == "text")
    print(f"  tool_result reply: {txt4!r} | usage={r4.get('usage')}", flush=True)
    assert "ALPHA" in txt4.upper() and "742" in txt4, f"Test 4 tool_result image failed: {txt4}"

    # 5. Multi-image single turn
    print("=== Test 5: Multi-image comparison in one turn ===", flush=True)
    r5 = post_json(
        f"{base}/v1/chat/completions",
        {
            "model": args.model,
            "temperature": 0.0,
            "max_tokens": 128,
            "enable_thinking": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Image 1:"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{red_b64}"}},
                        {"type": "text", "text": "Image 2:"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{blue_b64}"}},
                        {"type": "text", "text": "List the exact text in Image 1 and Image 2."},
                    ],
                }
            ],
        },
    )
    txt5 = r5["choices"][0]["message"]["content"]
    print(f"  reply: {txt5!r} | usage={r5['usage']}", flush=True)
    assert "ALPHA" in txt5.upper() and "DELTA" in txt5.upper(), f"Test 5 multi-image failed: {txt5}"

    print("\nALL 5 END-TO-END MULTIMODAL TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
