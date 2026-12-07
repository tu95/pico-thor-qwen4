#!/usr/bin/env python3
"""
Qwen4-VL Vision Preprocessor for pico-thor-qwen4.

Zero PyTorch / zero transformers dependency:
  - Lazy-imports Pillow (and optional numpy) ONLY when a request actually contains images,
    so text-only serving keeps <60 MiB RAM and 0 ms overhead.
  - Exact Qwen4-35B-A3B preprocessor_config.json math:
      * smart_resize(factor=32, min_pixels=65536, max_pixels=PICO_VISION_MAX_PIXELS)
      * EXIF auto-orient + RGB conversion (alpha composited onto white)
      * BICUBIC resize to (w_bar, h_bar)
      * Normalize (x / 255.0 - 0.5) / 0.5
      * Temporal duplicate (T=2) + exact 2x2 spatial-merge-block patch packing:
          reshape (grid_t, 2, 3, grid_h//2, 2, 16, grid_w//2, 2, 16)
          transpose (0, 3, 6, 4, 7, 2, 1, 5, 8) -> [N, 1536]
      * IEEE-754 round-to-nearest-even FP32 -> BF16 (uint16 little-endian)
      * Deterministic 64-bit blake2b content_hash for multimodal prefix-cache soundness.
"""

from __future__ import annotations

import array
import base64
import collections
import dataclasses
import hashlib
import io
import math
import os
import struct
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Official Qwen4-35B-A3B vision constants (from config.json & preprocessor_config.json)
PATCH_SIZE = 16
TEMPORAL_PATCH_SIZE = 2
MERGE_SIZE = 2
FACTOR = PATCH_SIZE * MERGE_SIZE  # 32
PATCH_DIM = 3 * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE  # 1536

MIN_PIXELS = 65536        # 256 x 256 (shortest_edge)
HARD_MAX_PIXELS = 16777216  # 4096 x 4096 (longest_edge)
LOW_DETAIL_MAX_PIXELS = 512 * 512  # 262144 (OpenAI detail="low")
MAX_IMAGES_PER_REQ = 32


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(lo, min(hi, int(raw.strip())))
    except ValueError:
        return default


def default_max_pixels() -> int:
    # Default 2048x2048 (= 4096 merged tokens max per image); override up to 16777216 via env.
    return _env_int("PICO_VISION_MAX_PIXELS", 4194304, MIN_PIXELS, HARD_MAX_PIXELS)


def max_download_bytes() -> int:
    return _env_int("PICO_VISION_MAX_BYTES", 32 * 1024 * 1024, 65536, 128 * 1024 * 1024)


def http_timeout_sec() -> float:
    raw = os.environ.get("PICO_VISION_HTTP_TIMEOUT")
    if raw:
        try:
            return max(1.0, min(120.0, float(raw)))
        except ValueError:
            pass
    return 15.0


class VisionInputError(ValueError):
    """Raised when an image input is malformed, unsupported, or cannot be loaded."""


@dataclasses.dataclass
class ProcessedImage:
    token_offset: int
    grid_t: int
    grid_h: int
    grid_w: int
    content_hash: int
    patches_bf16: bytes  # length == grid_t * grid_h * grid_w * 1536 * 2

    @property
    def num_patches(self) -> int:
        return self.grid_t * self.grid_h * self.grid_w

    @property
    def num_merged_tokens(self) -> int:
        return self.grid_t * (self.grid_h // MERGE_SIZE) * (self.grid_w // MERGE_SIZE)


def smart_resize(
    height: int,
    width: int,
    factor: int = FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int | None = None,
) -> tuple[int, int]:
    """Exact Qwen2-VL / Qwen3-VL / Qwen4-VL smart_resize returning (h_bar, w_bar) divisible by factor=32."""
    if height <= 0 or width <= 0:
        raise VisionInputError(f"invalid image dimensions: {width}x{height}")
    if max(height, width) / min(height, width) > 200:
        raise VisionInputError(
            f"image aspect ratio exceeds 200:1 ({width}x{height})"
        )
    if max_pixels is None:
        max_pixels = default_max_pixels()
    max_pixels = max(min_pixels, min(HARD_MAX_PIXELS, int(max_pixels)))

    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / float(max_pixels))
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def _import_pil():
    try:
        from PIL import Image, ImageOps  # type: ignore
        return Image, ImageOps
    except ImportError as exc:
        raise VisionInputError(
            "Pillow is required for image inputs (`pip install Pillow numpy`)."
        ) from exc


def _try_import_numpy():
    try:
        import numpy as np  # type: ignore
        return np
    except ImportError:
        return None


def _decode_base64_payload(b64_str: str) -> bytes:
    cleaned = "".join(b64_str.split())
    limit = max_download_bytes()
    # Rough pre-check before allocating decoded bytes
    if (len(cleaned) * 3) // 4 > limit + 16:
        raise VisionInputError(f"base64 image exceeds max allowed size ({limit} bytes)")
    try:
        raw = base64.b64decode(cleaned, validate=False)
    except Exception as exc:
        raise VisionInputError(f"invalid base64 image data: {exc}") from exc
    if not raw or len(raw) > limit:
        raise VisionInputError(f"decoded image size invalid ({len(raw)} bytes, limit {limit})")
    return raw


def _fetch_url_bytes(url: str) -> bytes:
    limit = max_download_bytes()
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "pico-thor-qwen4/0.3 (+vision)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=http_timeout_sec()) as resp:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > limit:
                raise VisionInputError(f"remote image exceeds max size ({cl} > {limit} bytes)")
            chunks = bytearray()
            while True:
                blk = resp.read(65536)
                if not blk:
                    break
                chunks.extend(blk)
                if len(chunks) > limit:
                    raise VisionInputError(f"remote image exceeds max size ({limit} bytes)")
            if not chunks:
                raise VisionInputError("remote image URL returned empty body")
            return bytes(chunks)
    except VisionInputError:
        raise
    except Exception as exc:
        raise VisionInputError(f"failed to fetch image URL: {exc}") from exc


def extract_image_spec_info(spec: dict[str, Any]) -> tuple[str, str | None, str | None]:
    """
    Normalize an OpenAI / Anthropic / Responses / Qwen image content block into:
      (kind, value, detail)
    where kind is 'data_url' | 'base64' | 'url' | 'file'.
    """
    if not isinstance(spec, dict):
        raise VisionInputError("image content block must be an object")

    detail: str | None = None
    btype = spec.get("type")

    # 1) OpenAI Chat Completions: {"type": "image_url", "image_url": {"url": ..., "detail": ...}}
    #    or OpenAI Responses API: {"type": "input_image", "image_url": "data:...", "detail": ...}
    if btype in ("image_url", "input_image"):
        iu = spec.get("image_url")
        if isinstance(iu, dict):
            url = iu.get("url") or ""
            detail = iu.get("detail") or spec.get("detail")
        elif isinstance(iu, str):
            url = iu
            detail = spec.get("detail")
        else:
            url = spec.get("url") or ""
            detail = spec.get("detail")
        if not isinstance(url, str) or not url.strip():
            raise VisionInputError(f"{btype} block missing non-empty url/image_url")
        url = url.strip()
        if url.startswith("data:"):
            return ("data_url", url, detail)
        if url.startswith("http://") or url.startswith("https://"):
            return ("url", url, detail)
        if url.startswith("file://"):
            return ("file", url[7:], detail)
        return ("base64", url, detail)

    # 2) Anthropic / Qwen {"type": "image", ...}
    if btype == "image":
        src = spec.get("source")
        detail = spec.get("detail")
        if isinstance(src, dict):
            stype = (src.get("type") or "").strip().lower()
            if stype == "base64":
                data = src.get("data") or ""
                if not isinstance(data, str) or not data.strip():
                    raise VisionInputError("Anthropic image source.data is empty")
                return ("base64", data.strip(), detail)
            if stype == "url":
                url = src.get("url") or ""
                if not isinstance(url, str) or not url.strip():
                    raise VisionInputError("Anthropic image source.url is empty")
                url = url.strip()
                if url.startswith("data:"):
                    return ("data_url", url, detail)
                return ("url", url, detail)
            raise VisionInputError(f"unsupported Anthropic image source.type={stype!r}")

        # Generic Qwen {"type": "image", "image": "data:..." | "https://..." | "/path"}
        val = spec.get("image") or spec.get("url") or spec.get("image_url")
        if isinstance(val, dict):
            val = val.get("url")
        if not isinstance(val, str) or not val.strip():
            raise VisionInputError("image block missing source/image/url")
        val = val.strip()
        if val.startswith("data:"):
            return ("data_url", val, detail)
        if val.startswith("http://") or val.startswith("https://"):
            return ("url", val, detail)
        if val.startswith("file://"):
            return ("file", val[7:], detail)
        if os.environ.get("PICO_ALLOW_LOCAL_IMAGE_PATHS") == "1" and os.path.exists(val):
            return ("file", val, detail)
        return ("base64", val, detail)

    raise VisionInputError(f"unsupported image block type={btype!r}")


def _load_raw_bytes(kind: str, value: str) -> bytes:
    if kind == "data_url":
        comma = value.find(",")
        if comma < 0:
            raise VisionInputError("malformed data: URL (missing comma)")
        header = value[:comma].lower()
        payload = value[comma + 1 :]
        if ";base64" not in header:
            raise VisionInputError("only base64 data: URLs are supported for images")
        return _decode_base64_payload(payload)
    if kind == "base64":
        return _decode_base64_payload(value)
    if kind == "url":
        return _fetch_url_bytes(value)
    if kind == "file":
        if os.environ.get("PICO_ALLOW_LOCAL_IMAGE_PATHS") != "1":
            raise VisionInputError(
                "local file:// image paths are disabled (set PICO_ALLOW_LOCAL_IMAGE_PATHS=1 to enable)"
            )
        p = Path(value)
        if not p.is_file():
            raise VisionInputError(f"local image file not found: {value}")
        limit = max_download_bytes()
        sz = p.stat().st_size
        if sz <= 0 or sz > limit:
            raise VisionInputError(f"local image file size invalid ({sz} bytes, limit {limit})")
        return p.read_bytes()
    raise VisionInputError(f"unknown image source kind={kind!r}")


def _open_rgb_image(raw_bytes: bytes):
    Image, ImageOps = _import_pil()
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
        img = ImageOps.exif_transpose(img)
    except Exception as exc:
        raise VisionInputError(f"failed to decode image bytes: {exc}") from exc

    # Composite transparent PNGs onto white background so black-on-transparent diagrams stay legible
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg.convert("RGB")
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def _f32_to_bf16_rne_scalar(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    u32 = (u32 + 0x7FFF + ((u32 >> 16) & 1)) & 0xFFFFFFFF
    return (u32 >> 16) & 0xFFFF


def pack_pil_image_to_bf16_patches(
    img: Any,
    max_pixels: int | None = None,
) -> tuple[int, int, int, int, bytes]:
    """
    Resize & pack a PIL RGB Image into exact Qwen4-VL BF16 patches.
    Returns (grid_t, grid_h, grid_w, content_hash_u64, patches_bf16_bytes).
    """
    Image, _ = _import_pil()
    w, h = img.size
    h_bar, w_bar = smart_resize(h, w, factor=FACTOR, min_pixels=MIN_PIXELS, max_pixels=max_pixels)
    if (w, h) != (w_bar, h_bar):
        resampling = getattr(Image, "Resampling", Image).BICUBIC
        img = img.resize((w_bar, h_bar), resample=resampling)

    grid_t = 1
    grid_h = h_bar // PATCH_SIZE
    grid_w = w_bar // PATCH_SIZE
    mh = grid_h // MERGE_SIZE
    mw = grid_w // MERGE_SIZE

    np = _try_import_numpy()
    if np is not None:
        # [H, W, 3] float32 in [-1.0, 1.0]: exact (x / 255.0 - 0.5) / 0.5
        hwc = np.asarray(img, dtype=np.float32)
        hwc = (hwc / np.float32(255.0) - np.float32(0.5)) * np.float32(2.0)
        chw = np.ascontiguousarray(hwc.transpose(2, 0, 1))  # [3, H, W]
        # Repeat along temporal_patch_size=2 for still image -> [1, 2, 3, H, W]
        frames = np.repeat(chw[None, None, :, :, :], TEMPORAL_PATCH_SIZE, axis=1)
        # Reshape & transpose to exact Qwen2VLImageProcessorFast 2x2 merge-block order:
        # (grid_t, mh, mw, merge_h=2, merge_w=2, C=3, dt=2, ph=16, pw=16) -> [N, 1536]
        patches = frames.reshape(grid_t, TEMPORAL_PATCH_SIZE, 3, mh, MERGE_SIZE, PATCH_SIZE, mw, MERGE_SIZE, PATCH_SIZE)
        patches = np.ascontiguousarray(patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8), dtype=np.float32)
        patches = patches.reshape(-1, PATCH_DIM)

        # IEEE-754 round-to-nearest-even FP32 -> BF16 (little-endian uint16)
        u32 = patches.view(np.uint32)
        bf16_u16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
        patches_bytes = bf16_u16.tobytes()
    else:
        # Pure-Python fallback (slower, zero numpy dependency)
        lut = [_f32_to_bf16_rne_scalar((i / 255.0 - 0.5) / 0.5) for i in range(256)]
        rgb = img.tobytes()
        out = array.array("H")
        for hb in range(mh):
            for wb in range(mw):
                for sr in range(MERGE_SIZE):
                    r0 = (hb * MERGE_SIZE + sr) * PATCH_SIZE
                    for sc in range(MERGE_SIZE):
                        c0 = (wb * MERGE_SIZE + sc) * PATCH_SIZE
                        for ch in range(3):
                            plane = [
                                lut[rgb[((r0 + ph) * w_bar + (c0 + pw)) * 3 + ch]]
                                for ph in range(PATCH_SIZE)
                                for pw in range(PATCH_SIZE)
                            ]
                            # dt=0 and dt=1 are identical frames for still image
                            out.extend(plane)
                            out.extend(plane)
        if sys.byteorder != "little":
            out.byteswap()
        patches_bytes = out.tobytes()

    h64 = hashlib.blake2b(digest_size=8)
    h64.update(struct.pack("<iii", grid_t, grid_h, grid_w))
    h64.update(patches_bytes)
    content_hash = int.from_bytes(h64.digest(), "little")
    return grid_t, grid_h, grid_w, content_hash, patches_bytes


# Bounded thread-safe LRU cache so multi-turn conversations (and count_tokens -> messages)
# reuse already-decoded & packed BF16 patches in <0.2ms instead of re-decoding every turn!
_CACHE_LOCK = threading.Lock()
_CACHE_MAX_ITEMS = 16
_CACHE_MAX_BYTES = 96 * 1024 * 1024
_CACHE: collections.OrderedDict[tuple[bytes, int], tuple[int, int, int, int, bytes]] = collections.OrderedDict()
_CACHE_BYTES = 0


def _cache_get(key: tuple[bytes, int]):
    with _CACHE_LOCK:
        val = _CACHE.get(key)
        if val is not None:
            _CACHE.move_to_end(key)
        return val


def _cache_put(key: tuple[bytes, int], val: tuple[int, int, int, int, bytes]):
    global _CACHE_BYTES
    nbytes = len(val[4])
    if nbytes > _CACHE_MAX_BYTES:
        return
    with _CACHE_LOCK:
        old = _CACHE.pop(key, None)
        if old is not None:
            _CACHE_BYTES -= len(old[4])
        while _CACHE and (len(_CACHE) >= _CACHE_MAX_ITEMS or _CACHE_BYTES + nbytes > _CACHE_MAX_BYTES):
            _, ev = _CACHE.popitem(last=False)
            _CACHE_BYTES -= len(ev[4])
        _CACHE[key] = val
        _CACHE_BYTES += nbytes


def _effective_max_pixels(detail: str | None, max_pixels: int | None) -> int:
    base = default_max_pixels() if max_pixels is None else max_pixels
    if isinstance(detail, str) and detail.strip().lower() == "low":
        return min(base, LOW_DETAIL_MAX_PIXELS)
    return base


def preprocess_image_spec(
    spec: dict[str, Any],
    token_offset: int = 0,
    max_pixels: int | None = None,
) -> ProcessedImage:
    """Decode, resize, and pack a single OpenAI/Anthropic/Responses image content block."""
    kind, value, detail = extract_image_spec_info(spec)
    assert value is not None
    eff_max = _effective_max_pixels(detail, max_pixels)

    # Fast cache lookup for inline data_url / base64 (avoid re-decoding on multi-turn chats!)
    src_digest: bytes | None = None
    if kind in ("data_url", "base64"):
        src_digest = hashlib.blake2b(value.encode("ascii", errors="ignore"), digest_size=16).digest()
        hit = _cache_get((src_digest, eff_max))
        if hit is not None:
            gt, gh, gw, chash, pbytes = hit
            return ProcessedImage(token_offset, gt, gh, gw, chash, pbytes)

    raw_bytes = _load_raw_bytes(kind, value)
    if src_digest is None:
        src_digest = hashlib.blake2b(raw_bytes, digest_size=16).digest()
        hit = _cache_get((src_digest, eff_max))
        if hit is not None:
            gt, gh, gw, chash, pbytes = hit
            return ProcessedImage(token_offset, gt, gh, gw, chash, pbytes)

    img = _open_rgb_image(raw_bytes)
    packed = pack_pil_image_to_bf16_patches(img, max_pixels=eff_max)
    _cache_put((src_digest, eff_max), packed)
    gt, gh, gw, chash, pbytes = packed
    return ProcessedImage(token_offset, gt, gh, gw, chash, pbytes)


def estimate_image_tokens(spec: dict[str, Any], max_pixels: int | None = None) -> int:
    """
    Fast token count estimator for /count_tokens & /responses/input_tokens:
    uses cache if hot, otherwise reads image header dimensions via Pillow without pixel resize!
    """
    kind, value, detail = extract_image_spec_info(spec)
    assert value is not None
    eff_max = _effective_max_pixels(detail, max_pixels)

    if kind in ("data_url", "base64"):
        src_digest = hashlib.blake2b(value.encode("ascii", errors="ignore"), digest_size=16).digest()
        hit = _cache_get((src_digest, eff_max))
        if hit is not None:
            gt, gh, gw, _, _ = hit
            return gt * (gh // MERGE_SIZE) * (gw // MERGE_SIZE)

    raw_bytes = _load_raw_bytes(kind, value)
    Image, ImageOps = _import_pil()
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            # Check EXIF orientation transpose for width/height swap (tags 5,6,7,8 swap W & H)
            w, h = img.size
            try:
                exif = img.getexif()
                if exif and exif.get(274) in (5, 6, 7, 8):
                    w, h = h, w
            except Exception:
                pass
    except Exception as exc:
        raise VisionInputError(f"failed to read image header: {exc}") from exc

    h_bar, w_bar = smart_resize(h, w, factor=FACTOR, min_pixels=MIN_PIXELS, max_pixels=eff_max)
    grid_h = h_bar // PATCH_SIZE
    grid_w = w_bar // PATCH_SIZE
    return (grid_h // MERGE_SIZE) * (grid_w // MERGE_SIZE)
