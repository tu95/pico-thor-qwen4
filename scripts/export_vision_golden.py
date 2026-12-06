#!/usr/bin/env python3
"""
Export exact Qwen4-35B-A3B Vision Encoder Golden test vectors directly from
RadixArk/Qwen4-35B-A3B-NVFP4/model-00006-of-00011.safetensors (only ~2 GB RAM!).

Implements the exact official HuggingFace transformers Qwen4MoeVisionModel math:
  - patch_embed: Conv3d(3, 1152, kernel=(2,16,16), stride=(2,16,16), bias=True)
  - pos_embed: bilinear align_corners=True 48x48 -> (grid_h, grid_w) in 2x2 block-major order
  - 2D Axial RoPE: head_dim=72, spatial_dim=36, theta=10000.0, FP32 NeoX rotate_half
  - 27x VisionBlock: LayerNorm(1152, eps=1e-6), bidirectional per-frame SDPA, gelu_pytorch_tanh MLP
  - PatchMerger(use_postshuffle_norm=False): LayerNorm(1152) -> reshape(-1, 4608) -> fc1 -> exact GELU -> fc2

Binary format (PVG1):
  uint32 magic = 0x50564731
  uint32 n_cases
  For each case:
    uint32 name_len, char name[name_len]
    uint32 n_images
    int32  grid_thw[n_images * 3]
    uint32 total_patches, total_merged
    uint16 pixel_values_bf16[total_patches * 1536]
    float32 ref_after_patch_pos[total_patches * 1152]
    float32 ref_after_block0[total_patches * 1152]
    float32 ref_merged_out[total_merged * 2048]
"""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import safe_open


PATCH_SIZE = 16
MERGE_SIZE = 2
TEMP_PATCH = 2
HIDDEN_SIZE = 1152
NUM_HEADS = 16
HEAD_DIM = 72
DEPTH = 27
POS_GRID = 48
ROPE_THETA = 10000.0


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def get_vision_position_ids(grid_thw: torch.Tensor) -> torch.Tensor:
    out = []
    for t, h, w in grid_thw.tolist():
        hpos, wpos = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        bs = (h // MERGE_SIZE, MERGE_SIZE, w // MERGE_SIZE, MERGE_SIZE)
        hpos = hpos.reshape(bs).transpose(1, 2).flatten()
        wpos = wpos.reshape(bs).transpose(1, 2).flatten()
        out.append(torch.stack([hpos, wpos], dim=-1).repeat(t, 1))
    return torch.cat(out, dim=0)


def get_interp_indices_and_weights(grid_thw: torch.Tensor):
    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(counts.sum()) - starts) % (heights * widths)
    blocks_w = widths // MERGE_SIZE
    in_col = within % MERGE_SIZE
    in_row = (within // MERGE_SIZE) % MERGE_SIZE
    block_col = (within // (MERGE_SIZE * MERGE_SIZE)) % blocks_w
    block_row = within // (MERGE_SIZE * MERGE_SIZE * blocks_w)
    row = block_row * MERGE_SIZE + in_row
    col = block_col * MERGE_SIZE + in_col

    def axis(idx, size):
        src = idx.float() * (POS_GRID - 1) / torch.clamp(size - 1, min=1)
        fl = torch.floor(src)
        offs = torch.arange(0, 2)
        taps = (fl.long()[:, None] + offs).clamp(0, POS_GRID - 1)
        dist = (src[:, None] - fl[:, None] - offs).abs()
        wt = (1.0 - dist).clamp(min=0.0)
        return taps, wt

    ht, hw = axis(row, heights)
    wt, ww = axis(col, widths)
    indices = (ht[:, :, None] * POS_GRID + wt[:, None, :]).reshape(-1, 4)
    weights = (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4)
    return indices, weights


def patchify_pil(im: Image.Image) -> tuple[torch.Tensor, tuple[int, int, int]]:
    im = im.convert("RGB")
    w, h = im.size
    assert h % 32 == 0 and w % 32 == 0
    arr = np.asarray(im, dtype=np.float32) * (1.0 / 255.0)
    arr = (arr - 0.5) / 0.5
    chw = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
    gh, gw = h // PATCH_SIZE, w // PATCH_SIZE
    p = chw.reshape(1, 3, gh // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE, gw // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE)
    p = p.permute(0, 2, 5, 3, 6, 1, 4, 7)
    p = p.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, TEMP_PATCH, -1, -1)
    flat = p.reshape(gh * gw, 3 * TEMP_PATCH * PATCH_SIZE * PATCH_SIZE).to(torch.bfloat16)
    return flat, (1, gh, gw)


def make_synthetic_image(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    # Mix smooth gradients + high-frequency checkerboard/code-like edges to exercise all ViT frequencies
    yy, xx = np.mgrid[0:h, 0:w]
    r = (128 + 100 * np.sin(xx * 0.05 + seed) + rng.normal(0, 12, (h, w))).clip(0, 255)
    g = (128 + 100 * np.cos(yy * 0.07 + seed * 2) + ((xx // 16 + yy // 16) % 2) * 35).clip(0, 255)
    b = (200 * (xx / max(w - 1, 1)) * (yy / max(h - 1, 1)) + rng.uniform(0, 40, (h, w))).clip(0, 255)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


@torch.no_grad()
def run_official_vit(weights: dict[str, torch.Tensor], pixel_values: torch.Tensor, grid_thw: torch.Tensor, device: torch.device):
    pv = pixel_values.to(device=device, dtype=torch.bfloat16)
    interp_idx, interp_wt = get_interp_indices_and_weights(grid_thw)
    interp_idx = interp_idx.to(device)
    interp_wt = interp_wt.to(device)
    pos_ids = get_vision_position_ids(grid_thw).to(device)
    seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).tolist()

    # 1) PatchEmbed (Conv3d exact) + bilinear pos_embed
    x = pv.view(-1, 3, TEMP_PATCH, PATCH_SIZE, PATCH_SIZE)
    h = F.conv3d(
        x,
        weights["model.visual.patch_embed.proj.weight"],
        weights["model.visual.patch_embed.proj.bias"],
        stride=(TEMP_PATCH, PATCH_SIZE, PATCH_SIZE),
    ).view(-1, HIDDEN_SIZE)

    pe_table = weights["model.visual.pos_embed.weight"]
    pos_embeds = (pe_table[interp_idx].float() * interp_wt[:, :, None]).sum(1).to(h.dtype)
    h = h + pos_embeds
    after_patch_pos = h.float().cpu().numpy()

    # 2) 2D Axial RoPE (head_dim=72, spatial_dim=36, theta=10000)
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM // 2, 2, dtype=torch.float32, device=device) / (HEAD_DIM // 2)))
    freqs = pos_ids[..., None].float() * inv_freq
    cos = freqs.cos().flatten(1)
    sin = freqs.sin().flatten(1)
    cos = torch.cat([cos, cos], dim=-1).unsqueeze(-2)  # [N, 1, 72]
    sin = torch.cat([sin, sin], dim=-1).unsqueeze(-2)

    after_block0 = None
    scale = HEAD_DIM ** -0.5

    # 3) 27 Vision Blocks
    for i in range(DEPTH):
        p = f"model.visual.blocks.{i}."
        x_norm = F.layer_norm(h, (HIDDEN_SIZE,), weights[p + "norm1.weight"], weights[p + "norm1.bias"], eps=1e-6)
        qkv = F.linear(x_norm, weights[p + "attn.qkv.weight"], weights[p + "attn.qkv.bias"])
        q, k, v = qkv.reshape(-1, 3, NUM_HEADS, HEAD_DIM).permute(1, 0, 2, 3).unbind(0)

        # apply_rotary_pos_emb_vision in FP32
        qf, kf = q.float(), k.float()
        q = ((qf * cos) + (rotate_half(qf) * sin)).to(q.dtype)
        k = ((kf * cos) + (rotate_half(kf) * sin)).to(k.dtype)

        # [1, 16, N, 72] split by frame seqlens
        qt = q.transpose(0, 1).unsqueeze(0)
        kt = k.transpose(0, 1).unsqueeze(0)
        vt = v.transpose(0, 1).unsqueeze(0)
        outs = []
        for qs, ks, vs in zip(torch.split(qt, seqlens, dim=2), torch.split(kt, seqlens, dim=2), torch.split(vt, seqlens, dim=2)):
            aw = torch.matmul(qs.float(), ks.float().transpose(2, 3)) * scale
            aw = F.softmax(aw, dim=-1).to(qs.dtype)
            ao = torch.matmul(aw, vs).transpose(1, 2).contiguous()  # [1, S, 16, 72]
            outs.append(ao)
        attn_out = torch.cat(outs, dim=1).reshape(-1, HIDDEN_SIZE)
        attn_out = F.linear(attn_out, weights[p + "attn.proj.weight"], weights[p + "attn.proj.bias"])
        h = h + attn_out

        x_norm2 = F.layer_norm(h, (HIDDEN_SIZE,), weights[p + "norm2.weight"], weights[p + "norm2.bias"], eps=1e-6)
        m = F.linear(x_norm2, weights[p + "mlp.linear_fc1.weight"], weights[p + "mlp.linear_fc1.bias"])
        m = F.gelu(m, approximate="tanh")
        m = F.linear(m, weights[p + "mlp.linear_fc2.weight"], weights[p + "mlp.linear_fc2.bias"])
        h = h + m
        if i == 0:
            after_block0 = h.float().cpu().numpy()

    # 4) PatchMerger (use_postshuffle_norm=False: LayerNorm(1152) -> reshape(-1, 4608) -> fc1 -> exact GELU -> fc2)
    m_in = F.layer_norm(
        h, (HIDDEN_SIZE,), weights["model.visual.merger.norm.weight"], weights["model.visual.merger.norm.bias"], eps=1e-6
    ).view(-1, HIDDEN_SIZE * MERGE_SIZE * MERGE_SIZE)
    m_h = F.linear(m_in, weights["model.visual.merger.linear_fc1.weight"], weights["model.visual.merger.linear_fc1.bias"])
    m_h = F.gelu(m_h, approximate="none")
    merged = F.linear(m_h, weights["model.visual.merger.linear_fc2.weight"], weights["model.visual.merger.linear_fc2.bias"])
    merged_out = merged.float().cpu().numpy()
    return after_patch_pos, after_block0, merged_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True, help="Path to model-00006-of-00011.safetensors")
    ap.add_argument("--out", required=True, help="Output Golden binary path (.bin)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    print(f"Loading model.visual.* from {args.shard} onto {device}...", flush=True)
    weights: dict[str, torch.Tensor] = {}
    with safe_open(args.shard, framework="pt", device=str(device)) as f:
        for k in f.keys():
            if k.startswith("model.visual."):
                weights[k] = f.get_tensor(k)
    print(f"Loaded {len(weights)} visual tensors.", flush=True)
    assert len(weights) == 333, f"expected 333 visual tensors, got {len(weights)}"

    # 3 diverse cases: square (224x224), wide code-screenshot aspect (512x256), and 2-image batch (224x224 + 320x192)
    cases = [
        ("square_224x224", [make_synthetic_image(224, 224, 1)]),
        ("wide_512x256", [make_synthetic_image(512, 256, 2)]),
        ("multi_2imgs", [make_synthetic_image(224, 224, 3), make_synthetic_image(320, 192, 4)]),
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fp:
        fp.write(struct.pack("<II", 0x50564731, len(cases)))
        for name, pil_imgs in cases:
            pvs = []
            thws = []
            for im in pil_imgs:
                pv, thw = patchify_pil(im)
                pvs.append(pv)
                thws.append(thw)
            pv_cat = torch.cat(pvs, dim=0)
            grid_thw = torch.tensor(thws, dtype=torch.int32)
            tot_patches = int(pv_cat.shape[0])
            tot_merged = tot_patches // 4

            print(f"Running reference ViT for '{name}' (imgs={len(pil_imgs)}, patches={tot_patches}, merged={tot_merged})...", flush=True)
            ap_pos, ab0, mout = run_official_vit(weights, pv_cat, grid_thw, device)

            nb = name.encode("utf-8")
            fp.write(struct.pack("<I", len(nb)))
            fp.write(nb)
            fp.write(struct.pack("<I", len(pil_imgs)))
            for t, h, w in thws:
                fp.write(struct.pack("<iii", t, h, w))
            fp.write(struct.pack("<II", tot_patches, tot_merged))
            fp.write(pv_cat.cpu().view(torch.uint16).numpy().tobytes())
            fp.write(np.ascontiguousarray(ap_pos, dtype=np.float32).tobytes())
            fp.write(np.ascontiguousarray(ab0, dtype=np.float32).tobytes())
            fp.write(np.ascontiguousarray(mout, dtype=np.float32).tobytes())

    print(f"Wrote Golden vectors to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
