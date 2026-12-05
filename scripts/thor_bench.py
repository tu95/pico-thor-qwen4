#!/usr/bin/env python3
"""Standardized HTTP streaming benchmark harness for pico-thor-qwen4 on NVIDIA DRIVE Thor."""
import argparse
import concurrent.futures
import json
import time
import urllib.request


def call_stream(base_url, model, messages, max_tokens=256, temperature=0.0, enable_thinking=None):
    t0 = time.perf_counter()
    ttft = None
    payload_obj = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if enable_thinking is not None:
        payload_obj["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    body = json.dumps(payload_obj).encode()
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    chunks = 0
    usage = {}
    out_text = []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
                    out_text.append(delta.get("content") or "")
    total = time.perf_counter() - t0
    if ttft is None:
        ttft = total
    pt = usage.get("prompt_tokens", 0)
    ct = usage.get("completion_tokens", 0) or chunks
    gen_time = max(total - ttft, 1e-4)
    gen_tps = (ct - 1) / gen_time if ct > 1 else ct / total
    pf_tps = pt / max(ttft, 1e-4)
    return {
        "total_s": round(total, 3),
        "ttft_s": round(ttft, 3),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "prefill_tps": round(pf_tps, 1),
        "decode_tps": round(gen_tps, 1),
        "overall_tps": round(ct / total, 1),
        "sample": "".join(out_text)[:100],
    }


def main():
    ap = argparse.ArgumentParser(description="Standardized Thor inference benchmark harness")
    ap.add_argument("base", nargs="?", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible base URL")
    ap.add_argument("model", nargs="?", default="qwen4-35b-a3b", help="Model alias")
    ap.add_argument("--no-thinking", action="store_true", help="Disable reasoning/thinking mode")
    ap.add_argument("--out", default="", help="Optional output JSON path")
    args = ap.parse_args()

    enable_thinking = False if args.no_thinking else None
    print(f"=== Thor Standardized Benchmark: model={args.model} base={args.base} ===", flush=True)

    # Warmup
    _ = call_stream(args.base, args.model, [{"role": "user", "content": "Hi"}], 16, 0.0, enable_thinking)

    results = {}

    # 1. Single-stream Code decode
    r_code = call_stream(
        args.base, args.model,
        [{"role": "user", "content": "Write a complete, self-contained C++17 LRU cache class with O(1) get/put and a small main() unit test. Output clean code."}],
        max_tokens=320, temperature=0.0, enable_thinking=enable_thinking,
    )
    results["code_1x"] = r_code
    print("[code_1x]", r_code, flush=True)

    # 2. Single-stream Prose decode
    r_prose = call_stream(
        args.base, args.model,
        [{"role": "user", "content": "Write a clear 250-word technical essay explaining how unified LPDDR5X memory bandwidth constrains sparse MoE LLM decoding on embedded Blackwell SoCs."}],
        max_tokens=320, temperature=0.0, enable_thinking=enable_thinking,
    )
    results["prose_1x"] = r_prose
    print("[prose_1x]", r_prose, flush=True)

    # 3. Single-stream Structured JSON decode
    r_struct = call_stream(
        args.base, args.model,
        [{"role": "user", "content": "Generate a valid JSON array of 12 synthetic server inventory records with fields id, hostname, cpu_cores, ram_gib, gpu_model, status, region, tags. Output JSON only."}],
        max_tokens=320, temperature=0.0, enable_thinking=enable_thinking,
    )
    results["struct_1x"] = r_struct
    print("[struct_1x]", r_struct, flush=True)

    # 4. 4x Concurrent Code decode
    prompts4 = [
        [{"role": "user", "content": f"Write a complete Python implementation #{i} of a red-black tree / skip list / trie / bloom filter with docstrings and example usage."}]
        for i in range(4)
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        res4 = list(ex.map(lambda m: call_stream(args.base, args.model, m, 256, 0.0, enable_thinking), prompts4))
    wall4 = time.perf_counter() - t0
    tot_ct4 = sum(x["completion_tokens"] for x in res4)
    results["code_4x"] = {
        "wall_s": round(wall4, 3),
        "total_completion_tokens": tot_ct4,
        "agg_tps": round(tot_ct4 / wall4, 1),
        "slots": res4,
    }
    print(f"[code_4x] wall={wall4:.2f}s tot_ct={tot_ct4} agg_tps={tot_ct4/wall4:.1f}", flush=True)

    # 5. Cold Prefill ~24K + Needle
    para = "NVIDIA DRIVE Thor Blackwell sm_110a features 14 streaming multiprocessors with 5th-generation tcgen05 tensor cores and 242 GB/s unified LPDDR5X memory bandwidth for automotive AI inference. "
    doc24k = (para * 240) + "\nNEEDLE_16K: ALPHA-9042-THOR\n" + (para * 240)
    r_24k = call_stream(
        args.base, args.model,
        [{"role": "user", "content": doc24k + "\nWhat is the exact value of NEEDLE_16K? Reply with just the code."}],
        max_tokens=64, temperature=0.0, enable_thinking=enable_thinking,
    )
    results["prefill_24k"] = r_24k
    print("[prefill_24k]", r_24k, flush=True)

    # 6. Cold Prefill ~96K + Needle
    doc96k = (para * 960) + "\nNEEDLE_64K: OMEGA-7731-BLACKWELL\n" + (para * 960)
    r_96k = call_stream(
        args.base, args.model,
        [{"role": "user", "content": doc96k + "\nWhat is the exact value of NEEDLE_64K? Reply with just the code."}],
        max_tokens=64, temperature=0.0, enable_thinking=enable_thinking,
    )
    results["prefill_96k"] = r_96k
    print("[prefill_96k]", r_96k, flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
