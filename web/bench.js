"use strict";
/* Built-in sparkDash-inspired Decode & Prefill Benchmark Runner for pico-thor-qwen4.
   Runs directly in the browser against /v1/chat/completions, /tokenize, and /flush_cache
   so live speed charts, GPU load, and Slots update in real time while benchmarking. */
(function () {
  const STORAGE_KEY = "pico-qwen4-bench-history-v1";
  const MAX_HISTORY = 20;

  const CONCURRENCY_OPTIONS = [1, 2, 3, 4, 6, 8, 16];
  const PREFILL_SIZES_DEFAULT = [4096, 8192, 16384, 32768, 65536, 131072, 262144];
  const START_CTX_PRESETS = [0, 4096, 16384, 32768, 65536, 131072];

  const CODE_TAIL =
    "Output only Python source. No comments, no docstrings, no markdown fences. " +
    "Then add tests and the helpers this needs. Keep writing code.";

  // Distinct tasks per concurrent stream so prompts never share a prefix-cache block.
  const CODE_TASKS = [
    ["binary_search", "def binary_search(nums, target) -> int: index of target in a sorted list, or -1."],
    ["merge_sort", "def merge_sort(nums) -> list: stable sort of a list of ints, returning a new list."],
    ["lru_cache", "class LRUCache: get(key) and put(key, value) with a fixed capacity, evicting least recently used."],
    ["token_bucket", "class TokenBucket: allow(n) consumes n tokens refilled at a fixed rate, else returns False."],
    ["ring_buffer", "class RingBuffer: push and pop over a fixed-capacity array, raising on overflow and underflow."],
    ["dijkstra", "def dijkstra(graph, src) -> dict: shortest path weights from src on a non-negative weighted graph."],
    ["edit_distance", "def edit_distance(a, b) -> int: Levenshtein distance between two strings."],
    ["semver_cmp", "def semver_cmp(a, b) -> int: compare dotted numeric versions, negative if a < b."],
    ["url_parse", "def url_parse(url) -> dict: scheme, host, port, path, and query pairs. No extra libraries."],
    ["json_pointer", "def json_pointer(doc, pointer) -> object: follow an RFC 6901 pointer, or None if missing."],
    ["glob_match", "def glob_match(pattern, text) -> bool: * and ? wildcards, no character classes."],
    ["csv_parse", "def csv_parse(text) -> list: rows of fields, honoring double-quoted commas and escaped quotes."],
    ["rle", "def rle_encode(s) -> str and rle_decode(s) -> str: run-length encoding of single-byte runs."],
    ["top_k", "def top_k(nums, k) -> list: the k largest ints, unordered, using a bounded heap."],
    ["interval_merge", "def merge_intervals(spans) -> list: merge overlapping [start, end] pairs."],
    ["topo_sort", "def topo_sort(nodes, edges) -> list: a valid order, or None if the graph has a cycle."],
  ].map(([name, spec]) => `${name}\n${spec}\n${CODE_TAIL}`);

  const STRUCTURED_PROMPT =
    "Count from 1 to 200. Output only the numbers, separated by spaces. No other text.";
  const PROSE_PROMPT =
    "Write a detailed step-by-step explanation of how a hash map works, " +
    "including collision handling, resizing, and time complexity. Be thorough.";
  const JSON_PROMPT =
    "Emit only a JSON array of fake GPU metrics rows. Each object needs host, gpuIndex, utilPct, tempC, memUsedMb. " +
    "Invent many rows. No markdown. Keep expanding the array.";

  const FILLER_UNIT =
    "Unified memory bandwidth and sparse attention indexing determine long-context throughput on modern Blackwell GPUs. " +
    "Each chunk updates recurrent state and selects top-k sparse blocks deterministically without losing precision. ";

  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
  const t = (k, p) => (window.BTI18N ? window.BTI18N.t(k, p) : k);

  function fmtSize(n) {
    if (!n) return t("bench.empty");
    if (n >= 1048576) return `${+(n / 1048576).toFixed(1)}M`;
    if (n >= 1024) return `${Math.round(n / 1024)}K`;
    return String(n);
  }

  function parseSize(raw, maxCtx) {
    const m = /^(\d+(?:\.\d+)?)\s*([km])?$/i.exec(String(raw || "").trim());
    if (!m) return null;
    const u = (m[2] || "").toLowerCase();
    const n = Math.round(Number(m[1]) * (u === "m" ? 1048576 : u === "k" ? 1024 : 1));
    if (!Number.isFinite(n) || n < 256 || n > maxCtx) return null;
    return n;
  }

  function fmtTtft(ms) {
    if (!Number.isFinite(ms) || ms <= 0) return "-";
    return ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`;
  }

  function fmtTime(ts) {
    const d = new Date(ts);
    const p2 = x => String(x).padStart(2, "0");
    return `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`;
  }

  function authHeaders() {
    let k = "";
    try { k = sessionStorage.getItem("basalt.key") || ""; } catch (_) {}
    return {
      "Content-Type": "application/json",
      ...(k ? { Authorization: `Bearer ${k}` } : {}),
    };
  }

  function loadHistory() {
    try {
      const arr = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      return Array.isArray(arr) ? arr : [];
    } catch (_) {
      return [];
    }
  }

  function saveHistory(arr) {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(arr.slice(0, MAX_HISTORY))); } catch (_) {}
  }

  const state = {
    mounted: false,
    root: null,
    serverModel: "qwen4-35b-a3b",
    maxSlots: 4,
    maxContext: 262144,

    mode: "decode", // "decode" | "prefill"
    // Decode config
    concurrency: [1, 2, 4, 8],
    promptType: "code", // "code" | "structured" | "prose" | "json"
    maxTokens: 256,
    temperature: 0,
    thinking: false,
    startCtx: 0,
    flushCache: true,

    // Prefill config
    prefillOptions: [...PREFILL_SIZES_DEFAULT],
    prefillSizes: [4096, 16384, 65536],

    // Active / displayed run
    running: false,
    abortCtrl: null,
    statusText: "",
    liveText: "",
    progressPct: 0,
    activeJob: null,
    history: loadHistory(),
    copiedUntil: 0,
  };

  if (state.history.length && !state.activeJob) {
    state.activeJob = state.history[0];
  }

  async function apiFlushCache(signal) {
    try {
      await fetch("flush_cache", { method: "POST", headers: authHeaders(), body: "{}", signal });
    } catch (_) {}
  }

  async function apiTokenCount(text, signal) {
    const r = await fetch("tokenize", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({ prompt: text, add_special_tokens: false }),
      signal,
    });
    if (!r.ok) return Math.ceil(text.length / 4);
    const j = await r.json();
    return j.count || Math.ceil(text.length / 4);
  }

  async function buildCalibratedPrompt(targetTokens, nonceTag, tailInstruction, signal) {
    const unitToks = Math.max(1, await apiTokenCount(FILLER_UNIT, signal));
    const head = `[bench-${nonceTag}] `;
    const effectiveTarget = Math.min(targetTokens, Math.max(256, state.maxContext - 128));
    const headTailToks = (await apiTokenCount(head + "\n" + tailInstruction, signal)) + 32; // ChatML overhead margin
    const need = Math.max(1, effectiveTarget - headTailToks);
    const reps = Math.max(1, Math.floor(need / unitToks));
    return head + FILLER_UNIT.repeat(reps) + "\n" + tailInstruction;
  }

  function decodePromptFor(type, streamIdx, runId) {
    if (type === "code") {
      return CODE_TASKS[streamIdx % CODE_TASKS.length];
    }
    const base = type === "structured" ? STRUCTURED_PROMPT : type === "prose" ? PROSE_PROMPT : JSON_PROMPT;
    return streamIdx === 0 ? base : `[stream-${runId}-${streamIdx + 1}]\n${base}`;
  }

  // Stream a single chat completion and return exact timings + token counts.
  async function runOneStream(prompt, opts, signal, onTokenDelta) {
    const t0 = performance.now();
    let firstTokTs = null;
    let streamedChunks = 0;
    let usage = null;
    let timings = null;

    const body = {
      model: state.serverModel,
      messages: [{ role: "user", content: prompt }],
      max_tokens: opts.maxTokens,
      temperature: opts.temperature,
      enable_thinking: opts.thinking,
      stream: true,
      stream_options: { include_usage: true },
    };

    const res = await fetch("v1/chat/completions", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok || !res.body) {
      let msg = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        msg = j.error?.message || msg;
      } catch (_) {}
      throw new Error(msg);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        pending += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = pending.indexOf("\n\n")) >= 0) {
          const frame = pending.slice(0, idx);
          pending = pending.slice(idx + 2);
          for (const line of frame.split("\n")) {
            if (!line.startsWith("data:")) continue;
            const raw = line.slice(5).trim();
            if (!raw || raw === "[DONE]") continue;
            let obj;
            try { obj = JSON.parse(raw); } catch (_) { continue; }
            if (obj.usage) usage = obj.usage;
            if (obj.timings) timings = obj.timings;
            const delta = obj.choices?.[0]?.delta;
            if (delta && (delta.content || delta.reasoning_content)) {
              if (firstTokTs === null) firstTokTs = performance.now();
              streamedChunks += 1;
              if (onTokenDelta) onTokenDelta(1);
            }
          }
        }
      }
    } finally {
      try { await reader.cancel(); } catch (_) {}
      reader.releaseLock();
    }

    const endTs = performance.now();
    const ttftMs = firstTokTs !== null ? firstTokTs - t0 : endTs - t0;
    const compTokens = usage?.completion_tokens ?? streamedChunks;
    const promptTokens = usage?.prompt_tokens ?? 0;
    const cachedTokens = usage?.prompt_tokens_details?.cached_tokens ?? timings?.cache_n ?? 0;
    const decodeMs = timings?.predicted_ms > 0 ? timings.predicted_ms : Math.max(1, endTs - (firstTokTs ?? t0));
    const decodeTps = timings?.predicted_per_second > 0
      ? timings.predicted_per_second
      : (compTokens > 1 ? (compTokens - 1) / (decodeMs / 1000) : 0);
    const promptMs = timings?.prompt_ms > 0 ? timings.prompt_ms : ttftMs;
    const computedPrompt = Math.max(0, promptTokens - cachedTokens);
    const prefillTps = timings?.prompt_per_second > 0
      ? timings.prompt_per_second
      : (computedPrompt > 0 && promptMs > 0 ? computedPrompt / (promptMs / 1000) : 0);

    return {
      t0,
      firstTokTs: firstTokTs ?? endTs,
      endTs,
      ttftMs,
      promptTokens,
      cachedTokens,
      compTokens,
      decodeMs,
      decodeTps,
      promptMs,
      prefillTps,
      verifySteps: timings?.verify_steps || 0,
    };
  }

  async function startDecodeRun() {
    const levels = [...state.concurrency].sort((a, b) => a - b);
    if (!levels.length) return;
    const ctrl = new AbortController();
    state.abortCtrl = ctrl;
    state.running = true;
    state.progressPct = 0;

    const runId = Math.random().toString(16).slice(2, 8);
    const job = {
      id: `dec-${Date.now()}`,
      kind: "decode",
      model: state.serverModel,
      startedAt: Date.now(),
      status: "running",
      config: {
        concurrency: levels,
        promptType: state.promptType,
        maxTokens: state.maxTokens,
        temperature: state.temperature,
        thinking: state.thinking,
        startCtx: state.startCtx,
      },
      results: [],
    };
    state.activeJob = job;
    render();

    try {
      for (let wi = 0; wi < levels.length; wi++) {
        if (ctrl.signal.aborted) break;
        const c = levels[wi];
        if (state.flushCache) {
          state.statusText = t("bench.flushing");
          state.liveText = "";
          renderResultsOnly();
          await apiFlushCache(ctrl.signal);
        }

        // Prepare distinct prompts for all c streams
        const prompts = [];
        for (let s = 0; s < c; s++) {
          const base = decodePromptFor(state.promptType, s, `${runId}-${c}`);
          if (state.startCtx > 0) {
            state.statusText = t("bench.sizing", { label: `×${c} (${fmtSize(state.startCtx)})` });
            renderResultsOnly();
            prompts.push(await buildCalibratedPrompt(state.startCtx, `${runId}-${c}-${s}`, base, ctrl.signal));
          } else {
            prompts.push(base);
          }
        }

        state.statusText = t("bench.runningWave", { label: `×${c}`, done: wi + 1, total: levels.length });
        let liveToks = 0;
        let liveFirstTs = null;
        let lastPaint = 0;
        const onTok = n => {
          liveToks += n;
          const now = performance.now();
          if (liveFirstTs === null) liveFirstTs = now;
          if (now - lastPaint > 160) {
            lastPaint = now;
            const dt = Math.max(0.05, (now - liveFirstTs) / 1000);
            state.liveText = t("bench.liveAgg", { rate: (liveToks / dt).toFixed(1), toks: liveToks });
            renderResultsOnly();
          }
        };

        const settled = await Promise.allSettled(
          prompts.map(p => runOneStream(p, {
            maxTokens: state.maxTokens,
            temperature: state.temperature,
            thinking: state.thinking,
          }, ctrl.signal, onTok))
        );

        const ok = settled.filter(x => x.status === "fulfilled").map(x => x.value);
        const fail = settled.filter(x => x.status === "rejected");

        if (ok.length > 0) {
          const totalComp = ok.reduce((a, x) => a + x.compTokens, 0);
          const minFirst = Math.min(...ok.map(x => x.firstTokTs));
          const maxEnd = Math.max(...ok.map(x => x.endTs));
          const wallDecS = Math.max(0.05, (maxEnd - minFirst) / 1000);
          const aggTps = c === 1 ? ok[0].decodeTps : totalComp / wallDecS;
          const meanStreamTps = ok.reduce((a, x) => a + x.decodeTps, 0) / ok.length;
          const meanTtftMs = ok.reduce((a, x) => a + x.ttftMs, 0) / ok.length;
          const totalSteps = ok.reduce((a, x) => a + x.verifySteps, 0);
          const al = totalSteps > 0 ? totalComp / totalSteps : 0;
          const ctxToks = Math.round(ok.reduce((a, x) => a + x.promptTokens, 0) / ok.length);
          job.results.push({
            concurrency: c,
            streamsOk: ok.length,
            streamsFailed: fail.length,
            aggregateDecodeTps: aggTps,
            meanDecodeTps: meanStreamTps,
            meanTtftMs,
            totalCompletionTokens: totalComp,
            contextTokens: state.startCtx > 0 ? ctxToks : 0,
            al,
            error: fail.length ? String(fail[0].reason?.message || fail[0].reason) : null,
          });
        } else {
          job.results.push({
            concurrency: c,
            streamsOk: 0,
            streamsFailed: fail.length,
            aggregateDecodeTps: 0,
            meanDecodeTps: 0,
            meanTtftMs: 0,
            totalCompletionTokens: 0,
            contextTokens: 0,
            al: 0,
            error: String(fail[0]?.reason?.message || "failed"),
          });
        }

        state.progressPct = Math.round(((wi + 1) / levels.length) * 100);
        state.liveText = "";
        renderResultsOnly();
      }
      job.status = ctrl.signal.aborted ? "cancelled" : "completed";
    } catch (e) {
      job.status = ctrl.signal.aborted ? "cancelled" : "failed";
      job.error = String(e?.message || e);
    } finally {
      job.finishedAt = Date.now();
      state.running = false;
      state.abortCtrl = null;
      state.statusText = "";
      state.liveText = "";
      if (job.results.length) {
        state.history = [job, ...state.history.filter(x => x.id !== job.id)].slice(0, MAX_HISTORY);
        saveHistory(state.history);
      }
      render();
    }
  }

  async function startPrefillRun() {
    const sizes = [...state.prefillSizes].filter(n => n <= state.maxContext).sort((a, b) => a - b);
    if (!sizes.length) return;
    const ctrl = new AbortController();
    state.abortCtrl = ctrl;
    state.running = true;
    state.progressPct = 0;

    const runId = Math.random().toString(16).slice(2, 8);
    const job = {
      id: `pre-${Date.now()}`,
      kind: "prefill",
      model: state.serverModel,
      startedAt: Date.now(),
      status: "running",
      config: { sizes },
      results: [],
    };
    state.activeJob = job;
    render();

    try {
      for (let i = 0; i < sizes.length; i++) {
        if (ctrl.signal.aborted) break;
        const sz = sizes[i];
        state.statusText = t("bench.flushing");
        state.liveText = "";
        renderResultsOnly();
        await apiFlushCache(ctrl.signal);

        state.statusText = t("bench.sizing", { label: fmtSize(sz) });
        renderResultsOnly();
        const prompt = await buildCalibratedPrompt(sz, `${runId}-${sz}`, "Reply with just OK.", ctrl.signal);

        state.statusText = t("bench.runningWave", { label: fmtSize(sz), done: i + 1, total: sizes.length });
        const tWave = performance.now();
        const timer = setInterval(() => {
          const elapsed = ((performance.now() - tWave) / 1000).toFixed(1);
          state.liveText = `${fmtSize(sz)} · ${elapsed}s`;
          renderResultsOnly();
        }, 250);

        try {
          const r = await runOneStream(prompt, {
            maxTokens: 4,
            temperature: 0,
            thinking: false,
          }, ctrl.signal);
          job.results.push({
            targetTokens: sz,
            promptTokens: r.promptTokens,
            cachedTokens: r.cachedTokens,
            ttftMs: r.ttftMs,
            promptMs: r.promptMs,
            prefillTps: r.prefillTps,
            error: null,
          });
        } catch (e) {
          if (ctrl.signal.aborted) break;
          job.results.push({
            targetTokens: sz,
            promptTokens: 0,
            cachedTokens: 0,
            ttftMs: 0,
            promptMs: 0,
            prefillTps: 0,
            error: String(e?.message || e),
          });
        } finally {
          clearInterval(timer);
        }

        state.progressPct = Math.round(((i + 1) / sizes.length) * 100);
        state.liveText = "";
        renderResultsOnly();
      }
      job.status = ctrl.signal.aborted ? "cancelled" : "completed";
    } catch (e) {
      job.status = ctrl.signal.aborted ? "cancelled" : "failed";
      job.error = String(e?.message || e);
    } finally {
      job.finishedAt = Date.now();
      state.running = false;
      state.abortCtrl = null;
      state.statusText = "";
      state.liveText = "";
      if (job.results.length) {
        state.history = [job, ...state.history.filter(x => x.id !== job.id)].slice(0, MAX_HISTORY);
        saveHistory(state.history);
      }
      render();
    }
  }

  function buildShareText(job) {
    if (!job || !job.results || !job.results.length) return "";
    if (job.kind === "decode") {
      const cfg = job.config || {};
      const ctx = cfg.startCtx ? `, ctx=${fmtSize(cfg.startCtx)}` : "";
      const head = `${job.model} | decode tok/s (${cfg.promptType}, max=${cfg.maxTokens}, T=${cfg.temperature}, think=${cfg.thinking ? "on" : "off"}${ctx}):`;
      const lines = job.results.map(r => {
        if (r.streamsOk > 0) {
          const al = r.al > 0 ? ` · AL ${r.al.toFixed(2)}` : "";
          return `×${r.concurrency}  ${r.aggregateDecodeTps.toFixed(1)} agg  ${r.meanDecodeTps.toFixed(1)}/str  · TTFT ${fmtTtft(r.meanTtftMs)}${al}`;
        }
        return `×${r.concurrency}  failed — ${r.error || "error"}`;
      });
      return [head, "", ...lines].join("\n");
    }
    const head = `${job.model} | prefill tok/s (cold, cache flushed):`;
    const lines = job.results.map(r => {
      const lbl = fmtSize(r.targetTokens);
      if (r.error || !(r.prefillTps > 0)) return `${lbl}  failed — ${r.error || "no rate"}`;
      return `${lbl}  ${r.prefillTps.toFixed(1)} tok/s  · TTFT ${fmtTtft(r.ttftMs)}  · ${r.promptTokens.toLocaleString()} tok`;
    });
    return [head, "", ...lines].join("\n");
  }

  function copyText(txt) {
    if (!txt) return;
    const mark = () => {
      state.copiedUntil = Date.now() + 2000;
      renderResultsOnly();
      setTimeout(() => renderResultsOnly(), 2100);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(mark).catch(() => fallbackCopy(txt, mark));
    } else {
      fallbackCopy(txt, mark);
    }
  }

  function fallbackCopy(txt, done) {
    const ta = document.createElement("textarea");
    ta.value = txt;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); } catch (_) {}
    ta.remove();
    done();
  }

  function renderResultsHtml() {
    const job = state.activeJob;
    let statusBar = "";
    if (state.running) {
      statusBar = `<div class="bn-stat run"><span>${esc(state.statusText)}</span><b>${esc(state.liveText)}</b></div>`
        + `<div class="bn-prog"><i style="width:${state.progressPct}%"></i></div>`;
    } else if (job) {
      const stLabel = job.status === "completed" ? t("bench.completed") : job.status === "cancelled" ? t("bench.cancelled") : t("bench.failed");
      const meta = job.kind === "decode"
        ? `${job.config.promptType} · max ${job.config.maxTokens} · T=${job.config.temperature}${job.config.thinking ? " · think" : ""}${job.config.startCtx ? ` · ctx ${fmtSize(job.config.startCtx)}` : ""}`
        : `${(job.config.sizes || []).map(fmtSize).join(" / ")}`;
      const copied = Date.now() < state.copiedUntil;
      statusBar = `<div class="bn-stat"><span>${esc(stLabel)} · ${esc(meta)}</span>`
        + `<button type="button" class="bn-btn" id="bn-copy">${esc(copied ? t("bench.copied") : t("bench.copy"))}</button></div>`;
    }

    if (!job || !job.results || !job.results.length) {
      return statusBar + `<div class="empty">${esc(t("bench.noRuns"))}</div>`;
    }

    if (job.kind === "decode") {
      const maxRate = Math.max(1, ...job.results.map(r => r.aggregateDecodeTps || 0));
      const cards = job.results.map(r => {
        const failed = r.streamsOk === 0;
        const pct = failed ? 0 : Math.max(3, Math.round((r.aggregateDecodeTps / maxRate) * 100));
        const alHtml = r.al > 0 ? `<span>AL <strong>${r.al.toFixed(2)}</strong></span>` : "";
        const ctxHtml = r.contextTokens > 0 ? `<span>ctx <strong>${fmtSize(r.contextTokens)}</strong></span>` : "";
        return `<article class="bn-card${failed ? " fail" : ""}">`
          + `<div class="bn-card-top">`
          + `<div class="bn-load"><span class="bn-badge">×${r.concurrency}</span><div class="bn-facts">`
          + `${ctxHtml}<span>${esc(t("bench.ttft"))} <strong>${fmtTtft(r.meanTtftMs)}</strong></span>`
          + `<span><strong>${r.streamsOk}/${r.streamsOk + r.streamsFailed}</strong> ${esc(t("bench.streams"))}</span>${alHtml}`
          + `</div></div>`
          + `<div class="bn-speeds">`
          + `<div class="bn-met"><span>${esc(t("bench.aggregate"))}</span><b class="hot">${failed ? "-" : r.aggregateDecodeTps.toFixed(1)}<small>tok/s</small></b></div>`
          + `<div class="bn-met"><span>${esc(t("bench.perStream"))}</span><b>${failed ? "-" : r.meanDecodeTps.toFixed(1)}<small>tok/s</small></b></div>`
          + `</div></div>`
          + (failed ? `<div class="bn-hint" style="color:var(--err)">${esc(r.error || "failed")}</div>` : `<div class="bn-bar"><i style="width:${pct}%"></i></div>`)
          + `</article>`;
      }).join("");
      return statusBar + `<div class="bn-list">${cards}</div>`;
    }

    const maxPre = Math.max(1, ...job.results.map(r => r.prefillTps || 0));
    const cards = job.results.map(r => {
      const failed = Boolean(r.error) || !(r.prefillTps > 0);
      const pct = failed ? 0 : Math.max(3, Math.round((r.prefillTps / maxPre) * 100));
      return `<article class="bn-card${failed ? " fail" : ""}">`
        + `<div class="bn-card-top">`
        + `<div class="bn-load"><span class="bn-badge">${esc(fmtSize(r.targetTokens))}</span><div class="bn-facts">`
        + `<span><strong>${r.promptTokens ? r.promptTokens.toLocaleString() : "-"}</strong> tok</span>`
        + `<span>cached <strong>${r.cachedTokens || 0}</strong></span>`
        + `</div></div>`
        + `<div class="bn-speeds">`
        + `<div class="bn-met"><span>${esc(t("bench.prefillRate"))}</span><b class="hot">${failed ? "-" : r.prefillTps.toFixed(1)}<small>tok/s</small></b></div>`
        + `<div class="bn-met"><span>${esc(t("bench.ttft"))}</span><b>${fmtTtft(r.ttftMs)}</b></div>`
        + `</div></div>`
        + (failed ? `<div class="bn-hint" style="color:var(--err)">${esc(r.error || "failed")}</div>` : `<div class="bn-bar"><i style="width:${pct}%"></i></div>`)
        + `</article>`;
    }).join("");
    return statusBar + `<div class="bn-list">${cards}</div>`;
  }

  function renderResultsOnly() {
    if (!state.root) return;
    const box = state.root.querySelector("#bn-res");
    if (!box) return;
    const st = box.scrollTop;
    box.innerHTML = renderResultsHtml();
    box.scrollTop = st;
    const copyBtn = box.querySelector("#bn-copy");
    if (copyBtn) copyBtn.onclick = () => copyText(buildShareText(state.activeJob));
  }

  function renderHistoryHtml() {
    const rows = state.history.map(h => {
      const peak = h.kind === "decode"
        ? Math.max(0, ...(h.results || []).map(r => r.aggregateDecodeTps || 0))
        : Math.max(0, ...(h.results || []).map(r => r.prefillTps || 0));
      const label = h.kind === "decode"
        ? `×${(h.config?.concurrency || []).join(",")}`
        : (h.config?.sizes || []).map(fmtSize).join(",");
      const active = state.activeJob && state.activeJob.id === h.id;
      return `<button type="button" class="bn-hrow" data-hid="${esc(h.id)}" aria-current="${active}">`
        + `<div class="bn-hrow-top"><span>${fmtTime(h.startedAt)} · ${h.kind === "decode" ? "DEC" : "PRE"}</span><b>${peak > 0 ? `${peak.toFixed(1)} tok/s` : "-"}</b></div>`
        + `<div class="bn-hrow-sub">${esc(label)}</div></button>`;
    }).join("");
    return `<h3>${esc(t("bench.history"))} <span>${state.history.length}</span></h3>`
      + (rows || `<div class="qnone">-</div>`)
      + (state.history.length ? `<button type="button" class="bn-btn" id="bn-clear-hist" style="margin-top:6px">${esc(t("bench.clearHistory"))}</button>` : "");
  }

  function render() {
    const root = state.root;
    if (!root) return;
    const dis = state.running ? " disabled" : "";

    let cfgBody = "";
    if (state.mode === "decode") {
      const cChips = CONCURRENCY_OPTIONS.map(c => {
        const on = state.concurrency.includes(c);
        return `<button type="button" class="bn-chip" data-c="${c}" aria-pressed="${on}"${dis}>×${c}</button>`;
      }).join("");
      const ctxChips = START_CTX_PRESETS.filter(n => n === 0 || n <= state.maxContext - 1024).map(n => {
        const on = state.startCtx === n;
        return `<button type="button" class="bn-chip" data-sctx="${n}" aria-pressed="${on}"${dis}>${esc(fmtSize(n))}</button>`;
      }).join("");
      const overSlots = state.concurrency.some(c => c > state.maxSlots);
      cfgBody = `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.concurrency"))}</span><div class="bn-chips">${cChips}</div>`
        + (overSlots ? `<span class="bn-hint">${esc(t("bench.queueNote", { slots: state.maxSlots }))}</span>` : "")
        + `</div>`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-ptype">${esc(t("bench.promptType"))}</label>`
        + `<select class="bn-sel" id="bn-ptype"${dis}>`
        + `<option value="code"${state.promptType === "code" ? " selected" : ""}>${esc(t("bench.typeCode"))}</option>`
        + `<option value="structured"${state.promptType === "structured" ? " selected" : ""}>${esc(t("bench.typeStructured"))}</option>`
        + `<option value="prose"${state.promptType === "prose" ? " selected" : ""}>${esc(t("bench.typeProse"))}</option>`
        + `<option value="json"${state.promptType === "json" ? " selected" : ""}>${esc(t("bench.typeJson"))}</option>`
        + `</select></div>`
        + `<div class="bn-row2">`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-maxtok">${esc(t("bench.maxTokens"))}</label><input class="bn-in" id="bn-maxtok" type="number" min="32" max="4096" step="32" value="${state.maxTokens}"${dis}></div>`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-temp">${esc(t("bench.temperature"))}</label><input class="bn-in" id="bn-temp" type="number" min="0" max="2" step="0.1" value="${state.temperature}"${dis}></div>`
        + `</div>`
        + `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.startCtx"))}</span><div class="bn-chips">${ctxChips}</div></div>`
        + `<div class="bn-row2">`
        + `<label class="bn-check"><input type="checkbox" id="bn-think"${state.thinking ? " checked" : ""}${dis}><span>${esc(t("bench.thinking"))}</span></label>`
        + `<label class="bn-check"><input type="checkbox" id="bn-flush"${state.flushCache ? " checked" : ""}${dis}><span>${esc(t("bench.flushCache"))}</span></label>`
        + `</div>`;
    } else {
      const sChips = state.prefillOptions.map(sz => {
        const fits = sz <= state.maxContext;
        const on = fits && state.prefillSizes.includes(sz);
        return `<button type="button" class="bn-chip" data-psz="${sz}" aria-pressed="${on}"${!fits || state.running ? " disabled" : ""}>${esc(fmtSize(sz))}</button>`;
      }).join("");
      cfgBody = `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.contextSizes"))}</span><div class="bn-chips">${sChips}</div></div>`
        + `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.customSize"))}</span>`
        + `<div class="bn-custom"><input class="bn-in" id="bn-custom-sz" type="text" placeholder="e.g. 96k, 200k"${dis}>`
        + `<button type="button" class="bn-btn" id="bn-add-sz"${dis}>${esc(t("bench.add"))}</button></div></div>`;
    }

    const canRun = state.mode === "decode" ? state.concurrency.length > 0 : state.prefillSizes.length > 0;
    const actionBtn = state.running
      ? `<button type="button" class="bn-btn danger" id="bn-cancel">${esc(t("bench.cancel"))}</button>`
      : `<button type="button" class="bn-btn primary" id="bn-run"${canRun ? "" : " disabled"}>${esc(t("bench.run"))}</button>`;

    root.innerHTML = `<div class="bn">`
      + `<div class="bn-cfg">`
      + `<div class="bn-mode" role="group">`
      + `<button type="button" data-mode="decode" aria-pressed="${state.mode === "decode"}"${dis}>${esc(t("bench.decode"))}</button>`
      + `<button type="button" data-mode="prefill" aria-pressed="${state.mode === "prefill"}"${dis}>${esc(t("bench.prefill"))}</button>`
      + `</div>`
      + cfgBody
      + `<div class="bn-acts">${actionBtn}</div>`
      + `</div>`
      + `<div class="bn-res" id="bn-res">${renderResultsHtml()}</div>`
      + `<aside class="bn-hist" id="bn-hist">${renderHistoryHtml()}</aside>`
      + `</div>`;

    // Wire events cleanly
    root.querySelectorAll("[data-mode]").forEach(b => {
      b.onclick = () => { if (!state.running) { state.mode = b.dataset.mode; render(); } };
    });
    root.querySelectorAll("[data-c]").forEach(b => {
      b.onclick = () => {
        const c = Number(b.dataset.c);
        state.concurrency = state.concurrency.includes(c)
          ? state.concurrency.filter(x => x !== c)
          : [...state.concurrency, c].sort((a, b) => a - b);
        render();
      };
    });
    root.querySelectorAll("[data-sctx]").forEach(b => {
      b.onclick = () => { state.startCtx = Number(b.dataset.sctx); render(); };
    });
    root.querySelectorAll("[data-psz]").forEach(b => {
      b.onclick = () => {
        const sz = Number(b.dataset.psz);
        state.prefillSizes = state.prefillSizes.includes(sz)
          ? state.prefillSizes.filter(x => x !== sz)
          : [...state.prefillSizes, sz].sort((a, b) => a - b);
        render();
      };
    });
    const pt = root.querySelector("#bn-ptype");
    if (pt) pt.onchange = () => { state.promptType = pt.value; };
    const mt = root.querySelector("#bn-maxtok");
    if (mt) mt.onchange = () => { state.maxTokens = Math.max(32, Math.min(4096, Math.round(Number(mt.value) || 256))); mt.value = state.maxTokens; };
    const tp = root.querySelector("#bn-temp");
    if (tp) tp.onchange = () => { state.temperature = Math.max(0, Math.min(2, Number(tp.value) || 0)); tp.value = state.temperature; };
    const th = root.querySelector("#bn-think");
    if (th) th.onchange = () => { state.thinking = th.checked; };
    const fl = root.querySelector("#bn-flush");
    if (fl) fl.onchange = () => { state.flushCache = fl.checked; };

    const addCustom = () => {
      const inp = root.querySelector("#bn-custom-sz");
      if (!inp) return;
      const n = parseSize(inp.value, state.maxContext);
      if (!n) return;
      if (!state.prefillOptions.includes(n)) state.prefillOptions = [...state.prefillOptions, n].sort((a, b) => a - b);
      if (!state.prefillSizes.includes(n)) state.prefillSizes = [...state.prefillSizes, n].sort((a, b) => a - b);
      render();
    };
    const addBtn = root.querySelector("#bn-add-sz");
    if (addBtn) addBtn.onclick = addCustom;
    const custInp = root.querySelector("#bn-custom-sz");
    if (custInp) custInp.onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); addCustom(); } };

    const runBtn = root.querySelector("#bn-run");
    if (runBtn) runBtn.onclick = () => (state.mode === "decode" ? startDecodeRun() : startPrefillRun());
    const cancelBtn = root.querySelector("#bn-cancel");
    if (cancelBtn) cancelBtn.onclick = () => state.abortCtrl?.abort();
    const copyBtn = root.querySelector("#bn-copy");
    if (copyBtn) copyBtn.onclick = () => copyText(buildShareText(state.activeJob));
    const clearBtn = root.querySelector("#bn-clear-hist");
    if (clearBtn) clearBtn.onclick = () => {
      state.history = [];
      saveHistory([]);
      if (!state.running) state.activeJob = null;
      render();
    };
    root.querySelectorAll("[data-hid]").forEach(b => {
      b.onclick = () => {
        if (state.running) return;
        const found = state.history.find(x => x.id === b.dataset.hid);
        if (found) { state.activeJob = found; render(); }
      };
    });
  }

  window.PICO_BENCH = {
    isRunning: () => state.running,
    sync: snapshot => {
      if (!snapshot) return;
      const eng = snapshot.engine || {};
      if (eng.model) state.serverModel = eng.model;
      if (eng.max_slots) state.maxSlots = eng.max_slots;
      if (eng.max_context) state.maxContext = eng.max_context;
    },
    mount: (el, snapshot) => {
      window.PICO_BENCH.sync(snapshot);
      state.root = el;
      if (!state.mounted) {
        state.mounted = true;
        render();
      }
    },
  };
})();
