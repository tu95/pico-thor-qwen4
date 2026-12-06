#include "engine.cuh"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    fprintf(stderr,
        "Usage: %s --model DIR [options]\n"
        "  --model DIR            Raw HF Qwen4-35B-A3B-NVFP4 safetensors directory\n"
        "  --dflash2 DIR          Raw HF Qwen4-35B-A3B-Dflash2 directory (optional)\n"
        "  --lora DIR             Optional abliteration LoRA adapter dir or safetensors file\n"
        "  --no-dflash            Disable DFlash2 speculative decoding\n"
        "  --no-vision            Skip loading model.visual.* vision encoder weights\n"
        "  --dense-dtype bf16|fp8 Dense projection dtype in VRAM (default: bf16)\n"
        "  --kv-dtype fp8|bf16    QSA KV cache dtype (default: fp8)\n"
        "  --max-slots N          Max concurrent slots 1..4 (default: 4)\n"
        "  --max-context N        Max context per slot (default: 262144)\n"
        "  --test-kernels         Run sm_110a PTX kernel self-tests only\n"
        "  --test-vision PATH     Verify Vision Encoder BF16 parity vs Golden binary file (loads vision weights only)\n"
        "  --test-prefix-cache    Verify 100%% bit-exact GPU prefix cache (Tip + Anchor + Cancel-Resume)\n"
        "  --test-parity          Verify 100%% greedy token parity DFlash2 ON vs OFF\n"
        "  --test-batch4          Verify 4-way concurrent batched parity & measure agg tok/s\n"
        "  --profile              Print per-component CUDA event timing breakdown (prefill/T=1/T=8/DFlash2)\n"
        "  --prompt-ids CSV       Comma-separated prompt token IDs for --bench / --test-parity\n"
        "  --prompt-file PATH     File containing comma-separated prompt token IDs (for 24K-150K prompts)\n"
        "  --bench                Run generation benchmark and print tok/s + AL\n"
        "  --max-tokens N         Generation length for --bench (default: 128)\n"
        "  --serve-sock PATH      Listen on Unix domain socket (JSON-lines IPC for server.py)\n",
        prog);
}

std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    if (s.empty()) return out;
    out.reserve(s.size() / 6 + 16);
    const char* p = s.c_str();
    const char* end = p + s.size();
    while (p < end) {
        while (p < end && (*p == ',' || *p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
        if (p >= end) break;
        char* nxt = nullptr;
        long v = std::strtol(p, &nxt, 10);
        if (nxt == p) break;
        out.push_back((int32_t)v);
        p = nxt;
    }
    return out;
}

bool is_fd_disconnected(int fd) {
    if (fd < 0) return true;
    pollfd pfd{fd, POLLIN | POLLHUP | POLLERR, 0};
    int r = ::poll(&pfd, 1, 0);
    if (r < 0) return (errno != EINTR);
    if (r == 0) return false;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
    if (pfd.revents & POLLIN) {
        char ch = 0;
        ssize_t n = ::recv(fd, &ch, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

// Simple line-oriented IPC protocol over Unix socket for server.py:
// Request line:  REQ <req_id> <max_tokens> <temp> <top_p> <top_k> <seed> <stop_csv> <prompt_ids_csv>\n
// Response lines:
//   TOK <req_id> <token_id>\n
//   END <req_id> <prompt_toks> <comp_toks> <verify_steps> <prefill_ms> <decode_ms> <finish_reason>\n
// Health check: PING\n -> PONG\n
void set_nonblock(int fd) {
    int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
}

bool write_all_fd(int fd, const std::string& s) {
    const char* p = s.data();
    size_t rem = s.size();
    while (rem > 0) {
        ssize_t w = ::write(fd, p, rem);
        if (w > 0) {
            p += w;
            rem -= (size_t)w;
        } else if (w < 0 && (errno == EINTR)) {
            continue;
        } else if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd pfd{fd, POLLOUT, 0};
            if (::poll(&pfd, 1, 5000) <= 0) return false;
        } else {
            return false;
        }
    }
    return true;
}

struct QueuedReq {
    int fd = -1;
    std::string req_id;
    pico::SamplingParams sp;
    std::vector<int32_t> prompt_ids;
    std::vector<pico::VisionImageInput> images;
    std::vector<pico::CachedImageSpan> image_spans;
};

struct PendingClient {
    int fd = -1;
    std::string in_buf;
    bool awaiting_mm_payload = false;
    size_t expected_payload_bytes = 0;
    QueuedReq mm_req;
};

bool parse_mm_meta(const std::string& meta_str, int n_images,
                   std::vector<pico::VisionImageInput>& out_imgs,
                   size_t& out_payload_bytes) {
    out_imgs.clear();
    out_payload_bytes = 0;
    if (n_images == 0) return true;
    if (n_images < 0 || n_images > 64 || meta_str == "-") return false;

    size_t start = 0;
    for (int i = 0; i < n_images; ++i) {
        size_t semi = meta_str.find(';', start);
        std::string part = (semi == std::string::npos) ? meta_str.substr(start) : meta_str.substr(start, semi - start);
        int gt = 0, gh = 0, gw = 0;
        unsigned long long hash_v = 0;
        if (std::sscanf(part.c_str(), "%d,%d,%d,%llx", &gt, &gh, &gw, &hash_v) != 4) return false;
        if (gt <= 0 || gh <= 0 || gw <= 0 || (gh % pico::kVisMergeSize) != 0 || (gw % pico::kVisMergeSize) != 0) return false;
        pico::VisionImageInput img;
        img.grid_t = gt;
        img.grid_h = gh;
        img.grid_w = gw;
        img.content_hash = (uint64_t)hash_v;
        const size_t n_el = (size_t)gt * gh * gw * pico::kVisPatchDim;
        out_payload_bytes += n_el * sizeof(uint16_t);
        out_imgs.push_back(std::move(img));
        if (semi == std::string::npos) {
            if (i + 1 != n_images) return false;
        } else {
            start = semi + 1;
        }
    }
    return true;
}

int run_vision_golden_test(const std::string& model_path, const std::string& golden_path) {
    pico::ModelWeights weights;
    std::string err;
    if (!weights.load_vision_only(model_path, err)) {
        fprintf(stderr, "[test-vision] failed to load vision weights: %s\n", err.c_str());
        return 1;
    }

    std::ifstream ifs(golden_path, std::ios::binary);
    if (!ifs) {
        fprintf(stderr, "[test-vision] cannot open golden file: %s\n", golden_path.c_str());
        return 1;
    }
    auto read_u32 = [&](uint32_t& v) -> bool {
        return (bool)ifs.read(reinterpret_cast<char*>(&v), sizeof(v));
    };

    uint32_t magic = 0, n_cases = 0;
    if (!read_u32(magic) || magic != 0x50564731u || !read_u32(n_cases)) {
        fprintf(stderr, "[test-vision] invalid golden magic/header (got 0x%08x)\n", magic);
        return 1;
    }

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUBLAS_CHECK(cublasSetStream(cublas, stream));

    auto compare_vec = [](const char* stage, const std::vector<float>& ref, const std::vector<float>& got,
                          double min_cos) -> bool {
        if (ref.size() != got.size() || ref.empty()) {
            fprintf(stderr, "  [FAIL] %s size mismatch ref=%zu got=%zu\n", stage, ref.size(), got.size());
            return false;
        }
        double dot = 0.0, n1 = 0.0, n2 = 0.0, sum_abs = 0.0;
        float max_abs = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(got[i])) {
                fprintf(stderr, "  [FAIL] %s non-finite value at %zu\n", stage, i);
                return false;
            }
            float d = std::fabs(ref[i] - got[i]);
            max_abs = std::max(max_abs, d);
            sum_abs += d;
            dot += (double)ref[i] * (double)got[i];
            n1  += (double)ref[i] * (double)ref[i];
            n2  += (double)got[i] * (double)got[i];
        }
        double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-12);
        double mae = sum_abs / (double)ref.size();
        bool ok = (cos_sim >= min_cos);
        fprintf(stderr, "  [%s] %-16s | cos=%.6f  mae=%.5f  max_abs=%.5f  (n=%zu)\n",
                ok ? "PASS" : "FAIL", stage, cos_sim, mae, max_abs, ref.size());
        return ok;
    };

    bool all_ok = true;
    for (uint32_t ci = 0; ci < n_cases; ++ci) {
        uint32_t name_len = 0, n_images = 0, tot_patches = 0, tot_merged = 0;
        if (!read_u32(name_len)) { all_ok = false; break; }
        std::string cname(name_len, '\0');
        ifs.read(cname.data(), name_len);
        if (!read_u32(n_images)) { all_ok = false; break; }

        std::vector<pico::VisionImageInput> imgs(n_images);
        for (uint32_t ii = 0; ii < n_images; ++ii) {
            int32_t thw[3];
            ifs.read(reinterpret_cast<char*>(thw), sizeof(thw));
            imgs[ii].grid_t = thw[0];
            imgs[ii].grid_h = thw[1];
            imgs[ii].grid_w = thw[2];
        }
        if (!read_u32(tot_patches) || !read_u32(tot_merged)) { all_ok = false; break; }

        for (uint32_t ii = 0; ii < n_images; ++ii) {
            size_t n_el = (size_t)imgs[ii].num_patches() * pico::kVisPatchDim;
            imgs[ii].pixel_values_bf16.resize(n_el);
            ifs.read(reinterpret_cast<char*>(imgs[ii].pixel_values_bf16.data()),
                     (std::streamsize)(n_el * sizeof(uint16_t)));
        }

        std::vector<float> ref_patch((size_t)tot_patches * pico::kVisHidden);
        std::vector<float> ref_blk0((size_t)tot_patches * pico::kVisHidden);
        std::vector<float> ref_merged((size_t)tot_merged * pico::kHidden);
        ifs.read(reinterpret_cast<char*>(ref_patch.data()), (std::streamsize)(ref_patch.size() * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(ref_blk0.data()), (std::streamsize)(ref_blk0.size() * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(ref_merged.data()), (std::streamsize)(ref_merged.size() * sizeof(float)));
        if (!ifs) {
            fprintf(stderr, "[test-vision] truncated golden file at case %u (%s)\n", ci, cname.c_str());
            all_ok = false;
            break;
        }

        pico::GpuBuf d_out;
        pico::VisionDebugOutputs dbg;
        auto t0 = std::chrono::steady_clock::now();
        bool ran = pico::vision_encode_images(cublas, weights.vision, imgs, d_out, stream, &dbg);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[test-vision] Case %u/%u '%s': imgs=%u patches=%u merged=%u time=%.1fms\n",
                ci + 1, n_cases, cname.c_str(), n_images, tot_patches, tot_merged, ms);
        if (!ran) {
            all_ok = false;
            continue;
        }
        bool ok1 = compare_vec("after_patch_pos", ref_patch, dbg.after_patch_pos, 0.9999);
        bool ok2 = compare_vec("after_block0",    ref_blk0,  dbg.after_block0,    0.9995);
        bool ok3 = compare_vec("merged_out",      ref_merged, dbg.merged_out,     0.9990);
        if (!ok1 || !ok2 || !ok3) all_ok = false;
    }

    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
    fprintf(stderr, "[test-vision] %s\n", all_ok ? "ALL CASES PASS" : "FAILED");
    return all_ok ? 0 : 2;
}

struct RunningJob {
    int fd = -1;
    std::string req_id;
    bool client_dead = false;
    pico::Engine::ActiveSession sess;
};

int run_unix_daemon(pico::Engine& eng, const std::string& sock_path) {
    ::signal(SIGPIPE, SIG_IGN);
    ::unlink(sock_path.c_str());
    int sfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); return 1; }
    set_nonblock(sfd);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        perror("bind");
        ::close(sfd);
        return 1;
    }
    if (::listen(sfd, 64) < 0) {
        perror("listen");
        ::close(sfd);
        return 1;
    }
    fprintf(stderr, "[pico-qwen4] Continuous-batching IPC daemon listening on %s (max_slots=%d)\n",
            sock_path.c_str(), eng.config().max_slots);

    std::vector<PendingClient> pending;
    std::deque<QueuedReq> queue;
    std::vector<std::unique_ptr<RunningJob>> running;
    char rbuf[65536];

    const int ctx_margin = (eng.config().enable_dflash && eng.weights().dflash2.loaded) ? pico::kDfBlock : 1;

    auto poll_sockets_and_cancels = [&](bool allow_block) {
        std::vector<pollfd> pfds;
        pfds.reserve(1 + pending.size());
        pfds.push_back(pollfd{sfd, POLLIN, 0});
        for (const auto& c : pending) pfds.push_back(pollfd{c.fd, POLLIN, 0});

        const int timeout_ms = (allow_block && running.empty() && queue.empty()) ? -1 : 0;
        int nready = ::poll(pfds.data(), pfds.size(), timeout_ms);
        if (nready > 0) {
            if (pfds[0].revents & POLLIN) {
                while (true) {
                    int cfd = ::accept(sfd, nullptr, nullptr);
                    if (cfd < 0) break;
                    set_nonblock(cfd);
                    pending.push_back(PendingClient{cfd, {}});
                }
            }
            for (size_t i = 0; i < pfds.size() - 1; ++i) {
                if (!(pfds[i + 1].revents & (POLLIN | POLLHUP | POLLERR))) continue;
                PendingClient& c = pending[i];
                bool eof = false;
                while (true) {
                    ssize_t r = ::read(c.fd, rbuf, sizeof(rbuf));
                    if (r > 0) {
                        c.in_buf.append(rbuf, (size_t)r);
                    } else if (r == 0) {
                        eof = true;
                        break;
                    } else {
                        if (errno == EINTR) continue;
                        if (errno != EAGAIN && errno != EWOULDBLOCK) eof = true;
                        break;
                    }
                }
                if (!c.awaiting_mm_payload) {
                    size_t nl = c.in_buf.find('\n');
                    if (nl != std::string::npos) {
                        std::string line = c.in_buf.substr(0, nl);
                        if (!line.empty() && line.back() == '\r') line.pop_back();
                        c.in_buf.erase(0, nl + 1);
                        if (line == "PING") {
                            write_all_fd(c.fd, "PONG\n");
                            ::close(c.fd);
                            c.fd = -1;
                        } else if (line.rfind("REQ ", 0) == 0) {
                            std::istringstream iss(line.substr(4));
                            QueuedReq qr;
                            std::string stop_csv, prompt_csv;
                            if (!(iss >> qr.req_id >> qr.sp.max_tokens >> qr.sp.temperature
                                      >> qr.sp.top_p >> qr.sp.top_k >> qr.sp.seed >> stop_csv >> prompt_csv)) {
                                write_all_fd(c.fd, "ERR bad_request\n");
                                ::close(c.fd);
                                c.fd = -1;
                            } else {
                                if (stop_csv != "-") qr.sp.stop_token_ids = parse_csv_ids(stop_csv);
                                qr.prompt_ids = parse_csv_ids(prompt_csv);
                                if (qr.prompt_ids.empty()) {
                                    write_all_fd(c.fd, "ERR empty_prompt\n");
                                    ::close(c.fd);
                                    c.fd = -1;
                                } else if ((int)qr.prompt_ids.size() + ctx_margin >= eng.config().max_context) {
                                    char ebuf[160];
                                    int n = std::snprintf(ebuf, sizeof(ebuf),
                                                          "ERR context_length_exceeded prompt=%zu max_context=%d\n",
                                                          qr.prompt_ids.size(), eng.config().max_context - ctx_margin);
                                    write_all_fd(c.fd, std::string(ebuf, (size_t)n));
                                    ::close(c.fd);
                                    c.fd = -1;
                                } else {
                                    qr.fd = c.fd;
                                    c.fd = -1; // ownership transferred to queue
                                    queue.push_back(std::move(qr));
                                }
                            }
                        } else if (line.rfind("REQ_MM ", 0) == 0) {
                            std::istringstream iss(line.substr(7));
                            QueuedReq qr;
                            std::string stop_csv, meta_str, prompt_csv;
                            int n_images = 0;
                            size_t payload_bytes = 0;
                            if (!(iss >> qr.req_id >> qr.sp.max_tokens >> qr.sp.temperature
                                      >> qr.sp.top_p >> qr.sp.top_k >> qr.sp.seed >> stop_csv
                                      >> n_images >> meta_str >> prompt_csv) ||
                                !parse_mm_meta(meta_str, n_images, qr.images, payload_bytes)) {
                                write_all_fd(c.fd, "ERR bad_mm_request\n");
                                ::close(c.fd);
                                c.fd = -1;
                            } else if (n_images > 0 && !eng.weights().vision.loaded) {
                                write_all_fd(c.fd, "ERR vision_not_loaded\n");
                                ::close(c.fd);
                                c.fd = -1;
                            } else {
                                if (stop_csv != "-") qr.sp.stop_token_ids = parse_csv_ids(stop_csv);
                                qr.prompt_ids = parse_csv_ids(prompt_csv);
                                if (qr.prompt_ids.empty()) {
                                    write_all_fd(c.fd, "ERR empty_prompt\n");
                                    ::close(c.fd);
                                    c.fd = -1;
                                } else if ((int)qr.prompt_ids.size() + ctx_margin >= eng.config().max_context) {
                                    char ebuf[160];
                                    int n = std::snprintf(ebuf, sizeof(ebuf),
                                                          "ERR context_length_exceeded prompt=%zu max_context=%d\n",
                                                          qr.prompt_ids.size(), eng.config().max_context - ctx_margin);
                                    write_all_fd(c.fd, std::string(ebuf, (size_t)n));
                                    ::close(c.fd);
                                    c.fd = -1;
                                } else {
                                    std::vector<int32_t> tmp_p3d, tmp_idx, tmp_rd;
                                    std::string lerr;
                                    if (n_images > 0 &&
                                        !pico::Engine::build_multimodal_layout(qr.prompt_ids, qr.images,
                                                                               tmp_p3d, tmp_idx, tmp_rd,
                                                                               qr.image_spans, lerr)) {
                                        write_all_fd(c.fd, "ERR bad_mm_layout " + lerr + "\n");
                                        ::close(c.fd);
                                        c.fd = -1;
                                    } else {
                                        c.awaiting_mm_payload = true;
                                        c.expected_payload_bytes = payload_bytes;
                                        c.mm_req = std::move(qr);
                                    }
                                }
                            }
                        } else {
                            write_all_fd(c.fd, "ERR unknown_cmd\n");
                            ::close(c.fd);
                            c.fd = -1;
                        }
                    } else if (eof) {
                        ::close(c.fd);
                        c.fd = -1;
                    }
                }
                if (c.fd >= 0 && c.awaiting_mm_payload) {
                    if (c.in_buf.size() >= c.expected_payload_bytes) {
                        size_t off = 0;
                        for (auto& img : c.mm_req.images) {
                            size_t n_el = (size_t)img.num_patches() * pico::kVisPatchDim;
                            size_t n_b  = n_el * sizeof(uint16_t);
                            img.pixel_values_bf16.resize(n_el);
                            std::memcpy(img.pixel_values_bf16.data(), c.in_buf.data() + off, n_b);
                            off += n_b;
                        }
                        c.in_buf.clear();
                        c.in_buf.shrink_to_fit();
                        c.mm_req.fd = c.fd;
                        c.fd = -1;
                        c.awaiting_mm_payload = false;
                        queue.push_back(std::move(c.mm_req));
                    } else if (eof) {
                        ::close(c.fd);
                        c.fd = -1;
                    }
                }
            }
            for (size_t i = 0; i < pending.size(); ) {
                if (pending[i].fd < 0) pending.erase(pending.begin() + (ptrdiff_t)i);
                else ++i;
            }
        }

        // Sweep disconnected queued clients immediately before admitting!
        for (size_t i = 0; i < queue.size(); ) {
            if (is_fd_disconnected(queue[i].fd)) {
                fprintf(stderr, "[pico-qwen4] req=%s cancelled_in_queue prompt=%zu\n",
                        queue[i].req_id.c_str(), queue[i].prompt_ids.size());
                ::close(queue[i].fd);
                queue.erase(queue.begin() + (ptrdiff_t)i);
            } else {
                ++i;
            }
        }

        // Sweep disconnected running jobs IMMEDIATELY (kills zombie prefills & decodes within <0.4s!)
        for (size_t i = 0; i < running.size(); ) {
            RunningJob& j = *running[i];
            if (j.client_dead || is_fd_disconnected(j.fd)) {
                j.client_dead = true;
                int pf_done = j.sess.prefill_off;
                eng.cancel_session(j.sess);
                fprintf(stderr, "[pico-qwen4] req=%s slot=%d cancelled prompt=%d cached=%d prefill_done=%d comp=%d\n",
                        j.req_id.c_str(), j.sess.slot_id, j.sess.stats.prompt_tokens,
                        j.sess.stats.cached_tokens, pf_done, j.sess.stats.completion_tokens);
                ::close(j.fd);
                eng.free_slot(j.sess.slot_id);
                running.erase(running.begin() + (ptrdiff_t)i);
            } else {
                ++i;
            }
        }
    };

    auto reap_done = [&]() {
        for (size_t i = 0; i < running.size(); ) {
            if (running[i]->sess.phase == pico::Engine::ActiveSession::Phase::DONE) {
                RunningJob& j = *running[i];
                if (!j.client_dead) {
                    char ebuf[256];
                    int n = std::snprintf(ebuf, sizeof(ebuf), "END %s %d %d %d %.2f %.2f %s %d\n",
                                          j.req_id.c_str(), j.sess.stats.prompt_tokens,
                                          j.sess.stats.completion_tokens, j.sess.stats.verify_steps,
                                          j.sess.stats.prefill_ms, j.sess.stats.decode_ms,
                                          j.sess.stats.finish_reason.c_str(),
                                          j.sess.stats.cached_tokens);
                    write_all_fd(j.fd, std::string(ebuf, (size_t)n));
                }
                fprintf(stderr, "[pico-qwen4] req=%s slot=%d prompt=%d cached=%d comp=%d pf=%.1fms dec=%.1fms fin=%s\n",
                        j.req_id.c_str(), j.sess.slot_id, j.sess.stats.prompt_tokens,
                        j.sess.stats.cached_tokens, j.sess.stats.completion_tokens,
                        j.sess.stats.prefill_ms, j.sess.stats.decode_ms,
                        j.client_dead ? "client_closed" : j.sess.stats.finish_reason.c_str());
                ::close(j.fd);
                eng.free_slot(j.sess.slot_id);
                running.erase(running.begin() + (ptrdiff_t)i);
            } else {
                ++i;
            }
        }
    };

    while (true) {
        // 1) Poll sockets, accept requests, answer PING immediately, & abort any disconnected clients!
        poll_sockets_and_cancels(/*allow_block=*/true);

        // 2) Admit queued requests up to max_slots using prefix-aware slot selection!
        while (!queue.empty() && (int)running.size() < eng.config().max_slots) {
            QueuedReq qr = std::move(queue.front());
            queue.pop_front();
            int sid = eng.alloc_slot_for_prompt(qr.prompt_ids, qr.image_spans.empty() ? nullptr : &qr.image_spans);
            if (sid < 0) {
                queue.push_front(std::move(qr));
                break;
            }

            auto job = std::make_unique<RunningJob>();
            job->fd = qr.fd;
            job->req_id = std::move(qr.req_id);
            job->sess.prompt_ids = std::move(qr.prompt_ids);
            job->sess.images     = std::move(qr.images);
            job->sess.params     = std::move(qr.sp);
            RunningJob* raw_job = job.get();
            job->sess.on_token = [raw_job](int32_t tok) -> bool {
                char buf[128];
                int n = std::snprintf(buf, sizeof(buf), "TOK %s %d\n", raw_job->req_id.c_str(), tok);
                if (!write_all_fd(raw_job->fd, std::string(buf, (size_t)n))) {
                    raw_job->client_dead = true;
                    return false;
                }
                return true;
            };
            eng.start_session(job->sess, sid, /*allow_prefix_cache=*/true);
            running.push_back(std::move(job));
        }

        if (running.empty()) continue;

        // 3) Fair SRPT Prefill: finish tiny remaining prefills (<=512 tok, e.g. cache hits!) immediately,
        //    then advance ONE chunk of the prefill with the SHORTEST remaining tokens (no HoL starvation)!
        bool has_dec = false;
        for (auto& j : running) {
            if (j->sess.phase == pico::Engine::ActiveSession::Phase::DECODE) has_dec = true;
        }
        bool did_big_prefill = false;
        RunningJob* srpt_job = nullptr;
        int srpt_rem = INT32_MAX;
        for (auto& j : running) {
            if (j->sess.phase == pico::Engine::ActiveSession::Phase::PREFILL) {
                int rem = (int)j->sess.prompt_ids.size() - j->sess.prefill_off;
                if (rem <= 512) {
                    eng.step_prefill_chunk(j->sess, /*allow_ple_prefetch=*/false, has_dec);
                } else if (rem < srpt_rem) {
                    srpt_rem = rem;
                    srpt_job = j.get();
                }
            }
        }
        if (srpt_job) {
            eng.step_prefill_chunk(srpt_job->sess, /*allow_ple_prefetch=*/(running.size() == 1), has_dec);
            did_big_prefill = true;
        }

        reap_done();

        // 4) Run batched decode steps across ALL active DECODE slots (B = 1..max_slots).
        //    When a big prefill ran alongside active decodes, grant up to 4 decode steps (~100ms)
        //    so streaming users keep ~25-35 tok/s instead of stalling during another user's 160K prefill!
        const int max_dec_steps = did_big_prefill ? 4 : 1;
        for (int ds = 0; ds < max_dec_steps; ++ds) {
            if (ds > 0) {
                poll_sockets_and_cancels(/*allow_block=*/false);
            }
            std::vector<pico::Engine::ActiveSession*> decs;
            decs.reserve(running.size());
            for (auto& j : running) {
                if (j->sess.phase == pico::Engine::ActiveSession::Phase::DECODE) {
                    decs.push_back(&j->sess);
                }
            }
            if (decs.empty()) break;
            eng.step_decode_batch(decs);
            reap_done();
        }
    }
    ::close(sfd);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    pico::EngineConfig cfg;
    bool test_kernels = false;
    bool test_prefix  = false;
    bool test_parity  = false;
    bool test_batch4  = false;
    bool do_bench     = false;
    bool do_profile   = false;
    int max_tokens    = 128;
    std::string prompt_csv;
    std::string prompt_file;
    std::string serve_sock;
    std::string test_vision_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "missing arg for %s\n", f); std::exit(1); }
            return argv[++i];
        };
        if (a == "--model")            cfg.target_dir = need("--model");
        else if (a == "--dflash2")     cfg.dflash2_dir = need("--dflash2");
        else if (a == "--lora")        cfg.lora_dir = need("--lora");
        else if (a == "--no-dflash")   cfg.enable_dflash = false;
        else if (a == "--no-vision")   cfg.enable_vision = false;
        else if (a == "--dense-dtype") {
            std::string v = need("--dense-dtype");
            cfg.dense_dtype = (v == "fp8") ? pico::DenseDType::FP8 : pico::DenseDType::BF16;
        } else if (a == "--kv-dtype") {
            std::string v = need("--kv-dtype");
            cfg.kv_dtype = (v == "bf16") ? pico::KvDType::BF16 : pico::KvDType::FP8;
        }
        else if (a == "--max-slots")    cfg.max_slots = std::stoi(need("--max-slots"));
        else if (a == "--max-context")  cfg.max_context = std::stoi(need("--max-context"));
        else if (a == "--test-kernels") test_kernels = true;
        else if (a == "--test-vision")  test_vision_path = need("--test-vision");
        else if (a == "--test-prefix-cache") test_prefix = true;
        else if (a == "--test-parity")  test_parity = true;
        else if (a == "--test-batch4")  test_batch4 = true;
        else if (a == "--profile")      do_profile = true;
        else if (a == "--bench")        do_bench = true;
        else if (a == "--max-tokens")   max_tokens = std::stoi(need("--max-tokens"));
        else if (a == "--prompt-ids")   prompt_csv = need("--prompt-ids");
        else if (a == "--prompt-file")  prompt_file = need("--prompt-file");
        else if (a == "--serve-sock")   serve_sock = need("--serve-sock");
        else { print_usage(argv[0]); return 1; }
    }

    if (test_kernels && cfg.target_dir.empty()) {
        pico::Engine dummy;
        return dummy.run_kernel_selftests() ? 0 : 1;
    }

    if (cfg.target_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    if (!test_vision_path.empty()) {
        return run_vision_golden_test(cfg.target_dir, test_vision_path);
    }

    pico::Engine eng;
    if (test_kernels && !eng.run_kernel_selftests()) return 1;

    std::string err;
    if (!eng.init(cfg, err)) {
        fprintf(stderr, "[pico-qwen4] init failed: %s\n", err.c_str());
        return 1;
    }

    if (!prompt_file.empty()) {
        std::ifstream ifs(prompt_file);
        if (!ifs) { fprintf(stderr, "cannot open --prompt-file %s\n", prompt_file.c_str()); return 1; }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        prompt_csv = oss.str();
    }

    if (do_profile) {
        eng.run_profile(2048);
        return 0;
    }

    if (test_prefix) {
        return eng.run_prefix_cache_selftest() ? 0 : 2;
    }

    if (test_parity) {
        // Real Qwen4 ChatML prompt ("What is 17 * 23? Answer briefly.")
        std::vector<int32_t> pids = prompt_csv.empty()
            ? std::vector<int32_t>{248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
                                   248045, 846, 198, 3710, 369, 220, 16, 22, 348, 220, 17, 18, 30, 21134, 25899, 13, 248046, 198,
                                   248045, 74455, 198, 248068, 198, 198, 248069, 198, 198}
            : parse_csv_ids(prompt_csv);
        pico::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = max_tokens;

        std::vector<int32_t> toks_on, toks_off;
        eng.set_dflash_enabled(false);
        auto st_off = eng.generate_one(0, pids, sp, [&](int32_t t) { toks_off.push_back(t); return true; });
        fprintf(stderr, "[parity] DFlash2 OFF: %d toks in %.1f ms (%.1f tok/s)\n",
                st_off.completion_tokens, st_off.decode_ms,
                std::max(0, st_off.completion_tokens - 1) / std::max(st_off.decode_ms / 1000.0, 1e-6));

        eng.set_dflash_enabled(true);
        auto st_on = eng.generate_one(0, pids, sp, [&](int32_t t) { toks_on.push_back(t); return true; });
        fprintf(stderr, "[parity] DFlash2 ON : %d toks in %.1f ms (%.1f tok/s, AL=%.2f)\n",
                st_on.completion_tokens, st_on.decode_ms,
                std::max(0, st_on.completion_tokens - 1) / std::max(st_on.decode_ms / 1000.0, 1e-6),
                (double)st_on.completion_tokens / std::max(st_on.verify_steps, 1));

        int n_match = 0;
        size_t n_cmp = std::min(toks_on.size(), toks_off.size());
        for (size_t i = 0; i < n_cmp; ++i) {
            if (toks_on[i] == toks_off[i]) ++n_match;
            else {
                fprintf(stderr, "  MISMATCH at pos %zu: off=%d vs on=%d\n", i, toks_off[i], toks_on[i]);
                break;
            }
        }
        bool pass = (toks_on == toks_off);
        fprintf(stderr, "[parity] %s (%d/%zu exact greedy tokens matched)\n",
                pass ? "PASS 100% BIT-EXACT" : "FAIL", n_match, toks_off.size());
        return pass ? 0 : 2;
    }

    if (test_batch4) {
        // 4 DISTINCT prompts to verify 100% cross-slot isolation & measure real 4-way batched throughput!
        std::vector<std::vector<int32_t>> prompts = {
            {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
             248045, 846, 198, 7985, 264, 10815, 315, 264, 4888, 297, 13027, 13, 248046, 198,
             248045, 74455, 198, 248068, 198, 198, 248069, 198, 198},
            {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
             248045, 846, 198, 7985, 264, 10815, 315, 264, 4888, 297, 6235, 13, 248046, 198,
             248045, 74455, 198, 248068, 198, 198, 248069, 198, 198},
            {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
             248045, 846, 198, 3710, 369, 220, 16, 22, 348, 220, 17, 18, 30, 21134, 25899, 13, 248046, 198,
             248045, 74455, 198, 248068, 198, 198, 248069, 198, 198},
            {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
             248045, 846, 198, 14924, 1265, 264, 4888, 297, 2997, 264, 5960, 13, 248046, 198,
             248045, 74455, 198, 248068, 198, 198, 248069, 198, 198},
        };
        pico::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = max_tokens;

        // 1) Reference solo outputs
        std::vector<std::vector<int32_t>> ref_toks(4);
        for (int i = 0; i < 4; ++i) {
            eng.generate_one(0, prompts[i], sp, [&](int32_t t) { ref_toks[i].push_back(t); return true; });
        }

        // 2) True 4-way batched concurrent run!
        std::vector<pico::Engine::BatchReq> breqs(4);
        std::vector<std::vector<int32_t>> got_toks(4);
        for (int i = 0; i < 4; ++i) {
            breqs[i].prompt_ids = prompts[i];
            breqs[i].params = sp;
            breqs[i].on_token = [&, i](int32_t t) { got_toks[i].push_back(t); return true; };
        }
        auto t0 = std::chrono::steady_clock::now();
        eng.run_concurrent_batch(breqs);
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        int tot_toks = 0;
        bool all_exact = true;
        for (int i = 0; i < 4; ++i) {
            tot_toks += breqs[i].stats.completion_tokens;
            bool ok = (got_toks[i] == ref_toks[i]);
            if (!ok) {
                all_exact = false;
                size_t mm = 0;
                while (mm < got_toks[i].size() && mm < ref_toks[i].size() && got_toks[i][mm] == ref_toks[i][mm]) ++mm;
                fprintf(stderr, "  [batch4] slot %d DIFF at pos %zu (ref=%zu got=%zu)\n",
                        i, mm, ref_toks[i].size(), got_toks[i].size());
            } else {
                fprintf(stderr, "  [batch4] slot %d EXACT (%zu/%zu toks, AL=%.2f)\n",
                        i, got_toks[i].size(), ref_toks[i].size(),
                        (double)breqs[i].stats.completion_tokens / std::max(breqs[i].stats.verify_steps, 1));
            }
        }
        fprintf(stderr, "[batch4] %s | wall=%.2fs tot_toks=%d agg=%.1f tok/s\n",
                all_exact ? "PASS 4/4 100% BIT-EXACT" : "FAIL", wall_s, tot_toks, tot_toks / std::max(wall_s, 1e-6));
        return all_exact ? 0 : 2;
    }

    if (do_bench) {
        std::vector<int32_t> pids = prompt_csv.empty()
            ? std::vector<int32_t>{248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
                                   248045, 846, 198, 3710, 369, 220, 16, 22, 348, 220, 17, 18, 30, 21134, 25899, 13, 248046, 198,
                                   248045, 74455, 198, 248068, 198, 198, 248069, 198, 198}
            : parse_csv_ids(prompt_csv);
        pico::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = max_tokens;
        int runs = (std::getenv("PICO_BENCH_RUNS") != nullptr) ? std::max(1, std::atoi(std::getenv("PICO_BENCH_RUNS"))) : 1;
        for (int r = 0; r < runs; ++r) {
            std::vector<int32_t> out_ids;
            auto st = eng.generate_one(0, pids, sp, [&](int32_t t) { out_ids.push_back(t); return true; });
            double pf_tps  = st.prompt_tokens / std::max(st.prefill_ms / 1000.0, 1e-6);
            double dec_tps = std::max(0, st.completion_tokens - 1) / std::max(st.decode_ms / 1000.0, 1e-6);
            double al      = (double)st.completion_tokens / std::max(st.verify_steps, 1);
            printf("BENCH[run=%d] prompt=%d comp=%d steps=%d AL=%.3f prefill_ms=%.1f (%.1f tok/s) decode_ms=%.1f (%.1f tok/s) finish=%s\n",
                   r, st.prompt_tokens, st.completion_tokens, st.verify_steps, al,
                   st.prefill_ms, pf_tps, st.decode_ms, dec_tps, st.finish_reason.c_str());
            if (r + 1 == runs) {
                printf("TOKENS:");
                for (size_t i = 0; i < out_ids.size(); ++i) printf("%s%d", i ? "," : " ", out_ids[i]);
                printf("\n");
            }
        }
        return 0;
    }

    if (!serve_sock.empty()) {
        return run_unix_daemon(eng, serve_sock);
    }

    return 0;
}
