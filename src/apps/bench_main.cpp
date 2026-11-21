#include "engine/engine.h"
#include "format/model.h"
#include "os/oom.h"

#if defined(LEAF_CUDA)
#include "cuda/cuda_ctx.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

using namespace leaf;

namespace {

struct Args {
    std::string model;
    int ctx = 4096;
    int threads = 0;
    int prompt_tokens = 512;
    int gen_tokens = 16;
    int expert_cache_mb = 0;
    bool gpu = true;
    int gpu_decode = -1;
    int vram_expert_cache_mb = 0;
    bool gpu_attn = false;
    std::string json;
};

long read_status_kb(const char * key) {
    std::FILE * f = std::fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    long value = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, key, std::strlen(key)) == 0) {
            std::sscanf(line + std::strlen(key), "%ld", &value);
            break;
        }
    }
    std::fclose(f);
    return value;
}

const char * kSeed =
    "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "
    "How vexingly quick daft zebras jump! Sphinx of black quartz, judge my vow. "
    "A journey of a thousand miles begins with a single step. "
    "Measure twice, cut once. The early bird catches the worm. ";

}  // namespace

int main(int argc, char ** argv) {
    os::install_oom_guard(argc, argv);
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") args.model = next();
        else if (a == "-c" || a == "--ctx") args.ctx = std::atoi(next().c_str());
        else if (a == "-t" || a == "--threads") args.threads = std::atoi(next().c_str());
        else if (a == "--prompt-tokens") args.prompt_tokens = std::atoi(next().c_str());
        else if (a == "--gen-tokens") args.gen_tokens = std::atoi(next().c_str());
        else if (a == "--json") args.json = next();
        else if (a == "--expert-cache-mb") args.expert_cache_mb = std::atoi(next().c_str());
        else if (a == "--no-expert-cache") args.expert_cache_mb = 0;
        else if (a == "--no-gpu") args.gpu = false;
        else if (a == "--gpu") args.gpu = true;
        else if (a == "--gpu-decode") args.gpu_decode = 1;
        else if (a == "--gpu-attn") args.gpu_attn = true;
        else if (a == "--vram-expert-cache-mb") args.vram_expert_cache_mb = std::atoi(next().c_str());
        else if (a == "--ssd-stream" || a == "--no-ssd-stream") { /* mmap path only */ }
        else if (a == "-h" || a == "--help") {
            std::printf("usage: leaf-bench -m MODEL [--ctx N] [--prompt-tokens N] [--gen-tokens N]\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (args.model.empty()) {
        std::fprintf(stderr, "usage: leaf-bench -m MODEL\n");
        return 2;
    }

    std::string error;
    auto model = format::Model::open(args.model, error);
    if (!model) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    const auto & hp = model->hparams();

    engine::Config cfg;
    cfg.ctx = args.ctx;
    cfg.threads = args.threads > 0 ? args.threads : os::default_thread_count();
    cfg.expert_cache_mb = args.expert_cache_mb;
    cfg.gpu = args.gpu;
    cfg.gpu_decode = args.gpu_decode;
    cfg.gpu_attn = args.gpu_attn;
    cfg.vram_expert_cache_mb = args.vram_expert_cache_mb;
    auto eng = engine::Engine::create(*model, cfg, error);
    if (!eng) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }

    auto seed = model->vocab().encode(kSeed, false, false);
    std::vector<int32_t> prompt;
    prompt.reserve(size_t(args.prompt_tokens));
    while (int(prompt.size()) < args.prompt_tokens) {
        for (int32_t id : seed) {
            if (int(prompt.size()) >= args.prompt_tokens) break;
            prompt.push_back(id);
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    eng->prefill(prompt.data(), int(prompt.size()), 0);
    const auto t1 = std::chrono::steady_clock::now();

    std::vector<int32_t> generated;
    int32_t last = eng->argmax();
    int pos = int(prompt.size());
    for (int i = 0; i < args.gen_tokens && pos < args.ctx; ++i) {
        eng->eval(last, pos++);
        last = eng->argmax();
        generated.push_back(last);
    }
    const auto t2 = std::chrono::steady_clock::now();

    const double prefill_s = std::chrono::duration<double>(t1 - t0).count();
    const double decode_s = std::chrono::duration<double>(t2 - t1).count();
    const double ttft_ms = prefill_s * 1000.0;
    const double prefill_rate = args.prompt_tokens / std::max(1e-9, prefill_s);
    const double decode_rate = generated.empty() ? 0.0 : generated.size() / std::max(1e-9, decode_s);
    const long rss_kb = read_status_kb("VmRSS:");
    const long hwm_kb = read_status_kb("VmHWM:");

    int attn_layers = 0;
    for (int i = 0; i < hp.n_layer_trunk; ++i) {
        if (model->layers()[size_t(i)].full_attn) ++attn_layers;
    }
    const uint64_t kv_bytes = uint64_t(attn_layers) * 2ull * uint64_t(hp.attn_kv_dim()) *
                              uint64_t(args.ctx) * sizeof(uint16_t);

    std::printf("model=%s\n", args.model.c_str());
    std::printf("threads=%d ctx=%d prompt_tokens=%d gen_tokens=%d\n",
                cfg.threads, args.ctx, args.prompt_tokens, int(generated.size()));
    std::printf("prefill_tok_s=%.3f ttft_ms=%.1f decode_tok_s=%.3f\n",
                prefill_rate, ttft_ms, decode_rate);
    const auto & cache = eng->state().experts;
    const double hit_rate = cache.hits() + cache.misses() > 0
                                ? double(cache.hits()) / double(cache.hits() + cache.misses())
                                : 0.0;
    double vram_cache_hit = 0.0;
#if defined(LEAF_CUDA)
    if (cuda::gpu_context()) {
        const size_t h = cuda::gpu_context()->ecache_hits();
        const size_t m = cuda::gpu_context()->ecache_misses();
        vram_cache_hit = h + m > 0 ? double(h) / double(h + m) : 0.0;
    }
#endif
    std::printf("kv_bytes=%llu rss_mb=%.1f peak_rss_mb=%.1f expert_cache_mb=%.1f hit_rate=%.3f vram_cache_hit=%.3f\n",
                (unsigned long long)kv_bytes, rss_kb / 1024.0, hwm_kb / 1024.0,
                cache.bytes() / (1024.0 * 1024.0), hit_rate, vram_cache_hit);

    if (!args.json.empty()) {
        std::FILE * f = std::fopen(args.json.c_str(), "w");
        if (f) {
            std::fprintf(f,
                         "{\"model\":\"%s\",\"threads\":%d,\"ctx\":%d,\"prompt_tokens\":%d,"
                         "\"gen_tokens\":%d,\"prefill_tok_s\":%.3f,\"ttft_ms\":%.1f,"
                         "\"decode_tok_s\":%.3f,\"kv_bytes\":%llu,\"rss_mb\":%.1f,"
                         "\"peak_rss_mb\":%.1f}\n",
                         args.model.c_str(), cfg.threads, args.ctx, args.prompt_tokens,
                         int(generated.size()), prefill_rate, ttft_ms, decode_rate,
                         (unsigned long long)kv_bytes, rss_kb / 1024.0, hwm_kb / 1024.0);
            std::fclose(f);
        }
    }
    return 0;
}
