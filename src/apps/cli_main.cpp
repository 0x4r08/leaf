#include "engine/engine.h"
#include "format/model.h"
#include "os/oom.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace leaf;

namespace {

struct Args {
    std::string model;
    std::string prompt;
    int n_predict = 32;
    int ctx = 4096;
    int threads = 0;
    float temperature = 0.0f;
    int top_k = 1;
    float top_p = 0.95f;
    bool tokenize = false;
    bool info = false;
    bool logits = false;
    bool trace = false;
    int expert_cache_mb = 0;
    bool gpu = true;
    int gpu_decode = -1;
    int vram_expert_cache_mb = 0;
    bool gpu_attn = false;
    bool display_prompt = true;
};

void usage() {
    std::printf(
        "usage: leaf -m MODEL [options]\n"
        "  -p, --prompt TEXT      prompt to continue\n"
        "  -n, --n-predict N      tokens to generate (default 32)\n"
        "  -c, --ctx N            context size (default 4096)\n"
        "  -t, --threads N        worker threads (default: all cores)\n"
        "      --temp T           sampling temperature (0 = greedy)\n"
        "      --top-k K          top-k filter (default 1)\n"
        "      --top-p P          nucleus threshold (default 0.95)\n"
        "      --tokenize         print prompt token ids and exit\n"
        "      --info             print model profile and exit\n"
        "      --logits           print top logits for the prompt and exit\n");
}

int32_t sample(const std::vector<float> & logits, float temperature, int top_k, float top_p,
               std::mt19937 & rng) {
    if (temperature <= 0.0f) {
        return int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    const int k = std::max(1, std::min<int>(top_k, int(logits.size())));
    std::vector<int32_t> order(logits.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = int32_t(i);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int32_t a, int32_t b) { return logits[size_t(a)] > logits[size_t(b)]; });
    std::vector<float> probs;
    probs.resize(size_t(k));
    const float mx = logits[size_t(order[0])];
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[size_t(i)] = std::exp((logits[size_t(order[size_t(i)])] - mx) / temperature);
        sum += probs[size_t(i)];
    }
    for (float & p : probs) p /= sum;
    if (top_p < 1.0f) {
        float acc = 0.0f;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            acc += probs[size_t(i)];
            if (acc >= top_p) { cut = i + 1; break; }
        }
        probs.resize(size_t(cut));
        float s = 0.0f;
        for (float p : probs) s += p;
        for (float & p : probs) p /= s;
    }
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    return order[size_t(dist(rng))];
}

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
        else if (a == "-p" || a == "--prompt") args.prompt = next();
        else if (a == "-n" || a == "--n-predict") args.n_predict = std::atoi(next().c_str());
        else if (a == "-c" || a == "--ctx") args.ctx = std::atoi(next().c_str());
        else if (a == "-t" || a == "--threads") args.threads = std::atoi(next().c_str());
        else if (a == "--temp" || a == "--temperature") args.temperature = float(std::atof(next().c_str()));
        else if (a == "--top-k") args.top_k = std::atoi(next().c_str());
        else if (a == "--top-p") args.top_p = float(std::atof(next().c_str()));
        else if (a == "--tokenize") args.tokenize = true;
        else if (a == "--info") args.info = true;
        else if (a == "--logits") args.logits = true;
        else if (a == "--trace") args.trace = true;
        else if (a == "--expert-cache-mb") args.expert_cache_mb = std::atoi(next().c_str());
        else if (a == "--no-expert-cache") args.expert_cache_mb = 0;
        else if (a == "--no-gpu") args.gpu = false;
        else if (a == "--gpu") args.gpu = true;
        else if (a == "--gpu-decode") args.gpu_decode = 1;
        else if (a == "--no-gpu-decode") args.gpu_decode = 0;
        else if (a == "--gpu-attn") args.gpu_attn = true;
        else if (a == "--vram-expert-cache-mb") args.vram_expert_cache_mb = std::atoi(next().c_str());
        else if (a == "--no-display-prompt") args.display_prompt = false;
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (args.model.empty()) {
        usage();
        return 2;
    }

    std::string error;
    auto model = format::Model::open(args.model, error);
    if (!model) {
        std::fprintf(stderr, "load error: %s\n", error.c_str());
        return 1;
    }
    const auto & hp = model->hparams();

    if (args.info) {
        std::printf("architecture=qwen35moe layers=%d trunk=%d nextn=%d embd=%d vocab=%d ctx=%d\n",
                    hp.n_layer, hp.n_layer_trunk, hp.n_layer_nextn, hp.n_embd, hp.n_vocab, hp.n_ctx_train);
        std::printf("heads=%d kv_heads=%d head_dim=%d experts=%d used=%d\n",
                    hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_expert, hp.n_expert_used);
        std::printf("expert_bytes=%llu\n", (unsigned long long)model->expert_bytes());
        return 0;
    }

    if (args.tokenize) {
        const auto ids = model->vocab().encode(args.prompt, false, true);
        for (size_t i = 0; i < ids.size(); ++i) {
            std::printf("%s%d", i ? " " : "", ids[i]);
        }
        std::printf("\n");
        return 0;
    }

    engine::Config cfg;
    cfg.ctx = args.ctx;
    cfg.threads = args.threads > 0 ? args.threads : os::default_thread_count();
    cfg.trace = args.trace;
    cfg.expert_cache_mb = args.expert_cache_mb;
    cfg.gpu = args.gpu;
    cfg.gpu_decode = args.gpu_decode;
    cfg.gpu_attn = args.gpu_attn;
    cfg.vram_expert_cache_mb = args.vram_expert_cache_mb;
    auto eng = engine::Engine::create(*model, cfg, error);
    if (!eng) {
        std::fprintf(stderr, "engine error: %s\n", error.c_str());
        return 1;
    }

    auto ids = model->vocab().encode(args.prompt, false, true);
    if (ids.empty()) {
        ids.push_back(model->vocab().bos_id());
    }

    if (args.logits) {
        eng->prefill(ids.data(), int(ids.size()), 0);
        const auto & logits = eng->logits();
        std::vector<int32_t> order(logits.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = int32_t(i);
        std::partial_sort(order.begin(), order.begin() + 10, order.end(), [&](int32_t a, int32_t b) {
            return logits[size_t(a)] > logits[size_t(b)];
        });
        std::printf("top:");
        for (int i = 0; i < 10; ++i) {
            std::printf(" %d:%.6f", order[size_t(i)], logits[size_t(order[size_t(i)])]);
        }
        std::printf("\n");
        const int32_t probes[] = {760, 6511, 314, 9338, 369, 198, 220, 15, 16, 17, 18,
                                  9419, 11, 0, 1814, 14556, 248045, 248046, 248044};
        for (int32_t id : probes) {
            std::printf("logit[%d]=%.6f\n", id, logits[size_t(id)]);
        }
        return 0;
    }

    const auto t0 = std::chrono::steady_clock::now();
    int32_t last = ids.back();
    int pos = 0;
    if (ids.size() > 1) {
        eng->prefill(ids.data(), int(ids.size()) - 1, 0);
        pos = int(ids.size()) - 1;
    }
    const auto t1 = std::chrono::steady_clock::now();

    std::vector<int32_t> generated;
    const int32_t eos = model->vocab().eos_id();
    std::mt19937 rng(12345);
    for (int i = 0; i < args.n_predict; ++i) {
        eng->eval(last, pos++);
        const int32_t next = sample(eng->logits(), args.temperature, args.top_k, args.top_p, rng);
        if (next == eos) {
            break;
        }
        generated.push_back(next);
        last = next;
        if (pos >= args.ctx) {
            break;
        }
    }
    const auto t2 = std::chrono::steady_clock::now();

    if (args.display_prompt) {
        std::printf("%s", args.prompt.c_str());
    }
    std::printf("%s", model->vocab().decode(generated).c_str());
    std::printf("\n");

    const double prefill_s = std::chrono::duration<double>(t1 - t0).count();
    const double decode_s = std::chrono::duration<double>(t2 - t1).count();
    const double n_prefill = double(ids.size() > 0 ? ids.size() - 1 : 0);
    const double n_decode = double(generated.size());
    std::fprintf(stderr, "prefill: %.2f tok/s (%.0f tokens), decode: %.2f tok/s (%.0f tokens)\n",
                 prefill_s > 0 ? n_prefill / prefill_s : 0.0, n_prefill,
                 decode_s > 0 ? n_decode / decode_s : 0.0, n_decode);
    return 0;
}
