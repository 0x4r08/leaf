#pragma once

#include <string>
#include <vector>

#include "format/model.h"
#include "memory/expert_cache.h"
#include "os/sched.h"

namespace leaf::engine {

struct Config {
    int ctx = 4096;
    int threads = 0;
    int n_gpu_layers = 0;
    bool enable_mtp = false;
    bool ssd_stream = false;
    int vram_limit_mb = 0;
    int ram_limit_mb = 0;
    std::string kv_type = "f16";
    int expert_cache_mb = 0;
    bool gpu = true;
    int gpu_decode = -1;
    bool gpu_attn = false;
    int vram_expert_cache_mb = 0;
    bool trace = false;
};

struct AttnCache {
    std::vector<uint16_t> k;
    std::vector<uint16_t> v;
    int len = 0;
};

struct GdnState {
    std::vector<float> s;     // [value_heads][state][state]
    std::vector<float> hist;  // [conv_dim][conv-1]
};

struct Workspace {
    std::vector<float> x;
    std::vector<float> h;
    std::vector<float> h2;
    std::vector<float> qg;
    std::vector<float> kfull;
    std::vector<float> vfull;
    std::vector<float> attn_ctx;
    std::vector<float> attn_proj;
    std::vector<float> qkv;
    std::vector<float> conv;
    std::vector<float> z;
    std::vector<float> gdn_raw;
    std::vector<float> gdn_y;
    std::vector<float> proj;
    std::vector<float> alpha;
    std::vector<float> beta;
    std::vector<float> gate;
    std::vector<float> beta_sig;
    std::vector<float> router;
    std::vector<float> moe;
    std::vector<float> shared;
    std::vector<float> gate_buf;
    std::vector<float> up_buf;
    std::vector<float> expert_out;
    std::vector<int32_t> top_idx;
    std::vector<float> top_p;
};

struct EngineState {
    const format::Model * model = nullptr;
    Config cfg;
    os::ThreadPool pool{1};
    Workspace ws;
    std::vector<AttnCache> attn;
    std::vector<GdnState> gdn;
    std::vector<int> attn_index;
    std::vector<int> gdn_index;
    memory::ExpertCache experts;
    int pos = 0;

    EngineState(const format::Model * m, const Config & c) : model(m), cfg(c), pool(c.threads) {}
};

void trace_buf(const char * tag, int layer, const float * v, int64_t n);

void prefill_trunk(EngineState & st, const int32_t * tokens, int count, float * last_norm);

void layer_attention(EngineState & st, const format::Layer & layer, int layer_index);
void layer_gdn(EngineState & st, const format::Layer & layer, int layer_index);
void layer_moe(EngineState & st, const format::Layer & layer, int layer_index,
               const float * input, float * output);

}  // namespace leaf::engine
