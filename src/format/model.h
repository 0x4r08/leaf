#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "format/gguf.h"
#include "format/vocab.h"

namespace leaf::format {

struct Hparams {
    int n_layer = 0;
    int n_layer_trunk = 0;
    int n_layer_nextn = 0;
    int n_embd = 0;
    int n_vocab = 0;
    int n_ctx_train = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    int n_ff_exp = 0;
    int n_ff_shexp = 0;
    int full_attn_interval = 4;
    int n_rot = 0;
    int rope_sections[4] = {0, 0, 0, 0};
    float rope_base = 1.0e7f;
    float eps = 1.0e-6f;

    int ssm_conv = 0;
    int ssm_group = 0;
    int ssm_inner = 0;
    int ssm_state = 0;
    int ssm_dt_rank = 0;

    bool is_recurrent(int layer) const {
        return layer < n_layer_trunk && ((layer + 1) % full_attn_interval != 0);
    }
    int gdn_key_dim() const { return ssm_group * ssm_state; }
    int gdn_value_dim() const { return ssm_inner; }
    int gdn_conv_dim() const { return 2 * gdn_key_dim() + gdn_value_dim(); }
    int attn_q_dim() const { return n_head * head_dim * 2; }
    int attn_kv_dim() const { return n_head_kv * head_dim; }
    int attn_out_dim() const { return n_head * head_dim; }
};

struct TensorRef {
    const TensorInfo * info = nullptr;
    const uint8_t * data = nullptr;
    TensorType type = TensorType::F32;
    mutable void * device = nullptr;  // optional FP16 copy in VRAM

    bool valid() const { return info != nullptr; }
    const uint8_t * row(uint64_t index) const {
        const uint64_t rows = info->element_count() / info->dims[0];
        (void)rows;
        return data + index * tensor_type_row_bytes(type, info->dims[0]);
    }
};

struct Layer {
    bool full_attn = false;
    bool nextn = false;

    TensorRef attn_norm;
    TensorRef post_attn_norm;

    TensorRef wq;
    TensorRef wk;
    TensorRef wv;
    TensorRef wo;
    TensorRef q_norm;
    TensorRef k_norm;

    TensorRef wqkv;
    TensorRef wgate;
    TensorRef conv1d;
    TensorRef ssm_dt;
    TensorRef ssm_a;
    TensorRef ssm_beta;
    TensorRef ssm_alpha;
    TensorRef ssm_norm;
    TensorRef ssm_out;

    TensorRef router;
    TensorRef gate_exps;
    TensorRef up_exps;
    TensorRef down_exps;
    TensorRef router_shexp;
    TensorRef gate_shexp;
    TensorRef up_shexp;
    TensorRef down_shexp;

    TensorRef eh_proj;
    TensorRef enorm;
    TensorRef hnorm;
    TensorRef shared_head_norm;
};

class Model {
public:
    static std::unique_ptr<Model> open(const std::string & path, std::string & error);

    const Hparams & hparams() const { return hp_; }
    const Vocab & vocab() const { return vocab_; }
    const GgufFile & file() const { return *file_; }
    const std::vector<Layer> & layers() const { return layers_; }

    const TensorRef & token_embd() const { return token_embd_; }
    const TensorRef & output_norm() const { return output_norm_; }
    const TensorRef & output() const { return output_; }

    // Bytes of all routed expert tensors, used by the residency planner.
    uint64_t expert_bytes() const { return expert_bytes_; }

private:
    Model() = default;
    TensorRef bind(const std::string & name, std::vector<uint64_t> expected_dims, bool required,
                   std::string & error);

    std::unique_ptr<GgufFile> file_;
    Hparams hp_;
    Vocab vocab_;
    std::vector<Layer> layers_;
    TensorRef token_embd_;
    TensorRef output_norm_;
    TensorRef output_;
    uint64_t expert_bytes_ = 0;
};

}  // namespace leaf::format
