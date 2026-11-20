#include "format/model.h"

#include <algorithm>
#include <cstdio>

namespace leaf::format {

namespace {

std::string blk(int layer, const char * suffix) {
    return "blk." + std::to_string(layer) + "." + suffix;
}

bool dims_match(const TensorInfo & info, const std::vector<uint64_t> & expected) {
    if (info.dims.size() != expected.size()) {
        return false;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != 0 && info.dims[i] != expected[i]) {
            return false;
        }
    }
    return true;
}

}  // namespace

TensorRef Model::bind(const std::string & name, std::vector<uint64_t> expected_dims, bool required,
                      std::string & error) {
    const TensorInfo * info = file_->tensor(name);
    if (!info) {
        if (required) {
            error = "missing tensor " + name;
        }
        return {};
    }
    if (!dims_match(*info, expected_dims)) {
        error = "tensor " + name + " has unexpected shape";
        return {};
    }
    TensorRef ref;
    ref.info = info;
    ref.data = file_->tensor_data(*info);
    ref.type = info->type;
    return ref;
}

std::unique_ptr<Model> Model::open(const std::string & path, std::string & error) {
    auto model = std::unique_ptr<Model>(new Model());
    model->file_ = GgufFile::open(path, error);
    if (!model->file_) {
        return nullptr;
    }
    const GgufFile & f = *model->file_;

    const MetaValue * arch = f.find("general.architecture");
    if (!arch || arch->str != "qwen35moe") {
        error = "unsupported architecture (expected qwen35moe)";
        return nullptr;
    }

    auto need_u64 = [&](const char * key, int & out, bool required = true) {
        uint64_t v = 0;
        if (f.get_u64(std::string("qwen35moe.") + key, v)) {
            out = int(v);
        } else if (required) {
            error = std::string("missing metadata qwen35moe.") + key;
        }
    };
    auto need_f64 = [&](const char * key, float & out) {
        double v = 0;
        if (f.get_f64(std::string("qwen35moe.") + key, v)) {
            out = float(v);
        }
    };

    Hparams & hp = model->hp_;
    need_u64("block_count", hp.n_layer);
    need_u64("embedding_length", hp.n_embd);
    need_u64("context_length", hp.n_ctx_train);
    need_u64("attention.head_count", hp.n_head);
    need_u64("attention.head_count_kv", hp.n_head_kv);
    need_u64("attention.key_length", hp.head_dim);
    need_u64("expert_count", hp.n_expert);
    need_u64("expert_used_count", hp.n_expert_used);
    need_u64("expert_feed_forward_length", hp.n_ff_exp);
    need_u64("expert_shared_feed_forward_length", hp.n_ff_shexp);
    need_u64("full_attention_interval", hp.full_attn_interval, false);
    need_u64("rope.dimension_count", hp.n_rot);
    need_u64("ssm.conv_kernel", hp.ssm_conv);
    need_u64("ssm.group_count", hp.ssm_group);
    need_u64("ssm.inner_size", hp.ssm_inner);
    need_u64("ssm.state_size", hp.ssm_state);
    need_u64("ssm.time_step_rank", hp.ssm_dt_rank);
    need_u64("nextn_predict_layers", hp.n_layer_nextn, false);
    need_f64("attention.layer_norm_rms_epsilon", hp.eps);
    need_f64("rope.freq_base", hp.rope_base);

    if (!error.empty()) {
        return nullptr;
    }

    if (const MetaValue * sections = f.find("qwen35moe.rope.dimension_sections")) {
        for (size_t i = 0; i < 4 && i < sections->array.size(); ++i) {
            hp.rope_sections[i] = int(sections->array[i].as_i64());
        }
    }
    if (hp.n_layer_nextn < 0) hp.n_layer_nextn = 0;
    hp.n_layer_trunk = hp.n_layer - hp.n_layer_nextn;
    if (hp.n_layer_trunk <= 0) {
        error = "invalid block count";
        return nullptr;
    }

    if (!model->vocab_.load(f, error)) {
        return nullptr;
    }
    hp.n_vocab = model->vocab_.n_vocab();

    const uint64_t n_embd = uint64_t(hp.n_embd);
    auto bind_trunk = [&](int layer) {
        Layer & l = model->layers_[size_t(layer)];
        l.full_attn = !hp.is_recurrent(layer);
        l.attn_norm = model->bind(blk(layer, "attn_norm.weight"), {n_embd}, true, error);
        l.post_attn_norm = model->bind(blk(layer, "post_attention_norm.weight"), {n_embd}, true, error);

        if (l.full_attn) {
            l.wq = model->bind(blk(layer, "attn_q.weight"), {n_embd, uint64_t(hp.attn_q_dim())}, true, error);
            l.wk = model->bind(blk(layer, "attn_k.weight"), {n_embd, uint64_t(hp.attn_kv_dim())}, true, error);
            l.wv = model->bind(blk(layer, "attn_v.weight"), {n_embd, uint64_t(hp.attn_kv_dim())}, true, error);
            l.wo = model->bind(blk(layer, "attn_output.weight"), {uint64_t(hp.attn_out_dim()), n_embd}, true, error);
            l.q_norm = model->bind(blk(layer, "attn_q_norm.weight"), {uint64_t(hp.head_dim)}, true, error);
            l.k_norm = model->bind(blk(layer, "attn_k_norm.weight"), {uint64_t(hp.head_dim)}, true, error);
        } else {
            l.wqkv = model->bind(blk(layer, "attn_qkv.weight"), {n_embd, uint64_t(hp.gdn_conv_dim())}, true, error);
            l.wgate = model->bind(blk(layer, "attn_gate.weight"), {n_embd, uint64_t(hp.gdn_value_dim())}, true, error);
            l.conv1d = model->bind(blk(layer, "ssm_conv1d.weight"), {uint64_t(hp.ssm_conv), uint64_t(hp.gdn_conv_dim())}, true, error);
            l.ssm_dt = model->bind(blk(layer, "ssm_dt.bias"), {uint64_t(hp.ssm_dt_rank)}, true, error);
            l.ssm_a = model->bind(blk(layer, "ssm_a"), {uint64_t(hp.ssm_dt_rank)}, true, error);
            l.ssm_beta = model->bind(blk(layer, "ssm_beta.weight"), {n_embd, uint64_t(hp.ssm_dt_rank)}, true, error);
            l.ssm_alpha = model->bind(blk(layer, "ssm_alpha.weight"), {n_embd, uint64_t(hp.ssm_dt_rank)}, true, error);
            l.ssm_norm = model->bind(blk(layer, "ssm_norm.weight"), {uint64_t(hp.ssm_state)}, true, error);
            l.ssm_out = model->bind(blk(layer, "ssm_out.weight"), {uint64_t(hp.gdn_value_dim()), n_embd}, true, error);
        }

        l.router = model->bind(blk(layer, "ffn_gate_inp.weight"), {n_embd, uint64_t(hp.n_expert)}, true, error);
        l.gate_exps = model->bind(blk(layer, "ffn_gate_exps.weight"),
                                  {n_embd, uint64_t(hp.n_ff_exp), uint64_t(hp.n_expert)}, true, error);
        l.up_exps = model->bind(blk(layer, "ffn_up_exps.weight"),
                                {n_embd, uint64_t(hp.n_ff_exp), uint64_t(hp.n_expert)}, true, error);
        l.down_exps = model->bind(blk(layer, "ffn_down_exps.weight"),
                                  {uint64_t(hp.n_ff_exp), n_embd, uint64_t(hp.n_expert)}, true, error);
        l.router_shexp = model->bind(blk(layer, "ffn_gate_inp_shexp.weight"), {n_embd}, true, error);
        l.gate_shexp = model->bind(blk(layer, "ffn_gate_shexp.weight"), {n_embd, uint64_t(hp.n_ff_shexp)}, true, error);
        l.up_shexp = model->bind(blk(layer, "ffn_up_shexp.weight"), {n_embd, uint64_t(hp.n_ff_shexp)}, true, error);
        l.down_shexp = model->bind(blk(layer, "ffn_down_shexp.weight"), {uint64_t(hp.n_ff_shexp), n_embd}, true, error);
    };

    model->layers_.resize(size_t(hp.n_layer));
    for (int i = 0; i < hp.n_layer_trunk; ++i) {
        bind_trunk(i);
    }
    for (int i = hp.n_layer_trunk; i < hp.n_layer; ++i) {
        Layer & l = model->layers_[size_t(i)];
        l.full_attn = true;
        l.nextn = true;
        l.attn_norm = model->bind(blk(i, "attn_norm.weight"), {n_embd}, true, error);
        l.post_attn_norm = model->bind(blk(i, "post_attention_norm.weight"), {n_embd}, true, error);
        l.wq = model->bind(blk(i, "attn_q.weight"), {n_embd, uint64_t(hp.attn_q_dim())}, true, error);
        l.wk = model->bind(blk(i, "attn_k.weight"), {n_embd, uint64_t(hp.attn_kv_dim())}, true, error);
        l.wv = model->bind(blk(i, "attn_v.weight"), {n_embd, uint64_t(hp.attn_kv_dim())}, true, error);
        l.wo = model->bind(blk(i, "attn_output.weight"), {uint64_t(hp.attn_out_dim()), n_embd}, true, error);
        l.q_norm = model->bind(blk(i, "attn_q_norm.weight"), {uint64_t(hp.head_dim)}, true, error);
        l.k_norm = model->bind(blk(i, "attn_k_norm.weight"), {uint64_t(hp.head_dim)}, true, error);
        l.router = model->bind(blk(i, "ffn_gate_inp.weight"), {n_embd, uint64_t(hp.n_expert)}, true, error);
        l.gate_exps = model->bind(blk(i, "ffn_gate_exps.weight"),
                                  {n_embd, uint64_t(hp.n_ff_exp), uint64_t(hp.n_expert)}, true, error);
        l.up_exps = model->bind(blk(i, "ffn_up_exps.weight"),
                                {n_embd, uint64_t(hp.n_ff_exp), uint64_t(hp.n_expert)}, true, error);
        l.down_exps = model->bind(blk(i, "ffn_down_exps.weight"),
                                  {uint64_t(hp.n_ff_exp), n_embd, uint64_t(hp.n_expert)}, true, error);
        l.router_shexp = model->bind(blk(i, "ffn_gate_inp_shexp.weight"), {n_embd}, true, error);
        l.gate_shexp = model->bind(blk(i, "ffn_gate_shexp.weight"), {n_embd, uint64_t(hp.n_ff_shexp)}, true, error);
        l.up_shexp = model->bind(blk(i, "ffn_up_shexp.weight"), {n_embd, uint64_t(hp.n_ff_shexp)}, true, error);
        l.down_shexp = model->bind(blk(i, "ffn_down_shexp.weight"), {uint64_t(hp.n_ff_shexp), n_embd}, true, error);

        const std::string prefix = "blk." + std::to_string(i) + ".nextn.";
        l.eh_proj = model->bind(prefix + "eh_proj.weight", {2 * n_embd, n_embd}, true, error);
        l.enorm = model->bind(prefix + "enorm.weight", {n_embd}, true, error);
        l.hnorm = model->bind(prefix + "hnorm.weight", {n_embd}, true, error);
        l.shared_head_norm = model->bind(prefix + "shared_head_norm.weight", {n_embd}, true, error);
    }

    model->token_embd_ = model->bind("token_embd.weight", {n_embd, uint64_t(hp.n_vocab)}, true, error);
    model->output_norm_ = model->bind("output_norm.weight", {n_embd}, true, error);
    model->output_ = model->bind("output.weight", {n_embd, uint64_t(hp.n_vocab)}, true, error);

    if (!error.empty()) {
        return nullptr;
    }

    for (const Layer & l : model->layers_) {
        model->expert_bytes_ += l.gate_exps.info->byte_size();
        model->expert_bytes_ += l.up_exps.info->byte_size();
        model->expert_bytes_ += l.down_exps.info->byte_size();
    }

    if (hp.n_head <= 0 || hp.n_head % std::max(1, hp.n_head_kv) != 0) {
        error = "invalid attention head counts";
        return nullptr;
    }
    return model;
}

}  // namespace leaf::format
