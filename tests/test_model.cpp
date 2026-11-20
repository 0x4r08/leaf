#include "format/model.h"
#include "quant/quant.h"

#include <cstdio>
#include <cmath>
#include <map>
#include <string>

using namespace leaf;

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_model MODEL\n");
        return 2;
    }
    std::string error;
    auto model = format::Model::open(argv[1], error);
    if (!model) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 2;
    }
    const auto & hp = model->hparams();
    std::printf("layers=%d trunk=%d nextn=%d embd=%d vocab=%d ctx=%d\n",
                hp.n_layer, hp.n_layer_trunk, hp.n_layer_nextn, hp.n_embd, hp.n_vocab, hp.n_ctx_train);
    std::printf("heads=%d kv=%d head_dim=%d rot=%d sections=%d,%d,%d,%d\n",
                hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_rot,
                hp.rope_sections[0], hp.rope_sections[1], hp.rope_sections[2], hp.rope_sections[3]);
    std::printf("experts=%d used=%d ff=%d shexp_ff=%d\n",
                hp.n_expert, hp.n_expert_used, hp.n_ff_exp, hp.n_ff_shexp);
    std::printf("gdn conv=%d group=%d inner=%d state=%d rank=%d\n",
                hp.ssm_conv, hp.ssm_group, hp.ssm_inner, hp.ssm_state, hp.ssm_dt_rank);
    std::printf("expert bytes=%llu\n", (unsigned long long)model->expert_bytes());

    int attn = 0, gdn = 0;
    for (int i = 0; i < hp.n_layer_trunk; ++i) {
        if (model->layers()[size_t(i)].full_attn) ++attn; else ++gdn;
    }
    std::printf("trunk attention=%d gdn=%d nextn=%d\n", attn, gdn, hp.n_layer_nextn);

    std::map<std::string, int> types;
    for (const auto & t : model->file().tensors()) {
        types[format::tensor_type_name(t.type)]++;
    }
    for (const auto & [name, count] : types) {
        std::printf("  type %s: %d\n", name.c_str(), count);
    }

    // Dequantize a couple of rows and check they are finite and non-trivial.
    const auto * emb = model->token_embd().info;
    float row[2048];
    quant::dequantize_row(emb->type, model->token_embd().row(760), row, 2048);
    double sum = 0;
    bool finite = true;
    for (float v : row) {
        sum += double(v) * v;
        finite &= std::isfinite(v);
    }
    std::printf("emb row 760: type=%s rms=%.6f finite=%d\n",
                format::tensor_type_name(emb->type), std::sqrt(sum / 2048.0), finite ? 1 : 0);
    if (!finite || sum == 0.0) {
        std::printf("model test FAILED\n");
        return 1;
    }
    std::printf("model test passed\n");
    return 0;
}
