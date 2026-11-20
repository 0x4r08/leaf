#include "engine/engine.h"
#include "format/model.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace leaf;

static bool run_case(const format::Model & model, int threads, std::string & text) {
    engine::Config cfg;
    cfg.ctx = 256;
    cfg.threads = threads;
    std::string error;
    auto eng = engine::Engine::create(model, cfg, error);
    if (!eng) {
        std::fprintf(stderr, "engine: %s\n", error.c_str());
        return false;
    }
    const std::string prompt = "The capital of France is";
    auto ids = model.vocab().encode(prompt, false, true);
    int pos = 0;
    for (size_t i = 0; i + 1 < ids.size(); ++i) {
        eng->eval(ids[i], pos++);
    }
    std::vector<int32_t> out;
    int32_t last = ids.back();
    for (int i = 0; i < 8; ++i) {
        eng->eval(last, pos++);
        last = eng->argmax();
        out.push_back(last);
    }
    text = model.vocab().decode(out);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_engine MODEL\n");
        return 2;
    }
    std::string error;
    auto model = format::Model::open(argv[1], error);
    if (!model) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 2;
    }

    const std::string expected = " Paris.\nThe capital of France is";
    std::string multi;
    if (!run_case(*model, 8, multi)) {
        return 1;
    }
    std::printf("threads=8: %s\n", multi.c_str());
    if (multi != expected) {
        std::printf("FAIL: greedy stream does not match the reference\n");
        return 1;
    }

    std::string single;
    if (!run_case(*model, 1, single)) {
        return 1;
    }
    std::printf("threads=1: %s\n", single.c_str());
    if (single != multi) {
        std::printf("FAIL: thread count changed the stream\n");
        return 1;
    }
    std::printf("engine tests passed\n");
    return 0;
}
