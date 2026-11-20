#include "format/gguf.h"
#include "format/vocab.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace leaf;

static bool check(const format::Vocab & vocab, const std::string & text,
                  const std::vector<int32_t> & expected) {
    const auto got = vocab.encode(text, false, false);
    if (got != expected) {
        std::printf("FAIL %s\n  got     :", text.c_str());
        for (int32_t id : got) std::printf(" %d", id);
        std::printf("\n  expected:");
        for (int32_t id : expected) std::printf(" %d", id);
        std::printf("\n");
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_token MODEL\n");
        return 2;
    }
    std::string error;
    auto file = format::GgufFile::open(argv[1], error);
    if (!file) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 2;
    }
    format::Vocab vocab;
    if (!vocab.load(*file, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 2;
    }
    std::printf("vocab: %d tokens, bos=%d eos=%d\n", vocab.n_vocab(), vocab.bos_id(), vocab.eos_id());

    bool ok = true;
    ok &= check(vocab, "The capital of France is", {760, 6511, 314, 9338, 369});
    ok &= check(vocab, "hello world", {14556, 1814});
    ok &= check(vocab, "    indented", {262, 1214, 15397});
    ok &= check(vocab, "Hello, world! 123", {9419, 11, 1814, 0, 220, 16, 17, 18});

    const std::string round = "Hello, world! 123\nCafe \xE2\x98\x95";
    const auto ids = vocab.encode(round, false, false);
    const std::string back = vocab.decode(ids);
    if (back != round) {
        std::printf("FAIL roundtrip: '%s' != '%s'\n", back.c_str(), round.c_str());
        ok = false;
    }

    const auto special = vocab.encode("<|im_start|>user\nHi<|im_end|>", false, true);
    if (special != std::vector<int32_t>{248045, 846, 198, 12675, 248046}) {
        std::printf("FAIL special tokens:");
        for (int32_t id : special) std::printf(" %d", id);
        std::printf("\n");
        ok = false;
    }

    if (!ok) {
        std::printf("tokenizer tests FAILED\n");
        return 1;
    }
    std::printf("tokenizer tests passed\n");
    return 0;
}
