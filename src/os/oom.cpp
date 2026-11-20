#include "os/oom.h"

#include <cstdio>
#include <cstring>

namespace leaf::os {

namespace {

bool write_score(const char * path, const char * value) {
    std::FILE * f = std::fopen(path, "w");
    if (!f) {
        return false;
    }
    const bool ok = std::fputs(value, f) >= 0;
    std::fclose(f);
    return ok;
}

}  // namespace

void install_oom_guard(int & argc, char ** argv) {
    int out = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-oom-sacrifice") == 0) {
            continue;
        }
        argv[out++] = argv[i];
    }
    argc = out;

    if (!write_score("/proc/self/oom_score_adj", "1000\n")) {
        write_score("/proc/self/oom_score", "1000\n");
    }
}

}  // namespace leaf::os
