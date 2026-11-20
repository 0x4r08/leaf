#include "os/oom.h"

#include <cstdio>

int main(int argc, char ** argv) {
    leaf::os::install_oom_guard(argc, argv);
    std::printf("leaf-server: scaffold ready\n");
    return 0;
}
