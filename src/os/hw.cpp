#include "os/hw.h"

#include <cpuid.h>
#include <cstdint>

namespace leaf::os {

namespace {

uint64_t read_xcr0() {
    uint32_t eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (uint64_t(edx) << 32) | eax;
}

CpuFeatures probe() {
    CpuFeatures f;
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return f;
    }
    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx_hw = (ecx & (1u << 28)) != 0;
    f.f16c = (ecx & (1u << 29)) != 0;
    f.fma = (ecx & (1u << 12)) != 0;
    const bool avx_os = osxsave && ((read_xcr0() & 0x6) == 0x6);
    f.avx = avx_hw && avx_os;

    if (__get_cpuid_max(0, nullptr) >= 7) {
        unsigned a = 0, b = 0, c = 0, d = 0;
        __cpuid_count(7, 0, a, b, c, d);
        f.avx2 = f.avx && (b & (1u << 5)) != 0;
        f.avx512f = (b & (1u << 16)) != 0 && osxsave && ((read_xcr0() & 0xE6) == 0xE6);
        unsigned avx_vnni = 0;
        __cpuid_count(7, 1, a, b, c, d);
        avx_vnni = a & (1u << 4);
        f.avx_vnni = f.avx && avx_vnni != 0;
    }
    return f;
}

}  // namespace

const CpuFeatures & cpu_features() {
    static const CpuFeatures f = probe();
    return f;
}

}  // namespace leaf::os
