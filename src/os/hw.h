#pragma once

namespace leaf::os {

struct CpuFeatures {
    bool avx = false;
    bool avx2 = false;
    bool f16c = false;
    bool fma = false;
    bool avx_vnni = false;
    bool avx512f = false;
};

const CpuFeatures & cpu_features();

}  // namespace leaf::os
