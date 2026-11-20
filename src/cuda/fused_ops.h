#pragma once

namespace leaf::cuda {

void launch_f32_to_f16(const float * src, void * dst, int n, void * stream);
void launch_rmsnorm(float * x, const float * weight, int n, float eps, void * stream);

}  // namespace leaf::cuda
