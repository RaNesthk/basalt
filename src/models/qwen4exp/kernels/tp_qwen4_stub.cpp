// Host-only stubs for model tensor-parallel helpers when BASALT_SINGLE_GPU is enabled.
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"

namespace basalt::kernels {

void tp_gather_i8_rows(const uint8_t*, const float*, const int32_t*, int, int, uint8_t*, float*, void*) {}

void tp_dflash2_push_lp(const float*, const int32_t*, float*, int, int, int, int, int, const TpSync&, void*) {}

void tp_dflash2_merge_lp(float*, const float*, int, int, int, int, int, const TpSync&, void*) {}

}  // namespace basalt::kernels
