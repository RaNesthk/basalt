// Host-only stubs for tensor-parallel primitives when BASALT_SINGLE_GPU is enabled.
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/kernels/tp_rows.hpp"

namespace basalt::kernels {

bool tp_link_choose(int, int, const std::string&, TpLink&, std::string& err) {
    err = "tensor parallel is disabled in this single-GPU build";
    return false;
}

const char* tp_link_name(TpLink link) { return link == TpLink::P2P ? "P2P" : "host memory"; }

bool tp_sync_alloc(TpSync[2], int, int, int, int64_t, TpLink, std::string& err, bool, bool, bool) {
    err = "tensor parallel is disabled in this single-GPU build";
    return false;
}

void tp_sync_free(TpSync[2]) {}

void tp_sync_abort(const TpSync&) {}

bool tp_sync_timed_out(const TpSync&) { return false; }

bool tp_sync_recover(TpSync[2], int, std::string&) { return true; }

void tp_allreduce_f32(const float*, float*, int, const TpSync&, void*) {}

void tp_allmax_f32(float*, int, const TpSync&, void*) {}

bool tp_sliced_fits(const TpSync&, int, int) { return false; }

int tp_sliced_count(int) { return 1; }

void tp_sliced_rows(const TpSliced&, int, int& r0, int& nr) {
    r0 = 0;
    nr = 0;
}

TpSliced tp_sliced_begin(const float*, uint16_t*, int, int, const TpSync&, void*,
                         const std::function<void(int, int)>&) {
    return {};
}

const uint16_t* tp_sliced_slice(const TpSliced&, int, const TpSync&, void*) { return nullptr; }

void tp_sliced_end(const TpSliced&, const TpSync&, void*) {}

bool tp_packed_fits(const TpSync&, int, int) { return false; }

TpSliced tp_packed_begin(const float*, uint16_t*, int, int, const TpSync&, void*,
                         const std::function<void(int, int)>&) {
    return {};
}

const uint16_t* tp_packed_slice(const TpSliced&, int, const TpSync&, void*) { return nullptr; }

void tp_packed_end(const TpSliced&, const TpSync&, void*) {}

void tp_pack_rows(const float*, uint8_t*, int, int, void*) {}

void tp_sum_rows_bf16(const uint8_t*, const uint8_t*, uint16_t*, int, int, void*) {}

bool tp_sliced_f32_fits(const TpSync&, int, int) { return false; }

void tp_sliced_f32_rows(const TpSlicedF32&, int, int& r0, int& nr) {
    r0 = 0;
    nr = 0;
}

TpSlicedF32 tp_sliced_begin_f32(const float*, float*, int, int, const TpSync&, void*,
                                const std::function<void(int, int)>&) {
    return {};
}

const float* tp_sliced_slice_f32(const TpSlicedF32&, int, const TpSync&, void*) { return nullptr; }

void tp_sliced_end_f32(const TpSlicedF32&, const TpSync&, void*) {}

bool tp_sliced_bf16_fits(const TpSync&, int, int) { return false; }

void tp_sliced_bf16_rows(const TpSlicedBf16&, int, int& r0, int& nr) {
    r0 = 0;
    nr = 0;
}

TpSlicedBf16 tp_sliced_begin_bf16(const float*, int, int, const TpSync&, void*,
                                  const std::function<void(int, int)>&, const float*) {
    return {};
}

void tp_sliced_slice_bf16(const TpSlicedBf16&, int, const TpSync&, void*, const uint16_t*& lo_bf16,
                          const uint16_t*& hi_bf16) {
    lo_bf16 = nullptr;
    hi_bf16 = nullptr;
}

void tp_sliced_end_bf16(const TpSlicedBf16&, const TpSync&, void*) {}

bool tp_sliced_fp8_fits(const TpSync&, int, int) noexcept { return false; }

void tp_sliced_fp8_rows(const TpSlicedFp8&, int, int& r0, int& nr) noexcept {
    r0 = 0;
    nr = 0;
}

TpSlicedFp8 tp_sliced_begin_fp8(const float*, int, int, const TpSync&, void*,
                                const std::function<void(int, int)>&, const float*) {
    return {};
}

void tp_sliced_slice_fp8(const TpSlicedFp8&, int, const TpSync&, void*, const uint8_t*& lo_codes,
                         const uint8_t*& lo_scales, const uint8_t*& hi_codes, const uint8_t*& hi_scales) {
    lo_codes = nullptr;
    lo_scales = nullptr;
    hi_codes = nullptr;
    hi_scales = nullptr;
}

void tp_sliced_end_fp8(const TpSlicedFp8&, const TpSync&, void*) {}

int tp_sp_split(int rows) noexcept { return rows; }

bool tp_sp_plan(const TpSync&, int, int, int, TpSpPlan&) noexcept { return false; }

TpSp tp_sp_begin(const TpSpPlan&, const float*, const float*, const TpSync&, void*,
                 const std::function<void(int, int)>&) {
    return {};
}

void tp_sp_peer_partial(const TpSp&, int, const TpSync&, void*, const uint8_t*& codes, const uint8_t*& scales) {
    codes = nullptr;
    scales = nullptr;
}

void tp_sp_push(const TpSp&, int, const TpSpCopy*, int, const TpSync&, void*) {}

bool tp_sp_defer_end(const TpSp&, const TpSync&) noexcept { return false; }

void tp_sp_wait_slice(const TpSp&, int, const TpSync&, void*) {}

void tp_sp_finish_own(const TpSp&, const TpSync&, void*, bool) {}

void tp_sp_end(const TpSp&, const TpSync&, void*) {}

namespace detail {

int tp_sliced_count_wide(int) noexcept { return 1; }

bool tp_dma_rendezvous(const TpSync&, int, uint64_t) noexcept { return false; }

}  // namespace detail

void tp_push_logits_f32(const float*, float*, int, int, int, const TpSync&, void*, bool) {}

void tp_wait_logits(const TpSync&, void*, const float*, float*, int, int, int, bool) {}

void tp_head_push(const float*, float*, const int32_t*, int, int, int, int, const TpSync&, void*, bool) {}

void tp_head_finish(float*, int32_t*, const float*, const int32_t*, int, int, int, const TpSync&, void*, bool,
                    const float*) {}

}  // namespace basalt::kernels
