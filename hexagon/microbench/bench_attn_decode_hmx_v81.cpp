#define FTT_ATTN_DEC_PROFILE 1
#include <ftt/ftt.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include "HAP_dcvs.h"
#include <qurt.h>
#include <ftt/arch/hexagon/attention_decode_hmx.h>

static void vote_turbo() {
    static int voted = 0;
    static int client = 0;
    if (voted) return;
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_apptype;
    req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    HAP_power_set(&client, &req);
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_enable = FALSE;
    req.dcvs_v3.set_bus_params = TRUE;
    req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable = TRUE;
    req.dcvs_v3.sleep_disable = TRUE;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    HAP_set_dcvs_v3_protected_bus_corners(&req, 1);
    HAP_set_ddr_perf_mode(&req, 1);
#endif
    HAP_power_set(&client, &req);
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    HAP_power_set(&client, &req);
    voted = 1;
}

extern "C" int flagmega_launch(void **arguments, void *stream) {
    (void)stream;
    vote_turbo();
    using namespace ftt::hexagon;
    uint64_t *stats = reinterpret_cast<uint64_t *>(arguments[0]);
    const float *Q = reinterpret_cast<const float *>(arguments[1]);
    const _Float16 *KV = reinterpret_cast<const _Float16 *>(arguments[2]);
    float *out_max = reinterpret_cast<float *>(arguments[3]);
    float *out_sum = reinterpret_cast<float *>(arguments[4]);
    float *out_acc = reinterpret_cast<float *>(arguments[5]);

    const int64_t q_heads = int64_t(stats[16]);
    const int64_t kv_heads = int64_t(stats[17]);
    const int64_t length = int64_t(stats[18]);
    const int64_t block_size = 256;
    const int64_t HD = 256;
    const float scale = 1.0f / sqrtf(float(HD));

    const int64_t kv_stride = block_size * HD;
    const int64_t val_off = kv_heads * kv_stride;
    const int64_t blk_stride = 2 * val_off;

    auto query_row = [&](int64_t h) -> const float * { return Q + h * HD; };
    auto max_at = [&](int64_t h) -> float * { return out_max + h; };
    auto sum_at = [&](int64_t h) -> float * { return out_sum + h; };
    auto acc_at = [&](int64_t h) -> float * { return out_acc + h * HD; };
    auto key_row = [&](int64_t kv, int64_t tok) -> const _Float16 * {
        const int64_t blk = tok / block_size;
        const int64_t pos = tok % block_size;
        return KV + blk * blk_stride + kv * kv_stride + pos * HD;
    };

    bool ok = attention_decode_hmx<256>(query_row, max_at, sum_at, acc_at, key_row,
                                        val_off, length, q_heads, kv_heads, scale);
    stats[0] = ok ? 1 : 0;

    constexpr int iters = 5;
    uint64_t tot_us = 0, min_us = ~0ULL;
    for (int it = 0; it < iters; ++it) {
        uint64_t t0 = HAP_perf_get_time_us();
        ok = attention_decode_hmx<256>(query_row, max_at, sum_at, acc_at, key_row,
                                       val_off, length, q_heads, kv_heads, scale);
        uint64_t dt = HAP_perf_get_time_us() - t0;
        tot_us += dt;
        if (dt < min_us) min_us = dt;
    }
    stats[1] = tot_us / iters;
    stats[2] = min_us;
    stats[4] = g_attn_dec_prof.setup_us;
    stats[5] = g_attn_dec_prof.hmx_s_us;
    stats[6] = g_attn_dec_prof.phase_a_us;
    stats[7] = g_attn_dec_prof.phase_b_us;
    stats[8] = g_attn_dec_prof.hmx_o_us;
    stats[9] = g_attn_dec_prof.finish_us;
    return ok ? 0 : 1;
}

extern "C" int main(int argc, char **argv) { (void)argc; (void)argv; return 0; }
extern "C" int hexagon_forward_buffers(const unsigned char *in, int in_len, unsigned char *out, int out_len, unsigned long long *us) {
    unsigned int count; memcpy(&count, in, 4);
    void *arguments[12]; int mapped[12];
    for (unsigned i = 0; i < count; ++i) {
        int fd; unsigned long long off;
        memcpy(&fd, in + 4 + 16 * i, 4); memcpy(&off, in + 12 + 16 * i, 8);
        mapped[i] = fd; void *base = nullptr; uint64 phys = 0;
        HAP_mmap_get(fd, &base, &phys); arguments[i] = static_cast<unsigned char *>(base) + off;
    }
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    int st = flagmega_launch(arguments, nullptr);
    ftt::hexagon::q8_0_vtcm_release();
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    for (unsigned i = 0; i < count; ++i) HAP_mmap_put(mapped[i]);
    unsigned int zero = 0; unsigned long long el = 0;
    memcpy(out, &st, 4); memcpy(out + 4, &zero, 4); memcpy(out + 8, &el, 8); *us = 0; return 0;
}
