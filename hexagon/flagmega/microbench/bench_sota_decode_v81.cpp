#include <ftt/ftt.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include "HAP_dcvs.h"
#include <qurt.h>
#include <ftt/arch/hexagon/q8_0_hvx.h>
#include <ftt/arch/hexagon/kquant_hvx.h>
#include <ftt/arch/hexagon/gdn_hvx.h>

extern "C" unsigned int ftt_hexagon_panel_tag = 0;
extern "C" uintptr_t ftt_hexagon_panel_base = 0;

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

// Benchmarks real-model decode kernels on Hexagon v81:
//   mode 0: Q8_0 M=1  [N=8192, K=2048] (35B in_proj_qkv, 17.83 MB)
//   mode 1: Q4_K M=1  [N=9216, K=2560] (4B mlp_gate,     13.27 MB)
//   mode 2: Q5_K M=1  [N=9216, K=2560] (4B Q5_K proj,    16.22 MB)
//   mode 3: Q6_K M=1  [N=9216, K=2560] (lm_head/down,    19.35 MB)
//   mode 4: Q4_K pair [N=9216, K=2560] (4B gate+up,      26.54 MB)
//   mode 5: Q8_0 pair [N=2048, K=2048] (35B shexp,        8.91 MB)
//   mode 6: Q8_0 M=4  [N=8192, K=2048] (35B batch=4,     17.83 MB)
//   mode 7: Q8_0 M=8  [N=8192, K=2048] (35B batch=8,     17.83 MB)
extern "C" int flagmega_launch(void **arguments, void *stream) {
    (void)stream;
    vote_turbo();
    using namespace ftt::hexagon;
    uint64_t *stats = reinterpret_cast<uint64_t *>(arguments[0]);
    const float *x = reinterpret_cast<const float *>(arguments[1]);
    unsigned char *w0 = reinterpret_cast<unsigned char *>(arguments[2]);
    unsigned char *w1 = reinterpret_cast<unsigned char *>(arguments[3]);
    float *out0 = reinterpret_cast<float *>(arguments[4]);
    float *out1 = reinterpret_cast<float *>(arguments[5]);

    const int mode = int(stats[0]);
    const int reps = int(stats[1]);
    int ok = 0;

    auto run_once = [&]() -> bool {
        if (mode == 0) {
            constexpr int64_t N = 8192, K = 2048;
            return q8_0_rows<K>(x, [&](int64_t r) { return w0 + r * (K / 32 * 34); },
                                [&](int64_t r) { return r < N; }, N, out0);
        } else if (mode == 1) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_rows<ftt::quantized::encoding::q4_k, K>(
                x, [&](int64_t r) { return w0 + r * (K / 256 * 144); },
                [&](int64_t r) { return r < N; }, N, out0);
        } else if (mode == 2) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_rows<ftt::quantized::encoding::q5_k, K>(
                x, [&](int64_t r) { return w0 + r * (K / 256 * 176); },
                [&](int64_t r) { return r < N; }, N, out0);
        } else if (mode == 3) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_rows<ftt::quantized::encoding::q6_k, K>(
                x, [&](int64_t r) { return w0 + r * (K / 256 * 210); },
                [&](int64_t r) { return r < N; }, N, out0);
        } else if (mode == 4) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_rows_pair<ftt::quantized::encoding::q4_k, K>(
                x, [&](int64_t r) { return w0 + r * (K / 256 * 144); },
                [&](int64_t r) { return w1 + r * (K / 256 * 144); },
                [&](int64_t r) { return r < N; }, N, out0, out1);
        } else if (mode == 5) {
            constexpr int64_t N = 2048, K = 2048;
            return q8_0_rows_pair<K>(
                x, [&](int64_t r) { return w0 + r * (K / 32 * 34); },
                [&](int64_t r) { return w1 + r * (K / 32 * 34); },
                [&](int64_t r) { return r < N; }, N, out0, out1);
        } else if (mode == 6) {
            constexpr int64_t N = 8192, K = 2048;
            return q8_0_rows_m<K, 4>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 32 * 34); },
                [&](int64_t r) { return r < N; }, N, out0);
        } else if (mode == 7) {
            constexpr int64_t N = 8192, K = 2048;
            return q8_0_rows_m<K, 8>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 32 * 34); },
                [&](int64_t r) { return r < N; }, N, out0);
        } else if (mode == 8) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_rows_m<ftt::quantized::encoding::q4_k, K, 4>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 144); },
                [&](int64_t r) { return r < N; }, N, out0);
        } else if (mode == 9) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_rows_m<ftt::quantized::encoding::q4_k, K, 8>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 144); },
                [&](int64_t r) { return r < N; }, N, out0);
        } else if (mode == 10) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_rows_m<ftt::quantized::encoding::q5_k, K, 4>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 176); },
                [&](int64_t r) { return r < N; }, N, out0);
        } else if (mode == 11) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_rows_m<ftt::quantized::encoding::q6_k, K, 4>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 210); },
                [&](int64_t r) { return r < N; }, N, out0);
        } else if (mode == 12) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_rows_pair_m<ftt::quantized::encoding::q4_k, K, 4>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 144); },
                [&](int64_t r) { return w1 + r * (K / 256 * 144); },
                [&](int64_t r) { return r < N; }, N, out0, out1);
        } else if (mode == 13) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_hmx_rows<ftt::quantized::encoding::q4_k, K, 4>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 144); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        } else if (mode == 14) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_hmx_rows<ftt::quantized::encoding::q4_k, K, 8>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 144); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        } else if (mode == 15) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_hmx_rows<ftt::quantized::encoding::q6_k, K, 4>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 210); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        } else if (mode == 16) {
            constexpr int64_t N = 8192, K = 2048;
            return q8_0_hmx_rows<K, 4>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 32 * 34); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        } else if (mode == 17) {
            constexpr int64_t N = 8192, K = 2048;
            return q8_0_hmx_rows<K, 8>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 32 * 34); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        } else if (mode == 18) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_hmx_rows_glu<ftt::quantized::encoding::q4_k, K, 4>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 144); },
                [&](int64_t r) { return w1 + r * (K / 256 * 144); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        } else if (mode == 19) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_hmx_rows<ftt::quantized::encoding::q6_k, K, 8>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 210); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        } else if (mode == 20) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_hmx_rows<ftt::quantized::encoding::q5_k, K, 4>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 176); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        } else if (mode == 21) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_hmx_rows<ftt::quantized::encoding::q5_k, K, 8>(
                [&](int64_t m) { return x + m * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 176); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        } else if (mode == 22) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_hmx_rows<ftt::quantized::encoding::q4_k, K, 256>(
                [&](int64_t m) { return x + (m & 7) * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 144); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        } else if (mode == 23) {
            constexpr int64_t N = 9216, K = 2560;
            return kq_hmx_rows_glu<ftt::quantized::encoding::q4_k, K, 256>(
                [&](int64_t m) { return x + (m & 7) * K; },
                [&](int64_t r) { return w0 + r * (K / 256 * 144); },
                [&](int64_t r) { return w1 + r * (K / 256 * 144); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        } else if (mode == 24) {
            constexpr int64_t N = 2560, K = 9216;
            return kq_hmx_rows<ftt::quantized::encoding::q6_k, K, 256>(
                [&](int64_t m) { return x; },
                [&](int64_t r) { return w0 + r * (K / 256 * 210); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        } else if (mode == 25) {
            constexpr int64_t N = 2560, K = 9216;
            return kq_hmx_rows<ftt::quantized::encoding::q4_k, K, 256>(
                [&](int64_t m) { return x; },
                [&](int64_t r) { return w0 + r * (K / 256 * 144); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        } else if (mode == 26) {
            constexpr int64_t N = 8192, K = 2048;
            return q8_0_hmx_rows<K, 256>(
                [&](int64_t m) { return x + (m & 7) * K; },
                [&](int64_t r) { return w0 + r * (K / 32 * 34); },
                [&](int64_t r) { return r < N; }, N, out0, N);
        }
        return false;
    };

    // Warmup + prepare once
    ok = run_once() ? 1 : 0;
    ok &= run_once() ? 1 : 0;

    uint64_t min_us = ~0ULL, sum_us = 0;
    for (int i = 0; i < reps; ++i) {
        const uint64_t t0 = HAP_perf_get_time_us();
        run_once();
        const uint64_t dt = HAP_perf_get_time_us() - t0;
        if (dt < min_us) min_us = dt;
        sum_us += dt;
    }
    stats[2] = uint64_t(ok);
    stats[3] = min_us;
    stats[4] = sum_us;
    return 0;
}

extern "C" int main(int argc, char **argv) { (void)argc; (void)argv; return 0; }

extern "C" int hexagon_forward_buffers(const unsigned char *in, int in_len, unsigned char *out, int out_len,
                                       unsigned long long *us) {
    if (in_len < 4 || out_len < 16) return 90;
    unsigned int count = 0;
    memcpy(&count, in, 4);
    if (count > 16 || in_len < int(4 + 16 * count)) return 91;
    void *args[16] = {};
    int fds[16] = {};
    unsigned int resolved = 0;
    for (; resolved < count; ++resolved) {
        int fd = -1;
        unsigned long long off = 0;
        memcpy(&fd, in + 4 + 16 * resolved, 4);
        memcpy(&off, in + 12 + 16 * resolved, 8);
        fds[resolved] = fd;
        if (fd < 0) continue;
        void *base = nullptr;
        uint64 phys = 0;
        if (HAP_mmap_get(fd, &base, &phys) != 0 || !base) break;
        args[resolved] = static_cast<unsigned char *>(base) + off;
    }
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    const unsigned long long t0 = HAP_perf_get_time_us();
    int st = (resolved == count) ? flagmega_launch(args, nullptr) : 92;
    const unsigned long long elapsed = HAP_perf_get_time_us() - t0;
    ftt::hexagon::q8_0_vtcm_release();
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    for (unsigned int i = 0; i < resolved; ++i)
        if (fds[i] >= 0) HAP_mmap_put(fds[i]);
    unsigned int zero = 0;
    memcpy(out, &st, 4);
    memcpy(out + 4, &zero, 4);
    memcpy(out + 8, &elapsed, 8);
    *us = elapsed;
    return 0;
}
