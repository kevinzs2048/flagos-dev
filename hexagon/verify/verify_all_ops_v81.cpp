// Standalone Hexagon v81 All-Operator Golden Verification Kernel Suite.
// Invokes production FlagMega Hexagon v81 kernels directly on real cDSP hardware
// so verify_all_ops_v81.py can compare EVERY op against independent PyTorch FP32 Golden Reference!
#include <ftt/ftt.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
#include "HAP_dcvs.h"
#endif
#include <qurt.h>
#include <ftt/arch/hexagon/math_hvx.h>
#include <ftt/arch/hexagon/norm_hvx.h>
#include <ftt/arch/hexagon/argmax_hvx.h>
#include <ftt/arch/hexagon/q8_0_hvx.h>
#include <ftt/arch/hexagon/kquant_hvx.h>
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <ftt/arch/hexagon/gdn_hvx.h>
#include <ftt/arch/hexagon/gdn_spec_hvx.h>
#include <ftt/arch/hexagon/gdn_chunk_hmx.h>
#include <ftt/arch/hexagon/attention_hvx.h>
#include <ftt/arch/hexagon/attention_prefill_hmx.h>
#include <ftt/arch/hexagon/attention_decode_hmx.h>
#include <ftt/arch/hexagon/moe_hvx.h>

extern "C" int ftt_hexagon_launch_flags = 0;
extern "C" int ftt_hexagon_chain_flags = 0;
extern "C" unsigned int ftt_hexagon_panel_tag = 0;
extern "C" uintptr_t ftt_hexagon_panel_base = 0;

static void vote_turbo() {
    static int voted = 0;
    static unsigned client = 0;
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

// Mode dispatch table (ctrl[0] = mode, ctrl[1..7] = params, ctrl[8] = ok):
//   0: HMX Q8_0 MatMul + Lock-Free Residual Epilogue + Row-Stats (M=256, N=256, K=256)
//   1: HMX Q8_0 Fused GLU silu(gate@x) * (up@x) (M=256, N=256, K=256)
//   2: attention_decode_hmx (hd=128 or 256, arbitrary L, WITH L2-DIRTY newest token K/V written right before call!)
//   3: attention_prefill_hmx (M=256, hd=128 or 256, exact FP32 softmax & online_fp16 qf32 SoftmaxF16)
//   4: gdn_delta_rule<128> (M=1 v81 UDMA-HVX + fused RMSNorm+SiLU gate)
//   5: gdn_chunk_rule<128> (M=8 or 64) + gdn_spec_replay_state_v81<128> (accepted=ctrl[1])
//   6: moe_rows_router_vtcm_fp32 + moe_select (T=32, H=2048, E=256, K=8)
//   7: norm_apply_row + hvx_exp_n<4> + hvx_rsqrt_n + hvx_sigmoid_gate_n + argmax_dense
extern "C" int flagmega_launch(void **arguments, void *stream) {
    (void)stream;
    vote_turbo();
    using namespace ftt::hexagon;
    uint64_t *ctrl = reinterpret_cast<uint64_t *>(arguments[0]);
    unsigned char *buf0 = reinterpret_cast<unsigned char *>(arguments[1]);
    unsigned char *buf1 = reinterpret_cast<unsigned char *>(arguments[2]);
    unsigned char *buf2 = reinterpret_cast<unsigned char *>(arguments[3]);
    unsigned char *buf3 = reinterpret_cast<unsigned char *>(arguments[4]);
    unsigned char *buf4 = reinterpret_cast<unsigned char *>(arguments[5]);
    const int mode = int(ctrl[0]);
    int ok = 0;

    if (mode == 0) {
        // buf0: x[256,256] f32 | buf1: w_q8_0[256,256] (256*(256/32)*34 bytes)
        // buf2: residual[256,256] f32 | buf3: out_dst[256,256] f32 | buf4: row_sq[256] f32 + scratch_mm[256,256]
        const float *x = reinterpret_cast<const float *>(buf0);
        unsigned char *w = buf1;
        const float *res = reinterpret_cast<const float *>(buf2);
        float *dst = reinterpret_cast<float *>(buf3);
        float *row_sq = reinterpret_cast<float *>(buf4);
        float *mm_dummy = row_sq + 256;
        constexpr int64_t M = 256, N = 256, K = 256;
        constexpr int64_t rb = (K / 32) * 34;
        g_hmx_epilogue = {true, false, true, mm_dummy, res, dst, M, N};
        ok = q8_0_hmx_rows<K, M>(
            [&](int64_t m) { return x + m * K; },
            [&](int64_t r) { return w + r * rb; },
            [](int64_t) { return true; },
            N, mm_dummy, N) ? 1 : 0;
        const bool consumed = hmx_epilogue_consume(dst);
        ok = (ok && consumed) ? 1 : 0;
        if (ok && g_row_stats_board.source == dst && g_row_stats_board.rows == M && g_row_stats_board.columns == N) {
            for (int64_t m = 0; m < M; ++m) row_sq[m] = g_row_stats[m];
        } else if (ok) {
            ok = 0;
        }
    } else if (mode == 1) {
        // buf0: x[256,256] f32 | buf1+1MB: w_gate | buf2+1MB: w_up (fresh addresses so q8_0_prepare cache never aliases mode 0!)
        const float *x = reinterpret_cast<const float *>(buf0);
        unsigned char *wg = buf1 + (1u << 20), *wu = buf2 + (1u << 20);
        float *out = reinterpret_cast<float *>(buf3);
        constexpr int64_t M = 256, N = 256, K = 256;
        constexpr int64_t rb = (K / 32) * 34;
        ok = q8_0_hmx_rows_glu<K, M>(
            [&](int64_t m) { return x + m * K; },
            [&](int64_t r) { return wg + r * rb; },
            [&](int64_t r) { return wu + r * rb; },
            [](int64_t) { return true; },
            N, out, N) ? 1 : 0;
    } else if (mode == 2) {
        // attention_decode_hmx WITH L2-DIRTY newest token (L-1) written by HVX right before call!
        // ctrl[1]=hd (128 or 256), ctrl[2]=qh, ctrl[3]=kvh, ctrl[4]=L, ctrl[5]=scale_bits
        // buf0: q[qh, hd] f32 | buf1: kv_cache [2, kvh, L_cap, hd] f16 (token L-1 initially ZERO in DDR!)
        // buf2: fresh_kv_last [2, kvh, hd] f16 (written into kv_cache[..., L-1, :] via cached HVX stores, NO FLUSH!)
        // buf3: acc[qh, hd] f32 | buf4: max[qh] f32 + sum[qh] f32
        const int64_t hd = int64_t(ctrl[1]), qh = int64_t(ctrl[2]), kvh = int64_t(ctrl[3]), L = int64_t(ctrl[4]);
        const int64_t L_cap = int64_t(ctrl[6]);
        uint32_t sb = uint32_t(ctrl[5]);
        float scale; memcpy(&scale, &sb, 4);
        const float *q = reinterpret_cast<const float *>(buf0);
        _Float16 *kv = reinterpret_cast<_Float16 *>(buf1);
        const _Float16 *fresh = reinterpret_cast<const _Float16 *>(buf2);
        float *acc = reinterpret_cast<float *>(buf3);
        float *pmax = reinterpret_cast<float *>(buf4);
        float *psum = pmax + qh;
        const int64_t v_off = kvh * L_cap * hd;
        // Write newest token (L-1) via CACHED HVX stores (dirty in L2, zero in DDR — exact qkv_rope behavior!)
        bool hvx_l = (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) && !qurt_hvx_lock(QURT_HVX_MODE_128B);
        for (int64_t h = 0; h < kvh; ++h) {
            _Float16 *kd = kv + (h * L_cap + (L - 1)) * hd;
            _Float16 *vd = kd + v_off;
            const _Float16 *ks = fresh + h * hd;
            const _Float16 *vs = fresh + (kvh + h) * hd;
            for (int64_t d = 0; d < hd; d += 64) {
                *reinterpret_cast<HVX_UVector *>(kd + d) = *reinterpret_cast<const HVX_UVector *>(ks + d);
                *reinterpret_cast<HVX_UVector *>(vd + d) = *reinterpret_cast<const HVX_UVector *>(vs + d);
            }
        }
        if (hvx_l) qurt_hvx_unlock();
        if (hd == 128) {
            ok = attention_decode_hmx<128>(
                [&](int64_t h) { return q + h * 128; },
                [&](int64_t h) { return pmax + h; },
                [&](int64_t h) { return psum + h; },
                [&](int64_t h) { return acc + h * 128; },
                [&](int64_t h, int64_t t) { return kv + (h * L_cap + t) * 128; },
                v_off, L, qh, kvh, scale) ? 1 : 0;
        } else {
            ok = attention_decode_hmx<256>(
                [&](int64_t h) { return q + h * 256; },
                [&](int64_t h) { return pmax + h; },
                [&](int64_t h) { return psum + h; },
                [&](int64_t h) { return acc + h * 256; },
                [&](int64_t h, int64_t t) { return kv + (h * L_cap + t) * 256; },
                v_off, L, qh, kvh, scale) ? 1 : 0;
        }
    } else if (mode == 3) {
        // attention_prefill_hmx (M=256, hd=128 or 256, ctrl[6]=online_fp16)
        const int64_t hd = int64_t(ctrl[1]), qh = int64_t(ctrl[2]), kvh = int64_t(ctrl[3]), M = int64_t(ctrl[4]);
        uint32_t sb = uint32_t(ctrl[5]);
        float scale; memcpy(&scale, &sb, 4);
        const bool fp16_sm = (ctrl[6] != 0);
        const float *q = reinterpret_cast<const float *>(buf0);
        const _Float16 *kv = reinterpret_cast<const _Float16 *>(buf1);
        float *acc = reinterpret_cast<float *>(buf3);
        float *pmax = reinterpret_cast<float *>(buf4);
        float *psum = pmax + M * qh;
        const int64_t v_off = kvh * M * hd;
        if (hd == 128) {
            if (fp16_sm)
                ok = attention_prefill_hmx<128, true>(
                    [&](int64_t s) { return q + s * 128; }, [&](int64_t s) { return pmax + s; },
                    [&](int64_t s) { return psum + s; }, [&](int64_t s) { return acc + s * 128; },
                    [&](int64_t h, int64_t t) { return kv + (h * M + t) * 128; },
                    v_off, 0, M, qh, kvh, scale) ? 1 : 0;
            else
                ok = attention_prefill_hmx<128, false>(
                    [&](int64_t s) { return q + s * 128; }, [&](int64_t s) { return pmax + s; },
                    [&](int64_t s) { return psum + s; }, [&](int64_t s) { return acc + s * 128; },
                    [&](int64_t h, int64_t t) { return kv + (h * M + t) * 128; },
                    v_off, 0, M, qh, kvh, scale) ? 1 : 0;
        } else {
            if (fp16_sm)
                ok = attention_prefill_hmx<256, true>(
                    [&](int64_t s) { return q + s * 256; }, [&](int64_t s) { return pmax + s; },
                    [&](int64_t s) { return psum + s; }, [&](int64_t s) { return acc + s * 256; },
                    [&](int64_t h, int64_t t) { return kv + (h * M + t) * 256; },
                    v_off, 0, M, qh, kvh, scale) ? 1 : 0;
            else
                ok = attention_prefill_hmx<256, false>(
                    [&](int64_t s) { return q + s * 256; }, [&](int64_t s) { return pmax + s; },
                    [&](int64_t s) { return psum + s; }, [&](int64_t s) { return acc + s * 256; },
                    [&](int64_t h, int64_t t) { return kv + (h * M + t) * 256; },
                    v_off, 0, M, qh, kvh, scale) ? 1 : 0;
        }
    } else if (mode == 4) {
        // gdn_delta_rule<128> (M=1 v81 UDMA-HVX + fused RMSNorm+SiLU gate)
        // buf0: qkv[8192] | buf1: state[32,128,128] | buf2: gates[64] + z[4096] + norm_w[128]
        // buf3: core[4096] | buf4: result[4096]
        const float *qkv = reinterpret_cast<const float *>(buf0);
        float *state = reinterpret_cast<float *>(buf1);
        const float *gates = reinterpret_cast<const float *>(buf2);
        const float *z = gates + 64;
        const float *nw = z + 4096;
        float *core = reinterpret_cast<float *>(buf3);
        float *res = reinterpret_cast<float *>(buf4);
        gdn_output_norm norm{z, nw, res, 1e-6f, true};
        bool fused = false;
        ok = gdn_delta_rule<128>(qkv, state, core, gates, 32, 16, 2, 128, true, 1e-6f, true, 1.0f / sqrtf(128.0f),
                                 &norm, nullptr, nullptr, &fused) && fused ? 1 : 0;
    } else if (mode == 5) {
        // ctrl[1] = submode: 0 -> gdn_chunk_rule<128> (M=ctrl[2]), 1 -> gdn_spec_replay_state_v81<128> (K=ctrl[2])
        const int sub = int(ctrl[1]);
        const int64_t M = int64_t(ctrl[2]);
        const float *qkv = reinterpret_cast<const float *>(buf0);
        float *state = reinterpret_cast<float *>(buf1);
        const float *gates = reinterpret_cast<const float *>(buf2);
        float *core = reinterpret_cast<float *>(buf3);
        const int64_t stride = (2 * 16 + 32) * 128;
        if (sub == 0) {
            ok = gdn_chunk_rule<128>(qkv, stride, state, core, 32 * 128, gates, M, 32, 16, 2, 128, true,
                                     1e-6f, true, 1.0f / sqrtf(128.0f)) ? 1 : 0;
        } else {
            ok = gdn_spec_replay_state_v81<128>(qkv, stride, state, gates, M, 32, 16, 2, 128, true, 1e-6f, true) ? 1 : 0;
        }
    } else if (mode == 6) {
        // moe_rows_router_vtcm_fp32 + moe_select (T=32, H=2048, E=256, K=8)
        // buf0: x[32, 2048] | buf1: router[256, 2048] | buf2: shared_gate[2048]
        // buf3: out_logits[32, 256] | buf4: out_ids[32, 8] (int32) + out_weights[32, 8] (f32) + out_shw[32] (f32)
        constexpr int64_t T = 32, H = 2048, E = 256;
        constexpr int K = 8;
        const float *x = reinterpret_cast<const float *>(buf0);
        const float *router = reinterpret_cast<const float *>(buf1);
        const float *sg = reinterpret_cast<const float *>(buf2);
        float *out_lg = reinterpret_cast<float *>(buf3);
        int *out_ids = reinterpret_cast<int *>(buf4);
        float *out_w = reinterpret_cast<float *>(out_ids + T * K);
        float *out_shw = out_w + T * K;
        moe_rows_reserve(T, H, 512, E, K);
        g_moe_rows.x_src = x;
        q8_0_matvec_vtcm_release();
        unsigned char *vtcm = hmx_acquire();
        ok = (vtcm && moe_rows_router_vtcm_fp32(router, T, H, E, vtcm, sg)) ? 1 : 0;
        if (vtcm) hmx_release();
        if (ok) {
            memcpy(out_lg, g_moe_rows.logits, size_t(T * E) * sizeof(float));
            memcpy(out_shw, g_moe_rows.shared_weight, size_t(T) * sizeof(float));
            bool hvx_l = (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) && !qurt_hvx_lock(QURT_HVX_MODE_128B);
            for (int64_t t = 0; t < T; ++t) {
                moe_select(g_moe_rows.logits + t * E, E, K, true, out_ids + t * K, out_w + t * K);
            }
            if (hvx_l) qurt_hvx_unlock();
        }
        g_moe_rows.x_src = nullptr;
    } else if (mode == 7) {
        // norm_apply_row + math_hvx (exp_n<4>, rsqrt_n, sigmoid_gate_n) + argmax_dense (N=151936)
        // buf0: x_norm[2048] + scale[2048] + bias[2048] | buf1: math_in[128] (exp, rsqrt, sig_a, sig_b)
        // buf2: logits[151936] | buf3: norm_out[2048] + exp_out[128] + rsqrt_out[128] + sig_out[128] | buf4: argmax_idx(i64)
        const float *xn = reinterpret_cast<const float *>(buf0);
        const float *sc = xn + 2048, *bi = sc + 2048;
        const float *mi = reinterpret_cast<const float *>(buf1);
        const float *lg = reinterpret_cast<const float *>(buf2);
        float *no = reinterpret_cast<float *>(buf3);
        float *eo = no + 2048, *ro = eo + 128, *so = ro + 128;
        int64_t *am_out = reinterpret_cast<int64_t *>(buf4);
        bool hvx_l = (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) && !qurt_hvx_lock(QURT_HVX_MODE_128B);
        float ss = 0.0f;
        for (int i = 0; i < 2048; ++i) ss += xn[i] * xn[i];
        float inv_std = 1.0f / sqrtf(ss / 2048.0f + 1e-6f);
        bool ok1 = norm_apply_row<2048>(xn, sc, bi, no, 0.0f, inv_std);
        HVX_Vector ev[4], rv[4], sa[4], sb[4], sr[4];
        for (int k = 0; k < 4; ++k) {
            ev[k] = *reinterpret_cast<const HVX_UVector *>(mi + k * 32);
            rv[k] = *reinterpret_cast<const HVX_UVector *>(mi + 128 + k * 32);
            sa[k] = *reinterpret_cast<const HVX_UVector *>(mi + 256 + k * 32);
            sb[k] = *reinterpret_cast<const HVX_UVector *>(mi + 384 + k * 32);
        }
        hvx_exp_n<4>(ev);
        hvx_rsqrt_n<4>(rv);
        hvx_sigmoid_gate_n<4>(sr, sa, sb);
        for (int k = 0; k < 4; ++k) {
            *reinterpret_cast<HVX_UVector *>(eo + k * 32) = ev[k];
            *reinterpret_cast<HVX_UVector *>(ro + k * 32) = rv[k];
            *reinterpret_cast<HVX_UVector *>(so + k * 32) = sr[k];
        }
        if (hvx_l) qurt_hvx_unlock();
        float best = -__builtin_inff();
        int64_t best_i = 151936;
        bool ok2 = argmax_dense<151936>([](int64_t) { return true; }, [&](int64_t i) { return lg + i; },
                                        [](int64_t i) { return i; }, best, best_i);
        am_out[0] = best_i;
        ok = (ok1 && ok2) ? 1 : 0;
    }

    ctrl[8] = uint64_t(ok);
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
