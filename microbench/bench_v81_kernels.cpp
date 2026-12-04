#include <ftt/ftt.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include "HAP_dcvs.h"
#include <qurt.h>
#include <ftt/arch/hexagon/pool.h>
#include <ftt/arch/hexagon/q8_0_hvx.h>
#include <ftt/arch/hexagon/kquant_hvx.h>
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <ftt/arch/hexagon/moe_hvx.h>
#include <ftt/arch/hexagon/gdn_hvx.h>

using namespace ftt::hexagon;

static void vote_turbo() {
    static int voted = 0; static int client = 0;
    if (voted) return;
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_apptype; req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    HAP_power_set(&client, &req);
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE; req.dcvs_v3.dcvs_enable = FALSE;
    req.dcvs_v3.set_bus_params = TRUE;
    req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable = TRUE; req.dcvs_v3.set_sleep_disable = TRUE;
    req.dcvs_v3.sleep_disable = TRUE;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    HAP_set_dcvs_v3_protected_bus_corners(&req, 1);
    HAP_set_ddr_perf_mode(&req, 1);
#endif
    HAP_power_set(&client, &req);
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX; req.hvx.power_up = TRUE;
    HAP_power_set(&client, &req);
    voted = 1;
}

// ---- EXP 1: moe_dequant_q4k_units_hmx<true> (baseline vs vlut16+qf16) ----
extern "C" __attribute__((noinline)) void deq_base(const unsigned char *units, int64_t count, unsigned char *target) {
    moe_dequant_q4k_units_hmx<true>(units, count, target);
}

// Build 16-entry FP16 LUT for Q6_Wh_vlut16_VbVhI(idx, lut, 0):
// In 128B HVX, vlut16 reads 16 halfwords from lut at halfwords [2*k] for even/odd or [0..15] repeated?
// Wait: let's test the exact layout! On 128B HVX, Vv has 64 halfwords = 4 banks of 16 halfwords,
// where vlut16(Vu.b, Vv.h, m) looks up table[idx] in Vv.h[2*idx] (even halfwords) OR Vv.h[4*idx + ...]?
// Specifically, in HVX ISA V6_vlutvwh:
//   For i in 0..63:
//     even byte e = Vu.b[2*i], odd byte o = Vu.b[2*i+1]
//     bank = (i & 3)  (for 128B, 4 banks of 16 halfwords -> actually Vv.h[2*(idx & 15) + ...]!)
// Wait: let's verify! In qhmath_hvx_vector.h, c0_coeff_dv.lo had 32 values at even halfwords 0,2,4..62,
// meaning for idx in 0..15, halfword [2*idx] and [2*idx+1]? Let's initialize both [2*k] and [2*k+1] = fp16(k)
// for k=0..15 AND [32+2*k], [32+2*k+1] = fp16(k)! Wait: in 64 halfwords, 2*k+0 and 2*k+1 for k=0..15 is 32 halfwords,
// repeated twice = 64 halfwords! Let's check both in the test!
extern "C" __attribute__((noinline)) void deq_vlut16(const unsigned char *units, int64_t count, unsigned char *target) {
    using fmt = kq_format<kq_encoding::q4_k>;
    auto *dst = reinterpret_cast<HVX_Vector *>(target);
    const HVX_Vector mask15 = Q6_Vb_vsplat_R(15);
    // FP16 bit patterns for 0.0h .. 15.0h
    alignas(128) static const uint16_t k_lut_raw[64] = {
        // Test layout: Vv.h[2*k] = fp16(k), Vv.h[2*k+1] = fp16(k) for k=0..15, repeated for upper 32 halfwords
        0x0000,0x0000, 0x3c00,0x3c00, 0x4000,0x4000, 0x4200,0x4200,
        0x4400,0x4400, 0x4500,0x4500, 0x4600,0x4600, 0x4700,0x4700,
        0x4800,0x4800, 0x4880,0x4880, 0x4900,0x4900, 0x4980,0x4980,
        0x4a00,0x4a00, 0x4a80,0x4a80, 0x4b00,0x4b00, 0x4b80,0x4b80,
        0x0000,0x0000, 0x3c00,0x3c00, 0x4000,0x4000, 0x4200,0x4200,
        0x4400,0x4400, 0x4500,0x4500, 0x4600,0x4600, 0x4700,0x4700,
        0x4800,0x4800, 0x4880,0x4880, 0x4900,0x4900, 0x4980,0x4980,
        0x4a00,0x4a00, 0x4a80,0x4a80, 0x4b00,0x4b00, 0x4b80,0x4b80,
    };
    const HVX_Vector lut = *reinterpret_cast<const HVX_Vector *>(k_lut_raw);
    for (int64_t u = 0; u < count; ++u) {
        const unsigned char *unit = units + u * fmt::unit_bytes;
        HVX_Vector *const tiles = dst + u * fmt::unit_tiles * 16;
        const unsigned char *header = unit + fmt::header;
        const HVX_Vector h0 = kq_load(header);
        const HVX_Vector d = Q6_Vh_vshuffe_VhVh(h0, h0), dmin = Q6_Vh_vshuffo_VhVh(h0, h0);
        const kq_scale_bytes sb = kq_scales(header);
        for (int half = 0; half < 2; ++half) {
            HVX_Vector s[4], o[4];
            kq_bytes_to_hf_dup<false>(half == 0 ? sb.sc_lo : sb.sc_hi, s);
            kq_bytes_to_hf_dup<false>(half == 0 ? sb.m_lo : sb.m_hi, o);
            for (int g = 0; g < 4; ++g) {
                s[g] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(s[g], d));
                o[g] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(o[g], dmin));
            }
            for (int lt = 0; lt < 2; ++lt) {
                const int t = half * 2 + lt;
                HVX_Vector *a = tiles + (2 * t) * 16, *h = a + 16;
                const HVX_Vector sa = s[2 * lt], oa = o[2 * lt];
                const HVX_Vector sh = s[2 * lt + 1], oh = o[2 * lt + 1];
#pragma clang loop unroll_count(2)
                for (int v = 0; v < 8; ++v) {
                    const HVX_Vector raw = *reinterpret_cast<const HVX_Vector *>(unit + t * 1024 + v * 128);
                    // raw has halfwords [h0, h32, h1, h33, ...]; vdeal_Vh -> [0..63, 64..127]; vshuff_Vb -> [0,64,1,65,...]
                    const HVX_Vector m = Q6_Vb_vshuff_Vb(Q6_Vh_vdeal_Vh(raw));
                    const HVX_Vector low = Q6_V_vand_VV(m, mask15);
                    const HVX_Vector high = Q6_Vub_vlsr_VubR(m, 4);
                    const HVX_VectorPair l = Q6_Wh_vlut16_VbVhI(low, lut, 0);
                    const HVX_VectorPair w = Q6_Wh_vlut16_VbVhI(high, lut, 0);
                    a[2 * v]     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(l), sa), oa));
                    a[2 * v + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(l), sa), oa));
                    h[2 * v]     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(w), sh), oh));
                    h[2 * v + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(w), sh), oh));
                }
            }
        }
    }
}

// Variant 1b: v81 Native IEEE FP16 FMA (Q6_Vhf_vmpyacc_VhfVhfVhf) + zero-spill peeled software pipeline!
template <bool I8Layout>
__attribute__((noinline)) static void deq_pair_fma(
    const HVX_Vector *__restrict src, HVX_Vector *__restrict a, HVX_Vector *__restrict h,
    HVX_Vector sa, HVX_Vector neg_oa, HVX_Vector sh, HVX_Vector neg_oh) {
    const HVX_Vector mask15 = Q6_Vb_vsplat_R(15);
    HVX_Vector n_cur = I8Layout ? Q6_Vh_vdeal_Vh(src[0]) : src[0];
    HVX_VectorPair l_cur = Q6_Wh_vunpack_Vb(Q6_V_vand_VV(n_cur, mask15));
    HVX_VectorPair w_cur = Q6_Wh_vunpack_Vb(Q6_Vub_vlsr_VubR(n_cur, 4));
    for (int v = 0; v < 7; ++v) {
        const HVX_Vector f0 = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(l_cur));
        const HVX_Vector f1 = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(l_cur));
        const HVX_Vector f2 = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(w_cur));
        const HVX_Vector f3 = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(w_cur));
        n_cur = I8Layout ? Q6_Vh_vdeal_Vh(src[v + 1]) : src[v + 1];
        l_cur = Q6_Wh_vunpack_Vb(Q6_V_vand_VV(n_cur, mask15));
        w_cur = Q6_Wh_vunpack_Vb(Q6_Vub_vlsr_VubR(n_cur, 4));
        a[2 * v]     = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oa, f0, sa);
        a[2 * v + 1] = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oa, f1, sa);
        h[2 * v]     = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oh, f2, sh);
        h[2 * v + 1] = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oh, f3, sh);
    }
    a[14] = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oa, Q6_Vhf_vcvt_Vh(Q6_V_lo_W(l_cur)), sa);
    a[15] = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oa, Q6_Vhf_vcvt_Vh(Q6_V_hi_W(l_cur)), sa);
    h[14] = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oh, Q6_Vhf_vcvt_Vh(Q6_V_lo_W(w_cur)), sh);
    h[15] = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oh, Q6_Vhf_vcvt_Vh(Q6_V_hi_W(w_cur)), sh);
}

extern "C" __attribute__((noinline)) void deq_pipelined(const unsigned char *__restrict units, int64_t count,
                                                        unsigned char *__restrict target) {
    using fmt = kq_format<kq_encoding::q4_k>;
    auto *__restrict dst = reinterpret_cast<HVX_Vector *>(target);
    const HVX_Vector six = Q6_Vb_vsplat_R(63), four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
    const HVX_Vector sign_h = Q6_Vh_vsplat_R(int32_t(0x8000u));
    for (int64_t u = 0; u < count; ++u) {
        const unsigned char *__restrict unit = units + u * fmt::unit_bytes;
        HVX_Vector *__restrict tiles = dst + u * fmt::unit_tiles * 16;
        const HVX_Vector *__restrict hdr = reinterpret_cast<const HVX_Vector *>(unit + fmt::header);
        const HVX_Vector h0 = hdr[0], ha = hdr[1], hb = hdr[2], hc = hdr[3];
        const HVX_Vector d = Q6_Vh_vshuffe_VhVh(h0, h0);
        const HVX_Vector neg_dmin = Q6_V_vxor_VV(Q6_Vh_vshuffo_VhVh(h0, h0), sign_h);
        const HVX_Vector sc_lo = Q6_V_vand_VV(ha, six);
        const HVX_Vector m_lo  = Q6_V_vand_VV(hb, six);
        const HVX_Vector sc_hi = Q6_V_vor_VV(Q6_V_vand_VV(hc, four), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(ha, 2), top));
        const HVX_Vector m_hi  = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(hc, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hb, 2), top));
        HVX_Vector s0[4], o0[4];
        kq_bytes_to_hf_dup<false>(sc_lo, s0);
        kq_bytes_to_hf_dup<false>(m_lo, o0);
        for (int g = 0; g < 4; ++g) {
            s0[g] = Q6_Vhf_vmpy_VhfVhf(s0[g], d);
            o0[g] = Q6_Vhf_vmpy_VhfVhf(o0[g], neg_dmin);
        }
        deq_pair_fma<true>(reinterpret_cast<const HVX_Vector *>(unit + 0 * 1024), tiles + 0 * 16, tiles + 1 * 16, s0[0], o0[0], s0[1], o0[1]);
        deq_pair_fma<true>(reinterpret_cast<const HVX_Vector *>(unit + 1 * 1024), tiles + 2 * 16, tiles + 3 * 16, s0[2], o0[2], s0[3], o0[3]);
        HVX_Vector s1[4], o1[4];
        kq_bytes_to_hf_dup<false>(sc_hi, s1);
        kq_bytes_to_hf_dup<false>(m_hi, o1);
        for (int g = 0; g < 4; ++g) {
            s1[g] = Q6_Vhf_vmpy_VhfVhf(s1[g], d);
            o1[g] = Q6_Vhf_vmpy_VhfVhf(o1[g], neg_dmin);
        }
        deq_pair_fma<true>(reinterpret_cast<const HVX_Vector *>(unit + 2 * 1024), tiles + 4 * 16, tiles + 5 * 16, s1[0], o1[0], s1[1], o1[1]);
        deq_pair_fma<true>(reinterpret_cast<const HVX_Vector *>(unit + 3 * 1024), tiles + 6 * 16, tiles + 7 * 16, s1[2], o1[2], s1[3], o1[3]);
    }
}

// Variant 1c: v81 vlut16 + Native IEEE FP16 FMA!
__attribute__((noinline)) static void deq_pair_vlut_fma(
    const HVX_Vector *__restrict src, HVX_Vector *__restrict a, HVX_Vector *__restrict h,
    HVX_Vector sa, HVX_Vector neg_oa, HVX_Vector sh, HVX_Vector neg_oh, HVX_Vector lut) {
    const HVX_Vector mask15 = Q6_Vb_vsplat_R(15);
    HVX_Vector m = Q6_Vb_vshuff_Vb(Q6_Vh_vdeal_Vh(src[0]));
    HVX_VectorPair l = Q6_Wh_vlut16_VbVhI(Q6_V_vand_VV(m, mask15), lut, 0);
    HVX_VectorPair w = Q6_Wh_vlut16_VbVhI(Q6_Vub_vlsr_VubR(m, 4), lut, 0);
    for (int v = 0; v < 7; ++v) {
        const HVX_Vector f0 = Q6_V_lo_W(l), f1 = Q6_V_hi_W(l);
        const HVX_Vector f2 = Q6_V_lo_W(w), f3 = Q6_V_hi_W(w);
        m = Q6_Vb_vshuff_Vb(Q6_Vh_vdeal_Vh(src[v + 1]));
        l = Q6_Wh_vlut16_VbVhI(Q6_V_vand_VV(m, mask15), lut, 0);
        w = Q6_Wh_vlut16_VbVhI(Q6_Vub_vlsr_VubR(m, 4), lut, 0);
        a[2 * v]     = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oa, f0, sa);
        a[2 * v + 1] = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oa, f1, sa);
        h[2 * v]     = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oh, f2, sh);
        h[2 * v + 1] = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oh, f3, sh);
    }
    a[14] = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oa, Q6_V_lo_W(l), sa);
    a[15] = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oa, Q6_V_hi_W(l), sa);
    h[14] = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oh, Q6_V_lo_W(w), sh);
    h[15] = Q6_Vhf_vmpyacc_VhfVhfVhf(neg_oh, Q6_V_hi_W(w), sh);
}

extern "C" __attribute__((noinline)) void deq_restrict_u2(const unsigned char *__restrict units, int64_t count,
                                                          unsigned char *__restrict target) {
    using fmt = kq_format<kq_encoding::q4_k>;
    auto *__restrict dst = reinterpret_cast<HVX_Vector *>(target);
    const HVX_Vector six = Q6_Vb_vsplat_R(63), four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
    const HVX_Vector sign_h = Q6_Vh_vsplat_R(int32_t(0x8000u));
    alignas(128) static const uint16_t k_lut_raw[64] = {
        0x0000,0x0000, 0x3c00,0x3c00, 0x4000,0x4000, 0x4200,0x4200,
        0x4400,0x4400, 0x4500,0x4500, 0x4600,0x4600, 0x4700,0x4700,
        0x4800,0x4800, 0x4880,0x4880, 0x4900,0x4900, 0x4980,0x4980,
        0x4a00,0x4a00, 0x4a80,0x4a80, 0x4b00,0x4b00, 0x4b80,0x4b80,
        0x0000,0x0000, 0x3c00,0x3c00, 0x4000,0x4000, 0x4200,0x4200,
        0x4400,0x4400, 0x4500,0x4500, 0x4600,0x4600, 0x4700,0x4700,
        0x4800,0x4800, 0x4880,0x4880, 0x4900,0x4900, 0x4980,0x4980,
        0x4a00,0x4a00, 0x4a80,0x4a80, 0x4b00,0x4b00, 0x4b80,0x4b80,
    };
    const HVX_Vector lut = *reinterpret_cast<const HVX_Vector *>(k_lut_raw);
    for (int64_t u = 0; u < count; ++u) {
        const unsigned char *__restrict unit = units + u * fmt::unit_bytes;
        HVX_Vector *__restrict tiles = dst + u * fmt::unit_tiles * 16;
        const HVX_Vector *__restrict hdr = reinterpret_cast<const HVX_Vector *>(unit + fmt::header);
        const HVX_Vector h0 = hdr[0], ha = hdr[1], hb = hdr[2], hc = hdr[3];
        const HVX_Vector d = Q6_Vh_vshuffe_VhVh(h0, h0);
        const HVX_Vector neg_dmin = Q6_V_vxor_VV(Q6_Vh_vshuffo_VhVh(h0, h0), sign_h);
        const HVX_Vector sc_lo = Q6_V_vand_VV(ha, six);
        const HVX_Vector m_lo  = Q6_V_vand_VV(hb, six);
        const HVX_Vector sc_hi = Q6_V_vor_VV(Q6_V_vand_VV(hc, four), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(ha, 2), top));
        const HVX_Vector m_hi  = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(hc, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hb, 2), top));
        HVX_Vector s0[4], o0[4];
        kq_bytes_to_hf_dup<false>(sc_lo, s0);
        kq_bytes_to_hf_dup<false>(m_lo, o0);
        for (int g = 0; g < 4; ++g) {
            s0[g] = Q6_Vhf_vmpy_VhfVhf(s0[g], d);
            o0[g] = Q6_Vhf_vmpy_VhfVhf(o0[g], neg_dmin);
        }
        deq_pair_vlut_fma(reinterpret_cast<const HVX_Vector *>(unit + 0 * 1024), tiles + 0 * 16, tiles + 1 * 16, s0[0], o0[0], s0[1], o0[1], lut);
        deq_pair_vlut_fma(reinterpret_cast<const HVX_Vector *>(unit + 1 * 1024), tiles + 2 * 16, tiles + 3 * 16, s0[2], o0[2], s0[3], o0[3], lut);
        HVX_Vector s1[4], o1[4];
        kq_bytes_to_hf_dup<false>(sc_hi, s1);
        kq_bytes_to_hf_dup<false>(m_hi, o1);
        for (int g = 0; g < 4; ++g) {
            s1[g] = Q6_Vhf_vmpy_VhfVhf(s1[g], d);
            o1[g] = Q6_Vhf_vmpy_VhfVhf(o1[g], neg_dmin);
        }
        deq_pair_vlut_fma(reinterpret_cast<const HVX_Vector *>(unit + 2 * 1024), tiles + 4 * 16, tiles + 5 * 16, s1[0], o1[0], s1[1], o1[1], lut);
        deq_pair_vlut_fma(reinterpret_cast<const HVX_Vector *>(unit + 3 * 1024), tiles + 6 * 16, tiles + 7 * 16, s1[2], o1[2], s1[3], o1[3], lut);
    }
}

// ---- EXP 2: Bank-conflict-free (BOTH x_vtcm AND w_vtcm padded!) 4x4 VTCM exact FP32 Router ----
static void router_vtcm_opt(const float *router, int64_t T, int64_t H, int64_t E, unsigned char *vtcm, float *logits_out) {
    // Pad BOTH x_vtcm AND w_vtcm stride to H + 32 floats (8320 B -> odd multiple of 128B -> zero bank conflict on BOTH x and w!)
    const int64_t x_stride = H + 32;
    const int64_t w_stride = H + 32;
    const uint64_t x_bytes = (uint64_t(T) * uint64_t(x_stride) * 4u + 2047u) & ~uint64_t(2047u);
    const uint64_t w_bytes = (uint64_t(E) * uint64_t(w_stride) * 4u + 2047u) & ~uint64_t(2047u);
    if (x_bytes + w_bytes > hmx_vtcm_bytes) return;
    moe_rows_scratch &s = g_moe_rows;
    float *const x_vtcm = reinterpret_cast<float *>(vtcm);
    float *const w_vtcm = reinterpret_cast<float *>(vtcm + x_bytes);
    const int64_t n_vec = H / 32;

    auto stage_fn = [&](unsigned part, unsigned parts) {
        const int64_t t0 = T * part / parts, t1 = T * (part + 1) / parts;
        for (int64_t t = t0; t < t1; ++t) {
            const HVX_Vector *src = reinterpret_cast<const HVX_Vector *>(s.x + t * H);
            HVX_Vector *dst = reinterpret_cast<HVX_Vector *>(x_vtcm + t * x_stride);
            for (int64_t i = 0; i < n_vec; ++i) dst[i] = src[i];
        }
        const int64_t e0 = E * part / parts, e1 = E * (part + 1) / parts;
        if (e0 < e1) {
            const unsigned row_bytes = unsigned(H * 4);
            udma_ring &ring = g_udma_rings[part];
            udma_descriptor *last = nullptr;
            for (int64_t e = e0; e < e1; ++e)
                last = udma_push(ring, router + e * H, w_vtcm + e * w_stride, row_bytes);
            if (last) udma_wait(last);
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(stage_fn) *>(o))(p, ps); }, &stage_fn);

    // 4-expert x 4-token qf32 blocking + 32-bit int loop0 + BOTH x and w padded stride H+32!
    auto gemm_fn = [&](unsigned part, unsigned parts) {
        const int64_t e0 = E * part / parts, e1 = E * (part + 1) / parts;
        const int t_blocks = int(T / 4);
        const int t_stagger = t_blocks > 0 ? int((int64_t(t_blocks) * part) / parts) : 0;
        const int n_vec_i = int(n_vec);
        auto extract_f32 = [](HVX_Vector v, int lane) __attribute__((always_inline)) -> float {
            int32_t bits = Q6_R_vextract_VR(v, lane * 4);
            float out;
            memcpy(&out, &bits, 4);
            return out;
        };
        auto store4 = [&](HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3, float *__restrict dst) __attribute__((always_inline)) {
            HVX_Vector rr[4] = {Q6_Vsf_equals_Vqf32(v0), Q6_Vsf_equals_Vqf32(v1),
                                Q6_Vsf_equals_Vqf32(v2), Q6_Vsf_equals_Vqf32(v3)};
            const HVX_Vector sum = hvx_sum_rows_sf<4>(rr);
            dst[0] = extract_f32(sum, gdn_row_lane<4>(0));
            dst[1] = extract_f32(sum, gdn_row_lane<4>(1));
            dst[2] = extract_f32(sum, gdn_row_lane<4>(2));
            dst[3] = extract_f32(sum, gdn_row_lane<4>(3));
        };
        for (int64_t e = e0; e < e1; e += 4) {
            const HVX_Vector *__restrict w0_base = reinterpret_cast<const HVX_Vector *>(w_vtcm + (e + 0) * w_stride);
            const HVX_Vector *__restrict w1_base = reinterpret_cast<const HVX_Vector *>(w_vtcm + (e + 1) * w_stride);
            const HVX_Vector *__restrict w2_base = reinterpret_cast<const HVX_Vector *>(w_vtcm + (e + 2) * w_stride);
            const HVX_Vector *__restrict w3_base = reinterpret_cast<const HVX_Vector *>(w_vtcm + (e + 3) * w_stride);
            for (int tb_i = 0; tb_i < t_blocks; ++tb_i) {
                int tb = tb_i + t_stagger;
                if (tb >= t_blocks) tb -= t_blocks;
                const int64_t t = int64_t(tb) * 4;
                const HVX_Vector *__restrict w0 = w0_base;
                const HVX_Vector *__restrict w1 = w1_base;
                const HVX_Vector *__restrict w2 = w2_base;
                const HVX_Vector *__restrict w3 = w3_base;
                const HVX_Vector *__restrict x0 = reinterpret_cast<const HVX_Vector *>(x_vtcm + (t + 0) * x_stride);
                const HVX_Vector *__restrict x1 = reinterpret_cast<const HVX_Vector *>(x_vtcm + (t + 1) * x_stride);
                const HVX_Vector *__restrict x2 = reinterpret_cast<const HVX_Vector *>(x_vtcm + (t + 2) * x_stride);
                const HVX_Vector *__restrict x3 = reinterpret_cast<const HVX_Vector *>(x_vtcm + (t + 3) * x_stride);
                HVX_Vector vw0 = *w0++, vw1 = *w1++, vw2 = *w2++, vw3 = *w3++;
                HVX_Vector vx0 = *x0++, vx1 = *x1++, vx2 = *x2++, vx3 = *x3++;
                HVX_Vector a00 = Q6_Vqf32_vmpy_VsfVsf(vx0, vw0), a01 = Q6_Vqf32_vmpy_VsfVsf(vx0, vw1);
                HVX_Vector a02 = Q6_Vqf32_vmpy_VsfVsf(vx0, vw2), a03 = Q6_Vqf32_vmpy_VsfVsf(vx0, vw3);
                HVX_Vector a10 = Q6_Vqf32_vmpy_VsfVsf(vx1, vw0), a11 = Q6_Vqf32_vmpy_VsfVsf(vx1, vw1);
                HVX_Vector a12 = Q6_Vqf32_vmpy_VsfVsf(vx1, vw2), a13 = Q6_Vqf32_vmpy_VsfVsf(vx1, vw3);
                HVX_Vector a20 = Q6_Vqf32_vmpy_VsfVsf(vx2, vw0), a21 = Q6_Vqf32_vmpy_VsfVsf(vx2, vw1);
                HVX_Vector a22 = Q6_Vqf32_vmpy_VsfVsf(vx2, vw2), a23 = Q6_Vqf32_vmpy_VsfVsf(vx2, vw3);
                HVX_Vector a30 = Q6_Vqf32_vmpy_VsfVsf(vx3, vw0), a31 = Q6_Vqf32_vmpy_VsfVsf(vx3, vw1);
                HVX_Vector a32 = Q6_Vqf32_vmpy_VsfVsf(vx3, vw2), a33 = Q6_Vqf32_vmpy_VsfVsf(vx3, vw3);
                for (int i = 1; i < n_vec_i; ++i) {
                    vw0 = *w0++; vw1 = *w1++; vw2 = *w2++; vw3 = *w3++;
                    vx0 = *x0++; vx1 = *x1++; vx2 = *x2++; vx3 = *x3++;
                    a00 = Q6_Vqf32_vadd_Vqf32Vqf32(a00, Q6_Vqf32_vmpy_VsfVsf(vx0, vw0));
                    a01 = Q6_Vqf32_vadd_Vqf32Vqf32(a01, Q6_Vqf32_vmpy_VsfVsf(vx0, vw1));
                    a02 = Q6_Vqf32_vadd_Vqf32Vqf32(a02, Q6_Vqf32_vmpy_VsfVsf(vx0, vw2));
                    a03 = Q6_Vqf32_vadd_Vqf32Vqf32(a03, Q6_Vqf32_vmpy_VsfVsf(vx0, vw3));
                    a10 = Q6_Vqf32_vadd_Vqf32Vqf32(a10, Q6_Vqf32_vmpy_VsfVsf(vx1, vw0));
                    a11 = Q6_Vqf32_vadd_Vqf32Vqf32(a11, Q6_Vqf32_vmpy_VsfVsf(vx1, vw1));
                    a12 = Q6_Vqf32_vadd_Vqf32Vqf32(a12, Q6_Vqf32_vmpy_VsfVsf(vx1, vw2));
                    a13 = Q6_Vqf32_vadd_Vqf32Vqf32(a13, Q6_Vqf32_vmpy_VsfVsf(vx1, vw3));
                    a20 = Q6_Vqf32_vadd_Vqf32Vqf32(a20, Q6_Vqf32_vmpy_VsfVsf(vx2, vw0));
                    a21 = Q6_Vqf32_vadd_Vqf32Vqf32(a21, Q6_Vqf32_vmpy_VsfVsf(vx2, vw1));
                    a22 = Q6_Vqf32_vadd_Vqf32Vqf32(a22, Q6_Vqf32_vmpy_VsfVsf(vx2, vw2));
                    a23 = Q6_Vqf32_vadd_Vqf32Vqf32(a23, Q6_Vqf32_vmpy_VsfVsf(vx2, vw3));
                    a30 = Q6_Vqf32_vadd_Vqf32Vqf32(a30, Q6_Vqf32_vmpy_VsfVsf(vx3, vw0));
                    a31 = Q6_Vqf32_vadd_Vqf32Vqf32(a31, Q6_Vqf32_vmpy_VsfVsf(vx3, vw1));
                    a32 = Q6_Vqf32_vadd_Vqf32Vqf32(a32, Q6_Vqf32_vmpy_VsfVsf(vx3, vw2));
                    a33 = Q6_Vqf32_vadd_Vqf32Vqf32(a33, Q6_Vqf32_vmpy_VsfVsf(vx3, vw3));
                }
                store4(a00, a01, a02, a03, logits_out + (t + 0) * E + e);
                store4(a10, a11, a12, a13, logits_out + (t + 1) * E + e);
                store4(a20, a21, a22, a23, logits_out + (t + 2) * E + e);
                store4(a30, a31, a32, a33, logits_out + (t + 3) * E + e);
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(gemm_fn) *>(o))(p, ps); }, &gemm_fn);
}

// ---- EXP 3: Pure W4A16 kq_unit_dot<q4_k> (baseline vs qf32 epilogue) ----
__attribute__((always_inline)) static HVX_Vector kq_unit_dot_q4k_qf32(const kq_matvec_job &job,
                                                                      const unsigned char *unit, int64_t index,
                                                                      HVX_Vector acc_sf) {
    using fmt = kq_format<kq_encoding::q4_k>;
    const int64_t block0 = index * fmt::unit_tiles;
    const unsigned char *header = unit + fmt::header;
    const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(kq_vload<true>(header));
    const HVX_Vector d = Q6_V_lo_W(dm), dmin = Q6_V_hi_W(dm);
    const HVX_Vector a = kq_vload<true>(header + 128), b = kq_vload<true>(header + 256),
                     c = kq_vload<true>(header + 384);
    const HVX_Vector six = Q6_Vb_vsplat_R(63), four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
    HVX_Vector acc_qf = Q6_Vqf32_vadd_VsfVsf(acc_sf, Q6_V_vzero());
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const HVX_Vector scb = half ? Q6_V_vor_VV(Q6_V_vand_VV(c, four), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 2), top))
                                    : Q6_V_vand_VV(a, six);
        const HVX_Vector mnb = half ? Q6_V_vor_VV(Q6_Vub_vlsr_VubR(c, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(b, 2), top))
                                    : Q6_V_vand_VV(b, six);
        HVX_Vector sc[4], mn[4];
        kq_bytes_to_words(scb, sc);
        kq_bytes_to_words(mnb, mn);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = 2 * half + p;
            kq_dots dots{Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
            const int64_t ba = block0 + 2 * t, bb = ba + 1;
            const uint64_t *wa = reinterpret_cast<const uint64_t *>(job.words + ba * 16);
            const uint64_t *wb = reinterpret_cast<const uint64_t *>(job.words + bb * 16);
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                HVX_Vector low, high;
                kq_codes<kq_encoding::q4_k, true>(unit, t, v, low, high);
                const HVX_VectorPair l = Q6_Wh_vunpack_Vb(low), h = Q6_Wh_vunpack_Vb(high);
                const uint64_t xa = wa[v], xb = wb[v];
                dots.a0 = Q6_Vw_vdmpyacc_VwVhRh_sat(dots.a0, Q6_V_lo_W(l), static_cast<int>(uint32_t(xa)));
                dots.b0 = Q6_Vw_vdmpyacc_VwVhRh_sat(dots.b0, Q6_V_lo_W(h), static_cast<int>(uint32_t(xb)));
                dots.a1 = Q6_Vw_vdmpyacc_VwVhRh_sat(dots.a1, Q6_V_hi_W(l), static_cast<int>(uint32_t(xa >> 32)));
                dots.b1 = Q6_Vw_vdmpyacc_VwVhRh_sat(dots.b1, Q6_V_hi_W(h), static_cast<int>(uint32_t(xb >> 32)));
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int g = 2 * p + e;
                const int64_t blk = e ? bb : ba;
                const HVX_Vector dot = e ? Q6_Vw_vadd_VwVw(dots.b0, dots.b1) : Q6_Vw_vadd_VwVw(dots.a0, dots.a1);
                // Exact 23-bit qf32: ds_s = (d * scale) * sc; dmn_s = (dmin * sum) * mn
                const HVX_Vector ds = Q6_Vqf32_vmpy_VsfVsf(d, Q6_Vsf_equals_Vw(sc[g]));
                const HVX_Vector dmn = Q6_Vqf32_vmpy_VsfVsf(dmin, Q6_Vsf_equals_Vw(mn[g]));
                const HVX_Vector term = Q6_Vqf32_vmpy_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot), hvx_f32(job.scales[blk])), ds);
                const HVX_Vector sub = Q6_Vqf32_vmpy_Vqf32Vqf32(
                    dmn, Q6_Vqf32_vadd_VsfVsf(hvx_f32(job.sums[blk]), Q6_V_vzero()));
                acc_qf = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf, Q6_Vqf32_vsub_Vqf32Vqf32(term, sub));
            }
        }
    }
    return Q6_Vsf_equals_Vqf32(acc_qf);
}

extern "C" int flagmega_launch(void **arguments, void *stream) {
    (void)stream;
    vote_turbo();
    uint64_t *res = reinterpret_cast<uint64_t *>(arguments[0]);
    const unsigned char *w_q4k = reinterpret_cast<const unsigned char *>(arguments[1]);  // 9.44 MB (8192 x 2048 Q4_K)
    const float *x_rows = reinterpret_cast<const float *>(arguments[2]);                 // 2 MB (256 x 2048 FP32)
    const float *router = reinterpret_cast<const float *>(arguments[3]);                 // 2 MB (256 x 2048 FP32)
    float *out_a = reinterpret_cast<float *>(arguments[4]);                              // 256*256 floats
    float *out_b = reinterpret_cast<float *>(arguments[5]);                              // 256*256 floats

    // ---- EXP 1: dequant pcycles & exactness ----
    {
        q8_0_matvec_vtcm_release();
        unsigned char *vtcm = hmx_acquire();
        memcpy(vtcm, w_q4k, 4 * 4608);
        unsigned char *dst_base = vtcm + 65536;
        unsigned char *dst_lut  = vtcm + 65536 + 4 * 16384;
        deq_base(vtcm, 4, dst_base);
        deq_pipelined(vtcm, 4, dst_lut);
        // Check bit-exactness between deq_base and deq_pipelined!
        uint64_t mismatches = 0;
        const uint16_t *p0 = reinterpret_cast<const uint16_t *>(dst_base);
        const uint16_t *p1 = reinterpret_cast<const uint16_t *>(dst_lut);
        for (int i = 0; i < 4 * 8192; ++i)
            if (p0[i] != p1[i]) ++mismatches;
        res[0] = mismatches;
        // Record first 4 halfwords of base vs lut for debugging if mismatch
        res[1] = (uint64_t(p0[0]) | (uint64_t(p0[1]) << 16) | (uint64_t(p0[2]) << 32) | (uint64_t(p0[3]) << 48));
        res[2] = (uint64_t(p1[0]) | (uint64_t(p1[1]) << 16) | (uint64_t(p1[2]) << 32) | (uint64_t(p1[3]) << 48));

        uint64_t c0 = HAP_perf_get_pcycles();
        for (int r = 0; r < 16; ++r) deq_base(vtcm, 4, dst_base);
        res[3] = (HAP_perf_get_pcycles() - c0) / 64;

        uint64_t c1 = HAP_perf_get_pcycles();
        for (int r = 0; r < 16; ++r) deq_pipelined(vtcm, 4, dst_lut);
        res[4] = (HAP_perf_get_pcycles() - c1) / 64;

        uint64_t c2 = HAP_perf_get_pcycles();
        for (int r = 0; r < 16; ++r) deq_restrict_u2(vtcm, 4, dst_lut);
        res[5] = (HAP_perf_get_pcycles() - c2) / 64;

        // ---- EXP 2: 35B exact FP32 Router (T=256, H=2048, E=256) ----
        moe_rows_reserve(256, 2048, 512, 8, 256);
        memcpy(g_moe_rows.x, x_rows, 256 * 2048 * 4);
        // Warmup + time baseline moe_rows_router_vtcm_fp32
        moe_rows_router_vtcm_fp32(router, 256, 2048, 256, vtcm);
        uint64_t t0 = HAP_perf_get_time_us();
        moe_rows_router_vtcm_fp32(router, 256, 2048, 256, vtcm);
        res[6] = HAP_perf_get_time_us() - t0;
        memcpy(out_a, g_moe_rows.logits, 256 * 256 * 4);

        // Warmup + time opt 4x4 bank-conflict-free router
        router_vtcm_opt(router, 256, 2048, 256, vtcm, out_b);
        uint64_t t1 = HAP_perf_get_time_us();
        router_vtcm_opt(router, 256, 2048, 256, vtcm, out_b);
        res[7] = HAP_perf_get_time_us() - t1;
        float max_e_r = 0.0f;
        for (int i = 0; i < 256 * 256; ++i) {
            float e = fabsf(out_a[i] - out_b[i]);
            if (e > max_e_r) max_e_r = e;
        }
        uint32_t rbits; memcpy(&rbits, &max_e_r, 4);
        res[11] = rbits;

        hmx_release();
    }

    // ---- EXP 3: Pure W4A16 kq_matvec (8192 x 2048 = 9.44 MB, like in_proj_qkv!) ----
    {
        unsigned char *vtcm = q8_0_vtcm();
        alignas(128) static int16_t codes[2048];
        alignas(128) static float scales[64], sums[64];
        quantize_int16_block32_pool<2048>(x_rows, codes, scales, sums);
        kq_matvec_job job{w_q4k, 8192 / 32, 2048, reinterpret_cast<const uint32_t *>(codes), scales, sums, out_a, vtcm};
        // Warmup + time baseline kq_matvec_part<q4_k>
        parallel_parts(kq_matvec_part<kq_encoding::q4_k>, &job);
        uint64_t t0 = HAP_perf_get_time_us();
        for (int r = 0; r < 10; ++r) parallel_parts(kq_matvec_part<kq_encoding::q4_k>, &job);
        res[8] = (HAP_perf_get_time_us() - t0) / 10;

        // Time qf32 variant with 5-deep UDMA (in_flight = 5, chunk_units = 4 -> 18432 B * 5 = 92160 <= 104448!)
        kq_matvec_job job2 = job;
        job2.out = out_b;
        auto qf32_part = [&](unsigned part, unsigned parts) {
            using fmt = kq_format<kq_encoding::q4_k>;
            const int64_t units = 8, panel_bytes = 8 * fmt::unit_bytes;
            const int64_t first = job2.panels * part / parts, last = job2.panels * (part + 1) / parts;
            const int64_t chunk_units = 4;
            const unsigned chunk_bytes = unsigned(chunk_units * fmt::unit_bytes);
            const unsigned char *source = job2.base + first * panel_bytes;
            const int64_t chunks = (last - first) * units / chunk_units;
            unsigned char *slots = job2.vtcm + part * q8_0_slot_bytes;
            udma_ring &ring = g_udma_rings[part];
            constexpr int INF = 5;
            udma_descriptor *pending[INF] = {};
            for (int64_t u = 0; u < INF && u < chunks; ++u)
                pending[u] = udma_push(ring, source + u * chunk_bytes, slots + u * chunk_bytes, chunk_bytes);
            HVX_Vector acc = Q6_V_vzero();
            int64_t panel = first, unit = 0;
            for (int64_t u = 0; u < chunks; ++u) {
                unsigned char *buffer = slots + (u % INF) * chunk_bytes;
                udma_wait(pending[u % INF]);
                for (int64_t i = 0; i < chunk_units; ++i, ++unit)
                    acc = kq_unit_dot_q4k_qf32(job2, buffer + i * fmt::unit_bytes, unit, acc);
                if (u + INF < chunks)
                    pending[u % INF] = udma_push(ring, source + (u + INF) * chunk_bytes, buffer, chunk_bytes);
                if (unit == units) {
                    *reinterpret_cast<HVX_UVector *>(job2.out + panel * 32) = acc;
                    acc = Q6_V_vzero();
                    ++panel;
                    unit = 0;
                }
            }
        };
        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(qf32_part) *>(o))(p, ps); }, &qf32_part);
        uint64_t t1 = HAP_perf_get_time_us();
        for (int r = 0; r < 10; ++r)
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(qf32_part) *>(o))(p, ps); }, &qf32_part);
        res[9] = (HAP_perf_get_time_us() - t1) / 10;

        // Check max err between out_a and out_b for kq_matvec
        float max_e = 0.0f;
        for (int i = 0; i < 8192; ++i) {
            float e = fabsf(out_a[i] - out_b[i]);
            if (e > max_e) max_e = e;
        }
        uint32_t bits; memcpy(&bits, &max_e, 4);
        res[10] = bits;
        q8_0_vtcm_release();
    }

    return 0;
}

extern "C" int main(int argc, char **argv) { (void)argc; (void)argv; return 0; }
extern "C" int hexagon_forward_buffers(const unsigned char *in, int in_len, unsigned char *out, int out_len,
                                       unsigned long long *us) {
    if (in_len < 4 || out_len < 16) return 90;
    unsigned int count; memcpy(&count, in, 4);
    void *arguments[16]; int mapped[16]; int status = 0; unsigned int resolved = 0;
    for (; resolved < count; ++resolved) {
        int fd; unsigned long long offset;
        memcpy(&fd, in + 4 + 16 * resolved, 4);
        memcpy(&offset, in + 12 + 16 * resolved, 8);
        mapped[resolved] = fd;
        if (fd < 0) { arguments[resolved] = nullptr; continue; }
        void *base = nullptr; uint64 physical = 0;
        if (HAP_mmap_get(fd, &base, &physical) != 0 || !base) { status = 92; break; }
        arguments[resolved] = static_cast<unsigned char *>(base) + offset;
    }
    unsigned long long start = HAP_perf_get_time_us();
    if (status == 0) qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    if (status == 0) status = flagmega_launch(arguments, nullptr);
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    unsigned long long elapsed = HAP_perf_get_time_us() - start;
    for (unsigned int i = 0; i < resolved; ++i) if (mapped[i] >= 0) HAP_mmap_put(mapped[i]);
    unsigned int zero = 0;
    memcpy(out, &status, 4); memcpy(out + 4, &zero, 4); memcpy(out + 8, &elapsed, 8);
    *us = elapsed;
    return 0;
}
