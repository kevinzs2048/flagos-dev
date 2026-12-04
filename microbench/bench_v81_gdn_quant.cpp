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
    req.dcvs_v3.set_sleep_disable = TRUE; req.dcvs_v3.sleep_disable = TRUE;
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

// Fast exact int16_block32 quantization with register-direct Q6_R_vextract_VR (zero stack spill!)
static void quant_i16_fast_range(const float *source, int16_t *codes, float *scales, float *sums,
                                 int64_t begin, int64_t end) {
    const HVX_Vector magnitude = Q6_V_vsplat_R(0x7fffffff), magic = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector high = Q6_V_vsplat_R(32767), low = Q6_V_vsplat_R(-32767);
    for (int64_t base = begin; base < end; base += 64) {
        const HVX_Vector x0 = *reinterpret_cast<const HVX_UVector *>(source + base);
        const HVX_Vector x1 = *reinterpret_cast<const HVX_UVector *>(source + base + 32);
        HVX_Vector m0 = Q6_V_vand_VV(x0, magnitude);
        HVX_Vector m1 = Q6_V_vand_VV(x1, magnitude);
        for (int bytes = 64; bytes >= 4; bytes >>= 1) {
            m0 = Q6_Vw_vmax_VwVw(m0, Q6_V_vror_VR(m0, bytes));
            m1 = Q6_Vw_vmax_VwVw(m1, Q6_V_vror_VR(m1, bytes));
        }
        const int32_t ab0 = Q6_R_vextract_VR(m0, 0), ab1 = Q6_R_vextract_VR(m1, 0);
        float am0, am1; memcpy(&am0, &ab0, 4); memcpy(&am1, &ab1, 4);
        const float sc0 = am0 * (1.0f / 32767.0f), sc1 = am1 * (1.0f / 32767.0f);
        const float inv0 = sc0 > 0.0f ? 1.0f / sc0 : 0.0f;
        const float inv1 = sc1 > 0.0f ? 1.0f / sc1 : 0.0f;
        int32_t ib0, ib1; memcpy(&ib0, &inv0, 4); memcpy(&ib1, &inv1, 4);
        const HVX_Vector r0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, Q6_V_vsplat_R(ib0)), magic);
        const HVX_Vector r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, Q6_V_vsplat_R(ib1)), magic);
        const HVX_Vector w0 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(r0, magic), high), low);
        const HVX_Vector w1 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(r1, magic), high), low);
        *reinterpret_cast<HVX_UVector *>(codes + base) = Q6_Vh_vpacke_VwVw(w1, w0);
        HVX_Vector s0 = w0, s1 = w1;
        for (int bytes = 64; bytes >= 4; bytes >>= 1) {
            s0 = Q6_Vw_vadd_VwVw(s0, Q6_V_vror_VR(s0, bytes));
            s1 = Q6_Vw_vadd_VwVw(s1, Q6_V_vror_VR(s1, bytes));
        }
        scales[base / 32]     = sc0;
        scales[base / 32 + 1] = sc1;
        sums[base / 32]       = sc0 * float(Q6_R_vextract_VR(s0, 0));
        sums[base / 32 + 1]   = sc1 * float(Q6_R_vextract_VR(s1, 0));
    }
}

// Fast exact GDN decode: 8 HVX threads, NO side-thread overhead, HVX key/query norm + HVX silu +
// register-cached decayed[4][4] + qf32 dot products + UDMA (optionally L2-bypass)!
template <bool Bypass>
static void gdn_decode_opt(const float *qkv, float *state, float *core, const float *gates,
                           const float *z, const float *norm_w, float *out,
                           int64_t value_heads, int64_t key_heads, int64_t repeats,
                           float eps, float qscale, unsigned char *vtcm) {
    constexpr int KeyDim = 128, ValueDim = 128, NV = 4;
    auto run_fn = [&](unsigned part, unsigned parts) {
        const int64_t first = value_heads * part / parts, last = value_heads * (part + 1) / parts;
        if (first >= last) return;
        constexpr int64_t dma_rows = 32;
        constexpr int nbuf = 4;
        constexpr unsigned chunk_bytes = dma_rows * KeyDim * 4;  // 16 KB
        unsigned char *const slots = vtcm + part * q8_0_slot_bytes;
        float *const part_state = state + first * ValueDim * KeyDim;
        const int64_t chunks = (last - first) * ValueDim / dma_rows;
        udma_ring &ring = g_udma_rings[part];
        auto push_dma = [&](const void *src, void *dst, bool order) -> udma_descriptor * {
            if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
            udma_descriptor *x = &ring.descriptors[ring.next++ % udma_ring_size];
            memset(x, 0, sizeof(*x));
            x->desc_size = 1;
            x->src_bypass = Bypass ? 1u : 0u;
            x->dst_bypass = Bypass ? 1u : 0u;
            x->order = order ? 1u : 0u;
            x->src = src; x->dst = dst;
            x->row_size = KeyDim * 4; x->nrows = dma_rows;
            x->src_stride = KeyDim * 4; x->dst_stride = KeyDim * 4;
            __asm__ __volatile__(" release(%0):at" : : "r"(x));
            __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(x));
            ring.tail = x;
            return x;
        };
        udma_descriptor *reads[nbuf] = {}, *writes[nbuf] = {};
        auto buf_of = [&](int64_t c) { return slots + (c % nbuf) * chunk_bytes; };
        auto do_read = [&](int64_t c) {
            reads[c % nbuf] = push_dma(part_state + c * dma_rows * KeyDim, buf_of(c), false);
        };
        do_read(0);
        if (chunks > 1) do_read(1);
        int64_t chunk = -1;
        float *dma_ptr = nullptr;
        auto next_chunk = [&]() {
            if (chunk >= 0) {
                __asm__ __volatile__(" syncht" ::: "memory");
                writes[chunk % nbuf] = push_dma(buf_of(chunk), part_state + chunk * dma_rows * KeyDim, true);
                const int64_t ahead = chunk + 2;
                if (ahead < chunks) {
                    if (writes[ahead % nbuf]) { udma_wait(writes[ahead % nbuf]); writes[ahead % nbuf] = nullptr; }
                    do_read(ahead);
                }
            }
            ++chunk;
            udma_wait(reads[chunk % nbuf]);
            dma_ptr = reinterpret_cast<float *>(buf_of(chunk));
        };

        const float *const targets = qkv + 2 * key_heads * KeyDim;
        int64_t cached_kh = -1;
        HVX_Vector kn[NV], qn[NV];
        const HVX_Vector nw[NV] = {
            *reinterpret_cast<const HVX_UVector *>(norm_w + 0),
            *reinterpret_cast<const HVX_UVector *>(norm_w + 32),
            *reinterpret_cast<const HVX_UVector *>(norm_w + 64),
            *reinterpret_cast<const HVX_UVector *>(norm_w + 96),
        };
        for (int64_t head = first; head < last; ++head) {
            const int64_t kh = head / repeats;
            if (kh != cached_kh) {
                cached_kh = kh;
                const float *qp = qkv + kh * KeyDim;
                const float *kp = qkv + key_heads * KeyDim + kh * KeyDim;
                HVX_Vector qv[NV], kv[NV];
                HVX_Vector qss = Q6_Vqf32_vmpy_VsfVsf(qv[0] = *reinterpret_cast<const HVX_UVector *>(qp), qv[0]);
                HVX_Vector kss = Q6_Vqf32_vmpy_VsfVsf(kv[0] = *reinterpret_cast<const HVX_UVector *>(kp), kv[0]);
                for (int i = 1; i < NV; ++i) {
                    qv[i] = *reinterpret_cast<const HVX_UVector *>(qp + 32 * i);
                    kv[i] = *reinterpret_cast<const HVX_UVector *>(kp + 32 * i);
                    qss = Q6_Vqf32_vadd_Vqf32Vqf32(qss, Q6_Vqf32_vmpy_VsfVsf(qv[i], qv[i]));
                    kss = Q6_Vqf32_vadd_Vqf32Vqf32(kss, Q6_Vqf32_vmpy_VsfVsf(kv[i], kv[i]));
                }
                const float qnorm = sqrtf(hvx_sum_sf(Q6_Vsf_equals_Vqf32(qss)) + eps);
                const float knorm = sqrtf(hvx_sum_sf(Q6_Vsf_equals_Vqf32(kss)) + eps);
                const HVX_Vector qinv = hvx_splat_sf(qscale / qnorm);
                const HVX_Vector kinv = hvx_splat_sf(1.0f / knorm);
                for (int i = 0; i < NV; ++i) {
                    qn[i] = Q6_Vsf_vmpy_VsfVsf(qv[i], qinv);
                    kn[i] = Q6_Vsf_vmpy_VsfVsf(kv[i], kinv);
                }
            }
            const float beta = gates[2 * head], decay = gates[2 * head + 1];
            const HVX_Vector decay_v = hvx_splat_sf(decay);
            alignas(128) float head_core[ValueDim];
            // Process 4 rows at a time, keeping decayed[4][4] in HVX registers (zero double load/mul!)
            for (int64_t v = 0; v < ValueDim; v += 4) {
                const int64_t value = head * ValueDim + v;
                const int64_t in_chunk = (value - first * ValueDim) % dma_rows;
                if (in_chunk == 0) next_chunk();
                HVX_Vector *r0 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 0) * KeyDim);
                HVX_Vector *r1 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 1) * KeyDim);
                HVX_Vector *r2 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 2) * KeyDim);
                HVX_Vector *r3 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 3) * KeyDim);
                HVX_Vector d0[NV], d1[NV], d2[NV], d3[NV];
                d0[0] = Q6_Vsf_vmpy_VsfVsf(r0[0], decay_v); HVX_Vector rec0 = Q6_Vqf32_vmpy_VsfVsf(d0[0], kn[0]);
                d1[0] = Q6_Vsf_vmpy_VsfVsf(r1[0], decay_v); HVX_Vector rec1 = Q6_Vqf32_vmpy_VsfVsf(d1[0], kn[0]);
                d2[0] = Q6_Vsf_vmpy_VsfVsf(r2[0], decay_v); HVX_Vector rec2 = Q6_Vqf32_vmpy_VsfVsf(d2[0], kn[0]);
                d3[0] = Q6_Vsf_vmpy_VsfVsf(r3[0], decay_v); HVX_Vector rec3 = Q6_Vqf32_vmpy_VsfVsf(d3[0], kn[0]);
#pragma unroll
                for (int i = 1; i < NV; ++i) {
                    d0[i] = Q6_Vsf_vmpy_VsfVsf(r0[i], decay_v); rec0 = Q6_Vqf32_vadd_Vqf32Vqf32(rec0, Q6_Vqf32_vmpy_VsfVsf(d0[i], kn[i]));
                    d1[i] = Q6_Vsf_vmpy_VsfVsf(r1[i], decay_v); rec1 = Q6_Vqf32_vadd_Vqf32Vqf32(rec1, Q6_Vqf32_vmpy_VsfVsf(d1[i], kn[i]));
                    d2[i] = Q6_Vsf_vmpy_VsfVsf(r2[i], decay_v); rec2 = Q6_Vqf32_vadd_Vqf32Vqf32(rec2, Q6_Vqf32_vmpy_VsfVsf(d2[i], kn[i]));
                    d3[i] = Q6_Vsf_vmpy_VsfVsf(r3[i], decay_v); rec3 = Q6_Vqf32_vadd_Vqf32Vqf32(rec3, Q6_Vqf32_vmpy_VsfVsf(d3[i], kn[i]));
                }
                HVX_Vector rec_arr[4] = {Q6_Vsf_equals_Vqf32(rec0), Q6_Vsf_equals_Vqf32(rec1),
                                         Q6_Vsf_equals_Vqf32(rec2), Q6_Vsf_equals_Vqf32(rec3)};
                alignas(128) float lanes[32];
                *reinterpret_cast<HVX_Vector *>(lanes) = hvx_sum_rows_sf<4>(rec_arr);
                const HVX_Vector dl0 = hvx_splat_sf((targets[value + 0] - lanes[gdn_row_lane<4>(0)]) * beta);
                const HVX_Vector dl1 = hvx_splat_sf((targets[value + 1] - lanes[gdn_row_lane<4>(1)]) * beta);
                const HVX_Vector dl2 = hvx_splat_sf((targets[value + 2] - lanes[gdn_row_lane<4>(2)]) * beta);
                const HVX_Vector dl3 = hvx_splat_sf((targets[value + 3] - lanes[gdn_row_lane<4>(3)]) * beta);
                HVX_Vector u0 = Q6_Vsf_vadd_VsfVsf(d0[0], Q6_Vsf_vmpy_VsfVsf(kn[0], dl0)); r0[0] = u0; HVX_Vector c0 = Q6_Vqf32_vmpy_VsfVsf(u0, qn[0]);
                HVX_Vector u1 = Q6_Vsf_vadd_VsfVsf(d1[0], Q6_Vsf_vmpy_VsfVsf(kn[0], dl1)); r1[0] = u1; HVX_Vector c1 = Q6_Vqf32_vmpy_VsfVsf(u1, qn[0]);
                HVX_Vector u2 = Q6_Vsf_vadd_VsfVsf(d2[0], Q6_Vsf_vmpy_VsfVsf(kn[0], dl2)); r2[0] = u2; HVX_Vector c2 = Q6_Vqf32_vmpy_VsfVsf(u2, qn[0]);
                HVX_Vector u3 = Q6_Vsf_vadd_VsfVsf(d3[0], Q6_Vsf_vmpy_VsfVsf(kn[0], dl3)); r3[0] = u3; HVX_Vector c3 = Q6_Vqf32_vmpy_VsfVsf(u3, qn[0]);
#pragma unroll
                for (int i = 1; i < NV; ++i) {
                    u0 = Q6_Vsf_vadd_VsfVsf(d0[i], Q6_Vsf_vmpy_VsfVsf(kn[i], dl0)); r0[i] = u0; c0 = Q6_Vqf32_vadd_Vqf32Vqf32(c0, Q6_Vqf32_vmpy_VsfVsf(u0, qn[i]));
                    u1 = Q6_Vsf_vadd_VsfVsf(d1[i], Q6_Vsf_vmpy_VsfVsf(kn[i], dl1)); r1[i] = u1; c1 = Q6_Vqf32_vadd_Vqf32Vqf32(c1, Q6_Vqf32_vmpy_VsfVsf(u1, qn[i]));
                    u2 = Q6_Vsf_vadd_VsfVsf(d2[i], Q6_Vsf_vmpy_VsfVsf(kn[i], dl2)); r2[i] = u2; c2 = Q6_Vqf32_vadd_Vqf32Vqf32(c2, Q6_Vqf32_vmpy_VsfVsf(u2, qn[i]));
                    u3 = Q6_Vsf_vadd_VsfVsf(d3[i], Q6_Vsf_vmpy_VsfVsf(kn[i], dl3)); r3[i] = u3; c3 = Q6_Vqf32_vadd_Vqf32Vqf32(c3, Q6_Vqf32_vmpy_VsfVsf(u3, qn[i]));
                }
                HVX_Vector core_arr[4] = {Q6_Vsf_equals_Vqf32(c0), Q6_Vsf_equals_Vqf32(c1),
                                          Q6_Vsf_equals_Vqf32(c2), Q6_Vsf_equals_Vqf32(c3)};
                *reinterpret_cast<HVX_Vector *>(lanes) = hvx_sum_rows_sf<4>(core_arr);
                head_core[v + 0] = core[value + 0] = lanes[gdn_row_lane<4>(0)];
                head_core[v + 1] = core[value + 1] = lanes[gdn_row_lane<4>(1)];
                head_core[v + 2] = core[value + 2] = lanes[gdn_row_lane<4>(2)];
                head_core[v + 3] = core[value + 3] = lanes[gdn_row_lane<4>(3)];
            }
            // Vectorized output RMSNorm + HVX exact FP32 SiLU(z) right here on HVX!
            HVX_Vector cv[NV], zv[NV], act[NV];
            HVX_Vector ss = Q6_Vqf32_vmpy_VsfVsf(cv[0] = *reinterpret_cast<const HVX_Vector *>(head_core), cv[0]);
            zv[0] = *reinterpret_cast<const HVX_UVector *>(z + head * ValueDim);
            for (int i = 1; i < NV; ++i) {
                cv[i] = *reinterpret_cast<const HVX_Vector *>(head_core + 32 * i);
                zv[i] = *reinterpret_cast<const HVX_UVector *>(z + head * ValueDim + 32 * i);
                ss = Q6_Vqf32_vadd_Vqf32Vqf32(ss, Q6_Vqf32_vmpy_VsfVsf(cv[i], cv[i]));
            }
            hvx_sigmoid_gate_n(act, zv, zv);
            const HVX_Vector r = hvx_splat_sf(ftt::rsqrt(hvx_sum_sf(Q6_Vsf_equals_Vqf32(ss)) * (1.0f / float(ValueDim)) + eps));
            float *dst = out + head * ValueDim;
            for (int i = 0; i < NV; ++i)
                *reinterpret_cast<HVX_UVector *>(dst + 32 * i) =
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(cv[i], r), nw[i]), act[i]);
        }
        if (chunk >= 0) {
            __asm__ __volatile__(" syncht" ::: "memory");
            writes[chunk % nbuf] = push_dma(buf_of(chunk), part_state + chunk * dma_rows * KeyDim, true);
            for (int b = 0; b < nbuf; ++b) if (writes[b]) udma_wait(writes[b]);
            for (int b = 0; b < nbuf; ++b) if (reads[b] && !reads[b]->done) udma_wait(reads[b]);
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(run_fn) *>(o))(p, ps); }, &run_fn);
}

extern "C" int flagmega_launch(void **arguments, void *stream) {
    (void)stream;
    vote_turbo();
    uint64_t *res = reinterpret_cast<uint64_t *>(arguments[0]);
    const float *qkv = reinterpret_cast<const float *>(arguments[1]);     // 8192 floats
    float *state_a   = reinterpret_cast<float *>(arguments[2]);           // 32*128*128 = 2 MB
    float *state_b   = reinterpret_cast<float *>(arguments[3]);           // 2 MB
    const float *gates = reinterpret_cast<const float *>(arguments[4]);   // 64 floats
    const float *z     = reinterpret_cast<const float *>(arguments[5]);   // 4096 floats
    const float *nw    = reinterpret_cast<const float *>(arguments[6]);   // 128 floats
    float *out_a       = reinterpret_cast<float *>(arguments[7]);         // 4096 floats
    float *out_b       = reinterpret_cast<float *>(arguments[8]);         // 4096 floats

    unsigned char *vtcm = q8_0_vtcm();
    alignas(128) static float core_a[4096], core_b[4096];
    const gdn_output_norm norm_a{z, nw, out_a, 1e-6f, true};

    // 1. Accuracy check: baseline gdn_delta_rule vs gdn_decode_opt<false> on identical initial state
    memcpy(state_b, state_a, 32 * 128 * 128 * 4);
    gdn_delta_rule<128>(qkv, state_a, core_a, gates, 32, 16, 2, 128, false, 1e-6f, true, 0.0883883476f, &norm_a);
    gdn_decode_opt<false>(qkv, state_b, core_b, gates, z, nw, out_b, 32, 16, 2, 1e-6f, 0.0883883476f, vtcm);
    float max_eo = 0.0f, max_es = 0.0f;
    for (int i = 0; i < 4096; ++i) { float e = fabsf(out_a[i] - out_b[i]); if (e > max_eo) max_eo = e; }
    for (int i = 0; i < 32 * 128 * 128; ++i) { float e = fabsf(state_a[i] - state_b[i]); if (e > max_es) max_es = e; }
    uint32_t bo, bs; memcpy(&bo, &max_eo, 4); memcpy(&bs, &max_es, 4);
    res[0] = bo; res[1] = bs;

    // 2. Timing baseline gdn_delta_rule (20 iters)
    uint64_t t0 = HAP_perf_get_time_us();
    for (int r = 0; r < 20; ++r)
        gdn_delta_rule<128>(qkv, state_a, core_a, gates, 32, 16, 2, 128, false, 1e-6f, true, 0.0883883476f, &norm_a);
    res[2] = (HAP_perf_get_time_us() - t0) / 20;

    // 3. Timing opt gdn (L2 coherent DMA, Bypass=false)
    uint64_t t1 = HAP_perf_get_time_us();
    for (int r = 0; r < 20; ++r)
        gdn_decode_opt<false>(qkv, state_b, core_b, gates, z, nw, out_b, 32, 16, 2, 1e-6f, 0.0883883476f, vtcm);
    res[3] = (HAP_perf_get_time_us() - t1) / 20;

    // 4. Timing opt gdn (L2 bypass DMA, Bypass=true)
    qurt_mem_cache_clean(reinterpret_cast<qurt_addr_t>(state_b), 32 * 128 * 128 * 4, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    uint64_t t2 = HAP_perf_get_time_us();
    for (int r = 0; r < 20; ++r)
        gdn_decode_opt<true>(qkv, state_b, core_b, gates, z, nw, out_b, 32, 16, 2, 1e-6f, 0.0883883476f, vtcm);
    res[4] = (HAP_perf_get_time_us() - t2) / 20;

    // 5. Timing quantize_int16_block32_pool<2048> vs single-thread fast vs parallel fast (100 iters)
    alignas(128) static int16_t c0[2048], c1[2048];
    alignas(128) static float s0[64], u0[64], s1[64], u1[64];
    quantize_int16_block32_pool<2048>(qkv, c0, s0, u0);
    quant_i16_fast_range(qkv, c1, s1, u1, 0, 2048);
    uint64_t qmis = 0;
    for (int i = 0; i < 2048; ++i) if (c0[i] != c1[i]) ++qmis;
    res[5] = qmis;

    uint64_t tq0 = HAP_perf_get_time_us();
    for (int r = 0; r < 100; ++r) quantize_int16_block32_pool<2048>(qkv, c0, s0, u0);
    res[6] = HAP_perf_get_time_us() - tq0;  // total us for 100 calls

    uint64_t tq1 = HAP_perf_get_time_us();
    for (int r = 0; r < 100; ++r) quant_i16_fast_range(qkv, c1, s1, u1, 0, 2048);
    res[7] = HAP_perf_get_time_us() - tq1;  // total us for 100 calls

    q8_0_vtcm_release();
    return 0;
}

extern "C" int main(int argc, char **argv) { (void)argc; (void)argv; return 0; }
extern "C" int hexagon_forward_buffers(const unsigned char *in, int in_len, unsigned char *out, int out_len,
                                       unsigned long long *us) {
    unsigned int count; memcpy(&count, in, 4);
    void *arguments[16]; int mapped[16];
    for (unsigned i = 0; i < count; ++i) {
        int fd; unsigned long long off;
        memcpy(&fd, in + 4 + 16 * i, 4); memcpy(&off, in + 12 + 16 * i, 8);
        mapped[i] = fd; void *base = nullptr; uint64 phys = 0;
        HAP_mmap_get(fd, &base, &phys); arguments[i] = static_cast<unsigned char *>(base) + off;
    }
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    int st = flagmega_launch(arguments, nullptr);
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    for (unsigned i = 0; i < count; ++i) HAP_mmap_put(mapped[i]);
    unsigned int zero = 0; unsigned long long el = 0;
    memcpy(out, &st, 4); memcpy(out + 4, &zero, 4); memcpy(out + 8, &el, 8); *us = 0;
    return 0;
}
