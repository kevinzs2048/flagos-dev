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
#include <ftt/arch/hexagon/math_hvx.h>
#include <ftt/arch/hexagon/q8_0_hvx.h>
#include <ftt/arch/hexagon/kquant_hvx.h>
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <ftt/arch/hexagon/norm_hvx.h>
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

static void flush_buf(const void *p, size_t n) {
    // Evict L2 cleanly by streaming through caller-provided buffer (zero heap malloc!)
    const volatile uint32_t *vp = reinterpret_cast<const volatile uint32_t *>(p);
    uint32_t acc = 0;
    for (size_t i = 0; i < n / 4; i += 16) acc += vp[i];
    (void)acc;
}

// Exp 1: elementwise_add(2MB) -> norm_apply_pair_handoff(2MB) -> read(2MB) with NT vs Plain stores
template <bool UseNt>
static void run_add_norm_chain(const float *a, const float *b, float *mid, const float *sc, const float *bi,
                               float *out, unsigned char *vtcm, uint64_t *t_add, uint64_t *t_norm, uint64_t *t_read) {
    constexpr int64_t R = 256, C = 2048;
    constexpr int NV = int(C / 32);
    float stats[R];
    uint64_t t0 = HAP_perf_get_time_us();
    parallel_for(R, [&](int64_t r0, int64_t r1) {
        const HVX_VectorPred q_all = hvx_pred_all_true();
        constexpr uint64_t rb = C * 4;
        auto fetch = [&](int64_t row) {
            if (row >= r1) return;
            Q6_l2fetch_AP(const_cast<float *>(a + row * C), (rb << 32) | (rb << 16) | 1u);
            Q6_l2fetch_AP(const_cast<float *>(b + row * C), (rb << 32) | (rb << 16) | 1u);
        };
        fetch(r0); fetch(r0 + 1);
        for (int64_t row = r0; row < r1; ++row) {
            fetch(row + 2);
            const HVX_Vector *__restrict lp = reinterpret_cast<const HVX_Vector *>(a + row * C);
            const HVX_Vector *__restrict rp = reinterpret_cast<const HVX_Vector *>(b + row * C);
            float *__restrict dp = mid + row * C;
            HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
            for (int k = 0; k < NV; k += 2) {
                const HVX_Vector v0 = Q6_Vsf_vadd_VsfVsf(lp[k], rp[k]);
                const HVX_Vector v1 = Q6_Vsf_vadd_VsfVsf(lp[k + 1], rp[k + 1]);
                if constexpr (UseNt) {
                    hvx_store_nt_aligned(dp + k * 32, v0, q_all);
                    hvx_store_nt_aligned(dp + (k + 1) * 32, v1, q_all);
                } else {
                    *reinterpret_cast<HVX_Vector *>(dp + k * 32) = v0;
                    *reinterpret_cast<HVX_Vector *>(dp + (k + 1) * 32) = v1;
                }
                sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
                sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
            }
            stats[row] = hvx_sum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1)));
        }
    });
    uint64_t t1 = HAP_perf_get_time_us();
    parallel_for(R / 2, [&](int64_t p0, int64_t p1) {
        for (int64_t pair = p0; pair < p1; ++pair) {
            const int64_t r = pair * 2;
            norm_apply_pair_handoff<C, UseNt>(mid + r * C, sc, bi, out + r * C, 0.0f, ftt::rsqrt(stats[r] / C + 1e-6f),
                                              0.0f, ftt::rsqrt(stats[r + 1] / C + 1e-6f), vtcm, 0, r);
        }
    });
    uint64_t t2 = HAP_perf_get_time_us();
    // Simulate router stage reading `out` (2MB) into VTCM
    parallel_for(R, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const HVX_Vector *__restrict src = reinterpret_cast<const HVX_Vector *>(out + r * C);
            HVX_Vector *__restrict dst = reinterpret_cast<HVX_Vector *>(vtcm + r * (C + 32) * 4);
            for (int k = 0; k < NV; ++k) dst[k] = src[k];
        }
    });
    uint64_t t3 = HAP_perf_get_time_us();
    *t_add = t1 - t0;
    *t_norm = t2 - t1;
    *t_read = t3 - t2;
}

// Exp 3a: Baseline GDN Decode (2D 32 rows, nbuf=4, stack lanes, Vsf_vadd(Vsf_vmpy)) - zero sqrtf dep!
static void gdn_decode_base(const gdn_delta_job &job) {
    constexpr int KeyDim = 128;
    constexpr int NV = KeyDim / 32;
    auto fn = [&](unsigned part, unsigned parts) {
        const int64_t first = job.value_heads * part / parts, last = job.value_heads * (part + 1) / parts;
        if (first >= last) return;
        constexpr int64_t dma_rows = 32;
        constexpr int nbuf = 4;
        constexpr unsigned chunk_bytes = unsigned(dma_rows * KeyDim * 4);
        unsigned char *const slots = job.vtcm + part * q8_0_slot_bytes;
        float *const part_state = job.state + first * job.value_dim * KeyDim;
        const int64_t chunks = (last - first) * job.value_dim / dma_rows;
        udma_ring &ring = g_udma_rings[part];
        auto push_2d = [&](const void *src, void *dst, bool order) -> udma_descriptor * {
            if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
            udma_descriptor *x = &ring.descriptors[ring.next++ % udma_ring_size];
            memset(x, 0, sizeof(*x));
            x->desc_size = 1;
            x->src_bypass = 1u; x->dst_bypass = 1u; x->order = order ? 1u : 0u;
            x->src = src; x->dst = dst;
            x->row_size = unsigned(KeyDim * 4); x->nrows = unsigned(dma_rows);
            x->src_stride = unsigned(KeyDim * 4); x->dst_stride = unsigned(KeyDim * 4);
            __asm__ __volatile__(" release(%0):at" : : "r"(x));
            __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(x));
            ring.tail = x;
            return x;
        };
        udma_descriptor *reads[nbuf] = {}, *writes[nbuf] = {};
        auto buf_of = [&](int64_t c) { return slots + (c % nbuf) * chunk_bytes; };
        auto do_read = [&](int64_t c) { reads[c % nbuf] = push_2d(part_state + c * dma_rows * KeyDim, buf_of(c), false); };
        do_read(0); if (chunks > 1) do_read(1);
        int64_t chunk = -1; float *dma_ptr = nullptr;
        auto next_chunk = [&]() {
            if (chunk >= 0) {
                __asm__ __volatile__(" syncht" ::: "memory");
                writes[chunk % nbuf] = push_2d(buf_of(chunk), part_state + chunk * dma_rows * KeyDim, true);
                const int64_t ahead = chunk + 2;
                if (ahead < chunks) {
                    if (writes[ahead % nbuf]) { udma_wait(writes[ahead % nbuf]); writes[ahead % nbuf] = nullptr; }
                    do_read(ahead);
                }
            }
            ++chunk; udma_wait(reads[chunk % nbuf]); dma_ptr = reinterpret_cast<float *>(buf_of(chunk));
        };
        const float *const targets = job.qkv + 2 * job.key_heads * KeyDim;
        int64_t cached_kh = -1;
        HVX_Vector kn[NV], qn[NV];
        for (int64_t head = first; head < last; ++head) {
            const int64_t kh = gdn_key_head(job, head);
            if (kh != cached_kh) {
                cached_kh = kh;
                const float *qp = job.qkv + kh * KeyDim, *kp = job.qkv + job.key_heads * KeyDim + kh * KeyDim;
                HVX_Vector qv[NV], kv[NV];
                qv[0] = *reinterpret_cast<const HVX_UVector *>(qp); kv[0] = *reinterpret_cast<const HVX_UVector *>(kp);
                HVX_Vector qss = Q6_Vqf32_vmpy_VsfVsf(qv[0], qv[0]), kss = Q6_Vqf32_vmpy_VsfVsf(kv[0], kv[0]);
                for (int i = 1; i < NV; ++i) {
                    qv[i] = *reinterpret_cast<const HVX_UVector *>(qp + 32 * i);
                    kv[i] = *reinterpret_cast<const HVX_UVector *>(kp + 32 * i);
                    qss = Q6_Vqf32_vadd_Vqf32Vqf32(qss, Q6_Vqf32_vmpy_VsfVsf(qv[i], qv[i]));
                    kss = Q6_Vqf32_vadd_Vqf32Vqf32(kss, Q6_Vqf32_vmpy_VsfVsf(kv[i], kv[i]));
                }
                const HVX_Vector qinv = hvx_splat_sf(job.query_scale * ftt::rsqrt(hvx_sum_sf(Q6_Vsf_equals_Vqf32(qss)) + job.epsilon));
                const HVX_Vector kinv = hvx_splat_sf(ftt::rsqrt(hvx_sum_sf(Q6_Vsf_equals_Vqf32(kss)) + job.epsilon));
                for (int i = 0; i < NV; ++i) { qn[i] = Q6_Vsf_vmpy_VsfVsf(qv[i], qinv); kn[i] = Q6_Vsf_vmpy_VsfVsf(kv[i], kinv); }
            }
            const float beta = job.gates[2 * head], decay = job.gates[2 * head + 1];
            const HVX_Vector decay_v = hvx_splat_sf(decay);
            float *const head_core = job.core + head * job.value_dim;
            for (int64_t v = 0; v < job.value_dim; v += 4) {
                const int64_t value = head * job.value_dim + v;
                const int64_t in_chunk = (value - first * job.value_dim) % dma_rows;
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
                head_core[v + 0] = lanes[gdn_row_lane<4>(0)];
                head_core[v + 1] = lanes[gdn_row_lane<4>(1)];
                head_core[v + 2] = lanes[gdn_row_lane<4>(2)];
                head_core[v + 3] = lanes[gdn_row_lane<4>(3)];
            }
        }
        if (chunk >= 0) {
            __asm__ __volatile__(" syncht" ::: "memory");
            writes[chunk % nbuf] = push_2d(buf_of(chunk), part_state + chunk * dma_rows * KeyDim, true);
            for (int b = 0; b < nbuf; ++b) if (writes[b]) udma_wait(writes[b]);
            for (int b = 0; b < nbuf; ++b) if (reads[b] && !reads[b]->done) udma_wait(reads[b]);
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(fn) *>(o))(p, ps); }, &fn);
}

// Exp 3: Optimized GDN Decode (1D UDMA 64-row 32KB bursts, nbuf=5, 3-deep prefetch, register vextract, qf32 FMA)
static void gdn_decode_opt(const gdn_delta_job &job) {
    constexpr int KeyDim = 128;
    constexpr int NV = KeyDim / 32;
    auto fn = [&](unsigned part, unsigned parts) {
        const int64_t first = job.value_heads * part / parts, last = job.value_heads * (part + 1) / parts;
        if (first >= last) return;
        constexpr int64_t dma_rows = 64;
        constexpr int nbuf = 5;
        constexpr unsigned chunk_bytes = unsigned(dma_rows * KeyDim * 4);  // 32,768 B <= 65,535 B; 5*32KB = 160KB <= 170KB slot!
        unsigned char *const slots = job.vtcm + part * q8_0_slot_bytes;
        float *const part_state = job.state + first * job.value_dim * KeyDim;
        const int64_t chunks = (last - first) * job.value_dim / dma_rows;
        udma_ring &ring = g_udma_rings[part];
        auto push_1d = [&](const void *src, void *dst, bool order) -> udma_descriptor * {
            if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
            udma_descriptor *x = &ring.descriptors[ring.next++ % udma_ring_size];
            memset(x, 0, sizeof(*x));
            x->desc_size = 1;  // 1-row 32 KB burst!
            x->src_bypass = 1u;
            x->dst_bypass = 1u;
            x->order = order ? 1u : 0u;
            x->src = src; x->dst = dst;
            x->row_size = chunk_bytes; x->nrows = 1;
            x->src_stride = chunk_bytes; x->dst_stride = chunk_bytes;
            __asm__ __volatile__(" release(%0):at" : : "r"(x));
            __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(x));
            ring.tail = x;
            return x;
        };
        udma_descriptor *reads[nbuf] = {}, *writes[nbuf] = {};
        auto buf_of = [&](int64_t c) { return slots + (c % nbuf) * chunk_bytes; };
        auto do_read = [&](int64_t c) { reads[c % nbuf] = push_1d(part_state + c * dma_rows * KeyDim, buf_of(c), false); };
        for (int i = 0; i < 3 && i < chunks; ++i) do_read(i);
        int64_t chunk = -1;
        float *dma_ptr = nullptr;
        auto next_chunk = [&]() {
            if (chunk >= 0) {
                __asm__ __volatile__(" syncht" ::: "memory");
                writes[chunk % nbuf] = push_1d(buf_of(chunk), part_state + chunk * dma_rows * KeyDim, true);
                const int64_t ahead = chunk + 3;
                if (ahead < chunks) {
                    if (writes[ahead % nbuf]) { udma_wait(writes[ahead % nbuf]); writes[ahead % nbuf] = nullptr; }
                    do_read(ahead);
                }
            }
            ++chunk;
            udma_wait(reads[chunk % nbuf]);
            dma_ptr = reinterpret_cast<float *>(buf_of(chunk));
        };
        auto extract_f32 = [](HVX_Vector v, int lane) __attribute__((always_inline)) -> float {
            int32_t bits = Q6_R_vextract_VR(v, lane * 4);
            float out; memcpy(&out, &bits, 4); return out;
        };
        const float *const targets = job.qkv + 2 * job.key_heads * KeyDim;
        int64_t cached_kh = -1;
        HVX_Vector kn[NV], qn[NV];
        for (int64_t head = first; head < last; ++head) {
            const int64_t kh = gdn_key_head(job, head);
            if (kh != cached_kh) {
                cached_kh = kh;
                const float *qp = job.qkv + kh * KeyDim;
                const float *kp = job.qkv + job.key_heads * KeyDim + kh * KeyDim;
                HVX_Vector qv[NV], kv[NV];
                qv[0] = *reinterpret_cast<const HVX_UVector *>(qp);
                kv[0] = *reinterpret_cast<const HVX_UVector *>(kp);
                HVX_Vector qss = Q6_Vqf32_vmpy_VsfVsf(qv[0], qv[0]);
                HVX_Vector kss = Q6_Vqf32_vmpy_VsfVsf(kv[0], kv[0]);
                for (int i = 1; i < NV; ++i) {
                    qv[i] = *reinterpret_cast<const HVX_UVector *>(qp + 32 * i);
                    kv[i] = *reinterpret_cast<const HVX_UVector *>(kp + 32 * i);
                    qss = Q6_Vqf32_vadd_Vqf32Vqf32(qss, Q6_Vqf32_vmpy_VsfVsf(qv[i], qv[i]));
                    kss = Q6_Vqf32_vadd_Vqf32Vqf32(kss, Q6_Vqf32_vmpy_VsfVsf(kv[i], kv[i]));
                }
                const HVX_Vector qinv = hvx_splat_sf(job.query_scale * ftt::rsqrt(hvx_sum_sf(Q6_Vsf_equals_Vqf32(qss)) + job.epsilon));
                const HVX_Vector kinv = hvx_splat_sf(ftt::rsqrt(hvx_sum_sf(Q6_Vsf_equals_Vqf32(kss)) + job.epsilon));
                for (int i = 0; i < NV; ++i) { qn[i] = Q6_Vsf_vmpy_VsfVsf(qv[i], qinv); kn[i] = Q6_Vsf_vmpy_VsfVsf(kv[i], kinv); }
            }
            const float beta = job.gates[2 * head], decay = job.gates[2 * head + 1];
            const HVX_Vector decay_v = hvx_splat_sf(decay);
            float *const head_core = job.core + head * job.value_dim;
            for (int64_t v = 0; v < job.value_dim; v += 4) {
                const int64_t value = head * job.value_dim + v;
                const int64_t in_chunk = (value - first * job.value_dim) % dma_rows;
                if (in_chunk == 0) next_chunk();
                HVX_Vector *__restrict r0 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 0) * KeyDim);
                HVX_Vector *__restrict r1 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 1) * KeyDim);
                HVX_Vector *__restrict r2 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 2) * KeyDim);
                HVX_Vector *__restrict r3 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 3) * KeyDim);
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
                const HVX_Vector rsum = hvx_sum_rows_sf<4>(rec_arr);
                const HVX_Vector dl0 = hvx_splat_sf((targets[value + 0] - extract_f32(rsum, gdn_row_lane<4>(0))) * beta);
                const HVX_Vector dl1 = hvx_splat_sf((targets[value + 1] - extract_f32(rsum, gdn_row_lane<4>(1))) * beta);
                const HVX_Vector dl2 = hvx_splat_sf((targets[value + 2] - extract_f32(rsum, gdn_row_lane<4>(2))) * beta);
                const HVX_Vector dl3 = hvx_splat_sf((targets[value + 3] - extract_f32(rsum, gdn_row_lane<4>(3))) * beta);
                HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(kn[0], dl0), d0[0])); r0[0] = u0; HVX_Vector c0 = Q6_Vqf32_vmpy_VsfVsf(u0, qn[0]);
                HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(kn[0], dl1), d1[0])); r1[0] = u1; HVX_Vector c1 = Q6_Vqf32_vmpy_VsfVsf(u1, qn[0]);
                HVX_Vector u2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(kn[0], dl2), d2[0])); r2[0] = u2; HVX_Vector c2 = Q6_Vqf32_vmpy_VsfVsf(u2, qn[0]);
                HVX_Vector u3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(kn[0], dl3), d3[0])); r3[0] = u3; HVX_Vector c3 = Q6_Vqf32_vmpy_VsfVsf(u3, qn[0]);
#pragma unroll
                for (int i = 1; i < NV; ++i) {
                    u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(kn[i], dl0), d0[i])); r0[i] = u0; c0 = Q6_Vqf32_vadd_Vqf32Vqf32(c0, Q6_Vqf32_vmpy_VsfVsf(u0, qn[i]));
                    u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(kn[i], dl1), d1[i])); r1[i] = u1; c1 = Q6_Vqf32_vadd_Vqf32Vqf32(c1, Q6_Vqf32_vmpy_VsfVsf(u1, qn[i]));
                    u2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(kn[i], dl2), d2[i])); r2[i] = u2; c2 = Q6_Vqf32_vadd_Vqf32Vqf32(c2, Q6_Vqf32_vmpy_VsfVsf(u2, qn[i]));
                    u3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(kn[i], dl3), d3[i])); r3[i] = u3; c3 = Q6_Vqf32_vadd_Vqf32Vqf32(c3, Q6_Vqf32_vmpy_VsfVsf(u3, qn[i]));
                }
                HVX_Vector core_arr[4] = {Q6_Vsf_equals_Vqf32(c0), Q6_Vsf_equals_Vqf32(c1),
                                          Q6_Vsf_equals_Vqf32(c2), Q6_Vsf_equals_Vqf32(c3)};
                const HVX_Vector csum = hvx_sum_rows_sf<4>(core_arr);
                head_core[v + 0] = extract_f32(csum, gdn_row_lane<4>(0));
                head_core[v + 1] = extract_f32(csum, gdn_row_lane<4>(1));
                head_core[v + 2] = extract_f32(csum, gdn_row_lane<4>(2));
                head_core[v + 3] = extract_f32(csum, gdn_row_lane<4>(3));
            }
        }
        if (chunk >= 0) {
            __asm__ __volatile__(" syncht" ::: "memory");
            writes[chunk % nbuf] = push_1d(buf_of(chunk), part_state + chunk * dma_rows * KeyDim, true);
            for (int b = 0; b < nbuf; ++b) if (writes[b]) udma_wait(writes[b]);
            for (int b = 0; b < nbuf; ++b) if (reads[b] && !reads[b]->done) udma_wait(reads[b]);
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(fn) *>(o))(p, ps); }, &fn);
}

// Bit-exact HVX top-K selection for E % 32 == 0, E <= 512, normalize == true!
// Preserves exact scalar tie-breaking (smaller expert index wins) and exact softmax weights.
static inline void moe_select_hvx(const float *__restrict logits, int64_t E, int K, int *__restrict ids, float *__restrict weights) {
    const int nv = int(E >> 5);  // 8 for E=256
    HVX_Vector v[16];
    const HVX_UVector *src = reinterpret_cast<const HVX_UVector *>(logits);
    for (int g = 0; g < nv; ++g) v[g] = src[g];
    alignas(128) static constexpr int32_t k_lanes[32] = {
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    };
    const HVX_Vector base_idx = *reinterpret_cast<const HVX_Vector *>(k_lanes);
    const HVX_Vector step32 = Q6_V_vsplat_R(32);
    const HVX_Vector neg_inf = Q6_V_vsplat_R(static_cast<int32_t>(0xff800000u));
    const HVX_Vector big_idx = Q6_V_vsplat_R(0x7fffffff);
    float vals[moe_max_top_k];
    for (int k = 0; k < K; ++k) {
        HVX_Vector mx = v[0];
        for (int g = 1; g < nv; ++g) mx = Q6_Vsf_vmax_VsfVsf(mx, v[g]);
        for (int sh = 64; sh >= 4; sh >>= 1) mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, sh));
        // Find smallest expert index achieving mx (exact tie-break!)
        HVX_Vector best_i = big_idx;
        HVX_Vector cur_idx = base_idx;
        for (int g = 0; g < nv; ++g) {
            // !gt(mx, v[g]) is true iff v[g] >= mx (i.e. v[g] == mx for finite logits, handles -0 == +0!)
            const HVX_VectorPred eq = Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(mx, v[g]));
            best_i = Q6_Vw_vmin_VwVw(best_i, Q6_V_vmux_QVV(eq, cur_idx, big_idx));
            cur_idx = Q6_Vw_vadd_VwVw(cur_idx, step32);
        }
        for (int sh = 64; sh >= 4; sh >>= 1) best_i = Q6_Vw_vmin_VwVw(best_i, Q6_V_vror_VR(best_i, sh));
        const int best = Q6_R_vextract_VR(best_i, 0);
        const int32_t mx_bits = Q6_R_vextract_VR(mx, 0);
        float mv; memcpy(&mv, &mx_bits, 4);
        ids[k] = best;
        vals[k] = mv;
        // Mask out chosen expert with -inf
        const int bg = best >> 5;
        const HVX_Vector lane_s = Q6_V_vsplat_R(best & 31);
        v[bg] = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(base_idx, lane_s), neg_inf, v[bg]);
    }
    const float m_top = vals[0];
    float wsum = 0.0f;
    for (int k = 0; k < K; ++k) { weights[k] = hexagon_libm_expf(vals[k] - m_top); wsum += weights[k]; }
    const float inv_wsum = 1.0f / wsum;
    for (int k = 0; k < K; ++k) weights[k] *= inv_wsum;
}

extern "C" int flagmega_launch(void **arguments, void *stream) {
    (void)stream;
    vote_turbo();
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    uint64_t *res = reinterpret_cast<uint64_t *>(arguments[0]);
    float *a = reinterpret_cast<float *>(arguments[1]);      // 2MB
    float *b = reinterpret_cast<float *>(arguments[2]);      // 2MB
    float *mid = reinterpret_cast<float *>(arguments[3]);    // 2MB
    float *out = reinterpret_cast<float *>(arguments[4]);    // 2MB
    float *router = reinterpret_cast<float *>(arguments[5]); // 2MB
    float *state = reinterpret_cast<float *>(arguments[6]);  // 2MB (32*128*128*4)
    float *qkv = reinterpret_cast<float *>(arguments[7]);    // 128 KB

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) { qurt_hvx_unlock(); return -99; }
    // Exp 1: NT vs Plain store on add -> norm_handoff -> router_stage
    flush_buf(router, 256 * 2048 * 4); flush_buf(state, 256 * 2048 * 4);
    run_add_norm_chain<true>(a, b, mid, qkv, qkv + 2048, out, vtcm, &res[0], &res[1], &res[2]);
    flush_buf(router, 256 * 2048 * 4); flush_buf(state, 256 * 2048 * 4);
    run_add_norm_chain<false>(a, b, mid, qkv, qkv + 2048, out, vtcm, &res[3], &res[4], &res[5]);

    // Exp 2: Router cold vs warm + moe_select
    if (moe_rows_reserve(256, 2048, 512, 8, 256)) {
        g_moe_rows.x_src = out;
        flush_buf(a, 256 * 2048 * 4); flush_buf(b, 256 * 2048 * 4);
        uint64_t t0 = HAP_perf_get_time_us();
        moe_rows_router_vtcm_fp32(router, 256, 2048, 256, vtcm, qkv);
        uint64_t t1 = HAP_perf_get_time_us();
        moe_rows_router_vtcm_fp32(router, 256, 2048, 256, vtcm, qkv);
        uint64_t t2 = HAP_perf_get_time_us();
        parallel_for(256, [&](int64_t t0_i, int64_t t1_i) {
            moe_rows_scratch &s = g_moe_rows;
            for (int64_t t = t0_i; t < t1_i; ++t) {
                int ids[moe_max_top_k]; float wts[moe_max_top_k];
                moe_select(s.logits + t * 256, 256, 8, true, ids, wts);
                for (int k = 0; k < 8; ++k) { s.slot_expert[t * 8 + k] = ids[k]; s.slot_weight[t * 8 + k] = wts[k]; }
            }
        });
        uint64_t t3 = HAP_perf_get_time_us();
        int32_t ids_ref[256 * 8]; float wts_ref[256 * 8];
        memcpy(ids_ref, g_moe_rows.slot_expert, sizeof(ids_ref));
        memcpy(wts_ref, g_moe_rows.slot_weight, sizeof(wts_ref));
        uint64_t t4 = HAP_perf_get_time_us();
        parallel_for(256, [&](int64_t t0_i, int64_t t1_i) {
            moe_rows_scratch &s = g_moe_rows;
            for (int64_t t = t0_i; t < t1_i; ++t) {
                int ids[moe_max_top_k]; float wts[moe_max_top_k];
                moe_select_hvx(s.logits + t * 256, 256, 8, ids, wts);
                for (int k = 0; k < 8; ++k) { s.slot_expert[t * 8 + k] = ids[k]; s.slot_weight[t * 8 + k] = wts[k]; }
            }
        });
        uint64_t t5 = HAP_perf_get_time_us();
        uint64_t id_mis = 0;
        float max_we = 0.0f;
        for (int i = 0; i < 256 * 8; ++i) {
            if (g_moe_rows.slot_expert[i] != ids_ref[i]) ++id_mis;
            float e = fabsf(g_moe_rows.slot_weight[i] - wts_ref[i]);
            if (e > max_we) max_we = e;
        }
        uint32_t we_bits; memcpy(&we_bits, &max_we, 4);
        res[6] = t1 - t0;
        res[7] = t2 - t1;
        res[8] = t3 - t2;
        res[11] = t5 - t4;
        res[12] = id_mis;
        res[13] = we_bits;
    }

    // Exp 3: GDN Decode baseline vs opt (32 value heads, 16 key heads, 128x128 FP32 state = 2 MB)
    float gates[64];
    for (int i = 0; i < 64; ++i) gates[i] = (i & 1) ? 0.9f : 0.2f;
    float *core0 = qkv + 16384;
    float *core1 = qkv + 24576;
    gdn_delta_job gj{qkv, state, core0, gates, 32, 16, 2, 128, 128, false, true, 1e-6f, 0.088388f, nullptr, vtcm, nullptr, nullptr};
    gdn_decode_base(gj);
    uint64_t g0_tot = 0, g1_tot = 0;
    for (int r = 0; r < 5; ++r) {
        flush_buf(a, 256 * 2048 * 4); flush_buf(b, 256 * 2048 * 4);
        uint64_t a0 = HAP_perf_get_time_us();
        gdn_decode_base(gj);
        g0_tot += HAP_perf_get_time_us() - a0;
    }
    gj.core = core1;
    for (int r = 0; r < 5; ++r) {
        flush_buf(a, 256 * 2048 * 4); flush_buf(b, 256 * 2048 * 4);
        uint64_t a0 = HAP_perf_get_time_us();
        gdn_decode_opt(gj);
        g1_tot += HAP_perf_get_time_us() - a0;
    }
    res[9] = g0_tot / 5;
    res[10] = g1_tot / 5;
    hmx_release();
    qurt_hvx_unlock();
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
