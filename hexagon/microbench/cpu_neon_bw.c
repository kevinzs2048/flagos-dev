#define _WIN32_WINNT 0x0A00
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    const uint8_t *buf;
    size_t start;
    size_t end;
    int iters;
    uint64_t sink;
} WorkerArg;

static DWORD WINAPI neon_read_worker(LPVOID p) {
    WorkerArg *a = (WorkerArg *)p;
    uint64x2_t v0 = vdupq_n_u64(0), v1 = vdupq_n_u64(0), v2 = vdupq_n_u64(0), v3 = vdupq_n_u64(0);
    const uint64_t *ptr = (const uint64_t *)(a->buf + a->start);
    size_t n64 = (a->end - a->start) / sizeof(uint64_t);
    for (int it = 0; it < a->iters; ++it) {
        size_t i = 0;
        for (; i + 16 <= n64; i += 16) {
            v0 = vaddq_u64(v0, vld1q_u64(ptr + i + 0));
            v1 = vaddq_u64(v1, vld1q_u64(ptr + i + 2));
            v2 = vaddq_u64(v2, vld1q_u64(ptr + i + 4));
            v3 = vaddq_u64(v3, vld1q_u64(ptr + i + 6));
            v0 = vaddq_u64(v0, vld1q_u64(ptr + i + 8));
            v1 = vaddq_u64(v1, vld1q_u64(ptr + i + 10));
            v2 = vaddq_u64(v2, vld1q_u64(ptr + i + 12));
            v3 = vaddq_u64(v3, vld1q_u64(ptr + i + 14));
        }
    }
    v0 = vaddq_u64(vaddq_u64(v0, v1), vaddq_u64(v2, v3));
    a->sink = vgetq_lane_u64(v0, 0) + vgetq_lane_u64(v0, 1);
    return 0;
}

static double now_sec(void) {
    static LARGE_INTEGER f = {0};
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

int main(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int max_threads = (int)si.dwNumberOfProcessors;
    const size_t total_bytes = 512ULL * 1024 * 1024;
    uint8_t *buf = (uint8_t *)VirtualAlloc(NULL, total_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    for (size_t i = 0; i < total_bytes; i += 4096) buf[i] = (uint8_t)(i >> 12);

    printf("=== CPU NEON 128-bit Read Bandwidth (%d cores, 512 MB) ===\n", max_threads);
    int counts[] = {1, 2, 4, 6, 8, 12, 16, 18};
    for (int ci = 0; ci < 8; ++ci) {
        int nt = counts[ci];
        if (nt > max_threads) continue;
        int iters = (nt >= 6) ? 10 : 4;
        HANDLE handles[32];
        WorkerArg args[32];
        size_t chunk = (total_bytes / nt) & ~127ULL;
        double best_bw = 0.0;
        uint64_t sink = 0;
        for (int rep = 0; rep < 3; ++rep) {
            for (int t = 0; t < nt; ++t) {
                args[t].buf = buf;
                args[t].start = t * chunk;
                args[t].end = (t == nt - 1) ? total_bytes : (t + 1) * chunk;
                args[t].iters = iters;
                args[t].sink = 0;
            }
            double t0 = now_sec();
            for (int t = 0; t < nt; ++t)
                handles[t] = CreateThread(NULL, 0, neon_read_worker, &args[t], 0, NULL);
            WaitForMultipleObjects(nt, handles, TRUE, INFINITE);
            double dt = now_sec() - t0;
            for (int t = 0; t < nt; ++t) { sink ^= args[t].sink; CloseHandle(handles[t]); }
            double bw = ((double)total_bytes * iters) / dt / 1e9;
            if (bw > best_bw) best_bw = bw;
        }
        printf("  CPU NEON %2d threads: %6.1f GB/s (sink=%llu)\n", nt, best_bw, (unsigned long long)(sink & 0xff));
    }
    VirtualFree(buf, 0, MEM_RELEASE);
    return 0;
}
