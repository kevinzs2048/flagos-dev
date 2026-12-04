#define _WIN32_WINNT 0x0A00
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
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

static DWORD WINAPI read_worker(LPVOID p) {
    WorkerArg *a = (WorkerArg *)p;
    uint64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    const uint64_t *ptr = (const uint64_t *)(a->buf + a->start);
    size_t n64 = (a->end - a->start) / sizeof(uint64_t);
    for (int it = 0; it < a->iters; ++it) {
        size_t i = 0;
        for (; i + 8 <= n64; i += 8) {
            acc0 += ptr[i + 0] + ptr[i + 4];
            acc1 += ptr[i + 1] + ptr[i + 5];
            acc2 += ptr[i + 2] + ptr[i + 6];
            acc3 += ptr[i + 3] + ptr[i + 7];
        }
    }
    a->sink = acc0 + acc1 + acc2 + acc3;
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
    const size_t total_bytes = 512ULL * 1024 * 1024; /* 512 MB >> LLC */
    uint8_t *buf = (uint8_t *)VirtualAlloc(NULL, total_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!buf) { printf("VirtualAlloc failed\n"); return 1; }
    /* Touch all pages */
    for (size_t i = 0; i < total_bytes; i += 4096) buf[i] = (uint8_t)(i >> 12);

    printf("CPU logical processors: %d, buffer: %zu MB\n", max_threads, total_bytes >> 20);
    int counts[] = {1, 2, 4, 8, 12, 16, 18, max_threads};
    int n_counts = (int)(sizeof(counts) / sizeof(counts[0]));
    for (int ci = 0; ci < n_counts; ++ci) {
        int nt = counts[ci];
        if (nt > max_threads) continue;
        if (ci > 0 && nt == counts[ci - 1]) continue;
        int iters = (nt >= 8) ? 8 : 4;
        HANDLE handles[64];
        WorkerArg args[64];
        size_t chunk = (total_bytes / nt) & ~63ULL;
        /* warmup */
        for (int t = 0; t < nt; ++t) {
            args[t].buf = buf;
            args[t].start = t * chunk;
            args[t].end = (t == nt - 1) ? total_bytes : (t + 1) * chunk;
            args[t].iters = 1;
            args[t].sink = 0;
            handles[t] = CreateThread(NULL, 0, read_worker, &args[t], 0, NULL);
        }
        WaitForMultipleObjects(nt, handles, TRUE, INFINITE);
        for (int t = 0; t < nt; ++t) CloseHandle(handles[t]);

        double best_bw = 0.0;
        uint64_t sink = 0;
        for (int rep = 0; rep < 3; ++rep) {
            double t0 = now_sec();
            for (int t = 0; t < nt; ++t) {
                args[t].iters = iters;
                handles[t] = CreateThread(NULL, 0, read_worker, &args[t], 0, NULL);
            }
            WaitForMultipleObjects(nt, handles, TRUE, INFINITE);
            double dt = now_sec() - t0;
            for (int t = 0; t < nt; ++t) {
                sink ^= args[t].sink;
                CloseHandle(handles[t]);
            }
            double bw = ((double)total_bytes * iters) / dt / 1e9;
            if (bw > best_bw) best_bw = bw;
        }
        printf("  CPU %2d threads read BW: %6.1f GB/s (sink=%llu)\n", nt, best_bw, (unsigned long long)(sink & 0xff));
    }
    VirtualFree(buf, 0, MEM_RELEASE);
    return 0;
}
