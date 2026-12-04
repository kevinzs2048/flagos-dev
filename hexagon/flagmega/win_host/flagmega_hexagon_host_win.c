/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * Windows ARM64 AP-side helper for FlagMega's Hexagon device runtime
 * (Snapdragon X2 Elite / Windows on Snapdragon MCDM FastRPC).
 * Implements the exact same fmh_* C ABI as flagmega_hexagon_host.c.
 */
#define _WIN32_WINNT 0x0A00
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hexagon_buffer_runner.h"
#include "remote.h"
#include "rpcmem.h"

#define FMH_EXPORT __declspec(dllexport)

#define FMH_CDSP 3
#define FMH_MAX_SESSIONS 16
#define FMH_MAX_BUFFERS 512
#define FMH_MAX_ARGUMENTS 64
#define FMH_MAX_SEGMENTS 32

typedef struct {
    void *address;
    int fd;
    size_t bytes;
    int host;
    int imported;
    int delayed;  /* 0=pinned, 1=pending delayed on set_host_access(0), 2=FASTRPC_MAP_FD_DELAYED */
} fmh_buffer;

typedef struct {
    int open;
    int domain;
    remote_handle64 handle;
    fmh_buffer buffers[FMH_MAX_BUFFERS];
    int buffer_count;
} fmh_session;

static fmh_session g_sessions[FMH_MAX_SESSIONS];
static int g_rpcmem_initialized = 0;

static void ensure_rpcmem(void) {
    if (!g_rpcmem_initialized) {
        rpcmem_init();
        g_rpcmem_initialized = 1;
    }
}

static fmh_session *session_at(int index) {
    if (index < 0 || index >= FMH_MAX_SESSIONS || !g_sessions[index].open) return NULL;
    return &g_sessions[index];
}

static double now_us(void) {
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER ctr;
    QueryPerformanceCounter(&ctr);
    return (double)ctr.QuadPart * 1e6 / (double)freq.QuadPart;
}

static const char *basename_of(const char *path) {
    const char *p = path;
    const char *last = path;
    while (*p) {
        if (*p == '\\' || *p == '/') last = p + 1;
        ++p;
    }
    return last;
}

FMH_EXPORT int fmh_open(int index, const char *library, unsigned int stack_bytes, int *loader_result) {
    if (index < 0 || index >= FMH_MAX_SESSIONS || g_sessions[index].open) return -1;
    ensure_rpcmem();
    fmh_session *s = &g_sessions[index];
    memset(s, 0, sizeof(*s));
    char uri[512];
    int domain = FMH_CDSP;
    const char *cdsp1_from = getenv("FLAGMEGA_HEXAGON_CDSP1_FROM");
    const int on_cdsp1 = cdsp1_from && *cdsp1_from && index >= atoi(cdsp1_from);
    if (index == 0 && !on_cdsp1) {
        snprintf(uri, sizeof(uri), "%s&_dom=cdsp", hexagon_buffer_runner_URI);
    } else {
        char name[8];
        snprintf(name, sizeof(name), "%s", on_cdsp1 ? "cdsp1" : "cdsp");
        char session_name[32];
        snprintf(session_name, sizeof(session_name), "flagmega%d", index);
        remote_rpc_reserve_new_session_t reserve;
        memset(&reserve, 0, sizeof(reserve));
        reserve.domain_name = name;
        reserve.domain_name_len = (uint32_t)strlen(name);
        reserve.session_name = session_name;
        reserve.session_name_len = (uint32_t)strlen(session_name);
        int rc = remote_session_control(FASTRPC_RESERVE_NEW_SESSION, &reserve, sizeof(reserve));
        if (rc) return rc;
        domain = (int)reserve.effective_domain_id;
        remote_rpc_get_uri_t get;
        memset(&get, 0, sizeof(get));
        char module_uri[] = hexagon_buffer_runner_URI;
        get.domain_name = name;
        get.domain_name_len = (uint32_t)strlen(name);
        get.session_id = reserve.session_id;
        get.module_uri = module_uri;
        get.module_uri_len = (uint32_t)strlen(module_uri);
        get.uri = uri;
        get.uri_len = sizeof(uri);
        rc = remote_session_control(FASTRPC_GET_URI, &get, sizeof(get));
        if (rc) return rc;
    }
    struct remote_rpc_control_unsigned_module pd;
    pd.domain = domain;
    pd.enable = 1;
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &pd, sizeof(pd));
    if (rc) return rc;
    rc = hexagon_buffer_runner_open(uri, &s->handle);
    if (rc) return rc;
    /* On Windows MCDM FastRPC, DSP dlopen resolves filenames from ADSP_LIBRARY_PATH. */
    const char *dsp_lib = basename_of(library);
    int loader = -1;
    rc = hexagon_buffer_runner_load(s->handle, dsp_lib, stack_bytes, &loader);
    *loader_result = loader;
    if (rc || loader) {
        /* Keep handle temporarily? No, query error before closing if needed. */
        s->domain = domain;
        return rc ? rc : -2;
    }
    s->domain = domain;
    s->buffer_count = 0;
    s->open = 1;
    return 0;
}

FMH_EXPORT int fmh_loader_error(int index, char *text, int capacity) {
    if (index < 0 || index >= FMH_MAX_SESSIONS || !g_sessions[index].handle || capacity <= 0) return -1;
    memset(text, 0, (size_t)capacity);
    int rc = hexagon_buffer_runner_get_loader_error(g_sessions[index].handle, (uint8 *)text, capacity - 1);
    if (!g_sessions[index].open && g_sessions[index].handle) {
        hexagon_buffer_runner_close(g_sessions[index].handle);
        g_sessions[index].handle = 0;
    }
    return rc;
}

static void sync_buffer_range(fmh_session *s, fmh_buffer *b, size_t start_off, size_t range_bytes, int is_out) {
    if (!s || !s->handle || !b || !b->address || b->bytes == 0 || b->fd < 0 || range_bytes == 0) return;
    if (start_off >= b->bytes) return;
    if (range_bytes > b->bytes - start_off) range_bytes = b->bytes - start_off;
    /* Bounce through a regular host heap/stack buffer so FastRPC always transfers
     * CPU-coherent bytes across Windows MCDM (avoiding zero-copy stale cache aliasing). */
    const size_t chunk_max = 16 * 1024 * 1024;
    unsigned char stack_tmp[4096];
    unsigned char *bounce = (range_bytes <= sizeof(stack_tmp)) ? stack_tmp
                            : (unsigned char *)malloc(range_bytes < chunk_max ? range_bytes : chunk_max);
    if (!bounce) return;
    uint8 dummy[1] = {0};
    for (size_t done = 0; done < range_bytes; done += chunk_max) {
        size_t len = range_bytes - done;
        if (len > chunk_max) len = chunk_max;
        size_t off = start_off + done;
        unsigned char *ptr = (unsigned char *)b->address + off;
        if (!is_out) {
            memcpy(bounce, ptr, len);
            (void)hexagon_buffer_runner_sync_buffer(s->handle, b->fd, (uint64)off, bounce, (int)len, dummy, 0);
        } else {
            int rc = hexagon_buffer_runner_sync_buffer(s->handle, b->fd, (uint64)off, dummy, 0, bounce, (int)len);
            if (rc == 0) memcpy(ptr, bounce, len);
        }
    }
    if (bounce != stack_tmp) free(bounce);
}

static void sync_one_buffer(fmh_session *s, fmh_buffer *b, int is_out) {
    if (!b) return;
    sync_buffer_range(s, b, 0, b->bytes, is_out);
}

static void sync_host_buffers_for_fds(fmh_session *s, const int *fds, int n_fds, int is_out) {
    for (int i = 0; i < s->buffer_count; ++i) {
        fmh_buffer *b = &s->buffers[i];
        if (b->imported || !b->host) continue;
        int used = 0;
        for (int j = 0; j < n_fds; ++j) {
            if (fds[j] == b->fd) { used = 1; break; }
        }
        if (used) sync_one_buffer(s, b, is_out);
    }
}

FMH_EXPORT int fmh_alloc(int index, size_t bytes, int *fd_out, void **address_out) {
    fmh_session *s = session_at(index);
    if (!s || s->buffer_count >= FMH_MAX_BUFFERS || bytes == 0) return -1;
    ensure_rpcmem();
    void *address = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, bytes);
    if (!address) return -12;
    int fd = rpcmem_to_fd(address);
    if (fd < 0) {
        rpcmem_free(address);
        return -13;
    }
    int rc = fastrpc_mmap(s->domain, fd, address, 0, bytes, FASTRPC_MAP_FD);
    if (rc) {
        rpcmem_free(address);
        return rc;
    }
    remote_register_buf_attr(address, (int)bytes, fd, 0);
    fmh_buffer b;
    b.address = address;
    b.fd = fd;
    b.bytes = bytes;
    b.host = 1;
    b.imported = 0;
    const char *dm = getenv("FLAGMEGA_HEXAGON_DELAYED_MMAP");
    b.delayed = (dm && dm[0] == '1' && bytes >= (256ULL * 1024 * 1024)) ? 1 : 0;
    s->buffers[s->buffer_count++] = b;
    *fd_out = fd;
    *address_out = address;
    return 0;
}

FMH_EXPORT int fmh_free(int index, void *address) {
    fmh_session *s = session_at(index);
    if (!s) return -1;
    for (int i = 0; i < s->buffer_count; ++i) {
        if (s->buffers[i].address != address) continue;
        fmh_buffer buffer = s->buffers[i];
        s->buffers[i] = s->buffers[--s->buffer_count];
        int rc = fastrpc_munmap(s->domain, buffer.fd, buffer.address, buffer.bytes);
        if (!buffer.imported) {
            remote_register_buf_attr(buffer.address, (int)buffer.bytes, -1, 0);
            rpcmem_free(buffer.address);
        }
        return rc;
    }
    return -1;
}

FMH_EXPORT int fmh_import(int index, int fd, void *address, size_t bytes) {
    fmh_session *s = session_at(index);
    if (!s || s->buffer_count >= FMH_MAX_BUFFERS) return -1;
    int rc = fastrpc_mmap(s->domain, fd, address, 0, bytes, FASTRPC_MAP_FD);
    if (rc) return rc;
    fmh_buffer b;
    b.address = address;
    b.fd = fd;
    b.bytes = bytes;
    b.host = 0;
    b.imported = 1;
    b.delayed = 0;
    s->buffers[s->buffer_count++] = b;
    return 0;
}

static uint32_t delayed_size_for_fd(fmh_session *s, int fd) {
    if (!s || fd < 0) return 0;
    for (int i = 0; i < s->buffer_count; ++i) {
        if (s->buffers[i].fd == fd)
            return s->buffers[i].delayed == 2 ? (uint32_t)s->buffers[i].bytes : 0u;
    }
    return 0;
}

FMH_EXPORT int fmh_set_host_access(int index, void *address, int host) {
    fmh_session *s = session_at(index);
    if (!s) return -1;
    for (int i = 0; i < s->buffer_count; ++i) {
        fmh_buffer *buffer = &s->buffers[i];
        if (buffer->address != address) continue;
        if (buffer->imported || buffer->host == !!host) return 0;
        sync_one_buffer(s, buffer, host ? 1 : 0);
        if (!host && buffer->delayed == 1) {
            fastrpc_munmap(s->domain, buffer->fd, buffer->address, buffer->bytes);
            int rc = fastrpc_mmap(s->domain, buffer->fd, buffer->address, 0, buffer->bytes, FASTRPC_MAP_FD_DELAYED);
            if (rc != 0) return rc;
            buffer->delayed = 2;
        }
        buffer->host = !!host;
        return 0;
    }
    return -1;
}

FMH_EXPORT int fmh_sync_range(int index, void *address, size_t offset, size_t bytes, int is_out) {
    fmh_session *s = session_at(index);
    if (!s) return -1;
    for (int i = 0; i < s->buffer_count; ++i) {
        fmh_buffer *buffer = &s->buffers[i];
        if (buffer->address != address) continue;
        if (buffer->imported) return 0;
        sync_buffer_range(s, buffer, offset, bytes, is_out ? 1 : 0);
        return 0;
    }
    return -1;
}

FMH_EXPORT int fmh_launch_program(int index, unsigned program, int count, const int *fds,
                                  const unsigned long long *offsets, int *entry_status,
                                  unsigned long long *dsp_us, double *host_us) {
    fmh_session *s = session_at(index);
    if (!s || count < 0 || count > FMH_MAX_ARGUMENTS) return -1;
    unsigned char request[4 + FMH_MAX_ARGUMENTS * 16];
    unsigned char reply[16];
    memset(reply, 0, sizeof(reply));
    uint32_t n = (uint32_t)count;
    memcpy(request, &n, 4);
    for (int i = 0; i < count; ++i) {
        int32_t fd = fds[i];
        uint32_t reserved = (i == 0) ? program : delayed_size_for_fd(s, fd);
        uint64_t offset = offsets[i];
        memcpy(request + 4 + 16 * i, &fd, 4);
        memcpy(request + 8 + 16 * i, &reserved, 4);
        memcpy(request + 12 + 16 * i, &offset, 8);
    }
    const int skip_sync = ((program & 0x80000000u) != 0);
    if (!skip_sync) sync_host_buffers_for_fds(s, fds, count, 0);
    double t0 = now_us();
    uint64 kernel_us = 0, a = 0, b = 0, c = 0;
    unsigned int x = 0, y = 0;
    int entry = -1;
    int rc = hexagon_buffer_runner_invoke_buffers(s->handle, request, 4 + 16 * count, reply, sizeof(reply),
                                                  &kernel_us, &entry, &x, &y, &a, &b, &c);
    double t1 = now_us();
    if (!skip_sync) sync_host_buffers_for_fds(s, fds, count, 1);
    if (rc) return rc;
    if (entry) return entry;
    int32_t status = 0;
    uint64_t us = 0;
    memcpy(&status, reply, 4);
    memcpy(&us, reply + 8, 8);
    *entry_status = status;
    *dsp_us = us;
    *host_us = t1 - t0;
    return 0;
}

FMH_EXPORT int fmh_launch(int index, int count, const int *fds, const unsigned long long *offsets,
                          int *entry_status, unsigned long long *dsp_us, double *host_us) {
    return fmh_launch_program(index, 0, count, fds, offsets, entry_status, dsp_us, host_us);
}

FMH_EXPORT int fmh_launch_chain_reply(int index, int segments, const unsigned *programs, const int *counts,
                                      const int *fds, const unsigned long long *offsets, int *entry_status,
                                      unsigned long long *dsp_us, double *host_us,
                                      unsigned char *reply_out, int reply_len) {
    fmh_session *s = session_at(index);
    if (!s || segments <= 0 || segments > FMH_MAX_SEGMENTS || reply_len > 16384) return -1;
    const size_t req_cap = 8 + (size_t)segments * (8 + FMH_MAX_ARGUMENTS * 16);
    unsigned char *request = (unsigned char *)malloc(req_cap);
    if (!request) return -12;
    unsigned char reply_buf[16384];
    memset(reply_buf, 0, sizeof(reply_buf));
    const int reply_size = reply_len > 16 ? reply_len : 16;
    uint32_t magic = 0xC4A1C4A1u, n = (uint32_t)segments;
    memcpy(request, &magic, 4);
    memcpy(request + 4, &n, 4);
    int at = 8, argument = 0;
    for (int segment = 0; segment < segments; ++segment) {
        if (counts[segment] <= 0 || counts[segment] > FMH_MAX_ARGUMENTS) { free(request); return -1; }
        uint32_t word = programs[segment], count = (uint32_t)counts[segment];
        memcpy(request + at, &word, 4);
        memcpy(request + at + 4, &count, 4);
        at += 8;
        for (int i = 0; i < counts[segment]; ++i, ++argument) {
            int32_t fd = fds[argument];
            uint32_t reserved = (i == 0) ? 0u : delayed_size_for_fd(s, fd);
            uint64_t offset = offsets[argument];
            memcpy(request + at, &fd, 4);
            memcpy(request + at + 4, &reserved, 4);
            memcpy(request + at + 8, &offset, 8);
            at += 16;
        }
    }
    const int skip_sync = ((programs[0] & 0x80000000u) != 0);
    if (!skip_sync) sync_host_buffers_for_fds(s, fds, argument, 0);
    double t0 = now_us();
    uint64 kernel_us = 0, a = 0, b = 0, c = 0;
    unsigned int x = 0, y = 0;
    int entry = -1;
    int rc = hexagon_buffer_runner_invoke_buffers(s->handle, request, at, reply_buf, reply_size,
                                                  &kernel_us, &entry, &x, &y, &a, &b, &c);
    free(request);
    if (reply_out && reply_len > 16) memcpy(reply_out, reply_buf, (size_t)reply_len);
    double t1 = now_us();
    if (!skip_sync) sync_host_buffers_for_fds(s, fds, argument, 1);
    if (rc) return rc;
    if (entry) return entry;
    int32_t status = 0;
    uint64_t us = 0;
    memcpy(&status, reply_buf, 4);
    memcpy(&us, reply_buf + 8, 8);
    *entry_status = status;
    *dsp_us = us;
    *host_us = t1 - t0;
    return 0;
}

FMH_EXPORT int fmh_launch_chain(int index, int segments, const unsigned *programs, const int *counts,
                                const int *fds, const unsigned long long *offsets, int *entry_status,
                                unsigned long long *dsp_us, double *host_us) {
    return fmh_launch_chain_reply(index, segments, programs, counts, fds, offsets, entry_status,
                                  dsp_us, host_us, NULL, 0);
}

FMH_EXPORT int fmh_close(int index) {
    fmh_session *s = session_at(index);
    if (!s) return 0;
    while (s->buffer_count) fmh_free(index, s->buffers[s->buffer_count - 1].address);
    int loader = 0;
    hexagon_buffer_runner_unload(s->handle, &loader);
    hexagon_buffer_runner_close(s->handle);
    s->handle = 0;
    s->open = 0;
    return 0;
}
