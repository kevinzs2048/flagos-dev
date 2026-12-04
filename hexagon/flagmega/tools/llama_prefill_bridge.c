/* Tiny ABI-safe C bridge around llama.dll for llama.cpp Prefill -> FlagMega Decode integration.
 * Exports:
 *   lpb_open / lpb_close / lpb_vocab_size / lpb_eos_token
 *   lpb_tokenize / lpb_detokenize / lpb_clear_memory
 *   lpb_prefill / lpb_decode_step / lpb_export_state
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "llama.h"
#include "ggml-backend.h"

#define LPB_EXPORT __declspec(dllexport)

typedef struct lpb_handle {
    struct llama_model   *model;
    struct llama_context *ctx;
    const struct llama_vocab *vocab;
    int32_t n_batch;
    int32_t vocab_size;
} lpb_handle;

static double now_ms(void) {
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}

static int g_backend_inited = 0;

LPB_EXPORT lpb_handle *lpb_open(
    const char *model_path,
    int32_t n_ctx,
    int32_t n_batch,
    int32_t n_ubatch,
    int32_t n_gpu_layers,
    int32_t n_threads,
    const char *dev_name,
    int32_t no_host
) {
    if (!g_backend_inited) {
        llama_backend_init();
        g_backend_inited = 1;
    }
    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    mparams.no_host = (no_host != 0);

    ggml_backend_dev_t devs[2] = { NULL, NULL };
    if (dev_name && dev_name[0] != '\0') {
        ggml_backend_dev_t d = ggml_backend_dev_by_name(dev_name);
        if (!d) {
            fprintf(stderr, "lpb_open: device '%s' not found\n", dev_name);
            return NULL;
        }
        devs[0] = d;
        mparams.devices = devs;
    }

    struct llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "lpb_open: failed to load model '%s'\n", model_path);
        return NULL;
    }

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)(n_ctx > 0 ? n_ctx : 4096);
    cparams.n_batch = (uint32_t)(n_batch > 0 ? n_batch : 512);
    cparams.n_ubatch = (uint32_t)(n_ubatch > 0 ? n_ubatch : cparams.n_batch);
    cparams.n_seq_max = 1;
    cparams.n_rs_seq = 0;
    cparams.n_threads = n_threads > 0 ? n_threads : 8;
    cparams.n_threads_batch = cparams.n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k = GGML_TYPE_F16;
    cparams.type_v = GGML_TYPE_F16;
    cparams.offload_kqv = (n_gpu_layers != 0);

    struct llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "lpb_open: failed to init context\n");
        llama_model_free(model);
        return NULL;
    }

    lpb_handle *h = (lpb_handle *)calloc(1, sizeof(lpb_handle));
    h->model = model;
    h->ctx = ctx;
    h->vocab = llama_model_get_vocab(model);
    h->n_batch = (int32_t)cparams.n_batch;
    h->vocab_size = llama_vocab_n_tokens(h->vocab);
    return h;
}

LPB_EXPORT int32_t lpb_vocab_size(lpb_handle *h) {
    return h ? h->vocab_size : 0;
}

LPB_EXPORT int32_t lpb_eos_token(lpb_handle *h) {
    return h ? (int32_t)llama_vocab_eos(h->vocab) : -1;
}

LPB_EXPORT void lpb_clear_memory(lpb_handle *h) {
    if (!h || !h->ctx) return;
    llama_memory_clear(llama_get_memory(h->ctx), true);
}

LPB_EXPORT int32_t lpb_tokenize(lpb_handle *h, const char *text, int32_t add_special,
                                int32_t *out_tokens, int32_t max_tokens) {
    if (!h || !text) return -1;
    return llama_tokenize(h->vocab, text, (int32_t)strlen(text),
                          out_tokens, max_tokens, add_special != 0, true);
}

LPB_EXPORT int32_t lpb_detokenize(lpb_handle *h, int32_t token_id, char *buf, int32_t buf_size) {
    if (!h || !buf || buf_size <= 0) return -1;
    return llama_token_to_piece(h->vocab, token_id, buf, buf_size, 0, true);
}

LPB_EXPORT int32_t lpb_prefill(
    lpb_handle *h,
    const int32_t *tokens,
    int32_t n_tokens,
    float *out_logits,
    int32_t logits_cap,
    double *out_ms
) {
    if (!h || !h->ctx || !tokens || n_tokens <= 0) return -1;
    struct llama_batch batch = llama_batch_init(h->n_batch, 0, 1);
    double t0 = now_ms();
    int32_t pos = 0;
    while (pos < n_tokens) {
        int32_t chunk = n_tokens - pos;
        if (chunk > h->n_batch) chunk = h->n_batch;
        batch.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; ++i) {
            batch.token[i] = tokens[pos + i];
            batch.pos[i] = pos + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (pos + i == n_tokens - 1) ? 1 : 0;
        }
        int32_t rc = llama_decode(h->ctx, batch);
        if (rc != 0) {
            llama_batch_free(batch);
            fprintf(stderr, "lpb_prefill: llama_decode failed rc=%d at pos=%d\n", rc, pos);
            return -2;
        }
        pos += chunk;
    }
    double t1 = now_ms();
    if (out_ms) *out_ms = t1 - t0;
    const float *logits = llama_get_logits_ith(h->ctx, batch.n_tokens - 1);
    llama_batch_free(batch);
    if (!logits) return -3;
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < h->vocab_size; ++i) {
        if (logits[i] > best_v) { best_v = logits[i]; best = i; }
    }
    if (out_logits && logits_cap >= h->vocab_size) {
        memcpy(out_logits, logits, (size_t)h->vocab_size * sizeof(float));
    }
    return best;
}

LPB_EXPORT int32_t lpb_decode_step(
    lpb_handle *h,
    int32_t token,
    int32_t pos,
    float *out_logits,
    int32_t logits_cap,
    double *out_ms
) {
    if (!h || !h->ctx) return -1;
    struct llama_batch batch = llama_batch_init(1, 0, 1);
    batch.n_tokens = 1;
    batch.token[0] = token;
    batch.pos[0] = pos;
    batch.n_seq_id[0] = 1;
    batch.seq_id[0][0] = 0;
    batch.logits[0] = 1;
    double t0 = now_ms();
    int32_t rc = llama_decode(h->ctx, batch);
    double t1 = now_ms();
    llama_batch_free(batch);
    if (rc != 0) return -2;
    if (out_ms) *out_ms = t1 - t0;
    const float *logits = llama_get_logits_ith(h->ctx, 0);
    if (!logits) return -3;
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < h->vocab_size; ++i) {
        if (logits[i] > best_v) { best_v = logits[i]; best = i; }
    }
    if (out_logits && logits_cap >= h->vocab_size) {
        memcpy(out_logits, logits, (size_t)h->vocab_size * sizeof(float));
    }
    return best;
}

LPB_EXPORT size_t lpb_export_state(lpb_handle *h, uint8_t *dst, size_t dst_cap) {
    if (!h || !h->ctx) return 0;
    size_t need = llama_state_seq_get_size(h->ctx, 0);
    if (!dst || dst_cap == 0) return need;
    if (dst_cap < need) return 0;
    return llama_state_seq_get_data(h->ctx, dst, dst_cap, 0);
}

LPB_EXPORT void lpb_close(lpb_handle *h) {
    if (!h) return;
    if (h->ctx) llama_free(h->ctx);
    if (h->model) llama_model_free(h->model);
    free(h);
}
