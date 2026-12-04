#include "HAP_mem.h"
#include "qurt_memory.h"
#include "hexagon_buffer_runner_dsp.c"
int hexagon_buffer_runner_sync_buffer(remote_handle64 handle, int fd, uint64 offset,
                                      const uint8 *in_buf, int in_bufLen,
                                      uint8 *out_buf, int out_bufLen) {
  (void)handle;
  if (fd < 0 || (in_bufLen <= 0 && out_bufLen <= 0)) return AEE_SUCCESS;
  void *base = NULL;
  uint64 phys = 0;
  int rc = HAP_mmap_get(fd, &base, &phys);
  if (rc != 0 || !base) return rc ? rc : AEE_EFAILED;
  unsigned char *p = (unsigned char *)base + offset;
  if (in_bufLen > 0) {
    memcpy(p, in_buf, (size_t)in_bufLen);
    qurt_mem_cache_clean((qurt_addr_t)p, (qurt_size_t)in_bufLen, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
  }
  if (out_bufLen > 0) {
    qurt_mem_cache_clean((qurt_addr_t)p, (qurt_size_t)out_bufLen, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    memcpy(out_buf, p, (size_t)out_bufLen);
  }
  HAP_mmap_put(fd);
  return AEE_SUCCESS;
}
