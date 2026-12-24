// xeno_kernels.h - the launcher signatures exported by the CUDA kernels.
#ifndef XENO_KERNELS_H
#define XENO_KERNELS_H
#include <stdint.h>
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 05_bucket_dp4a_1.cu */
void run_dp4a(const void* sW, const void* mW, const void* bW, const void* sX, const void* mX, const void* bX,
              const void* lutW, const void* lutX, const void* exc, void* y, int M, int K, cudaStream_t st);

/* 09_qwen_inference_3.cu */
void xeno_t15_gemv(const void* sm, const void* ex, uint64_t llo, uint64_t lhi, const void* x, const void* b, void* y,
                   int M, int K, const void* erp, const void* ec, const void* ev, cudaStream_t st);
void xeno_t15_embed(const void* sm, const void* ex, uint64_t llo, uint64_t lhi, const void* ids, void* out, int nt, int K,
                    const void* erp, const void* ec, const void* ev, cudaStream_t st);
void xeno_t15_unpack(const void* sm, const void* ex, uint64_t llo, uint64_t lhi, void* out, int M, int K,
                     const void* erp, const void* ec, const void* ev, cudaStream_t st);

#ifdef __cplusplus
}
#endif
#endif
