// harness09.cu - host harness for 09_qwen_inference_3.cu, compared to ref09.h.
// Needs a GPU. Build: nvcc -O3 $(ARCH) harness09.cu 09_qwen_inference_3.cu -o harness09
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "ref09.h"
#include "xeno_kernels.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

static uint32_t rng = 777u;
static uint32_t next_u32(void) { rng = rng * 1664525u + 1013904223u; return rng; }

static int half_eq(__half a, __half b) { uint16_t ua, ub; memcpy(&ua, &a, 2); memcpy(&ub, &b, 2); return ua == ub; }

static int run_case(int K) {
    enum { M = 8, NT = 4 };
    t15_model m;
    float *hx = (float *)malloc((size_t)K * 4), *href = (float *)malloc((size_t)M * 4);
    float *hbig = (float *)malloc((size_t)((NT > M ? NT : M)) * K * 4);
    float hbias[M];
    __half *hxh = (__half *)malloc((size_t)K * 2), *hb = (__half *)malloc((size_t)M * 2);
    __half *hy = (__half *)malloc((size_t)M * 2), *hbig_h = (__half *)malloc((size_t)((NT > M ? NT : M)) * K * 2);
    int64_t ids[NT];
    void *d_smp, *d_ex, *d_erp, *d_ec, *d_ev, *d_x, *d_b, *d_y, *d_ids, *d_out;
    int bad = 0;

    t15_build(&m, M, K, 999u);
    for (int c = 0; c < K; c++) { hxh[c] = __float2half((float)((int32_t)next_u32()) / 2147483648.0f); hx[c] = __half2float(hxh[c]); }
    for (int r = 0; r < M; r++) { hbias[r] = (float)((int32_t)next_u32() % 1000) * 0.001f; hb[r] = __float2half(hbias[r]); }
    for (int b = 0; b < NT; b++) ids[b] = b % M;

    CK(cudaMalloc(&d_smp, (size_t)M * m.nt * 32 * 4)); CK(cudaMalloc(&d_ex, (size_t)M * m.nt * 32 * 2));
    CK(cudaMalloc(&d_erp, (size_t)(M + 1) * 4)); CK(cudaMalloc(&d_ec, (size_t)m.n_exc * 4)); CK(cudaMalloc(&d_ev, (size_t)m.n_exc * 2));
    CK(cudaMalloc(&d_x, (size_t)K * 2)); CK(cudaMalloc(&d_b, (size_t)M * 2)); CK(cudaMalloc(&d_y, (size_t)M * 2));
    CK(cudaMalloc(&d_ids, (size_t)NT * 8)); CK(cudaMalloc(&d_out, (size_t)((NT > M ? NT : M)) * K * 2));
    CK(cudaMemcpy(d_smp, m.smp, (size_t)M * m.nt * 32 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ex, m.ex, (size_t)M * m.nt * 32 * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_erp, m.erp, (size_t)(M + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ec, m.ec, (size_t)m.n_exc * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ev, m.ev, (size_t)m.n_exc * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, hxh, (size_t)K * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_b, hb, (size_t)M * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, ids, (size_t)NT * 8, cudaMemcpyHostToDevice));

    /* GEMV */
    xeno_t15_gemv(d_smp, d_ex, m.llo, m.lhi, d_x, d_b, d_y, M, K, d_erp, d_ec, d_ev, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hy, d_y, (size_t)M * 2, cudaMemcpyDeviceToHost));
    t15_ref_gemv(&m, hx, hbias, href);
    for (int r = 0; r < M; r++) {
        double g = __half2float(hy[r]), d = fabs(g - href[r]);
        if (d > 5e-3 * (fabs(href[r]) + 1.0)) { printf("K=%d gemv row %d: gpu %.6g ref %.6g\n", K, r, g, href[r]); bad++; }
    }

    /* EMBED */
    xeno_t15_embed(d_smp, d_ex, m.llo, m.lhi, d_ids, d_out, NT, K, d_erp, d_ec, d_ev, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hbig_h, d_out, (size_t)NT * K * 2, cudaMemcpyDeviceToHost));
    t15_ref_embed(&m, ids, NT, hbig);
    for (int i = 0; i < NT * K; i++)
        if (!half_eq(hbig_h[i], __float2half(hbig[i]))) { printf("K=%d embed %d\n", K, i); bad++; break; }

    /* UNPACK */
    xeno_t15_unpack(d_smp, d_ex, m.llo, m.lhi, d_out, M, K, d_erp, d_ec, d_ev, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hbig_h, d_out, (size_t)M * K * 2, cudaMemcpyDeviceToHost));
    t15_ref_unpack(&m, hbig);
    for (int i = 0; i < M * K; i++)
        if (!half_eq(hbig_h[i], __float2half(hbig[i]))) { printf("K=%d unpack %d\n", K, i); bad++; break; }

    printf("K=%d: %s (exceptions %d/%d)\n", K, bad ? "FAIL" : "PASS", m.n_exc, M * K);
    t15_free(&m);
    free(hx); free(href); free(hbig); free(hxh); free(hb); free(hy); free(hbig_h);
    return bad;
}

int main(void) {
    int bad = 0;
    bad += run_case(256);   /* gemv_t15_1w path */
    bad += run_case(2048);  /* gemv_t15_sk path */
    printf("RESULT: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
