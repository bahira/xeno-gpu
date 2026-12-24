// harness05.cu - host harness for 05_bucket_dp4a_1.cu, compared to ref05.h.
// Needs a GPU. Build: nvcc -O3 $(ARCH) harness05.cu 05_bucket_dp4a_1.cu -o harness05
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include "ref05.h"
#include "xeno_kernels.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

static uint32_t rng = 12345u;
static uint32_t next_u32(void) { rng = rng * 1664525u + 1013904223u; return rng; }

int main(void) {
    enum { M = 8, K = 1024 };
    static int8_t h_sW[M * K], h_mW[M * K], h_sX[K], h_mX[K];
    static uint8_t h_bW[M * K], h_bX[K], h_lutW[7], h_lutX[7];
    float h_exc[M], h_y[M], h_ref[M];
    void *d_sW, *d_mW, *d_bW, *d_sX, *d_mX, *d_bX, *d_lutW, *d_lutX, *d_exc, *d_y;
    int bad = 0;

    for (int i = 0; i < M * K; i++) {
        h_sW[i] = (int8_t)(next_u32() >> 24);
        h_mW[i] = (int8_t)((next_u32() >> 24) & 0x7Fu);
        h_bW[i] = (uint8_t)(next_u32() % 9u);
    }
    for (int i = 0; i < K; i++) {
        h_sX[i] = (int8_t)(next_u32() >> 24);
        h_mX[i] = (int8_t)((next_u32() >> 24) & 0x7Fu);
        h_bX[i] = (uint8_t)(next_u32() % 9u);
    }
    for (int i = 0; i < 7; i++) { h_lutW[i] = (uint8_t)(120 + i); h_lutX[i] = (uint8_t)(125 + i); }
    for (int r = 0; r < M; r++) h_exc[r] = (float)((int32_t)(next_u32() % 2001u) - 1000) * 0.25f;

    CK(cudaMalloc(&d_sW, sizeof h_sW)); CK(cudaMalloc(&d_mW, sizeof h_mW)); CK(cudaMalloc(&d_bW, sizeof h_bW));
    CK(cudaMalloc(&d_sX, sizeof h_sX)); CK(cudaMalloc(&d_mX, sizeof h_mX)); CK(cudaMalloc(&d_bX, sizeof h_bX));
    CK(cudaMalloc(&d_lutW, 7)); CK(cudaMalloc(&d_lutX, 7)); CK(cudaMalloc(&d_exc, sizeof h_exc)); CK(cudaMalloc(&d_y, sizeof h_y));
    CK(cudaMemcpy(d_sW, h_sW, sizeof h_sW, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mW, h_mW, sizeof h_mW, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bW, h_bW, sizeof h_bW, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sX, h_sX, sizeof h_sX, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mX, h_mX, sizeof h_mX, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bX, h_bX, sizeof h_bX, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_lutW, h_lutW, 7, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_lutX, h_lutX, 7, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_exc, h_exc, sizeof h_exc, cudaMemcpyHostToDevice));

    run_dp4a(d_sW, d_mW, d_bW, d_sX, d_mX, d_bX, d_lutW, d_lutX, d_exc, d_y, M, K, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_y, d_y, sizeof h_y, cudaMemcpyDeviceToHost));

    ref05_gemv(h_sW, h_mW, h_bW, h_sX, h_mX, h_bX, h_lutW, h_lutX, h_exc, h_ref, M, K);
    for (int r = 0; r < M; r++) {
        double d = fabs((double)h_y[r] - h_ref[r]) / (fabs(h_ref[r]) > 1e-30 ? fabs(h_ref[r]) : 1.0);
        if (d > 1e-6) { printf("row %d: gpu %.9g ref %.9g\n", r, h_y[r], h_ref[r]); bad++; }
    }

    {
        cudaEvent_t st, en;
        float ms = 0;
        CK(cudaEventCreate(&st)); CK(cudaEventCreate(&en));
        CK(cudaEventRecord(st));
        for (int i = 0; i < 50; i++) run_dp4a(d_sW, d_mW, d_bW, d_sX, d_mX, d_bX, d_lutW, d_lutX, d_exc, d_y, M, K, 0);
        CK(cudaEventRecord(en)); CK(cudaEventSynchronize(en)); CK(cudaEventElapsedTime(&ms, st, en));
        printf("bucket_dp4a %dx%d: %.4f ms/launch\n", M, K, ms / 50.0f);
    }
    printf("RESULT: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
