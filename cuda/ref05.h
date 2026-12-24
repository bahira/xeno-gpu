// ref05.h - CPU reference for 05_bucket_dp4a_1.cu (plain C99, no CUDA).
//
// The bucket-factored BF16 GEMV: 49 exact int64 buckets of the four int8
// products, then one ldexp epilogue. ref05_gemv mirrors the kernel line by
// line; oracle05_gemv is the mathematical value the buckets encode, so the
// two together test the factorization itself.
#ifndef XENO_REF05_H
#define XENO_REF05_H
#include <stdint.h>
#include <stddef.h>
#include <math.h>

/* Mirrors the kernel: per-row 49 buckets of the four int8 products. */
static void ref05_gemv(const int8_t* sW, const int8_t* mW, const uint8_t* bW,
                       const int8_t* sX, const int8_t* mX, const uint8_t* bX,
                       const uint8_t* lutW, const uint8_t* lutX,
                       const float* exc_row_sum, float* y, int M, int K) {
    for (int row = 0; row < M; row++) {
        int64_t ss[49] = {0}, smx[49] = {0}, sxmw[49] = {0}, mm[49] = {0};
        for (int c = 0; c < K; c++) {
            unsigned bw = bW[(size_t)row * K + c], bx = bX[c];
            if (bw < 7u && bx < 7u) {
                int w = sW[(size_t)row * K + c], mw = mW[(size_t)row * K + c];
                int x = sX[c], mx = mX[c];
                int k = (int)bw * 7 + (int)bx;
                ss[k] += w * x; smx[k] += w * mx; sxmw[k] += x * mw; mm[k] += mw * mx;
            }
        }
        double acc = (double)exc_row_sum[row];
        for (int bw = 0; bw < 7; bw++)
            for (int bx = 0; bx < 7; bx++) {
                int k = bw * 7 + bx;
                int64_t B = 16384LL * ss[k] + 128LL * (smx[k] + sxmw[k]) + mm[k];
                if (B) acc += ldexp((double)B, (int)lutW[bw] + (int)lutX[bx] - 268);
            }
        y[row] = (float)acc;
    }
}

/* The mathematical value the buckets encode: each element is (s*128+m)*2^(e-134). */
static void oracle05_gemv(const int8_t* sW, const int8_t* mW, const uint8_t* bW,
                          const int8_t* sX, const int8_t* mX, const uint8_t* bX,
                          const uint8_t* lutW, const uint8_t* lutX,
                          const float* exc_row_sum, double* y, int M, int K) {
    for (int row = 0; row < M; row++) {
        double acc = (double)exc_row_sum[row];
        for (int c = 0; c < K; c++) {
            unsigned bw = bW[(size_t)row * K + c], bx = bX[c];
            if (bw < 7u && bx < 7u) {
                double vw = (double)sW[(size_t)row * K + c] * 128.0 + (double)mW[(size_t)row * K + c];
                double vx = (double)sX[c] * 128.0 + (double)mX[c];
                acc += vw * vx * ldexp(1.0, (int)lutW[bw] + (int)lutX[bx] - 268);
            }
        }
        y[row] = acc;
    }
}
#endif
