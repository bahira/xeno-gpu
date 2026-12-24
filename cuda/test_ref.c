// test_ref.c - CPU-only checks of ref05.h / ref09.h. No CUDA, no GPU.
// CI runs this on ubuntu; locally: gcc -O2 test_ref.c -o test_ref -lm
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include "ref05.h"
#include "ref09.h"

static uint32_t rng = 12345u;
static uint32_t next_u32(void) { rng = rng * 1664525u + 1013904223u; return rng; }
static int8_t next_i8(void) { return (int8_t)(next_u32() >> 24); }
static uint8_t next_u8(void) { return (uint8_t)(next_u32() >> 24); }

static int test05(void) {
    enum { M = 8, K = 1024 };
    static int8_t sW[M * K], mW[M * K], sX[K], mX[K];
    static uint8_t bW[M * K], bX[K], lutW[7], lutX[7];
    float exc[M], yref[M];
    double yor[M];
    double worst = 0;
    for (int i = 0; i < M * K; i++) { sW[i] = next_i8(); mW[i] = (int8_t)(next_u8() & 0x7Fu); bW[i] = (uint8_t)(next_u32() % 9u); }
    for (int i = 0; i < K; i++) { sX[i] = next_i8(); mX[i] = (int8_t)(next_u8() & 0x7Fu); bX[i] = (uint8_t)(next_u32() % 9u); }
    for (int i = 0; i < 7; i++) { lutW[i] = (uint8_t)(120 + i); lutX[i] = (uint8_t)(125 + i); }
    for (int r = 0; r < M; r++) exc[r] = (float)((int32_t)(next_u32() % 2001u) - 1000) * 0.25f;
    ref05_gemv(sW, mW, bW, sX, mX, bX, lutW, lutX, exc, yref, M, K);
    oracle05_gemv(sW, mW, bW, sX, mX, bX, lutW, lutX, exc, yor, M, K);
    for (int r = 0; r < M; r++) {
        double d = fabs((double)yref[r] - yor[r]) / (fabs(yor[r]) > 1e-30 ? fabs(yor[r]) : 1.0);
        if (d > worst) worst = d;
    }
    printf("[ref05] bucket GEMV vs oracle: max rel diff %.3e -> %s\n", worst, worst < 1e-5 ? "PASS" : "FAIL");
    return worst < 1e-5;
}

static int check_row(const t15_model *m, int r, const float *w) {
    for (int c = 0; c < m->K; c++) {
        float a = w[c], b = m->orig[(size_t)r * m->K + c];
        uint32_t ua, ub;
        memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
        if (ua != ub) { printf("[ref09] row %d col %d: got %g want %g\n", r, c, a, b); return 0; }
    }
    return 1;
}

static int test09(int K) {
    enum { M = 8, NT = 4 };
    t15_model m;
    float *w = (float *)malloc((size_t)K * 4);
    float *big = (float *)malloc((size_t)((NT > M ? NT : M)) * K * 4);
    float x[2048], bias[M], yref[M];
    int64_t ids[NT];
    int ok = 1;
    t15_build(&m, M, K, 999u);
    for (int r = 0; r < M && ok; r++) { t15_decode_row(&m, r, w); ok = check_row(&m, r, w); }
    for (int c = 0; c < K; c++) x[c] = (float)((int32_t)next_u32()) / 2147483648.0f;
    for (int r = 0; r < M; r++) bias[r] = (float)((int32_t)next_u32() % 1000) * 0.001f;
    t15_ref_gemv(&m, x, bias, yref);
    for (int r = 0; r < M && ok; r++) {
        double acc = bias[r];
        for (int c = 0; c < K; c++) acc += (double)m.orig[(size_t)r * K + c] * x[c];
        if (fabs(acc - yref[r]) > 1e-4 * (fabs(acc) + 1.0)) { printf("[ref09] gemv row %d: %g vs %g\n", r, yref[r], acc); ok = 0; }
    }
    for (int b = 0; b < NT; b++) ids[b] = b % M;
    t15_ref_embed(&m, ids, NT, big);
    for (int b = 0; b < NT && ok; b++) ok = check_row(&m, (int)ids[b], big + (size_t)b * K);
    t15_ref_unpack(&m, big);
    for (int r = 0; r < M && ok; r++) ok = check_row(&m, r, big + (size_t)r * K);
    printf("[ref09] K=%d: decode/embed/unpack %s | exceptions %d/%d\n", K, ok ? "PASS" : "FAIL", m.n_exc, M * K);
    t15_free(&m);
    free(w);
    free(big);
    return ok;
}

int main(void) {
    int ok;
    setvbuf(stdout, NULL, _IONBF, 0);
    ok = test05();
    ok &= test09(256);
    ok &= test09(2048);
    printf("%s\n", ok ? "ALL PASS" : "FAILURES");
    return ok ? 0 : 1;
}
