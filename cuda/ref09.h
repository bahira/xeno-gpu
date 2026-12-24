// ref09.h - CPU reference + packer for 09_qwen_inference_3.cu (plain C99).
//
// The T15 4-bit format: per 128-column tile, 32 lanes x 4 values. smp holds
// the sign+mantissa byte, exp the 4-bit exponent code (15 = zero), and the
// erp/ec/ev triple carries the exceptions. t15_build packs a synthetic model
// and keeps its exact float image in `orig`, so every decoder path can be
// checked against the values it should reproduce.
#ifndef XENO_REF09_H
#define XENO_REF09_H
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static float bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

/* Mirrors dec_4b. */
static float dec_4b_cpu(uint8_t sm, uint32_t code, uint64_t llo, uint64_t lhi) {
    uint64_t src = (code < 8u) ? llo : lhi;
    uint32_t e = (uint32_t)((src >> ((code & 7u) << 3)) & 0xFFu);
    uint32_t u;
    float f;
    if (code >= 15u) return 0.0f;
    u = (((uint32_t)(sm & 0x80u)) << 24) | (e << 23) | (((uint32_t)(sm & 0x7Fu)) << 16);
    memcpy(&f, &u, 4);
    return f;
}

typedef struct {
    int M, K, nt, n_exc;
    uint32_t *smp;      /* M*nt*32 */
    uint16_t *ex;       /* M*nt*32 */
    int *erp;           /* M+1 */
    int *ec;            /* n_exc */
    uint16_t *ev;       /* n_exc */
    float *orig;        /* M*K, the exact value each slot encodes */
    uint64_t llo, lhi;
} t15_model;

/* Pack M x K BF16 weights into the T15 layout (exponents 120..134 in the LUT,
   zeros as code 15, everything else as exceptions). */
static void t15_build(t15_model *m, int M, int K, uint32_t seed) {
    uint32_t rng = seed;
    int ne = 0;
    m->M = M; m->K = K; m->nt = K >> 7;
    m->smp = (uint32_t *)calloc((size_t)M * m->nt * 32, 4);
    m->ex  = (uint16_t *)calloc((size_t)M * m->nt * 32, 2);
    m->erp = (int *)calloc((size_t)M + 1, 4);
    m->ec  = (int *)malloc((size_t)M * K * 4);
    m->ev  = (uint16_t *)malloc((size_t)M * K * 2);
    m->orig = (float *)malloc((size_t)M * K * 4);
    m->llo = 0; m->lhi = 0;
    for (int k = 0; k < 8; k++) m->llo |= (uint64_t)(120 + k) << (k * 8);
    for (int k = 0; k < 8; k++) m->lhi |= (uint64_t)(128 + k) << (k * 8);
    for (int r = 0; r < M; r++) {
        m->erp[r] = ne;
        for (int t = 0; t < m->nt; t++)
            for (int lane = 0; lane < 32; lane++) {
                size_t idx = ((size_t)r * m->nt + t) * 32 + lane;
                uint32_t sm4 = 0;
                uint16_t ex4 = 0;
                for (int j = 0; j < 4; j++) {
                    int col = (t << 7) + (j << 5) + lane;
                    uint32_t kind, code = 15u;
                    uint16_t v;
                    uint8_t sm;
                    unsigned e;
                    rng = rng * 1664525u + 1013904223u;
                    kind = (rng >> 8) % 100u;
                    if (kind < 5u) v = 0;
                    else {
                        int ex = (kind < 90u) ? 120 + (int)((rng >> 16) % 7u) : 100 + (int)((rng >> 16) % 10u);
                        v = (uint16_t)(((rng >> 31) << 15) | ((uint32_t)ex << 7) | (rng & 0x7Fu));
                    }
                    sm = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
                    e = (v >> 7) & 0xFFu;
                    for (uint32_t k = 0; k < 15u; k++) {
                        uint64_t src = (k < 8u) ? m->llo : m->lhi;
                        if (((src >> ((k & 7u) << 3)) & 0xFFu) == e) { code = k; break; }
                    }
                    if (code == 15u && v != 0) { m->ec[ne] = col; m->ev[ne] = v; ne++; }
                    m->orig[(size_t)r * K + col] = bf16_to_f32(v);
                    sm4 |= (uint32_t)sm << (j * 8);
                    ex4 |= (uint16_t)code << (j * 4);
                }
                m->smp[idx] = sm4; m->ex[idx] = ex4;
            }
    }
    m->erp[M] = ne; m->n_exc = ne;
}

static void t15_free(t15_model *m) { free(m->smp); free(m->ex); free(m->erp); free(m->ec); free(m->ev); free(m->orig); }

static void t15_decode_row(const t15_model *m, int row, float *w) {
    for (int t = 0; t < m->nt; t++)
        for (int lane = 0; lane < 32; lane++) {
            size_t idx = ((size_t)row * m->nt + t) * 32 + lane;
            uint32_t sm4 = m->smp[idx];
            uint16_t ex4 = m->ex[idx];
            int cb = (t << 7) + lane;
            for (int j = 0; j < 4; j++)
                w[cb + (j << 5)] = dec_4b_cpu((uint8_t)((sm4 >> (j * 8)) & 0xFFu), (ex4 >> (j * 4)) & 0xFu, m->llo, m->lhi);
        }
    for (int i = m->erp[row]; i < m->erp[row + 1]; i++) w[m->ec[i]] = bf16_to_f32(m->ev[i]);
}

static void t15_ref_gemv(const t15_model *m, const float *x, const float *bias, float *y) {
    float *w = (float *)malloc((size_t)m->K * 4);
    for (int r = 0; r < m->M; r++) {
        double acc = bias ? (double)bias[r] : 0.0;
        t15_decode_row(m, r, w);
        for (int c = 0; c < m->K; c++) acc += (double)w[c] * x[c];
        y[r] = (float)acc;
    }
    free(w);
}

static void t15_ref_embed(const t15_model *m, const int64_t *ids, int nt, float *out) {
    for (int b = 0; b < nt; b++) t15_decode_row(m, (int)ids[b], out + (size_t)b * m->K);
}

static void t15_ref_unpack(const t15_model *m, float *out) {
    for (int r = 0; r < m->M; r++) t15_decode_row(m, r, out + (size_t)r * m->K);
}
#endif
