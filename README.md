# XENO GPU

GPU-side XENO kernels: WebGPU compute shaders and the CUDA prototypes from the
Codex v3.0 T4 campaign.

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Status, honestly

- **No GPU is available on the machine this repo was assembled on.** Nothing here
  was executed on a GPU by this repo's author since the T4 run.
- The CUDA kernels of Codex v3.0 are now extracted verbatim into `cuda/` (see its
  README): they are the notebook sources, without the host harness, and are
  **not compiled or run** here. The notebook is archived in
  [xeno-papers](https://github.com/bahira/xeno-papers).
- What is here is the source that exists as files: the WebGPU shaders, the CPU
  simulation of the 32-lane GPU kernel, and the bucket-factored CUDA kernel.

## Contents

| File | What |
|---|---|
| `web/xeno.wgsl` | WebGPU v7 compute decoder |
| `web/xeno_top7_gemv.wgsl` | two-pass Top7 GEMV: `gemv_top7_3bit` + `patch_exceptions_csr` |
| `web/xeno_decode.js` | JS v7 decoder (T0/T1/T2 tiers) used by the viewer |
| `usecases/xeno_gpu_cuda_simt.c` | 32-lane warp CUDA reference simulated on CPU |
| `usecases/xeno_bucket_gpu.cu` | bucket-factored matmul on CUDA (split 9-bit / `dp4a`) |
| `web/xeno_3dgs_webgpu.html` | WGSL Top7-3Bit 3DGS unpacker demo |

## What we could verify without a GPU

- `usecases/xeno_gpu_cuda_simt.c` compiles and runs on CPU: 72.46%, `memcmp=OK`.
- The WGSL logic is mirrored in C by `xeno_top7_gemv_check` (2.21% exceptions,
  `max|dy| = 1.19e-07` float32 vs a double reference).
- `web/xeno_decode.js` decodes the fixture bit-exact in Node.

Re-ran here (WSL Ubuntu for the C, Node 24 on Windows for the JS):

- `gcc -O3 -mavx2 -mfma -fopenmp -I <XENO-2765>/usecases/part3
  usecases/xeno_gpu_cuda_simt.c -lm` then run:
  `[XENO-GPU-SIMT32] memcmp=OK | exp=3680 B + sm=8192 B (72.46%)` -- identical.
- `web/xeno_decode.js` with the project fixture (`points.xv7` vs `points.bf16`,
  N=393216): `T2 bit-exact: true | T1 cosine: 1.000000 | T0 finite: true`.

The CUDA kernels stay uncompiled on the author's laptop; they were compiled and
executed on **DGX Spark (GB10, sm_121, CUDA 13.0.88)** on 2026-12-24:

| Harness | Result |
|---|---|
| `harness05` (bucket dp4a vs ref) | PASS, 0.0187 ms/launch |
| `harness09` (T15 gemv/embed/unpack vs ref) | PASS (K=256, K=2048) |
| `top7` (Top7-3Bit GEMV) | 270 GB/s VRAM, 1.63× vs raw uint4 |
| `holder_kv` (Hölder KV pruning) | 97.50 % pruned, recall 100 % (×78.19) |
| `holder_kv_wave` | 98.61 % tiles pruned, `memcmp==0` PASS |

## What is not verified

- Any real GPU timing on a second GPU generation (T4 vs GB10 are different
  devices: compare deterministic columns only, never "faster than T4").
- The CUDA kernels' correctness beyond the harness outputs.

## Roadmap

1. Extract every CUDA kernel from the v3.0 notebook into `cuda/` with a build
   script and its expected checksums.
2. Add a Triton port.
3. Run the WGSL shaders on a real WebGPU device and record the numbers.

## License

MIT.
