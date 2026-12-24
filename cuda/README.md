# CUDA kernels from the Codex v3.0 notebook

Extracted **verbatim** from `XENOCLEAN_T4_2026-12-04.ipynb` (archived in
[xeno-papers](https://github.com/bahira/xeno-papers)). Each file keeps the
notebook cell index in its name.

| File | Kernel |
|---|---|
| `05_bucket_dp4a_1.cu` | bucket-factored BF16 matmul via `__dp4a` |
| `07_top7_gemv_2.cu` | Top7-3Bit unpack + GEMV (warp-coalesced) |
| `09_qwen_inference_3.cu` | Q6/Q8 GEMV + Top15 embedding |
| `11_holder_kv_4.cu` | Hölder KV pruning (fused) |
| `11_holder_kv_5.cu` | Hölder KV pruning (second variant) |

## Status

- **Compiled for sm_121 in CI; executed on DGX Spark (GB10, sm_121, CUDA
  13.0.88) on 2026-12-24.** `make harness standalone` builds; `harness05` PASS,
  `harness09` PASS (K=256, K=2048), `top7` 270 GB/s VRAM (1.63× vs raw uint4),
  `holder_kv` 97.50 % pruned recall 100 % (×78.19), `holder_kv_wave` 98.61 %
  tiles pruned `memcmp==0` PASS. T4 ≠ GB10: deterministic columns only, no
  speed comparison against T4 is claimed.
- They are the T4 sources, not a curated library: includes, launch code and
  host-side glue were in the notebook around them and are not included here.
- The numbers they produced (Codex v3.0) are in the papers; this repository
  only makes the source reviewable.

## Build and test

CPU references (no GPU, no CUDA toolkit needed):

    make ref    # or: gcc -O2 -Wall -Wextra test_ref.c -o test_ref -lm && ./test_ref

Kernels and harnesses (needs nvcc; the default target is sm_121, the DGX Spark):

    make harness standalone    # or: make ARCH=-arch=sm_75 for Turing/T4

`harness05` and `harness09` compare the GPU output against `ref05.h`/`ref09.h`
and print PASS/FAIL; run them on a machine with a GPU.

## What would make this a real library

1. ~~A common header with the kernel signatures and a host launcher.~~
   `xeno_kernels.h` plus `harness05.cu`/`harness09.cu` do this for the 05/09
   kernels; 07 and 11 already carry their own main.
2. ~~A CPU reference for each kernel and a comparison test.~~
   `ref05.h`/`ref09.h` + `test_ref.c` cover 05/09; 07 and 11 compare inside
   their own mains.
3. CI on a GPU runner. Compile-only CI exists now; a GPU runner is still
   missing.
