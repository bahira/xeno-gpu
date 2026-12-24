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

## Status: unverified

- **No GPU was available** where these were extracted. They are not compiled or
  run by this repository.
- They are the T4 sources, not a curated library: includes, launch code and
  host-side glue were in the notebook around them and are not included here.
- The numbers they produced (Codex v3.0) are in the papers; this repository
  only makes the source reviewable.

## Build (on a CUDA machine)

```bash
nvcc -O3 -arch=sm_75 your_harness.cu 07_top7_gemv_2.cu -o top7
```

DGX Spark (GB10, Blackwell, compute capability 12.1) needs CUDA >= 13.0:
`nvcc -O3 -gencode arch=compute_121,code=sm_121 ...`.

You need to supply the host harness (buffers, launches) that the notebook had.

## What would make this a real library

1. A common header with the kernel signatures and a host launcher.
2. A CPU reference for each kernel and a comparison test.
3. CI on a GPU runner.
