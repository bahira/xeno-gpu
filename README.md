# XENO GPU

GPU-side XENO kernels: WebGPU compute shaders and the CUDA prototypes from the
Codex v3.0 T4 campaign.

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Status, honestly

- **No GPU is available on the machine this repo was assembled on.** Nothing here
  was executed on a GPU by this repo's author since the T4 run.
- The CUDA kernels of Codex v3.0 (Top7-3Bit unpack+GEMV, Hölder KV pruning fused,
  bucket `dp4a`, Q6/Q8 GEMV, Turbo CUDAGraph, INT8 Tensor Core) were written in a
  Colab notebook. **They are not yet extracted as standalone `.cu` files here.**
  The notebook is archived in [xeno-papers](https://github.com/bahira/xeno-papers).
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

## What is not verified

- Any real GPU timing, VRAM bandwidth, occupancy or numerical drift on hardware.
- The CUDA kernels' correctness beyond the notebook outputs.

## Roadmap

1. Extract every CUDA kernel from the v3.0 notebook into `cuda/` with a build
   script and its expected checksums.
2. Add a Triton port.
3. Run the WGSL shaders on a real WebGPU device and record the numbers.

## License

MIT.
