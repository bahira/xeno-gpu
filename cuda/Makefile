# CUDA harnesses and CPU references for the T4 kernels.
# DGX Spark (GB10) is sm_121 and needs CUDA >= 13.0; T4-era GPUs: make ARCH=-arch=sm_75
NVCC    ?= nvcc
CC      ?= gcc
ARCH    ?= -gencode arch=compute_121,code=sm_121
CFLAGS  ?= -O2

.PHONY: all ref harness standalone clean

all: ref harness

ref: test_ref
	./test_ref

test_ref: test_ref.c ref05.h ref09.h
	$(CC) $(CFLAGS) -Wall -Wextra test_ref.c -o $@ -lm

harness: harness05 harness09

harness05: harness05.cu 05_bucket_dp4a_1.cu ref05.h xeno_kernels.h
	$(NVCC) -O3 $(ARCH) harness05.cu 05_bucket_dp4a_1.cu -o $@

harness09: harness09.cu 09_qwen_inference_3.cu ref09.h xeno_kernels.h
	$(NVCC) -O3 $(ARCH) harness09.cu 09_qwen_inference_3.cu -o $@

standalone: top7 holder_kv holder_kv_wave

top7: 07_top7_gemv_2.cu
	$(NVCC) -O3 $(ARCH) $< -o $@

holder_kv: 11_holder_kv_4.cu
	$(NVCC) -O3 $(ARCH) $< -o $@

holder_kv_wave: 11_holder_kv_5.cu
	$(NVCC) -O3 $(ARCH) $< -o $@

clean:
	rm -f test_ref test_ref.exe harness05 harness05.exe harness09 harness09.exe top7 top7.exe holder_kv holder_kv.exe holder_kv_wave holder_kv_wave.exe *.o
