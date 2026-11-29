NVCC      ?= nvcc
ARCH      ?= sm_86
BUILD_DIR := build

TARGETS := \
	$(BUILD_DIR)/gpu_dual_xray \
	$(BUILD_DIR)/fast_dual_gen \
	$(BUILD_DIR)/ed25519_ransac_lll_gpu \
	$(BUILD_DIR)/ed25519_wagner_3bit_v4

.PHONY: all clean test

all: $(BUILD_DIR) $(TARGETS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/gpu_dual_xray: cuda/gpu_dual_xray.cu
	$(NVCC) -O3 -arch=$(ARCH) $< -o $@ -lcufft

$(BUILD_DIR)/fast_dual_gen: cpp/fast_dual_gen.cpp
	g++ -O3 -std=c++17 -march=native $< -o $@ -lfplll -lgmpxx -lgmp -lmpfr

$(BUILD_DIR)/ed25519_ransac_lll_gpu: cuda/ed25519_ransac_lll_gpu.cu
	$(NVCC) -O3 -arch=$(ARCH) $< -o $@

$(BUILD_DIR)/ed25519_wagner_3bit_v4: cuda/ed25519_wagner_3bit_v4.cu
	$(NVCC) -O3 -arch=$(ARCH) -Xcompiler -fopenmp $< -o $@ -lcufft

test:
	python3 python/ed25519_auto_audit.py --self-test

clean:
	rm -rf $(BUILD_DIR)
