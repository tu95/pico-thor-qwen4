CUDA13_DIR := $(CURDIR)/cuda13
ifneq ($(wildcard $(CUDA13_DIR)/rt/bin/nvcc),)
NVCC     ?= $(CUDA13_DIR)/rt/bin/nvcc
else
NVCC     ?= nvcc
endif
CXX      ?= g++
GENCODE  := -gencode arch=compute_110a,code=sm_110a
CXXFLAGS := -O3 -std=c++20 -Wall -Wextra -Wno-unused-parameter -pthread
NVFLAGS  := -O3 -std=c++20 $(GENCODE) --use_fast_math -lineinfo \
            -Xcompiler "-O3 -pthread -fopenmp -Wall -Wno-unused-parameter -Wno-sign-compare" \
            -Xptxas -v

EXTRA_LIB :=
ifneq ($(wildcard $(CUDA13_DIR)/cublas/lib/libcublasLt.so),)
EXTRA_LIB += -L$(CUDA13_DIR)/cublas/lib
endif
ifneq ($(wildcard $(CUDA13_DIR)/compat/libcuda.so),)
EXTRA_LIB += -L$(CUDA13_DIR)/compat
endif
ifneq ($(wildcard $(CUDA13_DIR)/rt/lib/libcudart.so),)
EXTRA_LIB += -L$(CUDA13_DIR)/rt/lib
endif

RPATH_FLAGS := -Xlinker --disable-new-dtags -Xlinker '-rpath,$$ORIGIN/../cuda13/cublas/lib:$$ORIGIN/../cuda13/compat:$$ORIGIN/../cuda13/rt/lib'
LDFLAGS  := $(EXTRA_LIB) $(RPATH_FLAGS) -lcublas -lcublasLt -lcuda -lcudart -lpthread -lgomp

BUILD_DIR := build
SRC_DIR   := src

CU_SRCS := \
	$(SRC_DIR)/weights.cu \
	$(SRC_DIR)/kernels/dense.cu \
	$(SRC_DIR)/kernels/hc4.cu \
	$(SRC_DIR)/kernels/ple.cu \
	$(SRC_DIR)/kernels/gdn.cu \
	$(SRC_DIR)/kernels/qsa.cu \
	$(SRC_DIR)/kernels/moe_nvfp4.cu \
	$(SRC_DIR)/kernels/dflash2.cu \
	$(SRC_DIR)/kernels/vision.cu \
	$(SRC_DIR)/kv_l2_cache.cu \
	$(SRC_DIR)/engine.cu \
	$(SRC_DIR)/http/pico_engine_runner.cu \
	$(SRC_DIR)/main.cu

CPP_SRCS := \
	$(SRC_DIR)/safetensors.cpp \
	$(SRC_DIR)/http/tokenizer.cpp \
	$(SRC_DIR)/http/qwen4_chat.cpp \
	$(SRC_DIR)/http/vision_prep.cpp \
	$(SRC_DIR)/http/metrics_store.cpp \
	$(SRC_DIR)/http/http_server.cpp

OBJS := $(patsubst $(SRC_DIR)/%.cu,$(BUILD_DIR)/%.o,$(CU_SRCS)) \
        $(patsubst $(SRC_DIR)/%.cpp,$(BUILD_DIR)/%.o,$(CPP_SRCS))

TARGET := $(BUILD_DIR)/pico-qwen4

.PHONY: all clean dirs test-loader test-antiloop

all: dirs $(TARGET)

dirs:
	@mkdir -p $(BUILD_DIR)/kernels $(BUILD_DIR)/http

HDRS := $(wildcard $(SRC_DIR)/*.cuh $(SRC_DIR)/*.hpp $(SRC_DIR)/kernels/*.cuh)
HTTP_HDRS := $(wildcard $(SRC_DIR)/http/*.hpp $(SRC_DIR)/http/*.cuh)

$(BUILD_DIR)/http/%.o: $(SRC_DIR)/http/%.cu $(HDRS) $(HTTP_HDRS) | dirs
	$(NVCC) $(NVFLAGS) -I$(SRC_DIR) -c $< -o $@

$(BUILD_DIR)/http/%.o: $(SRC_DIR)/http/%.cpp $(HTTP_HDRS) | dirs
	$(CXX) $(CXXFLAGS) -fopenmp -I$(SRC_DIR) -c $< -o $@

$(BUILD_DIR)/main.o: $(SRC_DIR)/main.cu $(HDRS) $(HTTP_HDRS) | dirs
	$(NVCC) $(NVFLAGS) -I$(SRC_DIR) -c $< -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu $(HDRS) | dirs
	$(NVCC) $(NVFLAGS) -I$(SRC_DIR) -c $< -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp $(HDRS) | dirs
	$(CXX) $(CXXFLAGS) -fopenmp -I$(SRC_DIR) -c $< -o $@

$(TARGET): $(OBJS)
	$(NVCC) $(GENCODE) $(OBJS) -o $@ $(LDFLAGS)

# Host-only unit test for safetensors index + PLE n-gram disk reader (runs on Mac or Thor)
test-loader: dirs $(SRC_DIR)/safetensors.cpp $(SRC_DIR)/test_loader.cpp
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/safetensors.cpp $(SRC_DIR)/test_loader.cpp -o $(BUILD_DIR)/test_loader
	./$(BUILD_DIR)/test_loader

# Host-only unit test for Option 3 Anti-Loop Guardrails (DRY + ThinkLoopGuard)
test-antiloop: dirs $(SRC_DIR)/antiloop.hpp tests/test_antiloop.cpp
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) tests/test_antiloop.cpp -o $(BUILD_DIR)/test_antiloop
	./$(BUILD_DIR)/test_antiloop

clean:
	rm -rf $(BUILD_DIR)
