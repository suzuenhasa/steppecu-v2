CUDA_HOME ?= /usr/local/cuda-11.8
NVCC      := $(CUDA_HOME)/bin/nvcc
CXX       := g++

# Auto-detect GPU SM arch if not specified (override with e.g. SM=89 or SM=120)
SM ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' | tr -d ' ')
ifeq ($(SM),)
  SM := 75
endif

CXXFLAGS  := -O3 -std=c++17 -march=native -pthread -Wall -Wextra -Wno-unused-parameter
NVCCFLAGS := -O3 -std=c++17 -arch=sm_$(SM) --use_fast_math -Xcompiler "-O3 -pthread -Wall -Wno-unused-parameter"
LDFLAGS   := -L$(CUDA_HOME)/lib64 -lcublas -lcusolver -lcufft -lz -lpthread

TARGET    := steppecu
BUILD     := build

OBJS := $(BUILD)/geno_io.o $(BUILD)/convert_io.o $(BUILD)/fastq_caller.o $(BUILD)/gvcf_ingest.o $(BUILD)/fstats_gpu.o $(BUILD)/qpadm_solver.o $(BUILD)/relatives_gpu.o $(BUILD)/pca_gpu.o $(BUILD)/dates_gpu.o $(BUILD)/admixture_gpu.o $(BUILD)/gwas_gpu.o $(BUILD)/fst_hmm_gpu.o $(BUILD)/prs_time_gpu.o $(BUILD)/main.o

.PHONY: all clean test

all: $(TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/geno_io.o: src/geno_io.cpp src/geno_io.hpp src/convert_io.hpp src/common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/convert_io.o: src/convert_io.cpp src/convert_io.hpp src/geno_io.hpp src/common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/fastq_caller.o: src/fastq_caller.cpp src/fastq_caller.hpp src/geno_io.hpp src/common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/gvcf_ingest.o: src/gvcf_ingest.cpp src/gvcf_ingest.hpp src/geno_io.hpp src/common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/fstats_gpu.o: src/fstats_gpu.cu src/fstats_gpu.cuh src/geno_io.hpp src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/qpadm_solver.o: src/qpadm_solver.cu src/qpadm_solver.cuh src/fstats_gpu.cuh src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/relatives_gpu.o: src/relatives_gpu.cu src/relatives_gpu.cuh src/geno_io.hpp src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/pca_gpu.o: src/pca_gpu.cu src/pca_gpu.cuh src/geno_io.hpp src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/dates_gpu.o: src/dates_gpu.cu src/dates_gpu.cuh src/geno_io.hpp src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/admixture_gpu.o: src/admixture_gpu.cu src/admixture_gpu.cuh src/geno_io.hpp src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/gwas_gpu.o: src/gwas_gpu.cu src/gwas_gpu.cuh src/geno_io.hpp src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/fst_hmm_gpu.o: src/fst_hmm_gpu.cu src/fst_hmm_gpu.cuh src/geno_io.hpp src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/prs_time_gpu.o: src/prs_time_gpu.cu src/prs_time_gpu.cuh src/geno_io.hpp src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/main.o: src/main.cu src/geno_io.hpp src/convert_io.hpp src/fastq_caller.hpp src/gvcf_ingest.hpp src/fstats_gpu.cuh src/qpadm_solver.cuh src/relatives_gpu.cuh src/pca_gpu.cuh src/dates_gpu.cuh src/admixture_gpu.cuh src/gwas_gpu.cuh src/fst_hmm_gpu.cuh src/prs_time_gpu.cuh src/cpu_oracle.hpp src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(NVCC) -arch=sm_$(SM) $(OBJS) -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD) $(TARGET)
