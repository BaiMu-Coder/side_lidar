CUDA_ROOT := /usr/local/cuda-11.4
NVCC      := $(CUDA_ROOT)/bin/nvcc

CUDA_INC  := $(CUDA_ROOT)/targets/x86_64-linux/include
CUDA_LIB  := $(CUDA_ROOT)/targets/x86_64-linux/lib

TARGET := test
SRC    := test.cu

NVCC_FLAGS := -std=c++17 -I$(CUDA_INC)
LD_FLAGS   := -L$(CUDA_LIB) -lcudart -Xlinker -rpath -Xlinker $(CUDA_LIB)

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LD_FLAGS)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) *.o