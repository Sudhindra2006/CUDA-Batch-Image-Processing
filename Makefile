NVCC ?= nvcc
TARGET := build/sobel_batch
SOURCE := main.cu
NVCCFLAGS ?= -O2 -std=c++17

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SOURCE)
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) $(SOURCE) -o $(TARGET)

clean:
	rm -rf build
