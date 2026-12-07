# A command-line assignment, such as make CUDA_HOME=/path/to/cuda, overrides this
CUDA_HOME := /usr/local/cuda
NVCC := $(CUDA_HOME)/bin/nvcc
CC = gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra
ARCH ?= sm_75
NVCCFLAGS ?= -O3 -lineinfo -arch=$(ARCH) -Xcompiler=-Wall,-Wextra
SANITIZER := $(CUDA_HOME)/bin/compute-sanitizer
OBJECTS := row_reduce.o matrix_generator.o test.o
DATASET_DIR ?= datasets
REPEATS ?= 7
KIND ?= all

all: row_reduce matrix_generator

row_reduce: $(OBJECTS)
	$(NVCC) $(NVCCFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

row_reduce.o: row_reduce.cu gf2.h
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -c $< -o $@

%.o: %.c gf2.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

matrix_generator: matrix_generator.c gf2.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -DGF2_GENERATOR_MAIN $< $(LDFLAGS) $(LDLIBS) -o $@

generator: matrix_generator

datasets: matrix_generator
	./matrix_generator "$(DATASET_DIR)" 5 7 1 123 3
	./matrix_generator "$(DATASET_DIR)" 33 65 1 456 31
	./matrix_generator "$(DATASET_DIR)" 4096 2048 2 789

test: row_reduce
	bash test.sh "$(DATASET_DIR)" "$(REPEATS)" "$(KIND)"

check: row_reduce
	CUDA_MODULE_LOADING=EAGER ./row_reduce --self-test
	CUDA_MODULE_LOADING=EAGER ./row_reduce matrix.txt

sanitize: row_reduce
	CUDA_MODULE_LOADING=EAGER $(SANITIZER) --error-exitcode 1 --tool memcheck ./row_reduce --self-test
	CUDA_MODULE_LOADING=EAGER $(SANITIZER) --error-exitcode 1 --tool initcheck ./row_reduce --self-test
	CUDA_MODULE_LOADING=EAGER $(SANITIZER) --error-exitcode 1 --tool racecheck ./row_reduce --self-test
	CUDA_MODULE_LOADING=EAGER $(SANITIZER) --error-exitcode 1 --tool synccheck ./row_reduce --self-test

clean:
	rm -f row_reduce matrix_generator $(OBJECTS)

.PHONY: all generator datasets test check sanitize clean
