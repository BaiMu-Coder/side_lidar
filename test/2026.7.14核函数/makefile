cuda_home := /usr/local/cuda-11.4
nvcc := ${cuda_home}/bin/nvcc

nvcc_flags := -std=c++14 -O1

include := -I${cuda_home}/include
libs := -lcuda

target :=test
src :=test.cu

all : ${target}

${target} : ${src}
	@${nvcc} ${nvcc_flags} ${include} $< -o $@ ${libs}

run : ${target}
	@./${target}

clean:
	@rm -rf ${target}