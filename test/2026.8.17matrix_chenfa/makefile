cuda_home := /usr/local/cuda-11.4
nvcc := ${cuda_home}/bin/nvcc

nvcc_flags := -std=c++14 -O1

include := -I${cuda_home}/include


# OpenCV
#头文件路径
opencv_include := -I/usr/include/opencv4
#库文件路径
opencv_lib := -L/usr/lib/x86_64-linux-gnu


#具体链接哪些库
libs := -lcuda \
        -lopencv_core \
        -lopencv_imgproc \
        -lopencv_imgcodecs \
        -lopencv_highgui


target :=test
src :=test.cu

all : ${target}

${target} : ${src}
	@${nvcc} ${nvcc_flags} ${include} ${opencv_include} $< -o $@ ${opencv_lib} ${libs}

run : ${target}
	@./${target}

clean:
	@rm -rf ${target}