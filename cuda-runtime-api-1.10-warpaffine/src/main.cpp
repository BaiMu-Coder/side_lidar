// 引入 CUDA Runtime API，例如 cudaMalloc、cudaMemcpy 和 cudaFree。
#include <cuda_runtime.h>
// 引入 OpenCV，使用 Mat、Size、imread 和 imwrite 等图像处理接口。
#include <opencv2/opencv.hpp>

#include <stdio.h>

// 省略 cv:: 前缀，使代码可以直接写 Mat、Size、imread 等名称。
using namespace cv;


#define min(a, b) ((a) < (b) ? (a) : (b))

#define checkRuntime(op) __check_cuda_runtime((op), #op, __FILE__, __LINE__)

// 检查一个 CUDA Runtime API 的返回值，并在失败时打印完整的定位信息。
bool __check_cuda_runtime(cudaError_t code, const char* op, const char* file, int line){
    if(code != cudaSuccess){
        //根据错误码取得便于程序识别的错误名称，例如 cudaErrorMemoryAllocation。
        const char* err_name = cudaGetErrorName(code);
        //根据错误码取得便于人阅读的错误描述。
        const char* err_message = cudaGetErrorString(code);
        //输出出错文件、行号、调用表达式、错误名称以及错误描述。
        printf("runtime error %s:%d  %s failed. \n  code = %s, message = %s\n", file, line, op, err_name, err_message);
        // 用 false 告诉调用方，本次 CUDA 操作失败了。
        return false;
    }
    return true;
}


// 声明在 affine.cu 中实现的入口函数，让本文件可以调用 CUDA 仿射变换。
void warp_affine_bilinear(
    // 输入图像的 GPU 地址、每行字节数、宽度和高度。
    uint8_t* src, int src_line_size, int src_width, int src_height,
    // 输出图像的 GPU 地址、每行字节数、宽度和高度。
    uint8_t* dst, int dst_line_size, int dst_width, int dst_height,
    // 目标像素在原图之外时使用的填充值。
    uint8_t fill_value
);


// 将输入图像等比例缩放并居中放入指定尺寸的输出图像。
Mat warpaffine_to_center_align(const Mat& image, const Size& size){
    // 创建一张指定尺寸的三通道 8 位无符号输出图像；CV_8UC3 通常表示 BGR 图像。
    Mat output(size, CV_8UC3);

    
    // 保存输入图像在 GPU 显存中的地址，nullptr 表示暂时没有分配显存。
    uint8_t* psrc_device = nullptr;
    // 保存输出图像在 GPU 显存中的地址。
    uint8_t* pdst_device = nullptr;
    // 输入图像共有 cols*rows 个像素，每个像素有 3 个单字节通道。
    size_t src_size = image.cols * image.rows * 3;
    // 输出图像所需字节数同样等于宽度×高度×3 通道。
    size_t dst_size = size.width * size.height * 3;


    // 在 GPU 上为输入图像分配 src_size 字节的显存。
    checkRuntime(cudaMalloc(&psrc_device, src_size));
    // 在 GPU 上为输出图像分配 dst_size 字节的显存。
    checkRuntime(cudaMalloc(&pdst_device, dst_size));
    // 将 OpenCV Mat 中的输入像素从主机内存复制到 GPU 显存。
    checkRuntime(cudaMemcpy(psrc_device, image.data, src_size, cudaMemcpyHostToDevice));
    
    // 调用 affine.cu 中的函数，配置并启动 CUDA 核函数。
    warp_affine_bilinear(
        // 输入地址、输入行跨度（宽度×3 字节）、输入宽度和输入高度。
        psrc_device, image.cols * 3, image.cols, image.rows,
        // 输出地址、输出行跨度（宽度×3 字节）、输出宽度和输出高度。
        pdst_device, size.width * 3, size.width, size.height,
        // 原图覆盖不到的区域填充灰度值 114；三个 BGR 通道都会使用它。
        114
    );

    // 检查刚才启动 CUDA 核函数时是否发生配置或启动错误。
    checkRuntime(cudaPeekAtLastError());
    // 将 GPU 上处理完成的输出像素复制回 output 所管理的主机内存。
    checkRuntime(cudaMemcpy(output.data, pdst_device, dst_size, cudaMemcpyDeviceToHost));
    // 释放输入图像占用的 GPU 显存，避免显存泄漏。
    checkRuntime(cudaFree(psrc_device));
    // 释放输出图像占用的 GPU 显存。
    checkRuntime(cudaFree(pdst_device));
    // 按值返回 OpenCV 图像；Mat 内部使用引用计数，不会复制整张图的像素。
    return output;
}

// 程序入口。
int main(){
    // 从当前工作目录读取 yq.jpg；OpenCV 默认按 BGR 三通道格式解码彩色图片。
    Mat image = imread("yq.jpg");
    // 把原图等比例缩放并居中到 640×640 的画布中。
    Mat output = warpaffine_to_center_align(image, Size(640, 640));
    // 将处理结果编码并保存为当前目录下的 output.jpg。
    imwrite("output.jpg", output);
    // 在终端提示处理已经完成以及结果文件的位置。
    printf("Done. save to output.jpg\n");
    // 返回 0，表示程序正常结束。
    return 0;
}