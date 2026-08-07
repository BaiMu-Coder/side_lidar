#include <cuda_runtime.h>
#include <iostream>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace std;

// 该矩阵是 图像放缩平移 的
class inverse_matrix
{
public:
  inverse_matrix()
  {
    inverse_matrix_[0] = matrix_[0] = 1;
    inverse_matrix_[1] = matrix_[1] = 0;
    inverse_matrix_[2] = matrix_[2] = 0;

    inverse_matrix_[3] = matrix_[3] = 0;
    inverse_matrix_[4] = matrix_[4] = 1;
    inverse_matrix_[5] = matrix_[5] = 0;

    inverse_matrix_[6] = matrix_[6] = 0;
    inverse_matrix_[7] = matrix_[7] = 0;
    inverse_matrix_[8] = matrix_[8] = 1;
  }

  void compute(const cv::Size &source, const cv::Size &target) // 图像尺寸调整，并居中
  {
    float scale1 = (float)target.width / source.width;
    float scale2 = (float)target.height / source.height;
    float scale = min(scale1, scale2);
    matrix_[0] = matrix_[4] = scale; // (x,y,1) * [矩阵]   对应位置就是放缩比例，然后 第三（前两个值）就是平移的量     （右乘）

    float translation_x = ((float)target.width - source.width * scale) / 2;
    float translation_y = ((float)target.height - source.height * scale) / 2;
    matrix_[6] = translation_x;
    matrix_[7] = translation_y;

    // 求逆 前提 分母不为零，也不可能，毕竟放缩倍数不可能是0
    inverse_matrix_[0] = 1.0 / matrix_[0];
    inverse_matrix_[4] = 1.0 / matrix_[4];
    inverse_matrix_[6] = -1.0 * matrix_[6] / matrix_[0];
    inverse_matrix_[7] = -1.0 * matrix_[7] / matrix_[4];
  }

  __device__ void inverse_point(const float x, const float y, float &result_x, float &result_y) const
  {
    result_x = x * inverse_matrix_[0] + inverse_matrix_[6];
    result_y = y * inverse_matrix_[4] + inverse_matrix_[7];
  }

  float matrix_[9];
  float inverse_matrix_[9];
};

__global__ void affine_bilinear(uint8_t *input, size_t input_width, size_t input_height, uint8_t *output, size_t output_width, size_t output_height, uint8_t padding, inverse_matrix convert_matrix)
{
  int index_x = blockDim.x * blockIdx.x + threadIdx.x;
  int index_y = blockDim.y * blockIdx.y + threadIdx.y;

  if (index_x >= output_width || index_y >= output_height)
    return;

  float x, y;
  // 通过目标点 反向找到 来自源数据的  哪一点
    x = (float)index_x * convert_matrix.inverse_matrix_[0] + convert_matrix.inverse_matrix_[6];
    y = (float)index_y * convert_matrix.inverse_matrix_[4] + convert_matrix.inverse_matrix_[7];
    

  // 双线性插值
  if (x < -1 || x >= input_width || y < -1 || y >= input_height)
    return; // 超出范围的太多了  一个方向上两点都不可用就退出

  int left_x = floorf(x), down_y = floor(y);
  int right_x = left_x + 1, up_y = down_y + 1; // 找出它附近的四个点

  // 左上  左下   右上    右下   各自权重
  float weight1 = (1 - (x - left_x)) * (1 - (y - down_y));
  float weight2 = (1 - (x - left_x)) * (y - down_y);
  float weight3 = (x - left_x) * (1 - (y - down_y));
  float weight4 = (x - left_x) * (y - down_y);

  uint8_t base[] = {padding, padding, padding};
  uint8_t *v1 = base;
  uint8_t *v2 = base;
  uint8_t *v3 = base;
  uint8_t *v4 = base;
  if (left_x >= 0)
  {
    if (down_y >= 0)
      v1 = input + down_y * input_width * 3 + left_x * 3;

    if (up_y < input_height)
      v2 = input + up_y * input_width * 3 + left_x * 3;
  }

  if (right_x < input_width)
  {
    if (down_y >= 0)
      v3 = input + down_y * input_width * 3 + right_x * 3;
    if (up_y < input_height)
      v4 = input + up_y * input_width * 3 + right_x * 3;
  }

  uint8_t *result = output + index_y * output_width * 3 + index_x * 3;
  for (int i = 0; i < 3; ++i)
    result[i] = weight1 * v1[i] + weight2 * v2[i] + weight3 * v3[i] + weight4 * v4[i];
}

int main()
{
  cv::Mat image = cv::imread("zand.jpg");
  cv::Size result_size(100, 140);

  int padding=114;
  cv::Mat output(result_size, CV_8UC3, cv::Scalar(padding, padding, padding));
  uint8_t *input_device, *output_device;
  cudaError_t err;
  err = cudaMalloc(&input_device, sizeof(uint8_t) * image.cols * image.rows * 3);
  if (err != cudaSuccess)
    return err;
  err = cudaMalloc(&output_device, sizeof(uint8_t) * output.cols * output.rows * 3);
  if (err != cudaSuccess)
    return err;
  cudaMemcpy(input_device, image.data, sizeof(uint8_t) * image.cols * image.rows * 3, cudaMemcpyHostToDevice);
  cudaMemset(output_device,padding,sizeof(uint8_t) * output.cols * output.rows * 3);

  inverse_matrix convert_matrix;
  convert_matrix.compute(image.size(), result_size);

  dim3 thread_size(32, 32);
  dim3 block_size((result_size.width + 31) / 32, (result_size.height + 31) / 32);

  //cols图像宽度，rows图像长度
  affine_bilinear<<<block_size, thread_size, 0, nullptr>>>(input_device, image.cols, image.rows, output_device, result_size.width, result_size.height, padding, convert_matrix);
  err = cudaPeekAtLastError();
  if (err != cudaSuccess) return err;

  err = cudaDeviceSynchronize();
  if (err != cudaSuccess)  return err;

  cudaMemcpy(output.data, output_device, sizeof(uint8_t) * result_size.width * result_size.height* 3, cudaMemcpyDeviceToHost);

  cudaFree(input_device);
  cudaFree(output_device);
  cv::imwrite("result.jpg", output);
  return 0;
}