// #include<iostream>

// __global__ void hello_gpu()
// {
//     printf("hello world form the GPU\n");
// }


// int main()
// {
//     hello_gpu<<<1,1>>>();
//     cudaDeviceSynchronize();
//     return 0;
// }



#include <cstdio>
#include <cuda_runtime.h>

#define CHECK_CUDA(call)                                      \
    do {                                                      \
        cudaError_t err = call;                               \
        if (err != cudaSuccess) {                             \
            printf("CUDA error at %s:%d: %s\n",               \
                   __FILE__, __LINE__, cudaGetErrorString(err)); \
            return 1;                                         \
        }                                                     \
    } while (0)

__global__ void hello_gpu()
{
    printf("hello world from the GPU\n");
}

int main()
{
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));

    printf("device_count = %d\n", device_count);

    CHECK_CUDA(cudaSetDevice(0));

    hello_gpu<<<1, 1>>>();

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    return 0;
}