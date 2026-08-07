#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>

__global__ void sum_kernel(float* array, int n, float* output){
   
    int position = blockIdx.x * blockDim.x + threadIdx.x;   //这个值能覆盖  0~所有线程数-1，这是当前线程在整个 grid 中的全局一维编号

    //blockIdx.x   当前块，在grid里的编号
    //blockDim.x   每个块 在x方向上   有多少个线程
    //threadIdx.x  当前线程是本 block 内的第几个线程，从 0 开始。


    // 使用 extern声明外部的动态大小共享内存，由启动核函数的第三个参数指定
    extern __shared__ float cache[]; // 这个cache 的大小为 block_size * sizeof(float)
    int block_size = blockDim.x;   
    int lane       = threadIdx.x;
    float value    = 0;

    if(position < n)
        value = array[position];

    for(int i = block_size / 2; i > 0; i /= 2){ // 如何理解reduce sum 参考图片：figure/1.reduce_sum.jpg
        cache[lane] = value;
        __syncthreads();  // 当前 block 内的所有线程，在这里集合，等所有线程都执行到这里后，再一起继续。
        if(lane < i) value += cache[lane + i];
        __syncthreads();  
    }

    if(lane == 0){
        printf("block %d value = %f\n", blockIdx.x, value);
        atomicAdd(output, value); // 由于可能动用了多个block，所以汇总结果的时候需要用atomicAdd。（注意这里的value仅仅是一个block的threads reduce sum 后的结果）
        //原子的执行 output+=value  , 这个函数还会返回旧值，   自旋锁的使用接口
    }
}


// 这个函数的作用是：根据数据量 n，自动计算启动多少个 block、每个 block 多少线程，以及每个 block 需要多少动态共享内存，然后启动求和 kernel。
void launch_reduce_sum(float* array, int n, float* output){

    const int nthreads = 512;   //线程数
    int block_size = n < nthreads ? n : nthreads;   //最多计算512个数
    int grid_size = (n + block_size - 1) / block_size;

    // 这里要求 block_size 必须是2的幂次     //因为求和的时候，是二倍二倍缩着来的
    float block_sqrt = log2(block_size);   //log2(x) 就是计算：2的多少次方等于 x。

    printf("old block_size = %d, block_sqrt = %.2f\n", block_size, block_sqrt);

    block_sqrt = ceil(block_sqrt); //向上取整
    block_size = pow(2, block_sqrt);

    printf("block_size = %d, grid_size = %d\n", block_size, grid_size);
    sum_kernel<<<grid_size, block_size, block_size * sizeof(float), nullptr>>>( // 这里 
        array, n, output
    ); // 这里要开辟 block_size * sizeof(float) 这么大的共享内存，
}