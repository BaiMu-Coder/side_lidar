// #include<iostream>
// #include<cuda.h>
// #include<cuda_runtime.h>


// using namespace std;




// __global__ void gpu_printf(const float* pdata)
// {
//  int x= threadIdx.x + blockIdx.x * blockDim.x;
//    //   第几个线程       第几个块      一个块里面有几个线程
// //   cout<<x<<"     "<<pdata[x]<<endl;
//   printf("x:%d,pdata[%d]=%f\n",x,x,pdata[x]);
// }


// int main()
// {
//    float* global_memory=nullptr;
//    float* arr=(float*)malloc(sizeof(float)*100);
//    if(arr==nullptr)  return -1;
//    for(int i=0;i<100;++i) arr[i]=i;

//    cudaError_t err = cudaMalloc(&global_memory,sizeof(float)*100);
//    if(err) return err;

//    err=cudaMemcpy(global_memory,arr,sizeof(float)*100,cudaMemcpyHostToDevice);
//    if(err) return err;
  

//         //  <<<gridDim, blockDim, bytes_of_shared_memory, stream>>>
//    gpu_printf<<<5,5,0,nullptr>>>(global_memory);



//    cudaDeviceSynchronize();
//    free(arr);
//    cudaFree(global_memory);

//    return 0;
// }









// layout 是设置核函数执行的线程数   要明白最大值、block最大线程数、warpsize取值
#include<iostream>
#include<cuda.h>
#include<cuda_runtime.h>


using namespace std;


__global__ void demo_kernel()
{
    //   if(blockIdx.x == 0 && threadIdx.x == 0)
        printf("Run kernel. blockIdx = %d,%d,%d  threadIdx = %d,%d,%d\n",
            blockIdx.x, blockIdx.y, blockIdx.z,
            threadIdx.x, threadIdx.y, threadIdx.z
        );
}



int main()
{

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    // 通过查询maxGridSize和maxThreadsDim参数，得知能够设计的gridDims、blockDims的最大值
    // warpSize则是线程束的线程数量
    // maxThreadsPerBlock则是一个block中能够容纳的最大线程数，也就是说blockDims[0] * blockDims[1] * blockDims[2] <= maxThreadsPerBlock

// 这解决了两个问题：
//      可以启动远多于 1024 个线程；
//      GPU 可以把不同 block 分配到不同的 SM 上并行执行。

    printf("prop.maxGridSize = %d, %d, %d\n", prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
    printf("prop.maxThreadsDim = %d, %d, %d\n", prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
    printf("prop.warpSize = %d\n", prop.warpSize);
    printf("prop.maxThreadsPerBlock = %d\n", prop.maxThreadsPerBlock);

      dim3 x={1,2,3};   //表示整个网格有多少个block      三个数乘起来来算多少个块
      dim3 y={1024,1,1};   //每个block有多少个线程         三个数乘起来来算多少个线程
      cout<<endl<<endl;
      demo_kernel<<<x,y,0,nullptr>>>();

      cudaDeviceSynchronize();
     return 0;
}