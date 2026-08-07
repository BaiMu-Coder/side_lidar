
// // CUDA运行时头文件
// #include <cuda_runtime.h>

// #include <chrono>
// #include <stdio.h>
// #include <string.h>

// using namespace std;

// #define checkRuntime(op)  __check_cuda_runtime((op), #op, __FILE__, __LINE__)

// bool __check_cuda_runtime(cudaError_t code, const char* op, const char* file, int line){
//     if(code != cudaSuccess){    
//         const char* err_name = cudaGetErrorName(code);    
//         const char* err_message = cudaGetErrorString(code);  
//         printf("runtime error %s:%d  %s failed. \n  code = %s, message = %s\n", file, line, op, err_name, err_message);   
//         return false;
//     }
//     return true;
// }

// __global__ void add_vector(const float* a, const float* b, float* c, int count){

//     int index = blockDim.x * blockIdx.x + threadIdx.x;
//     if(index >= count) return;
//     c[index] = a[index] + b[index];
// }

// __global__ void mul_vector(const float* a, const float* b, float* c, int count){

//     int index = blockDim.x * blockIdx.x + threadIdx.x;
//     if(index >= count) return;
//     c[index] = a[index] * b[index];
// }

// cudaStream_t stream1, stream2;
// float *a, *b, *c1, *c2;
// const int num_element = 100000;
// const size_t bytes = sizeof(float) * num_element;
// const int blocks = 512;
// const int grids = (num_element + blocks - 1) / blocks;   //这么算 保证 每一个线程 一个 num_element  且这个数是大于任务数的
// const int ntry = 1000;

// // 多个流异步
// void async(){

//     cudaEvent_t event_start1, event_stop1;
//     cudaEvent_t event_start2, event_stop2;
//     checkRuntime(cudaEventCreate(&event_start1));
//     checkRuntime(cudaEventCreate(&event_stop1));
//     checkRuntime(cudaEventCreate(&event_start2));
//     checkRuntime(cudaEventCreate(&event_stop2));

//     auto tic = chrono::duration_cast<chrono::microseconds>(chrono::system_clock::now().time_since_epoch()).count() / 1000.0;
//     checkRuntime(cudaEventRecord(event_start1, stream1));
//     for(int i = 0; i < ntry; ++i)
//         add_vector<<<grids, blocks, 0, stream1>>>(a, b, c1, num_element);
//     checkRuntime(cudaEventRecord(event_stop1, stream1));
    
//     checkRuntime(cudaEventRecord(event_start2, stream2));
//     for(int i = 0; i < ntry; ++i)
//         add_vector<<<grids, blocks, 0, stream2>>>(a, b, c2, num_element);
//     checkRuntime(cudaEventRecord(event_stop2, stream2));

//     checkRuntime(cudaStreamSynchronize(stream1));
//     checkRuntime(cudaStreamSynchronize(stream2));
//     auto toc = chrono::duration_cast<chrono::microseconds>(chrono::system_clock::now().time_since_epoch()).count() / 1000.0;

//     float time1, time2;
//     checkRuntime(cudaEventElapsedTime(&time1, event_start1, event_stop1));
//     checkRuntime(cudaEventElapsedTime(&time2, event_start2, event_stop2));
//     printf("async: time1 = %.2f ms, time2 = %.2f ms, count = %.2f ms\n", time1, time2, toc - tic);
// }

// // 单个流串行
// void sync(){

//     cudaEvent_t event_start1, event_stop1;   //创建两个CUDA事件对象，  通常用来给GPU任务计时
//     checkRuntime(cudaEventCreate(&event_start1));
//     checkRuntime(cudaEventCreate(&event_stop1));

//     auto tic = chrono::duration_cast<chrono::microseconds>(chrono::system_clock::now().time_since_epoch()).count() / 1000.0;   //获取当前时间戳，并转换为 毫秒单位
//     // chrono::system_clock::now()   获取当前系统时间
//     // .time_since_epoch())    计算从Unix时间起点附近到当前经过的时间
//     // chrono::duration_cast<chrono::microseconds>()   这个函数，将这段时间转换为微秒
//     // .count()取出微秒数



//     checkRuntime(cudaEventRecord(event_start1, stream1));   //把 这个事件  排进 这个任务队列里面 ，   GPU运行到这个任务的时候， 事件才记录时间点

//     for(int i = 0; i < ntry; ++i)
//         add_vector<<<grids, blocks, 0, stream1>>>(a, b, c1, num_element); //非阻塞
    
//     for(int i = 0; i < ntry; ++i)
//         add_vector<<<grids, blocks, 0, stream1>>>(a, b, c2, num_element);

//     checkRuntime(cudaEventRecord(event_stop1, stream1));

//     checkRuntime(cudaStreamSynchronize(stream1));  //同步流
//     auto toc = chrono::duration_cast<chrono::microseconds>(chrono::system_clock::now().time_since_epoch()).count() / 1000.0;

//     float time1;
//     checkRuntime(cudaEventElapsedTime(&time1, event_start1, event_stop1));  //计算两个 CUDA Event 之间的时间，单位是 毫秒：
//     printf("sync: time1 = %.2f ms, count = %.2f ms\n", time1, toc - tic);
// }

// // 多个流之间并行
// void multi_stream_async(){

//     // 这个案例主要实现多个流之间互相等待，使用event控制实现
//     // 存在step1  ->  step2 \ 
//     //                      ->  step3   ->  step4
//     //               stepa / 
//     //
//     // 这个案例中，存在流程1：step1 -> step2的流程
//     //           存在流程2：stepa
//     //           存在流程3：step3 -> step4，step3要求step2与stepa作为输入
//     // 此时，可以让流程1使用stream1，流程2使用stream2，而流程3继续使用stream1，仅仅在stream1中加入等待（event的等待）

//     // step1 = add_vector
//     // step2 = mul_vector
//     // step3 = add_vector
//     // step4 = mul_vector
//     // stepa = add_vector
//     #define step1 add_vector
//     #define step2 mul_vector
//     #define step3 add_vector
//     #define step4 mul_vector
//     #define stepa add_vector

//     cudaEvent_t event_async;
//     checkRuntime(cudaEventCreate(&event_async));

//     // stream1的执行流程
//     step1<<<grids, blocks, 0, stream1>>>(a, b, c1, num_element);
//     step2<<<grids, blocks, 0, stream1>>>(a, b, c1, num_element);

//     // 等待event_async有事件
//     checkRuntime(cudaStreamWaitEvent(stream1, event_async));   //gpu等待时间完成才往下继续执行， cpu直接返回
//     step3<<<grids, blocks, 0, stream1>>>(a, b, c2, num_element);
//     step4<<<grids, blocks, 0, stream1>>>(a, b, c2, num_element);

//     // stream2的执行流程
//     stepa<<<grids, blocks, 0, stream2>>>(a, b, c2, num_element);
    
//     // 为event_async触发事件，通知cudaStreamWaitEvent函数可以继续了
//     checkRuntime(cudaEventRecord(event_async, stream2)); 

//     checkRuntime(cudaStreamSynchronize(stream1));

//     printf("multi_stream_async done.\n");
// }

// int main(){


//      //默认有一个流0

//     // 本程序实现两个核函数的并行，通过多个流实现 ，  创建两个 流=工作队列     流里面的任务，严格按照顺序执行
//     checkRuntime(cudaStreamCreate(&stream1));   //不同流之间  可能并行执行
//     checkRuntime(cudaStreamCreate(&stream2));

//     checkRuntime(cudaMalloc(&a, bytes));    //global_memory 内存申请
//     checkRuntime(cudaMalloc(&b, bytes));
//     checkRuntime(cudaMalloc(&c1, bytes));
//     checkRuntime(cudaMalloc(&c2, bytes));

//     // 演示多流之间的异步执行
//     async();

//     // 演示单个流内的同步执行
//     sync();

//     // 演示多个流之间互相等待的操作
//     multi_stream_async();
//     return 0;
// }







// #include<iostream>
// #include<cuda_runtime.h>

// using namespace std;

//     const size_t size=6*1024;
// __shared__ char static_shared_memory[size];
// __shared__ char static_shared_memory2[2];



// __global__  void  demo1()
// {
//     printf("static_shared_memory = %p\n",   static_shared_memory);   // 静态共享变量，定义几个地址随之叠加
//     printf("static_shared_memory2 = %p\n",  static_shared_memory2); 


//     extern __shared__ char dynamic_shared_memory[];
//     extern __shared__ char dynamic_shared_memory2[];

//      printf("dynamic_shared_memory = %p\n",  dynamic_shared_memory);  // 动态共享变量，无论定义多少个，地址都一样
//      printf("dynamic_shared_memory2 = %p\n", dynamic_shared_memory2); 

// }



// int main()
// {
//     cudaDeviceProp prop;
//     cudaError_t err;
//     err=cudaGetDeviceProperties(&prop,0);
//     printf("share_memory=%.2f KB\n",prop.sharedMemPerBlock / 1024.0f);
//     printf("total_global_memory=%.2f MB\n",prop.totalGlobalMem / 1024.0f  / 1024.0f);
//     cout<<prop.name<<endl;
//     if(err!=cudaSuccess) return err;

//     demo1<<<2,1,10,nullptr>>>();


//     err=cudaPeekAtLastError();
//       if(err!=cudaSuccess) return err;
//     err=cudaDeviceSynchronize();
//       if(err!=cudaSuccess) return err;

//     return 0;
// }










#include<iostream>
#include<cmath>
#include<cuda_runtime.h>

using namespace std;


__global__  void sum_kernel(int* input, int n ,int* output)
{
  int index=blockIdx.x * blockDim.x + threadIdx.x ; 
  extern __shared__ int result[];
  result[threadIdx.x]=0;
  if(index<n)  result[threadIdx.x]=input[index];
  __syncthreads();
  for(int i=blockDim.x/2 ; i>0 ; i/=2 )
  {
    if( threadIdx.x < i) result[threadIdx.x]+=result[threadIdx.x+i];
    __syncthreads();
  }
  
  if(threadIdx.x==0) atomicAdd(output,result[0]);
}


const int N=30010;
int f[N];

int main()
{
  cudaError_t err;
 for(int i=0;i<N;++i) f[i]=i;
  cout<<(0+N-1)*N/2<<endl;

  int* global_memory=nullptr;
  err=cudaMalloc(&global_memory,sizeof(int)*N);
  if(err!=cudaSuccess) return err;

  cudaMemcpy(global_memory,f,N*sizeof(int),cudaMemcpyHostToDevice);

  int* output_device,output;
  err=cudaMalloc(&output_device,sizeof(int));
  if(err!=cudaSuccess) return err;


  int thread_size=512;   //每个块里的线程数
  int block_size= (N+thread_size-1)/thread_size;
  sum_kernel<<<block_size,thread_size, sizeof(int)*thread_size ,nullptr>>>(global_memory,N,output_device);
      err=cudaPeekAtLastError();
      if(err!=cudaSuccess) return err;

    err=cudaDeviceSynchronize();
      if(err!=cudaSuccess) return err;

  cudaMemcpy(&output,output_device,sizeof(int),cudaMemcpyDeviceToHost);
  cout<<output<<endl;
  cudaFree(global_memory);
  cudaFree(output_device);

    
  return 0;
}



