// #include<cuda_runtime.h>

// #include<cuda.h>

// #include<iostream>

// using namespace std;
// int main()
// {
//     int device_count=0;
//     cudaError_t err = cudaSuccess;
//     err=cudaGetDeviceCount(&device_count);
//     if(err) {
//         cout<<err<<endl;
//         return err;
//     }
//     cout<<device_count<<endl;

//     CUdevice device;
//     // cuInit(0);
//     CUresult y;
//     y=cuDeviceGet(&device,0);
//     if(y) {
//         cout<<y<<endl;
//         return y;
//     }

//     err=cudaSetDevice(device);    //Runtime 初始化 GPU 0 的 Primary Context  并绑定到当前 CPU 线程
//      if(err) {
//         cout<<err<<endl;
//         return err;
//     }

//     CUcontext context;
//     y=cuCtxGetCurrent(&context);  
//       if(y) {
//         cout<<y<<endl;
//         return y;
//     }
//     cout<<context<<endl;

   
//       float* global_memory;
//       err=cudaMalloc(&global_memory,100); 
//         if(err) {
//         cout<<err<<endl;
//         return err;
//     }
//     cout<<"global_memory:"<<global_memory<<endl;


//      float* memory_host = new float[100];
//      memory_host[2] = 520.25;
//      memory_host[1] = 50.25;
//      memory_host[0] = 20.25;

//      err=cudaMemcpy(global_memory,memory_host,sizeof(float)*3,cudaMemcpyHostToDevice);
//   if(err) {
//         cout<<err<<endl;
//         return err;
//     }

//     float* memory_page_locked = nullptr;
//     (cudaMallocHost(&memory_page_locked, 100 * sizeof(float))); // 返回的地址是被开辟的pin memory的地址，存放在memory_page_locked
//     (cudaMemcpy(memory_page_locked, global_memory, sizeof(float) * 3, cudaMemcpyDeviceToHost)); // 

//     printf("%f\n", memory_page_locked[2]);
//     printf("%f\n", memory_page_locked[1]);
//     printf("%f\n", memory_page_locked[0]);
//     (cudaFreeHost(memory_page_locked));
//     delete [] memory_host;
//     (cudaFree(global_memory)); 

//     return 0;
// }













// stream   GPU的一个任务队列 ， 同一个stream内，任务按提交顺序执行
//

#include<cuda.h>
#include<cuda_runtime.h>
#include<iostream>
#include<cstring>

using namespace std;
int main()
{
    CUdevice device;
    CUresult result;
    cudaError_t err;
    cuInit(0);
    result=cuDeviceGet(&device,0);   //CUDA Driver api 使用之前要cuInit
    if(result){
        cout<<device<<endl;
        cout<<result<<endl;
        return result;
    }

    err=cudaSetDevice(device);
    if(err){
        cout<<err<<endl;
        return err;
    }

    //创建一个stream
    cudaStream_t stream;
    err=cudaStreamCreate(&stream);
    if(err){
        cout<<err<<endl;
        return err;
    }

    
    //gpu申请一个 global memory
    float* global_memory;
    err=cudaMalloc(&global_memory,100);
     if(err){
        cout<<err<<endl;
        return err;
    }

    //cpu 申请一个  pageable memory
    float* memory_host = (float*)malloc(100);
    memset(memory_host,0,100);
    memory_host[2]=123.456;
    memory_host[1]=123.456;
    memory_host[0]=123.456;
    
    cudaMemcpyAsync(global_memory,memory_host,100,cudaMemcpyHostToDevice,stream);

 
    //cpu 申请一个  页锁定内存
    float* memory_page_locked=nullptr;
    cudaMallocHost(&memory_page_locked,100);
    cudaMemcpyAsync(memory_page_locked,global_memory,100,cudaMemcpyDeviceToHost,stream);


     cout<<memory_page_locked[2]<<endl;

    //等待同步
    cudaStreamSynchronize(stream);

     cout<<memory_page_locked[2]<<endl;

    

    free(memory_host);
    cudaFree(global_memory);
    cudaFreeHost(memory_host);
    cudaStreamDestroy(stream);
 return 0;
}