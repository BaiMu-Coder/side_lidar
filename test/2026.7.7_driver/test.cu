// #include<cuda.h>
// #include<iostream>
// #include<cstdio>
// #include<string>

// using namespace std;

// #define checkDriver(op) \
// do{                     \
//     auto code = (op) ;  if(code != CUresult::CUDA_SUCCESS) {  \
//                         const char* err_name, *err_message;   \
//                          cuGetErrorName(code,&err_name);      \
//                          cuGetErrorString(code,&err_message); \
//                          printf("%s:%d  %s failed. \n  code = %s, message = %s\n", __FILE__, __LINE__, #op, err_name, err_message);   \
//                          return -1 ; \
//                         }            \
// }while(0)


// int main()
// {
//     checkDriver(cuInit(0));

//     //为设备创建上下文
//     CUcontext ctxa,ctxb;
//     CUdevice device = 0 ;
//     checkDriver( cuCtxCreate(&ctxa,CU_CTX_SCHED_AUTO,device) );    //在指定的GPU设备上创建一个CUDA Context，并把它绑定在当前cpu线程
//     checkDriver( cuCtxCreate(&ctxb,CU_CTX_SCHED_AUTO,device) );    //flag 控制 CPU 线程在等待 GPU 完成任务时，自己应该怎么等 。    创建的context直接压栈（当前线程的上下文栈）
//     printf("ctxA = %p\n", ctxa);
//     printf("ctxB = %p\n", ctxb);

//     //获取当前上下文的信息
//     CUcontext cur_context=nullptr;
//     checkDriver( cuCtxGetCurrent(&cur_context) );
//     printf("current_context:%p\n",cur_context);


//     //弹出当前context
//     CUcontext pcontext=nullptr;
//     checkDriver( cuCtxPopCurrent(&pcontext) );
//     checkDriver( cuCtxGetCurrent(&cur_context) );
//     printf("after poping, popped_ctx = %p\n", pcontext);       // 弹出的是ctxb
//     printf("after poping, current_context = %p\n", cur_context); // current_context是ctxa



//     //可以使用上下文堆栈对设备管理多个上下文
//     //压入当前context
//     checkDriver( cuCtxPushCurrent(ctxa) );
//     checkDriver( cuCtxGetCurrent(&cur_context) );
//      printf("current_context:%p\n",cur_context);

    

//     //弹出当前context
//     // CUcontext pcontext=nullptr;
//     checkDriver( cuCtxPopCurrent(&pcontext) );
//     checkDriver( cuCtxGetCurrent(&cur_context) );
//     printf("after poping, popped_ctx = %p\n", pcontext);       // 弹出的是ctxA
//     printf("after poping, current_context = %p\n", cur_context); // current_context是ctxB
    


//     checkDriver(cuCtxDestroy(ctxa));
//     checkDriver(cuCtxDestroy(ctxb));



//     int driver_version;
//     checkDriver(cuDriverGetVersion(&driver_version));
//     cout<<driver_version<<endl;

//     char device_name[200];
//     checkDriver(cuDeviceGetName(device_name,sizeof(device_name),device));
//     cout<<device_name<<endl;


//     cout<<endl<<endl;
    
//     checkDriver( cuDevicePrimaryCtxRetain(&ctxa,device) );   //拿到某个 GPU 设备的 primary context，并把它的引用计数 +1。 (没有就自己创建，初始化它)
//     printf("ctxA = %p\n", ctxa);
//     checkDriver( cuCtxGetCurrent(&cur_context) );
//     printf("current_context:%p\n",cur_context);
//     checkDriver(cuDevicePrimaryCtxRelease(device));

//     return 0;
// }





#include<iostream>
#include<string>
#include<cuda.h>
#include<string>


#define checkDriver(op) \
do{                     \
    auto code = (op) ;  if(code != CUresult::CUDA_SUCCESS) {  \
                        const char* err_name, *err_message;   \
                         cuGetErrorName(code,&err_name);      \
                         cuGetErrorString(code,&err_message); \
                         printf("%s:%d  %s failed. \n  code = %s, message = %s\n", __FILE__, __LINE__, #op, err_name, err_message);   \
                         return -1 ; \
                        }            \
}while(0)

using namespace std;

int main()
{
    checkDriver(cuInit(0));

    CUcontext context;
    CUdevice device=0;
    checkDriver( cuCtxCreate(&context,CU_CTX_SCHED_AUTO,device) ) ; 
    printf("context=%p\n",context);

    //申请 GPU 的 global memory（全局内存，通常就是显存 VRAM）
    // 是 GPU 虚拟地址，背后通常映射到显卡上的物理 VRAM。CUDA 驱动替你完成虚拟地址分配、物理显存分配和映射。
    CUdeviceptr global_memory = 0;   //CUdeviceptr = unsigned long long
    checkDriver(cuMemAlloc(&global_memory,100));
    printf("global_memory=%p\n",global_memory);


    //申请一个 页锁定内存
    float* host_page_locked_memory = nullptr;
    checkDriver( cuMemAllocHost((void**)&host_page_locked_memory , 100) ) ;
     printf("host_page_locked_memmory=%p\n",host_page_locked_memory);

    //这个主机内存本来就是cpu上的
    host_page_locked_memory[0] = 123;
    printf("host_page_locked_memory[0] = %f\n", host_page_locked_memory[0]);


    //错误的，cpu没法直接访问 gpu的内存 .   要通过拷贝接口来访问
    // *(unsigned long long*)global_memory = 123;
    // printf("global_memory[0] = %lld\n", *(unsigned long long*)global_memory);
    string x = "cpu read gpu memory";
    checkDriver(cuMemcpyHtoD(global_memory, x.data(), x.size()));   
    //                        gpu目标地址  ，  cpu源地址  ， 大小

    char y[30]={'0'};
    checkDriver(cuMemcpyDtoH(y,global_memory,x.size()) );

    cout<<"y---->"<<y<<endl;



    //GPU直接修改一块页锁定主机内存
    float value=555;
    checkDriver( cuMemsetD32( (CUdeviceptr)host_page_locked_memory  , *(int*)&value , 1 ) );
     printf("host_page_locked_memmory[0]=%f\n",host_page_locked_memory[0]);


     checkDriver(cuMemFreeHost(host_page_locked_memory));
     checkDriver(cuMemFree(global_memory));
     return 0;
}









