#include<iostream>
#include<cuda_runtime.h>
#include<opencv2/opencv.hpp>


using namespace std;
using namespace cv;


__global__ void matrix1(const float*a , float*b, float*c , int m , int n , int k)
{
    int x=blockDim.x * blockIdx.x + threadIdx.x;  //多少行
    int y=blockDim.y * blockIdx.y + threadIdx.y;  //多少列
    if(x>=m || y>=k) return ;
    
    c[x*k+y]=0.0f;
    for(int i=0;i<n;++i)
    c[x*k+y]+=a[x*n+i]*b[i*k+y];
    // printf("%d    %d     %f\n",x,y,c[x*k+y]);
}

void function1(const float*a , float*b, float*c , int m , int n , int k , cudaStream_t stream)
{
    dim3 block(32,32,1);
    dim3 grid((m+block.x-1)/block.x,(k+block.y-1)/block.y,1);
    matrix1<<<grid,block,0,stream>>>(a,b,c,m,n,k);
     int err = cudaPeekAtLastError();
  if (err != cudaSuccess) cout<<"kernel function error\n"<<endl;
}


template<const int N=32>
__global__ void matrix2(const float*a , float*b, float*c , int m , int n , int k)
{
int index_x=blockDim.x * blockIdx.x + threadIdx.x ;  //多少行
int index_y=blockDim.y * blockIdx.y + threadIdx.y;   //多少列
if(index_x>=m || index_y>=k) return ;

const int x=threadIdx.x; 
const int y=threadIdx.y;
__shared__ float arr[N][N];
__shared__ float brr[N][N];

float cc=0;
for(int i=0; i< (n+N-1)/N; ++i)
{
  if(i*N+y<n)
  arr[x][y]=a[n*index_x+i*N+y];
  else
  arr[x][y]=0;

  if((i*N+x)<n)
  brr[x][y]=b[(i*N+x)*k+index_y];
  else
  brr[x][y]=0;

  __syncthreads();  //同步同一个block的线程走到同一个地方
  for(int j=0;j<N;++j)
  cc+=(arr[x][j]*brr[j][y]);
}
c[index_x*k+index_y]=cc;
//  printf("%d    %d     %f\n",index_x,index_y,cc);
}

template<int SIZE=32>
void function2(const float*a , float*b, float*c , int m , int n , int k , cudaStream_t stream)
{
  
 const int size= (SIZE>32? 32: SIZE);
 dim3 block(SIZE,SIZE,1);
 dim3 grid((m+block.x-1)/block.x,(k+block.y-1)/block.y,1);
  matrix2<(SIZE>32? 32: SIZE)><<<grid,block,0,stream>>>(a,b,c,m,n,k);
}


int main()
{

    cv::Mat a,b,c;
    int m=5000,n=8000,k=10000;
    // int m=4,n=4,k=5;

    a.create(m,n,CV_32F);
    b.create(n,k,CV_32F);
    c.create(m,k,CV_32F);
    cv::randn(a,0,1);
    cv::randn(b,0,1);

    long long abytes=m*n*sizeof(float);
    long long bbytes=n*k*sizeof(float);
    long long cbytes=m*k*sizeof(float);
    cudaError_t err;
    err=cudaHostRegister(a.data,abytes,cudaHostRegisterDefault);
    err=cudaHostRegister(b.data,bbytes,cudaHostRegisterDefault);
    err=cudaHostRegister(c.data,cbytes,cudaHostRegisterDefault);
    if(err) return err;

    float* da,*db,*dc;
    err=cudaMalloc(&da,abytes);
    err=cudaMalloc(&db,bbytes);
    err=cudaMalloc(&dc,cbytes);
    if(err) return err;

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    err=cudaMemcpyAsync(da,a.data,abytes,cudaMemcpyHostToDevice,stream);
    err=cudaMemcpyAsync(db,b.data,bbytes,cudaMemcpyHostToDevice,stream);
    if(err) return err;


    cudaEvent_t event1,event2;
    err=cudaEventCreate(&event1);
    err=cudaEventCreate(&event2);
    if(err) return err;

    cudaEventRecord(event1);
    for(int i=0;i<2;++i)  //预热
    function1(da,db,dc,m,n,k,stream);
    cudaEventRecord(event2);
    

     cudaEventRecord(event1);
     function1(da,db,dc,m,n,k,stream);
     cudaEventRecord(event2);


     cudaEvent_t event3,event4;
    err=cudaEventCreate(&event3);
    err=cudaEventCreate(&event4);
    if(err) return err;



    cudaEventRecord(event3);
     function2(da,db,dc,m,n,k,stream);
     cudaEventRecord(event4);

    err=cudaDeviceSynchronize();
    if(err) return err;
    float ms=0.0f;
    cudaEventElapsedTime(&ms,event1,event2);
    cout<<ms<<endl;

    ms=0.0f;
    cudaEventElapsedTime(&ms,event3,event4);
    cout<<ms<<endl;
  



    //释放内存
    err=cudaFree(da);
    err=cudaFree(db);
    err=cudaFree(dc);
    if(err) return err;
    

    //解锁页锁定内存
    err=cudaHostUnregister(a.data);
    err=cudaHostUnregister(b.data);
    err=cudaHostUnregister(c.data);
    if(err) return err;

    //销毁事件
    err=cudaEventDestroy(event1);
    err=cudaEventDestroy(event2);
    if(err) return err;
    return 0;
}