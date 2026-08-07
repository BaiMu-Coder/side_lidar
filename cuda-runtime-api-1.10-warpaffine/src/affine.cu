// 引入 CUDA Runtime API 以及 __device__、__global__、dim3 等 CUDA 关键字和类型。
#include <cuda_runtime.h>

// 返回 a、b 中较小的值，用于选择不会裁掉原图的等比例缩放系数。
#define min(a, b) ((a) < (b) ? (a) : (b))
// 每个线程块的预设线程数；当前实现使用二维线程块，因此这个宏没有被实际使用。
#define num_threads 512

// 给 unsigned char 起一个更明确的别名：一个 uint8_t 恰好保存一个 0～255 的通道值。
typedef unsigned char uint8_t;

// 简单的二维尺寸结构体，用来避免依赖 OpenCV 的 cv::Size。
struct Size{
    // 图像宽度和高度默认都是 0。
    int width = 0, height = 0;

    Size() = default;
    // 带宽、高参数的构造函数。
    Size(int w, int h):width(w), height(h){}
};

// 计算仿射变换矩阵
// 计算的矩阵是居中缩放
struct AffineMatrix{
    /* 
    建议先阅读代码，若有疑问，可点击抖音短视频进行辅助讲解(建议1.5倍速观看)
        - https://v.douyin.com/Nhr5UdL/
     */


    // 输入图像坐标到目标图像坐标（image to destination）的 2×3 仿射矩阵。   第三行永远是 0  0  1
    float i2d[6];

    // 目标图像坐标到输入图像坐标（destination to image）的 2×3 逆矩阵。
    float d2i[6];


    // 这里其实是求解逆矩阵，由于这个3x3矩阵的第三行是确定的0, 0, 1，因此可以简写如下
    void invertAffineTransform(float imat[6], float omat[6]){
        // 取出输入矩阵第一行：[i00, i01, i02]。
        float i00 = imat[0];  float i01 = imat[1];  float i02 = imat[2];
        // 取出输入矩阵第二行：[i10, i11, i12]。
        float i10 = imat[3];  float i11 = imat[4];  float i12 = imat[5];

        // 计算行列式
        // 左上角 2×2 线性变换部分的行列式决定了矩阵是否可逆。
        float D = i00 * i11 - i01 * i10;
        // 后续公式需要除以行列式，所以先求其倒数；不可逆时用 0 避免除零。
        D = D != 0 ? 1.0 / D : 0;

        // 计算剩余的伴随矩阵除以行列式      二阶的伴随：主对调 副变号
        // 逆矩阵线性部分第 1 行第 1 列。
        float A11 = i11 * D;
        // 逆矩阵线性部分第 2 行第 2 列。
        float A22 = i00 * D;
        // 逆矩阵线性部分第 1 行第 2 列。
        float A12 = -i01 * D;
        // 逆矩阵线性部分第 2 行第 1 列。
        float A21 = -i10 * D;
        // 根据“逆线性矩阵 × 原平移向量”的相反数计算逆变换的 x 平移量。
        float b1 = -A11 * i02 - A12 * i12;
        // 以相同方式计算逆变换的 y 平移量。
        float b2 = -A21 * i02 - A22 * i12;
        // 写入输出逆矩阵的第一行 [A11, A12, b1]。
        omat[0] = A11;  omat[1] = A12;  omat[2] = b1;
        // 写入输出逆矩阵的第二行 [A21, A22, b2]。
        omat[3] = A21;  omat[4] = A22;  omat[5] = b2;
    }

    // 根据 输入尺寸 和 输出尺寸 计算 居中等比例缩放矩阵 及其逆矩阵。
    void compute(const Size& from, const Size& to){
        // 计算仅从宽度角度看，需要把输入图像缩放多少倍。
        float scale_x = to.width / (float)from.width;
        // 计算仅从高度角度看，需要把输入图像缩放多少倍。
        float scale_y = to.height / (float)from.height;

        // 取最小，即根据宽高比，算出最小的比例，如果取最大，则势必有一部分超出图像范围而被裁剪掉，这不是我们要的
        // 取较小比例可确保整张原图都落在目标画布内，剩余区域稍后用 fill_value 填充。
        float scale = min(scale_x, scale_y);

        /**
        这里的仿射变换矩阵实质上是2x3的矩阵，具体实现是
        scale, 0, -scale * from.width * 0.5 + to.width * 0.5
        0, scale, -scale * from.height * 0.5 + to.height * 0.5
        
        这里可以想象成，是经历过缩放、平移、平移三次变换后的组合，M = TPS
        例如第一个S矩阵，定义为把输入图像，等比缩放scale倍：
        S = [
        scale,     0,      0
        0,     scale,      0
        0,         0,      1
        ]
        
        P矩阵定义为第一次平移变换矩阵，将图像的原点，从左上角，移动到缩放(scale)后图像的中心上
        P = [
        1,        0,      -scale * from.width * 0.5
        0,        1,      -scale * from.height * 0.5
        0,        0,                1
        ]

        T矩阵定义为第二次平移变换矩阵，将图像从原点移动到目标（to）图的中心上
        T = [
        1,        0,      to.width * 0.5,
        0,        1,      to.height * 0.5,
        0,        0,            1
        ]

        通过将3个矩阵顺序乘起来，即可得到下面的表达式：
        M = [
        scale,    0,     -scale * from.width * 0.5 + to.width * 0.5
        0,     scale,    -scale * from.height * 0.5 + to.height * 0.5
        0,        0,                     1
        ]
        去掉第三行就得到opencv需要的输入2x3矩阵
        **/

        /* 
            + scale * 0.5 - 0.5 的主要原因是使得中心更加对齐，下采样不明显，但是上采样时就比较明显
            下采样：大图->小图
            上采样：小图->大图
            参考：https://www.iteye.com/blog/handspeaker-1545126
        */
        // 第一行表示 x_dst=scale*x_src+x方向平移量；i2d[1]=0 表示 x 不受 y 影响。
        i2d[0] = scale;  i2d[1] = 0;  i2d[2] =
            // 先把缩放后原图的中心移到原点，再移到目标中心，并做半像素中心对齐。
            -scale * from.width * 0.5 + to.width * 0.5 + scale * 0.5 - 0.5;

        // 第二行表示 y_dst=scale*y_src+y方向平移量；i2d[3]=0 表示 y 不受 x 影响。
        i2d[3] = 0;  i2d[4] = scale;  i2d[5] =
            // y 方向采用与 x 方向相同的居中和半像素对齐计算。
            -scale * from.height * 0.5 + to.height * 0.5 + scale * 0.5 - 0.5;

        // 求出目标到原图的逆矩阵；核函数会用它反查每个目标像素来自原图哪里。
        invertAffineTransform(i2d, d2i);
    }
};



// 只能在 GPU 上调用的辅助函数：使用 2×3 矩阵把坐标 (x,y) 投影到新坐标。
__device__ void affine_project(float* matrix, int x, int y, float* proj_x, float* proj_y){

    // matrix
    // m0, m1, m2
    // m3, m4, m5
    // 矩阵第一行与齐次坐标 [x,y,1] 相乘，得到投影后的 x。
    *proj_x = matrix[0] * x + matrix[1] * y + matrix[2];
    // 矩阵第二行与齐次坐标 [x,y,1] 相乘，得到投影后的 y。
    *proj_y = matrix[3] * x + matrix[4] * y + matrix[5];
}

// CUDA 核函数：每个 GPU 线程负责计算目标图像中的一个像素。
__global__ void warp_affine_bilinear_kernel(
    // 输入图像地址、每行字节数、宽度和高度。
    uint8_t* src, int src_line_size, int src_width, int src_height,
    // 输出图像地址、每行字节数、宽度和高度。
    uint8_t* dst, int dst_line_size, int dst_width, int dst_height,
    // 越界填充值，以及包含正向/逆向变换参数的矩阵对象。
    uint8_t fill_value, AffineMatrix matrix
){
   
    // 当前线程负责的目标像素 x 坐标 = 块编号×块宽度 + 线程在块内的 x 编号。
    int dx = blockDim.x * blockIdx.x + threadIdx.x;
    // 以相同方式计算当前线程负责的目标像素 y 坐标。
    int dy = blockDim.y * blockIdx.y + threadIdx.y;
    // 网格尺寸向上取整，边缘可能有多余线程；提前退出可防止越界写内存。
    if (dx >= dst_width || dy >= dst_height) return;

    // 先把输出三个通道设为填充值；若坐标完全越界，就直接保留这些值。
    float c0 = fill_value, c1 = fill_value, c2 = fill_value;
    // 用浮点数保存目标像素反投影到原图后的连续坐标。
    float src_x = 0; float src_y = 0;
    // 用 d2i 逆矩阵将目标坐标 (dx,dy) 映射回输入图像坐标。
    affine_project(matrix.d2i, dx, dy, &src_x, &src_y);

    
    // 若连续坐标离原图太远，周围四个采样点全部无效，三个通道继续使用 fill_value。
    if(src_x < -1 || src_x >= src_width || src_y < -1 || src_y >= src_height){
        // out of range
        // src_x < -1时，其高位high_x < 0，超出范围
        // src_x >= -1时，其高位high_x >= 0，存在取值
    }else{
        // 取 src_y 向下舍入的整数，得到上方一行的 y 坐标。
        int y_low = floorf(src_y);
        // 取 src_x 向下舍入的整数，得到左侧一列的 x 坐标。
        int x_low = floorf(src_x);
        // 下方一行与上方一行相邻。
        int y_high = y_low + 1;
        // 右侧一列与左侧一列相邻。
        int x_high = x_low + 1;

        // 边界外的邻居像素统一指向这个三通道填充值。
        uint8_t const_values[] = {fill_value, fill_value, fill_value};
        // ly 是采样点到上方 y_low 的距离，取值通常在 [0,1) 内。
        float ly = src_y - y_low;
        // lx 是采样点到左侧 x_low 的距离。
        float lx = src_x - x_low;
        // hy 是上方两个像素在 y 方向上的权重，等于 1-ly。
        float hy = 1 - ly;
        // hx 是左侧两个像素在 x 方向上的权重，等于 1-lx。
        float hx = 1 - lx;
        // 依次计算左上、右上、左下、右下四个邻居的权重，四者之和为 1。     //离得越近，权重越大!!!
        float w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
        // v1 默认指向填充值；坐标有效时再改为左上邻居的真实地址。
        uint8_t* v1 = const_values;
        // v2 对应右上邻居。
        uint8_t* v2 = const_values;
        // v3 对应左下邻居。
        uint8_t* v3 = const_values;
        // v4 对应右下邻居。
        uint8_t* v4 = const_values;


        // 只有上方这一行没有越过图像上边界时，才可以读取该行像素。
        if(y_low >= 0){
            // 左侧列有效时，计算左上邻居地址；乘 3 是因为每个像素有三个通道。
            if (x_low >= 0)
                v1 = src + y_low * src_line_size + x_low * 3;

            // 右侧列没有越过图像右边界时，计算右上邻居的地址。
            if (x_high < src_width)
                v2 = src + y_low * src_line_size + x_high * 3;
        }
        
        // 只有下方这一行没有越过图像下边界时，才可以读取该行像素。
        if(y_high < src_height){
            // 左侧列有效时，计算左下邻居的地址。
            if (x_low >= 0)
                v3 = src + y_high * src_line_size + x_low * 3;

            // 右侧列有效时，计算右下邻居的地址。
            if (x_high < src_width)
                v4 = src + y_high * src_line_size + x_high * 3;
        }
        
        // 对第 0 个通道的四个邻居加权求和；加 0.5 后向下取整等价于四舍五入。
        c0 = floorf(w1 * v1[0] + w2 * v2[0] + w3 * v3[0] + w4 * v4[0] + 0.5f);
        // 对第 1 个通道执行相同的双线性插值。
        c1 = floorf(w1 * v1[1] + w2 * v2[1] + w3 * v3[1] + w4 * v4[1] + 0.5f);
        // 对第 2 个通道执行相同的双线性插值。
        c2 = floorf(w1 * v1[2] + w2 * v2[2] + w3 * v3[2] + w4 * v4[2] + 0.5f);
    }

    // 根据目标行跨度和像素坐标，定位当前目标像素第 0 个通道的地址。
    uint8_t* pdst = dst + dy * dst_line_size + dx * 3;
    // 把插值得到的三个通道值写入目标像素；float 会隐式转换为 uint8_t。
    //当前色块是：BGR
    pdst[0] = c0; pdst[1] = c1; pdst[2] = c2;
}



void warp_affine_bilinear(  //双线性插值来做的
    /* 
    建议先阅读代码，若有疑问，可点击抖音短视频进行辅助讲解(建议1.5倍速观看)
        - https://v.douyin.com/Nhre7fV/
     */
    // 输入图像的 GPU 地址、每行字节数、宽度和高度。
    uint8_t* src, int src_line_size, int src_width, int src_height,
    // 输出图像的 GPU 地址、每行字节数、宽度和高度。
    uint8_t* dst, int dst_line_size, int dst_width, int dst_height,
    // 原图覆盖不到的目标区域使用的填充值。
    uint8_t fill_value
){
    // 每个线程块包含 32×32=1024 个线程，达到常见 CUDA 设备的单块线程数上限。
    dim3 block_size(32, 32);
    // 两个维度都向上取整，确保目标图像边缘的像素也有线程负责处理。
    dim3 grid_size((dst_width + 31) / 32, (dst_height + 31) / 32);
    // 在 CPU 栈上创建用于保存仿射矩阵的对象。
    AffineMatrix affine;
    // 根据输入、输出尺寸计算居中缩放的正向矩阵 i2d 和逆向矩阵 d2i。
    affine.compute(Size(src_width, src_height), Size(dst_width, dst_height));

    // 启动核函数；0 表示不使用动态共享内存，nullptr 表示使用默认 CUDA 流。
    warp_affine_bilinear_kernel<<<grid_size, block_size, 0, nullptr>>>(
        // 传入输入图像信息。
        src, src_line_size, src_width, src_height,
        // 传入输出图像信息。
        dst, dst_line_size, dst_width, dst_height,
        // 传入填充值及仿射矩阵；matrix 会按值复制给核函数。
        fill_value, affine
    );
}