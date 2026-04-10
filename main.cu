#include <iostream>
#include <cuda_runtime.h>
#include <chrono>
#include <stdexcept>  // 用于抛出异常，可选
#include <ostream>

using namespace std;

#define TILE_SIZE 32  // 每一个分块的大小
// CUDA 错误检查宏
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ \
                  << " - " << cudaGetErrorString(err) << " (" << err << ")" << std::endl; \
        /* 可以选择直接退出，或者抛异常 */ \
        exit(EXIT_FAILURE); \
        /* 或者： throw std::runtime_error(cudaGetErrorString(err)); */ \
    } \
} while (0)

// CUDA Kernel: 每一个线程负责计算 C 矩阵中的一个元素 (row, col)
__global__ void matmul_kernel(float* A, float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// 假设 TILE_SIZE 还是 32
__global__ void matmul_2_points_kernel(float* A, float* B, float* C, int N) {
    // 1. 声明共享内存（Tile 大小保持 32x32，由 32x16 个线程协作加载）
    __shared__ float tile_A[32][32];
    __shared__ float tile_B[32][32];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // 一个线程管两个行坐标
    int row0 = blockIdx.y * 32 + ty;      // 第一行索引
    int row1 = blockIdx.y * 32 + ty + 16; // 第二行索引（错开半个 Tile）
    int col  = blockIdx.x * 32 + tx;      // 列索引不变

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int t = 0; t < (N + 31) / 32; ++t) {

        // --- 3. 协作加载：虽然只有 512 个线程，但要填满 1024 个位置的 Tile ---
        // 每个线程现在需要搬运两个 A 的元素和两个 B 的元素进 Shared Memory

        // 搬运 A (针对 row0 和 row1)
        if (row0 < N && t * 32 + tx < N)
            tile_A[ty][tx] = A[row0 * N + t * 32 + tx];
        else
            tile_A[ty][tx] = 0.0f;

        if (row1 < N && t * 32 + tx < N)
            tile_A[ty + 16][tx] = A[row1 * N + t * 32 + tx];
        else
            tile_A[ty + 16][tx] = 0.0f;

        // 搬运 B (逻辑同上，每个线程负责搬两行)
        int b_row0 = t * 32 + ty;
        int b_row1 = t * 32 + ty + 16;
        if (col < N && b_row0 < N)
            tile_B[ty][tx] = B[b_row0 * N + col];
        else
            tile_B[ty][tx] = 0.0f;

        if (col < N && b_row1 < N)
            tile_B[ty + 16][tx] = B[b_row1 * N + col];
        else
            tile_B[ty + 16][tx] = 0.0f;

        __syncthreads(); // 屏障：确保 1024 个数都搬完了

        // --- 5. 寄存器复用计算 ---
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            // 关键点！这里我们只读了一次 tile_B[k][tx]
            float b_val = tile_B[k][tx];

            // 同时喂给两个 sum，节省了对 Shared Memory 的一次读取
//                计算量没变：乘法次数还是一样的。两次sum求和都会用到b_val
//                访存减少了：Shared Memory 的带宽压力减小了。
//                指令变少了：由于循环合并，一些索引计算开销被分摊了。
            sum0 += tile_A[ty][k] * b_val;
            sum1 += tile_A[ty + 16][k] * b_val;
        }

        __syncthreads(); // 屏障：确保计算完再搬下一片
    }

    // --- 写回结果 ---
    if (row0 < N && col < N) C[row0 * N + col] = sum0;
    if (row1 < N && col < N) C[row1 * N + col] = sum1;
}

__global__ void matmul_shared_kernel(float* A, float* B, float* C, int N) {
    // 1. 声明共享内存（每个 Block 专属的片上高速缓存）
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    // 2. 迭代所有“瓦片”
    for (int t = 0; t < (N + TILE_SIZE - 1) / TILE_SIZE; ++t) {

        // 3. 协作加载：让全班同学每人搬一个元素进 Shared Memory
        if (row < N && t * TILE_SIZE + threadIdx.x < N) //看做threadIdx.x在变化
            tile_A[threadIdx.y][threadIdx.x] = A[row * N + t * TILE_SIZE + threadIdx.x];
        else
            tile_A[threadIdx.y][threadIdx.x] = 0.0f;

        if (col < N && t * TILE_SIZE + threadIdx.y < N) //看做threadIdx.y在变化
            tile_B[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * N + col]; //这里其实已经解决的了Bank conflict
        else
            tile_B[threadIdx.y][threadIdx.x] = 0.0f;

        // 4. 重要！设置路障：确保所有人都搬完“瓦片”了，再开火计算
        __syncthreads();

        // 5. 在极速共享内存里进行小块矩阵乘法
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += tile_A[threadIdx.y][k] * tile_B[k][threadIdx.x];
        }

        // 6. 再次设置路障：确保大家都算完了，再去搬下一个瓦片
        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

__global__ void matmul_shared_kernel_cache_line(float* A, float* B, float* C, int N) {
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];  // 注意：这里不加 padding，先用标准

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;   // C 的行
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;   // C 的列

    float sum = 0.0f;

    int num_tiles = (N + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; ++t) {

        // 加载 A tile：coalesced（行连续）
        if (row < N && (t * TILE_SIZE + threadIdx.x) < N) {
            tile_A[threadIdx.y][threadIdx.x] = A[row * N + t * TILE_SIZE + threadIdx.x];
        } else {
            tile_A[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // 加载 B tile：coalesced + 转置存储（关键！）
        if (col < N && t * TILE_SIZE + threadIdx.y < N) {
            tile_B[threadIdx.x][threadIdx.y] = B[(t * TILE_SIZE + threadIdx.y) * N + col];   // 转置：tx 放第一维，ty 放第二维  这里会有bank conflict
        } else {
            tile_B[threadIdx.x][threadIdx.y] = 0.0f;
        }

        __syncthreads();

        // 计算：现在两个 tile 都是行访问 → 无 bank conflict
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += tile_A[threadIdx.y][k] * tile_B[threadIdx.x][k];   // 转置存储后：tile_B[tx][k] 对应 B[t*TILE_SIZE+k][col]
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}


// --- 实验 A: 存在严重 Bank Conflict 的版本 (32x32) ---
__global__ void test_bank_conflict(float* out, int N) {
    __shared__ float tile[32][32]; // 列数是 32，会导致垂直访问冲突

    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;

    // 1. 模拟写入 (横向写入，无冲突)
    tile[tid_y][tid_x] = (float)(tid_y * 32 + tid_x);
    __syncthreads();

    // 2. 模拟转置读取 (纵向读取，触发 32-way Bank Conflict!)
    // 强制进行大量循环读取，让耗时更明显
    float sum = 0.0f;
    for(int i = 0; i < 2; ++i) {
        sum += tile[tid_x][tid_y]; // 注意：这里坐标反过来了
    }

    out[blockIdx.x * 1024 + tid_y * 32 + tid_x] = sum;
}

// --- 实验 B: 消除 Bank Conflict 的版本 (32x33) ---
__global__ void test_no_bank_conflict(float* out, int N) {
    // 仅仅多加了一列 [33]，魔法就开始了
    __shared__ float tile[32][33];

    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;

    // 1. 模拟写入
    tile[tid_y][tid_x] = (float)(tid_y * 32 + tid_x);
    __syncthreads();

    // 2. 模拟转置读取 (每一行开头错开一个 Bank，32个线程落入32个不同 Bank)
    float sum = 0.0f;
    for(int i = 0; i < 2; ++i) {
        sum += tile[tid_x][tid_y];
    }

    out[blockIdx.x * 1024 + tid_y * 32 + tid_x] = sum;
}

// --- 实验 A: 标量搬运 (Scalar) ---
// 每个线程搬运一个 float
__global__ void copy_scalar(const float* __restrict__ in, float* __restrict__ out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 边界检查：防止越界
    if (idx < N) {
        // 1. 读取 (4 字节)
        float data = in[idx];

        // 2. 无关紧要的计算（防止编译器优化掉读写）
        data = data * 1.0001f + 0.0001f;

        // 3. 写入 (4 字节)
        out[idx] = data;
    }
}

// --- 实验 B: 向量化搬运 (Vectorized) ---
// 每个线程搬运一个 float4 (16 字节)
__global__ void copy_vectorized(const float* __restrict__ in, float* __restrict__ out, int N) {
    // 【关键】线程索引仍然是连续的，但每个线程处理的数据量变大了
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 每个线程搬运 4 个 float，所以有效的数据索引是 idx * 4
    int vec_idx = idx * 4;

    // 边界检查：必须保证整个 float4 都在 N 范围内
    if (vec_idx + 3 < N) {
        // 1. 【魔法】强制类型转换，将 float* 当作 float4* 读取
        // 这条指令在硬件层面通常是一条 ld.global.v4.f32，一口气闷 16 字节
        float4 data = reinterpret_cast<const float4*>(in)[idx];

        // 2. 无关紧要的计算（对 float4 的四个组件分别操作）
        data.x = data.x * 1.0001f + 0.0001f;
        data.y = data.y * 1.0001f + 0.0001f;
        data.z = data.z * 1.0001f + 0.0001f;
        data.w = data.w * 1.0001f + 0.0001f;

        // 3. 【魔法】强制类型转换写入
        // st.global.v4.f32 一口气吐 16 字节
        reinterpret_cast<float4*>(out)[idx] = data;
    }
}


int main() {
    // ---------------------------------向量化对比-------------------------------------
    /*// 1. 分配大数据 (100M 个 float = 400MB)
    int N = 100 * 1024 * 1024;
    size_t size = N * sizeof(float);

    float *d_in, *d_out;
    cudaMalloc(&d_in, size);
    cudaMalloc(&d_out, size);

    // 初始化数据（这步也是必要的，防止冷启动干扰）
    cudaMemset(d_in, 1, size);
    cudaDeviceSynchronize();

    cout << "--- 开始 Vectorized Memory Access 实验 (400MB Data) ---" << endl;

    // --- 实验 A: 标量版 ---
    dim3 block1(1024); // 1024 线程/Block
    dim3 grid1((N + 1023) / 1024); // 确保所有 N 都被覆盖

    // 预热
    copy_scalar<<<grid1, block1>>>(d_in, d_out, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    auto start1 = chrono::high_resolution_clock::now();
    for(int i = 0; i < 10; ++i) { // 跑 10 次取均值
        copy_scalar<<<grid1, block1>>>(d_in, d_out, N);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end1 = chrono::high_resolution_clock::now();
    float time1 = chrono::duration_cast<chrono::microseconds>(end1 - start1).count() / 10.0f / 1000.0f;
    cout << "A: Scalar (float) 单次耗时: " << time1 << " ms" << endl;


    // --- 实验 B: 向量化版 ---
    dim3 block2(1024);
    // 【关键】因为一个线程干了 4 个人的活，Grid 大小只需要四分之一
    dim3 grid2(( (N / 4) + 1023) / 1024);

    // 预热
    copy_vectorized<<<grid2, block2>>>(d_in, d_out, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    auto start2 = chrono::high_resolution_clock::now();
    for(int i = 0; i < 10; ++i) {
        copy_vectorized<<<grid2, block2>>>(d_in, d_out, N);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end2 = chrono::high_resolution_clock::now();
    float time2 = chrono::duration_cast<chrono::microseconds>(end2 - start2).count() / 10.0f / 1000.0f;
    cout << "B: Vectorized (float4) 单次耗时: " << time2 << " ms" << endl;

    // 性能计算
    cout << "-----------------------------------" << endl;
    cout << "提速倍率: " << time1 / time2 << " x" << endl;

    // 计算有效带宽 (带宽 = (读+写) / 时间)
    // 读写数据量 = 400MB * 2 = 800MB = 0.8GB
    float bandwidthA = 0.8f / (time1 / 1000.0f); // GB/s
    float bandwidthB = 0.8f / (time2 / 1000.0f); // GB/s
    cout << "A版 带宽: " << bandwidthA << " GB/s" << endl;
    cout << "B版 带宽: " << bandwidthB << " GB/s" << endl;

    cudaFree(d_in);
    cudaFree(d_out);

    return 0;*/

    //
    //
    //
    // ---------------------------------向量化对比-------------------------------------

/*    int N = 8192;
    size_t size = N * N * sizeof(float);
    float *out, *h_out = new float[1024 * 1024];
    CUDA_CHECK(cudaMalloc(&out, 1024 * 1024 * sizeof(float)));

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid(1024);
    auto start = chrono::high_resolution_clock::now();
    test_bank_conflict<<<grid, block>>>(out,1024);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, out, 1024 * 1024 * sizeof(float), cudaMemcpyDeviceToHost));
    auto end = chrono::high_resolution_clock::now();
    cout << "bank conflict test GPU Time: " << chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 << " ms" << endl;
    cout << "Result Verify (Last Element): " << h_out[1024 * 1024 - 1] << endl;
    cout << endl;

    start = chrono::high_resolution_clock::now();
    test_no_bank_conflict<<<grid, block>>>(out,1024);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, out, 1024 * 1024 * sizeof(float), cudaMemcpyDeviceToHost));
    end = chrono::high_resolution_clock::now();
    cout << "bank no conflict test GPU Time: " << chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 << " ms" << endl;
    cout << "我试试Result Verify (Last Element): " << h_out[1024 * 1024 - 1] << endl;

    return 0;*/

    int N = 8192;
    size_t size = N * N * sizeof(float);
    // 1. 分配 CPU 内存并初始化
    float *h_A = new float[N * N], *h_B = new float[N * N], *h_C = new float[N * N];
    for(int i=0; i<N*N; i++) { h_A[i] = 1.0f; h_B[i] = 2.0f; }
    // 2. 分配 GPU 显存
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, size));
    CUDA_CHECK(cudaMalloc(&d_B, size));
    CUDA_CHECK(cudaMalloc(&d_C, size));
    // 3. 将数据从 CPU 拷贝到 GPU (数据搬运)
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));
    // 4. 定义 GPU 线程布局
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (N + TILE_SIZE - 1) / TILE_SIZE);
    cout << "grid: " << grid.x << "-" << grid.y << " block: " << block.x << "-" << block.y << " matrix size: " << N << endl;

    /*每个thread负责计算一个元素*/
    // 5. 启动 GPU 核函数，记录时间
    auto start = chrono::high_resolution_clock::now();
    matmul_kernel<<<grid, block>>>(d_A, d_B, d_C, N);
    // 同步 GPU，确保计算完成
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    // 6. 将结果拷贝回 CPU
    CUDA_CHECK(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));
    auto end = chrono::high_resolution_clock::now();
    cout << "GPU Time: " << chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 << " ms" << endl;
    cout << "Result Verify (Last Element): " << h_C[N * N - 1] << endl;

    /*使用block共享内存计算*/
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));
    start = chrono::high_resolution_clock::now();
    matmul_shared_kernel<<<grid, block>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));
    end = chrono::high_resolution_clock::now();
    cout << endl;
    cout << "shared memory Method GPU Time: " << chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 << " ms" << endl;
    cout << "Result Verify (Last Element): " << h_C[N * N - 1] << endl;

    /*使用block共享内存计算cache line对齐*/
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));
    start = chrono::high_resolution_clock::now();
    matmul_shared_kernel_cache_line<<<grid, block>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));
    end = chrono::high_resolution_clock::now();
    cout << endl;
    cout << "shared memory cache line Method GPU Time: " << chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 << " ms" << endl;
    cout << "Result Verify (Last Element): " << h_C[N * N - 1] << endl;
    cout << endl;

    /*一个线程搬两行数据，寄存器复用*/
    dim3 block1(32, 16); // 之前是 (32, 32)
    dim3 grid1((N + 31) / 32, (N + 31) / 32); // Grid 还是按 Tile 大小算
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));
    start = chrono::high_resolution_clock::now();
    matmul_2_points_kernel<<<grid1, block1>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));
    end = chrono::high_resolution_clock::now();
    cout << endl;
    cout << "shared memory one Method GPU Time: " << chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 << " ms" << endl;
    cout << "Result Verify (Last Element): " << h_C[N * N - 1] << endl;
    cout << endl;

    // 清理
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    delete[] h_A; delete[] h_B; delete[] h_C;

    return 0;
}