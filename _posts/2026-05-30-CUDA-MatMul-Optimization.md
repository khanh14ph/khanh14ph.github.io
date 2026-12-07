---
title: "CUDA Matrix Multiplication Optimization"
date: 2026-05-30
categories:
  - GPU
---

GEMM is the core operation of deep learning. This post optimizes an FP32 GEMM kernel step by step on an H100 and compares each version with cuBLAS. Code: [khanh14ph/CUDA-MatMul](https://github.com/khanh14ph/CUDA-MatMul).

## Setup

We compute $$C = \alpha AB + \beta C$$ with $$A \in \mathbb{R}^{m \times k}$$, $$B \in \mathbb{R}^{k \times n}$$, $$C \in \mathbb{R}^{m \times n}$$, all FP32, row-major and unpadded. Benchmarks use $$m = n = k = 4096$$, $$\alpha = 1$$, $$\beta = 0$$, and report $$2mnk$$ divided by the kernel time. For reference, the H100's FP32 peak is about 67 TFLOPS.

Every kernel is checked against an FP64 CPU reference before it is timed.

## v0: Naive

One thread per element of $$C$$, in $$32 \times 32$$ blocks, with `threadIdx.x` selecting the row.

```cpp
template <typename T>
__global__ void gemm_v0(int m, int n, int k, T alpha, T const* A, T const* B, T beta, T* C)
{
    int const row = blockIdx.x * blockDim.x + threadIdx.x;
    int const col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n)
    {
        T const* A_row{A + row * k};
        T const* B_col{B + col};
        T* C_ptr{C + row * n + col};

        T sum{0};
        for (int kk{0}; kk < k; ++kk)
        {
            sum += A_row[kk] * B_col[kk * n];
        }
        *C_ptr = alpha * sum + beta * *C_ptr;
    }
}
```

**273.84 ms, 0.50 TFLOPS.** A warp is 32 threads with consecutive `threadIdx.x`, which here means 32 different rows. Each load from $$A$$ touches 32 memory sectors, 16 KB apart, instead of one contiguous chunk.

## v1: Memory Coalescing

Swap the mapping so `threadIdx.x` selects the column (and swap the grid to match). A warp now reads 32 consecutive floats of $$B$$ and one broadcast value of $$A$$.

```cpp
template <typename T>
__global__ void gemm_v1(int m, int n, int k, T alpha, T const* A, T const* B, T beta, T* C)
{
    int const col = blockIdx.x * blockDim.x + threadIdx.x;
    int const row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n)
    {
        T const* A_row{A + row * k};
        T const* B_col{B + col};
        T* C_ptr{C + row * n + col};

        T sum{0};
        for (int kk{0}; kk < k; ++kk)
        {
            sum += A_row[kk] * B_col[kk * n];
        }
        *C_ptr = alpha * sum + beta * *C_ptr;
    }
}
```

**23.13 ms, 5.94 TFLOPS (11.8×).** Every multiply-add still needs two loads from global memory.

## v2: Shared Memory Tiling

Each block computes a $$32 \times 32$$ tile of $$C$$. At each step along $$K$$, it loads a $$32 \times 32$$ tile of $$A$$ and of $$B$$ into shared memory and computes from there, so each global load is reused 32 times.

```cpp
#define BLOCK_SIZE 32
template <typename T>
__global__ void gemm_v2(int m, int n, int k, T alpha, T const* A, T const* B, T beta,  T* C){

    __shared__ T A_shared[BLOCK_SIZE*BLOCK_SIZE];
    __shared__ T B_shared[BLOCK_SIZE*BLOCK_SIZE];
    int tid_col=threadIdx.x;
    int tid_row=threadIdx.y;

    A+=BLOCK_SIZE*blockIdx.x*k;
    B+=BLOCK_SIZE*blockIdx.y;
    C+=BLOCK_SIZE*blockIdx.x*n+BLOCK_SIZE*blockIdx.y;
    T sum=0;
    for (int kk=0;kk<k;kk+=BLOCK_SIZE){
        A_shared[tid_row*BLOCK_SIZE+tid_col]=A[tid_col+tid_row*k];
        B_shared[tid_row*BLOCK_SIZE+tid_col]=B[tid_col+tid_row*n];
        __syncthreads();
        A+=BLOCK_SIZE;
        B+=BLOCK_SIZE*n;

        for (int i=0;i<BLOCK_SIZE;i++){
            sum+=A_shared[tid_row*BLOCK_SIZE+i]*B_shared[tid_col+i*BLOCK_SIZE];
        }
        __syncthreads();
    }
    C[tid_row*n+tid_col]=alpha*sum+beta*C[tid_row*n+tid_col];
}
```

Warp Cycles Per Issued Instruction [cycle]	43.85

One or More Eligible [%]	36.32

![alt text](/images/gemm_v2_instruction_stat.png)

Most of the instruction is loading from shared memory, we can optimize further by assign more work to each threads.

## v3: 1D Blocktiling

Each block computes a $$64 \times 64$$ tile, stepping through $$K$$ by 8, and each of its 512 threads computes 8 outputs in one column. A thread loads one value of $$B$$ into a register and reuses it for 8 multiply-adds, which cuts shared-memory loads from 2 to about 1.1 per multiply-add.

```cpp
// Launched with BM = BN = 64, BK = 8, TM = 8: 512 threads per block.
// Requires m % BM == 0, n % BN == 0, k % BK == 0.
template <typename T, int BM, int BN, int BK, int TM>
__global__ void gemm_v3(int m, int n, int k, T alpha, T const* A, T const* B, T beta, T* C) {
    constexpr int NT = BM * BN / TM;  // threads per block
    __shared__ T A_shared[BM * BK];
    __shared__ T B_shared[BK * BN];
    int const tid = threadIdx.x;
    int const threadRow = tid / BN;
    int const threadCol = tid % BN;

    A += BM * blockIdx.x * k;
    B += BN * blockIdx.y;
    C += BM * blockIdx.x * n + BN * blockIdx.y;

    T threadResult[TM] = {0};

    for (int kk = 0; kk < k; kk += BK) {
        for (int s = 0; s < (BM * BK) / NT; ++s) {
            int const idx = tid + s * NT;
            int const r = idx / BK, c = idx % BK;
            A_shared[r * BK + c] = A[r * k + c];
        }

        for (int s = 0; s < (BK * BN) / NT; ++s) {
            int const idx = tid + s * NT;
            int const r = idx / BN, c = idx % BN;
            B_shared[r * BN + c] = B[r * n + c];
        }
        __syncthreads();

        A += BK;
        B += BK * n;

        for (int i = 0; i < BK; ++i) {
            T const B_cell = B_shared[i * BN + threadCol];
            for (int r = 0; r < TM; ++r) {
                threadResult[r] += A_shared[(threadRow * TM + r) * BK + i] * B_cell;
            }
        }
        __syncthreads();
    }

    for (int r = 0; r < TM; ++r) {
        int const row = threadRow * TM + r;
        C[row * n + threadCol] = alpha * threadResult[r] + beta * C[row * n + threadCol];
    }
}
```
Warp Cycles Per Issued Instruction [cycle]	17.37

One or More Eligible [%]	44.84

![alt text](/images/gemm_v3_instruction_stat.png)

## v4: 2D Blocktiling

```cpp
template <typename T, int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_v4(int m, int n, int k, T alpha, T const* A, T const* B, T beta, T* C) {
    constexpr int NT = BM * BN / (TM*TN);  // threads per block
    __shared__ T A_shared[BM * BK];
    __shared__ T B_shared[BK * BN];
    int const tid = threadIdx.x;
    int const threadRow = tid / (BN/TN);
    int const threadCol = tid % (BN/TN);

    A += BM * blockIdx.y * k;
    B += BN * blockIdx.x;
    C += BM * blockIdx.y * n + BN * blockIdx.x;

    T threadResult[TM][TN] = {0};

    for (int kk = 0; kk < k; kk += BK) {
        // cooperative load: Since the number of threads in each block is NT now, each thread loads (BM*BK)/NT elements in A  and
        // (BK*BN)/NT elements in B 
        
        for (int s = 0; s < (BM * BK) / NT; ++s) {
            int const idx = tid + s * NT;
            int const r = idx / BK, c = idx % BK;
            A_shared[r * BK + c] = A[r * k + c];
        }

        for (int s = 0; s < (BK * BN) / NT; ++s) {
            int const idx = tid + s * NT;
            int const r = idx / BN, c = idx % BN;
            B_shared[r * BN + c] = B[r * n + c];
        }
        __syncthreads();

        A += BK;
        B += BK * n;
        T regM[TM]={0};
        T regN[TN]={0};
        for (int i = 0; i < BK; ++i) {
            for (int tm=0; tm < TM; tm++){
                regM[tm]=A_shared[(threadRow*TM+tm)*BK+i];
            }
            for (int tn=0; tn < TN; tn++){
                regN[tn]=B_shared[i*BN+threadCol*TN+tn];
            }
            for (int r = 0; r < TM; r++) {
                for (int r1 = 0; r1<TN; r1++){
                    threadResult[r][r1]+= regM[r]*regN[r1];
                }
                
               
            }
        }
        __syncthreads();
    }

    for (int r = 0; r < TM; r++) {
        int row = threadRow*TM + r;
        for (int r1 = 0; r1 < TN; r1++){
            C[row*n+threadCol*TN+r1]=alpha*threadResult[r][r1] + beta*C[row*n+threadCol*TN+r1];
        }

    }
}


```

## v5: Vectorized load

```cpp
template <typename T, int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_v4(int m, int n, int k, T alpha, T const* A, T const* B, T beta, T* C) {
    constexpr int NT = BM * BN / (TM*TN);  // threads per block
    __shared__ T A_shared[BM * BK];
    __shared__ T B_shared[BK * BN];
    int const tid = threadIdx.x;
    int const threadRow = tid / (BN/TN);
    int const threadCol = tid % (BN/TN);

    A += BM * blockIdx.y * k;
    B += BN * blockIdx.x;
    C += BM * blockIdx.y * n + BN * blockIdx.x;

    T threadResult[TM][TN] = {0};

    for (int kk = 0; kk < k; kk += BK) {
        // cooperative load: Since the number of threads in each block is NT now, each thread loads (BM*BK)/NT elements in A  and
        // (BK*BN)/NT elements in B 
         
        for (int s = 0; s < (BM * BK) / (NT*4); ++s) {
            int const idx = 4*tid + s * NT;
            int const r = idx / BK, c = idx % BK;
            float4 tmp = *reinterpret_cast<const float4*>(&A[r*k+c]);
            A_shared[c*BN+r] = tmp.x;
            A_shared[(c+1)*BM+r] = tmp.y;
            A_shared[(c+2)*BM+r] = tmp.z;
            A_shared[(c+3)*BM+r] = tmp.w;

        }

        for (int s = 0; s < (BK * BN) / (NT*4); ++s) {
            int const idx = tid*4 + s * NT;
            int const r = idx / BN, c = idx % BN;
            float4 tmp = *reinterpret_cast<const float4*>(&B[r * n + c]);
            *reinterpret_cast<float4*>(&B_shared[r*BN + c]) = tmp;
        }
        __syncthreads();

        A += BK;
        B += BK * n;
        T regM[TM]={0};
        T regN[TN]={0};
        for (int i = 0; i < BK; ++i) {
            for (int tm=0; tm < TM; tm++){
                regM[tm]=A_shared[i*BM+ threadRow*TM+tm];
            }
            for (int tn=0; tn < TN; tn++){
                regN[tn]=B_shared[i*BN+threadCol*TN+tn];
            }
            for (int r = 0; r < TM; r++) {
                for (int r1 = 0; r1<TN; r1++){
                    threadResult[r][r1]+= regM[r]*regN[r1];
                }
                
               
            }
        }
        __syncthreads();
    }

    for (int r = 0; r < TM; r++) {
        int row = threadRow*TM + r;
        for (int r1 = 0; r1 < TN; r1++){
            C[row*n+threadCol*TN+r1]=alpha*threadResult[r][r1] + beta*C[row*n+threadCol*TN+r1];
        }

    }
}

```


## Results

| Kernel | Time (ms) | TFLOPS
|---|---:|---:|
| v0: naive | 273.84 | 0.50 |
| v1: memory coalescing | 23.13 | 5.94 |
| v2: shared memory tiling | 14.95 | 9.19 |
| v3: 1D block tiling | 7.64 | 17.98 |
| v4: 2D block tiling | 5.29 | 25.96 |
| v5: 2D block tiling | 4.32 | 31.83 | 
| cuBLAS | 2.65 | 52.05 |

Okay, now we will go further and see how we can utilize the tensor core in Hopper Arch
tensor cores do not work with fp32, so our gemm need to operate in bf16. We can easily modify the kernel code as below to make it work with bf16:

```cpp
To make one of our own kernels bf16: store A, B and C as __nv_bfloat16, but keep the running sums in float:

using bf16 = __nv_bfloat16;
__shared__ bf16 A_shared[BM * BK], B_shared[BK * BN];
float threadResult[TM][TN] = {0};                       // keep the sums in fp32
regM[tm] = __bfloat162float(A_shared[...]);             // convert on the way in
C[...]   = __float2bfloat16(alpha * threadResult[r][r1]);  // round once on the way out
```
We have two design choice here, to wheither to saved tile in A_shared and B_shared as bf16 or fp32. 

| Variant | Converts per thread per tile | TFLOPS |
|---|---:|---:|
| `gemm_v5_bf16`: convert while copying into shared memory, store fp32 | 8 | 33.5 |
| Store bf16 in shared memory, convert on every read | 128 | 27.9 |

But since we are working with bf16, it would be a huge waste if our kernels do not use Tensor Core, so let's dive into it

From here on, B is stored N × K: row j of B holds column j of the math B, the same way PyTorch stores `nn.Linear` weights. So the kernels compute C = A·Bᵀ, and A and B are stored the same way, with k running along each row. Most tensor-core code uses this layout. cuBLAS runs at the same speed either way (801 TFLOPS with B stored N × K, 806 with K × N, at 4096³), so it's still a fair baseline.

Tensor core is a special hardware unit in the GPU which does small matrix-matrix multiplications in a single hardware instruction. This comes in multiple flavors: `mma`, `wmma` and `wgmma` instructions. For example:
```
wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16
```

In our kernel, `wgmma` , in a shuffled ("swizzled") layout. 
Tensor core instructions reads both inputs from shared memory, but it need a very specific layout of chunks in SMEM - which isn’t simply row or column major. Here’s the diagram from Nvidia:
![alt text](../images/smem_layout.png)
This layout is heavily swizzled and too complex to be loaded by hand. Nvidia has implemented swizzling is order to avoid shared memory bank conflicts.

TMA (Tensor Memory Accelerator) TMA is a new hardware piece introduced in Hopper architecture. It is a faster way to load tiles of multi-dimensional matrices between GMEM and SMEM. This is implemented in an independent hardware unit, making it much faster than custom loads. TMA loads directly support the swizzling patterns required by tensor cores.

![alt text](../images/tma.png)
So how do we let TMA read the input matrices and save them in swizzled format in shared memory? We need to construct a map `CUtensorMap` from the original input matrix:
```cpp
static CUtensorMap make_tma_map(bf16 const* ptr, int rows, int cols) {
    CUtensorMap map;
    cuuint64_t size[2] = {cuuint64_t(cols), cuuint64_t(rows)};
    cuuint64_t row_stride[1] = {cuuint64_t(cols) * sizeof(bf16)};
    cuuint32_t box[2] = {64, 64}, elem_stride[2] = {1, 1};
    CUresult r = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, size, row_stride,
                                        box, elem_stride, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "cuTensorMapEncodeTiled failed: %d\n", int(r)); exit(1); }
    return map;
}
```

| Argument | What it tells TMA | For A (4096×4096) |
|---|---|---|
| `ptr` | where the matrix starts in global memory | address of A |
| `size` | how big the matrix is (columns first) | 4096 columns, 4096 rows |
| `row_stride` | bytes from one row to the next | 4096 × 2 = 8192 bytes |
| `box` | how big a block to copy each time | 64 × 64 |
| `elem_stride` | skip elements? (1 = no, take every one) | 1, 1 |
| `CU_TENSOR_MAP_DATA_TYPE_BFLOAT16` | what kind of numbers they are | bf16, 2 bytes each |
| `2` | how many dimensions | 2 (rows and columns) |
| `CU_TENSOR_MAP_SWIZZLE_128B` | rearrange each block into the 128-byte swizzled layout that wgmma reads | yes |

`CUtensorMap` is a sealed box: 128 bytes whose layout NVIDIA doesn't document. Only TMA knows how to read it.

From that, we can call `cp_async_bulk_tensor_2d_global_to_shared(...)` inside the kernel and TMA will do the copy.

One difference with TMA loads is that it needs to be called from a single thread. Previously, multiple CUDA threads cooperated to load a chunk of memory. Using TMA, a single thread can issue a TMA call, and all threads wait for it to finish. Here is the code of how we would use TMA:
```cpp
__shared__ barrier bar;
if (threadIdx.x == 0) {
        init(&bar, blockDim.x);  //  1. thread 0 writes the barrier setup
        cde::fence_proxy_async_shared_cta();  // 2. make sure that write is done and TMA can see it
    }
__syncthreads(); // 3. other threads wait here until thread 0 finishes 1 and 2
for (int kk = 0; kk < k; kk += BK) {
        // Load: thread 0 starts both TMA copies. The barrier completes once every thread
        // has arrived and all bytes of sA and sB have landed.
        if (threadIdx.x == 0) {
            cuda::device::barrier_expect_tx(bar, sizeof(sA) + sizeof(sB));    // "expect 16,384 bytes"
            cde::cp_async_bulk_tensor_2d_global_to_shared(sA, &mapA, kk, blockIdx.y * BM, bar);
            cde::cp_async_bulk_tensor_2d_global_to_shared(sB, &mapB, kk, blockIdx.x * BN, bar);
        }
        barrier::arrival_token token = bar.arrive();                          // everyone, thread 0 too
        bar.wait(std::move(token));
}
```

the `bar.wait()` will wait until two things have been done:
- all 128 threads has arrive
- all bytes it need to transfer has finish transfering
In the code above, 
- `cde::cp_async_bulk..` start the copy progress.
- `cuda::device::barrier_expect_tx()` tell the amount of byte TMA has to be transfered.
- `bar.arrive()` tell that this thread has arrived.

Now we have the swizzled data stored in shared memory. How do we let the tensor cores know how to read it? To do that, we need to use a descriptor:
```cpp
__device__ uint64_t desc(bf16* p) {
    uint64_t addr = __cvta_generic_to_shared(p);
    return (addr >> 4) | (uint64_t(16 >> 4) << 16) | (uint64_t(1024 >> 4) << 32) | (1ull << 62);
}
```
It tells `wgmma` where the data is in shared memory and how it's shuffled. The descriptor is one 64-bit number, and each field has a fixed place in it:

| Bits | Field | Ours |
|---|---|---|
| 0-13 | start address / 16 | `addr >> 4` |
| 16-29 | LBO / 16: jump to the next piece on the right | 1 (ignored, our tile is one piece wide) |
| 32-45 | SBO / 16: jump to the next 8 rows | 64 (8 rows × 128 bytes = 1024 bytes) |
| 49-51 | base offset: which row of the shuffle pattern the tile starts on | 0 |
| 62-63 | shuffle size | 1 (128 bytes) |

The bits not listed are unused and stay 0. Addresses and jumps are counted in steps of 16 bytes, which is why the code has `>> 4`. The base offset is 0 because `sA` and `sB` are declared with `alignas(1024)`, so they always start at the beginning of a pattern.

Note that NVIDIA built a fixed menu of shuffle sizes into the hardware, and you pick from it:

| Shuffle size | Widest bf16 tile piece | Pattern repeats every 8 rows | Value in bits 62-63 |
|---|---:|---:|---:|
| none | – | – | 0 |
| 128 bytes (ours) | 64 elements | 1024 bytes | 1 |
| 64 bytes | 32 elements | 512 bytes | 2 |
| 32 bytes | 16 elements | 256 bytes | 3 |

There are four choices, so the descriptor needs two bits for this field, not one. The `1` in `1ull << 62` means "option 1: 128 bytes", not "yes, shuffled".

You then tell both sides what you picked, and the two must match:

```cpp
CU_TENSOR_MAP_SWIZZLE_128B   // in make_tma_map: tells TMA how to write
1ull << 62                   // in desc():       tells wgmma how to read
```

Then we can call the tensor core operation:
```cpp
wgmma64(d, desc(address_sA), desc(address_sB));
```


But CUDA library itself does not provide api `wgmma64`, it is actually a function that we defined:
{% raw %}
```cpp
__device__ void wgmma64(float (&d)[4][8], uint64_t a, uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])
        : "l"(a), "l"(b));
}
```
{% endraw %}

So in order to understand this code snipnet, you need to know how your cuda/c++ code become GPU instructions:
```
your .cu (C++)  ──nvcc──>  PTX  ──ptxas──>  SASS  ──>  runs on the GPU
                            ↑
                   asm("...") drops your text in here
```

So when you write asm("add.f32 %0, %1, %2;" ...), you're inserting a line of PTX by hand. People call this inline PTX.
Let begin with a simple inline PTX
```cpp
float x = 1, y = 2;
asm("add.f32 %0, %1, %2;"     // the instruction, with blanks %0 %1 %2
    : "=f"(x)                 // outputs: %0 = x
    : "f"(x), "f"(y));        // inputs:  %1 = x, %2 = y
  // now x = 3
```
f means "put this in a float register." It's a letter that tells the compiler what kind of register to use:

| Letter | Register kind  |            Example type              |
|---|---|---|
| f      | 32-bit float   | float                                 |
| r      | 32-bit integer | int, unsigned                         |
| l      | 64-bit integer | uint64_t, pointers (your descriptors) |
| d      | 64-bit float   | double                                |
| h      | 16-bit         | half or bf16 bits                     |

The "f" must match the .f32 in add.f32: the instruction adds 32-bit floats, so its operands have to be float registers.

The sign in front says which way the data goes:
- "f": input, read only
- "=f": output, written only
- "+f": both read and written, like d in wgmma64 (d +=)

%0, %1 and %2 are not register addresses. They're just blanks, numbered by position in the lists:

: "=f"(x)              ->  %0  (1st in the lists)
: "f"(x), "f"(y)       ->  %1, %2  (2nd and 3rd)

The compiler picks real registers and writes their names into the blanks. In the .ptx file you'd see something like:

add.f32  %f3, %f1, %f2;     // your %0 %1 %2 became %f3 %f1 %f2


There are three levels of names:

%0       →   %f3          →   R2
blank        PTX register      real hardware register (in SASS)
(in asm)     (unlimited)       (chosen later by ptxas)

Now we have quite understanded how asm work, let get back to our big boss:

{% raw %}
```cpp
__device__ void wgmma64(float (&d)[4][8], uint64_t a, uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])
        : "l"(a), "l"(b));
}
```
{% endraw %}

the blanks from %0 to %31 is for the output, %32 is for pointer of a, %33 is for pointer of b. The ` 1, 1, 1, 0, 0` is actually the five settings

The PTX manual gives each one a name:

| Value |  PTX name   |                             Meaning                             |
|---|---|---|
| 1     | scale-d     | 1 = d += A×B (keep the old sums), 0 = d = A×B (throw them away) |
| 1     | imm-scale-a | 1 = use A as is, -1 = use −A                                    |
| 1     | imm-scale-b | 1 = use B as is, -1 = use −B                                    |
| 0     | imm-trans-a | how A is stored: 0 = k runs along each row                      |
| 0     | imm-trans-b | how B is stored: 0 = k runs along each row                      |


So which 32 values does each thread get, based on PTX ISA manual
- each warp (32 threads) owns 16 rows
- those rows are cut into 16×16 squares
- each thread gets 8 values per square, and with 4 squares that's 32

