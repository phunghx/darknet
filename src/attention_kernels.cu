// The device side of [attention] (spec M3a, spec D10): the batched gemm on
// cuBLAS and the RoPE / cache-append / mask+softmax / softmax-backward kernels.
// Everything here is row-major like the rest of the host code; the batched gemm
// does the same row-major to column-major swap gemm_gpu does (a row-major M x N
// matrix is a column-major N x M matrix, so the product is computed transposed
// with the operands swapped and the transposes flipped).
//
// The kernels mirror the CPU helpers of src/attention_layer.c term for term
// (rope_mats, mask_softmax, softmax_bwd): the same angle formula, the same mask
// boundary (key j > pos0 + i of row i is masked, the diagonal kept), the same
// max-subtracted softmax. CPU and GPU agree within the 2e-2 relative of the
// parity statements.

#include "cuda_runtime.h"
#include "cublas_v2.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

extern "C" {
#include "attention_layer.h"
#include "cuda.h"
#include "utils.h"
}

// ---------------------------------------------------------------- batched gemm

void gemm_sb_gpu(int TA, int TB, int M, int N, int K, float ALPHA,
                 float *A, int lda, long long strideA,
                 float *B, int ldb, long long strideB,
                 float *C, int ldc, long long strideC, float BETA, int batch)
{
    if(batch <= 0) return;
    cublasHandle_t handle = blas_handle();
    // the swap gemm_gpu does: cublas sees column-major, so op(B) x op(A) of the
    // swapped views is op(A) x op(B) of the row-major ones (transposes flip,
    // the operand order swaps, m and n swap)
    cublasStatus_t status = cublasGemmStridedBatchedEx(handle,
            (TB ? CUBLAS_OP_T : CUBLAS_OP_N),
            (TA ? CUBLAS_OP_T : CUBLAS_OP_N),
            N, M, K,
            &ALPHA,
            B, CUDA_R_32F, ldb, strideB,
            A, CUDA_R_32F, lda, strideA,
            &BETA,
            C, CUDA_R_32F, ldc, strideC,
            batch,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT);
    if(status != CUBLAS_STATUS_SUCCESS){
        printf("cuBLAS error %d in gemm_sb_gpu (TA %d TB %d M %d N %d K %d batch %d)\n",
               (int)status, TA, TB, M, N, K, batch);
        assert(0);
        exit(-1);
    }
}

// ---------------------------------------------------------------- RoPE

// One thread per (pair, column) of one head matrix: the pair (2*jj, 2*jj+1) of
// the head dimension at the position pos0 + c. The same formula as rope_mats:
// a = (pos0 + c) * 10000^(-2*jj/D), inverse rotates by -a.
__global__ void rope_rotate_kernel(float *x, int D, int cols, int rowlen, int stride, int pos0, int inverse)
{
    int jj = blockIdx.x*blockDim.x + threadIdx.x;
    int c = blockIdx.y*blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if(jj >= D/2 || c >= cols) return;
    int t = pos0 + c;
    float a = (float)t * powf(10000.0f, -2.0f*(float)jj/(float)D);
    if(inverse) a = -a;
    float ca = cosf(a), sa = sinf(a);
    float *xm = x + (size_t)k*stride;
    float *x0 = xm + (size_t)(2*jj)*rowlen + c;
    float *x1 = x0 + rowlen;
    float v0 = *x0, v1 = *x1;
    *x0 = v0*ca - v1*sa;
    *x1 = v0*sa + v1*ca;
}

void rope_rotate_gpu(float *x, int mats, int D, int cols, int rowlen, int stride, int pos0, int inverse, int rope)
{
    if(!rope || mats <= 0 || D <= 0 || cols <= 0) return;
    dim3 block(32, 8, 1);
    dim3 grid((D/2 + block.x - 1)/block.x,
              (cols + block.y - 1)/block.y,
              mats);
    rope_rotate_kernel<<<grid, block>>>(x, D, cols, rowlen, stride, pos0, inverse);
    check_error(cudaPeekAtLastError());
}

// ---------------------------------------------------------------- KV cache append

// One thread per (t, e, b): cache_*[b*E*cap + e*cap + pos0 + t] = *cat[b*E*S + e*S + t].
__global__ void append_kv_kernel(const float *kcat, const float *vcat,
                                 float *cache_k, float *cache_v,
                                 int E, int S, int cap, int pos0)
{
    int t = blockIdx.x*blockDim.x + threadIdx.x;
    int e = blockIdx.y*blockDim.y + threadIdx.y;
    int b = blockIdx.z;
    if(t >= S || e >= E) return;
    size_t src = ((size_t)b*E + e)*S + t;
    size_t dst = ((size_t)b*E + e)*cap + pos0 + t;
    cache_k[dst] = kcat[src];
    cache_v[dst] = vcat[src];
}

void append_kv_gpu(const float *kcat, const float *vcat, float *cache_k, float *cache_v,
                   int B, int E, int S, int cap, int pos0)
{
    if(S <= 0 || B <= 0) return;
    dim3 block(32, 8, 1);
    dim3 grid((S + block.x - 1)/block.x,
              (E + block.y - 1)/block.y,
              B);
    append_kv_kernel<<<grid, block>>>(kcat, vcat, cache_k, cache_v, E, S, cap, pos0);
    check_error(cudaPeekAtLastError());
}

// ---------------------------------------------------------------- mask + softmax

// One block per row (bh, i) of p (BH, Sq, Sk): the causal mask (key j > pos0 + i
// of row i is -INFINITY, the diagonal kept), then the softmax over j with the row
// max subtracted, as mask_softmax does. The masked entries come out of
// expf(-INFINITY) as exactly 0 (bit pattern).
__global__ void mask_softmax_kernel(float *p, int Sq, int Sk, int pos0, int causal)
{
    int i = blockIdx.x;
    int bh = blockIdx.y;
    float *row = p + ((size_t)bh*Sq + i)*Sk;
    // The masked keys (causal: j > pos0 + i of row i) are excluded from the row
    // max and the row sum and set to exactly 0.0f at the end, never passed
    // through expf: the kernel mirrors the CPU mask_softmax term for term
    // (spec D9), and the exact-zero bit pattern of statement 9 is what the
    // hand check compares.
    int limit = causal ? (pos0 + i) : (Sk - 1);

    // the row max over the unmasked keys
    float m = -INFINITY;
    for(int j = threadIdx.x; j <= limit; j += blockDim.x){
        if(row[j] > m) m = row[j];
    }
    __shared__ float red[256];
    red[threadIdx.x] = m;
    __syncthreads();
    for(int s = blockDim.x >> 1; s > 0; s >>= 1){
        if(threadIdx.x < s && red[threadIdx.x + s] > red[threadIdx.x]) red[threadIdx.x] = red[threadIdx.x + s];
        __syncthreads();
    }
    m = red[0];
    // exp with the max subtracted, then the row sum, over the unmasked keys
    float ssum = 0;
    for(int j = threadIdx.x; j <= limit; j += blockDim.x){
        float e = expf(row[j] - m);
        row[j] = e;
        ssum += e;
    }
    red[threadIdx.x] = ssum;
    __syncthreads();
    for(int s = blockDim.x >> 1; s > 0; s >>= 1){
        if(threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float inv = 1.0f/red[0];
    for(int j = threadIdx.x; j <= limit; j += blockDim.x){
        row[j] *= inv;
    }
    // the masked keys: exactly 0.0f (bit pattern), never through expf
    for(int j = limit + 1 + threadIdx.x; j < Sk; j += blockDim.x){
        row[j] = 0.0f;
    }
}

void mask_softmax_gpu(float *p, int BH, int Sq, int Sk, int pos0, int causal)
{
    if(BH <= 0 || Sq <= 0 || Sk <= 0) return;
    dim3 grid(Sq, BH, 1);
    dim3 block(256, 1, 1);
    mask_softmax_kernel<<<grid, block>>>(p, Sq, Sk, pos0, causal);
    check_error(cudaPeekAtLastError());
}

// ---------------------------------------------------------------- softmax backward

// One block per row (bh, i): dp[i,j] = p[i,j] * (dp[i,j] - sum_j' p[i,j'] dp[i,j']),
// as softmax_bwd does. The masked entries have p == 0 and stay exactly 0.
__global__ void softmax_bwd_kernel(float *dp, const float *p, int Sq, int Sk)
{
    int i = blockIdx.x;
    int bh = blockIdx.y;
    size_t off = ((size_t)bh*Sq + i)*Sk;
    float *d = dp + off;
    const float *pr = p + off;
    float c = 0;
    for(int j = threadIdx.x; j < Sk; j += blockDim.x) c += pr[j]*d[j];
    __shared__ float red[256];
    red[threadIdx.x] = c;
    __syncthreads();
    for(int s = blockDim.x >> 1; s > 0; s >>= 1){
        if(threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    c = red[0];
    for(int j = threadIdx.x; j < Sk; j += blockDim.x){
        d[j] = pr[j]*(d[j] - c);
    }
}

void softmax_bwd_gpu(float *dp, const float *p, int BH, int Sq, int Sk)
{
    if(BH <= 0 || Sq <= 0 || Sk <= 0) return;
    dim3 grid(Sq, BH, 1);
    dim3 block(256, 1, 1);
    softmax_bwd_kernel<<<grid, block>>>(dp, p, Sq, Sk);
    check_error(cudaPeekAtLastError());
}