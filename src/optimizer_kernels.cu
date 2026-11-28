#include "cuda_runtime.h"
#include "curand.h"
#include "cublas_v2.h"
#include <math.h>

extern "C" {
#include "optimizer.h"
#include "cuda.h"
#include "utils.h"
}

// adamw_update_cpu (optimizer.c) in one kernel; the bias corrections are made on
// the host in double.
__global__ void adamw_kernel(int N, float *w, float *u, float *m, float *v, float B1, float B2, float eps, float keep, float rate, int batch, float c1, float c2)
{
    int i = (blockIdx.x + blockIdx.y*gridDim.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = u[i]/batch;
    float mi = B1*m[i] + (1 - B1)*g;
    float vi = B2*v[i] + (1 - B2)*(g*g);
    m[i] = mi;
    v[i] = vi;
    w[i] = w[i]*keep + rate*(mi/c1)/(sqrtf(vi/c2) + eps);
    u[i] = 0;
}

extern "C" void adamw_update_gpu(float *w, float *u, float *m, float *v, int n, float B1, float B2, float eps, float wd, float rate, int batch, int t)
{
    float c1 = (float)(1.0 - pow((double)B1, t)), c2 = (float)(1.0 - pow((double)B2, t)), keep = 1.f - rate*wd;
    adamw_kernel<<<cuda_gridsize(n), BLOCK>>>(n, w, u, m, v, B1, B2, eps, keep, rate, batch, c1, c2);
    check_error(cudaPeekAtLastError());
}

// One partial sum of squares per block, in double; the host adds them. The
// partial sums live in a fixed device array, so a call allocates nothing.
#define SUMSQ_BLOCKS 64

__device__ double sumsq_partial[SUMSQ_BLOCKS];

__global__ void sumsq_kernel(const float *x, int n)
{
    __shared__ double part[BLOCK];
    int p = threadIdx.x, i, stride;
    double s = 0;
    for (i = blockIdx.x*BLOCK + p; i < n; i += gridDim.x*BLOCK) s += (double)x[i]*x[i];
    part[p] = s;
    __syncthreads();
    for (stride = BLOCK/2; stride > 0; stride >>= 1) {
        if (p < stride) part[p] += part[p + stride];
        __syncthreads();
    }
    if (p == 0) sumsq_partial[blockIdx.x] = part[0];
}

extern "C" double sumsq_gpu(float *x, int n)
{
    double host[SUMSQ_BLOCKS], total = 0;
    int blocks = (n + BLOCK - 1)/BLOCK, i;
    if (blocks > SUMSQ_BLOCKS) blocks = SUMSQ_BLOCKS;
    if (blocks < 1) return 0;
    sumsq_kernel<<<blocks, BLOCK>>>(x, n);
    check_error(cudaPeekAtLastError());
    check_error(cudaMemcpyFromSymbol(host, sumsq_partial, blocks*sizeof(double)));
    for (i = 0; i < blocks; ++i) total += host[i];
    return total;
}

__global__ void swap_kernel(int N, float *a, float *b)
{
    int i = (blockIdx.x + blockIdx.y*gridDim.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float t = a[i];
    a[i] = b[i];
    b[i] = t;
}

extern "C" void swap_gpu(int n, float *a, float *b)
{
    swap_kernel<<<cuda_gridsize(n), BLOCK>>>(n, a, b);
    check_error(cudaPeekAtLastError());
}
