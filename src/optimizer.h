#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "darknet.h"

// Update rules of the layers, on the CPU and (below) on the GPU. u is a layer's
// *_updates, minus the gradient summed over `batch` samples; t is the update
// count, 1 for the first update.
//
// adam_update_cpu is adam_update_gpu (blas_kernels.cu) on the CPU:
//   d = u - decay*batch*w; m = B1 m + (1-B1) d; v = B2 v + (1-B2) d^2
//   w += rate mhat / (sqrt(vhat) + eps), mhat = m/(1-B1^t), vhat = v/(1-B2^t); u = 0
// adamw_update_cpu works on the mean gradient and decays the weight directly, so
// that with g = -(mean gradient) it is torch.optim.AdamW:
//   g = u/batch; m, v as above on g
//   w = w (1 - rate wd) + rate mhat / (sqrt(vhat) + eps); u = 0
// wd is 0 for every tensor but the weights of a layer.
void adam_update_cpu(float *w, float *u, float *m, float *v, float B1, float B2, float eps, float decay, float rate, int n, int batch, int t);
void adamw_update_cpu(float *w, float *u, float *m, float *v, int n, float B1, float B2, float eps, float wd, float rate, int batch, int t);

// grad_norm_clip: scales every update by c/(norm + 1e-6) when that is below 1;
// update_network calls it first. free_layer calls free_layer_ema.
void clip_gradients(network *net);
void free_layer_ema(layer *l);

#ifdef GPU
void adamw_update_gpu(float *w, float *u, float *m, float *v, int n, float B1, float B2, float eps, float wd, float rate, int batch, int t);
// sum of x[0 .. n-1]^2, in double (block partial sums, added on the host)
double sumsq_gpu(float *x, int n);
// a[i] and b[i] exchanged
void swap_gpu(int n, float *a, float *b);
#endif

#endif
