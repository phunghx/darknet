#include "cuda_runtime.h"
#include "curand.h"
#include "cublas_v2.h"

extern "C" {
#include "layernorm_layer.h"
#include "optimizer.h"
#include "blas.h"
#include "cuda.h"
}

// The formulas are those of layernorm_layer.c. spatial = h*w is both the number
// of positions per sample and the distance between the channels of one position.

__device__ void layernorm_statistics_kernel(float *x, int c, int stride, int rms, double *mean, double *variance)
{
    int k;
    double m = 0, v = 0;
    if(!rms){
        for(k = 0; k < c; ++k) m += x[k*stride];
        m /= c;
    }
    for(k = 0; k < c; ++k) v += (x[k*stride] - m)*(x[k*stride] - m);
    *mean = m;
    *variance = v/c;
}

// one thread per position of the batch (n = batch*spatial)
// mean_gpu does not hold the mean but the mean minus the value of channel 0 at
// that position (0 with rms): a float holds that to the precision of the spread,
// while the mean itself would lose x - mean when |mean| is far above the spread.
__global__ void forward_layernorm_kernel(int n, float *x, float *scales, float *biases, int c, int spatial, float eps, int rms, float *mean, float *variance, float *y)
{
    int id = (blockIdx.x + blockIdx.y*gridDim.x) * blockDim.x + threadIdx.x;
    if(id >= n) return;
    int first = (id/spatial)*c*spatial + id%spatial;
    double m, v;
    layernorm_statistics_kernel(x + first, c, spatial, rms, &m, &v);
    mean[id] = rms ? 0 : m - x[first];
    variance[id] = v;
    double r = 1./sqrt(v + eps);
    int k;
    for(k = 0; k < c; ++k){
        int i = first + k*spatial;
        y[i] = (x[i] - m)*r*scales[k] + (rms ? 0 : biases[k]);
    }
}

// one thread per position of the batch (n = batch*spatial); the positions are disjoint
__global__ void backward_layernorm_delta_kernel(int n, float *x, float *delta, float *scales, int c, int spatial, float eps, int rms, float *input_delta)
{
    int id = (blockIdx.x + blockIdx.y*gridDim.x) * blockDim.x + threadIdx.x;
    if(id >= n) return;
    int first = (id/spatial)*c*spatial + id%spatial;
    double m, v;
    layernorm_statistics_kernel(x + first, c, spatial, rms, &m, &v);
    double r = 1./sqrt(v + eps);
    double g_mean = 0, gn_mean = 0;
    int k;
    for(k = 0; k < c; ++k){
        int i = first + k*spatial;
        double g = (double)delta[i]*scales[k];
        g_mean += g;
        gn_mean += g*(x[i] - m)*r;
    }
    g_mean = rms ? 0 : g_mean/c;
    gn_mean /= c;
    for(k = 0; k < c; ++k){
        int i = first + k*spatial;
        double g = (double)delta[i]*scales[k];
        input_delta[i] += r*(g - g_mean - (x[i] - m)*r*gn_mean);
    }
}

// one thread per channel; mean and variance are those of the forward (mean as
// stored there)
__global__ void backward_layernorm_update_kernel(float *x, float *delta, float *mean, float *variance, int batch, int c, int spatial, float eps, int rms, float *scale_updates, float *bias_updates)
{
    int k = (blockIdx.x + blockIdx.y*gridDim.x) * blockDim.x + threadIdx.x;
    if(k >= c) return;
    double scale_sum = 0, bias_sum = 0;
    int b, p;
    for(b = 0; b < batch; ++b){
        for(p = 0; p < spatial; ++p){
            int pos = b*spatial + p;
            int i = (b*c + k)*spatial + p;
            double centred = rms ? (double)x[i] : ((double)x[i] - x[b*c*spatial + p]) - mean[pos];
            scale_sum += delta[i]*(centred/sqrt((double)variance[pos] + eps));
            bias_sum += delta[i];
        }
    }
    scale_updates[k] += scale_sum;
    if(!rms) bias_updates[k] += bias_sum;
}

void forward_layernorm_layer_gpu(layer l, network net)
{
    int spatial = l.h*l.w;
    int n = l.batch*spatial;
    forward_layernorm_kernel<<<cuda_gridsize(n), BLOCK>>>(n, net.input_gpu, l.scales_gpu, l.biases_gpu, l.c, spatial, l.eps, l.rms, l.mean_gpu, l.variance_gpu, l.output_gpu);
    check_error(cudaPeekAtLastError());
}

void backward_layernorm_layer_gpu(layer l, network net)
{
    int spatial = l.h*l.w;
    int n = l.batch*spatial;
    backward_layernorm_update_kernel<<<cuda_gridsize(l.c), BLOCK>>>(net.input_gpu, l.delta_gpu, l.mean_gpu, l.variance_gpu, l.batch, l.c, spatial, l.eps, l.rms, l.scale_updates_gpu, l.bias_updates_gpu);
    check_error(cudaPeekAtLastError());
    if(net.delta_gpu){
        backward_layernorm_delta_kernel<<<cuda_gridsize(n), BLOCK>>>(n, net.input_gpu, l.delta_gpu, l.scales_gpu, l.c, spatial, l.eps, l.rms, net.delta_gpu);
        check_error(cudaPeekAtLastError());
    }
}

void pull_layernorm_layer(layer l)
{
    cuda_pull_array(l.biases_gpu, l.biases, l.c);
    cuda_pull_array(l.scales_gpu, l.scales, l.c);
    cuda_pull_array(l.bias_updates_gpu, l.bias_updates, l.c);
    cuda_pull_array(l.scale_updates_gpu, l.scale_updates, l.c);
}

void push_layernorm_layer(layer l)
{
    cuda_push_array(l.biases_gpu, l.biases, l.c);
    cuda_push_array(l.scales_gpu, l.scales, l.c);
    cuda_push_array(l.bias_updates_gpu, l.bias_updates, l.c);
    cuda_push_array(l.scale_updates_gpu, l.scale_updates, l.c);
}

// The scales and biases branches of update_convolutional_layer_gpu.
void update_layernorm_layer_gpu(layer l, update_args a)
{
    float learning_rate = a.learning_rate*l.learning_rate_scale;
    float momentum = a.momentum;
    float decay = a.decay;
    int batch = a.batch;

    if(a.adamw){
        if(!l.rms){
            adamw_update_gpu(l.biases_gpu, l.bias_updates_gpu, l.bias_m_gpu, l.bias_v_gpu, l.c, a.B1, a.B2, a.eps, 0, learning_rate, batch, a.t);
        }
        adamw_update_gpu(l.scales_gpu, l.scale_updates_gpu, l.scale_m_gpu, l.scale_v_gpu, l.c, a.B1, a.B2, a.eps, 0, learning_rate, batch, a.t);
    }else if(a.adam){
        if(!l.rms){
            adam_update_gpu(l.biases_gpu, l.bias_updates_gpu, l.bias_m_gpu, l.bias_v_gpu, a.B1, a.B2, a.eps, decay, learning_rate, l.c, batch, a.t);
        }
        adam_update_gpu(l.scales_gpu, l.scale_updates_gpu, l.scale_m_gpu, l.scale_v_gpu, a.B1, a.B2, a.eps, decay, learning_rate, l.c, batch, a.t);
    }else{
        if(!l.rms){
            axpy_gpu(l.c, learning_rate/batch, l.bias_updates_gpu, 1, l.biases_gpu, 1);
            scal_gpu(l.c, momentum, l.bias_updates_gpu, 1);
        }
        axpy_gpu(l.c, learning_rate/batch, l.scale_updates_gpu, 1, l.scales_gpu, 1);
        scal_gpu(l.c, momentum, l.scale_updates_gpu, 1);
    }
}
