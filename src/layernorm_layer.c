#include "layernorm_layer.h"
#include "optimizer.h"
#include "blas.h"
#include "cuda.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

layer make_layernorm_layer(int batch, int w, int h, int c, float eps, int rms, int adam)
{
    int i;
    layer l = {0};
    l.type = LAYERNORM;
    l.batch = batch;
    l.h = l.out_h = h;
    l.w = l.out_w = w;
    l.c = l.out_c = c;
    l.inputs = l.outputs = h*w*c;
    l.eps = eps;
    l.rms = rms;
    l.nbiases = c;
    l.learning_rate_scale = 1;

    l.output = calloc(batch*l.outputs, sizeof(float));
    l.delta = calloc(batch*l.outputs, sizeof(float));
    l.mean = calloc(batch*h*w, sizeof(float));
    l.variance = calloc(batch*h*w, sizeof(float));

    l.scales = calloc(c, sizeof(float));
    l.scale_updates = calloc(c, sizeof(float));
    l.biases = calloc(c, sizeof(float));
    l.bias_updates = calloc(c, sizeof(float));
    for(i = 0; i < c; ++i){
        l.scales[i] = 1;
    }
    if(adam){
        l.bias_m = calloc(c, sizeof(float));
        l.bias_v = calloc(c, sizeof(float));
        l.scale_m = calloc(c, sizeof(float));
        l.scale_v = calloc(c, sizeof(float));
    }

    l.forward = forward_layernorm_layer;
    l.backward = backward_layernorm_layer;
    l.update = update_layernorm_layer;
#ifdef GPU
    l.forward_gpu = forward_layernorm_layer_gpu;
    l.backward_gpu = backward_layernorm_layer_gpu;
    l.update_gpu = update_layernorm_layer_gpu;

    if(gpu_index >= 0){
        l.output_gpu = cuda_make_array(l.output, batch*l.outputs);
        l.delta_gpu = cuda_make_array(l.delta, batch*l.outputs);
        l.mean_gpu = cuda_make_array(l.mean, batch*h*w);
        l.variance_gpu = cuda_make_array(l.variance, batch*h*w);
        l.scales_gpu = cuda_make_array(l.scales, c);
        l.scale_updates_gpu = cuda_make_array(l.scale_updates, c);
        l.biases_gpu = cuda_make_array(l.biases, c);
        l.bias_updates_gpu = cuda_make_array(l.bias_updates, c);
        if(adam){
            l.bias_m_gpu = cuda_make_array(l.bias_m, c);
            l.bias_v_gpu = cuda_make_array(l.bias_v, c);
            l.scale_m_gpu = cuda_make_array(l.scale_m, c);
            l.scale_v_gpu = cuda_make_array(l.scale_v, c);
        }
    }
#endif
    fprintf(stderr, "%s                       %4d x%4d x%4d   eps %g\n", rms ? "rmsnorm  " : "layernorm", w, h, c, eps);
    return l;
}

void resize_layernorm_layer(layer *l, int w, int h)
{
    l->w = l->out_w = w;
    l->h = l->out_h = h;
    l->inputs = l->outputs = w*h*l->c;

    l->output = realloc(l->output, l->batch*l->outputs*sizeof(float));
    l->delta = realloc(l->delta, l->batch*l->outputs*sizeof(float));
    l->mean = realloc(l->mean, l->batch*h*w*sizeof(float));
    l->variance = realloc(l->variance, l->batch*h*w*sizeof(float));

#ifdef GPU
    if(gpu_index >= 0){
        cuda_free(l->output_gpu);
        cuda_free(l->delta_gpu);
        cuda_free(l->mean_gpu);
        cuda_free(l->variance_gpu);

        l->output_gpu = cuda_make_array(l->output, l->batch*l->outputs);
        l->delta_gpu = cuda_make_array(l->delta, l->batch*l->outputs);
        l->mean_gpu = cuda_make_array(l->mean, l->batch*h*w);
        l->variance_gpu = cuda_make_array(l->variance, l->batch*h*w);
    }
#endif
}

// Mean (0 with rms) and biased variance of the c values x[0], x[stride], ...,
// summed in double: the backward takes differences of nearly equal numbers when
// c is small.
static void layernorm_statistics(const float *x, int c, int stride, int rms, double *mean, double *variance)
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

void forward_layernorm_layer(layer l, network net)
{
    int b, p, k;
    int spatial = l.h*l.w;
    for(b = 0; b < l.batch; ++b){
        for(p = 0; p < spatial; ++p){
            const float *x = net.input + b*l.outputs + p;
            float *y = l.output + b*l.outputs + p;
            double mean, variance;
            layernorm_statistics(x, l.c, spatial, l.rms, &mean, &variance);
            l.mean[b*spatial + p] = mean;
            l.variance[b*spatial + p] = variance;
            double scale = 1./sqrt(variance + l.eps);
            for(k = 0; k < l.c; ++k){
                y[k*spatial] = (x[k*spatial] - mean)*scale*l.scales[k] + (l.rms ? 0 : l.biases[k]);
            }
        }
    }
}

// With n = (x - mean)*r, r = 1/sqrt(var + eps), and g = delta*gamma:
//   input delta  r (g - mean(g) - n mean(g n)),  without mean(g) for rms
//   gamma        sum of delta*n
//   beta         sum of delta (not for rms)
void backward_layernorm_layer(layer l, network net)
{
    int b, p, k;
    int spatial = l.h*l.w;
    for(b = 0; b < l.batch; ++b){
        for(p = 0; p < spatial; ++p){
            const float *x = net.input + b*l.outputs + p;
            const float *delta = l.delta + b*l.outputs + p;
            double mean, variance;
            layernorm_statistics(x, l.c, spatial, l.rms, &mean, &variance);
            double r = 1./sqrt(variance + l.eps);
            double g_mean = 0, gn_mean = 0;
            for(k = 0; k < l.c; ++k){
                double d = delta[k*spatial];
                double n = (x[k*spatial] - mean)*r;
                l.scale_updates[k] += d*n;
                if(!l.rms) l.bias_updates[k] += d;
                g_mean += d*l.scales[k];
                gn_mean += d*l.scales[k]*n;
            }
            if(!net.delta) continue;
            g_mean = l.rms ? 0 : g_mean/l.c;
            gn_mean /= l.c;
            float *input_delta = net.delta + b*l.outputs + p;
            for(k = 0; k < l.c; ++k){
                double g = (double)delta[k*spatial]*l.scales[k];
                double n = (x[k*spatial] - mean)*r;
                input_delta[k*spatial] += r*(g - g_mean - n*gn_mean);
            }
        }
    }
}

// The SGD of update_convolutional_layer for scales and biases: no decay.
void update_layernorm_layer(layer l, update_args a)
{
    float learning_rate = a.learning_rate*l.learning_rate_scale;
    float momentum = a.momentum;
    float decay = a.decay;
    int batch = a.batch;

    // AdamW decays no scale or bias; adam=1 decays both through the gradient
    if(a.adamw){
        if(!l.rms) adamw_update_cpu(l.biases, l.bias_updates, l.bias_m, l.bias_v, l.c, a.B1, a.B2, a.eps, 0, learning_rate, batch, a.t);
        adamw_update_cpu(l.scales, l.scale_updates, l.scale_m, l.scale_v, l.c, a.B1, a.B2, a.eps, 0, learning_rate, batch, a.t);
        return;
    }
    if(a.adam){
        if(!l.rms) adam_update_cpu(l.biases, l.bias_updates, l.bias_m, l.bias_v, a.B1, a.B2, a.eps, decay, learning_rate, l.c, batch, a.t);
        adam_update_cpu(l.scales, l.scale_updates, l.scale_m, l.scale_v, a.B1, a.B2, a.eps, decay, learning_rate, l.c, batch, a.t);
        return;
    }

    if(!l.rms){
        axpy_cpu(l.c, learning_rate/batch, l.bias_updates, 1, l.biases, 1);
        scal_cpu(l.c, momentum, l.bias_updates, 1);
    }
    axpy_cpu(l.c, learning_rate/batch, l.scale_updates, 1, l.scales, 1);
    scal_cpu(l.c, momentum, l.scale_updates, 1);
}
