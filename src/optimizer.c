#include "optimizer.h"
#include "blas.h"
#include "cuda.h"
#include "utils.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------- update rules
// The calls of adam_update_gpu one for one. They are separate calls, not one
// loop, so that -Ofast cannot turn (1 - B2)*d*d into d*d - B2*d*d, which
// cancels: v is of the order 1e-3 of d*d.
void adam_update_cpu(float *w, float *u, float *m, float *v, float B1, float B2, float eps, float decay, float rate, int n, int batch, int t)
{
    float c1 = 1.f - powf(B1, t), c2 = 1.f - powf(B2, t);
    int i;
    scal_cpu(n, B1, m, 1);
    scal_cpu(n, B2, v, 1);
    axpy_cpu(n, -decay*batch, w, 1, u, 1);

    axpy_cpu(n, (1-B1), u, 1, m, 1);
    mul_cpu(n, u, 1, u, 1);
    axpy_cpu(n, (1-B2), u, 1, v, 1);

    for(i = 0; i < n; ++i) w[i] += rate*(m[i]/c1)/(sqrtf(v[i]/c2) + eps);
    fill_cpu(n, 0, u, 1);
}

void adamw_update_cpu(float *w, float *u, float *m, float *v, int n, float B1, float B2, float eps, float wd, float rate, int batch, int t)
{
    // the corrections in double, as torch does
    float c1 = (float)(1.0 - pow((double)B1, t)), c2 = (float)(1.0 - pow((double)B2, t)), keep = 1.f - rate*wd;
    // volatile, for the reason given at adam_update_cpu
    volatile float ob1 = 1.f - B1, ob2 = 1.f - B2;
    int i;
    for(i = 0; i < n; ++i){
        float g = u[i]/batch;
        m[i] = B1*m[i] + ob1*g;
        v[i] = B2*v[i] + ob2*(g*g);
        w[i] = w[i]*keep + rate*(m[i]/c1)/(sqrtf(v[i]/c2) + eps);
        u[i] = 0;
    }
}

// ---------------------------------------------------------------- tensors
#ifdef GPU
#define DEV(l, f) ((l)->f)
#else
#define DEV(l, f) ((float *)0)
#endif

static int put(layer_tensor *t, int k, int max, const char *name, size_t n, float *p, float *g, float *pg, float *gg)
{
    layer_tensor x = {name, n, p, g, pg, gg};
    if(k >= max) error("layer_tensors: more tensors than the caller has room for");
    t[k] = x;
    return k + 1;
}

static int connected_tensors(layer *l, layer_tensor *t, int k, int max)
{
    size_t n = (size_t)l->outputs;
    k = put(t, k, max, "biases", n, l->biases, l->bias_updates, DEV(l, biases_gpu), DEV(l, bias_updates_gpu));
    k = put(t, k, max, "weights", (size_t)l->outputs*(size_t)l->inputs, l->weights, l->weight_updates, DEV(l, weights_gpu), DEV(l, weight_updates_gpu));
    if(l->batch_normalize){
        k = put(t, k, max, "scales", n, l->scales, l->scale_updates, DEV(l, scales_gpu), DEV(l, scale_updates_gpu));
        k = put(t, k, max, "rolling_mean", n, l->rolling_mean, 0, DEV(l, rolling_mean_gpu), 0);
        k = put(t, k, max, "rolling_variance", n, l->rolling_variance, 0, DEV(l, rolling_variance_gpu), 0);
    }
    return k;
}

// [convolutional] and [deconvolutional]: biases, the batch-norm tensors, weights
static int convolutional_tensors(layer *l, layer_tensor *t, int k, int max)
{
    size_t n = (size_t)l->n;
    k = put(t, k, max, "biases", n, l->biases, l->bias_updates, DEV(l, biases_gpu), DEV(l, bias_updates_gpu));
    if(l->batch_normalize){
        k = put(t, k, max, "scales", n, l->scales, l->scale_updates, DEV(l, scales_gpu), DEV(l, scale_updates_gpu));
        k = put(t, k, max, "rolling_mean", n, l->rolling_mean, 0, DEV(l, rolling_mean_gpu), 0);
        k = put(t, k, max, "rolling_variance", n, l->rolling_variance, 0, DEV(l, rolling_variance_gpu), 0);
    }
    k = put(t, k, max, "weights", (size_t)l->nweights, l->weights, l->weight_updates, DEV(l, weights_gpu), DEV(l, weight_updates_gpu));
    return k;
}

int layer_tensors(layer *l, layer_tensor *t, int max)
{
    int k = 0;
    switch(l->type){
        case CONVOLUTIONAL:
        case DECONVOLUTIONAL:
            return convolutional_tensors(l, t, 0, max);
        case CONNECTED:
            return connected_tensors(l, t, 0, max);
        case EMBED:
            // one tensor: the (vocab x embed) matrix, its gradient is the updates
            return put(t, 0, max, "weights", (size_t)l->nweights, l->weights, l->weight_updates, DEV(l, weights_gpu), DEV(l, weight_updates_gpu));
        case ATTENTION:{
            // qkv weights then out weights (the file order, spec M3a): the two
            // blocks are contiguous in l.weights, 3*E*E then E*E
            size_t e = (size_t)l->out_c;
            k = put(t, k, max, "qkv", 3*e*e, l->weights, l->weight_updates, DEV(l, weights_gpu), DEV(l, weight_updates_gpu));
            return put(t, k, max, "out", e*e, l->weights + 3*e*e, l->weight_updates + 3*e*e, DEV(l, weights_gpu) + 3*e*e, DEV(l, weight_updates_gpu) + 3*e*e);
        }
        case BATCHNORM:{
            size_t n = (size_t)l->c;
            k = put(t, k, max, "biases", n, l->biases, l->bias_updates, DEV(l, biases_gpu), DEV(l, bias_updates_gpu));
            k = put(t, k, max, "scales", n, l->scales, l->scale_updates, DEV(l, scales_gpu), DEV(l, scale_updates_gpu));
            k = put(t, k, max, "rolling_mean", n, l->rolling_mean, 0, DEV(l, rolling_mean_gpu), 0);
            k = put(t, k, max, "rolling_variance", n, l->rolling_variance, 0, DEV(l, rolling_variance_gpu), 0);
            return k;
        }
        case LAYERNORM:{
            // rms keeps beta in the file but neither uses nor learns it
            size_t n = (size_t)l->c;
            k = put(t, k, max, "biases", n, l->biases, l->rms ? 0 : l->bias_updates, DEV(l, biases_gpu), l->rms ? 0 : DEV(l, bias_updates_gpu));
            k = put(t, k, max, "scales", n, l->scales, l->scale_updates, DEV(l, scales_gpu), DEV(l, scale_updates_gpu));
            return k;
        }
        case LOCAL:{
            size_t locations = (size_t)l->out_w*l->out_h;
            k = put(t, k, max, "biases", (size_t)l->outputs, l->biases, l->bias_updates, DEV(l, biases_gpu), DEV(l, bias_updates_gpu));
            k = put(t, k, max, "weights", (size_t)l->size*l->size*l->c*l->n*locations, l->weights, l->weight_updates, DEV(l, weights_gpu), DEV(l, weight_updates_gpu));
            return k;
        }
        case RNN:
            k = connected_tensors(l->input_layer, t, k, max);
            k = connected_tensors(l->self_layer, t, k, max);
            return connected_tensors(l->output_layer, t, k, max);
        case GRU:
            k = connected_tensors(l->wz, t, k, max);
            k = connected_tensors(l->wr, t, k, max);
            k = connected_tensors(l->wh, t, k, max);
            k = connected_tensors(l->uz, t, k, max);
            k = connected_tensors(l->ur, t, k, max);
            return connected_tensors(l->uh, t, k, max);
        case LSTM:
            k = connected_tensors(l->wi, t, k, max);
            k = connected_tensors(l->wf, t, k, max);
            k = connected_tensors(l->wo, t, k, max);
            k = connected_tensors(l->wg, t, k, max);
            k = connected_tensors(l->ui, t, k, max);
            k = connected_tensors(l->uf, t, k, max);
            k = connected_tensors(l->uo, t, k, max);
            return connected_tensors(l->ug, t, k, max);
        case CRNN:
            k = convolutional_tensors(l->input_layer, t, k, max);
            k = convolutional_tensors(l->self_layer, t, k, max);
            return convolutional_tensors(l->output_layer, t, k, max);
        default:
            return 0;
    }
}

// ---------------------------------------------------------------- clip
// A layer with learning_rate=0 never moves, so its gradient is no part of the
// norm (torch leaves out parameters that need no gradient). The recurrent
// layers do not use their own learning_rate: their sub-layers train at the rate
// of the net.
static int frozen(const layer *l)
{
    return l->learning_rate_scale == 0 && l->type != RNN && l->type != GRU && l->type != LSTM && l->type != CRNN;
}

double grad_norm_network(network *net)
{
    layer_tensor t[LAYER_TENSOR_MAX];
    double sum = 0, batch = (double)net->batch*net->subdivisions;
    int i, k;
    for(i = 0; i < net->n; ++i){
        int nt;
        if(frozen(&net->layers[i])) continue;
        nt = layer_tensors(&net->layers[i], t, LAYER_TENSOR_MAX);
        for(k = 0; k < nt; ++k){
            size_t j;
            if(!t[k].g) continue;
#ifdef GPU
            if(net->gpu_index >= 0){
                cuda_set_device(net->gpu_index);
                sum += sumsq_gpu(t[k].g_gpu, (int)t[k].n);
                continue;
            }
#endif
            for(j = 0; j < t[k].n; ++j) sum += (double)t[k].g[j]*t[k].g[j];
        }
    }
    return sqrt(sum)/batch;
}

void clip_gradients(network *net)
{
    layer_tensor t[LAYER_TENSOR_MAX];
    double c = net->grad_norm_clip, norm, coef;
    int i, k;
    if(!(c > 0)) return;
    norm = grad_norm_network(net);
    coef = c/(norm + 1e-6);
    if(!(coef < 1)) return;
    for(i = 0; i < net->n; ++i){
        int nt = layer_tensors(&net->layers[i], t, LAYER_TENSOR_MAX);
        for(k = 0; k < nt; ++k){
            if(!t[k].g) continue;
#ifdef GPU
            if(net->gpu_index >= 0){
                scal_gpu((int)t[k].n, (float)coef, t[k].g_gpu, 1);
                continue;
            }
#endif
            scal_cpu((int)t[k].n, (float)coef, t[k].g, 1);
        }
    }
}

// ---------------------------------------------------------------- ema
void ema_reset(network *net)
{
    layer_tensor t[LAYER_TENSOR_MAX];
    int i, k;
    if(!(net->ema > 0)) return;
#ifdef GPU
    if(net->gpu_index >= 0) cuda_set_device(net->gpu_index);
#endif
    for(i = 0; i < net->n; ++i){
        layer *l = &net->layers[i];
        int nt = layer_tensors(l, t, LAYER_TENSOR_MAX);
        if(!nt) continue;
        if(!l->ema) l->ema = calloc(nt + 1, sizeof(float *));
#ifdef GPU
        if(net->gpu_index >= 0 && !l->ema_gpu) l->ema_gpu = calloc(nt + 1, sizeof(float *));
#endif
        for(k = 0; k < nt; ++k){
#ifdef GPU
            if(net->gpu_index >= 0){
                if(!l->ema_gpu[k]) l->ema_gpu[k] = cuda_make_array(0, t[k].n);
                copy_gpu((int)t[k].n, t[k].p_gpu, 1, l->ema_gpu[k], 1);
                continue;
            }
#endif
            if(!l->ema[k]) l->ema[k] = calloc(t[k].n, sizeof(float));
            memcpy(l->ema[k], t[k].p, t[k].n*sizeof(float));
        }
    }
}

void ema_update(network *net)
{
    layer_tensor t[LAYER_TENSOR_MAX];
    float e = net->ema, keep = 1.f - e;
    int i, k;
    if(!(e > 0)) return;
    for(i = 0; i < net->n; ++i){
        layer *l = &net->layers[i];
        int nt;
        if(!l->ema) continue;
        nt = layer_tensors(l, t, LAYER_TENSOR_MAX);
        for(k = 0; k < nt; ++k){
            size_t j;
            // average only the learned parameters. g == 0 marks a tensor that is saved but not
            // learned -- the batch-norm running statistics (rolling_mean, rolling_variance). They
            // start at 0 and are a statistic of the live weights, not a parameter: an EMA of one
            // under a slow decay (ema=0.9999) lags far behind for thousands of steps, so the copy
            // ema_swap leaves in the weights file would be a few percent of the true variance and
            // inference batch norm would divide by sqrt(~0) and blow up. Keep the live statistics.
            if(!t[k].g) continue;
#ifdef GPU
            if(net->gpu_index >= 0){
                scal_gpu((int)t[k].n, e, l->ema_gpu[k], 1);
                axpy_gpu((int)t[k].n, keep, t[k].p_gpu, 1, l->ema_gpu[k], 1);
                continue;
            }
#endif
            for(j = 0; j < t[k].n; ++j) l->ema[k][j] = e*l->ema[k][j] + keep*t[k].p[j];
        }
    }
}

void ema_swap(network *net)
{
    layer_tensor t[LAYER_TENSOR_MAX];
    int i, k;
    if(!(net->ema > 0)) error("ema_swap: ema is 0");
#ifdef GPU
    if(net->gpu_index >= 0) cuda_set_device(net->gpu_index);
#endif
    for(i = 0; i < net->n; ++i){
        layer *l = &net->layers[i];
        int nt;
        if(!l->ema) continue;
        nt = layer_tensors(l, t, LAYER_TENSOR_MAX);
        for(k = 0; k < nt; ++k){
            size_t j;
            // swap the learned parameters only; the batch-norm running statistics (g == 0) stay at
            // their live values, so the weights file this exposes carries correct inference stats
            // (see ema_update). The shadow slot for them is allocated by ema_reset and left unused.
            if(!t[k].g) continue;
#ifdef GPU
            if(net->gpu_index >= 0){
                swap_gpu((int)t[k].n, t[k].p_gpu, l->ema_gpu[k]);
                continue;
            }
#endif
            for(j = 0; j < t[k].n; ++j){
                float x = t[k].p[j];
                t[k].p[j] = l->ema[k][j];
                l->ema[k][j] = x;
            }
        }
    }
}

void free_layer_ema(layer *l)
{
    layer_tensor t[LAYER_TENSOR_MAX];
    int nt, k;
    if(!l->ema
#ifdef GPU
       && !l->ema_gpu
#endif
       ) return;
    nt = layer_tensors(l, t, LAYER_TENSOR_MAX);
    for(k = 0; k < nt; ++k){
        if(l->ema) free(l->ema[k]);
#ifdef GPU
        if(l->ema_gpu && l->ema_gpu[k]) cuda_free(l->ema_gpu[k]);
#endif
    }
    free(l->ema);
#ifdef GPU
    free(l->ema_gpu);
#endif
}
