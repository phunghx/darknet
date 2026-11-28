#include "activations.h"
#include "blas.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

char *get_activation_string(ACTIVATION a)
{
    switch(a){
        case LOGISTIC:
            return "logistic";
        case LOGGY:
            return "loggy";
        case RELU:
            return "relu";
        case ELU:
            return "elu";
        case SELU:
            return "selu";
        case RELIE:
            return "relie";
        case RAMP:
            return "ramp";
        case LINEAR:
            return "linear";
        case TANH:
            return "tanh";
        case PLSE:
            return "plse";
        case LEAKY:
            return "leaky";
        case STAIR:
            return "stair";
        case HARDTAN:
            return "hardtan";
        case LHTAN:
            return "lhtan";
        case GELU:
            return "gelu";
        case GELU_TANH:
            return "gelu_tanh";
        case SILU:
            return "silu";
        case MISH:
            return "mish";
        default:
            break;
    }
    return "relu";
}

ACTIVATION get_activation(char *s)
{
    if (strcmp(s, "logistic")==0) return LOGISTIC;
    if (strcmp(s, "loggy")==0) return LOGGY;
    if (strcmp(s, "relu")==0) return RELU;
    if (strcmp(s, "elu")==0) return ELU;
    if (strcmp(s, "selu")==0) return SELU;
    if (strcmp(s, "relie")==0) return RELIE;
    if (strcmp(s, "plse")==0) return PLSE;
    if (strcmp(s, "hardtan")==0) return HARDTAN;
    if (strcmp(s, "lhtan")==0) return LHTAN;
    if (strcmp(s, "linear")==0) return LINEAR;
    if (strcmp(s, "ramp")==0) return RAMP;
    if (strcmp(s, "leaky")==0) return LEAKY;
    if (strcmp(s, "tanh")==0) return TANH;
    if (strcmp(s, "stair")==0) return STAIR;
    if (strcmp(s, "gelu")==0) return GELU;
    if (strcmp(s, "gelu_tanh")==0) return GELU_TANH;
    if (strcmp(s, "silu")==0 || strcmp(s, "swish")==0) return SILU;
    if (strcmp(s, "mish")==0) return MISH;
    fprintf(stderr, "Couldn't find activation function %s, going with ReLU\n", s);
    return RELU;
}

float activate(float x, ACTIVATION a)
{
    switch(a){
        case LINEAR:
            return linear_activate(x);
        case LOGISTIC:
            return logistic_activate(x);
        case LOGGY:
            return loggy_activate(x);
        case RELU:
            return relu_activate(x);
        case ELU:
            return elu_activate(x);
        case SELU:
            return selu_activate(x);
        case RELIE:
            return relie_activate(x);
        case RAMP:
            return ramp_activate(x);
        case LEAKY:
            return leaky_activate(x);
        case TANH:
            return tanh_activate(x);
        case PLSE:
            return plse_activate(x);
        case STAIR:
            return stair_activate(x);
        case HARDTAN:
            return hardtan_activate(x);
        case LHTAN:
            return lhtan_activate(x);
        case GELU:
            return gelu_activate(x);
        case GELU_TANH:
            return gelu_tanh_activate(x);
        case SILU:
            return silu_activate(x);
        case MISH:
            return mish_activate(x);
    }
    return 0;
}

void activate_array(float *x, const int n, const ACTIVATION a)
{
    int i;
    for(i = 0; i < n; ++i){
        x[i] = activate(x[i], a);
    }
}

float gradient(float x, ACTIVATION a)
{
    switch(a){
        case LINEAR:
            return linear_gradient(x);
        case LOGISTIC:
            return logistic_gradient(x);
        case LOGGY:
            return loggy_gradient(x);
        case RELU:
            return relu_gradient(x);
        case ELU:
            return elu_gradient(x);
        case SELU:
            return selu_gradient(x);
        case RELIE:
            return relie_gradient(x);
        case RAMP:
            return ramp_gradient(x);
        case LEAKY:
            return leaky_gradient(x);
        case TANH:
            return tanh_gradient(x);
        case PLSE:
            return plse_gradient(x);
        case STAIR:
            return stair_gradient(x);
        case HARDTAN:
            return hardtan_gradient(x);
        case LHTAN:
            return lhtan_gradient(x);
        case GELU:
        case GELU_TANH:
        case SILU:
        case MISH:
            error("gradient: this activation needs the pre-activation (gradient_preact)");
    }
    return 0;
}

void gradient_array(const float *x, const int n, const ACTIVATION a, float *delta)
{
    int i;
    if(activation_uses_preact(a)) error("gradient_array: this activation needs the pre-activation (gradient_preact_array)");
    for(i = 0; i < n; ++i){
        delta[i] *= gradient(x[i], a);
    }
} 

int activation_uses_preact(ACTIVATION a)
{
    return a == GELU || a == GELU_TANH || a == SILU || a == MISH;
}

float gradient_preact(float z, ACTIVATION a)
{
    switch(a){
        case GELU:
            return gelu_gradient_preact(z);
        case GELU_TANH:
            return gelu_tanh_gradient_preact(z);
        case SILU:
            return silu_gradient_preact(z);
        case MISH:
            return mish_gradient_preact(z);
        default:
            break;
    }
    error("gradient_preact: this activation has no pre-activation gradient (gradient)");
    return 0;
}

void gradient_preact_array(float *z, const int n, const ACTIVATION a, float *delta)
{
    int i;
    if(!activation_uses_preact(a)) error("gradient_preact_array: this activation has no pre-activation gradient (gradient_array)");
    for(i = 0; i < n; ++i){
        delta[i] *= gradient_preact(z[i], a);
    }
}

void activation_alloc_preact(layer *l)
{
    if(!activation_uses_preact(l->activation)) return;
    size_t n = (size_t)l->batch*l->outputs;
    free(l->preact);
    l->preact = calloc(n, sizeof(float));
    if(!l->preact) error("activation_alloc_preact: out of memory");
#ifdef GPU
    if(l->output_gpu){
        if(l->preact_gpu) cuda_free(l->preact_gpu);
        l->preact_gpu = cuda_make_array(l->preact, n);
    }
#endif
}

void activate_layer_output(layer l)
{
    int n = l.outputs*l.batch;
    if(l.preact) copy_cpu(n, l.output, 1, l.preact, 1);
    activate_array(l.output, n, l.activation);
}

// a new activation without the buffer ends in gradient_array's error, never in a
// derivative taken from the output
void gradient_layer_delta(layer l)
{
    int n = l.outputs*l.batch;
    if(l.preact) gradient_preact_array(l.preact, n, l.activation, l.delta);
    else gradient_array(l.output, n, l.activation, l.delta);
}

#ifdef GPU
void activate_layer_output_gpu(layer l)
{
    int n = l.outputs*l.batch;
    if(l.preact_gpu) copy_gpu(n, l.output_gpu, 1, l.preact_gpu, 1);
    activate_array_gpu(l.output_gpu, n, l.activation);
}

void gradient_layer_delta_gpu(layer l)
{
    int n = l.outputs*l.batch;
    if(l.preact_gpu) gradient_preact_array_gpu(l.preact_gpu, n, l.activation, l.delta_gpu);
    else gradient_array_gpu(l.output_gpu, n, l.activation, l.delta_gpu);
}
#endif

