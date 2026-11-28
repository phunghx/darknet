#ifndef ACTIVATIONS_H
#define ACTIVATIONS_H
#include "darknet.h"
#include "cuda.h"
#include "math.h"

ACTIVATION get_activation(char *s);

char *get_activation_string(ACTIVATION a);
float activate(float x, ACTIVATION a);
float gradient(float x, ACTIVATION a);
void gradient_array(const float *x, const int n, const ACTIVATION a, float *delta);
void activate_array(float *x, const int n, const ACTIVATION a);

// GELU, GELU_TANH, SILU and MISH: the output does not determine the derivative,
// so their gradient takes the pre-activation z. A [convolutional], [connected],
// [shortcut] or [activation] layer keeps it in l.preact. gradient() and its
// array forms refuse these four; the preact functions refuse every other one.
int activation_uses_preact(ACTIVATION a);
float gradient_preact(float z, ACTIVATION a);
void gradient_preact_array(float *z, const int n, const ACTIVATION a, float *delta);
// (Re)allocates l->preact, batch*outputs values, when l->activation is one of the
// four (l->preact_gpu too if the layer has l->output_gpu); else does nothing.
void activation_alloc_preact(layer *l);
// Forward: keeps l.output in l.preact (when there is one), then activates it.
void activate_layer_output(layer l);
// Backward: multiplies l.delta by the derivative of the layer's activation.
void gradient_layer_delta(layer l);

#ifdef GPU
void activate_array_gpu(float *x, int n, ACTIVATION a);
void gradient_array_gpu(float *x, int n, ACTIVATION a, float *delta);
void gradient_preact_array_gpu(float *z, int n, ACTIVATION a, float *delta);
void activate_layer_output_gpu(layer l);
void gradient_layer_delta_gpu(layer l);
#endif

static inline float stair_activate(float x)
{
    int n = floor(x);
    if (n%2 == 0) return floor(x/2.);
    else return (x - n) + floor(x/2.);
}
static inline float hardtan_activate(float x)
{
    if (x < -1) return -1;
    if (x > 1) return 1;
    return x;
}
static inline float linear_activate(float x){return x;}
static inline float logistic_activate(float x){return 1./(1. + exp(-x));}
static inline float loggy_activate(float x){return 2./(1. + exp(-x)) - 1;}
static inline float relu_activate(float x){return x*(x>0);}
static inline float elu_activate(float x){return (x >= 0)*x + (x < 0)*(exp(x)-1);}
static inline float selu_activate(float x){return (x >= 0)*1.0507*x + (x < 0)*1.0507*1.6732*(exp(x)-1);}
static inline float relie_activate(float x){return (x>0) ? x : .01*x;}
static inline float ramp_activate(float x){return x*(x>0)+.1*x;}
static inline float leaky_activate(float x){return (x>0) ? x : .1*x;}
static inline float tanh_activate(float x){return (exp(2*x)-1)/(exp(2*x)+1);}
static inline float plse_activate(float x)
{
    if(x < -4) return .01 * (x + 4);
    if(x > 4)  return .01 * (x - 4) + 1;
    return .125*x + .5;
}

static inline float lhtan_activate(float x)
{
    if(x < 0) return .001*x;
    if(x > 1) return .001*(x-1) + 1;
    return x;
}
static inline float lhtan_gradient(float x)
{
    if(x > 0 && x < 1) return 1;
    return .001;
}

static inline float hardtan_gradient(float x)
{
    if (x > -1 && x < 1) return 1;
    return 0;
}
static inline float linear_gradient(float x){return 1;}
static inline float logistic_gradient(float x){return (1-x)*x;}
static inline float loggy_gradient(float x)
{
    float y = (x+1.)/2.;
    return 2*(1-y)*y;
}
static inline float stair_gradient(float x)
{
    if (floor(x) == x) return 0;
    return 1;
}
static inline float relu_gradient(float x){return (x>0);}
static inline float elu_gradient(float x){return (x >= 0) + (x < 0)*(x + 1);}
static inline float selu_gradient(float x){return (x >= 0)*1.0507 + (x < 0)*(x + 1.0507*1.6732);}
static inline float relie_gradient(float x){return (x>0) ? 1 : .01;}
static inline float ramp_gradient(float x){return (x>0)+.1;}
static inline float leaky_gradient(float x){return (x>0) ? 1 : .1;}
static inline float tanh_gradient(float x){return 1-x*x;}
static inline float plse_gradient(float x){return (x < 0 || x > 1) ? .01 : .125;}

// gelu, gelu_tanh, silu, mish: value, and derivative at the pre-activation, in
// forms without cancellation or overflow (the _kernel twins are in
// activation_kernels.cu).

// 1/(1 + exp(-x)), exponentiating only numbers <= 0
static inline float stable_sigmoid(float x)
{
    if(x >= 0) return 1.f/(1.f + expf(-x));
    float e = expf(x);
    return e/(1.f + e);
}
// log(1 + exp(x))
static inline float softplus_activate(float x)
{
    if(x > 0) return x + log1pf(expf(-x));
    return log1pf(expf(x));
}
// x Phi(x), Phi the normal distribution function erfc(-x/sqrt 2)/2
static inline float gelu_activate(float x){return .5f*x*erfcf(-x*.70710678118654752f);}
static inline float gelu_gradient_preact(float z)
{
    // Phi(z) + z phi(z), phi the normal density
    return .5f*erfcf(-z*.70710678118654752f) + z*.39894228040143268f*expf(-.5f*z*z);
}
// x (1 + tanh u)/2 = x sigmoid(2u), u = sqrt(2/pi) (x + 0.044715 x^3)
static inline float gelu_tanh_activate(float x)
{
    return x*stable_sigmoid(1.5957691216057308f*(x + .044715f*x*x*x));
}
static inline float gelu_tanh_gradient_preact(float z)
{
    float s = 1.5957691216057308f*(z + .044715f*z*z*z);
    float ds = 1.5957691216057308f*(1.f + 3.f*.044715f*z*z);
    float p = stable_sigmoid(s);
    return p + z*p*stable_sigmoid(-s)*ds;
}
static inline float silu_activate(float x){return x*stable_sigmoid(x);}
static inline float silu_gradient_preact(float z){return stable_sigmoid(z)*(1.f + z*stable_sigmoid(-z));}
static inline float mish_activate(float x){return x*tanhf(softplus_activate(x));}
static inline float mish_gradient_preact(float z)
{
    // tanh s + z sech^2(s) sigmoid(z), s = softplus(z); sech^2 s = 4e/(1 + e)^2
    // with e = exp(-2s), which avoids the difference 1 - tanh^2 s
    float s = softplus_activate(z);
    float e = expf(-2.f*s);
    return tanhf(s) + z*stable_sigmoid(z)*4.f*e/((1.f + e)*(1.f + e));
}

#endif

