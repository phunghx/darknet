// Shared test harness: the row table, the deterministic fill, the loader and
// the comparators used by gradcheck.c, parity.c and golden.c (the Makefile
// compiles each tests/*.c on its own, so the shared code lives in this header).
//
// A new layer is one cfg in tests/cfg/ plus one row in h_rows below.
//
// Everything here is static inline: a test that uses a subset compiles
// warning-free with -Wall.
#ifndef TESTS_HARNESS_H
#define TESTS_HARNESS_H

#include "darknet.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define H_GRAD   1   // gradcheck: finite differences against backward
#define H_PARITY 2   // parity: CPU path against GPU path (GPU build only)
#define H_GOLDEN 4   // golden: frozen forward output
// parity compares the forward pass only (per-layer output and the delta that
// forward builds); no backward, input-delta or weight-update comparison. Set on
// [region]: upstream backward_region_layer (src/region_layer.c) is a no-op on
// the CPU, its body is commented out, while backward_region_layer_gpu
// back-propagates, so the two cannot agree after backward. The CPU function is
// not patched (YOLOv2 training is out of scope for M1a).
#define H_FWD_ONLY 8

// How a row defines its loss.
//   H_L2    half the sum of (output - target)^2; the harness sets the last delta
//   H_XENT  the softmax layer's own cross entropy, -sum t ln p
//   H_OWN   the layer builds its loss in forward ([yolo], [region]); no GRAD
typedef enum { H_L2, H_XENT, H_OWN } h_loss;

typedef struct {
    const char *name;
    const char *cfg;
    int flags;
    h_loss loss;
    float eps;      // gradcheck step, 0 = default 1e-2
    float eps_in;   // gradcheck step of the input tensor, 0 = eps
    int resize_w;   // h_load resizes the net to this width before filling, 0 = no
} h_row;

// Batch norm and parity: the CPU normalises with the unbiased variance
// (n - 1), cuDNN with the biased one (n), so a CPU and a GPU batch-norm layer
// differ by about 1 / (2 n) in train mode (n = batch * out_h * out_w). The
// parity tolerance is 1e-4, so parity needs n >= 16384, and the finite
// differences of gradcheck need a small n (the float rounding of the mean and
// variance sums grows with n and drowns the input gradients). The batch-norm
// rows therefore come twice: conv_bn_* with a small n for GRAD, conv_bn_big
// with a large n for PARITY. Even at a small n the input gradient of a
// batch-norm row is noisy at the default step (the mean and variance sums of
// the whole batch move with every input element); a step of 0.03 on the input
// tensor only (eps_in) makes it pass, while the weights keep 0.01 (their
// truncation error grows with eps squared).
static const h_row h_rows[] = {
    {"conv_leaky_s1p1",     "tests/cfg/conv_leaky_s1p1.cfg",     H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"conv_linear_s2p0",    "tests/cfg/conv_linear_s2p0.cfg",    H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"conv_bn_leaky_s1p1",  "tests/cfg/conv_bn_leaky_s1p1.cfg",  H_GRAD|H_GOLDEN,         H_L2,   0, 0.03f},
    {"conv_bn_linear_s2p1", "tests/cfg/conv_bn_linear_s2p1.cfg", H_GRAD|H_GOLDEN,         H_L2,   0, 0.03f},
    {"conv_bn_big",         "tests/cfg/conv_bn_big.cfg",         H_PARITY|H_GOLDEN,       H_L2,   0},
    {"connected",           "tests/cfg/connected.cfg",           H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"maxpool",             "tests/cfg/maxpool.cfg",             H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"avgpool",             "tests/cfg/avgpool.cfg",             H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"route1",              "tests/cfg/route1.cfg",              H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"route2",              "tests/cfg/route2.cfg",              H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"shortcut",            "tests/cfg/shortcut.cfg",            H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"upsample",            "tests/cfg/upsample.cfg",            H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"softmax",             "tests/cfg/softmax.cfg",             H_GRAD|H_PARITY|H_GOLDEN, H_XENT, 0},
    {"connected_softmax",   "tests/cfg/connected_softmax.cfg",   H_GRAD|H_PARITY|H_GOLDEN, H_XENT, 0},
    {"yolo",                "tests/cfg/yolo.cfg",                H_PARITY|H_GOLDEN,        H_OWN,  0},
    {"region",              "tests/cfg/region.cfg",              H_PARITY|H_FWD_ONLY|H_GOLDEN, H_OWN, 0},
    // M1b: rectangular, per-axis strided and dilated convolution. conv_bn_dil_1x7
    // (small n, GRAD) and conv_bn_dil_big (n = 4 * 4096 = 16384, PARITY) split the
    // batch-norm rows as conv_bn_leaky_s1p1 and conv_bn_big do, for the reason above.
    {"conv_1x7_pw3",        "tests/cfg/conv_1x7_pw3.cfg",        H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"conv_7x1_ph3",        "tests/cfg/conv_7x1_ph3.cfg",        H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"conv_dil2_3x3",       "tests/cfg/conv_dil2_3x3.cfg",       H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"conv_dil_mixed",      "tests/cfg/conv_dil_mixed.cfg",      H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"conv_stride_w2",      "tests/cfg/conv_stride_w2.cfg",      H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"conv_bn_dil_1x7",     "tests/cfg/conv_bn_dil_1x7.cfg",     H_GRAD|H_GOLDEN,         H_L2,   0, 0.03f},
    {"conv_bn_dil_big",     "tests/cfg/conv_bn_dil_big.cfg",     H_PARITY|H_GOLDEN,       H_L2,   0},
    // Found by the M1b review: groups > 1 with dilation, a 1x1 kernel padded on one axis, valid 1xK / Kx1 kernels.
    {"conv_groups_dil",     "tests/cfg/conv_groups_dil.cfg",     H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"conv_1x1_padw",       "tests/cfg/conv_1x1_padw.cfg",       H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"conv_1x3_valid",      "tests/cfg/conv_1x3_valid.cfg",      H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    // M1c: gelu, gelu_tanh, silu and mish behind [convolutional], [connected],
    // [shortcut] and [activation], whose backward uses the pre-activation, and
    // [layernorm] (rms 0 and 1). The act_fc_* deltas stay inside [-1, 1], where
    // the GPU [connected] backward clips them.
    {"act_conv_gelu",       "tests/cfg/act_conv_gelu.cfg",       H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"act_conv_gelu_tanh",  "tests/cfg/act_conv_gelu_tanh.cfg",  H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"act_conv_silu",       "tests/cfg/act_conv_silu.cfg",       H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"act_conv_mish",       "tests/cfg/act_conv_mish.cfg",       H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"act_fc_gelu",         "tests/cfg/act_fc_gelu.cfg",         H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"act_fc_gelu_tanh",    "tests/cfg/act_fc_gelu_tanh.cfg",    H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"act_fc_silu",         "tests/cfg/act_fc_silu.cfg",         H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"act_fc_mish",         "tests/cfg/act_fc_mish.cfg",         H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"act_shortcut_mish",   "tests/cfg/act_shortcut_mish.cfg",   H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"act_layer_gelu",      "tests/cfg/act_layer_gelu.cfg",      H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"conv_bn_silu",        "tests/cfg/conv_bn_silu.cfg",        H_GRAD|H_GOLDEN,         H_L2,   0, 0.03f},
    {"conv_bn_silu_big",    "tests/cfg/conv_bn_silu_big.cfg",    H_PARITY|H_GOLDEN,       H_L2,   0},
    {"ln_2d",               "tests/cfg/ln_2d.cfg",               H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"rms_2d",              "tests/cfg/rms_2d.cfg",              H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"ln_1d",               "tests/cfg/ln_1d.cfg",               H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"rms_1d",              "tests/cfg/rms_1d.cfg",              H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"ln_residual",         "tests/cfg/ln_residual.cfg",         H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
    {"ln_resize",           "tests/cfg/ln_resize.cfg",           H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0, 0, 20},
    // a [shortcut] around a 1x1 convolution (tests/accum.c asks every layer)
    {"res_conv1x1",         "tests/cfg/res_conv1x1.cfg",         H_GRAD|H_PARITY|H_GOLDEN, H_L2,   0},
};
#define H_NROWS ((int)(sizeof(h_rows) / sizeof(h_rows[0])))

static inline float h_eps(const h_row *r)
{
    return r->eps > 0 ? r->eps : 1e-2f;
}

static inline float h_eps_in(const h_row *r)
{
    return r->eps_in > 0 ? r->eps_in : h_eps(r);
}

// ---------------------------------------------------------------- fill
// Integer hash in, float out: the same bits on every machine and every libc.
// No rand(), no libm in h_fill (h_fill_params takes one sqrt per layer, which
// IEEE rounds exactly everywhere).

static inline uint32_t h_hash(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

static inline uint32_t h_seed(const char *s, uint32_t extra)
{
    uint32_t h = 2166136261U;
    for (; *s; ++s) h = (h ^ (uint32_t)(unsigned char)*s) * 16777619U;
    return h_hash(h ^ (extra * 0x9e3779b9U));
}

// a[i] in [-amp, amp): the top 24 bits of the hash scaled by a power of two.
static inline void h_fill(float *a, size_t n, uint32_t seed, float amp)
{
    size_t i;
    for (i = 0; i < n; ++i) {
        uint32_t h = h_hash(seed + (uint32_t)i * 0x9e3779b9U);
        float u = (float)(h >> 8) * (1.0f / 8388608.0f) - 1.0f;
        a[i] = amp * u;
    }
}

// a[i] in [centre - amp, centre + amp)
static inline void h_fill_around(float *a, size_t n, uint32_t seed, float centre, float amp)
{
    size_t i;
    h_fill(a, n, seed, amp);
    for (i = 0; i < n; ++i) a[i] = centre + a[i];
}

// `planes` planes of `n` values, each a pseudo-random permutation of 0..n-1
// scaled by `gap`: every two values of a plane differ by at least `gap`.
static inline void h_fill_gapped(float *a, size_t n, size_t planes, float gap, uint32_t seed)
{
    size_t p, i;
    for (p = 0; p < planes; ++p) {
        float *x = a + p * n;
        for (i = 0; i < n; ++i) x[i] = (float)i;
        for (i = n - 1; i > 0; --i) {
            size_t j = h_hash(seed + (uint32_t)(p * n + i) * 0x9e3779b9U) % (i + 1);
            float tmp = x[i];
            x[i] = x[j];
            x[j] = tmp;
        }
        for (i = 0; i < n; ++i) x[i] = (x[i] - 0.5f * (float)(n - 1)) * gap;
    }
}

// Finiteness by bit pattern: -Ofast lets the compiler assume isnan() is false.
static inline int h_finite(float x)
{
    uint32_t b;
    memcpy(&b, &x, sizeof b);
    return (b & 0x7f800000U) != 0x7f800000U;
}

static inline int h_finited(double x)
{
    uint64_t b;
    memcpy(&b, &x, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

// Odd stride that picks at most m of n elements; odd so that the picks walk
// across the rows of an image (a power-of-two stride would stay in one column).
static inline size_t h_stride(size_t n, size_t m)
{
    size_t s = m ? n / m : 1;
    if (s > 1 && (s & 1) == 0) --s;
    return s ? s : 1;
}

static inline size_t h_picks(size_t n, size_t m)
{
    size_t s = h_stride(n, m);
    size_t c = (n + s - 1) / s;
    return c < m ? c : m;
}

// Gradcheck sampling (golden.c keeps h_stride/h_picks: its files are frozen).
// A tensor of at most H_FULL elements is checked whole. A larger one gets m
// picks, one per equal stratum of the tensor, the element inside the stratum
// chosen by a hash, so the picks span the whole tensor and cannot line up with
// a power-of-two layout.
#define H_FULL 400

static inline size_t h_spread_count(size_t n, size_t m)
{
    if (n <= H_FULL) return n;
    return n < m ? n : m;
}

static inline size_t h_spread_idx(size_t n, size_t count, size_t k)
{
    size_t lo, hi;
    if (count >= n) return k;
    lo = k * n / count;
    hi = (k + 1) * n / count;   // non-empty: count < n
    return lo + h_hash((uint32_t)k * 0x9e3779b9U + 12345U) % (hi - lo);
}

// ---------------------------------------------------------------- tensors
// The learnable and saved tensors of a layer, in the order save_weights
// writes them. g is the gradient buffer (darknet stores the negative gradient
// there, `weights += lr * weight_updates`), NULL for tensors that are saved
// but not learned.

typedef struct {
    const char *name;
    float *p;
    float *g;
    size_t n;
} h_tensor;

#define H_MAXT 8

static inline int h_tensors(const layer *l, h_tensor *t)
{
    int k = 0;
    if (l->type == CONVOLUTIONAL) {
        size_t n = (size_t)l->n;
        t[k++] = (h_tensor){"biases", l->biases, l->bias_updates, n};
        if (l->batch_normalize) {
            t[k++] = (h_tensor){"scales", l->scales, l->scale_updates, n};
            t[k++] = (h_tensor){"rolling_mean", l->rolling_mean, 0, n};
            t[k++] = (h_tensor){"rolling_variance", l->rolling_variance, 0, n};
        }
        t[k++] = (h_tensor){"weights", l->weights, l->weight_updates, (size_t)l->nweights};
    } else if (l->type == CONNECTED) {
        size_t n = (size_t)l->outputs;
        t[k++] = (h_tensor){"biases", l->biases, l->bias_updates, n};
        t[k++] = (h_tensor){"weights", l->weights, l->weight_updates, (size_t)l->outputs * (size_t)l->inputs};
        if (l->batch_normalize) {
            t[k++] = (h_tensor){"scales", l->scales, l->scale_updates, n};
            t[k++] = (h_tensor){"rolling_mean", l->rolling_mean, 0, n};
            t[k++] = (h_tensor){"rolling_variance", l->rolling_variance, 0, n};
        }
    } else if (l->type == LAYERNORM) {
        // rms keeps beta in the weights file but never uses or learns it
        size_t n = (size_t)l->c;
        t[k++] = (h_tensor){"biases", l->biases, l->rms ? 0 : l->bias_updates, n};
        t[k++] = (h_tensor){"scales", l->scales, l->scale_updates, n};
    } else if (l->type == BATCHNORM) {
        size_t n = (size_t)l->c;
        t[k++] = (h_tensor){"biases", l->biases, l->bias_updates, n};
        t[k++] = (h_tensor){"scales", l->scales, l->scale_updates, n};
        t[k++] = (h_tensor){"rolling_mean", l->rolling_mean, 0, n};
        t[k++] = (h_tensor){"rolling_variance", l->rolling_variance, 0, n};
    }
    return k;
}

// A leaky shortcut sums two layers' outputs and applies the kink to the sum, so
// both must carry the large bias of h_fill_params.
static inline int h_feeds_leaky_shortcut(const network *net, int i)
{
    int j;
    for (j = i + 1; j < net->n; ++j) {
        const layer *s = &net->layers[j];
        if (s->type == SHORTCUT && s->activation == LEAKY && (j - 1 == i || s->index == i)) return 1;
    }
    return 0;
}

// The activations whose gradient needs the pre-activation (listed here, not
// asked of the library).
static inline int h_new_activation(ACTIVATION a)
{
    return a == GELU || a == GELU_TANH || a == SILU || a == MISH;
}

// 1 when layer i's output enters the pre-activation of such an activation: its
// own, that of an [activation] layer behind it, or that of a [shortcut] that
// sums it.
static inline int h_feeds_new_activation(const network *net, int i)
{
    const layer *l = &net->layers[i];
    int j;
    if ((l->type == CONVOLUTIONAL || l->type == CONNECTED) && h_new_activation(l->activation)) return 1;
    if (i + 1 < net->n && net->layers[i + 1].type == ACTIVE && h_new_activation(net->layers[i + 1].activation)) return 1;
    for (j = i + 1; j < net->n; ++j) {
        const layer *s = &net->layers[j];
        if (s->type == SHORTCUT && h_new_activation(s->activation) && (j - 1 == i || s->index == i)) return 1;
    }
    return 0;
}

// Every saved parameter, batch-norm statistics included, from the hash.
//
// The values keep every leaky-relu pre-activation far from its kink. Where a
// leaky relu follows, each output channel gets a bias of +-3.5 (+-6 behind a
// batch norm) and weights small enough that the data-dependent part of the
// pre-activation has a standard deviation of about 0.4, so it stays within
// 6 sigma = 2.4 of the bias. A step of 1e-2 in gradcheck, or the 1e-4
// difference between CPU and GPU in parity, then never moves a value across
// the kink, which would otherwise break finite differences and flip a
// derivative between 1 and 0.1. Both signs are used, so both branches of the
// leaky relu are exercised. Layers without a leaky relu after them (the last
// layer, the layer in front of a [yolo], [region] or [softmax]) get a bias of
// +-0.3, which keeps logistic and softmax inputs out of saturation.
//
// The weight scale needs the mean square m of the layer's input: the net input
// has m = 1/3, and each later layer's m is estimated from the layers before it
// (ms[]); the estimate only has to be right within a factor of two, and
// gradcheck measures the real margin and fails when it is too small.
// Batch-norm layers take unit-scale weights instead: their output is divided
// by sqrt(var + eps) on the GPU and by sqrt(var) + eps on the CPU, and the two
// agree only when var >> 1e-5 (the input of such a layer must vary across the
// batch and the image).
//
// A layer that feeds a gelu, silu or mish gets a bias of +-1, so that their
// pre-activations lie on both sides of zero, where all four differ from linear.
// [layernorm] takes gamma in 0.75 +- 0.25 and a non-zero beta (also with rms,
// which must ignore it).
static inline void h_fill_params(network *net, const h_row *r)
{
    double ms[64];
    int i, k, j;
    if (net->n > 64) {
        fprintf(stderr, "h_fill_params: %s has %d layers, the limit is 64\n", r->name, net->n);
        exit(2);
    }
    for (i = 0; i < net->n; ++i) {
        layer *l = &net->layers[i];
        double m_in = i == 0 ? 1.0 / 3.0 : ms[i - 1];
        double act = l->activation == LEAKY ? 0.505 : 1.0;
        ms[i] = m_in;
        if (l->type == CONVOLUTIONAL || l->type == CONNECTED || l->type == LAYERNORM) {
            h_tensor t[H_MAXT];
            int nt = h_tensors(l, t);
            int bn = l->batch_normalize;
            int fan_in = l->type == CONVOLUTIONAL ? l->c / l->groups * l->size_h * l->size_w : l->inputs;
            int large = l->activation == LEAKY || h_feeds_leaky_shortcut(net, i);
            float wamp = bn ? 1.7f / (float)sqrt((double)fan_in) : 0.69f / (float)sqrt((double)fan_in * m_in);
            float bias = large ? (bn ? 6.0f : 3.5f) : h_feeds_new_activation(net, i) ? 1.0f : 0.3f;
            for (k = 0; k < nt; ++k) {
                uint32_t s = h_seed(r->name, (uint32_t)(i * 16 + k + 1));
                size_t q;
                if (!strcmp(t[k].name, "weights")) h_fill(t[k].p, t[k].n, s, wamp);
                else if (!strcmp(t[k].name, "biases")) {
                    h_fill(t[k].p, t[k].n, s, 0.25f);
                    for (q = 0; q < t[k].n; ++q) t[k].p[q] += (h_hash(s ^ 0x5bd1e995U ^ (uint32_t)q) & 1) ? bias : -bias;
                } else if (!strcmp(t[k].name, "scales")) h_fill_around(t[k].p, t[k].n, s, 0.75f, 0.25f);
                else if (!strcmp(t[k].name, "rolling_mean")) h_fill(t[k].p, t[k].n, s, 0.3f);
                else h_fill_around(t[k].p, t[k].n, s, 1.0f, 0.5f);   // rolling_variance
            }
            ms[i] = act * ((double)bias * bias + (bn ? 0.6 : 0.16));
            if (l->type == LAYERNORM) ms[i] = 0.6 + (l->rms ? 0.0 : (double)bias * bias);
        } else if (l->type == MAXPOOL) {
            ms[i] = 1.2 * m_in;
        } else if (l->type == UPSAMPLE) {
            ms[i] = (double)l->scale * l->scale * m_in;
        } else if (l->type == SHORTCUT) {
            double mf = ms[l->index];
            ms[i] = ((double)l->alpha * l->alpha * m_in + (double)l->beta * l->beta * mf) * act;
        } else if (l->type == ROUTE) {
            double mx = 0;
            for (j = 0; j < l->n; ++j) {
                if (ms[l->input_layers[j]] > mx) mx = ms[l->input_layers[j]];
            }
            ms[i] = mx;
        }
    }
}

// ---------------------------------------------------------------- loader
// gpu_index is a global that parse_network_cfg, save_weights and
// load_weights read; cuda_set_device overwrites it. Set it before every call.

static inline network *h_load(const h_row *r, int gpu)
{
#ifdef GPU
    if (gpu >= 0) cuda_set_device(gpu);
#endif
    gpu_index = gpu;
    network *net = parse_network_cfg((char *)r->cfg);
    gpu_index = gpu;
    if (r->resize_w) {
        resize_network(net, r->resize_w, net->h);
        gpu_index = gpu;
    }
    *net->seen = 0;
    if (gpu < 0) h_fill_params(net, r);
    return net;
}

static inline void h_save(network *net, const char *path)
{
    gpu_index = net->gpu_index;
    save_weights(net, (char *)path);
    gpu_index = net->gpu_index;
}

static inline void h_load_weights(network *net, const char *path)
{
    gpu_index = net->gpu_index;
    load_weights(net, (char *)path);
    gpu_index = net->gpu_index;
}

// The floats of a weights file written by save_weights, or NULL when the size
// does not match the net. Layout: 3 ints, one size_t (`seen`), then each
// layer's h_tensors in order.
static inline float *h_read_weights(network *net, const char *path, size_t *total)
{
    int i, k;
    size_t want = 0, hdr = 3 * sizeof(int) + sizeof(size_t);
    for (i = 0; i < net->n; ++i) {
        h_tensor t[H_MAXT];
        int nt = h_tensors(&net->layers[i], t);
        for (k = 0; k < nt; ++k) want += t[k].n;
    }
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    float *out = 0;
    if (size >= 0 && (size_t)size == hdr + want * sizeof(float)) {
        out = malloc(want * sizeof(float) + 1);
        if (fseek(f, (long)hdr, SEEK_SET) != 0 || fread(out, sizeof(float), want, f) != want) {
            free(out);
            out = 0;
        }
    }
    fclose(f);
    if (total) *total = want;
    return out;
}

// ---------------------------------------------------------------- data
static inline layer *h_last(network *net)
{
    return &net->layers[net->n - 1];
}

// The network input. A net whose first layer is a max-pool gets planes whose
// values differ by at least 5 eps, so a step of eps never changes an argmax
// (a max-pool after another layer has no such guarantee).
static inline void h_set_input(network *net, const h_row *r)
{
    size_t n = (size_t)net->inputs * net->batch;
    uint32_t s = h_seed(r->name, 0x1001);
    if (net->layers[0].type == MAXPOOL) {
        size_t plane = (size_t)net->layers[0].h * net->layers[0].w;
        h_fill_gapped(net->input, plane, n / plane, 5.0f * h_eps(r), s);
    } else {
        h_fill(net->input, n, s, 1.0f);
    }
}

// The L2 target, one value per output: the output of an untouched CPU net
// (train = 1) plus hash noise. Independent noise would make (out - t) correlate
// with the normalised activations of a batch norm, and its backward, which
// takes the variance as 1/n where the forward uses 1/(n - 1), would then show
// an error that grows with the correlation instead of a few parts in n.
static inline float *h_make_target(const h_row *r, size_t *count)
{
    network *net = h_load(r, -1);
    layer *l = h_last(net);
    size_t n = (size_t)l->outputs * l->batch, k;
    float *t = malloc(n * sizeof(float));
    net->train = 1;
    h_set_input(net, r);
    forward_network(net);
    h_fill(t, n, h_seed(r->name, 0x2002), 0.5f);
    for (k = 0; k < n; ++k) t[k] += l->output[k];
    free_network(net);
    if (count) *count = n;
    return t;
}

// net->truth. XENT: a positive distribution summing to 1 per softmax group.
// OWN: two boxes per image whose shape equals an anchor of the layer, so the
// box is matched to that anchor.
static inline void h_set_truth(network *net, const h_row *r)
{
    layer *l = h_last(net);
    int b, t, q, k;
    if (r->loss == H_XENT) {
        int m = l->inputs / l->groups;
        for (b = 0; b < l->batch; ++b) {
            for (q = 0; q < l->groups; ++q) {
                float *x = net->truth + (size_t)b * l->inputs + (size_t)q * m;
                float sum = 0;
                h_fill(x, m, h_seed(r->name, 0x3003 + (uint32_t)(b * 64 + q)), 0.5f);
                for (k = 0; k < m; ++k) {
                    x[k] += 0.6f;
                    sum += x[k];
                }
                for (k = 0; k < m; ++k) x[k] /= sum;
            }
        }
    } else if (r->loss == H_OWN) {
        int per = l->type == YOLO ? 5 : l->coords + 1;
        for (b = 0; b < net->batch; ++b) {
            for (t = 0; t < 2; ++t) {
                float *box = net->truth + (size_t)b * l->truths + (size_t)t * per;
                float u[2];
                int a = (b + t) % l->n;
                h_fill(u, 2, h_seed(r->name, 0x4004 + (uint32_t)(b * 8 + t)), 0.4f);
                box[0] = 0.5f + u[0];
                box[1] = 0.5f + u[1];
                if (l->type == YOLO) {
                    a = l->mask[a];
                    box[2] = l->biases[2 * a] / net->w;
                    box[3] = l->biases[2 * a + 1] / net->h;
                } else {
                    box[2] = l->biases[2 * a] / l->w;
                    box[3] = l->biases[2 * a + 1] / l->h;
                }
                box[per - 1] = (float)((b + t) % l->classes);
            }
        }
    }
}

// How many images have an objectness delta above zero, i.e. a truth box that
// was matched to a cell and an anchor. delta is the host copy of the layer delta.
static inline int h_matched(const layer *l, int batch, const float *delta)
{
    int per = l->type == YOLO ? 4 + 1 + l->classes : l->coords + 1 + l->classes;
    int ent = l->type == YOLO ? 4 : l->coords;
    int b, n, loc, hits = 0;
    for (b = 0; b < batch; ++b) {
        int found = 0;
        for (n = 0; n < l->n && !found; ++n) {
            for (loc = 0; loc < l->w * l->h; ++loc) {
                size_t idx = (size_t)b * l->outputs + (size_t)n * l->w * l->h * per + (size_t)ent * l->w * l->h + loc;
                if (delta[idx] > 0) {
                    found = 1;
                    break;
                }
            }
        }
        hits += found;
    }
    return hits;
}

// ---------------------------------------------------------------- loss
// The loss in double from the last layer's float output.
static inline double h_loss_value(network *net, const h_row *r, const float *target)
{
    layer *l = h_last(net);
    size_t n = (size_t)l->outputs * l->batch, k;
    double s = 0;
    if (r->loss == H_L2) {
        for (k = 0; k < n; ++k) {
            double d = (double)l->output[k] - (double)target[k];
            s += 0.5 * d * d;
        }
    } else {
        for (k = 0; k < n; ++k) {
            if (net->truth[k] > 0) s -= (double)net->truth[k] * log((double)l->output[k]);
        }
    }
    return s;
}

// ---------------------------------------------------------------- compare
static inline double h_maxabs(const float *a, size_t n)
{
    double m = 0;
    size_t i;
    for (i = 0; i < n; ++i) {
        double v = a[i] < 0 ? -(double)a[i] : (double)a[i];
        if (v > m) m = v;
    }
    return m;
}

// Parity: max|a - b| / max(max|b|, 1e-6); 1e30 when either side is not finite.
static inline double h_rel(const float *a, const float *b, size_t n)
{
    double d = 0, mb = h_maxabs(b, n);
    size_t i;
    for (i = 0; i < n; ++i) {
        double v;
        if (!h_finite(a[i]) || !h_finite(b[i])) return 1e30;
        v = (double)a[i] - (double)b[i];
        if (v < 0) v = -v;
        if (v > d) d = v;
    }
    return d / (mb > 1e-6 ? mb : 1e-6);
}

#define H_PARITY_TOL 1e-4

// Golden: |a - g| <= 1e-5 + 1e-4 |g|. The slack covers FMA contraction and
// summation order, which differ between the Mac (clang, arm64) and the
// servers (gcc, x86-64). Returns the number of elements outside it.
#define H_GOLDEN_ABS 1e-5
#define H_GOLDEN_REL 1e-4

static inline size_t h_golden_bad(const float *a, const float *g, size_t n)
{
    size_t i, bad = 0;
    for (i = 0; i < n; ++i) {
        double d, ag;
        if (!h_finite(a[i]) || !h_finite(g[i])) {
            ++bad;
            continue;
        }
        d = (double)a[i] - (double)g[i];
        if (d < 0) d = -d;
        ag = g[i] < 0 ? -(double)g[i] : (double)g[i];
        if (!(d <= H_GOLDEN_ABS + H_GOLDEN_REL * ag)) ++bad;
    }
    return bad;
}

#endif
