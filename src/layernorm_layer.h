#ifndef LAYERNORM_LAYER_H
#define LAYERNORM_LAYER_H

#include "darknet.h"
#include "layer.h"
#include "network.h"

// [layernorm]: normalises over the c channels at every position (h, w) of every
// sample of a (batch, c, h, w) tensor; a sequence is c = dim, h = 1, w = length.
// The channels of one position lie h*w apart.
//   y = (x - mean) / sqrt(var + eps) * gamma + beta,  var = 1/c sum (x - mean)^2
//   rms (RMSNorm): y = x / sqrt(1/c sum x^2 + eps) * gamma
// gamma is l.scales and beta l.biases, c values each, saved beta then gamma.
// With rms beta is kept in the file but neither used nor learned.
// l.mean and l.variance hold the statistics of the last forward, batch*h*w each.
// Backward adds into net.delta (skipped when NULL) and into the update buffers,
// and leaves l.delta as it is.
layer make_layernorm_layer(int batch, int w, int h, int c, float eps, int rms, int adam);
void forward_layernorm_layer(layer l, network net);
void backward_layernorm_layer(layer l, network net);
void update_layernorm_layer(layer l, update_args a);
void resize_layernorm_layer(layer *l, int w, int h);

#ifdef GPU
void forward_layernorm_layer_gpu(layer l, network net);
void backward_layernorm_layer_gpu(layer l, network net);
void update_layernorm_layer_gpu(layer l, update_args a);
void push_layernorm_layer(layer l);
void pull_layernorm_layer(layer l);
#endif

#endif
