#ifndef BATCHNORM_LAYER_H
#define BATCHNORM_LAYER_H

#include "image.h"
#include "layer.h"
#include "network.h"

// adam: allocate the moments of adam=1 or adamw=1. The standalone layer
// learns its scales and biases (a [convolutional] or [connected] layer with
// batch_normalize=1 keeps its own update).
layer make_batchnorm_layer(int batch, int w, int h, int c, int adam);
void forward_batchnorm_layer(layer l, network net);
void backward_batchnorm_layer(layer l, network net);
void update_batchnorm_layer(layer l, update_args a);

#ifdef GPU
void forward_batchnorm_layer_gpu(layer l, network net);
void backward_batchnorm_layer_gpu(layer l, network net);
void update_batchnorm_layer_gpu(layer l, update_args a);
void pull_batchnorm_layer(layer l);
void push_batchnorm_layer(layer l);
#endif

#endif
