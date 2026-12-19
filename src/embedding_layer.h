#ifndef EMBEDDING_LAYER_H
#define EMBEDDING_LAYER_H

#include "darknet.h"
#include "layer.h"
#include "network.h"

// [embedding] (type EMBED, spec-m3a-sequence-core.md): the token-ID lookup that
// is the entry layer of a sequence net. Its input is one row of `seq` floats per
// sample, each holding an integer token ID in [0, vocab) or the ignore ID; its
// output is the gathered embedding matrix in the (B, E, S) layout -- the same
// convention as every sequence tensor of M3a: (batch, channels, h = 1, w = seq),
// element (b, e, t) at index b*outputs + e*seq + t, outputs = E*seq.
//   out[b*outputs + e*seq + t] = W[id(b,t)*E + e]
// with W the (vocab x embed) matrix, row-major (row = token ID). An input ID
// equal to l.ignore (default -1) gives the exact zero vector: no row is read and
// no row is moved (pad tokens). An ID that is not a finite integer, or is out of
// [0, vocab) and not the ignore ID, is refused ("bad token id").
//
// Weights: l.weights and l.weight_updates, vocab*embed floats (l.nweights); no
// biases. Init 0.02 * rand_normal() (GPT-2's scale). Backward is sparse: only the
// rows some position looked up move, every other entry of l.weight_updates stays
// exactly zero. The gradient of the input (the IDs) is undefined and not
// propagated: backward never writes net.delta. Update as [connected] (decay axpy,
// adam/adamw m and v over vocab*embed).
//
// GPU (spec D10): the gather is tiny, so [embedding] computes on the host even on
// a GPU net: forward reads the IDs from the host net.input (the layer is the entry
// layer of the net, its input row is the data), pushes l.output_gpu, and backward
// pulls l.delta_gpu (the device delta the layer behind AXPyed into), runs the same
// host code and pushes l.weight_updates_gpu. No arithmetic runs on the device.
layer make_embedding_layer(int batch, int seq, int vocab, int embed, int ignore, int adam);
void forward_embedding_layer(layer l, network net);
void backward_embedding_layer(layer l, network net);
void update_embedding_layer(layer l, update_args a);

#ifdef GPU
void forward_embedding_layer_gpu(layer l, network net);
void backward_embedding_layer_gpu(layer l, network net);
void update_embedding_layer_gpu(layer l, update_args a);
void push_embedding_layer(layer l);
void pull_embedding_layer(layer l);
#endif

#endif