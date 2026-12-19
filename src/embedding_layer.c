#include "embedding_layer.h"
#include "optimizer.h"
#include "utils.h"
#include "cuda.h"
#include "blas.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// This file is compiled -fno-fast-math -ffp-contract=off (Makefile, spec D11):
// the token-ID cast check below and the isfinite test fold away under -Ofast on
// Apple clang (the M2d2 precedent with ayolo_data.c and ayolo_train.c).

layer make_embedding_layer(int batch, int seq, int vocab, int embed, int ignore, int adam)
{
    int i;
    int n = vocab*embed;
    layer l = {0};
    l.type = EMBED;
    l.learning_rate_scale = 1;

    l.batch = batch;
    // the input is one row of `seq` token IDs per sample; the output is the
    // (B, E, S) gather: h = 1, w = seq, c = embed (see the header)
    l.h = 1;
    l.w = seq;
    l.c = 1;
    l.out_h = 1;
    l.out_w = seq;
    l.out_c = embed;
    l.inputs = seq;
    l.outputs = embed*seq;
    l.vocab = vocab;
    l.seq = seq;
    l.ignore = ignore;
    l.nweights = n;
    l.nbiases = 0;

    l.output = calloc((size_t)batch*l.outputs, sizeof(float));
    l.delta = calloc((size_t)batch*l.outputs, sizeof(float));
    l.weights = calloc(n, sizeof(float));
    l.weight_updates = calloc(n, sizeof(float));
    // GPT-2's scale (spec D14), row-major: row = token ID
    for(i = 0; i < n; ++i){
        l.weights[i] = 0.02*rand_normal();
    }
    if(adam){
        l.m = calloc(n, sizeof(float));
        l.v = calloc(n, sizeof(float));
    }

    l.forward = forward_embedding_layer;
    l.backward = backward_embedding_layer;
    l.update = update_embedding_layer;
#ifdef GPU
    l.forward_gpu = forward_embedding_layer_gpu;
    l.backward_gpu = backward_embedding_layer_gpu;
    l.update_gpu = update_embedding_layer_gpu;
    if(gpu_index >= 0){
        l.output_gpu = cuda_make_array(l.output, (size_t)batch*l.outputs);
        l.delta_gpu = cuda_make_array(l.delta, (size_t)batch*l.outputs);
        l.weights_gpu = cuda_make_array(l.weights, n);
        l.weight_updates_gpu = cuda_make_array(l.weight_updates, n);
    }
#endif
    fprintf(stderr, "embedding                        %4d x%4d x%4d  ignore %d\n", seq, vocab, embed, ignore);
    return l;
}

// The token ID of (b, t). It must be a finite integer; the ID equal to l.ignore
// comes back as l.ignore (the caller maps the zero vector and moves no row), any
// other ID must lie in [0, vocab). The comparisons run in float before the cast:
// (int) of an out-of-range float is undefined. Refusals carry "bad token id".
static int embed_token_id(const layer l, const float *input, int b, int t)
{
    float v = input[(size_t)b*l.seq + t];
    if(!isfinite(v) || v != floorf(v)) error("bad token id: not a finite integer");
    if(v == (float)l.ignore) return l.ignore;
    if(!(v >= 0 && v < (float)l.vocab)) error("bad token id: outside [0, vocab)");
    return (int)v;
}

void forward_embedding_layer(layer l, network net)
{
    int b, t, e;
    int S = l.seq, E = l.out_c;
    for(b = 0; b < l.batch; ++b){
        for(t = 0; t < S; ++t){
            int id = embed_token_id(l, net.input, b, t);
            float *out = l.output + (size_t)b*l.outputs + t;
            if(id == l.ignore){
                // the ignore ID gives the exact zero vector: no row read, no row moved
                for(e = 0; e < E; ++e) out[(size_t)e*S] = 0;
                continue;
            }
            const float *row = l.weights + (size_t)id*E;
            for(e = 0; e < E; ++e) out[(size_t)e*S] = row[e];
        }
    }
}

// Sparse (spec: weight_updates[id*E + e] += the sum of the deltas of the (b, t)
// that looked this row up). Only looked-up rows are touched, so every other entry
// stays exactly zero, bit pattern included; net.delta is never written: the
// gradient of a token ID is undefined.
void backward_embedding_layer(layer l, network net)
{
    int b, t, e;
    int S = l.seq, E = l.out_c;
    for(b = 0; b < l.batch; ++b){
        for(t = 0; t < S; ++t){
            int id = embed_token_id(l, net.input, b, t);
            if(id == l.ignore) continue;
            const float *d = l.delta + (size_t)b*l.outputs + t;
            float *u = l.weight_updates + (size_t)id*E;
            for(e = 0; e < E; ++e) u[e] += d[(size_t)e*S];
        }
    }
}

// As [connected]: decay axpy for SGD, m and v over vocab*embed for adam/adamw
void update_embedding_layer(layer l, update_args a)
{
    float learning_rate = a.learning_rate*l.learning_rate_scale;
    float momentum = a.momentum;
    float decay = a.decay;
    int batch = a.batch;
    int n = l.nweights;
    if(a.adamw){
        adamw_update_cpu(l.weights, l.weight_updates, l.m, l.v, n, a.B1, a.B2, a.eps, decay, learning_rate, batch, a.t);
        return;
    }
    if(a.adam){
        adam_update_cpu(l.weights, l.weight_updates, l.m, l.v, a.B1, a.B2, a.eps, decay, learning_rate, n, batch, a.t);
        return;
    }
    axpy_cpu(n, -decay*batch, l.weights, 1, l.weight_updates, 1);
    axpy_cpu(n, learning_rate/batch, l.weight_updates, 1, l.weights, 1);
    scal_cpu(n, momentum, l.weight_updates, 1);
}

#ifdef GPU
// grad_norm_clip is not applied to the embedding on a GPU net: its gradient is
// computed on the host (D10) and update_gpu reads the host copy. No M3a test
// combines a clip with an embedding; note it here so a later slice does not trip.

void push_embedding_layer(layer l)
{
    cuda_push_array(l.weights_gpu, l.weights, l.nweights);
    cuda_push_array(l.weight_updates_gpu, l.weight_updates, l.nweights);
}

void pull_embedding_layer(layer l)
{
    cuda_pull_array(l.weights_gpu, l.weights, l.nweights);
    cuda_pull_array(l.weight_updates_gpu, l.weight_updates, l.nweights);
}

void forward_embedding_layer_gpu(layer l, network net)
{
    // D10: the gather runs on the host (the IDs are host data, and forward_network
    // keeps net.input on the host for the layer it hands the layer); the device
    // receives the result bit-exactly, no arithmetic on the device
    forward_embedding_layer(l, net);
    cuda_push_array(l.output_gpu, l.output, (size_t)l.outputs*l.batch);
}

void backward_embedding_layer_gpu(layer l, network net)
{
    // the delta of this layer's output lives in the device buffer the layer behind
    // AXPyed into it (forward_network_gpu zeroes only delta_gpu, spec F8)
    cuda_pull_array(l.delta_gpu, l.delta, (size_t)l.outputs*l.batch);
    backward_embedding_layer(l, net);
    cuda_push_array(l.weight_updates_gpu, l.weight_updates, l.nweights);
}

void update_embedding_layer_gpu(layer l, update_args a)
{
    // the weights live on the host (D10); the device mirror serves the unguarded
    // pull of save_layer_weights, so push it after every update. The update also
    // scales the host weight_updates (the momentum term), so that mirror is
    // pushed too -- otherwise it stays at the pre-update gradient and a pull
    // after a train step reads a stale value (embedref's gpu row)
    update_embedding_layer(l, a);
    cuda_push_array(l.weights_gpu, l.weights, l.nweights);
    cuda_push_array(l.weight_updates_gpu, l.weight_updates, l.nweights);
}
#endif