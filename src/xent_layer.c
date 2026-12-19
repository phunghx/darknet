#include "xent_layer.h"
#include "utils.h"
#include "cuda.h"
#include "blas.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// This file is compiled -fno-fast-math -ffp-contract=off (Makefile, spec D11):
// the target-ID cast check below and the isfinite test fold away under -Ofast on
// Apple clang (the M2d2 precedent).

layer make_xent_layer(int batch, int vocab, int seq, int ignore)
{
    layer l = {0};
    l.type = XENT;
    l.learning_rate_scale = 1;

    l.batch = batch;
    // the input row is (B, V, S): h = 1, w = seq, c = vocab (spec D5)
    l.h = 1;
    l.w = seq;
    l.c = vocab;
    l.out_h = 1;
    l.out_w = seq;
    l.out_c = vocab;
    l.inputs = vocab*seq;
    l.outputs = vocab*seq;
    // the truth is one row of `seq` target IDs per sample, read through the M1e
    // truth mechanism at net.truth + b*truth_stride + truth_offset + t
    l.truths = seq;
    l.ignore = ignore;
    l.nweights = 0;
    l.nbiases = 0;

    l.cost = calloc(1, sizeof(float));
    // l.output owns its buffers (spec D3): it holds the logits, so the argmax of
    // the output is the argmax of the input and net->output serves generation.
    // No aliasing with the previous layer: free_layer frees both.
    l.output = calloc((size_t)batch*l.outputs, sizeof(float));
    l.delta = calloc((size_t)batch*l.outputs, sizeof(float));

    l.forward = forward_xent_layer;
    l.backward = backward_xent_layer;
#ifdef GPU
    l.forward_gpu = forward_xent_layer_gpu;
    l.backward_gpu = backward_xent_layer_gpu;
    if(gpu_index >= 0){
        l.output_gpu = cuda_make_array(l.output, (size_t)batch*l.outputs);
        l.delta_gpu = cuda_make_array(l.delta, (size_t)batch*l.outputs);
    }
#endif
    fprintf(stderr, "xent                          vocab %4d x seq %4d  ignore %d\n", vocab, seq, ignore);
    return l;
}

// The cost and the delta of one forward, from the logits in `logits` -- the
// (B, V, S) row at b*outputs + v*seq + t. Writes EVERY entry of l.delta (the
// host delta is the layer's own to fill on a GPU net, spec F8) and l.cost.
//   m = max_v logits[v,t];  logp = logits[target,t] - m - log(sum_v exp(logits[v,t]-m))
//   cost = -sum over the non-ignored (b,t) of logp / n_keep          (D13: one normaliser)
//   delta[b,v,t] = (1[v==target] - exp(logits[v,t]-m)/sum) / n_keep  (D2: the descent convention)
// A position whose target equals l.ignore contributes nothing and its delta is
// exactly 0; n_keep == 0 gives cost 0 and delta exactly 0 (bit pattern).
static void xent_forward_core(const layer l, const float *logits, network net)
{
    int V = l.out_c, S = l.out_w;
    int b, t, v;
    float sum = 0;
    int n_keep = 0;
    for(b = 0; b < l.batch; ++b){
        const float *tr = net.truth + (size_t)b*l.truth_stride + l.truth_offset;
        for(t = 0; t < S; ++t){
            // the target is a float holding an integer; a defensive range check
            // keeps a bad ID from reading past the row (the message is not frozen)
            float tf = tr[t];
            if(!isfinite(tf) || tf != floorf(tf)) error("bad xent target id: not a finite integer");
            int tgt = (int)tf;
            if(tgt != l.ignore && !(tgt >= 0 && tgt < V)) error("bad xent target id: outside [0, vocab)");
            const float *lg = logits + (size_t)b*l.outputs + t;
            float m = lg[0];
            for(v = 1; v < V; ++v) if(lg[(size_t)v*S] > m) m = lg[(size_t)v*S];
            float s = 0;
            for(v = 0; v < V; ++v) s += expf(lg[(size_t)v*S] - m);
            float *d = l.delta + (size_t)b*l.outputs + t;
            if(tgt == l.ignore){
                for(v = 0; v < V; ++v) d[(size_t)v*S] = 0;
                continue;
            }
            for(v = 0; v < V; ++v) d[(size_t)v*S] = -expf(lg[(size_t)v*S] - m)/s;
            // -logp = m + log(s) - logits[target]
            sum += m + logf(s) - lg[(size_t)tgt*S];
            ++n_keep;
        }
    }
    if(n_keep == 0){
        *l.cost = 0;
        return;
    }
    float inv = 1.f/(float)n_keep;
    scal_cpu(l.batch*l.outputs, inv, l.delta, 1);
    for(b = 0; b < l.batch; ++b){
        const float *tr = net.truth + (size_t)b*l.truth_stride + l.truth_offset;
        for(t = 0; t < S; ++t){
            int tgt = (int)tr[t];
            if(tgt == l.ignore) continue;
            l.delta[(size_t)b*l.outputs + (size_t)tgt*S + t] += inv;
        }
    }
    *l.cost = sum*inv;
}

void forward_xent_layer(layer l, network net)
{
    // l.output owns the logits (spec D3): copy the input row into it, then the
    // cost and the delta follow from l.output
    copy_cpu(l.batch*l.inputs, net.input, 1, l.output, 1);
    xent_forward_core(l, l.output, net);
}

// The gradient of the layer's input: AXPS l.delta into net.delta (the previous
// layer's delta, the repo's descent convention, cost_layer.c:104) and leaves
// l.delta alone -- it is the layer's own buffer, zeroed by forward_network.
void backward_xent_layer(layer l, network net)
{
    axpy_cpu(l.batch*l.outputs, 1, l.delta, 1, net.delta, 1);
}

#ifdef GPU
// D3/D10: the data is tiny, so [xent] computes on the host even on a GPU net.
// The logits live in the device input buffer (the previous layer's output_gpu);
// the forward pulls them into l.output, runs the host code and pushes l.output_gpu
// and l.delta_gpu back. No arithmetic runs on the device.
void forward_xent_layer_gpu(layer l, network net)
{
    cuda_pull_array(net.input_gpu, l.output, (size_t)l.batch*l.inputs);
    network n2 = net;
    n2.input = l.output;
    xent_forward_core(l, l.output, n2);
    cuda_push_array(l.output_gpu, l.output, (size_t)l.batch*l.outputs);
    cuda_push_array(l.delta_gpu, l.delta, (size_t)l.batch*l.outputs);
}

void backward_xent_layer_gpu(layer l, network net)
{
    // the device chain (spec F8: forward_network_gpu zeroes only delta_gpu) and
    // the host mirror of the previous layer's delta, so a test that pre-fills
    // both sees the same gradient in each (statement 20)
    axpy_gpu(l.batch*l.outputs, 1, l.delta_gpu, 1, net.delta_gpu, 1);
    axpy_cpu(l.batch*l.outputs, 1, l.delta, 1, net.delta, 1);
}
#endif