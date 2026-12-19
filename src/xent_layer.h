#ifndef XENT_LAYER_H
#define XENT_LAYER_H

#include "darknet.h"
#include "layer.h"
#include "network.h"

// [xent] (type XENT, spec-m3a-sequence-core.md): cross-entropy of logits against
// target token IDs with an ignore index -- the loss of a sequence net. Its input
// is one row of vocab*seq logits per sample in the (B, V, S) layout (h = 1,
// w = seq, c = vocab; element (b, v, t) at index b*outputs + v*seq + t); its
// truth is one row of `seq` target IDs per sample, floats holding integers, read
// through the M1e truth mechanism at net.truth + b*truth_stride + truth_offset + t
// (l.truths = seq; XENT strides the row itself, like [detect] -- it is not one of
// the flat SOFTMAX/LOGXENT/COST gatherers).
//
// Per (b, t), with the softmax over the vocab axis (stride seq) max-subtracted:
//   m = max_v logits[v, t];  logp = logits[target, t] - m - log(sum_v exp(logits[v, t] - m))
//   l.cost = -sum over the non-ignored (b, t) of logp / n_keep
//   delta[b, v, t] = (1[v == target] - exp(logits[v, t] - m)/sum) / n_keep
// n_keep is the number of non-ignored positions over the WHOLE batch (one
// normaliser); a position whose target equals l.ignore (default -1) contributes
// nothing and its delta is exactly 0; n_keep == 0 gives cost 0 and delta exactly
// 0. l.delta is the gradient in the repo's descent convention ((onehot -
// softmax)/n_keep, spec D2); softmax_x_ent_cpu is NOT reused (one-hot truth, no
// ignore, a different normaliser).
//
// l.output holds the logits (a copy of the input row), so the argmax of the
// output is the argmax of the input and net->output serves generation. XENT owns
// its output/output_gpu (spec D3): on a GPU net the forward pulls the logits into
// l.output, computes cost and delta on the host, and pushes l.output_gpu and
// l.delta_gpu -- no aliasing, no free_layer change. Backward AXPS l.delta into
// net.delta (and delta_gpu into net.delta_gpu) and leaves l.delta alone.
// XENT has no tensors of its own (layer_tensors: 0).
layer make_xent_layer(int batch, int vocab, int seq, int ignore);
void forward_xent_layer(layer l, network net);
void backward_xent_layer(layer l, network net);

#ifdef GPU
void forward_xent_layer_gpu(layer l, network net);
void backward_xent_layer_gpu(layer l, network net);
#endif

#endif