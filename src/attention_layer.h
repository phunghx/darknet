#ifndef ATTENTION_LAYER_H
#define ATTENTION_LAYER_H

#include "darknet.h"
#include "layer.h"
#include "network.h"

// [attention] (type ATTENTION, spec-m3a-sequence-core.md): multi-head causal
// self-attention with RoPE, cross-attention via from= and a KV cache -- the
// block every sequence net of M3 is built from. A sequence tensor is (B, C,
// h = 1, w = S): element (b, c, t) at b*outputs + c*S + t, outputs = C*S.
//
//   Q = Wq x,  K = Wk src,  V = Wv src        (Wqkv is (3E x E) row-major:
//                                              Q rows [0,E), K [E,2E), V [2E,3E))
//   src = this layer's input, or the from= layer's output (cross-attention)
//   head h owns the channels [h*D, (h+1)*D), D = E/H (contiguous split)
//   RoPE (rope=1, after the projection, before QK^T), position t = the index in
//   that tensor's own sequence, pair j in [0, D/2), a = t * 10000^(-2j/D):
//     x'_2j = x_2j cos a - x_2j+1 sin a;  x'_2j+1 = x_2j sin a + x_2j cos a
//   applied to Q and K only. With cache=1 the new K/V are rotated at their
//   absolute positions [cache_count, cache_count+S) and stored POST-RoPE; the
//   cached K/V are not rotated again.
//   S[b,h,i,j] = Qh_i . Kh_j / sqrt(D);  causal=1 and from= unset: S = -inf for
//   j > i (with the cache, j > cache_count + i; the diagonal is kept);
//   P = softmax over j with the row max subtracted;  O[b,h,d,i] = sum_j P[i,j] Vh[d,j];
//   heads concatenated in head order;  Y = Wo . Ocat   (Wo is (E x E))
// With from= set no causal mask is applied (D9). cache=1 with from= is refused
// (D7). rope needs an even head dimension (D8).
//
// Weights: l.weights and l.weight_updates, 4*E*E floats (qkv block first, then
// the out block); no biases (D6). Init 0.02 * rand_normal() row-major (D14).
// Backward AXPs the input gradient into net.delta and, with from= set, the
// source gradient into net.layers[from].delta; it accumulates the weight
// gradients into l.weight_updates (beta=1, the repo convention) and leaves
// l.delta alone. XENT-free: no cost, no truths.
//
// The layer's cache state (cache_count, cache_cap, cache_k, cache_v, and on a
// GPU build the scratch block) is mutable per forward. The network loops pass
// the layer BY VALUE (network.c: layer l = net.layers[i]) and set net.index = i
// before the call, so forward/backward read and write that state through
// net->layers[net.index], the real layer; a direct caller must set net.index to
// the layer's index in net->layers (tests/accum.c does this for backward).
//
// GPU (spec D10): fully on device -- the projections, QK^T and PV on cuBLAS
// (gemm_sb_gpu below, cublasGemmStridedBatchedEx with CUBLAS_COMPUTE_32F, the
// same arithmetic as gemm_gpu's cublasSgemm; the math mode is not touched),
// RoPE, mask, softmax and the cache append in src/attention_kernels.cu, no host
// round-trip inside forward/backward. The device scratch is one grow-only block
// (scratch_gpu) whose offsets are computed per call (attention_layer.c); the KV
// cache is cache_k_gpu/cache_v_gpu, (B, E, cap) each, grown by D12
// (cap = max(2*cap, cache_count + S)).
layer make_attention_layer(int batch, int embed, int heads, int seq, int causal, int rope, int cache, int from, int adam);
void forward_attention_layer(layer l, network net);
void backward_attention_layer(layer l, network net);
void update_attention_layer(layer l, update_args a);

#ifdef GPU
void forward_attention_layer_gpu(layer l, network net);
void backward_attention_layer_gpu(layer l, network net);
void update_attention_layer_gpu(layer l, update_args a);
void push_attention_layer(layer l);
void pull_attention_layer(layer l);

// The device side of this layer, defined in src/attention_kernels.cu:
// gemm_sb_gpu -- C(M x N) = BETA*C + op(A)(M x K) op(B)(K x N), row-major, one
// batch element per stride element (strideA/B/C are element offsets; strideA = 0
// broadcasts A, as the projections do over the samples). The same row-major to
// column-major swap gemm_gpu does, batched (cublasGemmStridedBatchedEx,
// CUBLAS_COMPUTE_32F; the math mode is not touched, spec D10).
void gemm_sb_gpu(int TA, int TB, int M, int N, int K, float ALPHA,
                 float *A, int lda, long long strideA,
                 float *B, int ldb, long long strideB,
                 float *C, int ldc, long long strideC, float BETA, int batch);
// rope_rotate_gpu -- in-place RoPE on `mats` head matrices of (D x cols), each
// row `rowlen` floats apart, matrix k starting at x + k*stride; the position of
// column c is pos0 + c; inverse rotates by -a (the backward). rope = 0: no-op.
void rope_rotate_gpu(float *x, int mats, int D, int cols, int rowlen, int stride, int pos0, int inverse, int rope);
// append_kv_gpu -- cache_*[b*E*cap + e*cap + pos0 + t] = *cat[b*E*S + e*S + t]
// for t in [0, S): the rotated K/V of the new positions, post-RoPE (D12).
void append_kv_gpu(const float *kcat, const float *vcat, float *cache_k, float *cache_v,
                   int B, int E, int S, int cap, int pos0);
// mask_softmax_gpu -- in-place on p (BH, Sq, Sk): the causal mask (key j >
// pos0 + i of row i is -inf, diagonal kept) then the softmax over j with the
// row max subtracted; masked entries come out exactly 0.
void mask_softmax_gpu(float *p, int BH, int Sq, int Sk, int pos0, int causal);
// softmax_bwd_gpu -- in-place dp[i,j] = p[i,j] * (dp[i,j] - sum_j' p[i,j'] dp[i,j']).
void softmax_bwd_gpu(float *dp, const float *p, int BH, int Sq, int Sk);
#endif

#endif