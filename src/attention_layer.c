#include "attention_layer.h"
#include "utils.h"
#include "cuda.h"
#include "blas.h"
#include "gemm.h"
#include "optimizer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// This file is compiled -fno-fast-math -ffp-contract=off (Makefile, spec D11).
//
// Layout (spec D5): a sequence tensor is (B, C, h=1, w=S), element (b, c, t) at
// b*outputs + c*S + t. The projections are row-major (row = output channel):
// l.weights holds Wqkv (3E x E: Q rows [0,E), K [E,2E), V [2E,3E)) then Wo
// (E x E); l.weight_updates the same shape. Head h owns the channels
// [h*D, (h+1)*D), D = E/H.
//
// The CPU forward and the CPU backward each allocate their scratch per call and
// the backward recomputes the forward quantities it needs (Q' and K' post-RoPE,
// P, Ocat) from the layer's input, the from= output and the weights -- nothing
// is cached between the two calls, so struct layer carries no scratch fields
// (only the KV cache, which is forward state by design).

// ---------------------------------------------------------------- helpers

// In-place RoPE on `m` head matrices of (D x cols), each row `rowlen` floats
// apart, matrix k starting at x + k*stride. The position of column c is
// pos0 + c; pair j covers the adjacent rows 2j, 2j+1 of a head (D8: D even):
//   x'_2j = x_2j cos a - x_2j+1 sin a;  x'_2j+1 = x_2j sin a + x_2j cos a
//   a = (pos0 + c) * 10000^(-2j/D)
// inverse: rotate by -a (the backward rotation). rope = 0: nothing happens.
static void rope_mats(float *x, int m, int D, int cols, int rowlen, int stride, int pos0, int inverse, int rope)
{
    if(!rope) return;
    int k, s, j;
    for(k = 0; k < m; ++k){
        float *xm = x + (size_t)k*stride;
        for(s = 0; s < cols; ++s){
            float t = (float)(pos0 + s);
            for(j = 0; j < D/2; ++j){
                float a = t * powf(10000.0f, -2.0f*(float)j/(float)D);
                if(inverse) a = -a;
                float ca = cosf(a), sa = sinf(a);
                float *x0 = xm + (size_t)(2*j)*rowlen + s;
                float *x1 = x0 + rowlen;
                float v0 = *x0, v1 = *x1;
                *x0 = v0*ca - v1*sa;
                *x1 = v0*sa + v1*ca;
            }
        }
    }
}

// In-place on p (BH, Sq, Sk): the causal mask (causal: key j > pos0 + i of row
// i is -INFINITY; the diagonal is always kept, D9: from= sets causal off) and
// then the softmax over j with the row max subtracted. The masked entries come
// out of expf(-INFINITY) as exactly 0 (bit pattern).
static void mask_softmax(float *p, int BH, int Sq, int Sk, int pos0, int causal)
{
    int r, i, j;
    for(r = 0; r < BH; ++r){
        for(i = 0; i < Sq; ++i){
            float *row = p + ((size_t)r*Sq + i)*Sk;
            // The masked keys (causal: j > pos0 + i of row i) are excluded from
            // the row max and the row sum and set to exactly 0.0f. They must
            // never pass through expf: gcc -Ofast vectorizes the exp loop and
            // the vectorized expf of -INFINITY is NaN on glibc, which would
            // break the exact-zero bit pattern of statement 9 (the scalar
            // expf, as on macOS clang, returns 0). Same result, same order of
            // operations on the unmasked entries.
            int limit = causal ? (pos0 + i) : (Sk - 1);
            float m = -INFINITY;
            for(j = 0; j <= limit; ++j) if(row[j] > m) m = row[j];
            float s = 0;
            for(j = 0; j <= limit; ++j){
                row[j] = expf(row[j] - m);
                s += row[j];
            }
            float inv = 1.f/s;
            for(j = 0; j <= limit; ++j) row[j] *= inv;
            for(j = limit + 1; j < Sk; ++j) row[j] = 0.0f;
        }
    }
}

// In-place softmax backward: dp[i,j] = p[i,j] * (dp[i,j] - sum_j' p[i,j'] dp[i,j']).
// The masked entries have p == 0 and stay exactly 0.
static void softmax_bwd(float *dp, const float *p, int BH, int Sq, int Sk)
{
    int r, i, j;
    for(r = 0; r < BH; ++r){
        for(i = 0; i < Sq; ++i){
            float *d = dp + ((size_t)r*Sq + i)*Sk;
            const float *pr = p + ((size_t)r*Sq + i)*Sk;
            float c = 0;
            for(j = 0; j < Sk; ++j) c += pr[j]*d[j];
            for(j = 0; j < Sk; ++j) d[j] = pr[j]*(d[j] - c);
        }
    }
}

// The cache capacity after growing for `need` positions (D12): it doubles only
// when the cache is full -- cap = max(2*cap, need) -- so 17 one-token steps run
// through capacities 1, 2, 4, 4, 8, ..., 16, 16x8, 32 (statement 16).
static int attn_cap_after(int cap, int need)
{
    int ncap = 2*cap;
    return ncap > need ? ncap : need;
}

// Grow the host KV cache to hold `need` positions (CPU forward). The cache is
// (B, E, cache_cap) with row stride cache_cap, so growing the capacity must
// relayout every (b, e) row from the old stride to the new one: realloc keeps
// the bytes but not the layout, and every reader indexes by cache_cap
// (statement 16).
static void attn_grow_cache(layer *l, int need)
{
    int cap = l->cache_cap;
    if(need <= cap) return;
    int ncap = attn_cap_after(cap, need);
    size_t rows = (size_t)l->batch*l->out_c;
    float *k = malloc(rows*(size_t)ncap*sizeof(float));
    float *v = malloc(rows*(size_t)ncap*sizeof(float));
    if(!k || !v) error("attention: cannot grow the KV cache");
    if(cap > 0){
        size_t r;
        for(r = 0; r < rows; ++r){
            memcpy(k + r*(size_t)ncap, l->cache_k + r*(size_t)cap, (size_t)cap*sizeof(float));
            memcpy(v + r*(size_t)ncap, l->cache_v + r*(size_t)cap, (size_t)cap*sizeof(float));
        }
    }
    free(l->cache_k);
    free(l->cache_v);
    l->cache_k = k;
    l->cache_v = v;
    l->cache_cap = ncap;
}

#ifdef GPU
// Grow the device KV cache to hold `need` positions, keeping the cached K/V
// (D12). The cache is (B, E, cache_cap) with row stride cache_cap, so the copy
// relayouts every (b, e) row from the old stride to the new one
// (cudaMemcpy2D); a plain device-to-device copy would keep the bytes, not the
// layout. The host cache_k/cache_v stay NULL on a GPU net: the attention is
// fully on device (D10) and never reads them.
static void attn_grow_cache_gpu(layer *l, int need)
{
    int cap = l->cache_cap;
    if(need <= cap) return;
    int ncap = attn_cap_after(cap, need);
    size_t rows = (size_t)l->batch*l->out_c;
    float *nk = cuda_make_array(0, rows*(size_t)ncap);
    float *nv = cuda_make_array(0, rows*(size_t)ncap);
    if(l->cache_k_gpu){
        cudaError_t st = cudaMemcpy2D(nk, (size_t)ncap*sizeof(float),
                                      l->cache_k_gpu, (size_t)cap*sizeof(float),
                                      (size_t)cap*sizeof(float), rows,
                                      cudaMemcpyDeviceToDevice);
        check_error(st);
        st = cudaMemcpy2D(nv, (size_t)ncap*sizeof(float),
                          l->cache_v_gpu, (size_t)cap*sizeof(float),
                          (size_t)cap*sizeof(float), rows,
                          cudaMemcpyDeviceToDevice);
        check_error(st);
        cuda_free(l->cache_k_gpu);
        cuda_free(l->cache_v_gpu);
    }
    l->cache_k_gpu = nk;
    l->cache_v_gpu = nv;
    l->cache_cap = ncap;
}

// The device scratch block: the projections, the scores and the backward
// buffers of one forward+backward pair, at fixed offsets. Sizes in floats:
//   qcat B*E*Sq | kcat B*E*Sk_in | vcat B*E*Sk_in | p B*H*Sq*Sk_att |
//   ocat B*E*Sq | docat B*E*Sq | dq B*E*Sq | dk B*E*Sk_att | dv B*E*Sk_att |
//   dp B*H*Sq*Sk_att
typedef struct {
    float *qcat, *kcat, *vcat, *p, *ocat, *docat, *dq, *dk, *dv, *dp;
} attn_bufs;

static size_t attn_scratch_size(int B, int E, int H, int Sq, int Sk_in, int Sk_att)
{
    size_t nq = (size_t)B*E*Sq;
    size_t nk = (size_t)B*E*Sk_in;
    size_t nka = (size_t)B*E*Sk_att;
    size_t np = (size_t)B*H*Sq*Sk_att;
    return 5*nq + 2*nk + 2*nka + 2*np;
}

static attn_bufs attn_offsets(float *base, int B, int E, int H, int Sq, int Sk_in, int Sk_att)
{
    attn_bufs bufs;
    size_t nq = (size_t)B*E*Sq;
    size_t nk = (size_t)B*E*Sk_in;
    size_t nka = (size_t)B*E*Sk_att;
    size_t np = (size_t)B*H*Sq*Sk_att;
    size_t off = 0;
    bufs.qcat = base + off; off += nq;
    bufs.kcat = base + off; off += nk;
    bufs.vcat = base + off; off += nk;
    bufs.p = base + off; off += np;
    bufs.ocat = base + off; off += nq;
    bufs.docat = base + off; off += nq;
    bufs.dq = base + off; off += nq;
    bufs.dk = base + off; off += nka;
    bufs.dv = base + off; off += nka;
    bufs.dp = base + off; off += np;
    return bufs;
}

// Grow (never shrink) the device scratch block to `need` floats.
static void attn_grow_scratch(layer *l, size_t need)
{
    if(l->scratch_cap >= need && l->scratch_gpu) return;
    if(l->scratch_gpu) cuda_free(l->scratch_gpu);
    l->scratch_gpu = cuda_make_array(0, need);
    l->scratch_cap = need;
}
#endif

// The shapes of one forward: E, H, D, Sq, the source (this layer's input or the
// from= layer's output), Sk_in (the source length) and pos0 (the absolute
// position of the first new query/key: the cache count, or 0).
typedef struct {
    int E, H, D, Sq, Sk_in, pos0;
    float *src;
} attn_shapes;

static attn_shapes attn_shape(const layer l, network net, int cache_count)
{
    attn_shapes s;
    s.E = l.out_c;
    s.H = l.heads;
    s.D = s.E/s.H;
    s.Sq = l.out_w;
    s.src = (l.from < 0) ? net.input : net.layers[l.from].output;
    s.Sk_in = (l.from < 0) ? s.Sq : net.layers[l.from].out_w;
    s.pos0 = l.cache ? cache_count : 0;
    return s;
}

// ---------------------------------------------------------------- make

layer make_attention_layer(int batch, int embed, int heads, int seq, int causal, int rope, int cache, int from, int adam)
{
    int E = embed, H = heads;
    int n = 4*E*E;
    layer l = {0};
    l.type = ATTENTION;
    l.learning_rate_scale = 1;

    l.batch = batch;
    l.h = 1;
    l.w = seq;
    l.c = E;
    l.out_h = 1;
    l.out_w = seq;
    l.out_c = E;
    l.inputs = E*seq;
    l.outputs = E*seq;
    l.heads = H;
    l.causal = causal;
    l.rope = rope;
    l.cache = cache;
    l.from = from;
    l.cache_count = 0;
    l.cache_cap = 0;
    l.cache_k = 0;
    l.cache_v = 0;
    l.nweights = n;
    l.nbiases = 0;

    l.output = calloc((size_t)batch*l.outputs, sizeof(float));
    l.delta = calloc((size_t)batch*l.outputs, sizeof(float));
    l.weights = calloc(n, sizeof(float));
    l.weight_updates = calloc(n, sizeof(float));
    // D14: GPT-2's scale, row-major, no biases (D6)
    int i;
    for(i = 0; i < n; ++i){
        l.weights[i] = 0.02*rand_normal();
    }
    if(adam){
        l.m = calloc(n, sizeof(float));
        l.v = calloc(n, sizeof(float));
    }

    l.forward = forward_attention_layer;
    l.backward = backward_attention_layer;
    l.update = update_attention_layer;
#ifdef GPU
    l.forward_gpu = forward_attention_layer_gpu;
    l.backward_gpu = backward_attention_layer_gpu;
    l.update_gpu = update_attention_layer_gpu;
    if(gpu_index >= 0){
        l.output_gpu = cuda_make_array(l.output, (size_t)batch*l.outputs);
        l.delta_gpu = cuda_make_array(l.delta, (size_t)batch*l.outputs);
        l.weights_gpu = cuda_make_array(l.weights, n);
        l.weight_updates_gpu = cuda_make_array(l.weight_updates, n);
        if(adam){
            l.m_gpu = cuda_make_array(0, n);
            l.v_gpu = cuda_make_array(0, n);
        }
        // the KV cache and the scratch are allocated on the first cached / GPU
        // forward that needs them
        l.cache_k_gpu = 0;
        l.cache_v_gpu = 0;
        l.scratch_gpu = 0;
        l.scratch_cap = 0;
    }
#endif
    fprintf(stderr, "attention                      %4d x%4d  heads %d  causal %d rope %d cache %d from %d\n",
            seq, E, H, causal, rope, cache, from);
    return l;
}

// ---------------------------------------------------------------- CPU forward

void forward_attention_layer(layer l, network net)
{
    // the network loops pass the layer by value and set net.index (network.c);
    // the mutable state -- the cache count, the K/V buffers, the GPU scratch --
    // lives in the real layer, net.layers[net.index] (header comment)
    layer *al = net.layers + net.index;
    attn_shapes sh = attn_shape(l, net, al->cache_count);
    int E = sh.E, H = sh.H, D = sh.D, Sq = sh.Sq, B = l.batch;
    int Sk_in = sh.Sk_in, pos0 = sh.pos0;
    float *x = net.input;
    float *src = sh.src;

    if(l.cache) attn_grow_cache(al, pos0 + Sq);
    int Sk_att = l.cache ? (pos0 + Sq) : Sk_in;
    // the row stride of the K/V buffers: the scratch kcat/vcat are (B, E, Sk_in),
    // the cache is (B, E, cache_cap) and its row stride is the capacity, not the
    // used count (the capacity doubles, D12)
    int Sk_buf = l.cache ? al->cache_cap : Sk_in;

    size_t nq = (size_t)B*E*Sq, nk = (size_t)B*E*Sk_in, np = (size_t)B*H*Sq*Sk_att;
    // calloc, not malloc: gemm_cpu pre-multiplies its C by BETA (0 here), and
    // garbage*0 is NaN when the reused heap holds a NaN bit pattern -- the C
    // operands must start zeroed on every platform
    float *qcat = calloc(nq, sizeof(float));
    float *kcat = calloc(nk, sizeof(float));
    float *vcat = calloc(nk, sizeof(float));
    float *p = calloc(np, sizeof(float));
    float *ocat = calloc(nq, sizeof(float));

    int b, h;
    float scale = 1.0f/sqrtf((float)D);
    // the projections: Q from this layer's input, K and V from the source
    for(b = 0; b < B; ++b){
        gemm_cpu(0, 0, E, Sq, E, 1, l.weights, E, x + (size_t)b*E*Sq, Sq, 0, qcat + (size_t)b*E*Sq, Sq);
        gemm_cpu(0, 0, E, Sk_in, E, 1, l.weights + E*E, E, src + (size_t)b*E*Sk_in, Sk_in, 0, kcat + (size_t)b*E*Sk_in, Sk_in);
        gemm_cpu(0, 0, E, Sk_in, E, 1, l.weights + 2*E*E, E, src + (size_t)b*E*Sk_in, Sk_in, 0, vcat + (size_t)b*E*Sk_in, Sk_in);
    }
    // RoPE on Q and K only (D8), at their own positions [pos0, ...)
    for(b = 0; b < B; ++b){
        rope_mats(qcat + (size_t)b*E*Sq, H, D, Sq, Sq, D*Sq, pos0, 0, l.rope);
        rope_mats(kcat + (size_t)b*E*Sk_in, H, D, Sk_in, Sk_in, D*Sk_in, pos0, 0, l.rope);
    }
    float *katt = kcat, *vatt = vcat;
    if(l.cache){
        // append the rotated K/V at [pos0, pos0+Sq); the attention reads the
        // whole cache (the cached K/V were rotated when they were written)
        for(b = 0; b < B; ++b){
            for(int e = 0; e < E; ++e){
                memcpy(al->cache_k + (size_t)b*E*al->cache_cap + (size_t)e*al->cache_cap + pos0,
                       kcat + (size_t)b*E*Sk_in + (size_t)e*Sk_in, Sq*sizeof(float));
                memcpy(al->cache_v + (size_t)b*E*al->cache_cap + (size_t)e*al->cache_cap + pos0,
                       vcat + (size_t)b*E*Sk_in + (size_t)e*Sk_in, Sq*sizeof(float));
            }
        }
        katt = al->cache_k;
        vatt = al->cache_v;
    }
    // scores, mask, softmax; then O = Vh P^T into the concatenated ocat
    for(b = 0; b < B; ++b){
        for(h = 0; h < H; ++h){
            float *qh = qcat + (size_t)b*E*Sq + (size_t)h*D*Sq;
            float *kh = katt + (size_t)b*E*Sk_buf + (size_t)h*D*Sk_buf;
            float *ph = p + ((size_t)b*H + h)*Sq*Sk_att;
            gemm_cpu(1, 0, Sq, Sk_att, D, scale, qh, Sq, kh, Sk_buf, 0, ph, Sk_att);
        }
    }
    mask_softmax(p, B*H, Sq, Sk_att, pos0, l.causal && l.from < 0);
    for(b = 0; b < B; ++b){
        for(h = 0; h < H; ++h){
            float *vh = vatt + (size_t)b*E*Sk_buf + (size_t)h*D*Sk_buf;
            float *ph = p + ((size_t)b*H + h)*Sq*Sk_att;
            float *oh = ocat + (size_t)b*E*Sq + (size_t)h*D*Sq;
            gemm_cpu(0, 1, D, Sq, Sk_att, 1, vh, Sk_buf, ph, Sk_att, 0, oh, Sq);
        }
    }
    // Y = Wo Ocat
    for(b = 0; b < B; ++b){
        gemm_cpu(0, 0, E, Sq, E, 1, l.weights + 3*E*E, E, ocat + (size_t)b*E*Sq, Sq, 0, l.output + (size_t)b*E*Sq, Sq);
    }
    if(l.cache) al->cache_count += Sq;

    free(qcat);
    free(kcat);
    free(vcat);
    free(p);
    free(ocat);
}

// ---------------------------------------------------------------- CPU backward

void backward_attention_layer(layer l, network net)
{
    // the real layer holds the cache state (header comment); the forward this
    // backward follows advanced a cached count by exactly Sq (one chunk per
    // step), so its pos0 was cache_count - Sq
    layer *al = net.layers + net.index;
    int cache_count = al->cache_count;
    attn_shapes sh = attn_shape(l, net, cache_count);
    int E = sh.E, H = sh.H, D = sh.D, Sq = sh.Sq, B = l.batch;
    int Sk_in = sh.Sk_in;
    int pos0 = l.cache ? (cache_count - Sq) : 0;
    int Sk_att = l.cache ? cache_count : Sk_in;
    int Sk_buf = l.cache ? al->cache_cap : Sk_in;   // row stride of the K/V buffers
    float *x = net.input;
    float *src = sh.src;
    float *dY = l.delta;

    size_t nq = (size_t)B*E*Sq, nk = (size_t)B*E*Sk_in, nka = (size_t)B*E*Sk_att, np = (size_t)B*H*Sq*Sk_att;
    // calloc, not malloc: gemm_cpu pre-multiplies its C by BETA (0 here), and
    // garbage*0 is NaN when the reused heap holds a NaN bit pattern -- the C
    // operands must start zeroed on every platform
    float *qcat = calloc(nq, sizeof(float));
    float *kcat = calloc(nk, sizeof(float));
    float *vcat = calloc(nk, sizeof(float));
    float *p = calloc(np, sizeof(float));
    float *ocat = calloc(nq, sizeof(float));
    float *docat = calloc(nq, sizeof(float));   // gemm C operands: zeroed (see forward)
    float *dq = calloc(nq, sizeof(float));
    float *dk = calloc(nka, sizeof(float));
    float *dv = calloc(nka, sizeof(float));
    float *dp = calloc(np, sizeof(float));

    int b, h;
    float scale = 1.0f/sqrtf((float)D);
    // recompute the forward quantities this backward needs: Q' (post-RoPE),
    // P and Ocat; with cache=1 the K/V are already in the cache
    for(b = 0; b < B; ++b){
        gemm_cpu(0, 0, E, Sq, E, 1, l.weights, E, x + (size_t)b*E*Sq, Sq, 0, qcat + (size_t)b*E*Sq, Sq);
    }
    for(b = 0; b < B; ++b){
        rope_mats(qcat + (size_t)b*E*Sq, H, D, Sq, Sq, D*Sq, pos0, 0, l.rope);
    }
    float *katt = kcat, *vatt = vcat;
    if(!l.cache){
        for(b = 0; b < B; ++b){
            gemm_cpu(0, 0, E, Sk_in, E, 1, l.weights + E*E, E, src + (size_t)b*E*Sk_in, Sk_in, 0, kcat + (size_t)b*E*Sk_in, Sk_in);
            gemm_cpu(0, 0, E, Sk_in, E, 1, l.weights + 2*E*E, E, src + (size_t)b*E*Sk_in, Sk_in, 0, vcat + (size_t)b*E*Sk_in, Sk_in);
        }
        for(b = 0; b < B; ++b){
            rope_mats(kcat + (size_t)b*E*Sk_in, H, D, Sk_in, Sk_in, D*Sk_in, pos0, 0, l.rope);
        }
    }else{
        katt = al->cache_k;
        vatt = al->cache_v;
    }
    for(b = 0; b < B; ++b){
        for(h = 0; h < H; ++h){
            float *qh = qcat + (size_t)b*E*Sq + (size_t)h*D*Sq;
            float *kh = katt + (size_t)b*E*Sk_buf + (size_t)h*D*Sk_buf;
            float *ph = p + ((size_t)b*H + h)*Sq*Sk_att;
            gemm_cpu(1, 0, Sq, Sk_att, D, scale, qh, Sq, kh, Sk_buf, 0, ph, Sk_att);
        }
    }
    mask_softmax(p, B*H, Sq, Sk_att, pos0, l.causal && l.from < 0);
    for(b = 0; b < B; ++b){
        for(h = 0; h < H; ++h){
            float *vh = vatt + (size_t)b*E*Sk_buf + (size_t)h*D*Sk_buf;
            float *ph = p + ((size_t)b*H + h)*Sq*Sk_att;
            float *oh = ocat + (size_t)b*E*Sq + (size_t)h*D*Sq;
            gemm_cpu(0, 1, D, Sq, Sk_att, 1, vh, Sk_buf, ph, Sk_att, 0, oh, Sq);
        }
    }

    // dOcat = Wo^T dY
    for(b = 0; b < B; ++b){
        gemm_cpu(1, 0, E, Sq, E, 1, l.weights + 3*E*E, E, dY + (size_t)b*E*Sq, Sq, 0, docat + (size_t)b*E*Sq, Sq);
    }
    // per (b, h): dp = dO^T Vh (the raw score gradient) and dv = dO P
    for(b = 0; b < B; ++b){
        for(h = 0; h < H; ++h){
            float *vh = vatt + (size_t)b*E*Sk_buf + (size_t)h*D*Sk_buf;
            float *doh = docat + (size_t)b*E*Sq + (size_t)h*D*Sq;
            float *ph = p + ((size_t)b*H + h)*Sq*Sk_att;
            float *dph = dp + ((size_t)b*H + h)*Sq*Sk_att;
            float *dvh = dv + (size_t)b*E*Sk_att + (size_t)h*D*Sk_att;
            gemm_cpu(1, 0, Sq, Sk_att, D, 1, doh, Sq, vh, Sk_buf, 0, dph, Sk_att);
            gemm_cpu(0, 0, D, Sk_att, Sq, 1, doh, Sq, ph, Sk_att, 0, dvh, Sk_att);
        }
    }
    // the softmax backward turns the raw score gradient into dS; dq and dk read
    // dS, so this runs before they do -- the same order as the GPU backward
    softmax_bwd(dp, p, B*H, Sq, Sk_att);
    // per (b, h): dq = scale Kh dS^T; dk = scale Qh dS
    for(b = 0; b < B; ++b){
        for(h = 0; h < H; ++h){
            float *qh = qcat + (size_t)b*E*Sq + (size_t)h*D*Sq;
            float *kh = katt + (size_t)b*E*Sk_buf + (size_t)h*D*Sk_buf;
            float *dph = dp + ((size_t)b*H + h)*Sq*Sk_att;
            float *dqh = dq + (size_t)b*E*Sq + (size_t)h*D*Sq;
            float *dkh = dk + (size_t)b*E*Sk_att + (size_t)h*D*Sk_att;
            gemm_cpu(0, 1, D, Sq, Sk_att, scale, kh, Sk_buf, dph, Sk_att, 0, dqh, Sq);
            gemm_cpu(0, 0, D, Sk_att, Sq, scale, qh, Sq, dph, Sk_att, 0, dkh, Sk_att);
        }
    }
    // the inverse RoPE on dQ' (positions [pos0, ...)) and dK'
    for(b = 0; b < B; ++b){
        rope_mats(dq + (size_t)b*E*Sq, H, D, Sq, Sq, D*Sq, pos0, 1, l.rope);
    }
    if(l.cache){
        // only the new columns [pos0, pos0+Sq) flow anywhere; they sit at their
        // absolute positions (the cached ones were rotated when written and are
        // constants now)
        rope_mats(dk + pos0, B*H, D, Sq, Sk_att, D*Sk_att, pos0, 1, l.rope);
    }else{
        for(b = 0; b < B; ++b){
            rope_mats(dk + (size_t)b*E*Sk_att, H, D, Sk_att, Sk_att, D*Sk_att, pos0, 1, l.rope);
        }
    }

    // the weight gradients accumulate into l.weight_updates (beta = 1, the repo
    // convention: the update consumes or zeroes them)
    //   with cache=1 only the new columns of dK/dV touch the weights, and the
    //   source of K/V is this layer's input x
    for(b = 0; b < B; ++b){
        // dWout += dY[b] Ocat[b]^T
        gemm_cpu(0, 1, E, E, Sq, 1, dY + (size_t)b*E*Sq, Sq, ocat + (size_t)b*E*Sq, Sq, 1, l.weight_updates + 3*E*E, E);
        // dWq += dQ[b] x[b]^T
        gemm_cpu(0, 1, E, E, Sq, 1, dq + (size_t)b*E*Sq, Sq, x + (size_t)b*E*Sq, Sq, 1, l.weight_updates, E);
        if(l.cache){
            float *dkn = dk + (size_t)b*E*Sk_att + pos0;
            float *dvn = dv + (size_t)b*E*Sk_att + pos0;
            gemm_cpu(0, 1, E, E, Sq, 1, dkn, Sk_att, x + (size_t)b*E*Sq, Sq, 1, l.weight_updates + E*E, E);
            gemm_cpu(0, 1, E, E, Sq, 1, dvn, Sk_att, x + (size_t)b*E*Sq, Sq, 1, l.weight_updates + 2*E*E, E);
        }else{
            gemm_cpu(0, 1, E, E, Sk_att, 1, dk + (size_t)b*E*Sk_att, Sk_att, src + (size_t)b*E*Sk_in, Sk_in, 1, l.weight_updates + E*E, E);
            gemm_cpu(0, 1, E, E, Sk_att, 1, dv + (size_t)b*E*Sk_att, Sk_att, src + (size_t)b*E*Sk_in, Sk_in, 1, l.weight_updates + 2*E*E, E);
        }
    }
    // the input gradient AXPs into net.delta (the previous layer's delta); with
    // from= set the K/V gradient goes to the from layer's delta instead (D9)
    for(b = 0; b < B; ++b){
        gemm_cpu(1, 0, E, Sq, E, 1, l.weights, E, dq + (size_t)b*E*Sq, Sq, 1, net.delta + (size_t)b*E*Sq, Sq);
        if(l.cache){
            float *dkn = dk + (size_t)b*E*Sk_att + pos0;
            float *dvn = dv + (size_t)b*E*Sk_att + pos0;
            gemm_cpu(1, 0, E, Sq, E, 1, l.weights + E*E, E, dkn, Sk_att, 1, net.delta + (size_t)b*E*Sq, Sq);
            gemm_cpu(1, 0, E, Sq, E, 1, l.weights + 2*E*E, E, dvn, Sk_att, 1, net.delta + (size_t)b*E*Sq, Sq);
        }else if(l.from < 0){
            gemm_cpu(1, 0, E, Sk_att, E, 1, l.weights + E*E, E, dk + (size_t)b*E*Sk_att, Sk_att, 1, net.delta + (size_t)b*E*Sq, Sq);
            gemm_cpu(1, 0, E, Sk_att, E, 1, l.weights + 2*E*E, E, dv + (size_t)b*E*Sk_att, Sk_att, 1, net.delta + (size_t)b*E*Sq, Sq);
        }else{
            layer *fl = net.layers + l.from;
            gemm_cpu(1, 0, E, Sk_in, E, 1, l.weights + E*E, E, dk + (size_t)b*E*Sk_att, Sk_att, 1, fl->delta + (size_t)b*E*Sk_in, Sk_in);
            gemm_cpu(1, 0, E, Sk_in, E, 1, l.weights + 2*E*E, E, dv + (size_t)b*E*Sk_att, Sk_att, 1, fl->delta + (size_t)b*E*Sk_in, Sk_in);
        }
    }

    free(qcat);
    free(kcat);
    free(vcat);
    free(p);
    free(ocat);
    free(docat);
    free(dq);
    free(dk);
    free(dv);
    free(dp);
}

// ---------------------------------------------------------------- update

void update_attention_layer(layer l, update_args a)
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

// reset_attention_cache (spec D12): zero the count of every cached [attention]
// layer, keep the capacity. Safe on any net (no-op without attention layers).
// Outside the GPU guard: CPU builds need it too (the kvcache tests call it on a
// CPU net), and darknet.h declares it unconditionally.
void reset_attention_cache(network *net)
{
    int i;
    for(i = 0; i < net->n; ++i){
        layer *l = net->layers + i;
        if(l->type == ATTENTION && l->cache) l->cache_count = 0;
    }
}

// ---------------------------------------------------------------- GPU

#ifdef GPU

void push_attention_layer(layer l)
{
    cuda_push_array(l.weights_gpu, l.weights, l.nweights);
    cuda_push_array(l.weight_updates_gpu, l.weight_updates, l.nweights);
}

void pull_attention_layer(layer l)
{
    cuda_pull_array(l.weights_gpu, l.weights, l.nweights);
    cuda_pull_array(l.weight_updates_gpu, l.weight_updates, l.nweights);
}

void forward_attention_layer_gpu(layer l, network net)
{
    // the real layer holds the cache and scratch state (header comment): the
    // network loop passes the layer by value, so growing it on the copy would
    // lose the buffers and the count between steps
    layer *al = net.layers + net.index;
    attn_shapes sh = attn_shape(l, net, al->cache_count);
    int E = sh.E, H = sh.H, D = sh.D, Sq = sh.Sq, B = l.batch;
    int Sk_in = sh.Sk_in, pos0 = sh.pos0;
    float *x_gpu = net.input_gpu;
    float *src_gpu = (l.from < 0) ? x_gpu : net.layers[l.from].output_gpu;

    if(l.cache) attn_grow_cache_gpu(al, pos0 + Sq);
    int Sk_att = l.cache ? (pos0 + Sq) : Sk_in;

    size_t need = attn_scratch_size(B, E, H, Sq, Sk_in, Sk_att);
    attn_grow_scratch(al, need);
    attn_bufs bufs = attn_offsets(al->scratch_gpu, B, E, H, Sq, Sk_in, Sk_att);

    float scale = 1.0f/sqrtf((float)D);
    // the projections, batched over the samples (the weights are the same A for
    // every batch element: strideA = 0)
    gemm_sb_gpu(0, 0, E, Sq, E, 1, l.weights_gpu, E, 0,
                x_gpu, Sq, (long long)E*Sq, bufs.qcat, Sq, (long long)E*Sq, 0, B);
    gemm_sb_gpu(0, 0, E, Sk_in, E, 1, l.weights_gpu + E*E, E, 0,
                src_gpu, Sk_in, (long long)E*Sk_in, bufs.kcat, Sk_in, (long long)E*Sk_in, 0, B);
    gemm_sb_gpu(0, 0, E, Sk_in, E, 1, l.weights_gpu + 2*E*E, E, 0,
                src_gpu, Sk_in, (long long)E*Sk_in, bufs.vcat, Sk_in, (long long)E*Sk_in, 0, B);
    // RoPE in place on Q and K, at their own positions
    rope_rotate_gpu(bufs.qcat, B*H, D, Sq, Sq, D*Sq, pos0, 0, l.rope);
    rope_rotate_gpu(bufs.kcat, B*H, D, Sk_in, Sk_in, D*Sk_in, pos0, 0, l.rope);
    float *kh = bufs.kcat, *vh = bufs.vcat;
    int kh_ld = Sk_in, kh_stride = D*Sk_in;
    if(l.cache){
        // append the rotated K/V at [pos0, pos0+Sq); the attention reads the
        // whole cache (B, E, cap): the (b, h) slice sits at bh*D*cap
        append_kv_gpu(bufs.kcat, bufs.vcat, al->cache_k_gpu, al->cache_v_gpu,
                      B, E, Sq, al->cache_cap, pos0);
        kh = al->cache_k_gpu;
        vh = al->cache_v_gpu;
        kh_ld = al->cache_cap;
        kh_stride = D*al->cache_cap;
    }
    // QK^T: one batch element per (sample, head), uniform strides
    gemm_sb_gpu(1, 0, Sq, Sk_att, D, scale, bufs.qcat, Sq, (long long)D*Sq,
                kh, kh_ld, (long long)kh_stride, bufs.p, Sk_att, (long long)Sq*Sk_att, 0, B*H);
    // mask + softmax over the keys
    mask_softmax_gpu(bufs.p, B*H, Sq, Sk_att, pos0, l.causal && l.from < 0);
    // O = Vh P^T, written straight into the concatenated ocat (B, E, Sq): the
    // (b, h) slice is at bh*D*Sq, so the concat is free
    gemm_sb_gpu(0, 1, D, Sq, Sk_att, 1, vh, kh_ld, (long long)kh_stride,
                bufs.p, Sk_att, (long long)Sq*Sk_att, bufs.ocat, Sq, (long long)D*Sq, 0, B*H);
    // Y = Wo Ocat, batched over the samples, into the layer's device output
    gemm_sb_gpu(0, 0, E, Sq, E, 1, l.weights_gpu + 3*E*E, E, 0,
                bufs.ocat, Sq, (long long)E*Sq, l.output_gpu, Sq, (long long)E*Sq, 0, B);
    if(l.cache) al->cache_count += Sq;
}

void backward_attention_layer_gpu(layer l, network net)
{
    // the real layer holds the cache and scratch state (header comment); the
    // forward this backward follows advanced a cached count by exactly Sq
    layer *al = net.layers + net.index;
    int cache_count = al->cache_count;
    attn_shapes sh = attn_shape(l, net, cache_count);
    int E = sh.E, H = sh.H, D = sh.D, Sq = sh.Sq, B = l.batch;
    int Sk_in = sh.Sk_in;
    int pos0 = l.cache ? (cache_count - Sq) : 0;
    int Sk_att = l.cache ? cache_count : Sk_in;
    float *x_gpu = net.input_gpu;
    float *src_gpu = (l.from < 0) ? x_gpu : net.layers[l.from].output_gpu;
    float *dY = l.delta_gpu;

    size_t need = attn_scratch_size(B, E, H, Sq, Sk_in, Sk_att);
    attn_grow_scratch(al, need);
    attn_bufs bufs = attn_offsets(al->scratch_gpu, B, E, H, Sq, Sk_in, Sk_att);

    float scale = 1.0f/sqrtf((float)D);
    // recompute the forward quantities this backward needs (mirrors the CPU
    // backward's recompute block, term for term): Q' (post-RoPE), the score
    // matrix P and Ocat; with cache=1 the K/V are already in the cache
    gemm_sb_gpu(0, 0, E, Sq, E, 1, l.weights_gpu, E, 0,
                x_gpu, Sq, (long long)E*Sq, bufs.qcat, Sq, (long long)E*Sq, 0, B);
    rope_rotate_gpu(bufs.qcat, B*H, D, Sq, Sq, D*Sq, pos0, 0, l.rope);
    float *kh, *vh;
    int kh_ld, kh_stride;
    if(!l.cache){
        gemm_sb_gpu(0, 0, E, Sk_in, E, 1, l.weights_gpu + E*E, E, 0,
                    src_gpu, Sk_in, (long long)E*Sk_in, bufs.kcat, Sk_in, (long long)E*Sk_in, 0, B);
        gemm_sb_gpu(0, 0, E, Sk_in, E, 1, l.weights_gpu + 2*E*E, E, 0,
                    src_gpu, Sk_in, (long long)E*Sk_in, bufs.vcat, Sk_in, (long long)E*Sk_in, 0, B);
        rope_rotate_gpu(bufs.kcat, B*H, D, Sk_in, Sk_in, D*Sk_in, pos0, 0, l.rope);
        kh = bufs.kcat;
        vh = bufs.vcat;
        kh_ld = Sk_in;
        kh_stride = D*Sk_in;
    }else{
        kh = al->cache_k_gpu;
        vh = al->cache_v_gpu;
        kh_ld = al->cache_cap;
        kh_stride = D*al->cache_cap;
    }
    gemm_sb_gpu(1, 0, Sq, Sk_att, D, scale, bufs.qcat, Sq, (long long)D*Sq,
                kh, kh_ld, (long long)kh_stride, bufs.p, Sk_att, (long long)Sq*Sk_att, 0, B*H);
    // the raw scores become the probability matrix P -- the same mask_softmax
    // the CPU backward applies at this point (line "mask_softmax(p, ...)") and
    // the forward applies to its own p. softmax_bwd, dv and dWout all read P,
    // never the scores
    mask_softmax_gpu(bufs.p, B*H, Sq, Sk_att, pos0, l.causal && l.from < 0);
    gemm_sb_gpu(0, 1, D, Sq, Sk_att, 1, vh, kh_ld, (long long)kh_stride,
                bufs.p, Sk_att, (long long)Sq*Sk_att, bufs.ocat, Sq, (long long)D*Sq, 0, B*H);

    // dOcat = Wo^T dY, batched over the samples
    gemm_sb_gpu(1, 0, E, Sq, E, 1, l.weights_gpu + 3*E*E, E, 0,
                dY, Sq, (long long)E*Sq, bufs.docat, Sq, (long long)E*Sq, 0, B);
    // dp = dO^T Vh (dO is the (b, h) slice of docat at bh*D*Sq). The V buffer
    // shares the K buffer's row stride and leading dimension (kh_ld/kh_stride),
    // so they carry over; the operand itself is vh, as in the CPU backward's
    // "gemm_cpu(1, 0, Sq, Sk_att, D, 1, doh, Sq, vh, Sk_buf, ...)"
    gemm_sb_gpu(1, 0, Sq, Sk_att, D, 1, bufs.docat, Sq, (long long)D*Sq,
                vh, kh_ld, (long long)kh_stride, bufs.dp, Sk_att, (long long)Sq*Sk_att, 0, B*H);
    softmax_bwd_gpu(bufs.dp, bufs.p, B*H, Sq, Sk_att);
    // dq = scale Kh dp^T; dk = scale Qh dp; dv = dO p
    gemm_sb_gpu(0, 1, D, Sq, Sk_att, scale, kh, kh_ld, (long long)kh_stride,
                bufs.dp, Sk_att, (long long)Sq*Sk_att, bufs.dq, Sq, (long long)D*Sq, 0, B*H);
    gemm_sb_gpu(0, 0, D, Sk_att, Sq, scale, bufs.qcat, Sq, (long long)D*Sq,
                bufs.dp, Sk_att, (long long)Sq*Sk_att, bufs.dk, Sk_att, (long long)D*Sk_att, 0, B*H);
    gemm_sb_gpu(0, 0, D, Sk_att, Sq, 1, bufs.docat, Sq, (long long)D*Sq,
                bufs.p, Sk_att, (long long)Sq*Sk_att, bufs.dv, Sk_att, (long long)D*Sk_att, 0, B*H);
    // the inverse RoPE on dQ' and dK'
    rope_rotate_gpu(bufs.dq, B*H, D, Sq, Sq, D*Sq, pos0, 1, l.rope);
    if(l.cache){
        rope_rotate_gpu(bufs.dk + pos0, B*H, D, Sq, Sk_att, D*Sk_att, pos0, 1, l.rope);
    }else{
        rope_rotate_gpu(bufs.dk, B*H, D, Sk_att, Sk_att, D*Sk_att, pos0, 1, l.rope);
    }

    // the weight gradients accumulate into l.weight_updates_gpu (beta = 1);
    // the input gradient accumulates into net.delta_gpu and, with from= set,
    // into net.layers[from].delta_gpu (D10: device only, no host round-trip --
    // statement 13 compares the pulled device delta against the CPU run)
    int b;
    for(b = 0; b < B; ++b){
        // dWout += dY[b] Ocat[b]^T
        gemm_gpu(0, 1, E, E, Sq, 1, dY + (size_t)b*E*Sq, Sq, bufs.ocat + (size_t)b*E*Sq, Sq,
                 1, l.weight_updates_gpu + 3*E*E, E);
        // dWq += dQ[b] x[b]^T
        gemm_gpu(0, 1, E, E, Sq, 1, bufs.dq + (size_t)b*E*Sq, Sq, x_gpu + (size_t)b*E*Sq, Sq,
                 1, l.weight_updates_gpu, E);
        if(l.cache){
            float *dkn = bufs.dk + (size_t)b*E*Sk_att + pos0;
            float *dvn = bufs.dv + (size_t)b*E*Sk_att + pos0;
            gemm_gpu(0, 1, E, E, Sq, 1, dkn, Sk_att, x_gpu + (size_t)b*E*Sq, Sq,
                     1, l.weight_updates_gpu + E*E, E);
            gemm_gpu(0, 1, E, E, Sq, 1, dvn, Sk_att, x_gpu + (size_t)b*E*Sq, Sq,
                     1, l.weight_updates_gpu + 2*E*E, E);
            // net.delta_gpu[b] += Wq^T dQ[b] + Wk^T dK_new[b] + Wv^T dV_new[b]
            gemm_gpu(1, 0, E, Sq, E, 1, l.weights_gpu, E, bufs.dq + (size_t)b*E*Sq, Sq,
                     1, net.delta_gpu + (size_t)b*E*Sq, Sq);
            gemm_gpu(1, 0, E, Sq, E, 1, l.weights_gpu + E*E, E, dkn, Sk_att,
                     1, net.delta_gpu + (size_t)b*E*Sq, Sq);
            gemm_gpu(1, 0, E, Sq, E, 1, l.weights_gpu + 2*E*E, E, dvn, Sk_att,
                     1, net.delta_gpu + (size_t)b*E*Sq, Sq);
        }else if(l.from < 0){
            gemm_gpu(0, 1, E, E, Sk_att, 1, bufs.dk + (size_t)b*E*Sk_att, Sk_att, src_gpu + (size_t)b*E*Sk_in, Sk_in,
                     1, l.weight_updates_gpu + E*E, E);
            gemm_gpu(0, 1, E, E, Sk_att, 1, bufs.dv + (size_t)b*E*Sk_att, Sk_att, src_gpu + (size_t)b*E*Sk_in, Sk_in,
                     1, l.weight_updates_gpu + 2*E*E, E);
            gemm_gpu(1, 0, E, Sq, E, 1, l.weights_gpu, E, bufs.dq + (size_t)b*E*Sq, Sq,
                     1, net.delta_gpu + (size_t)b*E*Sq, Sq);
            gemm_gpu(1, 0, E, Sk_att, E, 1, l.weights_gpu + E*E, E, bufs.dk + (size_t)b*E*Sk_att, Sk_att,
                     1, net.delta_gpu + (size_t)b*E*Sq, Sq);
            gemm_gpu(1, 0, E, Sk_att, E, 1, l.weights_gpu + 2*E*E, E, bufs.dv + (size_t)b*E*Sk_att, Sk_att,
                     1, net.delta_gpu + (size_t)b*E*Sq, Sq);
        }else{
            layer *fl = net.layers + l.from;
            gemm_gpu(0, 1, E, E, Sk_att, 1, bufs.dk + (size_t)b*E*Sk_att, Sk_att, src_gpu + (size_t)b*E*Sk_in, Sk_in,
                     1, l.weight_updates_gpu + E*E, E);
            gemm_gpu(0, 1, E, E, Sk_att, 1, bufs.dv + (size_t)b*E*Sk_att, Sk_att, src_gpu + (size_t)b*E*Sk_in, Sk_in,
                     1, l.weight_updates_gpu + 2*E*E, E);
            gemm_gpu(1, 0, E, Sq, E, 1, l.weights_gpu, E, bufs.dq + (size_t)b*E*Sq, Sq,
                     1, net.delta_gpu + (size_t)b*E*Sq, Sq);
            gemm_gpu(1, 0, E, Sk_in, E, 1, l.weights_gpu + E*E, E, bufs.dk + (size_t)b*E*Sk_att, Sk_att,
                     1, fl->delta_gpu + (size_t)b*E*Sk_in, Sk_in);
            gemm_gpu(1, 0, E, Sk_in, E, 1, l.weights_gpu + 2*E*E, E, bufs.dv + (size_t)b*E*Sk_att, Sk_att,
                     1, fl->delta_gpu + (size_t)b*E*Sk_in, Sk_in);
        }
    }
}

void update_attention_layer_gpu(layer l, update_args a)
{
    float learning_rate = a.learning_rate*l.learning_rate_scale;
    float momentum = a.momentum;
    float decay = a.decay;
    int batch = a.batch;
    int n = l.nweights;
    if(a.adamw){
        adamw_update_gpu(l.weights_gpu, l.weight_updates_gpu, l.m_gpu, l.v_gpu, n, a.B1, a.B2, a.eps, decay, learning_rate, batch, a.t);
        return;
    }
    if(a.adam){
        adam_update_gpu(l.weights_gpu, l.weight_updates_gpu, l.m_gpu, l.v_gpu, a.B1, a.B2, a.eps, decay, learning_rate, n, batch, a.t);
        return;
    }
    axpy_gpu(n, -decay*batch, l.weights_gpu, 1, l.weight_updates_gpu, 1);
    axpy_gpu(n, learning_rate/batch, l.weight_updates_gpu, 1, l.weights_gpu, 1);
    scal_gpu(n, momentum, l.weight_updates_gpu, 1);
}

#endif