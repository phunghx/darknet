// tests/attentionref.c -- [attention]: spec .planmcp/spec-m3a-sequence-core.md
// statements 8-13 (parse, value, hand cases, gradient, batch, GPU).
//
// The oracle (at_forward / at_backward / at_loss below) is written in double
// from spec section 1 -- the frozen maths: projections, head split, scale
// 1/sqrt(D), causal mask (key j > pos0 + i removed, diagonal kept), RoPE (pair
// j, angle t * 10000^(-2j/D)), softmax over keys with the row max subtracted,
// PV, and the output projection -- in a different structure from src/ (explicit
// (b, h, d, i) loops, no gemm), sharing nothing with it. Every hand number
// carries its derivation, written from the spec before any library code. No
// expected number is copied from an implementation's output.
//
// The FD of statement 11 perturbs the ORACLE's double inputs/weights and takes
// the central difference (step 1e-5) of the oracle loss L = <dY, y>; it is
// compared to the layer's own gradient output (weight_updates, net.delta less
// its pre-fill, the from-layer delta less its pre-fill) at 1e-3 max(1,|g|). The
// layer backward AXPy's the gradient of L, so there is no sign flip here.
//
// Refusals run in children forked before any CUDA call; the test nets run CPU
// (gpu_index = -1), the GPU row is #ifdef GPU and SKIPs otherwise.
#include "m3a.h"
#include "attention_layer.h"

#include <string.h>

#define AT_TMP  "obj/attentionref.tmp.cfg"

// ---------------------------------------------------------------- the oracle

typedef struct {
    int B, E, H, D, Sq, Sk, pos0;
    int mask, rope;
    double *x, *src, *w;    // (B, E, Sq), (B, E, Sk), 4*E*E
    double *q, *k, *v;      // (B, H, D, Sq), (B, H, D, Sk), (B, H, D, Sk)
    double *p;              // (B, H, Sq, Sk)
    double *ocat;           // (B, E, Sq)
    double *y;              // (B, E, Sq)
    double *scores;         // scratch, Sk
    double maxs;            // the largest surviving (post-mask) score, reported
} at_fwd;

#define AT_Q(r, b, h, d, i) (((((size_t)(b)*(r)->H + (h))*(r)->D + (d))*(r)->Sq) + (i))
#define AT_K(r, b, h, d, j) (((((size_t)(b)*(r)->H + (h))*(r)->D + (d))*(r)->Sk) + (j))
#define AT_P(r, b, h, i, j) (((((size_t)(b)*(r)->H + (h))*(r)->Sq + (i))*(r)->Sk) + (j))
#define AT_X(r, b, c, t)    ((((size_t)(b)*(r)->E + (c))*(r)->Sq) + (t))
#define AT_SRC(r, b, c, t)  ((((size_t)(b)*(r)->E + (c))*(r)->Sk) + (t))

// In-place RoPE on one (D x cols) head matrix at position pos0 (double). The
// spec's frozen formula: pair j covers the adjacent rows 2j, 2j+1; the angle
// is a = (pos0 + col) * 10000^(-2j/D); x'_2j = x_2j cos a - x_2j+1 sin a,
// x'_2j+1 = x_2j sin a + x_2j cos a; inverse rotates by -a.
static void at_rope_mat(double *x, int D, int cols, int pos0, int inverse)
{
    int s, j;
    for(s = 0; s < cols; ++s){
        double t = (double)(pos0 + s);
        for(j = 0; j < D/2; ++j){
            double a = t * pow(10000.0, -2.0*(double)j/(double)D);
            if(inverse) a = -a;
            double *x0 = x + (size_t)(2*j)*cols + s;
            double *x1 = x0 + cols;
            double v0 = *x0, v1 = *x1;
            *x0 = v0*cos(a) - v1*sin(a);
            *x1 = v0*sin(a) + v1*cos(a);
        }
    }
}

// The forward, from spec section 1. Fills r->y from r->x, r->src and r->w.
static void at_forward(at_fwd *r)
{
    int b, h, d, i, j, e, c;
    // Projections: Q from x, K and V from src. Wqkv is (3E x E) row-major
    // (row = output channel): Q rows [0, E), K [E, 2E), V [2E, 3E). Head h
    // owns the channels [h*D, (h+1)*D).
    for(b = 0; b < r->B; ++b)
        for(h = 0; h < r->H; ++h)
            for(d = 0; d < r->D; ++d){
                int cq = h*r->D + d;
                for(i = 0; i < r->Sq; ++i){
                    double s = 0;
                    for(e = 0; e < r->E; ++e) s += r->w[cq*r->E + e] * r->x[AT_X(r, b, e, i)];
                    r->q[AT_Q(r, b, h, d, i)] = s;
                }
                for(j = 0; j < r->Sk; ++j){
                    double s = 0, sv = 0;
                    for(e = 0; e < r->E; ++e){
                        s  += r->w[(r->E + cq)*r->E + e] * r->src[AT_SRC(r, b, e, j)];
                        sv += r->w[(2*r->E + cq)*r->E + e] * r->src[AT_SRC(r, b, e, j)];
                    }
                    r->k[AT_K(r, b, h, d, j)] = s;
                    r->v[AT_K(r, b, h, d, j)] = sv;
                }
            }
    // RoPE on Q and K only (D8), at their own positions [pos0, ...)
    if(r->rope){
        for(b = 0; b < r->B; ++b)
            for(h = 0; h < r->H; ++h){
                at_rope_mat(r->q + AT_Q(r, b, h, 0, 0), r->D, r->Sq, r->pos0, 0);
                at_rope_mat(r->k + AT_K(r, b, h, 0, 0), r->D, r->Sk, r->pos0, 0);
            }
    }
    // S = Qh_i . Kh_j / sqrt(D); the causal mask removes key j > pos0 + i (the
    // diagonal is kept); P = softmax over j with the row max subtracted. The
    // mask writes -1e300 for the removed keys: exp(-1e300 - m) underflows to
    // exactly 0.0, the bit pattern expf(-INFINITY) gives, with no inf arithmetic.
    r->maxs = 0;
    for(b = 0; b < r->B; ++b)
        for(h = 0; h < r->H; ++h)
            for(i = 0; i < r->Sq; ++i){
                double m = -1e300;
                for(j = 0; j < r->Sk; ++j){
                    double s = 0;
                    for(d = 0; d < r->D; ++d) s += r->q[AT_Q(r, b, h, d, i)] * r->k[AT_K(r, b, h, d, j)];
                    s /= sqrt((double)r->D);
                    if(r->mask && j > r->pos0 + i) s = -1e300;
                    if(s > r->maxs) r->maxs = s;
                    r->scores[j] = s;
                    if(s > m) m = s;
                }
                double sum = 0;
                for(j = 0; j < r->Sk; ++j) sum += exp(r->scores[j] - m);
                for(j = 0; j < r->Sk; ++j) r->p[AT_P(r, b, h, i, j)] = exp(r->scores[j] - m) / sum;
            }
    // O[b, h, d, i] = sum_j P[i, j] Vh[d, j], heads concatenated in head order;
    // Y = Wo Ocat (Wo is the (E x E) block at rows [3E, 4E) of the weight block)
    for(b = 0; b < r->B; ++b)
        for(h = 0; h < r->H; ++h)
            for(d = 0; d < r->D; ++d)
                for(i = 0; i < r->Sq; ++i){
                    double s = 0;
                    for(j = 0; j < r->Sk; ++j) s += r->p[AT_P(r, b, h, i, j)] * r->v[AT_K(r, b, h, d, j)];
                    r->ocat[AT_X(r, b, h*r->D + d, i)] = s;
                }
    for(b = 0; b < r->B; ++b)
        for(e = 0; e < r->E; ++e)
            for(i = 0; i < r->Sq; ++i){
                double s = 0;
                for(c = 0; c < r->E; ++c) s += r->w[(3*r->E + e)*r->E + c] * r->ocat[AT_X(r, b, c, i)];
                r->y[AT_X(r, b, e, i)] = s;
            }
}

// The oracle loss L = <dY, y> (double), the function the backward differentiates.
static double at_loss(const at_fwd *r, const double *dY)
{
    int b, e, i;
    double s = 0;
    for(b = 0; b < r->B; ++b)
        for(e = 0; e < r->E; ++e)
            for(i = 0; i < r->Sq; ++i) s += dY[AT_X(r, b, e, i)] * r->y[AT_X(r, b, e, i)];
    return s;
}// The oracle backward. dY is the layer's delta (B, E, Sq); dx the input
// gradient, dsrc the source gradient, dW the 4*E*E weight gradient. With
// src == x (from unset) the K/V gradient flows into dx as well, exactly as the
// layer routes it; with from= set the K/V gradient goes to dsrc instead (D9).
static void at_backward(const at_fwd *r, const double *dY, double *dx, double *dsrc, double *dW)
{
    int B = r->B, E = r->E, H = r->H, D = r->D, Sq = r->Sq, Sk = r->Sk;
    int b, h, d, i, j, e, c;
    double scale = 1.0 / sqrt((double)D);
    double *docat = (double *)calloc((size_t)B*E*Sq, sizeof(double));
    double *dqcat = (double *)calloc((size_t)B*E*Sq, sizeof(double));
    double *dkcat = (double *)calloc((size_t)B*E*Sk, sizeof(double));
    double *dvcat = (double *)calloc((size_t)B*E*Sk, sizeof(double));
    double *dp = (double *)calloc((size_t)Sq*Sk, sizeof(double));

    // dOcat = Wo^T dY
    for(b = 0; b < B; ++b)
        for(c = 0; c < E; ++c)
            for(i = 0; i < Sq; ++i){
                double s = 0;
                for(e = 0; e < E; ++e) s += dY[AT_X(r, b, e, i)] * r->w[(3*E + e)*E + c];
                docat[AT_X(r, b, c, i)] = s;
            }
    // per (b, h): dp = dO^T Vh (raw); softmax backward; dq = scale Kh dS^T;
    //           dk = scale Qh dS; dv = dO p
    for(b = 0; b < B; ++b)
        for(h = 0; h < H; ++h){
            for(i = 0; i < Sq; ++i)
                for(j = 0; j < Sk; ++j){
                    double s = 0;
                    for(d = 0; d < D; ++d) s += docat[AT_X(r, b, h*D + d, i)] * r->v[AT_K(r, b, h, d, j)];
                    dp[(size_t)i*Sk + j] = s;
                }
            for(i = 0; i < Sq; ++i){
                double cs = 0;
                for(j = 0; j < Sk; ++j) cs += r->p[AT_P(r, b, h, i, j)] * dp[(size_t)i*Sk + j];
                for(j = 0; j < Sk; ++j) dp[(size_t)i*Sk + j] = r->p[AT_P(r, b, h, i, j)] * (dp[(size_t)i*Sk + j] - cs);
            }
            for(d = 0; d < D; ++d)
                for(i = 0; i < Sq; ++i){
                    double s = 0;
                    for(j = 0; j < Sk; ++j) s += r->k[AT_K(r, b, h, d, j)] * dp[(size_t)i*Sk + j];
                    dqcat[AT_X(r, b, h*D + d, i)] = scale * s;
                }
            for(d = 0; d < D; ++d)
                for(j = 0; j < Sk; ++j){
                    double s = 0;
                    for(i = 0; i < Sq; ++i) s += r->q[AT_Q(r, b, h, d, i)] * dp[(size_t)i*Sk + j];
                    dkcat[AT_SRC(r, b, h*D + d, j)] = scale * s;
                }
            for(d = 0; d < D; ++d)
                for(j = 0; j < Sk; ++j){
                    double s = 0;
                    for(i = 0; i < Sq; ++i) s += docat[AT_X(r, b, h*D + d, i)] * r->p[AT_P(r, b, h, i, j)];
                    dvcat[AT_SRC(r, b, h*D + d, j)] = s;
                }
        }
    // the inverse RoPE on dQ (positions pos0 + i) and dK (positions pos0 + j)
    if(r->rope){
        for(b = 0; b < B; ++b)
            for(h = 0; h < H; ++h){
                at_rope_mat(dqcat + ((size_t)b*E + h*D)*Sq, D, Sq, r->pos0, 1);
                at_rope_mat(dkcat + ((size_t)b*E + h*D)*Sk, D, Sk, r->pos0, 1);
            }
    }
    // the weight gradients (row-major: dW[out_row, in_col])
    for(e = 0; e < E; ++e)                       // dWo[e, c] += sum dY[b,e,i] ocat[b,c,i]
        for(c = 0; c < E; ++c){
            double s = 0;
            for(b = 0; b < B; ++b)
                for(i = 0; i < Sq; ++i) s += dY[AT_X(r, b, e, i)] * r->ocat[AT_X(r, b, c, i)];
            dW[(3*E + e)*E + c] = s;
        }
    for(c = 0; c < E; ++c)                       // dWq[c, e] += sum dqcat[b,c,i] x[b,e,i]
        for(e = 0; e < E; ++e){
            double s = 0;
            for(b = 0; b < B; ++b)
                for(i = 0; i < Sq; ++i) s += dqcat[AT_X(r, b, c, i)] * r->x[AT_X(r, b, e, i)];
            dW[c*E + e] = s;
        }
    for(c = 0; c < E; ++c)                       // dWk[c, e] += sum dkcat[b,c,j] src[b,e,j]
        for(e = 0; e < E; ++e){
            double s = 0;
            for(b = 0; b < B; ++b)
                for(j = 0; j < Sk; ++j) s += dkcat[AT_SRC(r, b, c, j)] * r->src[AT_SRC(r, b, e, j)];
            dW[(E + c)*E + e] = s;
        }
    for(c = 0; c < E; ++c)                       // dWv[c, e] += sum dvcat[b,c,j] src[b,e,j]
        for(e = 0; e < E; ++e){
            double s = 0;
            for(b = 0; b < B; ++b)
                for(j = 0; j < Sk; ++j) s += dvcat[AT_SRC(r, b, c, j)] * r->src[AT_SRC(r, b, e, j)];
            dW[(2*E + c)*E + e] = s;
        }
    // the input gradient: dx = Wq^T dqcat, plus Wk^T dkcat + Wv^T dvcat when the
    // K/V source is the input itself (from unset)
    for(b = 0; b < B; ++b)
        for(e = 0; e < E; ++e)
            for(i = 0; i < Sq; ++i){
                double s = 0;
                for(c = 0; c < E; ++c) s += r->w[c*E + e] * dqcat[AT_X(r, b, c, i)];
                if(r->src == r->x){
                    for(c = 0; c < E; ++c) s += r->w[(E + c)*E + e] * dkcat[AT_SRC(r, b, c, i)];
                    for(c = 0; c < E; ++c) s += r->w[(2*E + c)*E + e] * dvcat[AT_SRC(r, b, c, i)];
                }
                dx[AT_X(r, b, e, i)] = s;
            }
    // the source gradient (routed anywhere only when from >= 0)
    for(b = 0; b < B; ++b)
        for(e = 0; e < E; ++e)
            for(j = 0; j < Sk; ++j){
                double s = 0;
                for(c = 0; c < E; ++c) s += r->w[(E + c)*E + e] * dkcat[AT_SRC(r, b, c, j)];
                for(c = 0; c < E; ++c) s += r->w[(2*E + c)*E + e] * dvcat[AT_SRC(r, b, c, j)];
                dsrc[AT_SRC(r, b, e, j)] = s;
            }
    free(docat);
    free(dqcat);
    free(dkcat);
    free(dvcat);
    free(dp);
}// ---------------------------------------------------------------- case runner

static double *at_dzeros(size_t n)
{
    double *p = (double *)calloc(n, sizeof(double));
    if(!p) error("at_dzeros: out of memory");
    return p;
}
static double *at_dup(const float *s, size_t n)
{
    double *p = at_dzeros(n);
    size_t i;
    for(i = 0; i < n; ++i) p[i] = (double)s[i];
    return p;
}

// One attention case, run end to end: the float layer and the double oracle on
// the same data. Builds the layer with make_attention_layer and a minimal
// network, runs forward and backward, and checks
//   statement 9  -- the output equals the oracle at 1e-5 (max(1,|ref|));
//   statement 11 -- the backward deltas and weight_updates equal the oracle
//                   backward at 1e-4 max(1,|ref|), and every entry equals the
//                   central difference (step 1e-5) of the oracle loss at
//                   1e-3 max(1,|g|).
// from < 0 is self-attention (src = x, the causal mask on when causal); from = 0
// builds a source layer whose output is src (no causal mask, D9). `scale_x`
// multiplies the input after the fill (the x20 case); `amp_w` is the weight fill
// amplitude (0.3 everywhere, 1.5 in the x20 case -- see the comment there).
// `report` names the case; `maxs` (if not NULL) receives the oracle's largest
// surviving score.
static void at_case(const char *report, int B, int E, int H, int Sq, int Sk,
                    int causal, int rope, int from, float scale_x, float amp_w,
                    uint32_t seed, double *maxs)
{
    int D = E / H;
    size_t nx = (size_t)B*E*Sq, nk = (size_t)B*E*Sk, nw = (size_t)4*E*E;
    size_t np = (size_t)B*H*Sq*Sk;
    int i, j;

    // the float data the layer sees
    float *xf = m3a_buf(nx);
    float *srcf = (from >= 0) ? m3a_buf(nk) : NULL;
    float *wf = m3a_buf(nw), *dYf = m3a_buf(nx), *pref = m3a_buf(nx);
    float *frompref = (from >= 0) ? m3a_buf(nk) : NULL;
    h_fill(xf, nx, seed, 0.5f);
    if(scale_x != 1.0f) for(i = 0; i < (int)nx; ++i) xf[i] *= scale_x;
    if(from >= 0) h_fill(srcf, nk, seed + 1, 0.5f);
    h_fill(wf, nw, seed + 2, amp_w);
    h_fill(dYf, nx, seed + 3, 0.4f);
    h_fill(pref, nx, seed + 4, 0.2f);
    if(from >= 0) h_fill(frompref, nk, seed + 5, 0.2f);

    // the layer and the minimal network. make_attention_layer allocates
    // output/delta/weights/weight_updates; the weights and the delta (dY) are
    // overwritten here, weight_updates starts at zero (the backward accumulates).
    layer l = make_attention_layer(B, E, H, Sq, causal, rope, 0, from, 0);
    memcpy(l.weights, wf, nw * sizeof(float));
    memcpy(l.delta, dYf, nx * sizeof(float));
    memset(l.weight_updates, 0, nw * sizeof(float));

    layer ls[2];
    memset(ls, 0, sizeof ls);
    network n;
    memset(&n, 0, sizeof n);
    n.layers = ls;
    n.input = xf;
    float *srcbuf = NULL, *fromd = NULL;
    if(from < 0){
        ls[0] = l;                 // the attention is layer 0 (self)
        n.n = 1;
        n.index = 0;
    }else{
        srcbuf = m3a_buf(nk);      // the source layer's output (B, E, Sk)
        fromd = m3a_buf(nk);       // the source layer's delta, pre-filled
        memcpy(srcbuf, srcf, nk * sizeof(float));
        memcpy(fromd, frompref, nk * sizeof(float));
        ls[0].output = srcbuf;
        ls[0].delta = fromd;
        ls[0].out_h = 1;
        ls[0].out_w = Sk;
        ls[0].out_c = E;
        ls[1] = l;                 // the attention is layer 1, from = 0
        n.n = 2;
        n.index = 1;
    }
    float *ndelta = m3a_buf(nx);   // net.delta, pre-filled: backward AXPy's dx in
    memcpy(ndelta, pref, nx * sizeof(float));
    n.delta = ndelta;

    l.forward(l, n);

    // the double oracle on the same values (float -> double is exact)
    at_fwd r;
    memset(&r, 0, sizeof r);
    r.B = B; r.E = E; r.H = H; r.D = D; r.Sq = Sq; r.Sk = Sk; r.pos0 = 0;
    r.mask = (from < 0) ? causal : 0;   // D9: from= sets the causal mask off
    r.rope = rope;
    r.x = at_dup(xf, nx);
    r.src = (from >= 0) ? at_dup(srcf, nk) : r.x;   // self: src aliases x
    r.w = at_dup(wf, nw);
    r.q = at_dzeros(nx);
    r.k = at_dzeros(nk);
    r.v = at_dzeros(nk);
    r.p = at_dzeros(np);
    r.ocat = at_dzeros(nx);
    r.y = at_dzeros(nx);
    r.scores = at_dzeros((size_t)Sk);
    at_forward(&r);
    if(maxs) *maxs = r.maxs;

    // statement 9: the output equals the oracle
    {
        double worst = 0;
        for(i = 0; i < (int)nx; ++i){
            double err = fabs((double)l.output[i] - r.y[i]) / fmax(1.0, fabs(r.y[i]));
            if(err > worst || err != err) worst = err;
        }
        M3A_CHECK(worst <= 1e-5, report, "output differs from the oracle (worst %g)", worst);
    }

    // statement 11: the backward. The oracle backward, then the layer backward.
    double *dYd = at_dup(dYf, nx);
    double *dxd = at_dzeros(nx), *dsrcd = at_dzeros(nk), *dWd = at_dzeros(nw);
    at_backward(&r, dYd, dxd, dsrcd, dWd);
    l.backward(l, n);

    {
        double worst = 0;
        for(i = 0; i < (int)nx; ++i){
            double err = fabs((double)(ndelta[i] - pref[i]) - dxd[i]) / fmax(1.0, fabs(dxd[i]));
            if(err > worst || err != err) worst = err;
        }
        M3A_CHECK(worst <= 1e-4, report, "net.delta - prefill differs from the oracle dx (worst %g)", worst);
    }
    if(from >= 0){
        double worst = 0;
        for(j = 0; j < (int)nk; ++j){
            double err = fabs((double)(fromd[j] - frompref[j]) - dsrcd[j]) / fmax(1.0, fabs(dsrcd[j]));
            if(err > worst || err != err) worst = err;
        }
        M3A_CHECK(worst <= 1e-4, report, "the from-layer delta - prefill differs from the oracle dsrc (worst %g)", worst);
    }
    {
        double worst = 0;
        for(i = 0; i < (int)nw; ++i){
            double err = fabs((double)l.weight_updates[i] - dWd[i]) / fmax(1.0, fabs(dWd[i]));
            if(err > worst || err != err) worst = err;
        }
        M3A_CHECK(worst <= 1e-4, report, "weight_updates differs from the oracle dW (worst %g)", worst);
    }

    // statement 11, the FD: the central difference (step 1e-5, double) of the
    // oracle loss L = <dY, y> equals the layer's gradient entry at 1e-3 max(1,|g|).
    // Perturbing the oracle's double inputs/weights and re-running the oracle
    // forward keeps the FD in double (a float-forward FD at this step is noise).
    const double eps = 1e-5;
    {
        double worst = 0;
        for(i = 0; i < (int)nw; ++i){
            double orig = r.w[i];
            r.w[i] = orig + eps; at_forward(&r); double lp = at_loss(&r, dYd);
            r.w[i] = orig - eps; at_forward(&r); double lm = at_loss(&r, dYd);
            r.w[i] = orig;
            double fd = (lp - lm) / (2*eps);
            double g = (double)l.weight_updates[i];
            double err = fabs(fd - g) / fmax(1.0, fabs(g));
            if(err > worst || err != err) worst = err;
        }
        at_forward(&r);
        M3A_CHECK(worst <= 1e-3, report, "a weight gradient differs from the FD of the oracle loss (worst %g)", worst);
    }
    {
        double worst = 0;
        for(i = 0; i < (int)nx; ++i){
            double orig = r.x[i];
            r.x[i] = orig + eps; at_forward(&r); double lp = at_loss(&r, dYd);
            r.x[i] = orig - eps; at_forward(&r); double lm = at_loss(&r, dYd);
            r.x[i] = orig;
            double fd = (lp - lm) / (2*eps);
            double g = (double)(ndelta[i] - pref[i]);
            double err = fabs(fd - g) / fmax(1.0, fabs(g));
            if(err > worst || err != err) worst = err;
        }
        at_forward(&r);
        M3A_CHECK(worst <= 1e-3, report, "an input gradient differs from the FD of the oracle loss (worst %g)", worst);
    }
    if(from >= 0){
        double worst = 0;
        for(j = 0; j < (int)nk; ++j){
            double orig = r.src[j];
            r.src[j] = orig + eps; at_forward(&r); double lp = at_loss(&r, dYd);
            r.src[j] = orig - eps; at_forward(&r); double lm = at_loss(&r, dYd);
            r.src[j] = orig;
            double fd = (lp - lm) / (2*eps);
            double g = (double)(fromd[j] - frompref[j]);
            double err = fabs(fd - g) / fmax(1.0, fabs(g));
            if(err > worst || err != err) worst = err;
        }
        at_forward(&r);
        M3A_CHECK(worst <= 1e-3, report, "a source gradient differs from the FD of the oracle loss (worst %g)", worst);
    }

    // free
    free(xf);
    if(srcf) free(srcf);
    free(wf);
    free(dYf);
    free(pref);
    if(frompref) free(frompref);
    free(ndelta);
    if(srcbuf) free(srcbuf);
    if(fromd) free(fromd);
    free(r.x);
    if(from >= 0) free(r.src);
    free(r.w);
    free(r.q);
    free(r.k);
    free(r.v);
    free(r.p);
    free(r.ocat);
    free(r.y);
    free(r.scores);
    free(dYd);
    free(dxd);
    free(dsrcd);
    free(dWd);
    free(l.output);
    free(l.delta);
    free(l.weights);
    free(l.weight_updates);
}// ---------------------------------------------------------------- statement 8: parse

// A valid sequence net to parse: [net] inputs=8, [embedding] embed=4 vocab=8
// seq=8, [attention] head=2. The attention is layer 1: embed = the embedding's
// out_c = 4, seq = the embedding's out_w = 8, h = 1. D = E/H = 2 (even), so the
// default rope=1 is allowed.
static void at_parse(void)
{
    const char *body =
        "[net]\nbatch=1\ninputs=8\n\n"
        "[embedding]\nembed=4\nvocab=8\nseq=8\n\n"
        "[attention]\nhead=2\n";
    FILE *f = fopen(AT_TMP, "w");
    fputs(body, f);
    fclose(f);

    srand(1234);
    network *net = parse_network_cfg(AT_TMP);
    srand(1234);
    network *net2 = parse_network_cfg(AT_TMP);

    layer l = net->layers[1];
    M3A_CHECK(l.type == ATTENTION, "parse", "type is %d, expected ATTENTION", l.type);
    M3A_CHECK(strcmp(get_layer_string(l.type), "attention") == 0, "parse",
              "get_layer_string is \"%s\", expected \"attention\"", get_layer_string(l.type));
    M3A_CHECK(l.inputs == 32 && l.outputs == 32, "parse",
              "inputs %d outputs %d, expected 32 (= E*S = 4*8)", l.inputs, l.outputs);
    M3A_CHECK(l.out_h == 1 && l.out_w == 8 && l.out_c == 4, "parse",
              "out shape (%d, %d, %d), expected (1, 8, 4)", l.out_h, l.out_w, l.out_c);
    M3A_CHECK(l.nweights == 64, "parse", "nweights %d, expected 64 (= 4*E*E = 4*16)", l.nweights);
    M3A_CHECK(l.nbiases == 0, "parse", "nbiases %d, expected 0", l.nbiases);
    M3A_CHECK(l.heads == 2, "parse", "heads %d, expected 2", l.heads);
    // defaults: causal 1, rope 1, cache 0 (D3); from unset (-1)
    M3A_CHECK(l.causal == 1 && l.rope == 1 && l.cache == 0, "parse",
              "defaults causal %d rope %d cache %d, expected 1 1 0", l.causal, l.rope, l.cache);
    M3A_CHECK(l.from == -1, "parse", "from %d, expected -1 (unset)", l.from);

    // D14 init: finite, all |w| < 0.2 (0.02 * rand_normal; 0.2 is a 10-sigma
    // draw), seed-reproducible under srand
    int i, finite = 1, bounded = 1;
    for(i = 0; i < l.nweights; ++i){
        if(!h_finite(l.weights[i])) finite = 0;
        if(fabsf(l.weights[i]) >= 0.2f) bounded = 0;
    }
    M3A_CHECK(finite, "parse", "init weights are not all finite");
    M3A_CHECK(bounded, "parse", "an init weight reaches 0.2 (D14: 0.02 * rand_normal)");
    M3A_CHECK(memcmp(net->layers[1].weights, net2->layers[1].weights, (size_t)l.nweights * sizeof(float)) == 0,
              "parse", "two parses under srand(1234) differ (D14 init is not seed-reproducible)");

    // layer_tensors: two tensors, qkv (3*E*E) first then out (E*E), the file order
    layer_tensor t[LAYER_TENSOR_MAX];
    int nt = layer_tensors(&net->layers[1], t, LAYER_TENSOR_MAX);
    M3A_CHECK(nt == 2, "parse", "layer_tensors lists %d tensors for [attention], expected 2", nt);
    if(nt == 2){
        M3A_CHECK(strcmp(t[0].name, "qkv") == 0 && t[0].n == (size_t)(3*4*4), "parse",
                  "the first tensor is \"%s\" of %zu, expected \"qkv\" of 48", t[0].name, t[0].n);
        M3A_CHECK(strcmp(t[1].name, "out") == 0 && t[1].n == (size_t)(4*4), "parse",
                  "the second tensor is \"%s\" of %zu, expected \"out\" of 16", t[1].name, t[1].n);
        M3A_CHECK(t[0].p == net->layers[1].weights, "parse", "the qkv tensor does not start at the layer's weights");
        M3A_CHECK(t[1].p == net->layers[1].weights + (size_t)(3*4*4), "parse", "the out tensor does not follow the qkv block");
    }

    remove(AT_TMP);
    free_network(net);
    free_network(net2);
}

// The refusals, one forked child each, with the frozen messages (parser.c
// parse_attention). The check order is: h != 1, head positive, head divides
// embed, then from (integer, exists, earlier, out_c == embed), then cache+from,
// then rope even-D.
static void at_parse_refusals(void)
{
    const char *head =
        "[net]\nbatch=1\ninputs=8\n\n"
        "[embedding]\nembed=4\nvocab=8\nseq=8\n\n"
        "[attention]\n";

    // head must be a positive integer: missing, 0, negative, non-integer
    const char *head_lines[4] = {"", "head=0\n", "head=-1\n", "head=abc\n"};
    int v;
    for(v = 0; v < 4; ++v){
        char cfg[512];
        snprintf(cfg, sizeof cfg, "%s%srope=0\n", head, head_lines[v]);
        M3A_CHECK(m3a_refused(AT_TMP, cfg, "[attention]: head must be a positive integer", m3a_child_parse),
                  "parse", "head %s was not refused", head_lines[v][0] ? head_lines[v] : "(missing)");
    }

    // head does not divide embed: embed 5 (the embedding's out_c), head 2
    M3A_CHECK(m3a_refused(AT_TMP,
              "[net]\nbatch=1\ninputs=8\n\n[embedding]\nembed=5\nvocab=8\nseq=8\n\n[attention]\nhead=2\n",
              "[attention]: head 2 does not divide embed 5", m3a_child_parse),
              "parse", "embed 5 head 2 was not refused");

    // rope=1 with an odd head dimension: embed 6 head 2 -> D = 3
    M3A_CHECK(m3a_refused(AT_TMP,
              "[net]\nbatch=1\ninputs=8\n\n[embedding]\nembed=6\nvocab=8\nseq=8\n\n[attention]\nhead=2\nrope=1\n",
              "[attention]: rope=1 needs an even head dimension (embed 6 head 2)", m3a_child_parse),
              "parse", "rope=1 odd head dim was not refused");

    // the input must be a sequence row: the attention is the first layer of a
    // [net] with height 2, so params.h = 2
    M3A_CHECK(m3a_refused(AT_TMP,
              "[net]\nbatch=1\ninputs=32\nheight=2\nwidth=4\nchannels=4\n\n[attention]\nhead=2\nrope=0\n",
              "[attention]: the input must be a sequence row (h = 1)", m3a_child_parse),
              "parse", "params.h != 1 was not refused");

    // from names a later layer: the attention is layer 1, from=2 is the [xent]
    M3A_CHECK(m3a_refused(AT_TMP,
              "[net]\nbatch=1\ninputs=8\n\n[embedding]\nembed=4\nvocab=8\nseq=8\n\n[attention]\nhead=2\nrope=0\nfrom=2\n\n[xent]\n",
              "[attention]: from=2 names a later layer", m3a_child_parse),
              "parse", "from a later layer was not refused");

    // from names a layer that does not exist: from=99
    M3A_CHECK(m3a_refused(AT_TMP,
              "[net]\nbatch=1\ninputs=8\n\n[embedding]\nembed=4\nvocab=8\nseq=8\n\n[attention]\nhead=2\nrope=0\nfrom=99\n",
              "[attention]: from=99 names a layer that does not exist", m3a_child_parse),
              "parse", "from a missing layer was not refused");

    // from must be an integer
    M3A_CHECK(m3a_refused(AT_TMP,
              "[net]\nbatch=1\ninputs=8\n\n[embedding]\nembed=4\nvocab=8\nseq=8\n\n[attention]\nhead=2\nrope=0\nfrom=abc\n",
              "[attention]: from must be an integer", m3a_child_parse),
              "parse", "a non-integer from was not refused");

    // from names a layer whose out_c != embed: [embedding] embed=4 (out_c 4),
    // [convolutional] filters=6 (out_c 6), [attention] embed=6 from=0 -> the
    // embedding's 4 channels do not match the embed 6. The mismatch check runs
    // before the rope even-D check (embed 6 head 2 is D = 3, odd).
    M3A_CHECK(m3a_refused(AT_TMP,
              "[net]\nbatch=1\ninputs=8\n\n[embedding]\nembed=4\nvocab=8\nseq=8\n\n"
              "[convolutional]\nfilters=6\nsize=1\npad=0\n\n"
              "[attention]\nhead=2\nrope=1\nfrom=0\n",
              "[attention]: from=0 output channels 4 do not match embed 6", m3a_child_parse),
              "parse", "a from layer with out_c != embed was not refused");

    // cache=1 with from= is refused (D7): the from layer is the embedding
    // (out_c 4 == embed 4, so the from checks pass and cache+from fires)
    M3A_CHECK(m3a_refused(AT_TMP,
              "[net]\nbatch=1\ninputs=8\n\n[embedding]\nembed=4\nvocab=8\nseq=8\n\n"
              "[attention]\nhead=2\nrope=0\ncache=1\nfrom=0\n",
              "[attention]: cache with from= is not supported", m3a_child_parse),
              "parse", "cache=1 with from= was not refused");
}// ---------------------------------------------------------------- statement 10: hand

// Identity weights: Wq = Wk = Wv = Wo = I (four E x E identity matrices in the
// 4*E*E block), so Q = K = V = x and Y = Wo Ocat = Ocat.
static void at_identity_w(float *w, int E)
{
    int block, c, e;
    for(block = 0; block < 4; ++block)
        for(c = 0; c < E; ++c)
            for(e = 0; e < E; ++e)
                w[(size_t)block*E*E + (size_t)c*E + e] = (c == e) ? 1.0f : 0.0f;
}

// Build the layer with the given weights and input, run one forward (self, no
// cache), and copy the output into `out` (B*E*Sq floats).
static void at_hand_run(int B, int E, int H, int Sq, int causal, int rope,
                        const float *w, const float *x, float *out)
{
    layer l = make_attention_layer(B, E, H, Sq, causal, rope, 0, -1, 0);
    memcpy(l.weights, w, (size_t)4*E*E*sizeof(float));
    layer ls[1];
    memset(ls, 0, sizeof ls);
    network n;
    memset(&n, 0, sizeof n);
    ls[0] = l;
    n.layers = ls;
    n.n = 1;
    n.index = 0;
    n.input = (float *)x;
    l.forward(l, n);
    memcpy(out, l.output, (size_t)B*E*Sq*sizeof(float));
    free(l.output);
    free(l.delta);
    free(l.weights);
    free(l.weight_updates);
}

// (a) identity Wqkv and Wo, embed 2, head 1 (D = 2), S 2, B 1, causal 1, rope 0.
// x is the 2 x 2 identity, so position 0 is (1, 0) and position 1 is (0, 1)
// (the spec's "positions (1,0) and (0,1)"); Q = K = V = x.
//   S[i,j] = Q_i . K_j / sqrt(2) = delta[i,j] / sqrt(2): S[0,0] = S[1,1] = 1/sqrt2,
//   S[0,1] = S[1,0] = 0. Causal masks key j > i, so S[0,1] -> -inf.
//   P row 0 = softmax([1/sqrt2, -inf]) = (1, 0) exactly (the max is 1/sqrt2,
//   exp(0) = 1, exp(-inf) = 0, sum 1).
//   P row 1 = softmax([0, 1/sqrt2]): the max is 1/sqrt2, so
//     P[1,0] = exp(-1/sqrt2)/(exp(-1/sqrt2) + 1) = 1/(1 + e^{1/sqrt2}),
//     P[1,1] = 1/(exp(-1/sqrt2) + 1)       = e^{1/sqrt2}/(1 + e^{1/sqrt2}).
//   V = I gives Ocat[d,i] = P[i,d], and Y = Wo Ocat = Ocat = P^T, so
//     Y column 0 = (Y[0,0], Y[1,0]) = (P[0,0], P[0,1]) = (1, 0),
//     Y column 1 = (Y[0,1], Y[1,1]) = (P[1,0], P[1,1]) = (P10, P11).
// In the (e,t) layout (index e*2 + t) the expected output is {1, P10, 0, P11}.
static void at_hand_a(void)
{
    const int E = 2, S = 2;
    float w[16], x[4], out[4];
    at_identity_w(w, E);
    // x = identity: x[e*2 + t] = delta[e, t]
    x[0] = 1; x[1] = 0; x[2] = 0; x[3] = 1;
    at_hand_run(1, E, 1, S, 1, 0, w, x, out);

    double e1 = exp(1.0 / sqrt(2.0));
    double p10 = 1.0 / (1.0 + e1);
    double p11 = e1 / (1.0 + e1);
    // Y column 0 = (1, 0): exact (the masked P entry and the identity gemm)
    M3A_CHECK(out[0] == 1.0f, "hand", "Y[0,0] is %g, expected 1 (exact)", (double)out[0]);
    M3A_CHECK(out[2] == 0.0f, "hand", "Y[1,0] is %g, expected 0 (exact, the masked entry)", (double)out[2]);
    // Y column 1 = (P10, P11) at 1e-5
    M3A_CHECK(fabs((double)out[1] - p10) <= 1e-5, "hand", "Y[0,1] is %g, expected P10 %g", (double)out[1], p10);
    M3A_CHECK(fabs((double)out[3] - p11) <= 1e-5, "hand", "Y[1,1] is %g, expected P11 %g", (double)out[3], p11);
}// (b) causal, S = 5: identity weights, x the 5 x 5 identity, so Q = K = V = x.
// S[i,j] = delta[i,j]/sqrt(5). The causal mask removes key j > i, so the upper
// triangle of P is exactly 0 and every row of P sums to 1. Y = P^T (V = I,
// Wo = I), so Y[e,i] = P[i,e]: the entries Y[e,i] with e > i are the upper
// triangle of P (exactly 0, bit pattern), and column i of Y is row i of P (sums
// to 1). The layer exposes Y, so the mask and the normalisation are checked
// through it: Y[e*5 + i] == 0 (bit pattern) for e > i, and sum_e Y[e*5 + i] = 1.
static void at_hand_b(void)
{
    const int E = 5, S = 5;
    float w[100], x[25], out[25];
    int i, j;
    at_identity_w(w, E);
    for(i = 0; i < E; ++i)
        for(j = 0; j < S; ++j)
            x[(size_t)i*S + j] = (i == j) ? 1.0f : 0.0f;
    at_hand_run(1, E, 1, S, 1, 0, w, x, out);

    // the upper triangle of P is exactly 0: Y[e,i] == 0 (bit pattern) for e > i
    int zero_ok = 1;
    for(i = 0; i < E; ++i){
        for(j = i + 1; j < E; ++j){
            uint32_t bits;
            memcpy(&bits, &out[(size_t)j*S + i], sizeof bits);   // Y[j, i], j > i
            if(bits != 0){
                zero_ok = 0;
            }
        }
    }
    M3A_CHECK(zero_ok, "hand", "the upper triangle of P is not exactly 0 (bit pattern)");

    // every column of Y (= every row of P) sums to 1 at 1e-6
    int sum_ok = 1;
    double worst = 0;
    for(i = 0; i < E; ++i){
        double s = 0;
        for(j = 0; j < E; ++j) s += (double)out[(size_t)j*S + i];
        double err = fabs(s - 1.0);
        if(err > worst || err != err) worst = err;
        if(err > 1e-6) sum_ok = 0;
    }
    M3A_CHECK(sum_ok, "hand", "a column of Y does not sum to 1 (worst %g)", worst);
}// (c) RoPE. Two hand cases.
//
// (c1) embed 2, head 1 (D = 2), S 2, causal 1, rope 1, identity weights, x the
// 2 x 2 identity (position 0 = (1,0), position 1 = (0,1)). The pair j = 0 angle
// at position t is t * 10000^0 = t, so position 0 (angle 0) is the identity and
// position 1 (angle 1) maps (x, y) to (x cos1 - y sin1, x sin1 + y cos1):
//   Q[:,1] = (0, 1) -> Q'[:,1] = (-sin1, cos1);  K' the same;  Q'[:,0] = K'[:,0] = (1, 0).
//   S[0,0] = (1,0).(1,0)/sqrt2 = 1/sqrt2;  S[0,1] = (1,0).(-sin1,cos1)/sqrt2 = -sin1/sqrt2;
//   S[1,0] = -sin1/sqrt2;  S[1,1] = (sin^2 1 + cos^2 1)/sqrt2 = 1/sqrt2.
//   Causal masks S[0,1]. P row 0 = (1, 0). P row 1 = softmax([-sin1/sqrt2, 1/sqrt2]):
//     the max is 1/sqrt2, so P[1,0] = exp(-(sin1+1)/sqrt2)/(1 + exp(-(sin1+1)/sqrt2)),
//     P[1,1] = 1/(1 + exp(-(sin1+1)/sqrt2)).
//   Y = P^T (V = I, Wo = I): {Y[0,0], Y[0,1], Y[1,0], Y[1,1]} = {1, P10, 0, P11}.
static void at_hand_c1(void)
{
    const int E = 2, S = 2;
    float w[16], x[4], out[4];
    at_identity_w(w, E);
    x[0] = 1; x[1] = 0; x[2] = 0; x[3] = 1;
    at_hand_run(1, E, 1, S, 1, 1, w, x, out);

    double z = exp(-(sin(1.0) + 1.0) / sqrt(2.0));
    double p10 = z / (1.0 + z);
    double p11 = 1.0 / (1.0 + z);
    M3A_CHECK(fabs((double)out[0] - 1.0) <= 1e-6, "hand", "Y[0,0] is %g, expected 1", (double)out[0]);
    M3A_CHECK(fabs((double)out[1] - p10) <= 1e-6, "hand", "Y[0,1] is %g, expected P10 %g (rope position 1)", (double)out[1], p10);
    M3A_CHECK(fabs((double)out[2] - 0.0) <= 1e-6, "hand", "Y[1,0] is %g, expected 0 (the masked entry)", (double)out[2]);
    M3A_CHECK(fabs((double)out[3] - p11) <= 1e-6, "hand", "Y[1,1] is %g, expected P11 %g", (double)out[3], p11);
}

// (c2) the D = 4 theta. embed 4, head 1 (D = 4), S 2, causal 1, rope 1, identity
// weights. The pair j = 1 angle at position t is t * 10000^(-2*1/4) = t/100 (a
// theta = 100 mutant would give t/10, which this separates). x has channel 2 at
// position 0 and channel 3 at position 1, all else 0:
//   Q[:,0] = (0,0,1,0) (angle 0, unrotated); Q[:,1] = (0,0,0,1), and the pair
//   j = 1 (channels 2,3) rotates by 1/100: Q'[:,1] = (0, 0, -s, c), s = sin(1/100),
//   c = cos(1/100); K' the same.
//   S[0,0] = 1/2;  S[0,1] = -s/2;  S[1,0] = -s/2;  S[1,1] = (s^2 + c^2)/2 = 1/2.
//   Causal masks S[0,1]. P row 0 = (1, 0); P row 1 = softmax([-s/2, 1/2]): the max
//   is 1/2, so with z = exp(-(s+1)/2), P[1,0] = z/(1+z), P[1,1] = 1/(1+z).
//   Y[e,i] = sum_j P[i,j] x[e,j] (V = x, Wo = I): Y[2,0] = 1, Y[2,1] = P10,
//   Y[3,0] = 0, Y[3,1] = P11, the rest 0.
static void at_hand_c2(void)
{
    const int E = 4, S = 2;
    float w[64], x[8], out[8];
    int i;
    at_identity_w(w, E);
    for(i = 0; i < E*S; ++i) x[i] = 0;
    x[2*S + 0] = 1;      // channel 2, position 0
    x[3*S + 1] = 1;      // channel 3, position 1
    at_hand_run(1, E, 1, S, 1, 1, w, x, out);

    double s = sin(1.0 / 100.0);
    double z = exp(-(s + 1.0) / 2.0);
    double p10 = z / (1.0 + z);
    double p11 = 1.0 / (1.0 + z);
    // the zero channels and the position-0 column
    M3A_CHECK(fabs((double)out[4] - 1.0) <= 1e-5, "hand", "Y[2,0] is %g, expected 1", (double)out[4]);
    M3A_CHECK(fabs((double)out[5] - p10) <= 1e-5, "hand", "Y[2,1] is %g, expected P10 %g (D=4 theta 1/100)", (double)out[5], p10);
    M3A_CHECK(fabs((double)out[6] - 0.0) <= 1e-5, "hand", "Y[3,0] is %g, expected 0", (double)out[6]);
    M3A_CHECK(fabs((double)out[7] - p11) <= 1e-5, "hand", "Y[3,1] is %g, expected P11 %g", (double)out[7], p11);
    int zero_ok = 1;
    for(i = 0; i < 4; ++i) if(fabs((double)out[i]) > 1e-5) zero_ok = 0;   // channels 0, 1
    M3A_CHECK(zero_ok, "hand", "a zero channel of Y is not zero");
}// ---------------------------------------------------------------- statement 12: batch

// A batch-2 forward: sample 1's output equals a batch-1 run of sample 1 (1e-6),
// a second forward gives the same output, and (since the batch-1 run of sample 1
// matches its batch-2 slice) the layer never reads another sample's slice. The
// layer's per-sample gemm is independent, so the two runs agree; causal and rope
// are on so the per-head path is exercised too.
static void at_batch(void)
{
    const int B = 2, E = 4, H = 2, S = 5;
    int i;
    float *w = m3a_buf((size_t)4*E*E);
    float *x2 = m3a_buf((size_t)B*E*S);
    h_fill(w, (size_t)4*E*E, 11, 0.3f);
    h_fill(x2, (size_t)B*E*S, 12, 0.5f);

    // the batch-2 forward, twice (the second checks determinism)
    layer l2 = make_attention_layer(B, E, H, S, 1, 1, 0, -1, 0);
    memcpy(l2.weights, w, (size_t)4*E*E*sizeof(float));
    layer ls2[1];
    memset(ls2, 0, sizeof ls2);
    network n2;
    memset(&n2, 0, sizeof n2);
    ls2[0] = l2;
    n2.layers = ls2;
    n2.n = 1;
    n2.index = 0;
    n2.input = x2;
    l2.forward(l2, n2);
    float *out_first = m3a_buf((size_t)B*E*S);
    memcpy(out_first, l2.output, (size_t)B*E*S*sizeof(float));
    l2.forward(l2, n2);
    float *out_second = m3a_buf((size_t)B*E*S);
    memcpy(out_second, l2.output, (size_t)B*E*S*sizeof(float));
    M3A_CHECK(memcmp(out_first, out_second, (size_t)B*E*S*sizeof(float)) == 0, "batch",
              "a second forward gives a different output (the layer is not deterministic)");

    // the batch-1 run of sample 1
    layer l1 = make_attention_layer(1, E, H, S, 1, 1, 0, -1, 0);
    memcpy(l1.weights, w, (size_t)4*E*E*sizeof(float));
    layer ls1[1];
    memset(ls1, 0, sizeof ls1);
    network n1;
    memset(&n1, 0, sizeof n1);
    ls1[0] = l1;
    n1.layers = ls1;
    n1.n = 1;
    n1.index = 0;
    n1.input = x2 + (size_t)E*S;      // sample 1's slice
    l1.forward(l1, n1);

    // sample 1 of the batch-2 run equals the batch-1 run; sample 0 likewise
    double worst1 = 0, worst0 = 0;
    for(i = 0; i < E*S; ++i){
        double g1 = (double)out_second[(size_t)E*S + i], w1 = (double)l1.output[i];
        double e1 = fabs(g1 - w1) / fmax(1.0, fabs(w1));
        if(e1 > worst1) worst1 = e1;
        double g0 = (double)out_second[i], w0 = (double)out_first[i];   // sample 0, both forwards
        double e0 = fabs(g0 - w0);
        if(e0 > worst0) worst0 = e0;
    }
    M3A_CHECK(worst1 <= 1e-6, "batch",
              "sample 1 of the batch-2 run differs from the batch-1 run (worst %g)", worst1);
    // and a batch-1 run of sample 0, to show the layer reads only its own sample
    layer l0 = make_attention_layer(1, E, H, S, 1, 1, 0, -1, 0);
    memcpy(l0.weights, w, (size_t)4*E*E*sizeof(float));
    layer ls0[1];
    memset(ls0, 0, sizeof ls0);
    network n0;
    memset(&n0, 0, sizeof n0);
    ls0[0] = l0;
    n0.layers = ls0;
    n0.n = 1;
    n0.index = 0;
    n0.input = x2;                    // sample 0's slice
    l0.forward(l0, n0);
    double worst0b = 0;
    for(i = 0; i < E*S; ++i){
        double g = (double)out_second[i], wnn = (double)l0.output[i];
        double e = fabs(g - wnn) / fmax(1.0, fabs(wnn));
        if(e > worst0b) worst0b = e;
    }
    M3A_CHECK(worst0b <= 1e-6, "batch",
              "sample 0 of the batch-2 run differs from its batch-1 run (worst %g)", worst0b);

    free(w);
    free(x2);
    free(out_first);
    free(out_second);
    free(l2.output);
    free(l2.delta);
    free(l2.weights);
    free(l2.weight_updates);
    free(l1.output);
    free(l1.delta);
    free(l1.weights);
    free(l1.weight_updates);
    free(l0.output);
    free(l0.delta);
    free(l0.weights);
    free(l0.weight_updates);
}// ---------------------------------------------------------------- statement 13: gpu

#ifdef GPU
// A parsed [embedding] -> [attention] -> [xent] net (self-attention, causal,
// rope) run on a GPU build against the CPU run: the attention's output and the
// deltas within 2e-2 relative (FP32 on the projections: CUBLAS_COMPUTE_32F,
// not TF32), and the previous layer's delta_gpu after the backward equals the
// host net.delta within 2e-2. Both sides start from the same weights (the CPU
// net's, through the saved file) and the same input.
//
// `head` selects the head count, and with it the head dimension D = E/head.
// head 2 gives D = 2: one RoPE frequency pair, every angle t * base^0 = t
// whatever the base, so statement 31's GPU RoPE-angle mutant (base 10000 ->
// 100) is mathematically inert here. head 1 gives D = 4: statement 9's
// (embed 4, head 1) case on the GPU build (statement 13), where the pair
// j = 1 angle is t * base^-0.5 (0.01 t vs 0.1 t) and the angle mutant moves
// the output far past the tolerance.
static void at_gpu_head(int head, const char *tag)
{
    char body[192];
    snprintf(body, sizeof body,
        "[net]\nbatch=2\ninputs=5\n\n"
        "[embedding]\nembed=4\nvocab=8\nseq=5\n\n"
        "[attention]\nhead=%d\ncausal=1\nrope=1\n\n"
        "[xent]\n", head);
    char wtmp[] = "obj/attentionref.tmp.weights";
    FILE *f = fopen(AT_TMP, "w");
    fputs(body, f);
    fclose(f);

    float ids[10] = {1, 2, 3, 4, 5,   6, 7, 0, 2, 3};   // < vocab 8
    float tgts[10] = {0, 1, 2, 3, 0,   1, 2, 3, 0, 1};  // < the xent's vocab = embed = 4

    // the CPU run: forward fills the output, backward fills the deltas
    gpu_index = -1;
    srand(1234);
    network *cpu = parse_network_cfg(AT_TMP);
    // Statement 31's GPU mutants mutate the score scale (alpha), the score
    // values (batched-gemm strides, transpose flags) and the rotation (the RoPE
    // kernel). With the parser's default weight scale the scores are ~1e-6, so
    // the softmax is uniform to every decimal and the output is mean(V) over
    // the unmasked keys for ANY score mutation -- a probe with alpha = scale +
    // 1000 gave bit-identical output (scores still ~1e-4). Scale Wq and Wk --
    // the first 2E^2 floats of the attention weights, E = 4 here -- by 1000:
    // the score spread becomes ~2.4, the softmax is neither uniform nor
    // saturated, every score mutant moves the output far past the 2e-2 parity
    // tolerance, and FP32 reduction-order noise stays ~1e-6.
    for (int i = 0; i < 2 * 4 * 4; ++i) cpu->layers[1].weights[i] *= 1000.0f;
    memcpy(cpu->input, ids, 10 * sizeof(float));
    memcpy(cpu->truth, tgts, 10 * sizeof(float));
    forward_network(cpu);
    backward_network(cpu);
    size_t nout = (size_t)2 * 4 * 5;          // the attention's output (B, E, S)
    float *att_cpu = m3a_buf(nout);
    float *embd_cpu = m3a_buf(nout);          // the embedding's delta = the input gradient
    float *attw_cpu = m3a_buf((size_t)4 * 4 * 4);
    memcpy(att_cpu, cpu->layers[1].output, nout * sizeof(float));
    memcpy(embd_cpu, cpu->layers[0].delta, nout * sizeof(float));
    memcpy(attw_cpu, cpu->layers[1].weight_updates, (size_t)4 * 4 * 4 * sizeof(float));
    save_weights(cpu, wtmp);

    // the GPU run from the same weights
    cuda_set_device(0);
    gpu_index = 0;
    srand(1234);
    network *gpu = parse_network_cfg(AT_TMP);
    load_weights(gpu, wtmp);
    memcpy(gpu->input, ids, 10 * sizeof(float));
    memcpy(gpu->truth, tgts, 10 * sizeof(float));
    forward_network(gpu);
    backward_network(gpu);

    float *att_gpu = m3a_buf(nout);
    float *embd_gpu = m3a_buf(nout);
    float *attw_gpu = m3a_buf((size_t)4 * 4 * 4);
    cuda_pull_array(gpu->layers[1].output_gpu, att_gpu, nout);
    cuda_pull_array(gpu->layers[0].delta_gpu, embd_gpu, nout);
    cuda_pull_array(gpu->layers[1].weight_updates_gpu, attw_gpu, (size_t)4 * 4 * 4);

    M3A_CHECK(h_rel(att_gpu, att_cpu, nout) <= 2e-2, tag,
              "the attention output differs from the CPU run (rel %g)", h_rel(att_gpu, att_cpu, nout));
    M3A_CHECK(h_rel(embd_gpu, embd_cpu, nout) <= 2e-2, tag,
              "the previous layer's delta_gpu differs from the host net.delta (rel %g)", h_rel(embd_gpu, embd_cpu, nout));
    M3A_CHECK(h_rel(attw_gpu, attw_cpu, (size_t)4 * 4 * 4) <= 2e-2, tag,
              "the attention weight_updates differ from the CPU run (rel %g)", h_rel(attw_gpu, attw_cpu, (size_t)4 * 4 * 4));

    remove(AT_TMP);
    remove(wtmp);
    free(att_cpu);
    free(embd_cpu);
    free(attw_cpu);
    free(att_gpu);
    free(embd_gpu);
    free(attw_gpu);
    free_network(cpu);
    free_network(gpu);
    gpu_index = -1;
}

// Statement 13's GPU parity over both head dimensions: D = 2 (head 2) and
// D = 4 (head 1, statement 9's first case).
static void at_gpu(void)
{
    at_gpu_head(2, "gpu");
    at_gpu_head(1, "gpu-d4");
}
#endif// ---------------------------------------------------------------- main

int main(void)
{
    gpu_index = -1;   // the test nets run CPU; no CUDA call before the forks

    printf("parse (statement 8)\n");
    at_parse();
    at_parse_refusals();

    // statements 9 and 11: the value and the gradient over the case grid. Each
    // at_case checks the output against the oracle (9), the backward deltas and
    // weight_updates against the oracle backward, and every entry against the FD
    // of the oracle loss (11). The grid covers (embed 4, head 1), (embed 4,
    // head 2), (embed 6, head 3); S = 3 and 5; B = 2; causal 0/1; rope 0/1;
    // from= with seq_k 5 / seq_q 3 and with seq_k == seq_q; and the x20 case.
    printf("value and gradient (statements 9, 11)\n");
    double maxs = 0;
    at_case("E4H1 S3 causal1 rope1",  2, 4, 1, 3, 3, 1, 1, -1,  1.0f, 0.3f, 101, NULL);
    at_case("E4H1 S5 causal0 rope0",  2, 4, 1, 5, 5, 0, 0, -1,  1.0f, 0.3f, 102, NULL);
    at_case("E4H2 S3 causal1 rope0",  2, 4, 2, 3, 3, 1, 0, -1,  1.0f, 0.3f, 103, NULL);
    at_case("E4H2 S5 causal0 rope1",  2, 4, 2, 5, 5, 0, 1, -1,  1.0f, 0.3f, 104, NULL);
    at_case("E6H3 S3 causal1 rope1",  2, 6, 3, 3, 3, 1, 1, -1,  1.0f, 0.3f, 105, NULL);
    at_case("E6H3 S5 causal0 rope0",  2, 6, 3, 5, 5, 0, 0, -1,  1.0f, 0.3f, 106, NULL);
    // from= : seq_k 5 / seq_q 3 (causal 1 is overridden off by from=, D9) and
    // seq_k == seq_q
    at_case("from Sk5 Sq3 causal1",   2, 4, 2, 3, 5, 1, 1,  0,  1.0f, 0.3f, 107, NULL);
    at_case("from Sk==Sq5 causal0",   2, 4, 1, 5, 5, 0, 0,  0,  1.0f, 0.3f, 108, NULL);
    // The x20 case (statement 9): the input is scaled x20 as the spec says, and
    // the weights use a raised amplitude (1.2, not the grid's 0.3) so the scores
    // reach the magnitude the case exists for. The spec estimates "S reaches
    // ~40"; but a float expf overflows at 88.7 (ln FLT_MAX), and below that a
    // no-max-subtraction softmax still gives the same P to ~1e-7 -- so at S ~ 40
    // the mutant of statement 31 would NOT be caught (its exp(40) = 2.3e17 is
    // finite and the ratio is unchanged). The case is therefore calibrated to
    // the SMALLEST amplitude that pushes the surviving scores past 88.7, so the
    // mutant's expf(S) overflows to inf, P becomes inf/inf = nan and the oracle
    // comparison fails, while the double oracle (max subtracted, overflows only
    // at ~709) stays finite -- "caught here and by the oracle in double".
    //
    // Why not higher: the output Y = Wo (P V) is a cancellation of large terms
    // (V ~ amp * scale_x), so a small Y entry carries the float rounding error
    // of those large terms (absolute, vs the max(1,|ref|) normaliser). That
    // error grows as amp^2, exactly as S does, so amp is kept at the minimum
    // that overflows: at amp 1.2, max|S| ~ 124 (> 88.7) and the worst output
    // error stays ~5e-6 (< 1e-5). The self-check below keeps the detection
    // power from ever silently evaporating.
    at_case("x20 E4H1 S5 causal1",    2, 4, 1, 5, 5, 1, 1, -1, 20.0f, 1.2f, 109, &maxs);
    printf("  x20 case: max|score| = %g\n", maxs);
    M3A_CHECK(maxs > 88.7, "x20",
              "max|score| %g is below the float expf overflow threshold 88.7: the no-max-subtraction mutant (statement 31) would not overflow in this case", maxs);

    printf("hand (statement 10)\n");
    at_hand_a();
    at_hand_b();
    at_hand_c1();
    at_hand_c2();

    printf("batch (statement 12)\n");
    at_batch();

#ifdef GPU
    printf("gpu (statement 13)\n");
    at_gpu();
#else
    printf("gpu rows: SKIP (CPU build)\n");
#endif

    return m3a_end("attentionref");
}