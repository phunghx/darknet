#include "proto_layer.h"
#include "blas.h"
#include "cuda.h"
#include "utils.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// [proto]: the prototype planes of instance masks, and the mask code shared by the [detect] heads
// (the loss, the inference, the ground-truth plane builder). The formulas are in
// .planmcp/spec-m2c2-proto-masks.md (D8 to D11); the contract of every function is in proto_layer.h.

layer make_proto_layer(int batch, int w, int h, int nm)
{
    layer l = {0};
    l.type = PROTO;

    l.batch = batch;
    l.h = h;
    l.w = w;
    l.c = nm;
    l.out_w = w;
    l.out_h = h;
    l.out_c = nm;
    l.outputs = nm*w*h;
    l.inputs = l.outputs;
    l.truths = w*h;
    l.truth_stride = l.truths;   // a layer built outside the parser reads its own block; layout_truth sets the layout
    l.delta = calloc((size_t)batch*l.outputs, sizeof(float));
    l.output = calloc((size_t)batch*l.outputs, sizeof(float));

    l.forward = forward_proto_layer;
    l.backward = backward_proto_layer;
#ifdef GPU
    l.forward_gpu = forward_proto_layer_gpu;
    l.backward_gpu = backward_proto_layer_gpu;
    l.output_gpu = cuda_make_array(l.output, (size_t)batch*l.outputs);
    l.delta_gpu = cuda_make_array(l.delta, (size_t)batch*l.outputs);
#endif

    fprintf(stderr, "proto\n");
    return l;
}

void resize_proto_layer(layer *l, int w, int h)
{
    l->w = w;
    l->h = h;
    l->out_w = w;
    l->out_h = h;
    l->outputs = l->c*w*h;
    l->inputs = l->outputs;
    l->truths = w*h;
    l->truth_stride = l->truths;

    l->output = realloc(l->output, (size_t)l->batch*l->outputs*sizeof(float));
    l->delta = realloc(l->delta, (size_t)l->batch*l->outputs*sizeof(float));

#ifdef GPU
    cuda_free(l->delta_gpu);
    cuda_free(l->output_gpu);

    l->delta_gpu = cuda_make_array(l->delta, (size_t)l->batch*l->outputs);
    l->output_gpu = cuda_make_array(l->output, (size_t)l->batch*l->outputs);
#endif
}

void forward_proto_layer(const layer l, network net)
{
    memcpy(l.output, net.input, (size_t)l.outputs*l.batch*sizeof(float));
}

void backward_proto_layer(const layer l, network net)
{
    if(!net.delta) return;
    axpy_cpu(l.batch*l.inputs, 1, l.delta, 1, net.delta, 1);
}

#ifdef GPU

// The heads read the prototypes and add their delta on the host (the loss is on the host, as in [detect]): when
// training, pull the output and zero the host delta (forward_network_gpu zeroes only delta_gpu). Each head then
// pushes the running total of the host delta to delta_gpu.
void forward_proto_layer_gpu(const layer l, network net)
{
    copy_gpu(l.batch*l.inputs, net.input_gpu, 1, l.output_gpu, 1);
    if(!net.train) return;
    cuda_pull_array(l.output_gpu, l.output, (size_t)l.batch*l.outputs);
    memset(l.delta, 0, (size_t)l.batch*l.outputs*sizeof(float));
}

void backward_proto_layer_gpu(const layer l, network net)
{
    if(!net.delta_gpu) return;
    axpy_gpu(l.batch*l.inputs, 1, l.delta_gpu, 1, net.delta_gpu, 1);
}

#endif

// ---------------------------------------------------------------- the ground-truth plane

// A test of finiteness by bit pattern of a value that is about to be used in arithmetic: -Ofast lets the
// compiler assume that no NaN or infinity exists and folds isfinite() and the bit test to 1; the round trip
// through a volatile object keeps the test.
static int mask_finite(double x)
{
    volatile double v = x;
    double w = v;
    uint64_t b;
    memcpy(&b, &w, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

int mask_plane_size(int net_w, int net_h, int *wp, int *hp)
{
    if(net_w <= 0 || net_h <= 0 || net_w % MASK_STRIDE || net_h % MASK_STRIDE) return -1;
    if(wp) *wp = net_w / MASK_STRIDE;
    if(hp) *hp = net_h / MASK_STRIDE;
    return 0;
}

// the value (0 or 1) of pixel idx (column-major) of an RLE whose running sums are cum[0..m]
// (cum[i] = counts 0..i-1): the run i that holds idx is odd for a 1
static int mask_rle_at(const uint64_t *cum, size_t m, uint64_t idx)
{
    size_t lo = 0, hi = m;   // the first i with cum[i+1] > idx
    while(lo < hi){
        size_t mid = lo + (hi - lo)/2;
        if(cum[mid + 1] > idx) hi = mid;
        else lo = mid + 1;
    }
    return (int)(lo & 1);
}

int mask_plane_build(float *plane, int net_w, int net_h, const mask_obj *obj, int n, const char **why)
{
    const char *dummy;
    int wp, hp, j, q, px, py;
    float *tmp;
    uint8_t *bytes;
    if(!why) why = &dummy;
    *why = "";
    if(!plane){
        *why = "plane is NULL";
        return -1;
    }
    if(mask_plane_size(net_w, net_h, &wp, &hp)){
        *why = "net size is not a positive multiple of 4";
        return -1;
    }
    if(n < 0 || n > (1 << 24) - 2){
        *why = "the number of objects must be 0 to 2^24 - 2";
        return -1;
    }
    if(n > 0 && !obj){
        *why = "obj is NULL";
        return -1;
    }
    tmp = calloc((size_t)wp*hp, sizeof(float));
    bytes = malloc((size_t)wp*hp);
    for(j = 0; j < n; ++j){
        const mask_obj *o = obj + j;
        if(o->rle){
            const rle_t *r = o->rle;
            uint64_t *cum;
            size_t i;
            if(rle_check(r, why)){
                free(tmp);
                free(bytes);
                return -1;
            }
            cum = malloc((r->m + 1)*sizeof(uint64_t));
            cum[0] = 0;
            for(i = 0; i < r->m; ++i) cum[i + 1] = cum[i] + r->cnts[i];
            for(py = 0; py < hp; ++py){
                for(px = 0; px < wp; ++px){
                    // floor((px + .5) * w / wp) in integers: under -Ofast a division becomes a multiplication by the reciprocal, which
                    // moves a result that is exactly an integer to just below it
                    uint64_t sx = ((2*(uint64_t)px + 1)*r->w)/(2*(uint64_t)wp);
                    uint64_t sy = ((2*(uint64_t)py + 1)*r->h)/(2*(uint64_t)hp);
                    if(sx >= r->w) sx = r->w - 1;
                    if(sy >= r->h) sy = r->h - 1;
                    if(mask_rle_at(cum, r->m, sx*r->h + sy)) tmp[py*wp + px] = (float)(j + 1);
                }
            }
            free(cum);
        } else if(o->npoly > 0){
            rle_t *rs = calloc((size_t)o->npoly, sizeof(rle_t));
            rle_t merged = {0};
            int bad = 0;
            if(!o->xy || !o->k){
                *why = "a polygon list is NULL";
                free(rs);
                free(tmp);
                free(bytes);
                return -1;
            }
            for(q = 0; q < o->npoly && !bad; ++q){
                int k = o->k[q], v;
                double *scaled;
                if(k < 0 || !o->xy[q]){
                    *why = "a polygon has a negative point count or no coordinates";
                    bad = 1;
                    break;
                }
                scaled = malloc((2*(size_t)k + 1)*sizeof(double));
                for(v = 0; v < 2*k; ++v) scaled[v] = o->xy[q][v] / MASK_STRIDE;
                if(rle_from_poly(rs + q, scaled, (size_t)k, (uint32_t)hp, (uint32_t)wp, why)) bad = 1;
                free(scaled);
            }
            if(!bad && rle_merge(&merged, rs, (size_t)o->npoly)){
                *why = "rle_merge failed";
                bad = 1;
            }
            if(!bad){
                if(rle_decode(&merged, bytes)){
                    *why = "rle_decode failed";
                    bad = 1;
                } else {
                    for(py = 0; py < hp; ++py){
                        for(px = 0; px < wp; ++px){
                            if(bytes[(size_t)px*hp + py]) tmp[py*wp + px] = (float)(j + 1);
                        }
                    }
                }
            }
            for(q = 0; q < o->npoly; ++q){
                if(rs[q].cnts) rle_free(rs + q);
            }
            if(merged.cnts) rle_free(&merged);
            free(rs);
            if(bad){
                free(tmp);
                free(bytes);
                return -1;
            }
        }
    }
    memcpy(plane, tmp, (size_t)wp*hp*sizeof(float));
    free(tmp);
    free(bytes);
    return 0;
}

// ---------------------------------------------------------------- the loss

// A plane value is the foreground of row t when it equals (float)(t + 1). Compared by bit pattern: under -Ofast the
// compiler may treat x == y as true for a NaN x, and a NaN (or any other value) in the plane is background.
static int mask_is(float v, float want)
{
    uint32_t a, b;
    memcpy(&a, &v, sizeof a);
    memcpy(&b, &want, sizeof b);
    return a == b;
}

static double mask_sigmoid(double z)
{
    if(z >= 0) return 1/(1 + exp(-z));
    {
        double e = exp(z);
        return e/(1 + e);
    }
}

// the first and one past the last pixel (a superset: the exact test is made per pixel) of the crop on one axis
static void mask_range(double lo, double hi, int n, int *a, int *z)
{
    double a0 = floor(lo) - 1, z0 = ceil(hi) + 1;
    if(!(a0 > 0)) a0 = 0;
    if(!(z0 < n)) z0 = n;
    if(!(a0 < z0)) a0 = z0 = 0;
    *a = (int)a0;
    *z = (int)z0;
}

double detect_mask_loss(const layer head, network net, int b, int npos, const int *cell, const int *row, double norm)
{
    const layer proto = net.layers[head.proto_layer];
    int hw = head.w*head.h, C = head.classes, NM = head.mask_n;
    int Wp = proto.w, Hp = proto.h, pp = Wp*Hp;
    const float *truth = net.truth + (size_t)b*head.truth_stride + head.truth_offset;
    const float *plane = net.truth + (size_t)b*proto.truth_stride + proto.truth_offset;
    const float *P = proto.output + (size_t)b*proto.outputs;
    const float *out = head.output + (size_t)b*head.outputs;
    float *delta = head.delta + (size_t)b*head.outputs;
    float *pdelta = proto.delta + (size_t)b*proto.outputs;
    int *pix = malloc((size_t)(pp > 0 ? pp : 1)*sizeof(int));
    double da[MASK_MAX], a[MASK_MAX];
    double sum = 0;
    int i, k, q;
    for(i = 0; i < npos; ++i){
        const float *r = truth + 5*(size_t)row[i];
        double gx = r[0], gy = r[1], gw = r[2], gh = r[3];
        double x1 = (gx - gw/2)*Wp, x2 = (gx + gw/2)*Wp;
        double y1 = (gy - gh/2)*Hp, y2 = (gy + gh/2)*Hp;
        float want = (float)(row[i] + 1);
        int xa, xz, ya, yz, px, py, n = 0;
        double li = 0, c;
        mask_range(x1, x2, Wp, &xa, &xz);
        mask_range(y1, y2, Hp, &ya, &yz);
        for(py = ya; py < yz; ++py){
            if(!(py + .5 >= y1 && py + .5 < y2)) continue;
            for(px = xa; px < xz; ++px){
                if(!(px + .5 >= x1 && px + .5 < x2)) continue;
                pix[n++] = py*Wp + px;
            }
        }
        if(n == 0) continue;
        for(k = 0; k < NM; ++k){
            a[k] = out[(size_t)(4 + C + k)*hw + cell[i]];
            da[k] = 0;
        }
        c = head.mask_gain/(norm*n);
        for(q = 0; q < n; ++q){
            int p = pix[q];
            double y = mask_is(plane[p], want) ? 1 : 0, zz = 0, s, g, az;
            for(k = 0; k < NM; ++k) zz += a[k]*P[(size_t)k*pp + p];
            if(!mask_finite(zz)) continue;
            az = zz < 0 ? -zz : zz;
            li += (zz > 0 ? zz : 0) - zz*y + log1p(exp(-az));
            s = mask_sigmoid(zz);
            g = c*(s - y);
            for(k = 0; k < NM; ++k){
                da[k] -= g*P[(size_t)k*pp + p];
                pdelta[(size_t)k*pp + p] -= (float)(g*a[k]);
            }
        }
        for(k = 0; k < NM; ++k) delta[(size_t)(4 + C + k)*hw + cell[i]] += (float)da[k];
        sum += li/n;
    }
    free(pix);
    return head.mask_gain/norm*sum;
}

// ---------------------------------------------------------------- inference

// x / d as a division: under -Ofast the compiler may use x * (1 / d), which moves a value that is exactly 0.75 to just below it (the sign
// of the logit at a tie decides a pixel)
static double mask_div(double x, double d)
{
    volatile double dv = d;
    return x/dv;
}

// the sample point of pixel u of `n` pixels laid on `new_n` pixels of a net axis of `net_n` (letterbox: the pad on each side is (net_n - new_n)/2):
// ((u + .5) new_n / n + pad) / 4 - .5 = ((2u + 1) new_n + (net_n - new_n - 4) n) / (8 n), an integer over 8 n. Fills the plane indices of
// its stencil and the weight of the second one; the point is clamped below at 0 and the indices to the plane
static void mask_sample(int u, int n, int new_n, int net_n, int np, int *i0, int *i1, double *frac)
{
    long long num = (2LL*u + 1)*new_n + (long long)(net_n - new_n - MASK_STRIDE)*n, den = 8LL*n;
    long long f = 0, r = 0;
    if(num > 0){
        f = num/den;
        r = num - f*den;
    }
    *i0 = f < np - 1 ? (int)f : np - 1;
    *i1 = f + 1 < np - 1 ? (int)f + 1 : np - 1;
    *frac = mask_div((double)r, (double)den);
}

int mask_decode(uint8_t *out, int w, int h, const float *proto, int nm, int hp, int wp, const float *coef, box bb, int netw, int neth)
{
    int new_w, new_h, k, u, v, ua, uz, va, vz, p;
    double x1, x2, y1, y2;
    double *L;
    unsigned char *fin;
    int *ix0, *ix1;
    double *lx;
    if(!out || !proto || !coef || w < 1 || h < 1 || nm < 1 || hp < 1 || wp < 1 || netw < 1 || neth < 1) return -1;
    // the integer size letterbox_image gives the image (netw / w < neth / h in integers), the pads correct_yolo_boxes uses
    if((long long)netw*h < (long long)neth*w){
        new_w = netw;
        new_h = (int)(((long long)h*netw)/w);
    } else {
        new_h = neth;
        new_w = (int)(((long long)w*neth)/h);
    }
    memset(out, 0, (size_t)w*h);
    x1 = (double)bb.x - (double)bb.w/2;
    x2 = (double)bb.x + (double)bb.w/2;
    y1 = (double)bb.y - (double)bb.h/2;
    y2 = (double)bb.y + (double)bb.h/2;
    if(!mask_finite(x1) || !mask_finite(x2) || !mask_finite(y1) || !mask_finite(y2)) return 0;
    mask_range(x1, x2, w, &ua, &uz);
    mask_range(y1, y2, h, &va, &vz);
    if(ua >= uz || va >= vz) return 0;

    L = malloc((size_t)hp*wp*sizeof(double));
    fin = malloc((size_t)hp*wp);
    for(p = 0; p < hp*wp; ++p){
        double s = 0;
        for(k = 0; k < nm; ++k) s += (double)coef[k]*proto[(size_t)k*hp*wp + p];
        L[p] = s;
        fin[p] = (unsigned char)mask_finite(s);
    }
    ix0 = malloc((size_t)(uz - ua)*sizeof(int));
    ix1 = malloc((size_t)(uz - ua)*sizeof(int));
    lx = malloc((size_t)(uz - ua)*sizeof(double));
    for(u = ua; u < uz; ++u) mask_sample(u, w, new_w, netw, wp, &ix0[u - ua], &ix1[u - ua], &lx[u - ua]);
    for(v = va; v < vz; ++v){
        double ly;
        int b0, b1;
        if(!(v + .5 >= y1 && v + .5 < y2)) continue;
        mask_sample(v, h, new_h, neth, hp, &b0, &b1, &ly);
        for(u = ua; u < uz; ++u){
            int a0 = ix0[u - ua], a1 = ix1[u - ua];
            double fx = lx[u - ua], zz;
            int p00 = b0*wp + a0, p01 = b0*wp + a1, p10 = b1*wp + a0, p11 = b1*wp + a1;
            if(!(u + .5 >= x1 && u + .5 < x2)) continue;
            if(!(fin[p00] && fin[p01] && fin[p10] && fin[p11])) continue;
            zz = (1 - ly)*((1 - fx)*L[p00] + fx*L[p01]) + ly*((1 - fx)*L[p10] + fx*L[p11]);
            if(mask_finite(zz) && zz > 0) out[(size_t)u*h + v] = 1;
        }
    }
    free(L);
    free(fin);
    free(ix0);
    free(ix1);
    free(lx);
    return 0;
}

int detect_masks(network *net, const detection *dets, int n, int w, int h, const unsigned char *want, char **counts)
{
    int i, done = 0, head = -1;
    uint8_t *bytes;
    layer proto;
    if(!net || n < 0 || w < 1 || h < 1 || (n > 0 && (!dets || !want || !counts))) return -1;
    for(i = net->n - 1; i >= 0; --i){
        if(net->layers[i].type == DETECT && net->layers[i].mask_n > 0){
            head = i;
            break;
        }
    }
    if(head < 0) return -1;
    proto = net->layers[net->layers[head].proto_layer];
    if(proto.type != PROTO) return -1;
#ifdef GPU
    if(net->gpu_index >= 0) cuda_pull_array(proto.output_gpu, proto.output, proto.outputs);
#endif
    bytes = malloc((size_t)w*h);
    for(i = 0; i < n; ++i){
        rle_t r;
        counts[i] = 0;
        if(!want[i] || !dets[i].mask) continue;
        if(mask_decode(bytes, w, h, proto.output, net->layers[head].mask_n, proto.h, proto.w, dets[i].mask, dets[i].bbox, net->w, net->h)) continue;
        if(rle_encode(&r, bytes, (uint32_t)h, (uint32_t)w)) continue;
        counts[i] = rle_to_string(r.cnts, r.m);
        rle_free(&r);
        if(counts[i]) ++done;
    }
    free(bytes);
    return done;
}

char *mask_counts_escape(const char *counts)
{
    size_t n = strlen(counts), i, o = 0;
    char *s = malloc(2*n + 1);
    for(i = 0; i < n; ++i){
        if(counts[i] == '\\') s[o++] = '\\';
        s[o++] = counts[i];
    }
    s[o] = 0;
    return s;
}
