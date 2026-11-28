// Every layer's backward ADDS into what it propagates into: the input delta
// (the previous layer's delta) and, for [route] and [shortcut], the delta of an
// earlier layer. A later layer that reads the same output (a skip connection)
// has already written its share there, so a backward that overwrites loses it.
// gradcheck sees this only in a net that has such a connection in front of the
// layer; this test asks every layer.
//
// For every harness row and tests/cfg/accum.cfg: one forward pass; then, layer
// by layer from the last, the backward runs twice on the same layer delta, once
// with the input delta and all earlier layer deltas zero, giving g, and once
// with them pre-filled with p. Pass, per buffer:
//   max |after - (p + g)| <= 1e-5 max(1, max |p + g|)
// The layer types listed in ac_required must also have produced a non-zero g,
// so that the pass says something about them. A GPU build repeats all of it on
// the GPU.
//
// Not covered: [dropout] (in place: it shares its input's buffers), the
// recurrent layers, [detection], [iseg], [crop], xnor convolution (its GPU
// backward also rescales the input delta).
#include "harness.h"

#define AC_TOL 1e-5
#define AC_MAXL 64

static const h_row ac_extra = {"accum", "tests/cfg/accum.cfg", 0, H_L2, 0};

static const LAYER_TYPE ac_required[] = {
    CONVOLUTIONAL, DECONVOLUTIONAL, CONNECTED, MAXPOOL, SOFTMAX, ROUTE, COST, NORMALIZATION, AVGPOOL,
    LOCAL, SHORTCUT, ACTIVE, BATCHNORM, YOLO, REORG, UPSAMPLE, LOGXENT, L2NORM, LAYERNORM,
};
#define AC_NREQ ((int)(sizeof ac_required / sizeof ac_required[0]))

static const char *ac_type_name(LAYER_TYPE t)
{
    switch (t) {
        case CONVOLUTIONAL: return "convolutional";
        case DECONVOLUTIONAL: return "deconvolutional";
        case CONNECTED: return "connected";
        case MAXPOOL: return "maxpool";
        case SOFTMAX: return "softmax";
        case ROUTE: return "route";
        case COST: return "cost";
        case NORMALIZATION: return "normalization";
        case AVGPOOL: return "avgpool";
        case LOCAL: return "local";
        case SHORTCUT: return "shortcut";
        case ACTIVE: return "activation";
        case BATCHNORM: return "batchnorm";
        case REGION: return "region";
        case YOLO: return "yolo";
        case REORG: return "reorg";
        case UPSAMPLE: return "upsample";
        case LOGXENT: return "logistic";
        case L2NORM: return "l2norm";
        case LAYERNORM: return "layernorm";
        default: return "other";
    }
}

// A buffer a backward may write into: host and device copy of one delta.
typedef struct {
    int from;       // layer whose delta this is, -1 for the net input delta
    float *host;
    float *gpu;
    size_t n;
} ac_buf;

static void ac_write(const ac_buf *b, const float *v, int gpu)
{
#ifdef GPU
    if (gpu >= 0) {
        cuda_push_array(b->gpu, (float *)v, b->n);
        return;
    }
#endif
    memcpy(b->host, v, b->n * sizeof(float));
}

static void ac_read(const ac_buf *b, float *v, int gpu)
{
#ifdef GPU
    if (gpu >= 0) {
        cuda_pull_array(b->gpu, v, b->n);
        return;
    }
#endif
    memcpy(v, b->host, b->n * sizeof(float));
}

// Fills the targets with fill[k] (zeros when fill is NULL), sets the layer's own
// delta to d, runs the backward and reads the targets into got[k].
static void ac_backward(network sub, layer l, const ac_buf *own, const float *d, const ac_buf *t, int nt,
                        float *const *fill, float **got, int gpu)
{
    int k;
    for (k = 0; k < nt; ++k) {
        if (fill) {
            ac_write(&t[k], fill[k], gpu);
        } else {
            float *z = calloc(t[k].n, sizeof(float));
            ac_write(&t[k], z, gpu);
            free(z);
        }
    }
    ac_write(own, d, gpu);
#ifdef GPU
    if (gpu >= 0) l.backward_gpu(l, sub);
    else
#endif
        l.backward(l, sub);
    for (k = 0; k < nt; ++k) ac_read(&t[k], got[k], gpu);
}

// One net: returns the number of failing (layer, buffer) pairs; counts the
// layer backwards run and marks the types that produced a non-zero gradient.
static int ac_net(const h_row *r, int gpu, int *count, int *seen)
{
    network *net = h_load(r, gpu);
    int i, j, k, fails = 0;
    float *own_in;
    ac_buf in = {-1, 0, 0, 0};
    if (net->n > AC_MAXL) {
        printf("  %s has %d layers, the limit is %d\n", r->name, net->n, AC_MAXL);
        exit(2);
    }
    h_set_input(net, r);
    if (net->truth) {
        if (r == &ac_extra) {
            size_t m = (size_t)net->truths * net->batch, q;
            h_fill(net->truth, m, h_seed(r->name, 0x6006), 0.4f);
            for (q = 0; q < m; ++q) net->truth[q] += 0.5f;
        } else {
            h_set_truth(net, r);
        }
    }
    net->train = 1;
    forward_network(net);

    in.n = (size_t)net->inputs * net->batch;
    own_in = calloc(in.n, sizeof(float));
    in.host = own_in;
#ifdef GPU
    if (gpu >= 0) in.gpu = cuda_make_array(own_in, in.n);
#endif

    for (i = net->n - 1; i >= 0; --i) {
        layer l = net->layers[i];
        network sub = *net;
        ac_buf t[AC_MAXL + 1], own = {i, l.delta, 0, (size_t)l.outputs * l.batch};
        float *zero_got[AC_MAXL + 1], *fill[AC_MAXL + 1], *got[AC_MAXL + 1], *d;
        int nt = 0, nonzero = 0;
#ifdef GPU
        own.gpu = l.delta_gpu;
#endif
        if (l.type == DROPOUT) continue;
        sub.index = i;
        if (i == 0) {
            t[nt++] = in;
            sub.delta = in.host;
#ifdef GPU
            sub.delta_gpu = in.gpu;
#endif
        } else {
            layer *prev = &net->layers[i - 1];
            sub.input = prev->output;
            sub.delta = prev->delta;
#ifdef GPU
            sub.input_gpu = prev->output_gpu;
            sub.delta_gpu = prev->delta_gpu;
#endif
        }
        for (j = 0; j < i; ++j) {
            layer *e = &net->layers[j];
            if (!e->delta) continue;
            t[nt] = (ac_buf){j, e->delta, 0, (size_t)e->outputs * e->batch};
#ifdef GPU
            t[nt].gpu = e->delta_gpu;
#endif
            ++nt;
        }

        d = malloc(own.n * sizeof(float));
        h_fill(d, own.n, h_seed(r->name, 0x7007 + (uint32_t)i), 0.5f);
        for (k = 0; k < nt; ++k) {
            zero_got[k] = malloc(t[k].n * sizeof(float));
            got[k] = malloc(t[k].n * sizeof(float));
            fill[k] = malloc(t[k].n * sizeof(float));
            h_fill(fill[k], t[k].n, h_seed(r->name, 0x8008 + (uint32_t)(i * AC_MAXL + k)), 0.5f);
        }
        ac_backward(sub, l, &own, d, t, nt, 0, zero_got, gpu);
        ac_backward(sub, l, &own, d, t, nt, fill, got, gpu);
        ++*count;

        for (k = 0; k < nt; ++k) {
            double worst = 0, size = 1;
            size_t q;
            for (q = 0; q < t[k].n; ++q) {
                double want = (double)fill[k][q] + zero_got[k][q];
                double e = h_finite(got[k][q]) && h_finite(zero_got[k][q]) ? fabs((double)got[k][q] - want) : 1e30;
                if (e > worst) worst = e;
                if (fabs(want) > size) size = fabs(want);
                if (zero_got[k][q] != 0) nonzero = 1;
            }
            if (!(worst <= AC_TOL * size)) {
                char to[32] = "the input delta";
                if (t[k].from >= 0) snprintf(to, sizeof to, "the delta of layer %d", t[k].from);
                printf("  FAIL %s%s layer %d [%s]: does not add into %s (max |after - (p + g)| = %.3e)\n", r->name,
                       gpu >= 0 ? " GPU" : "", i, ac_type_name(l.type), to, worst);
                ++fails;
            }
            free(zero_got[k]);
            free(got[k]);
            free(fill[k]);
        }
        if (nonzero && (int)l.type < 64) seen[l.type] = 1;
        free(d);
    }
#ifdef GPU
    if (gpu >= 0) cuda_free(in.gpu);
#endif
    free(own_in);
    free_network(net);
    return fails;
}

static int ac_device(int gpu)
{
    int i, fails = 0, count = 0;
    int seen[64] = {0};
    fails += ac_net(&ac_extra, gpu, &count, seen);
    for (i = 0; i < H_NROWS; ++i) fails += ac_net(&h_rows[i], gpu, &count, seen);
    for (i = 0; i < AC_NREQ; ++i) {
        if (!seen[ac_required[i]]) {
            printf("  FAIL%s: no [%s] layer produced a non-zero gradient, nothing was checked for it\n",
                   gpu >= 0 ? " GPU" : "", ac_type_name(ac_required[i]));
            ++fails;
        }
    }
    printf("  %s: %d layer backwards, %d failures\n", gpu >= 0 ? "GPU" : "CPU", count, fails);
    return fails;
}

int main(void)
{
    int fails = ac_device(-1);
#ifdef GPU
    fails += ac_device(0);
#endif
    if (fails) {
        printf("accum: FAIL (%d)\n", fails);
        return 1;
    }
    printf("accum: PASS (%d nets, %d layer types)\n", H_NROWS + 1, AC_NREQ);
    return 0;
}
