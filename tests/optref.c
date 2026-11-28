// The optimiser against an oracle of its own: loops in double precision and an
// enumeration of the saved tensors, nothing shared with src/. gradcheck and
// parity prove that the backward matches the forward and the GPU the CPU; neither
// says what an update does.
//
// Notation as in the spec: u = a layer's *_updates (minus the gradient summed
// over the batch of one update), t = the update count (1 for the first update),
// lr = learning_rate * the layer's learning_rate.
//   SGD    d = u (weights: u - decay*batch*w); w += lr/batch d; u = momentum d
//   adam   d = u - decay*batch*w (weights, biases, scales); m, v on d;
//          w += lr mhat / (sqrt(vhat) + eps); u = 0
//   adamw  g = u/batch; m, v on g; w = w (1 - lr wd) + lr mhat / (sqrt(vhat) + eps),
//          wd = decay for tensors named weights, 0 for the rest; u = 0
//   mhat = m/(1 - B1^t), vhat = v/(1 - B2^t)
//   clip   coef = min(1, c/(norm + 1e-6)), norm = sqrt(sum (u/batch)^2) over every
//          learned tensor; u *= coef first
//   ema    shadow = e shadow + (1 - e) w for every saved tensor, after the update
//
// Sections (the name that a FAIL line carries):
//   file      layer_tensors, the weights file, [batchnorm] in it, a hand-written file
//   schedule  get_current_rate
//   parse     the new [net] keys, cfg/gru.cfg
//   sgd, adam, adamw, clip, ema   five update_network calls on the three opt cfgs
//   gpu       the same on the GPU, and CPU against GPU after real steps (GPU build)
//   sync      sync_nets of two nets (GPU build)
#include "harness.h"
#ifdef GPU
#include "optimizer.h"   // sumsq_gpu
#endif

#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#define OT_TMP "obj/optref.tmp.cfg"
#define OT_WTMP "obj/optref.weights.tmp"
#define OT_MAX 64
#define OT_STEPS 5
#define OT_HDR (3 * sizeof(int) + sizeof(size_t))

static const char *ot_sec = "";
static int ot_bad;

#define OT_FAIL(...)                       \
    do {                                   \
        printf("  FAIL %s: ", ot_sec);     \
        printf(__VA_ARGS__);               \
        printf("\n");                      \
        ++ot_bad;                          \
    } while (0)

// ------------------------------------------------------------ cases
enum { OT_SGD, OT_ADAM, OT_ADAMW };

typedef struct {
    const char *name, *cfg;
    int batch;          // net->batch * net->subdivisions
    int nscale;         // layers 0 .. nscale-1 have learning_rate=scale[i] in the cfg (0: frozen)
    double scale[8];
    int no_adam;        // [local] and [crnn] refuse adam and adamw: a case for sgd only
} ot_case;

static const ot_case ot_cases[] = {
    {"opt_main",   "tests/cfg/opt_main.cfg",   8, 5, {0.5, 0.25, 0.75, 1.0, 0.4}, 0},
    {"opt_deconv", "tests/cfg/opt_deconv.cfg", 4, 1, {0.5}, 0},
    {"opt_seq",    "tests/cfg/opt_seq.cfg",    8, 0, {0}, 0},
    {"opt_seqbn",  "tests/cfg/opt_seqbn.cfg",  8, 0, {0}, 0},
    {"opt_misc",   "tests/cfg/opt_misc.cfg",   8, 1, {0.0}, 1},
};
#define OT_NCASES ((int)(sizeof ot_cases / sizeof ot_cases[0]))

// the learning_rate multiplier of a layer, as the cfg of the case sets it
static double ot_scale(const ot_case *c, int layer)
{
    return layer < c->nscale ? c->scale[layer] : 1.0;
}

// a frozen layer never moves and is no part of the gradient norm
static int ot_frozen(const ot_case *c, int layer)
{
    return layer < c->nscale && c->scale[layer] == 0;
}

// The mode that an update test of this case may use in place of `mode`.
static int ot_mode_for(const ot_case *c, int mode)
{
    return c->no_adam ? OT_SGD : mode;
}

typedef struct {
    int mode;
    float lr, mom, decay, b1, b2, eps, clip, ema;
} ot_hp;

static ot_hp ot_hp_of(int mode)
{
    ot_hp h = {mode, 0.01f, 0, 0.1f, 0.9f, 0.999f, 0.01f, 0, 0};
    if (mode == OT_SGD) {
        h.mom = 0.9f;
        h.decay = 0;
    }
    return h;
}

static void ot_keys(const ot_hp *h, char *out, size_t cap)
{
    int n = snprintf(out, cap, "learning_rate=%.9g\nmomentum=%.9g\ndecay=%.9g\n", (double)h->lr, (double)h->mom, (double)h->decay);
    if (h->mode != OT_SGD)
        n += snprintf(out + n, cap - n, "%s=1\nB1=%.9g\nB2=%.9g\neps=%.9g\n", h->mode == OT_ADAM ? "adam" : "adamw", (double)h->b1, (double)h->b2,
                      (double)h->eps);
    if (h->clip > 0) n += snprintf(out + n, cap - n, "grad_norm_clip=%.9g\n", (double)h->clip);
    if (h->ema > 0) n += snprintf(out + n, cap - n, "ema=%.9g\n", (double)h->ema);
}

static const char *ot_mode_name(int mode)
{
    return mode == OT_SGD ? "sgd" : mode == OT_ADAM ? "adam" : "adamw";
}

// ------------------------------------------------------------ nets
// The cfg with `keys` right after [net]: the first key of a name wins.
static void ot_write_cfg(const char *src, const char *keys)
{
    FILE *in = fopen(src, "r"), *out = fopen(OT_TMP, "w");
    char line[4096];
    int done = 0;
    if (!in || !out) {
        printf("  cannot open %s or %s (run from the repo root)\n", src, OT_TMP);
        exit(2);
    }
    while (fgets(line, sizeof line, in)) {
        fputs(line, out);
        if (!done && !strncmp(line, "[net]", 5)) {
            fputs(keys, out);
            done = 1;
        }
    }
    fclose(in);
    fclose(out);
}

static network *ot_parse_tmp(int gpu)
{
    network *net;
#ifdef GPU
    if (gpu >= 0) cuda_set_device(gpu);
#endif
    gpu_index = gpu;
    net = parse_network_cfg(OT_TMP);
    gpu_index = gpu;
    *net->seen = 0;
    remove(OT_TMP);
    return net;
}

static network *ot_parse(const char *cfg, const char *keys, int gpu)
{
    ot_write_cfg(cfg, keys);
    return ot_parse_tmp(gpu);
}

// A cfg of this file: [net] with `net_keys`, then `layers`.
static network *ot_parse_text(const char *net_keys, const char *layers, int gpu)
{
    FILE *f = fopen(OT_TMP, "w");
    if (!f) {
        printf("  cannot write %s\n", OT_TMP);
        exit(2);
    }
    fprintf(f, "[net]\n%s\n%s", net_keys, layers);
    fclose(f);
    return ot_parse_tmp(gpu);
}

// ------------------------------------------------------------ own tensors
enum { OT_P, OT_G, OT_M, OT_V };
enum { R_W, R_B, R_S, R_RM, R_RV };

typedef struct {
    const char *name;
    size_t n;
    float *p, *g, *m, *v;
    float *pg, *gg, *mg, *vg;   // device copies, NULL in a CPU build
    int layer, ord;             // layer of the net, position in that layer's list
    int weights;                // AdamW decays it
    int stat;                   // a rolling statistic
} ot_t;

static ot_t ot_one(const layer *l, int role, size_t n, int learned)
{
    ot_t t;
    memset(&t, 0, sizeof t);
    t.n = n;
    switch (role) {
    case R_W:
        t.name = "weights";
        t.weights = 1;
        t.p = l->weights;
        t.g = l->weight_updates;
        t.m = l->m;
        t.v = l->v;
#ifdef GPU
        t.pg = l->weights_gpu;
        t.gg = l->weight_updates_gpu;
        t.mg = l->m_gpu;
        t.vg = l->v_gpu;
#endif
        break;
    case R_B:
        t.name = "biases";
        t.p = l->biases;
        t.g = l->bias_updates;
        t.m = l->bias_m;
        t.v = l->bias_v;
#ifdef GPU
        t.pg = l->biases_gpu;
        t.gg = l->bias_updates_gpu;
        t.mg = l->bias_m_gpu;
        t.vg = l->bias_v_gpu;
#endif
        break;
    case R_S:
        t.name = "scales";
        t.p = l->scales;
        t.g = l->scale_updates;
        t.m = l->scale_m;
        t.v = l->scale_v;
#ifdef GPU
        t.pg = l->scales_gpu;
        t.gg = l->scale_updates_gpu;
        t.mg = l->scale_m_gpu;
        t.vg = l->scale_v_gpu;
#endif
        break;
    case R_RM:
        t.name = "rolling_mean";
        t.stat = 1;
        t.p = l->rolling_mean;
#ifdef GPU
        t.pg = l->rolling_mean_gpu;
#endif
        break;
    default:
        t.name = "rolling_variance";
        t.stat = 1;
        t.p = l->rolling_variance;
#ifdef GPU
        t.pg = l->rolling_variance_gpu;
#endif
        break;
    }
    if (!learned) t.g = t.gg = 0;
    return t;
}

static int ot_conv(const layer *l, ot_t *t, int k)
{
    size_t n = (size_t)l->n;
    size_t nw = l->type == CONVOLUTIONAL ? (size_t)(l->c / l->groups) * l->n * l->size_h * l->size_w : (size_t)l->c * l->n * l->size * l->size;
    t[k++] = ot_one(l, R_B, n, 1);
    if (l->batch_normalize) {
        t[k++] = ot_one(l, R_S, n, 1);
        t[k++] = ot_one(l, R_RM, n, 0);
        t[k++] = ot_one(l, R_RV, n, 0);
    }
    t[k++] = ot_one(l, R_W, nw, 1);
    return k;
}

static int ot_conn(const layer *l, ot_t *t, int k)
{
    size_t n = (size_t)l->outputs;
    t[k++] = ot_one(l, R_B, n, 1);
    t[k++] = ot_one(l, R_W, (size_t)l->outputs * (size_t)l->inputs, 1);
    if (l->batch_normalize) {
        t[k++] = ot_one(l, R_S, n, 1);
        t[k++] = ot_one(l, R_RM, n, 0);
        t[k++] = ot_one(l, R_RV, n, 0);
    }
    return k;
}

// The saved tensors of one layer in file order.
static int ot_layer_list(const layer *l, ot_t *t)
{
    int k = 0;
    if (l->type == CONVOLUTIONAL || l->type == DECONVOLUTIONAL) {
        k = ot_conv(l, t, k);
    } else if (l->type == LOCAL) {
        // the weights file: biases, then one kernel per output location
        t[k++] = ot_one(l, R_B, (size_t)l->outputs, 1);
        t[k++] = ot_one(l, R_W, (size_t)l->c * l->n * l->size * l->size * l->out_h * l->out_w, 1);
    } else if (l->type == CRNN) {
        k = ot_conv(l->input_layer, t, k);
        k = ot_conv(l->self_layer, t, k);
        k = ot_conv(l->output_layer, t, k);
    } else if (l->type == CONNECTED) {
        k = ot_conn(l, t, k);
    } else if (l->type == BATCHNORM) {
        size_t n = (size_t)l->c;
        t[k++] = ot_one(l, R_B, n, 1);
        t[k++] = ot_one(l, R_S, n, 1);
        t[k++] = ot_one(l, R_RM, n, 0);
        t[k++] = ot_one(l, R_RV, n, 0);
    } else if (l->type == LAYERNORM) {
        t[k++] = ot_one(l, R_B, (size_t)l->c, !l->rms);
        t[k++] = ot_one(l, R_S, (size_t)l->c, 1);
    } else if (l->type == RNN) {
        k = ot_conn(l->input_layer, t, k);
        k = ot_conn(l->self_layer, t, k);
        k = ot_conn(l->output_layer, t, k);
    } else if (l->type == GRU) {
        k = ot_conn(l->wz, t, k);
        k = ot_conn(l->wr, t, k);
        k = ot_conn(l->wh, t, k);
        k = ot_conn(l->uz, t, k);
        k = ot_conn(l->ur, t, k);
        k = ot_conn(l->uh, t, k);
    } else if (l->type == LSTM) {
        k = ot_conn(l->wi, t, k);
        k = ot_conn(l->wf, t, k);
        k = ot_conn(l->wo, t, k);
        k = ot_conn(l->wg, t, k);
        k = ot_conn(l->ui, t, k);
        k = ot_conn(l->uf, t, k);
        k = ot_conn(l->uo, t, k);
        k = ot_conn(l->ug, t, k);
    }
    return k;
}

static int ot_list(network *net, ot_t *t)
{
    int i, j, k = 0;
    for (i = 0; i < net->n; ++i) {
        int nt = ot_layer_list(&net->layers[i], t + k);
        for (j = 0; j < nt; ++j) {
            t[k + j].layer = i;
            t[k + j].ord = j;
        }
        k += nt;
    }
    return k;
}

static float *ot_host(const ot_t *t, int what)
{
    return what == OT_P ? t->p : what == OT_G ? t->g : what == OT_M ? t->m : t->v;
}

#ifdef GPU
static float *ot_dev(const ot_t *t, int what)
{
    return what == OT_P ? t->pg : what == OT_G ? t->gg : what == OT_M ? t->mg : t->vg;
}
#endif

// A copy of a tensor's values, from the device when gpu >= 0.
static void ot_get(const ot_t *t, int what, int gpu, float *out)
{
    // a buffer the layer does not have reads as zeros (the checks then fail)
#ifdef GPU
    if (gpu >= 0) {
        if (ot_dev(t, what)) cuda_pull_array(ot_dev(t, what), out, t->n);
        else memset(out, 0, t->n * sizeof(float));
        return;
    }
#endif
    (void)gpu;
    if (ot_host(t, what)) memcpy(out, ot_host(t, what), t->n * sizeof(float));
    else memset(out, 0, t->n * sizeof(float));
}

// Host and device both.
static void ot_set(const ot_t *t, int what, int gpu, const float *in)
{
    if (!ot_host(t, what)) return;
    memcpy(ot_host(t, what), in, t->n * sizeof(float));
#ifdef GPU
    if (gpu >= 0) cuda_push_array(ot_dev(t, what), (float *)in, t->n);
#endif
    (void)gpu;
}

// The shadow of a tensor, NULL when the layer has none.
static float *ot_shadow(network *net, const ot_t *t, int gpu)
{
    layer *l = &net->layers[t->layer];
#ifdef GPU
    if (gpu >= 0) return l->ema_gpu ? l->ema_gpu[t->ord] : 0;
#endif
    (void)gpu;
    return l->ema ? l->ema[t->ord] : 0;
}

static void ot_get_shadow(network *net, const ot_t *t, int gpu, float *out)
{
    float *s = ot_shadow(net, t, gpu);
    if (!s) {
        memset(out, 0, t->n * sizeof(float));
        return;
    }
#ifdef GPU
    if (gpu >= 0) {
        cuda_pull_array(s, out, t->n);
        return;
    }
#endif
    memcpy(out, s, t->n * sizeof(float));
}

// Parameters from the hash: weights, biases, scales and statistics all far
// from zero, so a decay on any of them moves it by much more than the tolerance.
static void ot_fill_params(network *net, const ot_t *t, int nt, uint32_t salt, int gpu)
{
    int k;
    (void)net;
    for (k = 0; k < nt; ++k) {
        float *x = malloc(t[k].n * sizeof(float));
        uint32_t s = h_seed("optref params", salt * 4096 + (uint32_t)k);
        if (!strcmp(t[k].name, "weights")) h_fill(x, t[k].n, s, 0.5f);
        else if (!strcmp(t[k].name, "biases")) h_fill_around(x, t[k].n, s, 0.5f, 0.5f);
        else if (!strcmp(t[k].name, "scales")) h_fill_around(x, t[k].n, s, 1.0f, 0.5f);
        else if (!strcmp(t[k].name, "rolling_mean")) h_fill(x, t[k].n, s, 0.3f);
        else h_fill_around(x, t[k].n, s, 1.0f, 0.5f);
        ot_set(&t[k], OT_P, gpu, x);
        free(x);
    }
}

// ------------------------------------------------------------ comparison
static int ot_close(double got, double ref, double tol, double floor_)
{
    return h_finited(got) && fabs(got - ref) <= tol * fmax(floor_, fabs(ref));
}

// float values against double references: |got - ref| <= tol max(floor, |ref|)
static int ot_cmp(const char *what, const ot_case *c, int step, const ot_t *t, const float *got, const double *ref, double tol, double floor_)
{
    size_t i, worst = 0;
    double wd = -1;
    int ok = 1;
    for (i = 0; i < t->n; ++i) {
        double d = h_finite(got[i]) ? fabs((double)got[i] - ref[i]) : 1e30;
        if (!ot_close(got[i], ref[i], tol, floor_)) ok = 0;
        if (d > wd) {
            wd = d;
            worst = i;
        }
    }
    if (!ok)
        OT_FAIL("%s step %d layer %d %s %s: [%zu] is %.9g, the oracle says %.9g (tolerance %.0e)", c->name, step, t->layer, t->name, what, worst,
                (double)got[worst], ref[worst], tol);
    return ok;
}

// ------------------------------------------------------------ the run
typedef struct {
    ot_t t[OT_MAX];
    int nt;
    double *w[OT_MAX], *m[OT_MAX], *v[OT_MAX], *s[OT_MAX], *unew[OT_MAX];
    float *u[OT_MAX];
} ot_run_t;

static void ot_run_alloc(ot_run_t *r)
{
    int k;
    for (k = 0; k < r->nt; ++k) {
        size_t n = r->t[k].n;
        r->w[k] = calloc(n, sizeof(double));
        r->m[k] = calloc(n, sizeof(double));
        r->v[k] = calloc(n, sizeof(double));
        r->s[k] = calloc(n, sizeof(double));
        r->unew[k] = calloc(n, sizeof(double));
        r->u[k] = calloc(n, sizeof(float));
    }
}

static void ot_run_free(ot_run_t *r)
{
    int k;
    for (k = 0; k < r->nt; ++k) {
        free(r->w[k]);
        free(r->m[k]);
        free(r->v[k]);
        free(r->s[k]);
        free(r->unew[k]);
        free(r->u[k]);
    }
    free(r);
}

// The update of this step: hash values in [-0.16, 0.16], in the update buffers.
static void ot_fill_u(ot_run_t *r, const ot_case *c, int step, int gpu)
{
    int k;
    for (k = 0; k < r->nt; ++k) {
        if (!r->t[k].g) continue;
        h_fill(r->u[k], r->t[k].n, h_seed(c->name, 1000u * (uint32_t)step + (uint32_t)k), 0.16f);
        ot_set(&r->t[k], OT_G, gpu, r->u[k]);
    }
}

// The rolling statistics are not touched by an update: a new value each step
// makes their shadows move.
static void ot_refill_stats(network *net, ot_run_t *r, int step, int gpu)
{
    int k;
    size_t i;
    (void)net;
    for (k = 0; k < r->nt; ++k) {
        float *x;
        if (!r->t[k].stat) continue;
        x = malloc(r->t[k].n * sizeof(float));
        h_fill_around(x, r->t[k].n, h_seed("optref stats", 100u * (uint32_t)step + (uint32_t)k), 1.0f, 0.5f);
        ot_set(&r->t[k], OT_P, gpu, x);
        for (i = 0; i < r->t[k].n; ++i) r->w[k][i] = x[i];
        free(x);
    }
}

static double ot_norm(const ot_run_t *r, const ot_case *c)
{
    double s = 0, batch = c->batch;
    int k;
    size_t i;
    for (k = 0; k < r->nt; ++k) {
        if (!r->t[k].g || ot_frozen(c, r->t[k].layer)) continue;
        for (i = 0; i < r->t[k].n; ++i) s += ((double)r->u[k][i] / batch) * ((double)r->u[k][i] / batch);
    }
    return sqrt(s);
}

static void ot_ref_step(const ot_hp *h, const ot_case *c, ot_run_t *r, int step, double coef)
{
    double batch = c->batch;
    double b1 = h->b1, b2 = h->b2, bc1 = 1 - pow(b1, step), bc2 = 1 - pow(b2, step);
    int k;
    size_t i;
    for (k = 0; k < r->nt; ++k) {
        const ot_t *t = &r->t[k];
        double lr = (double)h->lr * ot_scale(c, t->layer);
        if (!t->g) continue;
        for (i = 0; i < t->n; ++i) {
            double u = (double)r->u[k][i] * coef, w = r->w[k][i];
            if (h->mode == OT_SGD) {
                double d = u - (t->weights ? (double)h->decay * batch * w : 0.0);
                r->w[k][i] = w + lr / batch * d;
                r->unew[k][i] = (double)h->mom * d;
            } else if (h->mode == OT_ADAM) {
                double d = u - (double)h->decay * batch * w;
                r->m[k][i] = b1 * r->m[k][i] + (1 - b1) * d;
                r->v[k][i] = b2 * r->v[k][i] + (1 - b2) * d * d;
                r->w[k][i] = w + lr * (r->m[k][i] / bc1) / (sqrt(r->v[k][i] / bc2) + (double)h->eps);
                r->unew[k][i] = 0;
            } else {
                double g = u / batch, wd = t->weights ? (double)h->decay : 0.0;
                r->m[k][i] = b1 * r->m[k][i] + (1 - b1) * g;
                r->v[k][i] = b2 * r->v[k][i] + (1 - b2) * g * g;
                r->w[k][i] = w * (1 - lr * wd) + lr * (r->m[k][i] / bc1) / (sqrt(r->v[k][i] / bc2) + (double)h->eps);
                r->unew[k][i] = 0;
            }
        }
    }
}

// The oracle against the net after one update. Returns 1 when everything agrees.
static int ot_check_step(network *net, const ot_hp *h, const ot_case *c, ot_run_t *r, int step, int gpu)
{
    int k, ok = 1;
    for (k = 0; k < r->nt; ++k) {
        const ot_t *t = &r->t[k];
        float *x = malloc(t->n * sizeof(float));
        ot_get(t, OT_P, gpu, x);
        ok &= ot_cmp("value", c, step, t, x, r->w[k], 1e-5, 1.0);
        if (t->g) {
            double *zero = r->unew[k];
            ot_get(t, OT_G, gpu, x);
            ok &= ot_cmp(h->mode == OT_SGD ? "update times momentum" : "update (zero)", c, step, t, x, zero, 1e-6, 1.0);
            if (h->mode != OT_SGD) {
                ot_get(t, OT_M, gpu, x);
                ok &= ot_cmp("first moment", c, step, t, x, r->m[k], 1e-5, 0.1);
                ot_get(t, OT_V, gpu, x);
                ok &= ot_cmp("second moment", c, step, t, x, r->v[k], 1e-5, 1e-4);
            }
        }
        if (h->ema > 0) {
            ot_get_shadow(net, t, gpu, x);
            ok &= ot_cmp("shadow", c, step, t, x, r->s[k], 1e-6, 1.0);
        }
        free(x);
    }
    return ok;
}

// Five update_network calls against the oracle. Returns the final values of
// every tensor, concatenated (the caller frees them).
static float *ot_run(const ot_case *c, const ot_hp *h, int gpu, int nsteps, size_t *total)
{
    char keys[512];
    network *net;
    ot_run_t *r = calloc(1, sizeof *r);
    float *out;
    size_t all = 0, off = 0, i;
    int k, step, ok = 1;
    ot_keys(h, keys, sizeof keys);
    net = ot_parse(c->cfg, keys, gpu);
    if (net->batch * net->subdivisions != c->batch) OT_FAIL("%s: batch %d x %d, expected %d", c->name, net->batch, net->subdivisions, c->batch);
    r->nt = ot_list(net, r->t);
    ot_run_alloc(r);
    ot_fill_params(net, r->t, r->nt, 1, gpu);
    for (k = 0; k < r->nt; ++k) {
        for (i = 0; i < r->t[k].n; ++i) r->w[k][i] = r->t[k].p[i];
        all += r->t[k].n;
    }
    if (h->ema > 0) {
        ema_reset(net);
        for (k = 0; k < r->nt; ++k) memcpy(r->s[k], r->w[k], r->t[k].n * sizeof(double));
    }
    for (step = 1; step <= nsteps && ok; ++step) {
        double coef = 1, norm;
        if (h->ema > 0) ot_refill_stats(net, r, step, gpu);
        ot_fill_u(r, c, step, gpu);
        norm = ot_norm(r, c);
        if (h->clip > 0) {
            double got = grad_norm_network(net);
            coef = fmin(1.0, (double)h->clip / (norm + 1e-6));
            if (!(fabs(got - norm) <= 1e-6 * norm)) {
                OT_FAIL("%s step %d: grad_norm_network is %.9g, the oracle says %.9g", c->name, step, got, norm);
                ok = 0;
            }
        }
        update_network(net);
        ot_ref_step(h, c, r, step, coef);
        if (h->ema > 0) {
            for (k = 0; k < r->nt; ++k)
                for (i = 0; i < r->t[k].n; ++i) r->s[k][i] = (double)h->ema * r->s[k][i] + (1 - (double)h->ema) * r->w[k][i];
        }
        ok &= ot_check_step(net, h, c, r, step, gpu);
    }
    out = malloc(all * sizeof(float) + 1);
    for (k = 0; k < r->nt; ++k) {
        ot_get(&r->t[k], OT_P, gpu, out + off);
        off += r->t[k].n;
    }
    if (total) *total = all;
    ot_run_free(r);
    free_network(net);
    return out;
}

static int ot_ran(const char *what, const ot_case *c, int gpu, int before)
{
    int ok = ot_bad == before;
    printf("  %-10s %s %s: %s\n", c->name, what, gpu >= 0 ? "GPU" : "CPU", ok ? "ok" : "FAIL");
    return ok;
}

static void ot_mode_cases(int mode, int gpu)
{
    int i;
    for (i = 0; i < OT_NCASES; ++i) {
        ot_hp h = ot_hp_of(mode);
        int before = ot_bad;
        if (mode != OT_SGD && ot_cases[i].no_adam) continue;
        free(ot_run(&ot_cases[i], &h, gpu, OT_STEPS, 0));
        ot_ran(ot_mode_name(mode), &ot_cases[i], gpu, before);
    }
}

// ------------------------------------------------------------ clip
// The norm of the first update, from a plain net.
static double ot_first_norm(const ot_case *c, int gpu, int check)
{
    ot_hp h = ot_hp_of(OT_SGD);
    char keys[256];
    network *net;
    ot_run_t *r = calloc(1, sizeof *r);
    double norm;
    h.mom = 0;
    ot_keys(&h, keys, sizeof keys);
    net = ot_parse(c->cfg, keys, gpu);
    r->nt = ot_list(net, r->t);
    ot_run_alloc(r);
    ot_fill_u(r, c, 1, gpu);
    norm = ot_norm(r, c);
    if (check) {
        double got = grad_norm_network(net);
        if (!(fabs(got - norm) <= 1e-6 * norm)) OT_FAIL("%s: grad_norm_network is %.9g, the oracle says %.9g", c->name, got, norm);
        else printf("  %-10s norm %.6g %s: ok\n", c->name, norm, gpu >= 0 ? "GPU" : "CPU");
    }
    ot_run_free(r);
    free_network(net);
    return norm;
}

static void ot_clip(int gpu)
{
    int i;
    for (i = 0; i < OT_NCASES; ++i) {
        const ot_case *c = &ot_cases[i];
        double norm = ot_first_norm(c, gpu, 1);
        int before, mode;
        for (mode = OT_SGD; mode <= OT_ADAMW; mode += 2) {
            ot_hp h = ot_hp_of(mode);
            before = ot_bad;
            if (mode == OT_ADAMW && c->no_adam) continue;
            if (mode == OT_SGD) {
                h.mom = 0;
                h.decay = 0;
            }
            h.clip = (float)(0.5 * norm);
            free(ot_run(c, &h, gpu, OT_STEPS, 0));
            ot_ran(mode == OT_SGD ? "clip half, sgd" : "clip half, adamw", c, gpu, before);
        }
    }
    {
        // c = twice the norm never clips: the weights are those of a run without a clip
        const ot_case *c = &ot_cases[0];
        double norm = ot_first_norm(c, gpu, 0);
        ot_hp a = ot_hp_of(OT_ADAMW), b = ot_hp_of(OT_ADAMW);
        size_t na, nb, q;
        float *wa, *wb;
        int before = ot_bad, same;
        b.clip = (float)(2 * norm);
        wa = ot_run(c, &a, gpu, OT_STEPS, &na);
        wb = ot_run(c, &b, gpu, OT_STEPS, &nb);
        same = na == nb;
        for (q = 0; same && q < na; ++q) same = memcmp(wa + q, wb + q, sizeof(float)) == 0;
        if (!same) OT_FAIL("%s: a clip of twice the norm changed the weights", c->name);
        ot_ran("clip twice the norm", c, gpu, before);
        free(wa);
        free(wb);
    }
}

// ------------------------------------------------------------ ema
// One update_network of a net whose layers are all in `r`: the statistics get
// new values first, like the steps of ot_run.
static void ot_net_step(network *net, ot_run_t *r, const ot_case *c, int step, int gpu)
{
    ot_refill_stats(net, r, step, gpu);
    ot_fill_u(r, c, step, gpu);
    update_network(net);
}

static float *ot_snapshot(network *net, ot_run_t *r, int what, int gpu, size_t *total);

static ot_run_t *ot_ema_net(const ot_case *c, const char *keys, int gpu, network **out)
{
    network *net = ot_parse(c->cfg, keys, gpu);
    ot_run_t *r = calloc(1, sizeof *r);
    size_t n;
    float *w, *sh;
    r->nt = ot_list(net, r->t);
    ot_run_alloc(r);
    // parse_network_cfg ends with ema_reset: the shadow starts as the initial weights
    w = ot_snapshot(net, r, OT_P, gpu, &n);
    sh = ot_snapshot(net, r, -1, gpu, &n);
    if (memcmp(w, sh, n * sizeof(float)) != 0) OT_FAIL("%s: after parse_network_cfg the shadow is not the weights", c->name);
    free(w);
    free(sh);
    ot_fill_params(net, r->t, r->nt, 2, gpu);
    ema_reset(net);
    *out = net;
    return r;
}

// Values of every tensor (what: OT_P, OT_M, OT_V, -1 for the shadow), in one array.
static float *ot_snapshot(network *net, ot_run_t *r, int what, int gpu, size_t *total)
{
    size_t all = 0, off = 0;
    float *out;
    int k;
    for (k = 0; k < r->nt; ++k) all += r->t[k].n;
    out = calloc(all + 1, sizeof(float));
    for (k = 0; k < r->nt; ++k) {
        if (what < 0) ot_get_shadow(net, &r->t[k], gpu, out + off);
        else if (ot_host(&r->t[k], what)) ot_get(&r->t[k], what, gpu, out + off);
        off += r->t[k].n;
    }
    if (total) *total = all;
    return out;
}

// The tensors of the file at OT_WTMP against `want` (one array in list order).
static int ot_file_equals(ot_run_t *r, network *net, const float *want, const char *what)
{
    FILE *f = fopen(OT_WTMP, "rb");
    size_t all = 0, got;
    float *buf;
    int k, ok = 1;
    for (k = 0; k < r->nt; ++k) all += r->t[k].n;
    (void)net;
    if (!f) {
        OT_FAIL("%s: no file", what);
        return 0;
    }
    buf = malloc(all * sizeof(float) + 1);
    fseek(f, (long)OT_HDR, SEEK_SET);
    got = fread(buf, sizeof(float), all, f);
    if (got != all || memcmp(buf, want, all * sizeof(float)) != 0) {
        OT_FAIL("%s: the weights file does not hold the expected values (%zu of %zu floats read)", what, got, all);
        ok = 0;
    }
    fclose(f);
    free(buf);
    return ok;
}

static void ot_ema_extra(const ot_case *c, int gpu)
{
    char keys[512];
    ot_hp h = ot_hp_of(ot_mode_for(c, OT_ADAMW));
    network *a, *b;
    ot_run_t *ra, *rb;
    size_t n, q;
    float *w0, *s0, *w1, *s1, *wa, *wb;
    int step, before = ot_bad;
    h.ema = 0.9f;
    ot_keys(&h, keys, sizeof keys);

    // loading weights puts the loaded values into the shadow
    {
        network *src = ot_parse(c->cfg, keys, -1);
        ot_run_t *rs = calloc(1, sizeof *rs);
        float *want;
        rs->nt = ot_list(src, rs->t);
        ot_run_alloc(rs);
        ot_fill_params(src, rs->t, rs->nt, 3, -1);
        gpu_index = -1;
        save_weights(src, OT_WTMP);
        b = ot_parse(c->cfg, keys, gpu);
        rb = calloc(1, sizeof *rb);
        rb->nt = ot_list(b, rb->t);
        ot_run_alloc(rb);
        gpu_index = gpu;
        load_weights(b, OT_WTMP);
        gpu_index = gpu;
        want = ot_snapshot(src, rs, OT_P, -1, &n);
        s1 = ot_snapshot(b, rb, -1, gpu, &n);
        if (memcmp(want, s1, n * sizeof(float)) != 0) OT_FAIL("%s: after load_weights the shadow is not the loaded values", c->name);
        remove(OT_WTMP);
        free(want);
        free(s1);
        ot_run_free(rs);
        ot_run_free(rb);
        free_network(src);
        free_network(b);
    }

    // a swap and a swap back leave no trace
    ra = ot_ema_net(c, keys, gpu, &a);
    rb = ot_ema_net(c, keys, gpu, &b);
    for (step = 1; step <= 3; ++step) {
        ot_net_step(a, ra, c, step, gpu);
        ot_net_step(b, rb, c, step, gpu);
    }
    w0 = ot_snapshot(a, ra, OT_P, gpu, &n);
    s0 = ot_snapshot(a, ra, -1, gpu, &n);
    ema_swap(a);
    w1 = ot_snapshot(a, ra, OT_P, gpu, &n);
    s1 = ot_snapshot(a, ra, -1, gpu, &n);
    if (memcmp(w1, s0, n * sizeof(float)) != 0) OT_FAIL("%s: after ema_swap the weights are not the shadow", c->name);
    if (memcmp(s1, w0, n * sizeof(float)) != 0) OT_FAIL("%s: after ema_swap the shadow is not the weights", c->name);
    gpu_index = gpu;
    save_weights(a, OT_WTMP);
    gpu_index = gpu;
    ot_file_equals(ra, a, s0, c->name);
    remove(OT_WTMP);
    free(w1);
    free(s1);
    ema_swap(a);
    w1 = ot_snapshot(a, ra, OT_P, gpu, &n);
    s1 = ot_snapshot(a, ra, -1, gpu, &n);
    if (memcmp(w1, w0, n * sizeof(float)) != 0 || memcmp(s1, s0, n * sizeof(float)) != 0) OT_FAIL("%s: ema_swap twice did not restore the net", c->name);
    free(w0);
    free(s0);
    free(w1);
    free(s1);
    for (step = 4; step <= 8; ++step) {
        ot_net_step(a, ra, c, step, gpu);
        ot_net_step(b, rb, c, step, gpu);
    }
    for (q = 0; q < 4; ++q) {
        int what = q == 0 ? OT_P : q == 1 ? OT_M : q == 2 ? OT_V : -1;
        wa = ot_snapshot(a, ra, what, gpu, &n);
        wb = ot_snapshot(b, rb, what, gpu, &n);
        if (memcmp(wa, wb, n * sizeof(float)) != 0)
            OT_FAIL("%s: 5 steps after a swap differ from a net that never swapped (%s)", c->name, what == OT_P ? "weights" : what == OT_M ? "m" : what == OT_V ? "v" : "shadow");
        free(wa);
        free(wb);
    }
    ot_run_free(ra);
    ot_run_free(rb);
    free_network(a);
    free_network(b);
    ot_ran("ema: load, swap, twin", c, gpu, before);
}

// resize_network does not touch the shadows
static void ot_ema_resize(int gpu)
{
    const char *layers =
        "[convolutional]\nbatch_normalize=1\nfilters=4\nsize=3\nstride=1\npad=1\nactivation=leaky\n\n[layernorm]\n\n"
        "[convolutional]\nfilters=2\nsize=3\nstride=1\npad=1\nactivation=linear\n";
    network *net = ot_parse_text("batch=2\nheight=8\nwidth=8\nchannels=3\nlearning_rate=0.01\nmomentum=0\ndecay=0.1\nadamw=1\neps=0.01\nema=0.9\n", layers, gpu);
    ot_run_t *r = calloc(1, sizeof *r);
    ot_case c = {"resize", "", 2, 0, {0}, 0};
    float *before, *after;
    size_t n;
    int step, bad0 = ot_bad;
    r->nt = ot_list(net, r->t);
    ot_run_alloc(r);
    ot_fill_params(net, r->t, r->nt, 4, gpu);
    ema_reset(net);
    for (step = 1; step <= 2; ++step) ot_net_step(net, r, &c, step, gpu);
    before = ot_snapshot(net, r, -1, gpu, &n);
    resize_network(net, 12, 12);
    gpu_index = gpu;
    after = ot_snapshot(net, r, -1, gpu, &n);
    if (memcmp(before, after, n * sizeof(float)) != 0) OT_FAIL("resize_network changed the shadows");
    printf("  resize_network keeps the shadows %s: %s\n", gpu >= 0 ? "GPU" : "CPU", ot_bad == bad0 ? "ok" : "FAIL");
    free(before);
    free(after);
    ot_run_free(r);
    free_network(net);
}

static void ot_ema(int gpu)
{
    int i;
    for (i = 0; i < OT_NCASES; ++i) {
        ot_hp h = ot_hp_of(ot_mode_for(&ot_cases[i], OT_ADAMW));
        int before = ot_bad;
        h.ema = 0.9f;
        free(ot_run(&ot_cases[i], &h, gpu, OT_STEPS, 0));
        ot_ran(h.mode == OT_SGD ? "ema 0.9, sgd" : "ema 0.9, adamw", &ot_cases[i], gpu, before);
        ot_ema_extra(&ot_cases[i], gpu);
    }
    ot_ema_resize(gpu);
}

// ema_swap with ema=0 aborts. Before any CUDA call: the child is forked from a
// process that has not touched the GPU.
static void ot_swap_refused(void)
{
    static char buf[65536];
    int fd[2], status = 0, ok;
    size_t len = 0;
    ssize_t got;
    pid_t pid;
    ot_sec = "ema";
    if (pipe(fd) != 0) {
        OT_FAIL("ema_swap with ema=0: pipe failed");
        return;
    }
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if (pid < 0) {
        OT_FAIL("ema_swap with ema=0: fork failed");
        return;
    }
    if (pid == 0) {
        struct rlimit rl = {0, 0};
        network *net;
        setrlimit(RLIMIT_CORE, &rl);
        close(fd[0]);
        dup2(fd[1], 2);
        close(fd[1]);
        net = ot_parse_text("batch=1\ninputs=4\nlearning_rate=0.1\nmomentum=0\ndecay=0\n", "[connected]\noutput=2\nactivation=linear\n", -1);
        ema_swap(net);
        _exit(0);
    }
    close(fd[1]);
    while (len < sizeof buf - 1 && (got = read(fd[0], buf + len, sizeof buf - 1 - len)) > 0) len += (size_t)got;
    while (read(fd[0], buf + len, 1) > 0) {}
    close(fd[0]);
    buf[len] = 0;
    waitpid(pid, &status, 0);
    ok = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && strstr(buf, "ema is 0") != 0;
    if (!ok) OT_FAIL("ema_swap with ema=0 did not abort with 'ema is 0'");
    printf("  ema_swap with ema=0 aborts: %s\n", ok ? "ok" : "FAIL");
}

// ------------------------------------------------------------ file
static void ot_pointers_equal(const ot_case *c, int li, const layer_tensor *lt, const ot_t *t, int gpu)
{
    int ok = lt->n == t->n && !strcmp(lt->name, t->name) && lt->p == t->p && lt->g == t->g;
#ifdef GPU
    if (gpu >= 0) ok = ok && lt->p_gpu == t->pg && lt->g_gpu == t->gg;
#endif
    (void)gpu;
    if (!ok) OT_FAIL("%s layer %d: layer_tensors gives %s (n %zu) where the list has %s (n %zu), or other pointers", c->name, li, lt->name, lt->n, t->name, t->n);
}

static void ot_file_case(const ot_case *c, int gpu)
{
    network *net = ot_parse(c->cfg, "", gpu);
    ot_t own[OT_MAX], all[OT_MAX];
    int i, k, nall, before = ot_bad;
    size_t off = 0, total = 0;
    long size;
    FILE *f;
    unsigned char *bytes;
    int hdr[3];
    size_t seen;

    for (i = 0; i < net->n; ++i) {
        layer_tensor lt[LAYER_TENSOR_MAX];
        int n_own = ot_layer_list(&net->layers[i], own), n_lib = layer_tensors(&net->layers[i], lt, LAYER_TENSOR_MAX);
        if (n_own != n_lib) {
            OT_FAIL("%s layer %d: layer_tensors lists %d tensors, the test %d", c->name, i, n_lib, n_own);
            continue;
        }
        for (k = 0; k < n_own; ++k) ot_pointers_equal(c, i, &lt[k], &own[k], gpu);
    }

    // save_weights: the header, then exactly those tensors
    nall = ot_list(net, all);
    ot_fill_params(net, all, nall, 5, gpu);
    *net->seen = 123456;
    gpu_index = gpu;
    save_weights(net, OT_WTMP);
    gpu_index = gpu;
    f = fopen(OT_WTMP, "rb");
    if (!f) {
        OT_FAIL("%s: save_weights wrote no file", c->name);
        free_network(net);
        return;
    }
    fseek(f, 0, SEEK_END);
    size = ftell(f);
    rewind(f);
    bytes = malloc((size_t)size + 1);
    if (fread(bytes, 1, (size_t)size, f) != (size_t)size) size = -1;
    fclose(f);
    remove(OT_WTMP);
    for (k = 0; k < nall; ++k) total += all[k].n;
    if (size < 0 || (size_t)size != OT_HDR + total * sizeof(float)) {
        OT_FAIL("%s: the weights file has %ld bytes, expected %zu", c->name, size, OT_HDR + total * sizeof(float));
    } else {
        memcpy(hdr, bytes, sizeof hdr);
        memcpy(&seen, bytes + sizeof hdr, sizeof seen);
        if (hdr[0] != 0 || hdr[1] != 2 || hdr[2] != 0 || seen != 123456) OT_FAIL("%s: bad header %d %d %d seen %zu", c->name, hdr[0], hdr[1], hdr[2], seen);
        for (k = 0; k < nall; ++k) {
            float *x = malloc(all[k].n * sizeof(float));
            ot_get(&all[k], OT_P, gpu, x);
            if (memcmp(x, bytes + OT_HDR + off * sizeof(float), all[k].n * sizeof(float)) != 0)
                OT_FAIL("%s: tensor %d (layer %d %s) is not at its place in the file", c->name, k, all[k].layer, all[k].name);
            off += all[k].n;
            free(x);
        }
    }
    free(bytes);
    free_network(net);
    ot_ran("layer_tensors and file", c, gpu, before);
}

// The file of a net with [convolutional], [batchnorm], [connected], written by
// hand as the floats 1, 2, 3, ...: the [batchnorm] section is biases, scales,
// rolling mean, rolling variance.
static void ot_hand_file(int gpu)
{
    const char *layers =
        "[convolutional]\nfilters=2\nsize=1\nstride=1\nactivation=linear\n\n[batchnorm]\n\n[connected]\noutput=3\nactivation=linear\n";
    network *net = ot_parse_text("batch=1\nheight=1\nwidth=1\nchannels=3\nlearning_rate=0.1\nmomentum=0\ndecay=0\n", layers, gpu);
    // conv: biases 2, weights 6; batchnorm: 4 x 2; connected: biases 3, weights 6
    const size_t sizes[] = {2, 6, 2, 2, 2, 2, 3, 6};
    const char *names[] = {"conv biases", "conv weights", "batchnorm biases", "batchnorm scales", "batchnorm rolling mean", "batchnorm rolling variance",
                           "connected biases", "connected weights"};
    ot_t t[OT_MAX];
    size_t i, off = 0;
    int k, nt, before = ot_bad;
    float v[64];
    int hdr[3] = {0, 2, 0};
    size_t seen = 77;
    FILE *f = fopen(OT_WTMP, "wb");
    nt = ot_list(net, t);
    if (nt != 8) {
        OT_FAIL("hand file: %d tensors, expected 8", nt);
        free_network(net);
        return;
    }
    for (i = 0; i < 64; ++i) v[i] = (float)(i + 1);
    fwrite(hdr, sizeof hdr, 1, f);
    fwrite(&seen, sizeof seen, 1, f);
    fwrite(v, sizeof(float), 25, f);
    fclose(f);
    gpu_index = gpu;
    load_weights(net, OT_WTMP);
    gpu_index = gpu;
    remove(OT_WTMP);
    if (*net->seen != 77) OT_FAIL("hand file: seen is %zu, expected 77", *net->seen);
    for (k = 0; k < 8; ++k) {
        float *x = malloc(t[k].n * sizeof(float));
        ot_get(&t[k], OT_P, gpu, x);
        for (i = 0; i < t[k].n; ++i) {
            if (x[i] != v[off + i]) {
                OT_FAIL("hand file: %s [%zu] is %g, the file says %g", names[k], i, (double)x[i], (double)v[off + i]);
                break;
            }
        }
        if (t[k].n != sizes[k]) OT_FAIL("hand file: %s has %zu values, expected %zu", names[k], t[k].n, sizes[k]);
        off += t[k].n;
        free(x);
    }
    free_network(net);
    printf("  a hand-written file loads, [batchnorm] biases first %s: %s\n", gpu >= 0 ? "GPU" : "CPU", ot_bad == before ? "ok" : "FAIL");
}

static void ot_file(int gpu)
{
    int i;
    for (i = 0; i < OT_NCASES; ++i) ot_file_case(&ot_cases[i], gpu);
    ot_hand_file(gpu);
}

// ------------------------------------------------------------ schedule
static void ot_rate(const char *what, const char *keys, size_t batch_no, double want)
{
    network *net = ot_parse_text(keys, "[connected]\noutput=2\nactivation=linear\n", -1);
    double got;
    *net->seen = batch_no * (size_t)net->batch * (size_t)net->subdivisions;
    got = get_current_rate(net);
    if (!(fabs(got - want) <= 1e-6 * fabs(want) + 1e-12)) OT_FAIL("%s at batch %zu: rate %.9g, expected %.9g", what, batch_no, got, want);
    free_network(net);
}

static void ot_schedule(void)
{
    static const char *base = "batch=1\ninputs=2\nlearning_rate=0.1\nmomentum=0\ndecay=0\n";
    char keys[512];
    int before = ot_bad, i;
    const size_t cb[] = {0, 50, 99, 100, 600, 1100, 5000};
    const double cw[] = {0, 0.05, 0.099, 0.1, 0.055, 0.01, 0.01};
    const char *cosk = "policy=cosine\nburn_in=100\npower=1\nmax_batches=1100\nmin_lr=0.01\n";
    snprintf(keys, sizeof keys, "%s%s", base, cosk);
    for (i = 0; i < 7; ++i) ot_rate("cosine", keys, cb[i], cw[i]);
    snprintf(keys, sizeof keys, "%s%s", base, "policy=cosine\nburn_in=100\npower=2\nmax_batches=1100\nmin_lr=0.01\n");
    ot_rate("cosine, power 2", keys, 50, 0.025);
    snprintf(keys, sizeof keys, "%s%s", base, "policy=cosine\nburn_in=0\nmax_batches=1000\n");
    ot_rate("cosine, no warm-up, min_lr 0", keys, 500, 0.05);
    ot_rate("cosine, no warm-up, min_lr 0", keys, 1000, 0.0);
    snprintf(keys, sizeof keys, "%s%s", base, "policy=constant\n");
    ot_rate("constant", keys, 3000, 0.1);
    snprintf(keys, sizeof keys, "%s%s", base, "policy=step\nstep=100\nscale=0.5\n");
    ot_rate("step", keys, 250, 0.1 * 0.25);
    snprintf(keys, sizeof keys, "%s%s", base, "policy=steps\nsteps=100,300\nscales=0.5,0.1\n");
    ot_rate("steps", keys, 50, 0.1);
    ot_rate("steps", keys, 150, 0.05);
    ot_rate("steps", keys, 400, 0.005);
    snprintf(keys, sizeof keys, "%s%s", base, "policy=exp\ngamma=0.99\n");
    ot_rate("exp", keys, 10, 0.1 * pow(0.99, 10));
    snprintf(keys, sizeof keys, "%s%s", base, "policy=poly\npower=2\nmax_batches=1000\n");
    ot_rate("poly", keys, 500, 0.025);
    // from batch `step` on: before it the batch count wraps (size_t minus int) and the rate is 0
    snprintf(keys, sizeof keys, "%s%s", base, "policy=sigmoid\ngamma=0.05\nstep=200\n");
    ot_rate("sigmoid", keys, 300, 0.1 / (1 + exp(5.0)));
    printf("  warm-up, cosine, constant, step, steps, exp, poly, sigmoid: %s\n", ot_bad == before ? "ok" : "FAIL");
}

// ------------------------------------------------------------ parse
static void ot_parse_keys(void)
{
    int before = ot_bad;
    network *net = ot_parse_text("batch=1\ninputs=4\nadamw=1\nB1=0.8\nB2=0.99\neps=0.001\ngrad_norm_clip=2.5\nema=0.75\nmin_lr=0.0001\npolicy=cosine\nburn_in=2\nmax_batches=10\nmomentum=0\n",
                                 "[connected]\noutput=2\nactivation=linear\n", -1);
    if (!(net->adamw == 1 && net->adam == 0 && net->B1 == 0.8f && net->B2 == 0.99f && net->eps == 0.001f && net->grad_norm_clip == 2.5f &&
          net->ema == 0.75f && net->min_lr == 0.0001f && net->policy == COSINE))
        OT_FAIL("the new [net] keys are not read");
    if (!net->layers[0].m || !net->layers[0].v || !net->layers[0].bias_m) OT_FAIL("adamw=1 does not allocate the moments of [connected]");
    free_network(net);
    net = ot_parse_text("batch=1\ninputs=4\n", "[connected]\noutput=2\nactivation=linear\n", -1);
    if (!(net->adamw == 0 && net->adam == 0 && net->grad_norm_clip == 0 && net->ema == 0 && net->min_lr == 0 && net->layers[0].m == 0 && net->layers[0].ema == 0))
        OT_FAIL("without the new keys the optimiser is not off");
    free_network(net);
    gpu_index = -1;
    net = parse_network_cfg("cfg/gru.cfg");
    if (!(net->adam == 1 && net->adamw == 0 && net->layers[0].wz->m)) OT_FAIL("cfg/gru.cfg: adam=1 is not honoured");
    free_network(net);
    printf("  new [net] keys, cfg/gru.cfg parses: %s\n", ot_bad == before ? "ok" : "FAIL");
}

// ------------------------------------------------------------ gpu
#ifdef GPU
static void ot_set_shadow(network *net, const ot_t *t, int gpu, const float *in)
{
    float *s = ot_shadow(net, t, gpu);
    if (!s) return;
#ifdef GPU
    if (gpu >= 0) {
        cuda_push_array(s, (float *)in, t->n);
        return;
    }
#endif
    memcpy(s, in, t->n * sizeof(float));
}

// The weights of a CPU net into a GPU net through a file.
static network *ot_twin(const ot_case *c, const char *keys, network *cpu, int gpu)
{
    network *g;
    gpu_index = -1;
    save_weights(cpu, OT_WTMP);
    g = ot_parse(c->cfg, keys, gpu);
    gpu_index = gpu;
    load_weights(g, OT_WTMP);
    gpu_index = gpu;
    remove(OT_WTMP);
    return g;
}

static const char *ot_real_name[] = {"sgd", "adam", "adamw, eps 1e-3", "adamw, eps 1e-3, clip, ema"};

// Five real forward, backward and update steps on opt_main, CPU and GPU from
// the same weights; every saved tensor (and the shadows) must agree.
static void ot_real(int variant, int gpu)
{
    const ot_case *c = &ot_cases[0];
    const char *keys[] = {
        "learning_rate=0.0001\nmomentum=0.9\ndecay=0.0005\n",
        "learning_rate=0.0001\nadam=1\nB1=0.9\nB2=0.999\neps=0.001\ndecay=0.0005\n",
        "learning_rate=0.0001\nadamw=1\nB1=0.9\nB2=0.999\neps=0.001\ndecay=0.05\n",
        "learning_rate=0.0001\nadamw=1\nB1=0.9\nB2=0.999\neps=0.001\ndecay=0.05\nema=0.9\nmomentum=0\n",
    };
    network *cpu = ot_parse(c->cfg, keys[variant], -1), *g;
    ot_run_t *rc = calloc(1, sizeof *rc), *rg = calloc(1, sizeof *rg);
    float *target, *delta;
    size_t nout, nin, k;
    int step, i, before = ot_bad;
    double worst = 0;
    layer *lc, *lg;

    rc->nt = ot_list(cpu, rc->t);
    ot_run_alloc(rc);
    ot_fill_params(cpu, rc->t, rc->nt, 6, -1);
    if (variant == 3) ema_reset(cpu);
    g = ot_twin(c, keys[variant], cpu, gpu);
    rg->nt = ot_list(g, rg->t);
    ot_run_alloc(rg);
    lc = &cpu->layers[cpu->n - 1];
    lg = &g->layers[g->n - 1];
    nin = (size_t)cpu->inputs * cpu->batch;
    nout = (size_t)lc->outputs * lc->batch;
    target = malloc(nout * sizeof(float));
    delta = malloc(nout * sizeof(float));
    h_fill(cpu->input, nin, h_seed("optref real", 1), 1.0f);
    memcpy(g->input, cpu->input, nin * sizeof(float));

    for (step = 1; step <= OT_STEPS; ++step) {
        cpu->train = g->train = 1;
        forward_network(cpu);
        forward_network(g);
        if (step == 1) {
            // a target within 0.3 of the first output keeps every delta inside [-1, 1]
            h_fill(target, nout, h_seed("optref real", 2), 0.3f);
            for (k = 0; k < nout; ++k) target[k] += lc->output[k];
        }
        for (k = 0; k < nout; ++k) {
            delta[k] = target[k] - lc->output[k];
            if (fabs(delta[k]) > 0.95) {
                OT_FAIL("real steps %s step %d: the delta %.3f leaves [-1, 1]", ot_real_name[variant], step, (double)delta[k]);
                break;
            }
        }
        memcpy(lc->delta, delta, nout * sizeof(float));
        memcpy(lg->delta, delta, nout * sizeof(float));
        cuda_push_array(lg->delta_gpu, delta, nout);
        backward_network(cpu);
        backward_network(g);
        if (variant == 3 && step == 1) {
            // a clip that bites: half the norm of the first gradient
            float cl = (float)(0.5 * grad_norm_network(cpu));
            cpu->grad_norm_clip = g->grad_norm_clip = cl;
        }
        update_network(cpu);
        update_network(g);
    }
    for (i = 0; i < rc->nt; ++i) {
        float *a = malloc(rc->t[i].n * sizeof(float)), *b = malloc(rc->t[i].n * sizeof(float));
        int what;
        for (what = 0; what < 2; ++what) {
            double e;
            if (what == 1 && variant != 3) break;
            if (what == 0) {
                memcpy(a, rc->t[i].p, rc->t[i].n * sizeof(float));
                ot_get(&rg->t[i], OT_P, gpu, b);
            } else {
                ot_get_shadow(cpu, &rc->t[i], -1, a);
                ot_get_shadow(g, &rg->t[i], gpu, b);
            }
            e = h_rel(b, a, rc->t[i].n);
            if (e > worst) worst = e;
            if (!(e <= 1e-4))
                OT_FAIL("real steps %s: layer %d %s%s differs between CPU and GPU, relative error %.3e (max|cpu| %.3e, %zu values)", ot_real_name[variant],
                        rc->t[i].layer, rc->t[i].name, what ? " (shadow)" : "", e, h_maxabs(a, rc->t[i].n), rc->t[i].n);
        }
        free(a);
        free(b);
    }
    printf("  CPU against GPU, 5 real steps, %s: worst relative error %.2e: %s\n", ot_real_name[variant], worst, ot_bad == before ? "ok" : "FAIL");
    free(target);
    free(delta);
    ot_run_free(rc);
    ot_run_free(rg);
    free_network(cpu);
    free_network(g);
}

// ------------------------------------------------------------ sum of squares
// sumsq_gpu on tensors far larger than one pass of its 64 blocks (32768 values),
// where each thread must go round its grid-stride loop several times.
static void ot_sumsq(void)
{
    static const int sizes[] = {1000, 32768, 100003, 3000017};
    int k, before = ot_bad;
    for (k = 0; k < 4; ++k) {
        int n = sizes[k];
        float *x = malloc((size_t)n * sizeof(float)), *d;
        double ref = 0, got;
        int i;
        h_fill(x, (size_t)n, h_seed("optref sumsq", (uint32_t)n), 1.0f);
        for (i = 0; i < n; ++i) ref += (double)x[i] * x[i];
        d = cuda_make_array(x, (size_t)n);
        got = sumsq_gpu(d, n);
        cuda_free(d);
        free(x);
        if (!(fabs(got - ref) <= 1e-9 * ref)) OT_FAIL("sumsq_gpu(%d) is %.12g, the sum is %.12g", n, got, ref);
    }
    printf("  sumsq_gpu on 1000 .. 3000017 values: %s\n", ot_bad == before ? "ok" : "FAIL");
}

// ------------------------------------------------------------ sync
// Two nets on one device with different weights, shadows, moments, statistics
// and updates: sync_nets averages the weights, biases, scales and their
// shadows and nothing else.
static void ot_sync_case(const ot_case *c)
{
    char keys[512];
    ot_hp h = ot_hp_of(ot_mode_for(c, OT_ADAMW));
    network *nets[2];
    ot_run_t *r[2];
    float *before[2][OT_MAX][5], *x;
    int i, k, w, before_bad = ot_bad;
    h.ema = 0.9f;
    ot_keys(&h, keys, sizeof keys);
    for (i = 0; i < 2; ++i) {
        nets[i] = ot_parse(c->cfg, keys, 0);
        r[i] = calloc(1, sizeof *r[i]);
        r[i]->nt = ot_list(nets[i], r[i]->t);
        ot_run_alloc(r[i]);
        ot_fill_params(nets[i], r[i]->t, r[i]->nt, 10 + (uint32_t)i, 0);
        ema_reset(nets[i]);
        for (k = 0; k < r[i]->nt; ++k) {
            ot_t *t = &r[i]->t[k];
            float *s = malloc(t->n * sizeof(float));
            h_fill(s, t->n, h_seed("optref sync", 50 * (uint32_t)i + (uint32_t)k), 1.0f);
            ot_set_shadow(nets[i], t, 0, s);
            if (t->g) {
                h_fill(s, t->n, h_seed("optref sync u", 50 * (uint32_t)i + (uint32_t)k), 1.0f);
                ot_set(t, OT_G, 0, s);
                h_fill_around(s, t->n, h_seed("optref sync m", 50 * (uint32_t)i + (uint32_t)k), 0.5f, 0.25f);
                ot_set(t, OT_M, 0, s);
                h_fill_around(s, t->n, h_seed("optref sync v", 50 * (uint32_t)i + (uint32_t)k), 0.5f, 0.25f);
                ot_set(t, OT_V, 0, s);
            }
            free(s);
            for (w = 0; w < 5; ++w) {
                before[i][k][w] = 0;
                if (w == 4) {
                    before[i][k][w] = malloc(t->n * sizeof(float));
                    ot_get_shadow(nets[i], t, 0, before[i][k][w]);
                } else if (ot_host(t, w)) {
                    before[i][k][w] = malloc(t->n * sizeof(float));
                    ot_get(t, w, 0, before[i][k][w]);
                }
            }
        }
    }
    sync_nets(nets, 2, 1);
    x = malloc(65536 * sizeof(float) * 8);
    for (i = 0; i < 2; ++i) {
        for (k = 0; k < r[i]->nt; ++k) {
            const ot_t *t = &r[i]->t[k];
            for (w = 0; w < 5; ++w) {
                size_t q;
                int mean = (w == OT_P && !t->stat) || (w == 4 && !t->stat);
                if (!before[i][k][w]) continue;
                if (w == 4) ot_get_shadow(nets[i], t, 0, x);
                else ot_get(t, w, 0, x);
                for (q = 0; q < t->n; ++q) {
                    double ref = mean ? 0.5 * ((double)before[0][k][w][q] + (double)before[1][k][w][q]) : (double)before[i][k][w][q];
                    int good = mean ? ot_close(x[q], ref, 1e-6, 1.0) : memcmp(&x[q], &before[i][k][w][q], sizeof(float)) == 0;
                    if (!good) {
                        OT_FAIL("%s net %d layer %d %s %s [%zu] is %.9g after sync_nets, expected %.9g", c->name, i, t->layer, t->name,
                                w == 4 ? "shadow" : w == OT_P ? "value" : w == OT_G ? "update" : w == OT_M ? "m" : "v", q, (double)x[q], ref);
                        break;
                    }
                }
            }
        }
    }
    free(x);
    for (i = 0; i < 2; ++i) {
        for (k = 0; k < r[i]->nt; ++k)
            for (w = 0; w < 5; ++w) free(before[i][k][w]);
        ot_run_free(r[i]);
        free_network(nets[i]);
    }
    ot_ran("sync_nets", c, 0, before_bad);
}
#endif

int main(void)
{
    setvbuf(stdout, 0, _IOLBF, 0);   // a crash keeps the lines written so far
    // the fork first: this process has made no CUDA call yet
    printf("ema (refused swap)\n");
    ot_swap_refused();

    ot_sec = "file";
    printf("file\n");
    ot_file(-1);
    ot_sec = "schedule";
    printf("schedule\n");
    ot_schedule();
    ot_sec = "parse";
    printf("parse\n");
    ot_parse_keys();
    ot_sec = "sgd";
    printf("sgd\n");
    ot_mode_cases(OT_SGD, -1);
    ot_sec = "adam";
    printf("adam\n");
    ot_mode_cases(OT_ADAM, -1);
    ot_sec = "adamw";
    printf("adamw\n");
    ot_mode_cases(OT_ADAMW, -1);
    ot_sec = "clip";
    printf("clip\n");
    ot_clip(-1);
    ot_sec = "ema";
    printf("ema\n");
    ot_ema(-1);
#ifdef GPU
    {
    int i;
    ot_sec = "gpu";
    printf("gpu\n");
    ot_file(0);
    ot_mode_cases(OT_SGD, 0);
    ot_mode_cases(OT_ADAM, 0);
    ot_mode_cases(OT_ADAMW, 0);
    ot_clip(0);
    ot_sumsq();
    ot_ema(0);
    for (i = 0; i < 4; ++i) ot_real(i, 0);
    ot_sec = "sync";
    printf("sync\n");
    for (i = 0; i < OT_NCASES; ++i) ot_sync_case(&ot_cases[i]);
    }
#endif
    if (ot_bad) {
        printf("optref: FAIL (%d checks)\n", ot_bad);
        return 1;
    }
    printf("optref: PASS (%d cases, sgd, adam, adamw, clip, ema, schedule%s)\n", OT_NCASES,
#ifdef GPU
           ", gpu, sync"
#else
           ""
#endif
    );
    return 0;
}
