// Gradient check: every GRAD row of tests/harness.h, central differences
// against the analytic backward, on a CPU net in every build.
//
// Sign: darknet stores the NEGATIVE gradient (delta = target - output and
// `weights += lr * weight_updates`), so the analytic dL/dp is -g[p].
//
// Loss: L2 is half the sum of (out - t)^2 in double and the harness sets the
// last delta to t - out; XENT is -sum t ln p and the softmax layer sets its
// own delta (t - p, exact when each softmax group of t sums to 1).
//
// Sampling: a tensor of at most 400 elements is checked whole; a larger one gets
// 48 picks, one per equal stratum of the tensor, so they span all of it.
//
// Pass rule, per tensor:
//   err = |a - n| / max(|a|, |n|, 1e-3 max|a|)
// An element is live when max(|a|, |n|) >= 1e-3 max|a|; dead elements (both
// gradients about zero) are not counted, because counting them as passes lets a
// backward that loses most of a sparse gradient (a maxpool input) pass. The
// tensor passes when 90% of its live elements have err < 2e-2. The 90% absorbs
// the leaky-relu kinks that a step of eps crosses; 2e-2 sits below the 9%
// error that a 1.1 scale causes (0.1 / 1.1) and far above the float noise
// (about 1e-5). A tensor with max|a| < 1e-8, with fewer than min(n, 16) checked
// elements, or with fewer than min(count, 4) live ones, fails.
//
// The nets are filled (tests/harness.h) so that no leaky-relu pre-activation
// lies within 20 eps of its kink; this program checks that premise on every row
// and fails when a new row breaks it.
//
// Negative control: for each of five wrong backwards and for each layer in turn,
// a test-only wrapper around that layer's backward changes the increment it
// made to net.delta, to earlier layers' deltas and to its own *_updates:
// x1.1, x-1, x0, lose the second half of every buffer, lose every fifth
// element. Every such run must fail at least one tensor; otherwise the check
// cannot see that kind of wrong backward and the program exits non-zero. One
// layer at a time, because two flipped signs would cancel. The last two are the
// partial omissions (a skipped image, a skipped window) that a scale cannot show.
#include "harness.h"

#define GC_SAMPLE 48    // picks from a tensor larger than H_FULL (harness.h)
#define GC_MAXT 32
#define GC_MAXL 16
#define GC_ERR 2e-2
#define GC_FRAC 0.9
// An element is live when the analytic or the numeric gradient is at least
// this fraction of the tensor's largest analytic gradient; only live elements
// count towards the pass fraction. Dead elements (both gradients about zero)
// say nothing, and counting them as passes would let a backward that loses
// most of a sparse gradient (a maxpool input) pass.
#define GC_LIVE 1e-3

typedef struct {
    char name[48];
    float *p;
    float *g;
    size_t n, count;
    float eps;
    double num[H_FULL];
    double ana[H_FULL];
    double max_a;
} gc_tensor;

// ---------------------------------------------------------------- hook
// What the negative-control hook does to the increment a backward made.
//   GC_SCALE       multiply it by gc_factor (a uniformly wrong gradient)
//   GC_DROP_HALF   lose the second half of every buffer (a gradient that skips
//                  the last filters, or the last images of the batch)
//   GC_DROP_FIFTH  lose every fifth element (a gradient that skips some windows)
enum { GC_SCALE, GC_DROP_HALF, GC_DROP_FIFTH };
static void (*gc_orig[GC_MAXL])(layer, network);
static float gc_factor;
static int gc_mode;

typedef struct {
    float *p;
    size_t n;
    float *before;
} gc_buf;

static void gc_add(gc_buf *b, int *nb, float *p, size_t n)
{
    if (!p || !n) return;
    b[*nb].p = p;
    b[*nb].n = n;
    b[*nb].before = malloc(n * sizeof(float));
    memcpy(b[*nb].before, p, n * sizeof(float));
    ++*nb;
}

// Calls the layer's own backward, then scales what it added by gc_factor.
static void gc_hook(layer l, network net)
{
    int i = net.index, j, k, nb = 0;
    gc_buf b[GC_MAXL + 8 * H_MAXT];
    h_tensor t[H_MAXT];
    size_t q;
    if (i == 0) gc_add(b, &nb, net.delta, (size_t)net.inputs * net.batch);
    for (j = 0; j < i; ++j) gc_add(b, &nb, net.layers[j].delta, (size_t)net.layers[j].outputs * net.batch);
    k = h_tensors(&l, t);
    for (j = 0; j < k; ++j) gc_add(b, &nb, t[j].g, t[j].n);
    gc_orig[i](l, net);
    for (j = 0; j < nb; ++j) {
        for (q = 0; q < b[j].n; ++q) {
            float f = gc_factor;
            if (gc_mode == GC_DROP_HALF) f = q >= b[j].n / 2 ? 0.0f : 1.0f;
            else if (gc_mode == GC_DROP_FIFTH) f = q % 5 == 0 ? 0.0f : 1.0f;
            b[j].p[q] = b[j].before[q] + f * (b[j].p[q] - b[j].before[q]);
        }
        free(b[j].before);
    }
}

// ---------------------------------------------------------------- net
typedef struct {
    const h_row *row;
    network *net;
    float *target;
    gc_tensor t[GC_MAXT];
    int nt;
} gc_case;

static void gc_add_tensor(gc_case *c, const char *name, float *p, float *g, size_t n)
{
    gc_tensor *t;
    if (c->nt >= GC_MAXT) {
        fprintf(stderr, "gradcheck: row %s has more than %d tensors (raise GC_MAXT)\n", c->row->name, GC_MAXT);
        exit(2);
    }
    t = &c->t[c->nt++];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->p = p;
    t->g = g;
    t->n = n;
    t->count = h_spread_count(n, GC_SAMPLE);
    t->eps = h_eps(c->row);
}

static void gc_open(gc_case *c, const h_row *r)
{
    int i, k;
    network *net = h_load(r, -1);
    if (net->n > GC_MAXL) {
        fprintf(stderr, "gradcheck: row %s has %d layers, the limit is %d (raise GC_MAXL)\n", r->name, net->n, GC_MAXL);
        exit(2);
    }
    memset(c, 0, sizeof *c);
    c->row = r;
    c->net = net;
    net->train = 1;
    net->delta = calloc((size_t)net->inputs * net->batch, sizeof(float));
    h_set_input(net, r);
    h_set_truth(net, r);
    if (r->loss == H_L2) c->target = h_make_target(r, 0);
    for (i = 0; i < net->n; ++i) {
        h_tensor t[H_MAXT];
        int nt = h_tensors(&net->layers[i], t);
        for (k = 0; k < nt; ++k) {
            char name[48];
            if (!t[k].g) continue;
            snprintf(name, sizeof name, "layer %d %s", i, t[k].name);
            gc_add_tensor(c, name, t[k].p, t[k].g, t[k].n);
        }
    }
    gc_add_tensor(c, "input", net->input, net->delta, (size_t)net->inputs * net->batch);
    c->t[c->nt - 1].eps = h_eps_in(r);
}

static void gc_close(gc_case *c)
{
    free(c->net->delta);
    c->net->delta = 0;
    free_network(c->net);
    free(c->target);
}

static double gc_loss(gc_case *c)
{
    forward_network(c->net);
    return h_loss_value(c->net, c->row, c->target);
}

// Central differences, once per tensor; the realised step is used, not eps.
static void gc_numeric(gc_case *c)
{
    int i;
    size_t k;
    for (i = 0; i < c->nt; ++i) {
        gc_tensor *t = &c->t[i];
        float eps = t->eps;
        for (k = 0; k < t->count; ++k) {
            size_t e = h_spread_idx(t->n, t->count, k);
            float x = t->p[e], xp = x + eps, xm = x - eps;
            double lp, lm;
            t->p[e] = xp;
            lp = gc_loss(c);
            t->p[e] = xm;
            lm = gc_loss(c);
            t->p[e] = x;
            t->num[k] = (lp - lm) / ((double)xp - (double)xm);
        }
    }
}

// One forward and one backward, optionally through the hook on layer `hook`.
static void gc_analytic(gc_case *c, int hook, int mode, float factor)
{
    network *net = c->net;
    int i;
    size_t k;
    forward_network(net);
    for (i = 0; i < c->nt; ++i) memset(c->t[i].g, 0, c->t[i].n * sizeof(float));
    if (c->row->loss == H_L2) {
        layer *l = h_last(net);
        for (k = 0; k < (size_t)l->outputs * l->batch; ++k) l->delta[k] = c->target[k] - l->output[k];
    }
    if (hook >= 0) {
        gc_orig[hook] = net->layers[hook].backward;
        gc_factor = factor;
        gc_mode = mode;
        net->layers[hook].backward = gc_hook;
    }
    backward_network(net);
    if (hook >= 0) net->layers[hook].backward = gc_orig[hook];
    for (i = 0; i < c->nt; ++i) {
        gc_tensor *t = &c->t[i];
        t->max_a = h_maxabs(t->g, t->n);
        for (k = 0; k < t->count; ++k) t->ana[k] = -(double)t->g[h_spread_idx(t->n, t->count, k)];
    }
}

typedef struct {
    double max_err, frac;
    size_t live;
    int ok;
} gc_result;

static gc_result gc_judge(const gc_tensor *t)
{
    gc_result r;
    size_t k, pass = 0, want = t->n < 16 ? t->n : 16, want_live = t->count < 4 ? t->count : 4;
    r.max_err = 0;
    r.live = 0;
    for (k = 0; k < t->count; ++k) {
        double a = t->ana[k], n = t->num[k];
        double aa = a < 0 ? -a : a, an = n < 0 ? -n : n;
        double den = aa > an ? aa : an, err;
        int live = den >= GC_LIVE * t->max_a;
        if (den < GC_LIVE * t->max_a) den = GC_LIVE * t->max_a;
        if (den < 1e-30) den = 1e-30;
        if (!h_finited(a) || !h_finited(n)) { err = 1e30; live = 1; }
        else err = (a - n < 0 ? n - a : a - n) / den;
        if (err > r.max_err) r.max_err = err;
        if (live) {
            ++r.live;
            if (err < GC_ERR) ++pass;
        }
    }
    r.frac = r.live ? (double)pass / (double)r.live : 0;
    r.ok = t->max_a >= 1e-8 && t->count >= want && r.live >= want_live && r.frac >= GC_FRAC;
    return r;
}

// Smallest |pre-activation| of every leaky layer; leaky(z) = z or 0.1 z, so
// z = out or 10 out. Returns 0 (and says so) when one is under 20 eps.
static int gc_margin(gc_case *c)
{
    network *net = c->net;
    double need = 20.0 * (h_eps(c->row) > h_eps_in(c->row) ? h_eps(c->row) : h_eps_in(c->row));
    int i, ok = 1;
    forward_network(net);
    for (i = 0; i < net->n; ++i) {
        layer *l = &net->layers[i];
        size_t n = (size_t)l->outputs * l->batch, k;
        double m = 1e30;
        if (l->activation != LEAKY) continue;
        if (l->type != CONVOLUTIONAL && l->type != CONNECTED && l->type != SHORTCUT) continue;
        for (k = 0; k < n; ++k) {
            double z = l->output[k] > 0 ? l->output[k] : -10.0 * (double)l->output[k];
            if (z < m) m = z;
        }
        printf("  layer %d leaky: smallest |pre-activation| %.3g (need %.3g)\n", i, m, need);
        if (m < need) {
            printf("  FAIL layer %d: a pre-activation is within %.3g of the leaky kink; finite differences would be unreliable\n", i, need);
            ok = 0;
        }
    }
    return ok;
}

static const char *gc_layer_name(network *net, int i)
{
    switch (net->layers[i].type) {
        case CONVOLUTIONAL: return "convolutional";
        case CONNECTED: return "connected";
        case MAXPOOL: return "maxpool";
        case AVGPOOL: return "avgpool";
        case ROUTE: return "route";
        case SHORTCUT: return "shortcut";
        case UPSAMPLE: return "upsample";
        case SOFTMAX: return "softmax";
        default: return "other";
    }
}

static int gc_row(const h_row *r)
{
    static const struct { const char *name; int mode; float factor; } ctl[] = {
        {"x1.1", GC_SCALE, 1.1f},
        {"x-1", GC_SCALE, -1.0f},
        {"x0", GC_SCALE, 0.0f},
        {"drop 2nd half", GC_DROP_HALF, 1.0f},
        {"drop every 5th", GC_DROP_FIFTH, 1.0f},
    };
#define GC_NCTL ((int)(sizeof ctl / sizeof ctl[0]))
    gc_case c;
    int i, f, l, ok = 1;
    gc_open(&c, r);
    printf("row %s (eps %g)\n", r->name, h_eps(r));
    ok = gc_margin(&c);
    gc_numeric(&c);
    gc_analytic(&c, -1, GC_SCALE, 1.0f);
    for (i = 0; i < c.nt; ++i) {
        gc_result res = gc_judge(&c.t[i]);
        printf("  %-26s n=%-7zu checked=%-3zu live=%-3zu max_err=%.2e pass=%.2f max|a|=%.2e %s\n", c.t[i].name, c.t[i].n,
               c.t[i].count, res.live, res.max_err, res.frac, c.t[i].max_a, res.ok ? "ok" : "FAIL");
        if (!res.ok) {
            size_t k;
            ok = 0;
            for (k = 0; k < c.t[i].count; ++k) {
                double a = c.t[i].ana[k], n = c.t[i].num[k];
                double d = (a - n < 0 ? n - a : a - n), m = (a < 0 ? -a : a);
                if (d > GC_ERR * (m > 1e-3 * c.t[i].max_a ? m : 1e-3 * c.t[i].max_a))
                    printf("      element %zu: analytic %.6g numeric %.6g\n", h_spread_idx(c.t[i].n, c.t[i].count, k), a, n);
            }
        }
    }
    for (f = 0; f < GC_NCTL; ++f) {
        int detected = 0;
        for (l = 0; l < c.net->n; ++l) {
            int failing = 0;
            gc_analytic(&c, l, ctl[f].mode, ctl[f].factor);
            for (i = 0; i < c.nt; ++i) failing += !gc_judge(&c.t[i]).ok;
            if (failing) ++detected;
            else {
                printf("  NEGATIVE CONTROL %s on layer %d (%s): every tensor still passes\n", ctl[f].name, l, gc_layer_name(c.net, l));
                ok = 0;
            }
        }
        printf("  negative control %-15s: %d of %d layers detected\n", ctl[f].name, detected, c.net->n);
    }
    printf("  %s\n", ok ? "row ok" : "ROW FAILED");
    gc_close(&c);
    return ok;
}

int main(void)
{
    int r, rows = 0, bad = 0;
    for (r = 0; r < H_NROWS; ++r) {
        if (!(h_rows[r].flags & H_GRAD)) continue;
        ++rows;
        if (!gc_row(&h_rows[r])) ++bad;
    }
    if (bad) {
        printf("gradcheck: FAIL (%d of %d rows)\n", bad, rows);
        return 1;
    }
    printf("gradcheck: PASS (%d rows)\n", rows);
    return 0;
}
