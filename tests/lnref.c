// [layernorm] against an oracle of its own: naive loops in double precision,
// nothing shared with src/. gradcheck proves that its backward matches its
// forward, and golden that the forward did not move; neither proves the forward
// right, the weights file order, or the update.
//
// Per position (b, h, w), over the channels k:
//   y_k = (x_k - mean) / sqrt(var + eps) * gamma_k + beta_k, var = 1/c sum (x - mean)^2
//   rms: y_k = x_k / sqrt(1/c sum x^2 + eps) * gamma_k
//
// Checks:
//   1. a net without image input is refused (forked child);
//   2. forward against the loops; backward against central differences of the
//      loops (five-point), for the input delta, scales and biases: pass rule
//      max|layer - oracle| <= 1e-5 max|oracle| per array (an oracle that is
//      exactly zero, c = 1, needs <= 1e-12);
//      backward adds into net->delta and into the update buffers, leaves
//      l->delta alone, gives updates when net->delta is NULL; rms ignores beta;
//   3. weights file: header, beta, gamma; a hand-written file loads; a net
//      resized to w = 12, 20, 7 equals a fresh net bit for bit;
//   4. one update (SGD, learning_rate_scale, no decay; rms keeps beta); in a
//      GPU build also on the GPU, with adam, and sync_nets over two nets.
// A GPU build repeats 2 and 3 (resize) on the GPU.
#include "harness.h"
#include "layernorm_layer.h"

#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <malloc/malloc.h>
#define LN_USABLE(p) malloc_size(p)
#else
#include <malloc.h>
#define LN_USABLE(p) malloc_usable_size(p)
#endif

#define LN_TMP "obj/lnref.tmp.cfg"
#define LN_WTMP "obj/lnref.weights.tmp"
#define LN_TOL 1e-5
#define LN_ZERO 1e-12

typedef struct {
    const char *name;
    int b, c, h, w;
    float eps;   // 0: the key is left out (default 1e-5)
    float amp;   // amplitude of the input
    float offset;  // added to every input: a mean far above the spread
} ln_case;

static const ln_case ln_cases[] = {
    {"(2,5,3,4) eps 0.5",          2, 5, 3, 4,  0.5f, 1.0f,  0},
    {"(2,16,1,12)",                2, 16, 1, 12, 0,   1.0f,  0},
    {"(3,4,2,3) amplitude 1e-3",   3, 4, 2, 3,  0,    1e-3f, 0},
    {"(2,1,2,2)",                  2, 1, 2, 2,  0,    1.0f,  0},
    {"(2,16,1,12) offset 1000",    2, 16, 1, 12, 0,   1e-2f, 1000.0f},
};
#define LN_NCASES ((int)(sizeof ln_cases / sizeof ln_cases[0]))

// ------------------------------------------------------------ cfg
static void ln_write(const char *net_keys, int b, int c, int h, int w, const char *layers)
{
    FILE *f = fopen(LN_TMP, "w");
    if (!f) {
        printf("  cannot write %s\n", LN_TMP);
        exit(2);
    }
    fprintf(f,
            "[net]\nbatch=%d\nheight=%d\nwidth=%d\nchannels=%d\nlearning_rate=0.1\nmomentum=0.9\n"
            "decay=0.2\npolicy=constant\nmax_batches=100\n%s\n%s",
            b, h, w, c, net_keys, layers);
    fclose(f);
}

static network *ln_parse(const char *net_keys, int b, int c, int h, int w, const char *layers, int gpu)
{
    network *net;
    ln_write(net_keys, b, c, h, w, layers);
#ifdef GPU
    if (gpu >= 0) cuda_set_device(gpu);
#endif
    gpu_index = gpu;
    net = parse_network_cfg(LN_TMP);
    gpu_index = gpu;
    *net->seen = 0;
    remove(LN_TMP);
    return net;
}

static void ln_section(char *out, size_t cap, float eps, int rms)
{
    char e[64] = "";
    if (eps > 0) snprintf(e, sizeof e, "eps=%.9g\n", (double)eps);
    snprintf(out, cap, "[layernorm]\n%s%s", e, rms ? "rms=1\n" : "");
}

// ------------------------------------------------------------ oracle
typedef struct {
    int b, c, h, w, rms;
    double eps;
    double *x, *g, *beta, *d;   // input, gamma, beta, incoming delta
} ln_ref;

#define LN_AT(r, i, k, y, x) ((((size_t)(i) * (r)->c + (k)) * (r)->h + (y)) * (r)->w + (x))

// The channel vector of position (i, y, x), normalised, into out[0 .. c-1].
static void ln_position(const ln_ref *r, int i, int y, int x, double *out)
{
    double mean = 0, var = 0;
    int k;
    if (!r->rms) {
        for (k = 0; k < r->c; ++k) mean += r->x[LN_AT(r, i, k, y, x)];
        mean /= r->c;
    }
    for (k = 0; k < r->c; ++k) var += (r->x[LN_AT(r, i, k, y, x)] - mean) * (r->x[LN_AT(r, i, k, y, x)] - mean);
    var /= r->c;
    for (k = 0; k < r->c; ++k) {
        out[k] = (r->x[LN_AT(r, i, k, y, x)] - mean) / sqrt(var + r->eps) * r->g[k];
        if (!r->rms) out[k] += r->beta[k];
    }
}

static void ln_forward_ref(const ln_ref *r, double *out)
{
    double *v = malloc(r->c * sizeof(double));
    int i, k, y, x;
    for (i = 0; i < r->b; ++i) {
        for (y = 0; y < r->h; ++y) {
            for (x = 0; x < r->w; ++x) {
                ln_position(r, i, y, x, v);
                for (k = 0; k < r->c; ++k) out[LN_AT(r, i, k, y, x)] = v[k];
            }
        }
    }
    free(v);
}

// sum of d * y over one position: the only terms an input element there moves.
static double ln_loss_position(const ln_ref *r, int i, int y, int x)
{
    double *v = malloc(r->c * sizeof(double)), s = 0;
    int k;
    ln_position(r, i, y, x, v);
    for (k = 0; k < r->c; ++k) s += r->d[LN_AT(r, i, k, y, x)] * v[k];
    free(v);
    return s;
}

// sum of d * y over channel k, everywhere: the only terms gamma_k and beta_k move.
static double ln_loss_channel(const ln_ref *r, int k)
{
    double *v = malloc(r->c * sizeof(double)), s = 0;
    int i, y, x;
    for (i = 0; i < r->b; ++i) {
        for (y = 0; y < r->h; ++y) {
            for (x = 0; x < r->w; ++x) {
                ln_position(r, i, y, x, v);
                s += r->d[LN_AT(r, i, k, y, x)] * v[k];
            }
        }
    }
    free(v);
    return s;
}

// Five-point central difference of one parameter or input element.
#define LN_DIFF(out, var, loss)                                  \
    do {                                                         \
        double v0 = (var), h = 1e-5, f1, f2, f3, f4;             \
        (var) = v0 + h;     f1 = (loss);                         \
        (var) = v0 - h;     f2 = (loss);                         \
        (var) = v0 + 2 * h; f3 = (loss);                         \
        (var) = v0 - 2 * h; f4 = (loss);                         \
        (var) = v0;                                              \
        (out) = (8 * (f1 - f2) - (f3 - f4)) / (12 * h);          \
    } while (0)

// d(sum d*y) / d(x, gamma, beta)
static void ln_backward_ref(ln_ref *r, double *dx, double *dg, double *db)
{
    int i, k, y, x;
    for (i = 0; i < r->b; ++i) {
        for (k = 0; k < r->c; ++k) {
            for (y = 0; y < r->h; ++y) {
                for (x = 0; x < r->w; ++x) {
                    size_t at = LN_AT(r, i, k, y, x);
                    LN_DIFF(dx[at], r->x[at], ln_loss_position(r, i, y, x));
                }
            }
        }
    }
    for (k = 0; k < r->c; ++k) {
        LN_DIFF(dg[k], r->g[k], ln_loss_channel(r, k));
        LN_DIFF(db[k], r->beta[k], ln_loss_channel(r, k));
    }
}

// max|got - ref| <= 1e-5 max|ref|, every value finite.
static int ln_match(const char *what, const char *name, const float *got, const double *ref, size_t n)
{
    double d = 0, m = 0;
    size_t i;
    for (i = 0; i < n; ++i) {
        double e = h_finite(got[i]) && h_finited(ref[i]) ? fabs((double)got[i] - ref[i]) : 1e30;
        if (e > d) d = e;
        if (fabs(ref[i]) > m) m = fabs(ref[i]);
    }
    if (!(d <= LN_TOL * m + LN_ZERO)) {
        printf("  FAIL %s %s: max|layer - oracle| %.3e, max|oracle| %.3e\n", name, what, d, m);
        return 0;
    }
    return 1;
}

static int ln_same_bits(const char *what, const char *name, const float *a, const float *b, size_t n)
{
    if (memcmp(a, b, n * sizeof(float)) == 0) return 1;
    printf("  FAIL %s %s\n", name, what);
    return 0;
}

// ------------------------------------------------------------ forward and backward
// One forward and backward of a one-layer net with the update buffers and
// net->delta starting at `ud` and `nd` (nd NULL: net->delta is NULL). Host
// copies of everything come back.
typedef struct {
    float *out, *nd, *su, *bu, *ld;
} ln_run;

static ln_run ln_do(network *net, int gpu, const float *din, const float *nd, const float *su0, const float *bu0, int backward)
{
    layer *l = &net->layers[0];
    size_t n = (size_t)l->outputs * l->batch, c = (size_t)l->c;
    ln_run r = {0};
    r.out = malloc(n * sizeof(float));
    r.nd = malloc(n * sizeof(float));
    r.su = malloc(c * sizeof(float));
    r.bu = malloc(c * sizeof(float));
    r.ld = malloc(n * sizeof(float));
    net->train = 1;
    memcpy(l->scale_updates, su0, c * sizeof(float));
    memcpy(l->bias_updates, bu0, c * sizeof(float));
#ifdef GPU
    if (gpu >= 0) {
        push_layernorm_layer(*l);
        forward_network(net);
        cuda_pull_array(l->output_gpu, r.out, n);
        if (backward) {
            cuda_push_array(l->delta_gpu, (float *)din, n);
            net->delta_gpu = nd ? cuda_make_array((float *)nd, n) : 0;
            backward_network(net);
            if (net->delta_gpu) {
                cuda_pull_array(net->delta_gpu, r.nd, n);
                cuda_free(net->delta_gpu);
                net->delta_gpu = 0;
            }
            cuda_pull_array(l->delta_gpu, r.ld, n);
            pull_layernorm_layer(*l);
            memcpy(r.su, l->scale_updates, c * sizeof(float));
            memcpy(r.bu, l->bias_updates, c * sizeof(float));
        }
        return r;
    }
#endif
    forward_network(net);
    memcpy(r.out, l->output, n * sizeof(float));
    if (backward) {
        memcpy(l->delta, din, n * sizeof(float));
        if (nd) {
            memcpy(r.nd, nd, n * sizeof(float));
            net->delta = r.nd;
        } else {
            net->delta = 0;
        }
        backward_network(net);
        net->delta = 0;
        memcpy(r.ld, l->delta, n * sizeof(float));
        memcpy(r.su, l->scale_updates, c * sizeof(float));
        memcpy(r.bu, l->bias_updates, c * sizeof(float));
    }
    return r;
}

static void ln_free_run(ln_run *r)
{
    free(r->out);
    free(r->nd);
    free(r->su);
    free(r->bu);
    free(r->ld);
}

static int ln_math_case(const ln_case *k, int rms, int gpu)
{
    char sec[128], name[160];
    network *net;
    layer *l;
    size_t n = (size_t)k->b * k->c * k->h * k->w, c = (size_t)k->c, i;
    float *din = malloc(n * sizeof(float)), *nd = malloc(n * sizeof(float)), *zn = calloc(n, sizeof(float));
    float *su = malloc(c * sizeof(float)), *bu = malloc(c * sizeof(float)), *zc = calloc(c, sizeof(float));
    float *sum = malloc((n > c ? n : c) * sizeof(float)), *beta = malloc(c * sizeof(float));
    double *oref = malloc(n * sizeof(double)), *dx = malloc(n * sizeof(double));
    double *dg = malloc(c * sizeof(double)), *db = malloc(c * sizeof(double));
    ln_ref r;
    ln_run a, p, q;
    uint32_t s = h_seed(k->name, 0x5005 + rms);
    int ok = 1;

    snprintf(name, sizeof name, "%s rms %d%s", k->name, rms, gpu >= 0 ? " GPU" : "");
    ln_section(sec, sizeof sec, k->eps, rms);
    net = ln_parse("", k->b, k->c, k->h, k->w, sec, gpu);
    l = &net->layers[0];
    if (l->type != LAYERNORM || l->rms != rms || l->eps != (k->eps > 0 ? k->eps : 1e-5f) || l->nbiases != k->c ||
        l->outputs != k->c * k->h * k->w || l->inputs != l->outputs || l->out_c != k->c || l->out_h != k->h || l->out_w != k->w) {
        printf("  FAIL %s: the layer did not parse as declared (type %d rms %d eps %g nbiases %d outputs %d)\n", name, l->type, l->rms,
               (double)l->eps, l->nbiases, l->outputs);
        return 0;
    }
    h_fill(net->input, n, s, k->amp);
    for (i = 0; i < n; ++i) net->input[i] += k->offset;
    h_fill_around(l->scales, c, s + 1, 0.75f, 0.25f);
    h_fill_around(l->biases, c, s + 2, 0.5f, 0.25f);
    h_fill(din, n, s + 3, 0.5f);
    h_fill(nd, n, s + 4, 0.3f);
    h_fill(su, c, s + 5, 0.3f);
    h_fill(bu, c, s + 6, 0.3f);

    r.b = k->b;
    r.c = k->c;
    r.h = k->h;
    r.w = k->w;
    r.rms = rms;
    r.eps = l->eps;
    r.x = malloc(n * sizeof(double));
    r.d = malloc(n * sizeof(double));
    r.g = malloc(c * sizeof(double));
    r.beta = malloc(c * sizeof(double));
    for (i = 0; i < n; ++i) {
        r.x[i] = net->input[i];
        r.d[i] = din[i];
    }
    for (i = 0; i < c; ++i) {
        r.g[i] = l->scales[i];
        r.beta[i] = l->biases[i];
    }
    ln_forward_ref(&r, oref);
    ln_backward_ref(&r, dx, dg, db);

    // from zero: the gradients themselves
    a = ln_do(net, gpu, din, zn, zc, zc, 1);
    ok &= ln_match("forward", name, a.out, oref, n);
    ok &= ln_match("input delta", name, a.nd, dx, n);
    ok &= ln_match("scale updates", name, a.su, dg, c);
    if (rms) ok &= ln_same_bits("bias updates were written, rms has no beta", name, a.bu, zc, c);
    else ok &= ln_match("bias updates", name, a.bu, db, c);
    ok &= ln_same_bits("backward changed the layer delta", name, a.ld, din, n);

    // from non-zero buffers: backward adds
    p = ln_do(net, gpu, din, nd, su, bu, 1);
    for (i = 0; i < n; ++i) sum[i] = nd[i] + a.nd[i];
    for (i = 0; i < n; ++i) {
        if (!(fabs((double)p.nd[i] - sum[i]) <= 1e-6 * fmax(1.0, fabs((double)sum[i])))) {
            printf("  FAIL %s: net->delta[%zu] is %.9g after backward, expected %.9g + %.9g (backward must add)\n", name, i,
                   (double)p.nd[i], (double)nd[i], (double)a.nd[i]);
            ok = 0;
            break;
        }
    }
    for (i = 0; i < c; ++i) {
        double ws = (double)su[i] + a.su[i], wb = (double)bu[i] + (rms ? 0.0 : a.bu[i]);
        if (!(fabs(p.su[i] - ws) <= 1e-6 * fmax(1.0, fabs(ws))) || !(fabs(p.bu[i] - wb) <= 1e-6 * fmax(1.0, fabs(wb)))) {
            printf("  FAIL %s: update buffers of channel %zu do not accumulate\n", name, i);
            ok = 0;
            break;
        }
    }
    if (rms) ok &= ln_same_bits("bias updates changed, rms has no beta", name, p.bu, bu, c);

    // without an input delta
    q = ln_do(net, gpu, din, 0, zc, zc, 1);
    ok &= ln_same_bits("scale updates differ when net->delta is NULL", name, q.su, a.su, c);
    ok &= ln_same_bits("bias updates differ when net->delta is NULL", name, q.bu, a.bu, c);
    ln_free_run(&q);

    if (rms) {
        for (i = 0; i < c; ++i) {
            beta[i] = l->biases[i];
            l->biases[i] += 10.0f;
        }
        q = ln_do(net, gpu, din, 0, zc, zc, 0);
        ok &= ln_same_bits("the output depends on beta", name, q.out, a.out, n);
        ln_free_run(&q);
        memcpy(l->biases, beta, c * sizeof(float));
    }
    if (ok) printf("  %-40s forward, backward ok\n", name);

    ln_free_run(&a);
    ln_free_run(&p);
    free(r.x);
    free(r.d);
    free(r.g);
    free(r.beta);
    free(din);
    free(nd);
    free(zn);
    free(su);
    free(bu);
    free(zc);
    free(sum);
    free(beta);
    free(oref);
    free(dx);
    free(dg);
    free(db);
    free_network(net);
    return ok;
}

// ------------------------------------------------------------ refused input
static int ln_vector_input(void)
{
    static char buf[65536];
    int fd[2], status = 0, ok;
    size_t len = 0;
    ssize_t got;
    pid_t pid;
    FILE *f = fopen(LN_TMP, "w");
    if (!f) return 0;
    fputs("[net]\nbatch=1\ninputs=6\nlearning_rate=0.1\nmomentum=0.9\ndecay=0\npolicy=constant\nmax_batches=1\n\n[layernorm]\n", f);
    fclose(f);
    if (pipe(fd) != 0) return 0;
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if (pid < 0) return 0;
    if (pid == 0) {
        struct rlimit rl = {0, 0};
        setrlimit(RLIMIT_CORE, &rl);
        close(fd[0]);
        dup2(fd[1], 2);
        close(fd[1]);
        gpu_index = -1;
        parse_network_cfg(LN_TMP);
        _exit(0);
    }
    close(fd[1]);
    while (len < sizeof buf - 1 && (got = read(fd[0], buf + len, sizeof buf - 1 - len)) > 0) len += (size_t)got;
    close(fd[0]);
    buf[len] = 0;
    waitpid(pid, &status, 0);
    remove(LN_TMP);
    ok = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && strstr(buf, "must output image") != 0;
    printf("  [layernorm] on a vector input is refused: %s\n", ok ? "ok" : "FAIL");
    return ok;
}

// ------------------------------------------------------------ weights file
#define LN_FC 5
#define LN_HDR (3 * sizeof(int) + sizeof(size_t))

// Two layers, so the order between layers is checked too.
static network *ln_file_net(void)
{
    return ln_parse("", 2, LN_FC, 1, 3, "[layernorm]\n\n[layernorm]\nrms=1\n", -1);
}

static void ln_params(float *v, uint32_t salt)
{
    int i;
    // beta0, gamma0, beta1, gamma1: all values different
    for (i = 0; i < 4 * LN_FC; ++i) v[i] = (float)salt + 0.125f * (float)(i + 1);
}

static float *ln_slot(network *net, int s)
{
    layer *l = &net->layers[s / 2];
    return s % 2 ? l->scales : l->biases;
}

static int ln_save_test(void)
{
    network *net = ln_file_net();
    float want[4 * LN_FC], got[4 * LN_FC];
    unsigned char buf[LN_HDR + sizeof want + 16];
    int head[3], s, ok = 1;
    size_t seen, len;
    FILE *f;
    ln_params(want, 1);
    for (s = 0; s < 4; ++s) memcpy(ln_slot(net, s), want + s * LN_FC, LN_FC * sizeof(float));
    *net->seen = 4242;
    gpu_index = -1;
    save_weights(net, LN_WTMP);
    f = fopen(LN_WTMP, "rb");
    len = f ? fread(buf, 1, sizeof buf, f) : 0;
    if (f) fclose(f);
    remove(LN_WTMP);
    if (len != LN_HDR + sizeof want) {
        printf("  FAIL saved file is %zu bytes, expected %zu\n", len, LN_HDR + sizeof want);
        ok = 0;
    } else {
        memcpy(head, buf, sizeof head);
        memcpy(&seen, buf + sizeof head, sizeof seen);
        memcpy(got, buf + LN_HDR, sizeof got);
        if (head[0] != 0 || head[1] != 2 || head[2] != 0 || seen != 4242) {
            printf("  FAIL saved header %d.%d.%d seen %zu\n", head[0], head[1], head[2], seen);
            ok = 0;
        }
        if (memcmp(got, want, sizeof want)) {
            printf("  FAIL saved values are not beta then gamma of each layer (first %g %g, expected %g %g)\n", (double)got[0],
                   (double)got[LN_FC], (double)want[0], (double)want[LN_FC]);
            ok = 0;
        }
    }
    printf("  saved file is header, beta, gamma: %s\n", ok ? "ok" : "FAIL");
    free_network(net);
    return ok;
}

static int ln_load_test(void)
{
    network *net = ln_file_net();
    float want[4 * LN_FC];
    int head[3] = {0, 2, 0}, s, ok = 1;
    size_t seen = 777;
    FILE *f = fopen(LN_WTMP, "wb");
    ln_params(want, 7);
    if (!f) return 0;
    fwrite(head, sizeof(int), 3, f);
    fwrite(&seen, sizeof seen, 1, f);
    fwrite(want, sizeof(float), 4 * LN_FC, f);
    fclose(f);
    gpu_index = -1;
    load_weights(net, LN_WTMP);
    remove(LN_WTMP);
    for (s = 0; s < 4; ++s) ok &= memcmp(ln_slot(net, s), want + s * LN_FC, LN_FC * sizeof(float)) == 0;
    ok &= *net->seen == 777;
    printf("  hand-written file loads into beta and gamma: %s\n", ok ? "ok" : "FAIL");
    free_network(net);
    return ok;
}

// ------------------------------------------------------------ resize
// Forward and backward of a two-layer net; out, input delta and scale updates of
// both layers, appended into v (2n + 2c values).
static void ln_pass(network *net, int gpu, const float *in, const float *din, float *v)
{
    layer *a = &net->layers[0], *z = &net->layers[net->n - 1];
    size_t n = (size_t)z->outputs * z->batch, c = (size_t)z->c;
    memcpy(net->input, in, n * sizeof(float));
    net->train = 1;
    memset(a->scale_updates, 0, c * sizeof(float));
    memset(z->scale_updates, 0, c * sizeof(float));
#ifdef GPU
    if (gpu >= 0) {
        float *zero = calloc(n, sizeof(float));
        push_layernorm_layer(*a);
        push_layernorm_layer(*z);
        forward_network(net);
        cuda_pull_array(z->output_gpu, v, n);
        cuda_push_array(z->delta_gpu, (float *)din, n);
        net->delta_gpu = cuda_make_array(zero, n);
        backward_network(net);
        cuda_pull_array(net->delta_gpu, v + n, n);
        cuda_free(net->delta_gpu);
        net->delta_gpu = 0;
        pull_layernorm_layer(*a);
        pull_layernorm_layer(*z);
        free(zero);
    } else
#endif
    {
        forward_network(net);
        memcpy(v, z->output, n * sizeof(float));
        memcpy(z->delta, din, n * sizeof(float));
        net->delta = calloc(n, sizeof(float));
        backward_network(net);
        memcpy(v + n, net->delta, n * sizeof(float));
        free(net->delta);
        net->delta = 0;
    }
    memcpy(v + 2 * n, a->scale_updates, c * sizeof(float));
    memcpy(v + 2 * n + c, z->scale_updates, c * sizeof(float));
}

static int ln_resize_test(int gpu)
{
    static const int widths[3] = {12, 20, 7};
    const char *layers = "[layernorm]\n\n[layernorm]\nrms=1\n";
    const int b = 2, c = 6, h = 2;
    network *net = ln_parse("", b, c, h, 9, layers, gpu);
    int k, s, ok = 1;
    for (s = 0; s < 4; ++s) h_fill_around(ln_slot(net, s), c, h_seed("lnref resize", s), 0.75f, 0.25f);
    for (k = 0; k < 3; ++k) {
        int w = widths[k], i, bad = 0;
        size_t n = (size_t)b * c * h * w, len = 2 * n + 2 * (size_t)c;
        network *fresh;
        float *in = malloc(n * sizeof(float)), *din = malloc(n * sizeof(float));
        float *x = malloc(len * sizeof(float)), *y = malloc(len * sizeof(float));
        gpu_index = gpu;
        resize_network(net, w, h);
        gpu_index = gpu;
        fresh = ln_parse("", b, c, h, w, layers, gpu);
        for (s = 0; s < 4; ++s) memcpy(ln_slot(fresh, s), ln_slot(net, s), c * sizeof(float));
        for (i = 0; i < net->n; ++i) {
            layer *l = &net->layers[i];
            if (l->w != w || l->out_w != w || l->h != h || l->out_h != h || l->outputs != c * h * w || l->inputs != c * h * w) bad = 1;
            if (LN_USABLE(l->output) < n * sizeof(float) || LN_USABLE(l->delta) < n * sizeof(float) ||
                LN_USABLE(l->mean) < (size_t)b * h * w * sizeof(float) || LN_USABLE(l->variance) < (size_t)b * h * w * sizeof(float))
                bad = 1;
#ifdef GPU
            // a device buffer still sized for a narrower net makes the copy abort
            // (kernels writing past it would go unnoticed)
            if (gpu >= 0) {
                float *t = malloc(n * sizeof(float));
                cuda_pull_array(l->output_gpu, t, n);
                cuda_pull_array(l->delta_gpu, t, n);
                cuda_pull_array(l->mean_gpu, t, (size_t)b * h * w);
                cuda_pull_array(l->variance_gpu, t, (size_t)b * h * w);
                free(t);
            }
#endif
        }
        if (net->inputs != c * h * w || net->outputs != c * h * w) bad = 1;
        if (bad) {
            printf("  FAIL resize to w %d%s: sizes or buffers of the resized net are wrong\n", w, gpu >= 0 ? " GPU" : "");
            ok = 0;
        } else {
            h_fill(in, n, h_seed("lnref resize in", w), 1.0f);
            h_fill(din, n, h_seed("lnref resize delta", w), 0.5f);
            ln_pass(net, gpu, in, din, x);
            ln_pass(fresh, gpu, in, din, y);
            if (memcmp(x, y, len * sizeof(float)) || !(h_maxabs(x, n) > 0.1) || !(h_maxabs(x + n, n) > 1e-3)) {
                printf("  FAIL resize to w %d%s: the resized net differs from a fresh one\n", w, gpu >= 0 ? " GPU" : "");
                ok = 0;
            } else {
                printf("  resized to w %-2d%s equals a fresh net bit for bit ok\n", w, gpu >= 0 ? " GPU" : "");
            }
        }
        free(in);
        free(din);
        free(x);
        free(y);
        free_network(fresh);
    }
    free_network(net);
    return ok;
}

// ------------------------------------------------------------ update
// One update_network of a [layernorm] with learning_rate=0.5 under a net with
// learning rate 0.1, batch 8 in 2 subdivisions, momentum 0.9, decay 0.2.
static int ln_update_test(int rms, int adam, int gpu)
{
    const int c = 6;
    const double rate = 0.1 * 0.5, batch = 8, momentum = 0.9, decay = 0.2, aeps = 0.1;
    char sec[128];
    network *net;
    layer *l;
    float g[6], b[6], u[6], v[6];
    int i, ok = 1;

    snprintf(sec, sizeof sec, "[layernorm]\nlearning_rate=0.5\n%s", rms ? "rms=1\n" : "");
    net = ln_parse(adam ? "subdivisions=2\nadam=1\nB1=0.9\nB2=0.999\neps=0.1\n" : "subdivisions=2\n", 8, c, 2, 3, sec, gpu);
    l = &net->layers[0];
    if (net->batch * net->subdivisions != 8 || l->learning_rate_scale != 0.5f) {
        printf("  FAIL update: unexpected batch %d x %d or learning_rate_scale %g\n", net->batch, net->subdivisions, (double)l->learning_rate_scale);
        free_network(net);
        return 0;
    }
    h_fill_around(g, c, h_seed("lnref update", 1), 0.75f, 0.25f);
    h_fill_around(b, c, h_seed("lnref update", 2), 0.5f, 0.25f);
    h_fill(u, c, h_seed("lnref update", 3), 4.0f);
    h_fill(v, c, h_seed("lnref update", 4), 4.0f);
    memcpy(l->scales, g, sizeof g);
    memcpy(l->biases, b, sizeof b);
    memcpy(l->scale_updates, u, sizeof u);
    memcpy(l->bias_updates, v, sizeof v);
#ifdef GPU
    if (gpu >= 0) push_layernorm_layer(*l);
#endif
    update_network(net);
#ifdef GPU
    if (gpu >= 0) pull_layernorm_layer(*l);
#endif
    for (i = 0; i < c; ++i) {
        double wg, wb, wu = momentum * u[i], wv = momentum * v[i];
        if (adam) {
            double dg = u[i] - decay * batch * g[i], db = v[i] - decay * batch * b[i];
            wg = g[i] + rate * dg / (fabs(dg) + aeps);
            wb = b[i] + rate * db / (fabs(db) + aeps);
        } else {
            wg = g[i] + rate / batch * u[i];
            wb = b[i] + rate / batch * v[i];
            if (!(fabs(l->scale_updates[i] - wu) <= 1e-6 * fmax(1.0, fabs(wu)))) ok = 0;
            if (!rms && !(fabs(l->bias_updates[i] - wv) <= 1e-6 * fmax(1.0, fabs(wv)))) ok = 0;
        }
        if (!(fabs(l->scales[i] - wg) <= (adam ? 1e-5 : 1e-6) * fmax(1.0, fabs(wg)))) {
            printf("  FAIL update: gamma %d is %.9g, expected %.9g\n", i, (double)l->scales[i], wg);
            ok = 0;
        }
        if (rms) {
            if (l->biases[i] != b[i]) {
                printf("  FAIL update: rms changed beta %d from %.9g to %.9g\n", i, (double)b[i], (double)l->biases[i]);
                ok = 0;
            }
        } else if (!(fabs(l->biases[i] - wb) <= (adam ? 1e-5 : 1e-6) * fmax(1.0, fabs(wb)))) {
            printf("  FAIL update: beta %d is %.9g, expected %.9g\n", i, (double)l->biases[i], wb);
            ok = 0;
        }
    }
    printf("  one %s update, rms %d, %s: %s\n", adam ? "adam" : "sgd ", rms, gpu >= 0 ? "GPU" : "CPU", ok ? "ok" : "FAIL");
    free_network(net);
    return ok;
}

#ifdef GPU
static int ln_sync_test(void)
{
    const char *layers = "[convolutional]\nfilters=5\nsize=3\nstride=1\npad=1\nactivation=linear\n\n[layernorm]\n\n[layernorm]\nrms=1\n";
    const int c = 5;
    network *nets[2];
    float want[2][4][5];
    int i, j, s, ok = 1;
    for (i = 0; i < 2; ++i) {
        nets[i] = ln_parse("", 2, 3, 2, 3, layers, 0);
        for (s = 0; s < 4; ++s) {
            layer *l = &nets[i]->layers[1 + s / 2];
            float *p = s % 2 ? l->scales : l->biases;
            h_fill_around(p, c, h_seed("lnref sync", 10 * i + s), 1.0f + i, 0.5f);
            memcpy(want[i][s], p, c * sizeof(float));
            if (s % 2) push_layernorm_layer(*l);
        }
    }
    sync_nets(nets, 2, 1);
    for (i = 0; i < 2; ++i) {
        for (s = 0; s < 4; ++s) {
            layer *l = &nets[i]->layers[1 + s / 2];
            float got[5];
            cuda_pull_array(s % 2 ? l->scales_gpu : l->biases_gpu, got, c);
            for (j = 0; j < c; ++j) {
                double mean = 0.5 * ((double)want[0][s][j] + want[1][s][j]);
                if (!(fabs(got[j] - mean) <= 1e-6 * fmax(1.0, fabs(mean)))) {
                    printf("  FAIL sync: net %d layer %d %s %d is %.9g, the mean is %.9g\n", i, 1 + s / 2, s % 2 ? "gamma" : "beta", j,
                           (double)got[j], mean);
                    ok = 0;
                }
            }
        }
    }
    printf("  sync_nets averages gamma and beta of two nets: %s\n", ok ? "ok" : "FAIL");
    free_network(nets[0]);
    free_network(nets[1]);
    return ok;
}
#endif

int main(void)
{
    int i, rms, bad = 0;
    // no CUDA call in this process before the fork
    printf("refused input\n");
    bad += !ln_vector_input();
    printf("forward and backward\n");
    for (i = 0; i < LN_NCASES; ++i)
        for (rms = 0; rms < 2; ++rms) bad += !ln_math_case(&ln_cases[i], rms, -1);
    printf("weights file and resize\n");
    bad += !ln_save_test();
    bad += !ln_load_test();
    bad += !ln_resize_test(-1);
    printf("update\n");
    for (rms = 0; rms < 2; ++rms) bad += !ln_update_test(rms, 0, -1);
#ifdef GPU
    printf("GPU\n");
    for (i = 0; i < LN_NCASES; ++i)
        for (rms = 0; rms < 2; ++rms) bad += !ln_math_case(&ln_cases[i], rms, 0);
    bad += !ln_resize_test(0);
    for (rms = 0; rms < 2; ++rms) {
        bad += !ln_update_test(rms, 0, 0);
        bad += !ln_update_test(rms, 1, 0);
    }
    bad += !ln_sync_test();
#endif
    if (bad) {
        printf("lnref: FAIL (%d checks)\n", bad);
        return 1;
    }
    printf("lnref: PASS (%d shapes, rms 0 and 1)\n", LN_NCASES);
    return 0;
}
