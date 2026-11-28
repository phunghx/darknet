// The M1c activations (gelu, gelu_tanh, silu, mish) against an oracle of their
// own, and the pre-activation machinery their gradients need.
//
// gradcheck proves that a backward matches its forward, so a wrong formula used
// by both passes it. The oracle here is the textbook closed form of each value
// and derivative in double (its derivative is checked against central
// differences of its value first); the library computes other,
// cancellation-free forms in float. Nothing is shared with src/.
//
// Checks, in this order:
//   1. forked children: gradient, gradient_array (n = 0 and 1) and
//      gradient_array_gpu abort on a new activation; gradient_preact and its
//      array forms abort on an old one; the C constructors of [rnn] and [crnn]
//      abort on a new one; each with its message;
//   2. a forked parse: an old activation on a layer without activation support
//      is only reported as an unused field;
//   3. enum values and names;
//   4. value and derivative at x in {-100 .. 100}: the scalar and array
//      functions, and the real forward and backward of [convolutional],
//      [connected], [shortcut] and [activation];
//   5. on every harness row: only a new activation keeps a pre-activation; it
//      holds the value the layer activated (after batch norm), also after a
//      resize; in the new rows it spans -0.5 to 0.5 or wider.
// A GPU build repeats 4 and 5 on the GPU, with the GPU array functions. The
// forked children of 1 and 2 run before the process makes its first CUDA call.
//
// Pass rule for a value or derivative: finite and
// |got - oracle| <= 1e-6 max(1, |oracle|).
#include "harness.h"
#include "activations.h"
#include "convolutional_layer.h"
#include "connected_layer.h"
#include "crnn_layer.h"
#include "rnn_layer.h"

#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <malloc/malloc.h>
#define AR_USABLE(p) malloc_size(p)
#else
#include <malloc.h>
#define AR_USABLE(p) malloc_usable_size(p)
#endif

#define AR_TMP "obj/actref.tmp.cfg"
#define AR_WTMP "obj/actref.weights.tmp"
#define AR_TOL 1e-6
#define AR_PI 3.14159265358979323846

static const ACTIVATION ar_new[] = {GELU, GELU_TANH, SILU, MISH};
static const char *ar_name[] = {"gelu", "gelu_tanh", "silu", "mish"};
#define AR_NNEW 4

static const double ar_x[] = {-100, -20, -5, -1, -0.1, 0, 0.1, 1, 5, 20, 100};
#define AR_NX 11

// ------------------------------------------------------------ oracle
static double ar_value(ACTIVATION a, double x)
{
    if (a == GELU) return 0.5 * x * (1.0 + erf(x / sqrt(2.0)));
    if (a == GELU_TANH) return 0.5 * x * (1.0 + tanh(sqrt(2.0 / AR_PI) * (x + 0.044715 * x * x * x)));
    if (a == SILU) return x / (1.0 + exp(-x));
    return x * tanh(log(1.0 + exp(x)));
}

static double ar_slope(ACTIVATION a, double x)
{
    if (a == GELU) return 0.5 * (1.0 + erf(x / sqrt(2.0))) + x * exp(-0.5 * x * x) / sqrt(2.0 * AR_PI);
    if (a == GELU_TANH) {
        double k = sqrt(2.0 / AR_PI);
        double t = tanh(k * (x + 0.044715 * x * x * x));
        return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * k * (1.0 + 3.0 * 0.044715 * x * x);
    }
    if (a == SILU) {
        double s = 1.0 / (1.0 + exp(-x));
        return s + x * s * (1.0 - s);
    }
    {
        double t = tanh(log(1.0 + exp(x)));
        return t + x * (1.0 - t * t) / (1.0 + exp(-x));
    }
}

static int ar_oracle_check(void)
{
    int i, k, ok = 1;
    for (i = 0; i < AR_NNEW; ++i) {
        for (k = 0; k < AR_NX; ++k) {
            double x = ar_x[k], h = 1e-5;
            double cd = (ar_value(ar_new[i], x + h) - ar_value(ar_new[i], x - h)) / (2 * h);
            double d = ar_slope(ar_new[i], x);
            if (!h_finited(cd) || !h_finited(d) || !(fabs(cd - d) <= 1e-7 * fmax(1.0, fabs(d)))) {
                printf("  FAIL oracle %s at %g: derivative %.12g, central difference %.12g\n", ar_name[i], x, d, cd);
                ok = 0;
            }
        }
    }
    printf("  oracle derivative against central differences of its value: %s\n", ok ? "ok" : "FAIL");
    return !ok;
}

// got against the oracle's ref; prints and returns 0 when outside the tolerance.
static int ar_near(const char *what, const char *act, double x, float got, double ref, double *worst)
{
    double scale = fmax(1.0, fabs(ref)), err;
    if (!h_finite(got)) {
        printf("  FAIL %s %s at x = %g: not finite (oracle %.9g)\n", what, act, x, ref);
        return 0;
    }
    err = fabs((double)got - ref) / scale;
    if (worst && err > *worst) *worst = err;
    if (!(err <= AR_TOL)) {
        printf("  FAIL %s %s at x = %g: %.9g, oracle %.9g (error %.2e)\n", what, act, x, (double)got, ref, err);
        return 0;
    }
    return 1;
}

// ------------------------------------------------------------ forked children
typedef enum { AR_GRADIENT, AR_GRADIENT_ARRAY, AR_GRADIENT_ARRAY_GPU, AR_PREACT, AR_PREACT_ARRAY, AR_PREACT_ARRAY_GPU, AR_PARSE, AR_RNN, AR_CRNN } ar_fn;

static const char *ar_fn_name[] = {"gradient", "gradient_array", "gradient_array_gpu", "gradient_preact", "gradient_preact_array",
                                   "gradient_preact_array_gpu", "parse_network_cfg", "make_rnn_layer", "make_crnn_layer"};

static void ar_do(ar_fn fn, ACTIVATION a, int n)
{
    float x[1] = {0.5f}, d[1] = {1.0f};
    volatile float sink;
    if (fn == AR_GRADIENT) d[0] = gradient(x[0], a);
    else if (fn == AR_GRADIENT_ARRAY) gradient_array(x, n, a, d);
    else if (fn == AR_PREACT) d[0] = gradient_preact(x[0], a);
    else if (fn == AR_PREACT_ARRAY) gradient_preact_array(x, n, a, d);
#ifdef GPU
    // null device pointers: only a check on the host can give the message below
    else if (fn == AR_GRADIENT_ARRAY_GPU) gradient_array_gpu(0, n, a, 0);
    else if (fn == AR_PREACT_ARRAY_GPU) gradient_preact_array_gpu(0, n, a, 0);
#endif
    else if (fn == AR_PARSE) {
        gpu_index = -1;
        parse_network_cfg(AR_TMP);
    } else if (fn == AR_RNN) {
        gpu_index = -1;
        make_rnn_layer(2, 3, 3, 2, a, 0, 0);
    } else if (fn == AR_CRNN) {
        gpu_index = -1;
        make_crnn_layer(2, 4, 4, 1, 2, 2, 2, a, 0);
    }
    sink = d[0];
    (void)sink;
}

// Runs one call in a child; its stderr goes to buf. Returns the wait status.
static int ar_child(ar_fn fn, ACTIVATION a, int n, char *buf, size_t cap)
{
    int fd[2], status = 0;
    size_t len = 0;
    ssize_t got;
    pid_t pid;
    char drain[4096];
    if (pipe(fd) != 0) {
        printf("  pipe failed\n");
        exit(2);
    }
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if (pid < 0) {
        printf("  fork failed\n");
        exit(2);
    }
    if (pid == 0) {
        struct rlimit rl = {0, 0};
        setrlimit(RLIMIT_CORE, &rl);
        close(fd[0]);
        dup2(fd[1], 2);
        close(fd[1]);
        ar_do(fn, a, n);
        _exit(0);
    }
    close(fd[1]);
    while (len < cap - 1 && (got = read(fd[0], buf + len, cap - 1 - len)) > 0) len += (size_t)got;
    while (read(fd[0], drain, sizeof drain) > 0) {}
    close(fd[0]);
    buf[len] = 0;
    waitpid(pid, &status, 0);
    return status;
}

// 1 when the child aborted and said msg.
static int ar_aborted(ar_fn fn, ACTIVATION a, int n, const char *msg)
{
    static char buf[65536];
    int status = ar_child(fn, a, n, buf, sizeof buf);
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && strstr(buf, msg) != 0;
}

static int ar_must_abort(ar_fn fn, ACTIVATION a, int n, const char *msg, int *count)
{
    ++*count;
    if (ar_aborted(fn, a, n, msg)) return 1;
    printf("  FAIL %s(%s, n = %d) did not abort with \"%s\"\n", ar_fn_name[fn], get_activation_string(a), n, msg);
    return 0;
}

static int ar_forks(void)
{
    int i, a, n, ok = 1, count = 0;
    const char *old = "needs the pre-activation", *pre = "no pre-activation gradient";
    for (i = 0; i < AR_NNEW; ++i) {
        ok &= ar_must_abort(AR_GRADIENT, ar_new[i], 1, old, &count);
        for (n = 0; n < 2; ++n) {
            ok &= ar_must_abort(AR_GRADIENT_ARRAY, ar_new[i], n, old, &count);
#ifdef GPU
            ok &= ar_must_abort(AR_GRADIENT_ARRAY_GPU, ar_new[i], n, old, &count);
#endif
        }
    }
    for (a = LOGISTIC; a <= SELU; ++a) {
        ok &= ar_must_abort(AR_PREACT, (ACTIVATION)a, 1, pre, &count);
        for (n = 0; n < 2; ++n) {
            ok &= ar_must_abort(AR_PREACT_ARRAY, (ACTIVATION)a, n, pre, &count);
#ifdef GPU
            ok &= ar_must_abort(AR_PREACT_ARRAY_GPU, (ACTIVATION)a, n, pre, &count);
#endif
        }
    }
    // the recurrent layers have no parser behind them when C code builds one
    for (i = 0; i < AR_NNEW; ++i) {
        ok &= ar_must_abort(AR_RNN, ar_new[i], 1, "does not support gelu", &count);
        ok &= ar_must_abort(AR_CRNN, ar_new[i], 1, "does not support gelu", &count);
    }
    // the check must be able to say no: these calls are allowed
    if (ar_aborted(AR_GRADIENT, LEAKY, 1, old) || ar_aborted(AR_GRADIENT_ARRAY, LEAKY, 1, old) ||
        ar_aborted(AR_PREACT, SILU, 1, pre) || ar_aborted(AR_PREACT_ARRAY, SILU, 1, pre) ||
        ar_aborted(AR_RNN, LEAKY, 1, "does not support gelu") || ar_aborted(AR_CRNN, LEAKY, 1, "does not support gelu")) {
        printf("  FAIL: an allowed call was counted as refused\n");
        ok = 0;
    }
    printf("  %d wrong-gradient calls abort, 6 allowed calls do not: %s\n", count, ok ? "ok" : "FAIL");
    return !ok;
}

static void ar_write(const char *text)
{
    FILE *f = fopen(AR_TMP, "w");
    if (!f) {
        printf("  cannot write %s\n", AR_TMP);
        exit(2);
    }
    fputs(text, f);
    fclose(f);
}

#define AR_NET "learning_rate=0.05\nmomentum=0.9\ndecay=0.0005\npolicy=constant\nmax_batches=100\n\n"

static int ar_unused(void)
{
    static char buf[65536];
    int status, ok;
    ar_write("[net]\nbatch=1\nheight=4\nwidth=4\nchannels=3\n" AR_NET
             "[maxpool]\nsize=2\nstride=2\nactivation=leaky\n\n[gru]\noutput=4\nactivation=relu\n");
    status = ar_child(AR_PARSE, LINEAR, 0, buf, sizeof buf);
    remove(AR_TMP);
    ok = WIFEXITED(status) && WEXITSTATUS(status) == 0 && strstr(buf, "Unused field: 'activation = leaky'") &&
         strstr(buf, "Unused field: 'activation = relu'") && !strstr(buf, "does not support");
    printf("  old activation on [maxpool] and [gru]: parsed, reported as unused field: %s\n", ok ? "ok" : "FAIL");
    if (!ok) printf("%s\n", buf);
    return !ok;
}

// ------------------------------------------------------------ names and values
static int ar_names(void)
{
    int a, i, ok = 1;
    if (SELU != 13 || GELU != 14 || GELU_TANH != 15 || SILU != 16 || MISH != 17) {
        printf("  FAIL enum: SELU %d GELU %d GELU_TANH %d SILU %d MISH %d, expected 13 .. 17\n", SELU, GELU, GELU_TANH, SILU, MISH);
        ok = 0;
    }
    for (a = LOGISTIC; a <= MISH; ++a) {
        char *s = get_activation_string((ACTIVATION)a);
        if (get_activation(s) != (ACTIVATION)a) {
            printf("  FAIL name: activation %d is \"%s\", which reads back as %d\n", a, s, get_activation(s));
            ok = 0;
        }
        if (!activation_uses_preact((ACTIVATION)a) != !h_new_activation((ACTIVATION)a)) {
            printf("  FAIL activation_uses_preact(%s) is %d\n", s, activation_uses_preact((ACTIVATION)a));
            ok = 0;
        }
    }
    for (i = 0; i < AR_NNEW; ++i) {
        if (strcmp(get_activation_string(ar_new[i]), ar_name[i])) {
            printf("  FAIL name: activation %d is \"%s\", expected \"%s\"\n", ar_new[i], get_activation_string(ar_new[i]), ar_name[i]);
            ok = 0;
        }
    }
    if (get_activation("swish") != SILU) {
        printf("  FAIL name: swish reads as %d, expected silu\n", get_activation("swish"));
        ok = 0;
    }
    printf("  enum values 13 .. 17, names round-trip, swish is silu: %s\n", ok ? "ok" : "FAIL");
    return !ok;
}

// the incoming delta of the layer checks, inside the clip of the GPU [connected]
static float ar_din(int k)
{
    static const float d[3] = {1.0f, -0.5f, 0.25f};
    return d[k % 3];
}

static int ar_values(void)
{
    int i, k, ok = 1;
    for (i = 0; i < AR_NNEW; ++i) {
        ACTIVATION a = ar_new[i];
        float v[AR_NX], z[AR_NX], d[AR_NX];
        double worst = 0;
        for (k = 0; k < AR_NX; ++k) {
            v[k] = z[k] = (float)ar_x[k];
            d[k] = ar_din(k);
        }
        activate_array(v, AR_NX, a);
        gradient_preact_array(z, AR_NX, a, d);
        for (k = 0; k < AR_NX; ++k) {
            float x = (float)ar_x[k];
            ok &= ar_near("activate", ar_name[i], x, activate(x, a), ar_value(a, x), &worst);
            ok &= ar_near("activate_array", ar_name[i], x, v[k], ar_value(a, x), &worst);
            ok &= ar_near("gradient_preact", ar_name[i], x, gradient_preact(x, a), ar_slope(a, x), &worst);
            ok &= ar_near("gradient_preact_array", ar_name[i], x, d[k] / ar_din(k), ar_slope(a, x), &worst);
        }
        printf("  %-10s scalar and array functions, worst error %.2e\n", ar_name[i], worst);
    }
    {
        volatile float hundred = 100.0f;
        float s = softplus_activate(hundred);
        if (!h_finite(s) || s != 100.0f) {
            printf("  FAIL softplus_activate(100) is %.9g, expected 100\n", (double)s);
            ok = 0;
        } else {
            printf("  softplus_activate(100) = 100\n");
        }
        for (k = 0; k < AR_NX; ++k) {
            volatile float x = (float)ar_x[k];
            double ref = ar_x[k] > 0 ? ar_x[k] + log1p(exp(-ar_x[k])) : log1p(exp((double)x));
            ok &= ar_near("softplus_activate", "softplus", x, softplus_activate(x), ref, 0);
        }
    }
    return !ok;
}

// ------------------------------------------------------------ layer paths
// A net whose one tested layer has the pre-activation ar_x[0 .. 10] exactly.
enum { AR_CONV, AR_FC, AR_SHORTCUT, AR_LAYER, AR_NKINDS };
static const char *ar_kind_name[] = {"[convolutional]", "[connected]", "[shortcut]", "[activation]"};

static network *ar_parse(int kind, const char *act, int gpu)
{
    char text[1024];
    network *net;
    const char *img = "[net]\nbatch=1\nheight=1\nwidth=11\nchannels=1\n" AR_NET;
    if (kind == AR_CONV) snprintf(text, sizeof text, "%s[convolutional]\nfilters=1\nsize=1\nstride=1\nactivation=%s\n", img, act);
    else if (kind == AR_FC) snprintf(text, sizeof text, "[net]\nbatch=1\ninputs=11\n" AR_NET "[connected]\noutput=11\nactivation=%s\n", act);
    else if (kind == AR_SHORTCUT)
        snprintf(text, sizeof text, "%s[activation]\nactivation=linear\n\n[shortcut]\nfrom=-1\nalpha=0.5\nbeta=0.5\nactivation=%s\n", img, act);
    else snprintf(text, sizeof text, "%s[activation]\nactivation=%s\n", img, act);
    ar_write(text);
#ifdef GPU
    if (gpu >= 0) cuda_set_device(gpu);
#endif
    gpu_index = gpu;
    net = parse_network_cfg(AR_TMP);
    gpu_index = gpu;
    remove(AR_TMP);
    return net;
}

static int ar_layer_case(int kind, int i, int gpu, double *worst)
{
    ACTIVATION a = ar_new[i];
    network *net = ar_parse(kind, ar_name[i], gpu);
    layer *l = h_last(net);
    float out[AR_NX], d[AR_NX], din[AR_NX], pre[AR_NX], in[AR_NX], up[1 + AR_NX];
    char what[96];
    int k, kept, ok = 1;
    // [convolutional] 1x1 backward overwrites the input delta (an upstream path,
    // on the CPU and without cuDNN), so only the others start from a prefill.
    int adds = kind == AR_LAYER || kind == AR_FC;

    if (l->outputs != AR_NX || (kind == AR_CONV && l->nweights != 1)) {
        printf("  FAIL %s %s: unexpected geometry\n", ar_kind_name[kind], ar_name[i]);
        free_network(net);
        return 0;
    }
    if (kind == AR_CONV) {
        l->weights[0] = 1;
        l->biases[0] = 0;
    } else if (kind == AR_FC) {
        memset(l->weights, 0, (size_t)AR_NX * AR_NX * sizeof(float));
        for (k = 0; k < AR_NX; ++k) l->weights[k * AR_NX + k] = 1;
        memset(l->biases, 0, AR_NX * sizeof(float));
    }
    for (k = 0; k < AR_NX; ++k) {
        net->input[k] = (float)ar_x[k];
        din[k] = ar_din(k);
        pre[k] = adds ? 0.0625f * (float)(k - 5) : 0.0f;
    }
    net->train = 1;
#ifdef GPU
    if (gpu >= 0) {
        if (kind == AR_CONV) push_convolutional_layer(*l);
        if (kind == AR_FC) push_connected_layer(*l);
        forward_network(net);
        cuda_pull_array(l->output_gpu, out, AR_NX);
        if (l->preact_gpu) cuda_pull_array(l->preact_gpu, d, AR_NX);
        cuda_push_array(l->delta_gpu, din, AR_NX);
        net->delta_gpu = cuda_make_array(pre, AR_NX);
    } else
#endif
    {
        forward_network(net);
        memcpy(out, l->output, sizeof out);
        if (l->preact) memcpy(d, l->preact, sizeof d);
        memcpy(l->delta, din, sizeof din);
        net->delta = malloc(sizeof pre);
        memcpy(net->delta, pre, sizeof pre);
    }
    snprintf(what, sizeof what, "%s%s forward", ar_kind_name[kind], gpu >= 0 ? " GPU" : "");
    for (k = 0; k < AR_NX; ++k) ok &= ar_near(what, ar_name[i], ar_x[k], out[k], ar_value(a, (float)ar_x[k]), worst);
    kept = l->preact != 0;
#ifdef GPU
    if (gpu >= 0) kept = l->preact_gpu != 0;
#endif
    if (!kept) {
        printf("  FAIL %s %s: no pre-activation kept\n", ar_kind_name[kind], ar_name[i]);
        ok = 0;
    } else {
        for (k = 0; k < AR_NX; ++k) ok &= ar_near("pre-activation", ar_name[i], ar_x[k], d[k], (float)ar_x[k], 0);
    }
    if (ok) {
        backward_network(net);
#ifdef GPU
        if (gpu >= 0) {
            cuda_pull_array(l->delta_gpu, d, AR_NX);
            cuda_pull_array(net->delta_gpu, in, AR_NX);
        } else
#endif
        {
            memcpy(d, l->delta, sizeof d);
            memcpy(in, net->delta, sizeof in);
        }
        snprintf(what, sizeof what, "%s%s backward, layer delta", ar_kind_name[kind], gpu >= 0 ? " GPU" : "");
        for (k = 0; k < AR_NX; ++k) ok &= ar_near(what, ar_name[i], ar_x[k], d[k] / din[k], ar_slope(a, (float)ar_x[k]), worst);
        // every net passes the gradient on with weight 1 ([shortcut]: alpha + beta = 1)
        snprintf(what, sizeof what, "%s%s backward, input delta", ar_kind_name[kind], gpu >= 0 ? " GPU" : "");
        for (k = 0; k < AR_NX; ++k)
            ok &= ar_near(what, ar_name[i], ar_x[k], in[k], (double)pre[k] + din[k] * ar_slope(a, (float)ar_x[k]), worst);
        if (kind == AR_CONV || kind == AR_FC) {
            int nb = kind == AR_CONV ? 1 : AR_NX;
#ifdef GPU
            if (gpu >= 0) cuda_pull_array(l->bias_updates_gpu, up, nb);
            else
#endif
            memcpy(up, l->bias_updates, nb * sizeof(float));
            snprintf(what, sizeof what, "%s%s backward, bias update", ar_kind_name[kind], gpu >= 0 ? " GPU" : "");
            if (kind == AR_CONV) {
                double sum = 0;
                for (k = 0; k < AR_NX; ++k) sum += din[k] * ar_slope(a, (float)ar_x[k]);
                ok &= ar_near(what, ar_name[i], 0, up[0], sum, 0);
            } else {
                for (k = 0; k < AR_NX; ++k) ok &= ar_near(what, ar_name[i], ar_x[k], up[k], din[k] * ar_slope(a, (float)ar_x[k]), 0);
            }
        }
    }
#ifdef GPU
    if (gpu >= 0) {
        if (net->delta_gpu) cuda_free(net->delta_gpu);
        net->delta_gpu = 0;
    }
#endif
    free(net->delta);
    net->delta = 0;
    free_network(net);
    return ok;
}

static int ar_layers(int gpu)
{
    int kind, i, ok = 1;
    for (kind = 0; kind < AR_NKINDS; ++kind) {
        double worst = 0;
        int good = 1;
        for (i = 0; i < AR_NNEW; ++i) good &= ar_layer_case(kind, i, gpu, &worst);
        printf("  %-16s %s forward and backward, 4 activations, worst error %.2e %s\n", ar_kind_name[kind], gpu >= 0 ? "GPU" : "CPU", worst,
               good ? "ok" : "FAIL");
        ok &= good;
    }
    return !ok;
}

#ifdef GPU
static int ar_gpu_arrays(void)
{
    int i, k, ok = 1;
    cuda_set_device(0);
    for (i = 0; i < AR_NNEW; ++i) {
        ACTIVATION a = ar_new[i];
        float v[AR_NX], z[AR_NX], d[AR_NX];
        double worst = 0;
        float *vg, *zg, *dg;
        for (k = 0; k < AR_NX; ++k) {
            v[k] = z[k] = (float)ar_x[k];
            d[k] = ar_din(k);
        }
        vg = cuda_make_array(v, AR_NX);
        zg = cuda_make_array(z, AR_NX);
        dg = cuda_make_array(d, AR_NX);
        activate_array_gpu(vg, AR_NX, a);
        gradient_preact_array_gpu(zg, AR_NX, a, dg);
        cuda_pull_array(vg, v, AR_NX);
        cuda_pull_array(dg, d, AR_NX);
        for (k = 0; k < AR_NX; ++k) {
            float x = (float)ar_x[k];
            ok &= ar_near("activate_array_gpu", ar_name[i], x, v[k], ar_value(a, x), &worst);
            ok &= ar_near("gradient_preact_array_gpu", ar_name[i], x, d[k] / ar_din(k), ar_slope(a, x), &worst);
        }
        cuda_free(vg);
        cuda_free(zg);
        cuda_free(dg);
        printf("  %-10s GPU array functions, worst error %.2e\n", ar_name[i], worst);
    }
    return !ok;
}
#endif

// ------------------------------------------------------------ harness rows
static int ar_has_activation(const layer *l)
{
    return l->type == CONVOLUTIONAL || l->type == CONNECTED || l->type == SHORTCUT || l->type == ACTIVE;
}

// One forward, then for every layer: a pre-activation exactly where it belongs,
// activate(pre-activation) == output, and (span != 0) both sides of zero.
// Returns the number of layers with a pre-activation, -1 on a failure.
static int ar_check_net(const h_row *r, network *net, int gpu, int span, const char *when)
{
    int i, ok = 1, found = 0;
    h_set_input(net, r);
    h_set_truth(net, r);
    net->train = 1;
    if (gpu < 0) {
        for (i = 0; i < net->n; ++i) {
            layer *l = &net->layers[i];
            size_t need = (size_t)l->outputs * l->batch * sizeof(float);
            if (l->preact && AR_USABLE(l->preact) < need) {
                printf("  FAIL %s %s layer %d: the pre-activation holds %zu bytes, the layer needs %zu\n", r->name, when, i,
                       (size_t)AR_USABLE(l->preact), need);
                return -1;
            }
        }
    }
    forward_network(net);
    for (i = 0; i < net->n; ++i) {
        layer *l = &net->layers[i];
        int want = ar_has_activation(l) && h_new_activation(l->activation);
        size_t n = (size_t)l->outputs * l->batch, k, bad = 0;
        float *z = l->preact, *out = l->output;
        float lo = 1e30f, hi = -1e30f;
#ifdef GPU
        float *zh = 0, *oh = 0;
        if (gpu >= 0) {
            if ((l->preact_gpu != 0) != want) {
                printf("  FAIL %s %s layer %d: GPU pre-activation is %s\n", r->name, when, i, want ? "missing" : "kept");
                ok = 0;
                continue;
            }
        }
#endif
        if ((l->preact != 0) != want) {
            printf("  FAIL %s %s layer %d: pre-activation is %s\n", r->name, when, i, want ? "missing" : "kept");
            ok = 0;
            continue;
        }
        if (!want) continue;
        ++found;
#ifdef GPU
        if (gpu >= 0) {
            z = zh = malloc(n * sizeof(float));
            out = oh = malloc(n * sizeof(float));
            cuda_pull_array(l->preact_gpu, zh, n);
            cuda_pull_array(l->output_gpu, oh, n);
        }
#endif
        for (k = 0; k < n; ++k) {
            double want_out = activate(z[k], l->activation);
            if (!h_finite(z[k]) || !h_finite(out[k]) || !(fabs((double)out[k] - want_out) <= AR_TOL * fmax(1.0, fabs(want_out)))) ++bad;
            if (z[k] < lo) lo = z[k];
            if (z[k] > hi) hi = z[k];
        }
        if (bad) {
            printf("  FAIL %s %s layer %d: %zu of %zu outputs are not the activation of the kept pre-activation\n", r->name, when, i, bad, n);
            ok = 0;
        }
        if (span && !(lo <= -0.5f && hi >= 0.5f)) {
            printf("  FAIL %s %s layer %d: pre-activation spans [%.3g, %.3g], expected -0.5 to 0.5 or wider\n", r->name, when, i,
                   (double)lo, (double)hi);
            ok = 0;
        }
#ifdef GPU
        free(zh);
        free(oh);
#endif
    }
    return ok ? found : -1;
}

// Layers with a pre-activation over all rows: one in each of act_conv_* (4),
// act_fc_* (4), act_shortcut_mish, act_layer_gelu, conv_bn_silu and
// conv_bn_silu_big, and two in ln_resize. A row whose activation silently fell
// back to another one changes the count.
#define AR_PREACT_LAYERS 14

static int ar_rows(int gpu)
{
    int r, i, ok = 1, total = 0, resized = 0;
    for (r = 0; r < H_NROWS; ++r) {
        const h_row *row = &h_rows[r];
        network *net = h_load(row, -1);
        int found, resizable = 1, w0;
#ifdef GPU
        if (gpu >= 0) {
            h_save(net, AR_WTMP);
            free_network(net);
            net = h_load(row, gpu);
            h_load_weights(net, AR_WTMP);
            remove(AR_WTMP);
        }
#endif
        found = ar_check_net(row, net, gpu, gpu < 0, "as loaded");
        if (found < 0) ok = 0;
        else total += found;
        for (i = 0; i < net->n; ++i) {
            LAYER_TYPE t = net->layers[i].type;
            if (t != CONVOLUTIONAL && t != SHORTCUT && t != LAYERNORM) resizable = 0;
        }
        // a larger width first, so a buffer left at the old size is too small
        if (found > 0 && resizable) {
            int widths[2], k;
            w0 = net->w;
            widths[0] = 3 * w0;
            widths[1] = w0 - 1;
            for (k = 0; k < 2; ++k) {
                gpu_index = gpu;
                resize_network(net, widths[k], net->h);
                gpu_index = gpu;
                if (ar_check_net(row, net, gpu, 0, k ? "resized smaller" : "resized larger") != found) ok = 0;
                ++resized;
            }
        }
        free_network(net);
    }
    if (total != AR_PREACT_LAYERS) {
        printf("  FAIL: %d layers with a pre-activation over all rows, expected %d\n", total, AR_PREACT_LAYERS);
        ok = 0;
    }
    if (resized < 8) {
        printf("  FAIL: only %d resized checks ran\n", resized);
        ok = 0;
    }
    printf("  %d rows %s: %d pre-activations, %d resized checks %s\n", H_NROWS, gpu >= 0 ? "GPU" : "CPU", total, resized, ok ? "ok" : "FAIL");
    return !ok;
}

int main(void)
{
    int bad = 0;
    // no CUDA call in this process before these two
    printf("refused calls (forked)\n");
    bad += ar_forks();
    bad += ar_unused();
    printf("names\n");
    bad += ar_names();
    printf("values and derivatives\n");
    bad += ar_oracle_check();
    bad += ar_values();
    printf("layers\n");
    bad += ar_layers(-1);
    printf("pre-activations\n");
    bad += ar_rows(-1);
#ifdef GPU
    printf("GPU\n");
    bad += ar_gpu_arrays();
    bad += ar_layers(0);
    bad += ar_rows(0);
#endif
    if (bad) {
        printf("actref: FAIL (%d checks)\n", bad);
        return 1;
    }
    printf("actref: PASS (%d activations, %d points, %d layer kinds, %d rows)\n", AR_NNEW, AR_NX, AR_NKINDS, H_NROWS);
    return 0;
}
