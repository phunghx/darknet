// Forward convolution against an independent oracle.
//
// Gradcheck proves that backward matches forward and golden that forward did
// not move; neither proves forward right for a kernel shape no old cfg has.
// This program does. For each case below it writes a one-layer cfg, parses it,
// fills weights, biases and input from the integer hash of tests/harness.h, runs
// the CPU forward, and compares the output with a naive double-precision
// convolution: explicit loops over the output position, the kernel tap and the
// channel, no im2col, no gemm. The oracle takes the geometry from the case, not
// from the layer, and counts the output positions instead of using the output
// size formula, so a wrong h/w or dilation in the layer (parser, constructor,
// im2col) cannot hide behind a wrong oracle.
//
// Pass rule per case: max|layer - oracle| <= 1e-5 max|oracle|. The case must
// also parse to the geometry it declares (size, stride, padding and dilation per
// axis, the legacy h-axis fields, the output size, nweights, workspace_size).
//
// Then: the first layer of the cfgs of tests/cfg parses to the geometry stated here
// (conv_dil_mixed; conv_keys, which has no row because it only tests key
// precedence; and the other new rows, whose golden files freeze what they parse to); the
// hand values (weights 1, 10, 100; input 1..6; dilation 2 and padding 2 give
// 310 420 531 642 53 64 along w and along h); and every tests/badcfg/*.cfg is
// parsed in a child process (core dumps off) that must be refused, the message on
// its stderr containing the text of the "# expect:" line of the cfg. error() asserts,
// so a refusal is SIGABRT or a non-zero exit; a segmentation fault or a normal
// return is a failure.
#include "harness.h"

#include <glob.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#define CR_TMP "obj/convref.tmp.cfg"
#define CR_TOL 1e-5

typedef struct {
    const char *name;
    int batch, c, h, w, n, groups;
    const char *keys;   // the [convolutional] keys, one per line
    // what the keys must parse to
    int size_h, size_w, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w;
} cr_case;

static const cr_case cr_cases[] = {
    {"1x7, padding_w 3",           2, 3, 1, 20, 4, 1, "size=1\nsize_w=7\nstride=1\npadding_w=3",                     1, 7, 1, 1, 0, 3, 1, 1},
    {"7x1, padding_h 3",           2, 3, 20, 1, 4, 1, "size=7\nsize_w=1\nstride=1\npadding_h=3",                     7, 1, 1, 1, 3, 0, 1, 1},
    {"3x3, dilation 2",            2, 3, 11, 11, 4, 1, "size=3\nstride=1\ndilation=2\npad=1",                        3, 3, 1, 1, 2, 2, 2, 2},
    {"3x3, dilation (1,2)",        2, 3, 9, 12, 4, 1, "size=3\nstride=1\ndilation_w=2\npad=1",                       3, 3, 1, 1, 1, 2, 1, 2},
    {"3x4, stride (2,1)",          2, 3, 10, 13, 4, 1, "size=3\nsize_w=4\nstride=1\nstride_h=2\npadding=1",          3, 4, 2, 1, 1, 1, 1, 1},
    {"1x3, stride_w 2",            2, 3, 1, 17, 4, 1, "size=1\nsize_w=3\nstride=1\nstride_w=2\npadding_w=1",         1, 3, 1, 2, 0, 1, 1, 1},
    {"1x1, stride_w 2",            2, 3, 3, 9, 4, 1, "size=1\nstride=1\nstride_w=2",                                 1, 1, 1, 2, 0, 0, 1, 1},
    {"1x1, stride_h 2",            2, 3, 9, 3, 4, 1, "size=1\nstride=1\nstride_h=2",                                 1, 1, 2, 1, 0, 0, 1, 1},
    {"1x1, padding 1",             2, 3, 5, 5, 4, 1, "size=1\nstride=1\npadding=1",                                  1, 1, 1, 1, 1, 1, 1, 1},
    {"1x1, plain",                 2, 3, 5, 5, 4, 1, "size=1\nstride=1",                                             1, 1, 1, 1, 0, 0, 1, 1},
    {"kernel taller than input",   2, 3, 3, 8, 4, 1, "size=5\nsize_w=3\nstride=1\npadding_h=2\npadding_w=1",         5, 3, 1, 1, 2, 1, 1, 1},
    {"groups 2, dilated 5x1",      2, 4, 13, 3, 4, 2, "size=5\nsize_w=1\nstride=1\ndilation_h=2\npadding_h=4",       5, 1, 1, 1, 4, 0, 2, 1},
    {"3x3, dilation 2, stride 2",  2, 3, 13, 12, 4, 1, "size=3\nstride=2\ndilation=2\npadding=2",                    3, 3, 2, 2, 2, 2, 2, 2},
    {"legacy 3x3, stride 2",       2, 3, 9, 9, 4, 1, "size=3\nstride=2\npad=1",                                      3, 3, 2, 2, 1, 1, 1, 1},
    // The fast path of a 1x1 kernel needs size 1, stride 1 and padding 0 on BOTH axes
    // (convolutional_is_pointwise): each of these cases breaks if one term of it is lost.
    {"1x1, padding_w 1 only",      2, 3, 5, 5, 4, 1, "size=1\nstride=1\npadding_w=1",                                1, 1, 1, 1, 0, 1, 1, 1},
    {"1x1, padding_h 1 only",      2, 3, 5, 5, 4, 1, "size=1\nstride=1\npadding_h=1",                                1, 1, 1, 1, 1, 0, 1, 1},
    {"1x3, valid (padding 0)",     2, 3, 5, 9, 4, 1, "size=1\nsize_w=3\nstride=1",                                   1, 3, 1, 1, 0, 0, 1, 1},
    {"3x1, valid (padding 0)",     2, 3, 9, 5, 4, 1, "size=3\nsize_w=1\nstride=1",                                   3, 1, 1, 1, 0, 0, 1, 1},
    // size_h beats size, size_w falls back to size.
    {"size_h beats size",          2, 3, 9, 9, 4, 1, "size=3\nsize_h=5\nstride=1\npadding=2",                         5, 3, 1, 1, 2, 2, 1, 1},
};
#define CR_NCASES ((int)(sizeof cr_cases / sizeof cr_cases[0]))

// Number of output positions along one axis: o is valid when the last tap of
// the dilated kernel, o * stride + dil * (size - 1), lies inside the padded input.
static int cr_out(int in, int size, int stride, int pad, int dil)
{
    int o = 0;
    while (o * stride + dil * (size - 1) + 1 <= in + 2 * pad) ++o;
    return o;
}

// out[b][oc][oh][ow] in double. weights [n][c/groups][size_h][size_w].
static void cr_oracle(const cr_case *k, const float *in, const float *wt, const float *bias, double *out)
{
    int oh_n = cr_out(k->h, k->size_h, k->stride_h, k->pad_h, k->dil_h);
    int ow_n = cr_out(k->w, k->size_w, k->stride_w, k->pad_w, k->dil_w);
    int cg = k->c / k->groups, ng = k->n / k->groups;
    int b, oc, oh, ow, kh, kw, ch;
    for (b = 0; b < k->batch; ++b) {
        for (oc = 0; oc < k->n; ++oc) {
            int g = oc / ng;
            for (oh = 0; oh < oh_n; ++oh) {
                for (ow = 0; ow < ow_n; ++ow) {
                    double s = bias[oc];
                    for (kh = 0; kh < k->size_h; ++kh) {
                        for (kw = 0; kw < k->size_w; ++kw) {
                            int ih = oh * k->stride_h - k->pad_h + kh * k->dil_h;
                            int iw = ow * k->stride_w - k->pad_w + kw * k->dil_w;
                            if (ih < 0 || ih >= k->h || iw < 0 || iw >= k->w) continue;
                            for (ch = 0; ch < cg; ++ch) {
                                size_t wi = (((size_t)oc * cg + ch) * k->size_h + kh) * k->size_w + kw;
                                size_t ii = (((size_t)b * k->c + (size_t)g * cg + ch) * k->h + ih) * k->w + iw;
                                s += (double)wt[wi] * (double)in[ii];
                            }
                        }
                    }
                    out[(((size_t)b * k->n + oc) * oh_n + oh) * ow_n + ow] = s;
                }
            }
        }
    }
}

// Writes the one-layer cfg of a case and parses it as a CPU net.
static network *cr_parse_case(const cr_case *k)
{
    FILE *f = fopen(CR_TMP, "w");
    network *net;
    if (!f) {
        printf("  cannot write %s\n", CR_TMP);
        exit(2);
    }
    fprintf(f,
            "[net]\nbatch=%d\nheight=%d\nwidth=%d\nchannels=%d\nlearning_rate=0.05\nmomentum=0.9\n"
            "decay=0.0005\npolicy=constant\nmax_batches=100\n\n"
            "[convolutional]\nfilters=%d\ngroups=%d\n%s\nactivation=linear\n",
            k->batch, k->h, k->w, k->c, k->n, k->groups, k->keys);
    fclose(f);
    gpu_index = -1;
    net = parse_network_cfg(CR_TMP);
    gpu_index = -1;
    remove(CR_TMP);
    return net;
}

static int cr_geometry(const char *what, const layer *l, const cr_case *k, int out_h, int out_w)
{
    int ok = 1;
#define CR_EQ(field, want)                                                                                   \
    if ((int)(field) != (int)(want)) {                                                                         \
        printf("  %s: %s is %d, expected %d\n", what, #field, (int)(field), (int)(want));                    \
        ok = 0;                                                                                              \
    }
    CR_EQ(l->size_h, k->size_h);
    CR_EQ(l->size_w, k->size_w);
    CR_EQ(l->stride_h, k->stride_h);
    CR_EQ(l->stride_w, k->stride_w);
    CR_EQ(l->pad_h, k->pad_h);
    CR_EQ(l->pad_w, k->pad_w);
    CR_EQ(l->dilation_h, k->dil_h);
    CR_EQ(l->dilation_w, k->dil_w);
    CR_EQ(l->size, k->size_h);
    CR_EQ(l->stride, k->stride_h);
    CR_EQ(l->pad, k->pad_h);
    CR_EQ(l->out_h, out_h);
    CR_EQ(l->out_w, out_w);
    CR_EQ(l->out_c, k->n);
    CR_EQ(l->nweights, k->c / k->groups * k->n * k->size_h * k->size_w);
    if (l->workspace_size != (size_t)out_h * out_w * k->size_h * k->size_w * (k->c / k->groups) * sizeof(float)) {
        printf("  %s: workspace_size is %zu, expected %zu\n", what, l->workspace_size,
               (size_t)out_h * out_w * k->size_h * k->size_w * (k->c / k->groups) * sizeof(float));
        ok = 0;
    }
#undef CR_EQ
    return ok;
}

// Max |a - b| and max |b|.
static double cr_diff(const float *a, const double *b, size_t n, double *max_ref)
{
    double d = 0, m = 0;
    size_t i;
    for (i = 0; i < n; ++i) {
        double e = h_finite(a[i]) ? fabs((double)a[i] - b[i]) : 1e30;
        if (e > d) d = e;
        if (fabs(b[i]) > m) m = fabs(b[i]);
    }
    *max_ref = m;
    return d;
}

static int cr_case_run(const cr_case *k)
{
    network *net = cr_parse_case(k);
    layer *l = &net->layers[0];
    int oh_n = cr_out(k->h, k->size_h, k->stride_h, k->pad_h, k->dil_h);
    int ow_n = cr_out(k->w, k->size_w, k->stride_w, k->pad_w, k->dil_w);
    size_t nin = (size_t)k->batch * k->c * k->h * k->w;
    size_t nout = (size_t)k->batch * k->n * oh_n * ow_n;
    double *ref = malloc(nout * sizeof(double)), d, mx;
    uint32_t s = h_seed(k->name, 0x7007);
    int ok = cr_geometry(k->name, l, k, oh_n, ow_n);
    if (l->outputs * k->batch != (int)nout) {
        printf("  %s: layer holds %d outputs, the oracle %zu\n", k->name, l->outputs * k->batch, nout);
        ok = 0;
    }
    if (ok) {
        h_fill(l->weights, (size_t)l->nweights, s, 1.0f);
        h_fill(l->biases, (size_t)l->n, s + 1, 1.0f);
        h_fill(net->input, nin, s + 2, 1.0f);
        net->train = 0;
        forward_network(net);
        cr_oracle(k, net->input, l->weights, l->biases, ref);
        d = cr_diff(l->output, ref, nout, &mx);
        if (!(mx > 0.5) || !(d <= CR_TOL * mx)) {
            printf("  FAIL %s: max|layer - oracle| %.3e, max|oracle| %.3e (tolerance %.0e of it)\n", k->name, d, mx, CR_TOL);
            ok = 0;
        } else {
            printf("  %-28s out %2d x %-2d  max|layer - oracle| / max|oracle| = %.2e ok\n", k->name, oh_n, ow_n, d / mx);
        }
    }
    free(ref);
    free_network(net);
    return ok;
}

// The hand values: one channel, one filter, weights 1, 10, 100, input 1..6.
// Along w (1x3 kernel, input 1 x 6) and along h (3x1 kernel, input 6 x 1).
static int cr_hand(int along_w)
{
    static const double want[6] = {310, 420, 531, 642, 53, 64};
    const char *what = along_w ? "hand values, 1x3, dilation_w 2, padding_w 2" : "hand values, 3x1, dilation_h 2, padding_h 2";
    cr_case k = {what, 1, 1, along_w ? 1 : 6, along_w ? 6 : 1, 1, 1,
                 along_w ? "size=1\nsize_w=3\nstride=1\ndilation_w=2\npadding_w=2" : "size=3\nsize_w=1\nstride=1\ndilation_h=2\npadding_h=2",
                 along_w ? 1 : 3, along_w ? 3 : 1, 1, 1, along_w ? 0 : 2, along_w ? 2 : 0, along_w ? 1 : 2, along_w ? 2 : 1};
    network *net = cr_parse_case(&k);
    layer *l = &net->layers[0];
    float wt[3] = {1, 10, 100}, bias[1] = {0}, in[6] = {1, 2, 3, 4, 5, 6};
    double ref[6];
    int i, ok = cr_geometry(what, l, &k, along_w ? 1 : 6, along_w ? 6 : 1);
    if (ok) {
        memcpy(l->weights, wt, sizeof wt);
        memcpy(l->biases, bias, sizeof bias);
        memcpy(net->input, in, sizeof in);
        net->train = 0;
        forward_network(net);
        cr_oracle(&k, in, wt, bias, ref);
        for (i = 0; i < 6; ++i) {
            if (ref[i] != want[i] || fabs((double)l->output[i] - want[i]) > 1e-4) {
                printf("  FAIL %s: output %d is %g (oracle %g), expected %g\n", what, i, (double)l->output[i], ref[i], want[i]);
                ok = 0;
            }
        }
        if (ok) printf("  %-28s 310 420 531 642 53 64 from oracle and layer ok\n", along_w ? "hand values along w" : "hand values along h");
    }
    free_network(net);
    return ok;
}

// A cfg of tests/cfg, parsed whole; layer 0 must have the stated geometry.
static int cr_cfg(const char *path, const cr_case *k, int out_h, int out_w)
{
    network *net;
    int ok;
    gpu_index = -1;
    net = parse_network_cfg((char *)path);
    gpu_index = -1;
    ok = cr_geometry(path, &net->layers[0], k, out_h, out_w);
    if (ok) printf("  %-28s parses to %dx%d size, stride %d,%d, pad %d,%d, dilation %d,%d, out %d x %d ok\n", path + 10, k->size_h, k->size_w,
                   k->stride_h, k->stride_w, k->pad_h, k->pad_w, k->dil_h, k->dil_w, out_h, out_w);
    free_network(net);
    return ok;
}

// The text after "# expect: " in a bad cfg.
static int cr_expect(const char *path, char *out, size_t cap)
{
    FILE *f = fopen(path, "r");
    char line[256];
    int found = 0;
    if (!f) return 0;
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "# expect: ", 10)) {
            size_t n = strlen(line + 10);
            while (n && (line[10 + n - 1] == '\n' || line[10 + n - 1] == '\r')) line[10 + --n] = 0;
            snprintf(out, cap, "%s", line + 10);
            found = n > 0;
            break;
        }
    }
    fclose(f);
    return found;
}

// Parses one bad cfg in a child; 1 when it is refused with the expected message.
static int cr_bad_one(const char *path)
{
    char expect[128], buf[65536];
    int fd[2], status = 0, refused;
    size_t len = 0;
    ssize_t got;
    pid_t pid;
    if (!cr_expect(path, expect, sizeof expect)) {
        printf("  FAIL %s: no '# expect:' line\n", path);
        return 0;
    }
    if (pipe(fd) != 0) {
        printf("  FAIL %s: pipe failed\n", path);
        return 0;
    }
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if (pid < 0) {
        printf("  FAIL %s: fork failed\n", path);
        return 0;
    }
    if (pid == 0) {
        struct rlimit rl = {0, 0};
        setrlimit(RLIMIT_CORE, &rl);
        close(fd[0]);
        dup2(fd[1], 2);
        close(fd[1]);
        gpu_index = -1;
        parse_network_cfg((char *)path);
        _exit(0);
    }
    close(fd[1]);
    while (len < sizeof buf - 1 && (got = read(fd[0], buf + len, sizeof buf - 1 - len)) > 0) len += (size_t)got;
    while (read(fd[0], buf, sizeof buf) > 0) {}   // drain, so the child never blocks
    close(fd[0]);
    buf[len] = 0;
    waitpid(pid, &status, 0);
    refused = (WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT) || (WIFEXITED(status) && WEXITSTATUS(status) != 0);
    if (!refused) {
        printf("  FAIL %s: not refused (%s %d)\n", path, WIFSIGNALED(status) ? "signal" : "exit", WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
        return 0;
    }
    if (!strstr(buf, expect)) {
        printf("  FAIL %s: refused, but the message does not contain \"%s\"\n", path, expect);
        return 0;
    }
    printf("  %-34s refused: \"%s\"\n", path + 13, expect);
    return 1;
}

#define CR_MIN_BAD 6

static int cr_bad(int *count)
{
    glob_t g;
    size_t i;
    int ok = 1;
    if (glob("tests/badcfg/*.cfg", 0, 0, &g) != 0) {
        printf("  FAIL: no tests/badcfg/*.cfg\n");
        *count = 0;
        return 0;
    }
    *count = (int)g.gl_pathc;
    for (i = 0; i < g.gl_pathc; ++i) ok &= cr_bad_one(g.gl_pathv[i]);
    if (*count < CR_MIN_BAD) {
        printf("  FAIL: %d bad cfgs found, at least %d expected\n", *count, CR_MIN_BAD);
        ok = 0;
    }
    globfree(&g);
    return ok;
}

// First layer of the cfgs of tests/cfg. conv_dil_mixed and conv_keys are the
// ones the spec states; the golden files of the other rows freeze whatever their
// cfg parses to, so their geometry is pinned here too.
static const struct {
    const char *path;
    cr_case k;
    int out_h, out_w;
} cr_cfgs[] = {
    {"tests/cfg/conv_dil_mixed.cfg",  {"conv_dil_mixed", 2, 3, 10, 16, 4, 1, "", 3, 4, 2, 1, 1, 4, 1, 2}, 5, 18},
    {"tests/cfg/conv_keys.cfg",       {"conv_keys", 1, 3, 20, 20, 2, 1, "", 5, 3, 2, 3, 1, 7, 2, 1}, 7, 11},
    {"tests/cfg/conv_1x7_pw3.cfg",    {"conv_1x7_pw3", 2, 3, 1, 32, 4, 1, "", 1, 7, 1, 1, 0, 3, 1, 1}, 1, 32},
    {"tests/cfg/conv_7x1_ph3.cfg",    {"conv_7x1_ph3", 2, 3, 32, 1, 4, 1, "", 7, 1, 1, 1, 3, 0, 1, 1}, 32, 1},
    {"tests/cfg/conv_dil2_3x3.cfg",   {"conv_dil2_3x3", 2, 3, 12, 12, 4, 1, "", 3, 3, 1, 1, 2, 2, 2, 2}, 12, 12},
    {"tests/cfg/conv_stride_w2.cfg",  {"conv_stride_w2", 2, 3, 1, 33, 4, 1, "", 1, 3, 1, 2, 0, 1, 1, 1}, 1, 17},
    {"tests/cfg/conv_bn_dil_1x7.cfg", {"conv_bn_dil_1x7", 4, 2, 1, 16, 6, 1, "", 1, 7, 1, 1, 0, 6, 1, 2}, 1, 16},
    {"tests/cfg/conv_bn_dil_big.cfg", {"conv_bn_dil_big", 4, 3, 1, 4096, 4, 1, "", 1, 7, 1, 1, 0, 6, 1, 2}, 1, 4096},
};
#define CR_NCFGS ((int)(sizeof cr_cfgs / sizeof cr_cfgs[0]))

int main(void)
{
    int i, bad = 0, nbad = 0;

    printf("oracle, one layer per case\n");
    for (i = 0; i < CR_NCASES; ++i) bad += !cr_case_run(&cr_cases[i]);
    printf("hand values\n");
    bad += !cr_hand(1);
    bad += !cr_hand(0);
    printf("cfg keys\n");
    for (i = 0; i < CR_NCFGS; ++i) bad += !cr_cfg(cr_cfgs[i].path, &cr_cfgs[i].k, cr_cfgs[i].out_h, cr_cfgs[i].out_w);
    printf("bad cfgs\n");
    bad += !cr_bad(&nbad);

    if (bad) {
        printf("convref: FAIL (%d checks)\n", bad);
        return 1;
    }
    printf("convref: PASS (%d oracle cases, 2 hand values, %d cfgs, %d bad cfgs)\n", CR_NCASES, CR_NCFGS, nbad);
    return 0;
}
