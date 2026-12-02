// The ayolo model cfgs and their generator (M2d2, .planmcp/spec-m2d2-model-train.md statements 1 to 7).
//
//   1 table_n     cfg/ayolo-n.cfg: the layer table of spec D14, layer by layer, the block parameter totals, the heads, the committed [net]
//   2 table_all   the four cfgs against the manifest and against D15 (layer counts, parameters, multiply-adds, heads, [proto])
//   3 formulas    the channel and depth formulas of D13 (ceil8, round) give the sequences of D15; the head widths; the DFL arithmetic
//   4b init_bias   the conv key init_bias (main session, after the smoke runs): biases set, RNG untouched, EMA shadow, refusals, the committed class-out convs
//   4 init_scale  the conv key of D6: scaled bits, the RNG sequence, refusals, the committed cfgs, the EMA after parse
//   5 small_net   ayolo-n and ayolo-s-seg at 64 x 64: two train_network steps on a synthetic batch, finite costs, deltas and loss parts
//   6 generator   tools/gen_ayolo_cfg.py (needs PY)
//   7 old_cfgs    tests/truthref.c differs in one line in the M2d2 change (the skip of `ayolo-`)
//
// The oracle below is written from the spec text (D13: the widths, the depths, the C2f and SPPF sequences, the heads; D14: the n table)
// and shares nothing with tools/gen_ayolo_cfg.py. Parameters are counted by this file's own rule (nweights + n + (BN ? n : 0)), never by
// ayt_net_params, which is compared with it. Hand numbers carry their derivation. The nets run on the CPU.
//
// Hand numbers (spec D14, the n net, 640 x 640 input):
//   layer 0   conv 3 -> 16, 3x3, stride 2, BN: weights 3*16*9 = 432, + 16 biases + 16 scales = 464; 16 x 320 x 320; MAC 432 * 320^2 = 44.2 M
//   layer 1   conv 16 -> 32: 16*32*9 = 4608 + 64 = 4672; 32 x 160 x 160; MAC 4608 * 160^2 = 118.0 M
//   layers 2..9 C2f(32, 1, shortcut), c = 16: a 1x1 32 -> 16 (512 + 32 = 544), [route] to the input (copy, 32 ch), b 1x1 (544), two 3x3
//     16 -> 16 (2304 + 32 = 2336 each), [shortcut] from -3, [route] a, b, m1 (48 ch), 1x1 48 -> 32 (1536 + 64 = 1600):
//     544 + 544 + 2336 + 2336 + 1600 = 7360
//   layers 85..94 the head of P3 (64 ch, 80 x 80): [route] 66; box 3x3 64 -> 64 (36864 + 128 = 36992) twice, 1x1 64 -> 4 (256 + 4 = 260, no BN);
//     [route] 66; class 3x3 64 -> 80 (46080 + 160 = 46240), 3x3 80 -> 80 (57600 + 160 = 57760), 1x1 80 -> 80 (6400 + 80 = 6480); [route] 88, 92
//     (84 ch); [detect]: 36992 * 2 + 260 + 46240 + 57760 + 6480 = 184724
#include "harness.h"
#include "ayolo_train.h"
#include "detect_layer.h"
#include "option_list.h"
#include "proto_layer.h"

#include <fcntl.h>
#include <signal.h>
#include <stdarg.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int checks, fails;
static const char *cur = "";
static int finished;

static void bail(void)
{
    if (!finished) {
        printf("FAIL: the program exited before the end (a library call exited)\n");
        fflush(stdout);
        _exit(1);
    }
}

#define CHECK(cond, ...)                              \
    do {                                              \
        ++checks;                                     \
        if (!(cond)) {                                \
            ++fails;                                  \
            printf("FAIL %s: ", cur);                 \
            printf(__VA_ARGS__);                      \
            printf("\n");                             \
        }                                             \
    } while (0)

#define D "obj/aycfg/"

static int can_open(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static char *slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    char *b;
    long n;
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    b = malloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) {
        free(b);
        fclose(f);
        return 0;
    }
    b[n] = 0;
    fclose(f);
    if (len) *len = (size_t)n;
    return b;
}

static void put(const char *path, const char *text)
{
    FILE *f = fopen(path, "wb");
    if (!f) {
        printf("FAIL: cannot write %s\n", path);
        exit(2);
    }
    fputs(text, f);
    fclose(f);
}

// rand_normal (src/utils.c) keeps the second Box-Muller value across calls, so a parse that drew an odd number of normals leaves a value
// that would become the first weight of the next parse, whatever its seed: drop a pending one. (n0 = the first value the generator gives
// from seed 123 with nothing pending.)
static void fresh_rng(void)
{
    double r1, r2;
    float n0, v;
    srand(123);
    r1 = rand() / (double)RAND_MAX;
    if (r1 < 1e-100) r1 = 1e-100;
    r1 = -2 * log(r1);
    r2 = rand() / (double)RAND_MAX * (double)6.2831853071795864769252866f;
    n0 = (float)(sqrt(r1) * cos(r2));
    srand(123);
    v = rand_normal();
    if (fabsf(v - n0) < 1e-5f) rand_normal();   // v was drawn now: its partner is pending
}

// parse_network_cfg with its layer table sent to /dev/null; the file must exist (file_error exits with status 0)
static network *parse_quiet(const char *path)
{
    int save, fd;
    network *net;
    if (!can_open(path)) return 0;
    fflush(stderr);
    save = dup(2);
    fd = open("/dev/null", O_WRONLY);
    dup2(fd, 2);
    close(fd);
    net = parse_network_cfg((char *)path);
    fflush(stderr);
    dup2(save, 2);
    close(save);
    return net;
}

// a copy of src with the key=value lines of the [net] section replaced; returns how many keys were replaced
static int edit_net(const char *src, const char *dst, int nkv, const char *const *kv)
{
    FILE *in = fopen(src, "r"), *out;
    char line[4096];
    int in_net = 0, done = 0, j;
    if (!in) return -1;
    out = fopen(dst, "w");
    if (!out) {
        fclose(in);
        return -1;
    }
    while (fgets(line, sizeof line, in)) {
        if (line[0] == '[') in_net = strncmp(line, "[net]", 5) == 0;
        if (in_net) {
            for (j = 0; j < nkv; ++j) {
                size_t kl = strchr(kv[j], '=') - kv[j];
                if (strncmp(line, kv[j], kl) == 0 && line[kl] == '=') {
                    fprintf(out, "%s\n", kv[j]);
                    ++done;
                    goto next;
                }
            }
        }
        fputs(line, out);
    next:;
    }
    fclose(in);
    fclose(out);
    return done;
}

// ---------------------------------------------------------------- the oracle: spec D13 as code
typedef struct {
    int type, c, h, w;      // type, output
    int nin, in[8];         // [route]: absolute inputs
    int from;               // [shortcut]: absolute index of the skip
    int size, stride, filters, bn;
    long params;            // trainable parameters of a convolution
    double macs;            // multiply-adds of a convolution
} ex_t;

static ex_t EX[256];
static int EXN, ex_c0, ex_h0, ex_w0;

static void ex_prev(int *c, int *h, int *w)
{
    if (EXN) {
        *c = EX[EXN - 1].c;
        *h = EX[EXN - 1].h;
        *w = EX[EXN - 1].w;
    } else {
        *c = ex_c0;
        *h = ex_h0;
        *w = ex_w0;
    }
}

static int ex_conv(int filters, int size, int stride, int bn)
{
    ex_t *e = &EX[EXN];
    int c, h, w, pad = size / 2;
    ex_prev(&c, &h, &w);
    memset(e, 0, sizeof *e);
    e->type = CONVOLUTIONAL;
    e->filters = filters;
    e->size = size;
    e->stride = stride;
    e->bn = bn;
    e->c = filters;
    e->h = (h + 2 * pad - size) / stride + 1;
    e->w = (w + 2 * pad - size) / stride + 1;
    e->params = (long)c * filters * size * size + filters + (bn ? filters : 0);
    e->macs = (double)c * filters * size * size * (double)e->h * (double)e->w;
    return EXN++;
}

static int ex_route(int n, const int *idx)
{
    ex_t *e = &EX[EXN];
    int k;
    memset(e, 0, sizeof *e);
    e->type = ROUTE;
    e->nin = n;
    for (k = 0; k < n; ++k) {
        e->in[k] = idx[k];
        e->c += EX[idx[k]].c;
    }
    e->h = EX[idx[0]].h;
    e->w = EX[idx[0]].w;
    return EXN++;
}

static int ex_same(int type)
{
    ex_t *e = &EX[EXN];
    int c, h, w;
    ex_prev(&c, &h, &w);
    memset(e, 0, sizeof *e);
    e->type = type;
    e->c = c;
    e->h = h;
    e->w = w;
    return EXN++;
}

static int ex_up(void)
{
    int i = ex_same(UPSAMPLE);
    EX[i].h *= 2;
    EX[i].w *= 2;
    EX[i].stride = 2;
    return i;
}

static int ex_pool(void)
{
    int i = ex_same(MAXPOOL);
    EX[i].size = 5;
    EX[i].stride = 1;
    return i;
}

static int ex_short(void)
{
    int i = ex_same(SHORTCUT);
    EX[i].from = i - 3;
    return i;
}

// D13: c = c2/2, in = the previous layer: a, [route] in, b, k bottlenecks (two 3x3 convs, [shortcut] from -3 when sc), [route] a b m1..mk, 1x1 c2
static int ex_c2f(int c2, int k, int sc)
{
    int c = c2 / 2, in = EXN - 1, a, b, i, m[64], nm = 0;
    a = ex_conv(c, 1, 1, 1);
    ex_route(1, &in);
    b = ex_conv(c, 1, 1, 1);
    m[nm++] = a;
    m[nm++] = b;
    for (i = 0; i < k; ++i) {
        int last;
        ex_conv(c, 3, 1, 1);
        last = ex_conv(c, 3, 1, 1);
        if (sc) last = ex_short();
        m[nm++] = last;
    }
    ex_route(nm, m);
    return ex_conv(c2, 1, 1, 1);
}

// D13: c = c1/2; 1x1 c, three maxpools 5/1, [route] conv and pools, 1x1 c2
static int ex_sppf(int c2)
{
    int c1 = EX[EXN - 1].c, c = c1 / 2, r[4];
    r[0] = ex_conv(c, 1, 1, 1);
    r[1] = ex_pool();
    r[2] = ex_pool();
    r[3] = ex_pool();
    ex_route(4, r);
    return ex_conv(c2, 1, 1, 1);
}

static int ex_ceil8(double x) { return (int)ceil(x / 8.0) * 8; }
static int ex_ch(int c, double wm, int maxch) { return ex_ceil8((c < maxch ? c : maxch) * wm); }
static int ex_dep(int k, double d)
{
    int r = (int)floor(k * d + 0.5);
    return r < 1 ? 1 : r;
}

typedef struct {
    int ch64, ch128, ch256, ch512, ch1024, dep3, dep6, c2, c3, c4, npr;
    int heads[3], proto;
} ex_info;

static ex_info ex_build(int W, double d, double wm, int maxch, int classes, int seg)
{
    ex_info I;
    int b3, b4, b5, h4, p3, p4, p5, up, cv, idx[4], lvl, f[3];
    memset(&I, 0, sizeof I);
    I.ch64 = ex_ch(64, wm, maxch);
    I.ch128 = ex_ch(128, wm, maxch);
    I.ch256 = ex_ch(256, wm, maxch);
    I.ch512 = ex_ch(512, wm, maxch);
    I.ch1024 = ex_ch(1024, wm, maxch);
    I.dep3 = ex_dep(3, d);
    I.dep6 = ex_dep(6, d);
    I.c2 = I.ch256 / 4 > 64 ? I.ch256 / 4 : 64;
    if (I.c2 < 16) I.c2 = 16;
    I.c3 = I.ch256 > 80 ? I.ch256 : 80;
    I.c4 = I.ch256 / 4 > 32 ? I.ch256 / 4 : 32;
    I.npr = I.ch256;
    EXN = 0;
    ex_c0 = 3;
    ex_h0 = W;
    ex_w0 = W;
    ex_conv(I.ch64, 3, 2, 1);
    ex_conv(I.ch128, 3, 2, 1);
    ex_c2f(I.ch128, I.dep3, 1);
    ex_conv(I.ch256, 3, 2, 1);
    b3 = ex_c2f(I.ch256, I.dep6, 1);
    ex_conv(I.ch512, 3, 2, 1);
    b4 = ex_c2f(I.ch512, I.dep6, 1);
    ex_conv(I.ch1024, 3, 2, 1);
    ex_c2f(I.ch1024, I.dep3, 1);
    b5 = ex_sppf(I.ch1024);
    up = ex_up();
    idx[0] = up;
    idx[1] = b4;
    ex_route(2, idx);
    h4 = ex_c2f(I.ch512, I.dep3, 0);
    up = ex_up();
    idx[0] = up;
    idx[1] = b3;
    ex_route(2, idx);
    p3 = ex_c2f(I.ch256, I.dep3, 0);
    cv = ex_conv(I.ch256, 3, 2, 1);
    idx[0] = cv;
    idx[1] = h4;
    ex_route(2, idx);
    p4 = ex_c2f(I.ch512, I.dep3, 0);
    cv = ex_conv(I.ch512, 3, 2, 1);
    idx[0] = cv;
    idx[1] = b5;
    ex_route(2, idx);
    p5 = ex_c2f(I.ch1024, I.dep3, 0);
    f[0] = p3;
    f[1] = p4;
    f[2] = p5;
    I.proto = -1;
    if (seg) {
        ex_route(1, &p3);
        ex_conv(I.npr, 3, 1, 1);
        ex_up();
        ex_conv(I.npr, 3, 1, 1);
        ex_conv(32, 1, 1, 1);
        I.proto = ex_same(PROTO);
    }
    for (lvl = 0; lvl < 3; ++lvl) {
        int box, cls, mask = 0, r[3], nr = 0, dt;
        ex_route(1, &f[lvl]);
        ex_conv(I.c2, 3, 1, 1);
        ex_conv(I.c2, 3, 1, 1);
        box = ex_conv(4, 1, 1, 0);
        ex_route(1, &f[lvl]);
        ex_conv(I.c3, 3, 1, 1);
        ex_conv(I.c3, 3, 1, 1);
        cls = ex_conv(classes, 1, 1, 0);
        if (seg) {
            ex_route(1, &f[lvl]);
            ex_conv(I.c4, 3, 1, 1);
            ex_conv(I.c4, 3, 1, 1);
            mask = ex_conv(32, 1, 1, 0);
        }
        r[nr++] = box;
        r[nr++] = cls;
        if (seg) r[nr++] = mask;
        ex_route(nr, r);
        dt = ex_same(DETECT);
        EX[dt].c = 4 + classes + (seg ? 32 : 0);
        I.heads[lvl] = dt;
    }
    return I;
}

// the windows of spec D4
static void window(int lvl, float *lo, float *hi)
{
    *lo = lvl == 0 ? 0.f : (lvl == 1 ? 64.f : 128.f);
    *hi = lvl == 0 ? 64.f : (lvl == 1 ? 128.f : 1e9f);
}

static long count_params(const layer *l) { return (long)l->nweights + l->n + (l->batch_normalize ? l->n : 0); }

// the parsed net against EX, layer by layer
static int check_net(const char *tag, network *net, const ex_info *I, int classes, int max, int seg)
{
    int i, lvl, bad = 0;
    CHECK(net->n == EXN, "%s: %d layers, the oracle has %d", tag, net->n, EXN);
    if (net->n != EXN) return 1;
    for (i = 0; i < net->n; ++i) {
        const layer *l = &net->layers[i];
        const ex_t *e = &EX[i];
        int before = fails;
        CHECK(l->type == e->type, "%s layer %d: type %d, expected %d", tag, i, (int)l->type, e->type);
        CHECK(l->out_c == e->c && l->out_h == e->h && l->out_w == e->w, "%s layer %d: output %dx%dx%d, expected %dx%dx%d", tag, i, l->out_c, l->out_h, l->out_w, e->c, e->h, e->w);
        if (l->type == e->type) {
            if (e->type == CONVOLUTIONAL) {
                CHECK(l->n == e->filters && l->size_h == e->size && l->size_w == e->size && l->stride_h == e->stride && l->stride_w == e->stride, "%s layer %d: conv geometry", tag, i);
                CHECK(l->pad_h == e->size / 2 && l->pad_w == e->size / 2 && l->groups == 1, "%s layer %d: conv padding %d, groups %d", tag, i, l->pad_h, l->groups);
                CHECK(l->batch_normalize == e->bn, "%s layer %d: batch_normalize %d, expected %d", tag, i, l->batch_normalize, e->bn);
                CHECK(l->activation == (e->bn ? SILU : LINEAR), "%s layer %d: activation %d", tag, i, (int)l->activation);
                CHECK(count_params(l) == e->params, "%s layer %d: %ld parameters, expected %ld", tag, i, count_params(l), e->params);
            } else if (e->type == ROUTE) {
                int k;
                CHECK(l->n == e->nin, "%s layer %d: route of %d layers, expected %d", tag, i, l->n, e->nin);
                if (l->n == e->nin)
                    for (k = 0; k < e->nin; ++k) CHECK(l->input_layers[k] == e->in[k], "%s layer %d: route input %d is %d, expected %d", tag, i, k, l->input_layers[k], e->in[k]);
            } else if (e->type == SHORTCUT) {
                CHECK(l->index == e->from, "%s layer %d: shortcut skips from %d, expected %d (from=-3)", tag, i, l->index, e->from);
                CHECK(l->activation == LINEAR, "%s layer %d: shortcut activation %d", tag, i, (int)l->activation);
            } else if (e->type == MAXPOOL) {
                CHECK(l->size == 5 && l->stride == 1 && l->out_w == l->w && l->out_h == l->h, "%s layer %d: maxpool size %d stride %d, %dx%d to %dx%d", tag, i, l->size, l->stride, l->w, l->h, l->out_w, l->out_h);
            } else if (e->type == UPSAMPLE) {
                CHECK(l->stride == 2, "%s layer %d: upsample stride %d", tag, i, l->stride);
            }
        }
        if (fails != before) ++bad;
    }
    for (lvl = 0; lvl < 3; ++lvl) {
        const layer *l = &net->layers[I->heads[lvl]];
        float lo, hi;
        window(lvl, &lo, &hi);
        CHECK(l->type == DETECT && l->classes == classes && l->max_boxes == max && l->truth_block == 0, "%s head %d: classes %d max %d truth_block %d", tag, lvl, l->classes, l->max_boxes, l->truth_block);
        CHECK(l->min_side == lo && l->max_side == hi, "%s head %d: window [%g, %g), expected [%g, %g)", tag, lvl, (double)l->min_side, (double)l->max_side, (double)lo, (double)hi);
        CHECK(l->mask_n == (seg ? 32 : 0) && (!seg || l->proto_layer == I->proto), "%s head %d: mask %d proto %d", tag, lvl, l->mask_n, l->proto_layer);
    }
    return bad;
}

static long net_params(network *net)
{
    long p = 0;
    int i;
    for (i = 0; i < net->n; ++i)
        if (net->layers[i].type == CONVOLUTIONAL) p += count_params(&net->layers[i]);
    return p;
}

static double net_macs(network *net)
{
    double m = 0;
    int i;
    for (i = 0; i < net->n; ++i) {
        const layer *l = &net->layers[i];
        if (l->type == CONVOLUTIONAL) m += (double)l->nweights * l->out_h * l->out_w;
    }
    return m;
}

static int net_convs(network *net)
{
    int c = 0, i;
    for (i = 0; i < net->n; ++i) c += net->layers[i].type == CONVOLUTIONAL;
    return c;
}

// the cfg of a net copy under obj/aycfg/: batch 1, subdivisions 1 (and the extra keys)
static network *parse_copy(const char *name, int nkv, const char *const *kv)
{
    char src[128], dst[160];
    snprintf(src, sizeof src, "cfg/%s.cfg", name);
    snprintf(dst, sizeof dst, D "%s.cfg", name);
    if (!can_open(src)) return 0;
    if (edit_net(src, dst, nkv, kv) != nkv) return 0;
    return parse_quiet(dst);
}

// ---------------------------------------------------------------- 1 table_n
// spec D14: block first/last layer, trainable parameters, multiply-adds in millions (rounded)
static const struct { int a, b; long p; int mmac; } n_blocks[] = {
    {0, 0, 464, 44},       {1, 1, 4672, 118},      {2, 9, 7360, 184},      {10, 10, 18560, 118},    {11, 21, 49664, 315},
    {22, 22, 73984, 118},  {23, 33, 197632, 315},  {34, 34, 295424, 118},  {35, 42, 460288, 184},   {43, 48, 164608, 66},
    {49, 50, 0, 0},        {51, 57, 148224, 236},  {58, 59, 0, 0},         {60, 66, 37248, 236},    {67, 67, 36992, 59},
    {68, 68, 0, 0},        {69, 75, 123648, 197},  {76, 76, 147712, 59},   {77, 77, 0, 0},          {78, 84, 493056, 197},
    {85, 94, 184724, 1178}, {95, 104, 267668, 427}, {105, 114, 433556, 173},
};

typedef struct {
    char *type;
    list *options;
} ay_section;

static void stmt1_table_n(void)
{
    static const char *kv[2] = {"batch=1", "subdivisions=1"};
    network *net;
    ex_info I;
    size_t b;
    cur = "table_n";
    I = ex_build(640, .33, .25, 1024, 80, 0);
    net = parse_copy("ayolo-n", 2, kv);
    CHECK(net != 0, "cfg/ayolo-n.cfg cannot be opened or edited (run tools/gen_ayolo_cfg.py)");
    if (net) {
        int i, convs = net_convs(net);
        check_net("n", net, &I, 80, 160, 0);
        CHECK(net->n == 115 && convs == 71, "n: %d layers, %d convs, expected 115 and 71", net->n, convs);
        for (b = 0; b < sizeof n_blocks / sizeof n_blocks[0]; ++b) {
            long p = 0;
            double m = 0;
            for (i = n_blocks[b].a; i <= n_blocks[b].b && i < net->n; ++i) {
                const layer *l = &net->layers[i];
                if (l->type != CONVOLUTIONAL) continue;
                p += count_params(l);
                m += (double)l->nweights * l->out_h * l->out_w;
            }
            CHECK(p == n_blocks[b].p, "n: layers %d-%d hold %ld parameters, spec D14 says %ld", n_blocks[b].a, n_blocks[b].b, p, n_blocks[b].p);
            CHECK(fabs(m / 1e6 - n_blocks[b].mmac) <= 0.51, "n: layers %d-%d are %.2f MMAC, spec D14 says %d", n_blocks[b].a, n_blocks[b].b, m / 1e6, n_blocks[b].mmac);
        }
        CHECK(net_params(net) == 3145484, "n: %ld parameters, spec D14 says 3145484", net_params(net));
        CHECK(net_macs(net) == 4339200000.0, "n: %.0f multiply-adds, spec D14 says 4339200000", net_macs(net));
        CHECK(fabs(2 * net_macs(net) / 1e9 - 8.6784) < 1e-9, "n: %.6f GFLOPs, spec D14 says 8.6784", 2 * net_macs(net) / 1e9);
        CHECK(net->truths == 800 && net->truth_blocks == 1, "n: truths %d in %d blocks, expected 800 in 1", net->truths, net->truth_blocks);
        CHECK(net->layers[94].out_c == 84 && net->layers[94].out_h == 80 && net->layers[104].out_h == 40 && net->layers[114].out_h == 20, "n: head sizes");
        free_network(net);
    }
    // the committed [net] section (batch 64; parsing it at batch 64 would take gigabytes): read as text
    {
        list *sections = can_open("cfg/ayolo-n.cfg") ? read_cfg("cfg/ayolo-n.cfg") : 0;
        CHECK(sections != 0, "cfg/ayolo-n.cfg cannot be read");
        if (sections && sections->front) {
            list *o = ((ay_section *)sections->front->val)->options;
            char *s;
            CHECK(strcmp(((ay_section *)sections->front->val)->type, "[net]") == 0, "the first section is not [net]");
#define NETKEY(key, want)                                                                        \
    do {                                                                                         \
        s = option_find(o, key);                                                                 \
        CHECK(s && fabs(atof(s) - (want)) <= 1e-12, "[net] %s is %s, spec D16 says %g", key, s ? s : "missing", (double)(want)); \
    } while (0)
            NETKEY("batch", 64);
            NETKEY("subdivisions", 1);
            NETKEY("width", 640);
            NETKEY("height", 640);
            NETKEY("channels", 3);
            NETKEY("adamw", 1);
            NETKEY("learning_rate", 0.001);
            NETKEY("decay", 0.01);
            NETKEY("B1", 0.9);
            NETKEY("B2", 0.999);
            NETKEY("power", 1);
            NETKEY("burn_in", 5000);
            NETKEY("min_lr", 0.00001);
            NETKEY("max_batches", 185000);
            NETKEY("grad_norm_clip", 10);
            NETKEY("ema", 0.9999);
#undef NETKEY
            s = option_find(o, "policy");
            CHECK(s && strcmp(s, "cosine") == 0, "[net] policy is %s, spec D16 says cosine", s ? s : "missing");
            CHECK(!option_find(o, "momentum") && !option_find(o, "angle") && !option_find(o, "hue"), "[net] has a momentum, angle or hue key (spec D16: none)");
        }
    }
}

// ---------------------------------------------------------------- 2 table_all
typedef struct {
    const char *name;
    double d, wm;
    int maxch, seg, layers, convs;
    long params;
    double macs;
    int heads[3], proto;
} net_row;

static const net_row rows[4] = {
    {"ayolo-n", .33, .25, 1024, 0, 115, 71, 3145484L, 4339200000.0, {94, 104, 114}, -1},
    {"ayolo-s", .33, .50, 1024, 0, 115, 71, 11154844L, 14268518400.0, {94, 104, 114}, -1},
    {"ayolo-m", .67, .75, 768, 0, 141, 91, 25890924L, 39435571200.0, {120, 130, 140}, -1},
    {"ayolo-s-seg", .33, .50, 1024, 1, 133, 83, 11743676L, 19590860800.0, {104, 118, 132}, 90},
};

static void stmt2_table_all(void)
{
    static const char *kv[2] = {"batch=1", "subdivisions=1"};
    char *man = slurp("tests/golden/ayolo_manifest.txt", 0);
    int r, k;
    cur = "table_all";
    CHECK(man != 0, "tests/golden/ayolo_manifest.txt cannot be read");
    for (r = 0; r < 4; ++r) {
        const net_row *R = &rows[r];
        ex_info I = ex_build(640, R->d, R->wm, R->maxch, 80, R->seg);
        network *net = parse_copy(R->name, 2, kv);
        CHECK(net != 0, "cfg/%s.cfg cannot be opened or edited", R->name);
        CHECK(EXN == R->layers, "%s: the oracle has %d layers, spec D15 says %d", R->name, EXN, R->layers);
        if (!net) continue;
        check_net(R->name, net, &I, 80, 160, R->seg);
        CHECK(net->n == R->layers && net_convs(net) == R->convs, "%s: %d layers, %d convs, spec D15 says %d and %d", R->name, net->n, net_convs(net), R->layers, R->convs);
        CHECK(net_params(net) == R->params, "%s: %ld parameters, spec D15 says %ld", R->name, net_params(net), R->params);
        CHECK(net_macs(net) == R->macs, "%s: %.0f multiply-adds, spec D15 says %.0f", R->name, net_macs(net), R->macs);
        for (k = 0; k < 3 && R->layers == net->n; ++k) CHECK(net->layers[R->heads[k]].type == DETECT, "%s: layer %d is not a [detect]", R->name, R->heads[k]);
        if (R->seg) {
            const layer *p = &net->layers[90];
            CHECK(p->type == PROTO && p->out_c == 32 && p->out_h == 160 && p->out_w == 160, "%s: layer 90 is not the [proto] of 32x160x160", R->name);
            for (k = 0; k < 3; ++k) {
                const layer *h = &net->layers[R->heads[k]];
                CHECK(h->mask_n == 32 && h->proto_layer == 90 && h->out_c == 116, "%s head %d: mask %d proto %d channels %d, expected 32, 90, 116", R->name, k, h->mask_n, h->proto_layer, h->out_c);
            }
            CHECK(net->truths == 26400 && net->truth_blocks == 2, "%s: truths %d in %d blocks, expected 26400 in 2 (800 + 160*160)", R->name, net->truths, net->truth_blocks);
            CHECK(net->layers[90].truth_offset == 800 && net->layers[R->heads[0]].truth_offset == 0, "%s: [proto] reads from %d, the heads from %d; the rule ay_plane_first = proto offset < head offset must give 0", R->name, net->layers[90].truth_offset, net->layers[R->heads[0]].truth_offset);
        } else {
            int i, protos = 0;
            for (i = 0; i < net->n; ++i) protos += net->layers[i].type == PROTO;
            CHECK(protos == 0 && net->truths == 800 && net->truth_blocks == 1, "%s: %d [proto], truths %d in %d blocks", R->name, protos, net->truths, net->truth_blocks);
        }
        // the manifest line, from the parsed net (batch-independent)
        if (man) {
            char want[512], hd[128] = "", pr[64] = "none", *line, *eol;
            int i;
            for (i = 0; i < 3; ++i) {
                char one[64];
                const layer *h = &net->layers[R->heads[i]];
                snprintf(one, sizeof one, "%s%dx%dx%d", i ? "," : "", h->out_c, h->out_h, h->out_w);
                strcat(hd, one);
            }
            if (R->seg) snprintf(pr, sizeof pr, "%dx%dx%d", net->layers[90].out_c, net->layers[90].out_h, net->layers[90].out_w);
            snprintf(want, sizeof want, "%s layers=%d convs=%d params=%ld macs=%.0f heads=%s proto=%s truths=%d", R->name, net->n, net_convs(net), net_params(net), net_macs(net), hd, pr, net->truths);
            line = strstr(man, R->name);
            while (line && !(line == man || line[-1] == '\n')) line = strstr(line + 1, R->name);
            CHECK(line != 0, "the manifest has no line for %s", R->name);
            if (line) {
                eol = strchr(line, '\n');
                CHECK(strncmp(line, want, strlen(want)) == 0 && (eol ? (size_t)(eol - line) == strlen(want) : line[strlen(want)] == 0), "manifest line differs:\n  have %.*s\n  want %s", eol ? (int)(eol - line) : 200, line, want);
            }
        }
        // absolute indices everywhere (D13): no [route] counts back, every [detect] names its [proto] by number
        {
            char path[96];
            list *sections;
            node *nd;
            snprintf(path, sizeof path, "cfg/%s.cfg", R->name);
            sections = can_open(path) ? read_cfg(path) : 0;
            CHECK(sections != 0, "%s cannot be read", path);
            for (nd = sections ? sections->front : 0; nd; nd = nd->next) {
                ay_section *sec = nd->val;
                if (!strcmp(sec->type, "[route]")) {
                    char *v = option_find(sec->options, "layers");
                    CHECK(v && !strchr(v, '-'), "%s: a [route] with relative layers=%s", R->name, v ? v : "(none)");
                } else if (!strcmp(sec->type, "[detect]")) {
                    char *v = option_find(sec->options, "proto");
                    if (R->seg) CHECK(v && !strcmp(v, "90"), "%s: [detect] proto=%s, spec D15 says 90", R->name, v ? v : "(none)");
                    else CHECK(!v, "%s: a box net names a proto", R->name);
                }
            }
        }
        // ayt_net_params and ayt_net_gflops against this file's counters
        CHECK(fabs(ayt_net_params(net) - (double)net_params(net)) <= 1e-9 * (double)net_params(net), "%s: ayt_net_params %.0f, counter %ld", R->name, ayt_net_params(net), net_params(net));
        CHECK(fabs(ayt_net_gflops(net) - 2 * net_macs(net) / 1e9) <= 1e-9 * 2 * net_macs(net) / 1e9, "%s: ayt_net_gflops %.6f, counter %.6f", R->name, ayt_net_gflops(net), 2 * net_macs(net) / 1e9);
        free_network(net);
    }
    free(man);
}

// ---------------------------------------------------------------- 3 formulas
// the bottleneck count of every C2f of the parsed net before the heads: a concat [route] of 2 + k inputs (the SPPF route reads max-pools)
static int c2f_counts(network *net, int first_head_route, int *counts)
{
    int i, nc = 0;
    for (i = 0; i < first_head_route && i < net->n; ++i) {
        const layer *l = &net->layers[i];
        if (l->type != ROUTE || l->n < 3 || net->layers[l->input_layers[1]].type == MAXPOOL) continue;
        counts[nc++] = l->n - 2;
    }
    return nc;
}

static void stmt3_formulas(void)
{
    static const char *kv[2] = {"batch=1", "subdivisions=1"};
    static const struct { const char *name; double d, wm; int maxch; int st[5]; int bott[8]; int c3; } F[2] = {
        {"ayolo-s", .33, .50, 1024, {32, 64, 128, 256, 512}, {1, 2, 2, 1, 1, 1, 1, 1}, 128},
        {"ayolo-m", .67, .75, 768, {48, 96, 192, 384, 576}, {2, 4, 4, 2, 2, 2, 2, 2}, 192},
    };
    int f, k;
    cur = "formulas";
    for (f = 0; f < 2; ++f) {
        ex_info I = ex_build(640, F[f].d, F[f].wm, F[f].maxch, 80, 0);
        int st[5] = {I.ch64, I.ch128, I.ch256, I.ch512, I.ch1024};
        network *net = parse_copy(F[f].name, 2, kv);
        for (k = 0; k < 5; ++k) CHECK(st[k] == F[f].st[k], "%s: the formula gives %d for stage %d, spec D15 says %d", F[f].name, st[k], k, F[f].st[k]);
        CHECK(I.dep3 == F[f].bott[0] && I.dep6 == F[f].bott[1], "%s: depths %d and %d, spec D15 says %d and %d", F[f].name, I.dep3, I.dep6, F[f].bott[0], F[f].bott[1]);
        CHECK(I.c2 == 64 && I.c3 == F[f].c3, "%s: c2 %d c3 %d, expected 64 and %d", F[f].name, I.c2, I.c3, F[f].c3);
        CHECK(net != 0, "cfg/%s.cfg cannot be opened or edited", F[f].name);
        if (!net) continue;
        {
            // the first conv of each backbone stage: the five stride-2 3x3 convs from the input
            int i, found = 0, stages[5];
            int counts[16], nc;
            for (i = 0; i < net->n && found < 5; ++i) {
                const layer *l = &net->layers[i];
                if (l->type == CONVOLUTIONAL && l->size_h == 3 && l->stride_h == 2) stages[found++] = l->n;
            }
            CHECK(found == 5, "%s: %d stride-2 convs in the backbone", F[f].name, found);
            for (k = 0; k < found; ++k) CHECK(stages[k] == F[f].st[k], "%s: backbone stage %d has %d channels, spec D15 says %d", F[f].name, k, stages[k], F[f].st[k]);
            nc = c2f_counts(net, I.heads[0] - 9, counts);
            CHECK(nc == 8, "%s: %d C2f blocks before the heads, expected 8", F[f].name, nc);
            for (k = 0; k < nc && k < 8; ++k) CHECK(counts[k] == F[f].bott[k], "%s: C2f %d has %d bottlenecks, spec D15 says %d", F[f].name, k, counts[k], F[f].bott[k]);
        }
        // heads: c2 = 64 for the box branch, c3 for the class branch: the convs 8, 7 and 4, 3 layers before each [detect]
        for (k = 0; k < 3; ++k) {
            int hd = I.heads[k];
            if (hd >= net->n) continue;
            CHECK(net->layers[hd - 8].n == 64 && net->layers[hd - 7].n == 64, "%s head %d: box convs %d %d, c2 is 64", F[f].name, k, net->layers[hd - 8].n, net->layers[hd - 7].n);
            CHECK(net->layers[hd - 4].n == F[f].c3 && net->layers[hd - 3].n == F[f].c3, "%s head %d: class convs %d %d, c3 is %d", F[f].name, k, net->layers[hd - 4].n, net->layers[hd - 3].n, F[f].c3);
        }
        free_network(net);
    }
    // the mask branch of the committed s-seg: c4 = 32; by arithmetic c4 = max(P3/4, 32) is 32, 32, 48 for n, s, m
    {
        ex_info In = ex_build(640, .33, .25, 1024, 80, 1), Is = ex_build(640, .33, .50, 1024, 80, 1), Im = ex_build(640, .67, .75, 768, 80, 1);
        network *net = parse_copy("ayolo-s-seg", 2, kv);
        CHECK(In.c4 == 32 && Is.c4 == 32 && Im.c4 == 48, "c4: %d %d %d, expected 32 32 48", In.c4, Is.c4, Im.c4);
        CHECK(net != 0, "cfg/ayolo-s-seg.cfg cannot be opened or edited");
        if (net && net->n == 133) {
            int hd = rows[3].heads[0];
            // a seg head is 14 layers: route, box convs x3, route, class convs x3, route, mask convs x3, route, detect
            CHECK(net->layers[hd - 4].n == 32 && net->layers[hd - 3].n == 32 && net->layers[hd - 2].n == 32, "s-seg: the mask branch convs of head 0 have %d, %d and %d filters (c4 = 32, mask-out 32)", net->layers[hd - 4].n, net->layers[hd - 3].n, net->layers[hd - 2].n);
        }
        if (net) free_network(net);
    }
    // DFL arithmetic: a 64-channel box output (reg_max 16) in place of 4 adds 64*64 + 64 - (64*4 + 4) = 3900 per level; 3 levels
    {
        long dfl = 3 * (64L * 64 + 64 - (64 * 4 + 4));
        static const long ours[3] = {3145484L, 11154844L, 25890924L}, ultra[3] = {3157200L, 11166560L, 25902640L}, dflp[3] = {3157184L, 11166544L, 25902624L};
        CHECK(dfl == 11700, "3 x 3900 is %ld", dfl);
        for (k = 0; k < 3; ++k) {
            CHECK(ours[k] + dfl == dflp[k], "%ld + %ld is not %ld", ours[k], dfl, dflp[k]);
            CHECK(ultra[k] - dflp[k] == 16, "ultralytics' total is %ld above the DFL count, the fixed DFL weights are 16", ultra[k] - dflp[k]);
        }
    }
}

static int bits_equal(const float *a, const float *b, size_t n);
static int refused(const char *cfg, const char *msg);

// ---------------------------------------------------------------- 4b init_bias (amendment of the main session after the smoke runs)
static void write_bias_cfg(const char *path, const char *extra)
{
    char t[2048];
    snprintf(t, sizeof t,
             "[net]\nbatch=1\nheight=8\nwidth=8\nchannels=3\nlearning_rate=0.001\npolicy=constant\nmax_batches=10\nema=0.9\n\n"
             "[convolutional]\nfilters=4\nsize=3\nstride=1\npad=1\nactivation=linear\n\n"
             "[convolutional]\nfilters=5\nsize=1\nstride=1\npad=0\nactivation=linear\n%s\n\n"
             "[convolutional]\nfilters=6\nsize=3\nstride=1\npad=1\nactivation=linear\n",
             extra);
    put(path, t);
}

static void stmt4b_init_bias(void)
{
    static const char *bad[9] = {"nan", "inf", "abc", "0x1p3", "1e999", "-", "--1", "1.5.5", "1e"};
    network *a, *b;
    int i, k;
    cur = "init_bias";
    mkdir("obj", 0777);
    mkdir(D, 0777);
    write_bias_cfg(D "ib_plain.cfg", "");
    write_bias_cfg(D "ib_set.cfg", "init_bias=-11.5366");
    fresh_rng();
    srand(7);
    a = parse_quiet(D "ib_plain.cfg");
    fresh_rng();
    srand(7);
    b = parse_quiet(D "ib_set.cfg");
    if (a && b) {
        float want = -11.5366f;
        for (k = 0; k < 3; ++k) {
            int z = 1, w = 1;
            for (i = 0; i < a->layers[k].n; ++i) {
                z = z && a->layers[k].biases[i] == 0;
                w = w && memcmp(&b->layers[k].biases[i], k == 1 ? &want : &a->layers[k].biases[i], sizeof want) == 0;
            }
            CHECK(z, "layer %d: the biases without the key are not 0", k);
            CHECK(w, "layer %d: the biases with init_bias on layer 1 are not %s", k, k == 1 ? "-11.5366 everywhere" : "0");
            CHECK(bits_equal(a->layers[k].weights, b->layers[k].weights, a->layers[k].nweights), "layer %d: init_bias moved the weights (the RNG sequence)", k);
        }
        // the shadow of the EMA (made after the parse) starts at the biases of the layer
        {
            layer_tensor t[LAYER_TENSOR_MAX];
            int nt = layer_tensors(&b->layers[1], t, LAYER_TENSOR_MAX), found = 0;
            for (k = 0; k < nt; ++k) {
                if (strcmp(t[k].name, "biases") != 0) continue;
                found = 1;
                CHECK(b->layers[1].ema && b->layers[1].ema[k] && bits_equal(b->layers[1].ema[k], b->layers[1].biases, (size_t)b->layers[1].n), "the EMA shadow of the biases is not the init_bias");
            }
            CHECK(found, "layer 1 has no biases tensor");
        }
        free_network(a);
        free_network(b);
    } else {
        CHECK(0, "the init_bias cfgs do not parse");
    }
    for (k = 0; k < 9; ++k) {
        char extra[64], path[64];
        int r;
        snprintf(extra, sizeof extra, "init_bias=%s", bad[k]);
        snprintf(path, sizeof path, D "ib_bad%d.cfg", k);
        write_bias_cfg(path, extra);
        r = refused(path, "[convolutional]: init_bias must be a finite number");
        CHECK(r == 1, "init_bias=%s: %s", bad[k], r == 0 ? "accepted" : "refused with another message");
    }
    // the committed cfgs: exactly the class-out convs carry init_bias = log(5 / classes / cells of the level)
    {
        static const char *names[4] = {"ayolo-n", "ayolo-s", "ayolo-m", "ayolo-s-seg"};
        for (k = 0; k < 4; ++k) {
            char path[96];
            list *sections;
            ex_info I = ex_build(640, rows[k].d, rows[k].wm, rows[k].maxch, 80, rows[k].seg);
            int idx = 0, co[3];
            node *nd;
            for (i = 0; i < 3; ++i) co[i] = I.heads[i] - (rows[k].seg ? 6 : 2);
            snprintf(path, sizeof path, "cfg/%s.cfg", names[k]);
            sections = can_open(path) ? read_cfg(path) : 0;
            CHECK(sections != 0, "%s cannot be read", path);
            if (!sections) continue;
            for (nd = sections->front; nd; nd = nd->next, ++idx) {
                ay_section *sec = nd->val;
                char *v;
                int layer_ix = idx - 1, level = -1;
                if (idx == 0 || strcmp(sec->type, "[convolutional]") != 0) continue;
                for (i = 0; i < 3; ++i)
                    if (layer_ix == co[i]) level = i;
                v = option_find(sec->options, "init_bias");
                if (level >= 0) {
                    double cells = 640.0 / (8 << level), want = log(5.0 / 80 / (cells * cells));
                    CHECK(v && fabs(atof(v) - want) < 6e-5, "%s layer %d (class out, level %d): init_bias %s, expected %.4f", names[k], layer_ix, level, v ? v : "missing", want);
                } else {
                    CHECK(!v, "%s layer %d carries init_bias=%s and is not a class-out conv", names[k], layer_ix, v ? v : "");
                }
            }
        }
    }
}

// ---------------------------------------------------------------- 4 init_scale
static void write_init_cfg(const char *path, const char *extra, const char *net_extra)
{
    char t[2048];
    snprintf(t, sizeof t,
             "[net]\nbatch=1\nheight=8\nwidth=8\nchannels=3\nlearning_rate=0.001\npolicy=constant\nmax_batches=10\n%s\n"
             "[convolutional]\nfilters=4\nsize=3\nstride=1\npad=1\nactivation=linear\n\n"
             "[convolutional]\nfilters=5\nsize=1\nstride=1\npad=0\nactivation=linear\n%s\n\n"
             "[convolutional]\nfilters=6\nsize=3\nstride=1\npad=1\nactivation=linear\n",
             net_extra, extra);
    put(path, t);
}

static int bits_equal(const float *a, const float *b, size_t n) { return memcmp(a, b, n * sizeof(float)) == 0; }

static int refused(const char *cfg, const char *msg)
{
    pid_t pid;
    int st = 0;
    char *err;
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if (pid == 0) {
        struct rlimit rl = {0, 0};
        int fd = open(D "refused.err", O_WRONLY | O_CREAT | O_TRUNC, 0666);
        setrlimit(RLIMIT_CORE, &rl);
        dup2(fd, 2);
        dup2(fd, 1);
        parse_network_cfg((char *)cfg);
        _exit(0);
    }
    waitpid(pid, &st, 0);
    err = slurp(D "refused.err", 0);
    if (WIFEXITED(st) && WEXITSTATUS(st) == 0) {
        free(err);
        return 0;   // the cfg was accepted
    }
    st = err && strstr(err, msg) != 0;
    free(err);
    return st ? 1 : -1;
}

static void stmt4_init_scale(void)
{
    static const char *bad[5] = {"0", "-1", "nan", "abc", "inf"};
    network *a, *b, *c, *e;
    int i, k;
    cur = "init_scale";
    mkdir("obj", 0777);
    mkdir(D, 0777);
    write_init_cfg(D "is_plain.cfg", "", "");
    write_init_cfg(D "is_one.cfg", "init_scale=1", "");
    write_init_cfg(D "is_tenth.cfg", "init_scale=0.1", "");
    fresh_rng();
    srand(7);
    a = parse_quiet(D "is_plain.cfg");
    fresh_rng();
    srand(7);
    c = parse_quiet(D "is_one.cfg");
    fresh_rng();
    srand(7);
    b = parse_quiet(D "is_tenth.cfg");
    if (a && b && c) {
        CHECK(bits_equal(a->layers[0].weights, b->layers[0].weights, a->layers[0].nweights), "init_scale on layer 1 changed the weights of layer 0");
        for (i = 0; i < a->layers[1].nweights; ++i) {
            float want = 0.1f * a->layers[1].weights[i];
            if (memcmp(&want, &b->layers[1].weights[i], sizeof want) != 0) {
                CHECK(0, "layer 1 weight %d is %g, 0.1f * %g = %g", i, (double)b->layers[1].weights[i], (double)a->layers[1].weights[i], (double)want);
                break;
            }
        }
        CHECK(bits_equal(a->layers[2].weights, b->layers[2].weights, a->layers[2].nweights), "layer 2 weights differ: the RNG sequence moved");
        for (k = 0; k < 3; ++k) {
            int z = 1;
            for (i = 0; i < a->layers[k].n; ++i) z = z && a->layers[k].biases[i] == 0 && b->layers[k].biases[i] == 0;
            CHECK(z, "layer %d biases are not 0", k);
            CHECK(bits_equal(a->layers[k].weights, c->layers[k].weights, a->layers[k].nweights), "init_scale=1 differs from the absent key at layer %d", k);
        }
        free_network(a);
        free_network(b);
        free_network(c);
    } else {
        CHECK(0, "the two-layer cfgs do not parse");
    }
    for (k = 0; k < 5; ++k) {
        char extra[64], path[64];
        int r;
        snprintf(extra, sizeof extra, "init_scale=%s", bad[k]);
        snprintf(path, sizeof path, D "is_bad%d.cfg", k);
        write_init_cfg(path, extra, "");
        r = refused(path, "[convolutional]: init_scale must be positive");
        CHECK(r == 1, "init_scale=%s: %s", bad[k], r == 0 ? "accepted" : "refused with another message");
    }
    // the committed cfgs: exactly the box-out and class-out convs carry init_scale=0.1
    {
        static const char *names[4] = {"ayolo-n", "ayolo-s", "ayolo-m", "ayolo-s-seg"};
        for (k = 0; k < 4; ++k) {
            char path[96];
            list *sections;
            ex_info I = ex_build(640, rows[k].d, rows[k].wm, rows[k].maxch, 80, rows[k].seg);
            int idx = 0, bo[3], co[3], mo[3];
            node *nd;
            for (i = 0; i < 3; ++i) {
                bo[i] = I.heads[i] - (rows[k].seg ? 10 : 6);
                co[i] = I.heads[i] - (rows[k].seg ? 6 : 2);
                mo[i] = I.heads[i] - 2;
            }
            snprintf(path, sizeof path, "cfg/%s.cfg", names[k]);
            sections = can_open(path) ? read_cfg(path) : 0;
            CHECK(sections != 0, "%s cannot be read", path);
            if (!sections) continue;
            for (nd = sections->front; nd; nd = nd->next, ++idx) {
                ay_section *s = nd->val;
                char *v;
                int layer_ix = idx - 1, want_in = 0, want_not = 0;
                if (idx == 0 || strcmp(s->type, "[convolutional]") != 0) continue;
                for (i = 0; i < 3; ++i) {
                    if (layer_ix == bo[i] || layer_ix == co[i]) want_in = 1;
                    if (rows[k].seg && layer_ix == mo[i]) want_not = 1;
                }
                v = option_find(s->options, "init_scale");
                if (want_in) CHECK(v && fabs(atof(v) - 0.1) < 1e-12, "%s layer %d: init_scale %s, expected 0.1", names[k], layer_ix, v ? v : "missing");
                else CHECK(!v, "%s layer %d (%s) carries init_scale=%s", names[k], layer_ix, want_not ? "a mask-out conv" : "not a head output", v ? v : "");
            }
        }
    }
    // ema_reset after the parse sees the scaled weights
    write_init_cfg(D "is_ema.cfg", "init_scale=0.1", "ema=0.9\n");
    e = parse_quiet(D "is_ema.cfg");
    CHECK(e != 0, "the ema cfg does not parse");
    if (e) {
        layer_tensor t[LAYER_TENSOR_MAX];
        int nt = layer_tensors(&e->layers[1], t, LAYER_TENSOR_MAX), found = 0;
        for (k = 0; k < nt; ++k) {
            if (strcmp(t[k].name, "weights") != 0) continue;
            found = 1;
            CHECK(e->layers[1].ema && e->layers[1].ema[k] && bits_equal(e->layers[1].ema[k], e->layers[1].weights, e->layers[1].nweights), "the shadow of layer 1 is not the scaled weights");
        }
        CHECK(found, "layer 1 has no weights tensor");
        free_network(e);
    }
}

// ---------------------------------------------------------------- 5 small_net
static void fill_rows(float *y, int img)
{
    // three rows: x y w h class (relative to the net input), then 0 ends the list
    static const float R[2][3][5] = {{{.3f, .4f, .2f, .3f, 5}, {.7f, .6f, .5f, .4f, 2}, {.5f, .5f, .9f, .8f, 79}},
                                     {{.25f, .25f, .3f, .3f, 0}, {.6f, .7f, .4f, .2f, 79}, {.5f, .5f, 1.f, 1.f, 41}}};
    memcpy(y, R[img], sizeof R[img]);
}

static void small_run(const char *name, int seg)
{
    static const char *kv[4] = {"batch=2", "subdivisions=1", "width=64", "height=64"};
    network *net = parse_copy(name, 4, kv);
    CHECK(net != 0, "cfg/%s.cfg cannot be opened or edited", name);
    if (net) {
        data d;
        int img, step, i, k, hy[3] = {8, 4, 2};
        int nh = 0, heads[3], proto = -1;
        double parts[DETECT_PARTS];
        for (i = 0; i < net->n; ++i) {
            if (net->layers[i].type == DETECT && nh < 3) heads[nh++] = i;
            if (net->layers[i].type == PROTO) proto = i;
        }
        CHECK(nh == 3, "%s at 64x64: %d heads", name, nh);
        if (nh != 3) {
            free_network(net);
            return;
        }
        for (k = 0; k < 3; ++k) CHECK(net->layers[heads[k]].out_h == hy[k] && net->layers[heads[k]].out_w == hy[k], "%s at 64x64: head %d is %dx%d, expected %dx%d", name, k, net->layers[heads[k]].out_h, net->layers[heads[k]].out_w, hy[k], hy[k]);
        CHECK(!seg || (proto >= 0 && net->layers[proto].out_h == 16 && net->layers[proto].out_w == 16), "%s at 64x64: the plane is not 16x16", name);
        CHECK(net->truths == (seg ? 800 + 16 * 16 : 800), "%s at 64x64: truths %d", name, net->truths);
        d.shallow = 0;
        d.w = d.h = 64;
        d.X = make_matrix(2, 3 * 64 * 64);
        d.y = make_matrix(2, net->truths);
        for (img = 0; img < 2; ++img) {
            float *y = d.y.vals[img];
            h_fill(d.X.vals[img], (size_t)3 * 64 * 64, h_seed("aycfg-x", (uint32_t)img), 0.5f);
            for (i = 0; i < 3 * 64 * 64; ++i) d.X.vals[img][i] += .5f;
            fill_rows(y + net->layers[heads[0]].truth_offset, img);
            if (seg) {
                // the plane of the same three rows: each box as one rectangle polygon in pixels of the net input
                static double poly[3][8];
                const double *xy[3];
                int kk[3] = {4, 4, 4};
                mask_obj obj[3];
                const char *why = 0;
                float *rowp = y + net->layers[heads[0]].truth_offset;
                for (k = 0; k < 3; ++k) {
                    double x = rowp[5 * k], yy = rowp[5 * k + 1], w = rowp[5 * k + 2], h = rowp[5 * k + 3];
                    poly[k][0] = (x - w / 2) * 64; poly[k][1] = (yy - h / 2) * 64;
                    poly[k][2] = (x + w / 2) * 64; poly[k][3] = (yy - h / 2) * 64;
                    poly[k][4] = (x + w / 2) * 64; poly[k][5] = (yy + h / 2) * 64;
                    poly[k][6] = (x - w / 2) * 64; poly[k][7] = (yy + h / 2) * 64;
                    xy[k] = poly[k];
                    obj[k].npoly = 1;
                    obj[k].xy = &xy[k];
                    obj[k].k = &kk[k];
                    obj[k].rle = 0;
                }
                CHECK(mask_plane_build(y + net->layers[proto].truth_offset, 64, 64, obj, 3, &why) == 0, "mask_plane_build: %s", why ? why : "refused");
            }
        }
        for (step = 0; step < 2; ++step) {
            float loss;
            network_loss_parts_reset(net);
            loss = train_network(net, d);
            CHECK(h_finite(loss) && loss > 0, "%s step %d: loss %g", name, step + 1, (double)loss);
            for (k = 0; k < 3; ++k) {
                float cost = *net->layers[heads[k]].cost;
                CHECK(h_finite(cost) && cost >= 0, "%s step %d: head %d cost %g", name, step + 1, k, (double)cost);
            }
            network_loss_parts(net, parts);
            CHECK(parts[5] == 6, "%s step %d: %g images in the parts, expected 6 (3 heads x 2 images, reset before the step)", name, step + 1, parts[5]);
        }
        {
            int bad_delta = -1;
            for (i = 0; i < net->n && bad_delta < 0; ++i) {
                const layer *l = &net->layers[i];
                size_t j, nd = (size_t)l->outputs * l->batch;
                if (!l->delta) continue;
                for (j = 0; j < nd; ++j)
                    if (!h_finite(l->delta[j])) {
                        bad_delta = i;
                        break;
                    }
            }
            CHECK(bad_delta < 0, "%s: a delta of layer %d is not finite", name, bad_delta);
        }
        network_loss_parts(net, parts);
        for (k = 0; k < DETECT_PARTS; ++k) CHECK(h_finited(parts[k]), "%s: loss part %d is %g", name, k, parts[k]);
        CHECK(parts[0] > 0 && parts[1] > 0 && (!seg || parts[2] > 0), "%s: loss parts box %g cls %g mask %g", name, parts[0], parts[1], parts[2]);
        free_data(d);
        free_network(net);
    }
}

static void stmt5_small_net(void)
{
    cur = "small_net";
    small_run("ayolo-n", 0);
    small_run("ayolo-s-seg", 1);
}

// ---------------------------------------------------------------- 6 generator
static int sh(const char *fmt, ...)
{
    char cmd[2048];
    va_list ap;
    int st;
    va_start(ap, fmt);
    vsnprintf(cmd, sizeof cmd, fmt, ap);
    va_end(ap);
    st = system(cmd);
    if (st == -1 || !WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

static void stmt6_generator(void)
{
    const char *py = getenv("PY");
    cur = "generator";
    if (!py || !py[0]) {
        printf("SKIP generator (PY is not set)\n");
        return;
    }
    {
        int st = sh("%s tools/gen_ayolo_cfg.py --check > " D "gen_check.out 2> " D "gen_check.err", py);
        CHECK(st == 0, "gen_ayolo_cfg.py --check exits %d", st);
    }
    // a scratch copy of the tree with one byte of cfg/ayolo-s.cfg changed
    {
        char *s;
        size_t len = 0, pos;
        char *err;
        int st;
        st = sh("rm -rf " D "tree && mkdir -p " D "tree/tools " D "tree/cfg " D "tree/tests/golden && cp tools/gen_ayolo_cfg.py " D "tree/tools/ && cp cfg/ayolo-n.cfg cfg/ayolo-s.cfg cfg/ayolo-m.cfg cfg/ayolo-s-seg.cfg " D "tree/cfg/ && cp tests/golden/ayolo_manifest.txt " D "tree/tests/golden/");
        CHECK(st == 0, "cannot copy the tree (%d)", st);
        st = sh("%s " D "tree/tools/gen_ayolo_cfg.py --check > /dev/null 2> " D "tree_ok.err", py);
        CHECK(st == 0, "--check on the scratch copy exits %d", st);
        s = slurp(D "tree/cfg/ayolo-s.cfg", &len);
        if (s) {
            pos = (size_t)(strstr(s, "adamw=1") ? strstr(s, "adamw=1") - s + 6 : 0);
            s[pos] = s[pos] == '1' ? '2' : '1';
            {
                FILE *f = fopen(D "tree/cfg/ayolo-s.cfg", "wb");
                fwrite(s, 1, len, f);
                fclose(f);
            }
            free(s);
            st = sh("%s " D "tree/tools/gen_ayolo_cfg.py --check > " D "tree_bad.out 2> " D "tree_bad.err", py);
            err = slurp(D "tree_bad.err", 0);
            CHECK(st == 1, "--check with one byte of cfg/ayolo-s.cfg changed exits %d", st);
            CHECK(err && strstr(err, "ayolo-s.cfg"), "--check does not name the file: %s", err ? err : "(no stderr)");
            free(err);
        } else {
            CHECK(0, "cfg/ayolo-s.cfg cannot be read");
        }
        sh("cp cfg/ayolo-s.cfg " D "tree/cfg/ayolo-s.cfg");
        s = slurp(D "tree/tests/golden/ayolo_manifest.txt", &len);
        if (s && len > 10) {
            FILE *f;
            s[len - 3] = s[len - 3] == '1' ? '2' : '1';
            f = fopen(D "tree/tests/golden/ayolo_manifest.txt", "wb");
            fwrite(s, 1, len, f);
            fclose(f);
            st = sh("%s " D "tree/tools/gen_ayolo_cfg.py --check > /dev/null 2> " D "tree_man.err", py);
            CHECK(st == 1, "--check with the manifest changed exits %d", st);
        } else {
            CHECK(0, "the manifest cannot be read");
        }
        free(s);
    }
    // overrides write only to --out and never the manifest
    {
        char *man0 = slurp("tests/golden/ayolo_manifest.txt", 0), *man1;
        int st = sh("rm -rf " D "gen && mkdir -p " D "gen && %s tools/gen_ayolo_cfg.py --out " D "gen --name n --width 128 --batch 2 --subdivisions 1 --max-batches 7 --burn-in 3 --lr 0.01 --min-lr 0.001 --ema 0.9 > /dev/null 2> " D "gen.err", py);
        CHECK(st == 0, "the override run exits %d", st);
        CHECK(sh("test \"$(ls " D "gen | tr '\\n' ' ')\" = 'ayolo-n.cfg '") == 0, "the --out directory does not hold exactly ayolo-n.cfg");
        man1 = slurp("tests/golden/ayolo_manifest.txt", 0);
        CHECK(man0 && man1 && strcmp(man0, man1) == 0, "the manifest changed by an override run");
        free(man0);
        free(man1);
        {
            list *g = can_open(D "gen/ayolo-n.cfg") ? read_cfg(D "gen/ayolo-n.cfg") : 0;
            CHECK(g != 0, "obj/aycfg/gen/ayolo-n.cfg cannot be read");
            if (g && g->front) {
                list *o = ((ay_section *)g->front->val)->options;
                char *v;
#define GK(key, want)                                                                          \
    do {                                                                                       \
        v = option_find(o, key);                                                               \
        CHECK(v && fabs(atof(v) - (want)) <= 1e-12, "[net] %s is %s, expected %g", key, v ? v : "missing", (double)(want)); \
    } while (0)
                GK("batch", 2); GK("subdivisions", 1); GK("max_batches", 7); GK("burn_in", 3); GK("learning_rate", 0.01); GK("min_lr", 0.001); GK("ema", 0.9); GK("width", 128); GK("height", 128);
                GK("adamw", 1); GK("decay", 0.01); GK("grad_norm_clip", 10); GK("channels", 3);
#undef GK
            }
        }
        // no other line differs from the committed cfg except width and height (the other [net] lines are the overrides) and the init_bias
        // lines, which follow the cells of the level at the width: checked for 128 below
        {
            char *a = slurp("cfg/ayolo-n.cfg", 0), *b = slurp(D "gen/ayolo-n.cfg", 0);
            if (a && b) {
                char *ta = strstr(a, "\n[convolutional]"), *tb = strstr(b, "\n[convolutional]"), *p;
                double got[3];
                int ng = 0, lvl, k;
                CHECK(ta && tb, "no layers in the cfgs");
                if (ta && tb) {
                    char *ca = malloc(strlen(ta) + 1), *cb = malloc(strlen(tb) + 1), *q;
                    // both texts without their init_bias lines
                    for (k = 0; k < 2; ++k) {
                        const char *src = k ? tb : ta;
                        char *dst = k ? cb : ca;
                        for (q = dst; *src;) {
                            const char *e = strchr(src, '\n');
                            size_t len = e ? (size_t)(e - src) + 1 : strlen(src);
                            if (strncmp(src, "init_bias=", 10) != 0) {
                                memcpy(q, src, len);
                                q += len;
                            } else if (k) {
                                if (ng < 3) got[ng] = atof(src + 10);
                                ++ng;
                            }
                            src += len;
                        }
                        *q = 0;
                    }
                    CHECK(strcmp(ca, cb) == 0, "the layers of the 128-wide cfg differ from the committed cfg");
                    CHECK(ng == 3, "the 128-wide cfg has %d init_bias lines, expected 3", ng);
                    for (lvl = 0; lvl < 3 && lvl < ng; ++lvl) {
                        double cells = 128.0 / (8 << lvl), want = log(5.0 / 80 / (cells * cells));
                        CHECK(fabs(got[lvl] - want) < 6e-5, "128-wide cfg, level %d: init_bias %.4f, expected %.4f", lvl, got[lvl], want);
                    }
                    free(ca);
                    free(cb);
                }
                (void)p;
            } else {
                CHECK(0, "cannot read the cfgs to compare");
            }
            free(a);
            free(b);
        }
        {
            static const char *kv[1] = {"batch=2"};
            network *net;
            char dst[96];
            snprintf(dst, sizeof dst, D "gen_b2.cfg");
            if (edit_net(D "gen/ayolo-n.cfg", dst, 1, kv) == 1 && (net = parse_quiet(dst)) != 0) {
                CHECK(net->n == 115 && net->layers[94].out_h == 16 && net->layers[104].out_h == 8 && net->layers[114].out_h == 4, "the 128-wide cfg parses to heads %d %d %d", net->layers[94].out_h, net->layers[104].out_h, net->layers[114].out_h);
                free_network(net);
            } else {
                CHECK(0, "the 128-wide cfg does not parse");
            }
        }
    }
    // refusals
    {
        char *err;
        int st = sh("%s tools/gen_ayolo_cfg.py --out " D "gen --width 100 > /dev/null 2> " D "w100.err", py);
        err = slurp(D "w100.err", 0);
        CHECK(st == 1, "--width 100 exits %d", st);
        CHECK(err && strstr(err, "gen_ayolo_cfg: width must be a multiple of 32"), "--width 100: message %s", err ? err : "(none)");
        free(err);
        st = sh("%s tools/gen_ayolo_cfg.py --bogus > /dev/null 2> /dev/null", py);
        CHECK(st == 2, "an unknown flag exits %d, expected 2", st);
        st = sh("%s tools/gen_ayolo_cfg.py --width > /dev/null 2> /dev/null", py);
        CHECK(st == 2, "--width without its argument exits %d, expected 2", st);
        st = sh("%s tools/gen_ayolo_cfg.py --name x > /dev/null 2> /dev/null", py);
        CHECK(st == 2, "--name x exits %d, expected 2", st);
    }
}

// ---------------------------------------------------------------- 7 old_cfgs
static void stmt7_old_cfgs(void)
{
    char *src = slurp("tests/truthref.c", 0);
    cur = "old_cfgs";
    CHECK(src != 0, "tests/truthref.c cannot be read");
    if (src) {
        const char *p = src;
        int n = 0;
        while ((p = strstr(p, "\"ayolo-\"")) != 0) {
            ++n;
            ++p;
        }
        CHECK(n == 1, "tests/truthref.c names \"ayolo-\" %d times, expected 1 (the skip test)", n);
        free(src);
    }
    // the commit that added src/ayolo_train.c (the M2d2 commit) against its parent; before that commit, the working tree against HEAD
    if (sh("git rev-parse --git-dir > /dev/null 2>&1") == 0) {
        FILE *p = popen("c=$(git log --diff-filter=A --format=%H -1 -- src/ayolo_train.c 2>/dev/null); "
                        "if [ -n \"$c\" ]; then git diff --numstat $c^ $c -- tests/truthref.c; else git diff --numstat HEAD -- tests/truthref.c; fi 2>/dev/null",
                        "r");
        int add = -1, del = -1;
        if (p) {
            if (fscanf(p, "%d %d", &add, &del) != 2) add = del = 0;
            pclose(p);
        }
        CHECK(add == 1 && del == 1, "tests/truthref.c differs in the M2d2 change by +%d -%d lines, expected +1 -1", add, del);
    } else {
        printf("SKIP the diff of tests/truthref.c (no git)\n");
    }
}

int main(void)
{
    atexit(bail);
    gpu_index = -1;
    mkdir("obj", 0777);
    mkdir(D, 0777);
    stmt1_table_n();
    stmt2_table_all();
    stmt3_formulas();
    stmt4_init_scale();
    stmt4b_init_bias();
    stmt5_small_net();
    stmt6_generator();
    stmt7_old_cfgs();
    finished = 1;
    if (fails) {
        printf("FAIL aycfg: %d of %d checks failed\n", fails, checks);
        return 1;
    }
    printf("PASS aycfg: %d checks\n", checks);
    return 0;
}
