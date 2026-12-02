// The training driver of the [detect] nets on the AYOLO_DATA loader (M2d2, .planmcp/spec-m2d2-model-train.md statements 8 to 19).
//
//    8 schedule       the learning rate of burn_in + cosine through the driver and get_current_rate; AdamW's first step
//    9 ema            the shadow recurrence, the deployable weights hold the EMA, the swap is undone
//   10 round_trip     the state file: layout, size, checksum, bit-exact round trip
//   11 resume_exact   6 steps = 3 steps + save + a new net + 3 steps, bit for bit; weights only differ
//   12 state_refused  every refusal of the state reader, truncations and byte flips (ASan: no read past the buffer)
//   13 atomic         a kill, a short file and a blocked rename never damage the previous checkpoint; the order of the renames
//   14 nonfinite      a NaN or infinite loss or part stops the run with status 1 and keeps the last checkpoint
//   15 parts          box + cls + mask of the [detect] loss parts
//   16 batch_args     the load_args of batch b
//   17 mosaic_switch  mosaic off for the last K batches
//   18 log_csv        the stdout line, the CSV, the window, the resume
//   19 subset_gt      the ground-truth TSV restricted to a list of images
//
// Every driver run is a forked child (its stdout and stderr go to files under obj/aytrain/), so that a library exit() or abort() is seen
// as a status. The oracles are this file: its own tensor list (h_tensors of harness.h plus the moments by name), its own reader of the state
// file and of the weights file (spec D24, F5), its own FNV-1a, and a twin that replays the data stream with load_data and train_network
// from load_args built here from the spec. All nets run on the CPU.
//
// The tiny net: 32 x 32 x 3, three BN + SiLU 3x3 convolutions of 8 filters (two of stride 2, so the grid is 8 x 8), a linear 1x1 head of
// 4 + classes (+ mask) planes and a [detect] of max 6 rows; the plane variant adds a 1x1 convolution of 3 planes and a [proto] (8 x 8 =
// net / 4) before the head.
#include "harness.h"
#include "ayolo_train.h"
#include "ayolo_data.h"
#include "detect_layer.h"
#include "map.h"
#include "proto_layer.h"
#include "rle.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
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
        printf("FAIL: the program exited before the end (a library call exited) in %s\n", cur);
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
            fflush(stdout);                           \
        }                                             \
    } while (0)

#define D "obj/aytrain/"

// ---------------------------------------------------------------- files
static char *slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    char *b;
    long n;
    if (len) *len = 0;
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

// the content of a file, "" when it is missing
static char *text_of(const char *path)
{
    char *s = slurp(path, 0);
    return s ? s : strdup("");
}

static int exists(const char *path)
{
    struct stat sb;
    return stat(path, &sb) == 0;
}

static void put_bytes(const char *path, const void *p, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, n, f) != n || fclose(f) != 0) {
        printf("FAIL: cannot write %s\n", path);
        exit(2);
    }
}

static void put(const char *path, const char *text) { put_bytes(path, text, strlen(text)); }

static void putf(const char *path, const char *fmt, ...)
{
    FILE *f = fopen(path, "wb");
    va_list ap;
    if (!f) {
        printf("FAIL: cannot write %s\n", path);
        exit(2);
    }
    va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    fclose(f);
}

static int copy_file(const char *from, const char *to)
{
    size_t n;
    char *s = slurp(from, &n);
    if (!s) return -1;
    put_bytes(to, s, n);
    free(s);
    return 0;
}

// 1 when both files exist and hold the same bytes
static int same_file(const char *a, const char *b)
{
    size_t na, nb;
    char *x = slurp(a, &na), *y = slurp(b, &nb);
    int r = x && y && na == nb && memcmp(x, y, na) == 0;
    free(x);
    free(y);
    return r;
}

static int sh(const char *fmt, ...)
{
    char cmd[4096];
    va_list ap;
    int st;
    va_start(ap, fmt);
    vsnprintf(cmd, sizeof cmd, fmt, ap);
    va_end(ap);
    st = system(cmd);
    if (st == -1 || !WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

// ---------------------------------------------------------------- fixtures
static void write_ppm(const char *path, int w, int h, uint32_t seed)
{
    FILE *f = fopen(path, "wb");
    int i, n = w * h * 3;
    if (!f) {
        printf("FAIL: cannot write %s\n", path);
        exit(2);
    }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (i = 0; i < n; ++i) {
        // smooth gradients plus a little hash noise, so that resampling and HSV move something
        int c = i % 3, p = i / 3, x = p % w, y = p / w;
        int v = (c == 0 ? x * 255 / w : c == 1 ? y * 255 / h : (x + y) * 4) + (int)(h_hash(seed + (uint32_t)i) % 17);
        unsigned char b = (unsigned char)(v & 255);
        fwrite(&b, 1, 1, f);
    }
    fclose(f);
}

static const char *PACKED =
    "AYL\t1\t1\t3\t3\t6\n"
    "I\t000000000001.ppm\t40\t32\t2\n"
    "O\t0\t4\t4\t20\t20\t1\t4,4,20,4,20,20,4,20\n"
    "O\t1\t18\t8\t38\t30\t1\t18,8,38,8,28,30\n"
    "I\t000000000002.ppm\t32\t48\t1\n"
    "O\t2\t2\t10\t30\t40\t1\t2,10,30,10,30,40,2,40\n"
    "I\t000000000003.ppm\t48\t48\t3\n"
    "O\t0\t0\t0\t24\t24\t1\t0,0,24,0,24,24,0,24\n"
    "O\t1\t24\t24\t48\t48\t1\t24,24,48,24,48,48,24,48\n"
    "O\t2\t10\t10\t40\t40\t1\t10,10,40,10,40,40,10,40\n";

static const char *IMG[3] = {D "img/000000000001.ppm", D "img/000000000002.ppm", D "img/000000000003.ppm"};

typedef struct {
    int batch, subdiv, burn_in, max_batches, classes;
    int plane;       // 0 none; 1 heads in block 0, [proto] in block 1; 2 swapped
    double lr, ema, power, min_lr, clip, decay;
    const char *opt;      // "adamw", "adam" or ""
    const char *policy;
} tcfg;

static tcfg tiny_default(void)
{
    tcfg c;
    memset(&c, 0, sizeof c);
    c.batch = 4;
    c.subdiv = 2;
    c.burn_in = 2;
    c.max_batches = 6;
    c.classes = 3;
    c.lr = 0.002;
    c.ema = 0.9;
    c.power = 1;
    c.min_lr = 0.0002;
    c.clip = 10;
    c.decay = 0.01;
    c.opt = "adamw";
    c.policy = "cosine";
    return c;
}

static void write_tiny(const char *path, const tcfg *c)
{
    FILE *f = fopen(path, "wb");
    int i;
    if (!f) {
        printf("FAIL: cannot write %s\n", path);
        exit(2);
    }
    fprintf(f, "[net]\nbatch=%d\nsubdivisions=%d\nwidth=32\nheight=32\nchannels=3\n", c->batch, c->subdiv);
    if (c->opt[0]) fprintf(f, "%s=1\nB1=0.9\nB2=0.999\neps=0.00000001\n", c->opt);
    else fprintf(f, "momentum=0\n");
    fprintf(f, "learning_rate=%.10g\ndecay=%.10g\npolicy=%s\nburn_in=%d\npower=%.10g\nmin_lr=%.10g\nmax_batches=%d\n", c->lr, c->decay, c->policy, c->burn_in, c->power, c->min_lr, c->max_batches);
    if (c->clip > 0) fprintf(f, "grad_norm_clip=%.10g\n", c->clip);
    if (c->ema > 0) fprintf(f, "ema=%.10g\n", c->ema);
    for (i = 0; i < 3; ++i) fprintf(f, "\n[convolutional]\nbatch_normalize=1\nfilters=8\nsize=3\nstride=%d\npad=1\nactivation=silu\n", i < 2 ? 2 : 1);
    if (c->plane) {
        fprintf(f, "\n[convolutional]\nfilters=3\nsize=1\nstride=1\npad=0\nactivation=linear\n");
        fprintf(f, "\n[proto]\ntruth_block=%d\n", c->plane == 1 ? 1 : 0);
        fprintf(f, "\n[route]\nlayers=2\n");
        fprintf(f, "\n[convolutional]\nfilters=%d\nsize=1\nstride=1\npad=0\nactivation=linear\n", 4 + c->classes + 3);
        fprintf(f, "\n[detect]\nclasses=%d\nmax=6\nmask=3\nproto=4\ntruth_block=%d\n", c->classes, c->plane == 1 ? 0 : 1);
    } else {
        fprintf(f, "\n[convolutional]\nfilters=%d\nsize=1\nstride=1\npad=0\nactivation=linear\n", 4 + c->classes);
        fprintf(f, "\n[detect]\nclasses=%d\nmax=6\n", c->classes);
    }
    fclose(f);
}

// a data cfg: the extra lines first (the first occurrence of a key wins), then the base keys; backup = D "bk_<tag>", made empty
static void write_data(const char *path, const char *tag, const char *extra)
{
    char dir[256];
    snprintf(dir, sizeof dir, D "bk_%s", tag);
    sh("rm -rf %s && mkdir -p %s", dir, dir);
    putf(path, "%sclasses = 3\ntrain = " D "train.list\npacked = " D "p.ayl\nbackup = %s\nmosaic = 0.5\nthreads = 2\n", extra, dir);
}

static void fixtures(void)
{
    mkdir("obj", 0777);
    sh("rm -rf " D);
    mkdir(D, 0777);
    mkdir(D "img", 0777);
    write_ppm(IMG[0], 40, 32, 1);
    write_ppm(IMG[1], 32, 48, 2);
    write_ppm(IMG[2], 48, 48, 3);
    put(D "p.ayl", PACKED);
    putf(D "train.list", "%s\n%s\n%s\n", IMG[0], IMG[1], IMG[2]);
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

// parse_network_cfg with the layer table sent to /dev/null and the RNG seeded
static network *parse_seeded(const char *path, int seed)
{
    int save, fd;
    network *net;
    if (!exists(path)) return 0;
    fflush(stderr);
    save = dup(2);
    fd = open("/dev/null", O_WRONLY);
    dup2(fd, 2);
    close(fd);
    fresh_rng();
    srand(seed);
    net = parse_network_cfg((char *)path);
    fflush(stderr);
    dup2(save, 2);
    close(save);
    return net;
}

static list *data_options(const char *path) { return read_data_cfg((char *)path); }

// synthetic images and rows for one batch of the net: imgs = batch * subdivisions
static data synth(network *net, uint32_t seed)
{
    data d;
    int imgs = net->batch * net->subdivisions, i, j;
    memset(&d, 0, sizeof d);
    d.w = d.h = 32;
    d.X = make_matrix(imgs, net->inputs);
    d.y = make_matrix(imgs, net->truths);
    for (i = 0; i < imgs; ++i) {
        float *y = d.y.vals[i];
        h_fill_around(d.X.vals[i], net->inputs, h_seed("x", seed + i), 0.5f, 0.5f);
        for (j = 0; j < net->n; ++j) {
            layer *l = &net->layers[j];
            if (l->type == DETECT) {
                float *r = y + l->truth_offset;
                float rows[10] = {.3f, .35f, .4f, .45f, (float)(i % l->classes), .7f, .65f, .3f, .3f, (float)((i + 1) % l->classes)};
                memcpy(r, rows, sizeof rows);
            }
            if (l->type == PROTO) {
                int k;
                for (k = 0; k < 64; ++k) y[l->truth_offset + k] = (float)((k / 8 < 4 && k % 8 < 4) ? 1 : (k / 8 >= 4 && k % 8 >= 4) ? 2 : 0);
            }
        }
    }
    return d;
}

// ---------------------------------------------------------------- the test's own tensor list and state reader
typedef struct {
    float *p, *ema, *m, *v;
    size_t n;
    int grad;
} tx;

#define TXMAX 256
static int tlist(network *net, tx *t)
{
    int i, j, k = 0;
    for (i = 0; i < net->n; ++i) {
        layer *l = &net->layers[i];
        h_tensor h[H_MAXT];
        int nt;
        if (l->type != CONVOLUTIONAL || l->dontsave) continue;
        nt = h_tensors(l, h);
        for (j = 0; j < nt && k < TXMAX; ++j, ++k) {
            t[k].p = h[j].p;
            t[k].n = h[j].n;
            t[k].grad = h[j].g != 0;
            t[k].ema = l->ema ? l->ema[j] : 0;
            t[k].m = t[k].v = 0;
            if (!strcmp(h[j].name, "biases")) { t[k].m = l->bias_m; t[k].v = l->bias_v; }
            if (!strcmp(h[j].name, "scales")) { t[k].m = l->scale_m; t[k].v = l->scale_v; }
            if (!strcmp(h[j].name, "weights")) { t[k].m = l->m; t[k].v = l->v; }
        }
    }
    return k;
}

static uint64_t fnv64(const unsigned char *p, size_t n)
{
    uint64_t h = 14695981039346656037ULL;
    size_t i;
    for (i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint32_t le32(const unsigned char *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint64_t le64(const unsigned char *p) { return (uint64_t)le32(p) | (uint64_t)le32(p + 4) << 32; }
static void put_le64(unsigned char *p, uint64_t v)
{
    int i;
    for (i = 0; i < 8; ++i) p[i] = (unsigned char)(v >> (8 * i));
}
static double le_f64(const unsigned char *p)
{
    uint64_t b = le64(p);
    double d;
    memcpy(&d, &b, 8);
    return d;
}

typedef struct {
    unsigned char *raw;
    size_t len;
    uint32_t mark, flags, imgs, ntensors;
    uint64_t batch, seen, t, seed, best_batch, sum;
    double avg, best;
    int n;                       // tensors read (0 when the layout does not match grad[])
    uint64_t size[TXMAX];
    const unsigned char *val[TXMAX], *ema[TXMAX], *m[TXMAX], *v[TXMAX];
} stf;

// parses the layout of spec D24 with grad[k] telling which tensors carry moments; 0, or -1
static int stf_read(const char *path, const int *grad, int ngrad, stf *s)
{
    size_t at, k;
    memset(s, 0, sizeof *s);
    s->raw = (unsigned char *)slurp(path, &s->len);
    if (!s->raw || s->len < 88 || memcmp(s->raw, "AYST0001", 8)) return -1;
    s->mark = le32(s->raw + 8);
    s->flags = le32(s->raw + 12);
    s->batch = le64(s->raw + 16);
    s->seen = le64(s->raw + 24);
    s->t = le64(s->raw + 32);
    s->seed = le64(s->raw + 40);
    s->imgs = le32(s->raw + 48);
    s->ntensors = le32(s->raw + 52);
    s->avg = le_f64(s->raw + 56);
    s->best = le_f64(s->raw + 64);
    s->best_batch = le64(s->raw + 72);
    s->sum = le64(s->raw + s->len - 8);
    if (s->ntensors != (uint32_t)ngrad || s->ntensors > TXMAX) return -1;
    at = 80;
    for (k = 0; k < s->ntensors; ++k, at += 8) s->size[k] = le64(s->raw + at);
    for (k = 0; k < s->ntensors; ++k) {
        size_t b = 4 * (size_t)s->size[k];
        s->val[k] = s->raw + at;
        at += b;
        if (s->flags & 1) {
            s->ema[k] = s->raw + at;
            at += b;
        }
        if ((s->flags & 2) && grad[k]) {
            s->m[k] = s->raw + at;
            s->v[k] = s->raw + at + b;
            at += 2 * b;
        }
        if (at + 8 > s->len) return -1;
    }
    s->n = (int)s->ntensors;
    return at + 8 == s->len ? 0 : -1;
}

static void stf_free(stf *s) { free(s->raw); }

// grad flags of the tiny net's tensors (conv with BN: biases, scales, mean, var, weights; head: biases, weights)
static int grads_of(const char *cfg, int *grad)
{
    network *net = parse_seeded(cfg, 1);
    tx t[TXMAX];
    int n, k;
    if (!net) return 0;
    n = tlist(net, t);
    for (k = 0; k < n; ++k) grad[k] = t[k].grad;
    free_network(net);
    return n;
}

// the bytes of every tensor, shadow and moment of a net, in one block
static size_t snapshot(network *net, unsigned char **out)
{
    tx t[TXMAX];
    int n = tlist(net, t), k, pass;
    size_t len = 0, at = 0;
    unsigned char *b = 0;
    for (pass = 0; pass < 2; ++pass) {
        at = 0;
        for (k = 0; k < n; ++k) {
            float *src[4] = {t[k].p, t[k].ema, t[k].grad ? t[k].m : 0, t[k].grad ? t[k].v : 0};
            int q;
            for (q = 0; q < 4; ++q) {
                if (!src[q]) continue;
                if (b) memcpy(b + at, src[q], 4 * t[k].n);
                at += 4 * t[k].n;
            }
        }
        if (!b) {
            len = at;
            b = malloc(len ? len : 1);
        }
    }
    *out = b;
    return len;
}

static int nets_equal(network *a, network *b, const char *what)
{
    unsigned char *x, *y;
    size_t nx = snapshot(a, &x), ny = snapshot(b, &y);
    int r = nx == ny && memcmp(x, y, nx) == 0 && *a->seen == *b->seen && *a->t == *b->t;
    (void)what;
    free(x);
    free(y);
    return r;
}

// ================================================================ 10 round_trip
static void train_steps(network *net, int steps, uint32_t seed)
{
    int s;
    for (s = 0; s < steps; ++s) {
        data d = synth(net, seed + 100 * s);
        train_network(net, d);
        free_data(d);
    }
}

static void round_trip_one(const char *name, const tcfg *c)
{
    char cfg[256], st[256], err[512] = "";
    network *a, *b;
    ayt_meta m, m2;
    tx ta[TXMAX];
    int na, k, grad[TXMAX], imgs = c->batch;
    long want;
    size_t S = 0, G = 0;
    stf s;
    snprintf(cfg, sizeof cfg, D "rt_%s.cfg", name);
    snprintf(st, sizeof st, D "rt_%s.state", name);
    write_tiny(cfg, c);
    a = parse_seeded(cfg, 11);
    b = parse_seeded(cfg, 99);
    CHECK(a && b, "%s: the tiny cfg does not parse", name);
    if (!a || !b) return;
    train_steps(a, 3, 5);
    na = tlist(a, ta);
    for (k = 0; k < na; ++k) {
        grad[k] = ta[k].grad;
        S += ta[k].n;
        if (ta[k].grad) G += ta[k].n;
    }
    memset(&m, 0, sizeof m);
    m.batch = 3;
    m.seed = 1;
    m.avg_loss = 1.5;
    m.best_ap = 0.25;
    m.best_batch = 2;
    m.seen = 999;   // the net's seen and t are what is saved
    m.t = 999;
    CHECK(ayt_state_save(a, st, &m, err, sizeof err) == 0, "%s: save failed: %s", name, err);
    // 80 + 8 ntensors + 4 S + (EMA ? 4 S : 0) + (moments ? 8 G : 0) + 8
    want = 80 + 8L * na + 4L * (long)S + (c->ema > 0 ? 4L * (long)S : 0) + (c->opt[0] ? 8L * (long)G : 0) + 8;
    CHECK(ayt_state_size(a) == want, "%s: ayt_state_size %ld, the formula gives %ld", name, ayt_state_size(a), want);
    if (stf_read(st, grad, na, &s) != 0) {
        CHECK(0, "%s: the state file does not read as spec D24 (%zu bytes, want %ld)", name, s.len, want);
        stf_free(&s);
    } else {
        uint32_t flags = (c->ema > 0 ? 1u : 0) | (c->opt[0] ? 2u : 0);
        CHECK((long)s.len == want, "%s: size %zu, want %ld", name, s.len, want);
        CHECK(s.raw[8] == 0x04 && s.raw[9] == 0x03 && s.raw[10] == 0x02 && s.raw[11] == 0x01, "%s: byte-order mark bytes", name);
        CHECK(s.flags == flags, "%s: flags %u, want %u", name, s.flags, flags);
        CHECK(s.batch == 3 && s.seen == *a->seen && *a->seen == (size_t)(3 * imgs) && s.t == (uint64_t)*a->t && *a->t == 3, "%s: batch %llu seen %llu t %llu", name, (unsigned long long)s.batch,
              (unsigned long long)s.seen, (unsigned long long)s.t);
        CHECK(s.seed == 1 && s.imgs == (uint32_t)imgs && s.ntensors == (uint32_t)na, "%s: seed %llu imgs %u ntensors %u", name, (unsigned long long)s.seed, s.imgs, s.ntensors);
        CHECK(s.avg == 1.5 && s.best == 0.25 && s.best_batch == 2, "%s: avg %g best %g best_batch %llu", name, s.avg, s.best, (unsigned long long)s.best_batch);
        CHECK(s.sum == fnv64(s.raw, s.len - 8), "%s: checksum", name);
        for (k = 0; k < na; ++k) {
            size_t bytes = 4 * ta[k].n;
            CHECK(s.size[k] == ta[k].n, "%s: tensor %d size %llu, the net has %zu", name, k, (unsigned long long)s.size[k], ta[k].n);
            if (s.size[k] != ta[k].n) break;
            CHECK(memcmp(s.val[k], ta[k].p, bytes) == 0, "%s: tensor %d values", name, k);
            if (c->ema > 0) CHECK(ta[k].ema && memcmp(s.ema[k], ta[k].ema, bytes) == 0, "%s: tensor %d shadow", name, k);
            if (c->opt[0] && ta[k].grad) CHECK(memcmp(s.m[k], ta[k].m, bytes) == 0 && memcmp(s.v[k], ta[k].v, bytes) == 0, "%s: tensor %d moments", name, k);
        }
        stf_free(&s);
    }
    CHECK(!nets_equal(a, b, name), "%s: a differently seeded net already equals the trained one", name);
    memset(&m2, 0, sizeof m2);
    m2.seed = 1;
    CHECK(ayt_state_load(b, st, &m2, err, sizeof err) == 0, "%s: load failed: %s", name, err);
    CHECK(nets_equal(a, b, name), "%s: tensors, shadows, moments, seen or t differ after the load", name);
    CHECK(*b->seen == *a->seen && *b->t == *a->t, "%s: seen %zu/%zu t %d/%d", name, *b->seen, *a->seen, *b->t, *a->t);
    CHECK(m2.batch == 3 && m2.avg_loss == 1.5 && m2.best_ap == 0.25 && m2.best_batch == 2 && m2.imgs == (uint32_t)imgs && m2.seed == 1, "%s: loaded meta batch %llu avg %g best %g best_batch %llu", name,
          (unsigned long long)m2.batch, m2.avg_loss, m2.best_ap, (unsigned long long)m2.best_batch);
    // the next step of the loaded net equals the next step of the saved one
    train_steps(a, 1, 900);
    train_steps(b, 1, 900);
    CHECK(nets_equal(a, b, name), "%s: the step after the load differs", name);
    free_network(a);
    free_network(b);
}

static void stmt10_round_trip(void)
{
    tcfg c = tiny_default();
    cur = "round_trip";
    c.batch = 2;
    c.subdiv = 1;
    round_trip_one("box", &c);
    c.ema = 0;
    round_trip_one("noema", &c);
    c.ema = 0.9;
    c.plane = 1;
    round_trip_one("plane", &c);
    c.plane = 0;
    c.opt = "adam";
    round_trip_one("adam", &c);
}

// ================================================================ 12 state_refused
// in a child: load path into a copy of net; exit 0 when refused with one of the wanted words (and the path) and the net unchanged
static int refused_load(network *net, const char *path, uint64_t seed, const char *const *want, int nwant, char *msg, size_t nmsg)
{
    int fd[2], st = 0;
    pid_t pid;
    char buf[1024] = "";
    ssize_t got;
    if (pipe(fd)) return -100;
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if (pid == 0) {
        struct rlimit rl = {0, 0};
        ayt_meta m;
        char err[512] = "";
        unsigned char *x, *y;
        size_t nx, ny;
        int k, hit = 0, rc;
        finished = 1;
        setrlimit(RLIMIT_CORE, &rl);
        close(fd[0]);
        nx = snapshot(net, &x);
        memset(&m, 0, sizeof m);
        m.seed = seed;
        rc = ayt_state_load(net, path, &m, err, sizeof err);
        if (write(fd[1], err, strlen(err)) < 0) _exit(9);
        if (rc == 0) _exit(10);
        for (k = 0; k < nwant; ++k) hit = hit || strstr(err, want[k]) != 0;
        if (!hit || !strstr(err, path)) _exit(11);
        ny = snapshot(net, &y);
        if (nx != ny || memcmp(x, y, nx)) _exit(12);
        _exit(0);
    }
    close(fd[1]);
    got = read(fd[0], buf, sizeof buf - 1);
    if (got > 0) buf[got] = 0;
    close(fd[0]);
    waitpid(pid, &st, 0);
    if (msg) snprintf(msg, nmsg, "%s", buf);
    if (WIFSIGNALED(st)) return -WTERMSIG(st);
    return WEXITSTATUS(st);
}

#define REFUSE(net, path, seed, word)                                                                                      \
    do {                                                                                                                   \
        const char *w_[1] = {word};                                                                                        \
        char msg_[1024];                                                                                                   \
        int r_ = refused_load(net, path, seed, w_, 1, msg_, sizeof msg_);                                                  \
        CHECK(r_ == 0, "%s with '%s' expected: status %d (10 accepted, 11 other message, 12 net changed), message '%s'", path, word, r_, msg_); \
    } while (0)

static void stmt12_state_refused(void)
{
    tcfg c = tiny_default(), c2;
    network *net, *other;
    ayt_meta m;
    char err[512] = "";
    size_t len = 0;
    unsigned char *raw;
    cur = "state_refused";
    c.batch = 2;
    c.subdiv = 1;
    write_tiny(D "sr.cfg", &c);
    net = parse_seeded(D "sr.cfg", 3);
    CHECK(net != 0, "the tiny cfg does not parse");
    if (!net) return;
    train_steps(net, 3, 5);
    memset(&m, 0, sizeof m);
    m.batch = 3;
    m.seed = 1;
    m.best_ap = -1;
    CHECK(ayt_state_save(net, D "sr.state", &m, err, sizeof err) == 0, "save failed: %s", err);
    raw = (unsigned char *)slurp(D "sr.state", &len);
    CHECK(raw != 0 && len > 200, "no state file to refuse");
    if (!raw || len <= 200) {
        free(raw);
        return;
    }
    // the state loads into its own net (the refusals below are not trivial)
    memset(&m, 0, sizeof m);
    m.seed = 1;
    CHECK(ayt_state_load(net, D "sr.state", &m, err, sizeof err) == 0, "the intact state is refused: %s", err);
    REFUSE(net, D "nothere.state", 1, "cannot open");
    // another cfg: more tensors (the plane net)
    c2 = c;
    c2.plane = 1;
    write_tiny(D "sr_plane.cfg", &c2);
    other = parse_seeded(D "sr_plane.cfg", 3);
    REFUSE(other, D "sr.state", 1, "tensor count 17, the net has 19 (another cfg?)");
    free_network(other);
    // the same tensor count, another size: classes 4 makes the head 8 planes, so tensor 15 (head biases) has 8 values
    c2 = c;
    c2.classes = 4;
    write_tiny(D "sr_c4.cfg", &c2);
    other = parse_seeded(D "sr_c4.cfg", 3);
    REFUSE(other, D "sr.state", 1, "tensor 15 has 7 values, the net has 8");
    free_network(other);
    // ema of the state and of the net
    c2 = c;
    c2.ema = 0;
    write_tiny(D "sr_noema.cfg", &c2);
    other = parse_seeded(D "sr_noema.cfg", 3);
    REFUSE(other, D "sr.state", 1, "the state has an EMA but the net does not set ema");
    memset(&m, 0, sizeof m);
    m.seed = 1;
    m.batch = 3;
    *other->seen = 6;
    CHECK(ayt_state_save(other, D "sr_noema.state", &m, err, sizeof err) == 0, "save failed: %s", err);
    free_network(other);
    REFUSE(net, D "sr_noema.state", 1, "the state has no EMA but the net sets ema");
    // another batch: imgs 4 against the state's 2
    c2 = c;
    c2.batch = 4;
    write_tiny(D "sr_b4.cfg", &c2);
    other = parse_seeded(D "sr_b4.cfg", 3);
    REFUSE(other, D "sr.state", 1, "batch size imgs 2, the net has 4");
    free_network(other);
    // another seed
    REFUSE(net, D "sr.state", 9, "seed 1, the data cfg says 9");
    // a forged seen with a correct checksum
    {
        unsigned char *f = malloc(len);
        memcpy(f, raw, len);
        put_le64(f + 24, le64(f + 24) + 1);
        put_le64(f + len - 8, fnv64(f, len - 8));
        put_bytes(D "sr_seen.state", f, len);
        REFUSE(net, D "sr_seen.state", 1, "seen 7 is not batch * imgs");
        // a bad magic, a byte-order mark of the other order
        memcpy(f, raw, len);
        f[0] = 'B';
        put_le64(f + len - 8, fnv64(f, len - 8));
        put_bytes(D "sr_magic.state", f, len);
        REFUSE(net, D "sr_magic.state", 1, "bad magic");
        memcpy(f, raw, len);
        f[8] = 1;
        f[9] = 2;
        f[10] = 3;
        f[11] = 4;
        put_le64(f + len - 8, fnv64(f, len - 8));
        put_bytes(D "sr_order.state", f, len);
        REFUSE(net, D "sr_order.state", 1, "byte order");
        // a longer file
        {
            unsigned char *g = malloc(len + 1);
            memcpy(g, raw, len);
            g[len] = 0;
            put_bytes(D "sr_long.state", g, len + 1);
            free(g);
            {
                const char *w[2] = {"checksum mismatch", "expected"};
                char msg[1024];
                int r = refused_load(net, D "sr_long.state", 1, w, 2, msg, sizeof msg);
                CHECK(r == 0, "a file one byte too long: status %d, message '%s'", r, msg);
            }
        }
        free(f);
    }
    // the sweep: 40 truncations and 60 flipped bytes, every one refused with a reader reason, no crash
    {
        static const char *any[11] = {"truncated", "checksum mismatch", "bad magic", "byte order", "tensor count", "tensor ", "the state has", "batch size imgs", "seen ", "seed ", "cannot open"};
        size_t cut[64];
        int ncut = 0, k, r;
        char msg[1024];
        const size_t head[13] = {0, 8, 12, 16, 24, 32, 40, 48, 52, 56, 64, 72, 80};
        for (k = 0; k < 13; ++k) cut[ncut++] = head[k];
        cut[ncut++] = 88;                       // inside the size table
        cut[ncut++] = 96;
        cut[ncut++] = 80 + 8 * 8 + 3;
        cut[ncut++] = 80 + 8 * 17;              // the end of the size table
        for (k = 0; k < 20; ++k) cut[ncut++] = 80 + 8 * 17 + 1 + (size_t)k * (len - 8 - (80 + 8 * 17) - 3) / 19;
        cut[ncut++] = len - 9;
        cut[ncut++] = len - 8;
        cut[ncut++] = len - 1;
        CHECK(ncut == 40, "the sweep has %d cuts, want 40", ncut);
        for (k = 0; k < ncut; ++k) {
            put_bytes(D "sr_cut.state", raw, cut[k]);
            r = refused_load(net, D "sr_cut.state", 1, any, 11, msg, sizeof msg);
            CHECK(r == 0, "truncated to %zu of %zu bytes: status %d, message '%s'", cut[k], len, r, msg);
        }
        for (k = 0; k < 60; ++k) {
            unsigned char *f = malloc(len);
            size_t at;
            memcpy(f, raw, len);
            if (k < 13) at = head[k] < 80 ? head[k] : 79;       // every header field
            else if (k < 23) at = 80 + (size_t)(k - 13) * 13;  // the size table
            else if (k < 52) at = 216 + (size_t)(k - 23) * (len - 224) / 29;   // the data
            else at = len - 8 + (size_t)(k - 52);               // the checksum
            f[at] ^= (unsigned char)(k % 2 ? 0x01 : 0x80);
            put_bytes(D "sr_flip.state", f, len);
            free(f);
            r = refused_load(net, D "sr_flip.state", 1, any, 11, msg, sizeof msg);
            CHECK(r == 0, "byte %zu of %zu flipped: status %d, message '%s'", at, len, r, msg);
        }
    }
    free(raw);
    free_network(net);
}

// ================================================================ 16 batch_args
static int run_of(const char *cfg, const char *data, ayt_run *r, char *err, size_t n, network **out)
{
    network *net = parse_seeded(cfg, 1);
    list *o = data_options(data);
    int rc;
    if (!net) return -2;
    rc = ayt_run_init(r, net, o, err, n);
    if (out) *out = net;
    else free_network(net);
    return rc;
}

static void expect_args(const char *what, const ayt_run *r, size_t b, int imgs, int plane, int plane_first, double area, int threads)
{
    load_args a = ayt_batch_args(r, b);
    CHECK(a.type == AYOLO_DATA, "%s: type %d", what, (int)a.type);
    CHECK(a.ay_first == (int)((b - 1) * (size_t)imgs) && a.n == imgs, "%s batch %zu: ay_first %d n %d, want %zu %d", what, b, a.ay_first, a.n, (b - 1) * (size_t)imgs, imgs);
    CHECK(a.ay_seed == (unsigned long long)r->seed, "%s: seed %llu, run seed %d", what, a.ay_seed, r->seed);
    CHECK(a.w == 32 && a.h == 32 && a.classes == 3 && a.num_boxes == 6, "%s: w %d h %d classes %d boxes %d", what, a.w, a.h, a.classes, a.num_boxes);
    CHECK(a.ay_plane == plane && a.ay_plane_first == plane_first, "%s: plane %d first %d, want %d %d", what, a.ay_plane, a.ay_plane_first, plane, plane_first);
    CHECK(fabs((double)a.ay.area_thr - area) < 1e-6, "%s: area_thr %g, want %g", what, (double)a.ay.area_thr, area);
    CHECK(a.threads == threads, "%s: threads %d, want %d", what, a.threads, threads);
    CHECK(a.ay_labels == r->labels && a.paths == r->paths && a.m == r->m, "%s: labels, paths or m not those of the run", what);
}

static void stmt16_batch_args(void)
{
    tcfg c = tiny_default();
    ayt_run r;
    char err[512] = "";
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    int def = cores < 32 ? (int)cores : 32, rc;
    static char *paths[3];
    cur = "batch_args";
    paths[0] = (char *)IMG[0];
    paths[1] = (char *)IMG[1];
    paths[2] = (char *)IMG[2];
    write_tiny(D "ba_box.cfg", &c);                                        // imgs 4
    c.plane = 1;
    write_tiny(D "ba_pl.cfg", &c);
    c.plane = 2;
    write_tiny(D "ba_sw.cfg", &c);
    c.plane = 0;
    c.batch = 3;
    c.subdiv = 1;
    write_tiny(D "ba_3.cfg", &c);
    c.batch = 64;
    c.subdiv = 8;
    write_tiny(D "ba_64.cfg", &c);
    put(D "ba.data", "classes = 3\n");
    put(D "ba_s.data", "classes = 3\nseed = 77\narea_thr = 0.05\n");
    put(D "ba_t2.data", "classes = 3\nthreads = 2\n");
    put(D "ba_t100.data", "classes = 3\nthreads = 100\n");
    // box net, defaults: seed 1, area_thr .1, threads min(32, cores) clamped to imgs 4
    rc = run_of(D "ba_box.cfg", D "ba.data", &r, err, sizeof err, 0);
    CHECK(rc == 0, "box: ayt_run_init: %s", err);
    if (rc == 0) {
        r.paths = paths;
        r.m = 3;
        r.labels = (struct ayolo_labels *)&r;   // only compared as a pointer
        CHECK(r.seed == 1 && r.imgs == 4 && r.max_batches == 6, "box: seed %d imgs %d max_batches %d", r.seed, r.imgs, r.max_batches);
        CHECK(r.save_every == 1000 && r.log_every == 100 && r.close_mosaic == 0 && r.val_every == 0 && r.valid_max == 500, "box defaults: save %d log %d close %d val %d valid_max %d", r.save_every, r.log_every,
              r.close_mosaic, r.val_every, r.valid_max);
        expect_args("box", &r, 1, 4, 0, 0, 0.1, def < 4 ? def : 4);
        expect_args("box", &r, 4, 4, 0, 0, 0.1, def < 4 ? def : 4);
        expect_args("box", &r, 1000, 4, 0, 0, 0.1, def < 4 ? def : 4);
    }
    // plane nets: .01, ay_plane, the block order
    rc = run_of(D "ba_pl.cfg", D "ba.data", &r, err, sizeof err, 0);
    CHECK(rc == 0, "plane: %s", err);
    if (rc == 0) {
        r.paths = paths;
        r.m = 3;
        r.labels = 0;
        expect_args("plane", &r, 2, 4, 1, 0, 0.01, def < 4 ? def : 4);
    }
    rc = run_of(D "ba_sw.cfg", D "ba.data", &r, err, sizeof err, 0);
    CHECK(rc == 0, "swapped: %s", err);
    if (rc == 0) {
        r.paths = paths;
        r.m = 3;
        r.labels = 0;
        expect_args("swapped", &r, 2, 4, 1, 1, 0.01, def < 4 ? def : 4);
    }
    // the key wins over both defaults, the seed is passed
    rc = run_of(D "ba_box.cfg", D "ba_s.data", &r, err, sizeof err, 0);
    CHECK(rc == 0, "area_thr box: %s", err);
    if (rc == 0) {
        r.paths = paths;
        r.m = 3;
        r.labels = 0;
        CHECK(r.seed == 77, "seed %d, want 77", r.seed);
        expect_args("area box", &r, 3, 4, 0, 0, 0.05, def < 4 ? def : 4);
    }
    rc = run_of(D "ba_pl.cfg", D "ba_s.data", &r, err, sizeof err, 0);
    CHECK(rc == 0, "area_thr plane: %s", err);
    if (rc == 0) {
        r.paths = paths;
        r.m = 3;
        r.labels = 0;
        expect_args("area plane", &r, 3, 4, 1, 0, 0.05, def < 4 ? def : 4);
    }
    // threads
    rc = run_of(D "ba_3.cfg", D "ba.data", &r, err, sizeof err, 0);
    CHECK(rc == 0 && r.threads == (def < 3 ? def : 3), "imgs 3: threads %d, want %d (%s)", r.threads, def < 3 ? def : 3, err);
    rc = run_of(D "ba_64.cfg", D "ba.data", &r, err, sizeof err, 0);
    CHECK(rc == 0 && r.threads == def, "imgs 64: threads %d, want %d (%s)", r.threads, def, err);
    rc = run_of(D "ba_64.cfg", D "ba_t2.data", &r, err, sizeof err, 0);
    CHECK(rc == 0 && r.threads == 2, "key 2: threads %d (%s)", r.threads, err);
    rc = run_of(D "ba_box.cfg", D "ba_t100.data", &r, err, sizeof err, 0);
    CHECK(rc == 0 && r.threads == 4, "key 100 with imgs 4: threads %d (%s)", r.threads, err);
    // max_batches * imgs must stay below 2^31: 536870911 * 4 = 2^31 - 4 passes, 536870912 * 4 = 2^31 does not
    c = tiny_default();
    c.max_batches = 536870911;
    write_tiny(D "ba_big.cfg", &c);
    CHECK(run_of(D "ba_big.cfg", D "ba.data", &r, err, sizeof err, 0) == 0, "536870911 batches of 4: %s", err);
    c.max_batches = 536870912;
    write_tiny(D "ba_big.cfg", &c);
    err[0] = 0;
    rc = run_of(D "ba_big.cfg", D "ba.data", &r, err, sizeof err, 0);
    CHECK(rc == -1 && strcmp(err, "max_batches * batch exceeds 2^31 - 1 images") == 0, "536870912 batches of 4: rc %d, '%s'", rc, err);
    // after a resume at batch 3 the args of batch 4 equal those of an uninterrupted run
    {
        network *a = 0, *b = 0;
        ayt_run ra, rb;
        ayt_meta m;
        c = tiny_default();
        write_tiny(D "ba_res.cfg", &c);
        if (run_of(D "ba_res.cfg", D "ba_s.data", &ra, err, sizeof err, &a) == 0) {
            train_steps(a, 3, 1);
            memset(&m, 0, sizeof m);
            m.batch = 3;
            m.seed = 77;
            CHECK(ayt_state_save(a, D "ba_res.state", &m, err, sizeof err) == 0, "save: %s", err);
            if (run_of(D "ba_res.cfg", D "ba_s.data", &rb, err, sizeof err, &b) == 0) {
                load_args x, y;
                CHECK(ayt_state_load(b, D "ba_res.state", &m, err, sizeof err) == 0, "load: %s", err);
                ra.paths = rb.paths = paths;
                ra.m = rb.m = 3;
                ra.labels = rb.labels = 0;
                x = ayt_batch_args(&ra, 4);
                y = ayt_batch_args(&rb, 4);
                CHECK(m.batch == 3 && x.ay_first == 12 && x.ay_first == y.ay_first && x.ay_seed == y.ay_seed && x.n == y.n && x.threads == y.threads && x.w == y.w && x.num_boxes == y.num_boxes &&
                          memcmp(&x.ay, &y.ay, sizeof x.ay) == 0,
                      "the args of batch 4 after the resume differ");
                free_network(b);
            } else {
                CHECK(0, "run init after the resume: %s", err);
            }
            free_network(a);
        } else {
            CHECK(0, "run init: %s", err);
        }
    }
    // strict integers (D18): digits only, in range
    {
        long v = -7;
        CHECK(ayt_parse_int("0", 0, 10, &v) == 0 && v == 0, "0");
        CHECK(ayt_parse_int("10", 0, 10, &v) == 0 && v == 10, "10");
        CHECK(ayt_parse_int("2147483647", 0, 2147483647L, &v) == 0 && v == 2147483647L, "2^31-1");
        v = -7;
        CHECK(ayt_parse_int("2147483648", 0, 2147483647L, &v) == -1 && v == -7, "2^31 accepted");
        CHECK(ayt_parse_int("99999999999999999999999", 0, 2147483647L, &v) == -1, "overflow accepted");
        CHECK(ayt_parse_int("5x", 0, 10, &v) == -1, "5x accepted");
        CHECK(ayt_parse_int("", 0, 10, &v) == -1, "empty accepted");
        CHECK(ayt_parse_int("-1", -5, 10, &v) == -1, "a sign accepted");
        CHECK(ayt_parse_int("+1", 0, 10, &v) == -1, "+1 accepted");
        CHECK(ayt_parse_int(" 1", 0, 10, &v) == -1, "a space accepted");
        CHECK(ayt_parse_int("0x3", 0, 10, &v) == -1, "hex accepted");
        CHECK(ayt_parse_int("11", 0, 10, &v) == -1, "above hi accepted");
        CHECK(ayt_parse_int("0", 1, 10, &v) == -1, "below lo accepted");
    }
}

// ================================================================ 17 mosaic_switch (the pure part and the key)
static void stmt17_mosaic(void)
{
    // batches 1..10, max_batches 10: the first batch without mosaic is max_batches - K + 1
    static const struct { long K; const char *on; } T[4] = {{3, "1111111000"}, {0, "1111111111"}, {10, "0000000000"}, {1, "1111111110"}};
    int k, b;
    cur = "mosaic_switch";
    for (k = 0; k < 4; ++k)
        for (b = 1; b <= 10; ++b) {
            double want = T[k].on[b - 1] == '1' ? 1.0 : 0.0;
            CHECK(ayt_mosaic_for_batch(1.0, (size_t)b, 10, T[k].K) == want, "K %ld batch %d: %g, want %g", T[k].K, b, ayt_mosaic_for_batch(1.0, (size_t)b, 10, T[k].K), want);
        }
    for (b = 1; b <= 10; ++b) {
        double want = b <= 7 ? 0.5 : 0.0;
        CHECK(ayt_mosaic_for_batch(0.5, (size_t)b, 10, 3) == want, "m .5 batch %d: %g", b, ayt_mosaic_for_batch(0.5, (size_t)b, 10, 3));
    }
    {
        tcfg c = tiny_default();   // max_batches 6
        ayt_run r;
        char err[512] = "";
        int rc;
        write_tiny(D "mo.cfg", &c);
        put(D "mo7.data", "classes = 3\nclose_mosaic = 7\n");
        put(D "mo6.data", "classes = 3\nclose_mosaic = 6\n");
        rc = run_of(D "mo.cfg", D "mo7.data", &r, err, sizeof err, 0);
        CHECK(rc == -1 && strcmp(err, "close_mosaic must be an integer from 0 to 6") == 0, "close_mosaic 7 of 6: rc %d '%s'", rc, err);
        rc = run_of(D "mo.cfg", D "mo6.data", &r, err, sizeof err, 0);
        CHECK(rc == 0 && r.close_mosaic == 6, "close_mosaic 6 of 6: rc %d '%s'", rc, err);
    }
}

// ================================================================ 19 subset_gt
static void stmt19_subset_gt(void)
{
    // 3 images A=1, B=2, C=3, 2 categories, 5 annotations in file order
    static const char *v1 = "MAPGT\t1\t3\t2\t5\n1\t32\t32\n2\t40\t30\n3\t32\t32\n1\n2\n"
                            "1\t1\t10.0\t10.0\t8.0\t8.0\t64.0\t0\n"
                            "2\t1\t5.0\t5.0\t10.0\t10.0\t100.0\t0\n"
                            "1\t2\t1.5\t2.5\t3.0\t4.0\t12.0\t0\n"
                            "3\t2\t0.0\t0.0\t20.0\t20.0\t400.0\t1\n"
                            "2\t2\t7.0\t7.0\t8.0\t8.0\t64.0\t0\n";
    static const char *v1_ac = "MAPGT\t1\t2\t2\t3\n1\t32\t32\n3\t32\t32\n1\n2\n"
                               "1\t1\t10.0\t10.0\t8.0\t8.0\t64.0\t0\n"
                               "1\t2\t1.5\t2.5\t3.0\t4.0\t12.0\t0\n"
                               "3\t2\t0.0\t0.0\t20.0\t20.0\t400.0\t1\n";
    char v2[1024], v2_ac[1024], err[512] = "";
    uint32_t runs[3] = {10, 5, 1009};   // 32 x 32 = 1024
    char *rs = rle_to_string(runs, 3);
    int ids13[2] = {1, 3}, ids31[3] = {3, 1, 1}, ids17[2] = {1, 7};
    cur = "subset_gt";
    snprintf(v2, sizeof v2, "MAPGT\t2\t3\t2\t3\n1\t32\t32\n2\t32\t32\n3\t32\t32\n1\n2\n"
                            "1\t1\t1.0\t1.0\t19.0\t19.0\t180.5\t0\tP1,1,20,1,20,20\n"
                            "2\t1\t2.0\t2.0\t10.0\t10.0\t50.0\t0\tP2,2,12,2,12,12\n"
                            "3\t2\t0.0\t0.0\t1.0\t5.0\t5.0\t1\tS32x32:%s\n", rs);
    snprintf(v2_ac, sizeof v2_ac, "MAPGT\t2\t2\t2\t2\n1\t32\t32\n3\t32\t32\n1\n2\n"
                                  "1\t1\t1.0\t1.0\t19.0\t19.0\t180.5\t0\tP1,1,20,1,20,20\n"
                                  "3\t2\t0.0\t0.0\t1.0\t5.0\t5.0\t1\tS32x32:%s\n", rs);
    free(rs);
    put(D "g1.tsv", v1);
    put(D "g2.tsv", v2);
    {
        const char *in[2] = {D "g1.tsv", D "g2.tsv"};
        const char *want[2] = {v1_ac, v2_ac};
        int na[2] = {3, 2}, k;
        for (k = 0; k < 2; ++k) {
            char *got;
            map_gt *g = 0;
            int ni = 0, nc = 0, n = 0;
            unlink(D "sub.tsv");
            CHECK(ayt_subset_gt(in[k], ids13, 2, D "sub.tsv", err, sizeof err) == 0, "v%d: %s", k + 1, err);
            got = text_of(D "sub.tsv");
            CHECK(strcmp(got, want[k]) == 0, "v%d: the subset is\n%s\nwant\n%s", k + 1, got, want[k]);
            free(got);
            if (exists(D "sub.tsv") && map_gt_read(D "sub.tsv", &g, err, sizeof err) == 0) {
                map_gt_counts(g, &ni, &nc, &n);
                CHECK(ni == 2 && nc == 2 && n == na[k], "v%d: counts %d %d %d", k + 1, ni, nc, n);
                map_gt_free(g);
            } else {
                CHECK(0, "v%d: map_gt_read: %s", k + 1, err);
            }
            // file order whatever the order and repetition of the ids
            unlink(D "sub.tsv");
            CHECK(ayt_subset_gt(in[k], ids31, 3, D "sub.tsv", err, sizeof err) == 0, "v%d ids 3,1,1: %s", k + 1, err);
            got = text_of(D "sub.tsv");
            CHECK(strcmp(got, want[k]) == 0, "v%d ids 3,1,1 differ", k + 1);
            free(got);
        }
    }
    unlink(D "sub.tsv");
    err[0] = 0;
    CHECK(ayt_subset_gt(D "g1.tsv", ids17, 2, D "sub.tsv", err, sizeof err) == -1 && strstr(err, "7") != 0 && strstr(err, D "g1.tsv") != 0, "an unknown id: '%s'", err);
    CHECK(!exists(D "sub.tsv"), "a refused subset wrote the output");
    err[0] = 0;
    CHECK(ayt_subset_gt(D "g1.tsv", ids17, 0, D "sub.tsv", err, sizeof err) == -1 && err[0] != 0, "an empty subset: '%s'", err);
    CHECK(!exists(D "sub.tsv"), "an empty subset wrote the output");
    err[0] = 0;
    CHECK(ayt_subset_gt(D "nothere.tsv", ids13, 2, D "sub.tsv", err, sizeof err) == -1 && strstr(err, "nothere") != 0, "a missing file: '%s'", err);
    put(D "gshort.tsv", "MAPGT\t1\t3\t2\t5\n1\t32\t32\n");
    err[0] = 0;
    CHECK(ayt_subset_gt(D "gshort.tsv", ids13, 2, D "sub.tsv", err, sizeof err) == -1 && err[0] != 0, "a short file: '%s'", err);
    CHECK(coco_image_id_from_path("x/y/000000000139.jpg") == 139 && coco_image_id_from_path("COCO_val2014_000000000042.jpg") == 42, "ids from paths");
}

// ================================================================ the driver in a child
typedef void (*hook_fn)(const char *, size_t, void *);

// parameters of the hooks (they travel to the driver process as arguments)
static char hk_dir[256], hk_base[64];
static int hk_batch, hk_what;
static double hk_value;
static int hk_kind_nan;

// ayolo_train on the CPU in a fresh process (this program run again with --drive: in a GPU build parsing a net touches CUDA even for a CPU
// net, and a child forked after the parent used CUDA cannot use it), stdout to D<tag>.out, stderr to D<tag>.err; the exit status, or
// -signal. The hook and its parameters travel as arguments.
static const char *self_path;
static int hook_id(hook_fn h);
static int drive_w(const char *tag, const char *data, const char *cfg, const char *weights, int resume, long steps, hook_fn hook)
{
    char o[256], e[256], a_resume[16], a_steps[32], a_hook[16], a_batch[16], a_what[16], a_value[64], a_kind[16];
    char *argv[16];
    pid_t pid;
    int st = 0, n = 0;
    snprintf(o, sizeof o, D "%s.out", tag);
    snprintf(e, sizeof e, D "%s.err", tag);
    snprintf(a_resume, sizeof a_resume, "%d", resume);
    snprintf(a_steps, sizeof a_steps, "%ld", steps);
    snprintf(a_hook, sizeof a_hook, "%d", hook_id(hook));
    snprintf(a_batch, sizeof a_batch, "%d", hk_batch);
    snprintf(a_what, sizeof a_what, "%d", hk_what);
    snprintf(a_value, sizeof a_value, "%.17g", hk_value);
    snprintf(a_kind, sizeof a_kind, "%d", hk_kind_nan);
    argv[n++] = (char *)self_path;
    argv[n++] = "--drive";
    argv[n++] = (char *)data;
    argv[n++] = (char *)cfg;
    argv[n++] = weights ? (char *)weights : "";
    argv[n++] = a_resume;
    argv[n++] = a_steps;
    argv[n++] = a_hook;
    argv[n++] = hk_dir;
    argv[n++] = hk_base;
    argv[n++] = a_batch;
    argv[n++] = a_what;
    argv[n++] = a_value;
    argv[n++] = a_kind;
    argv[n] = 0;
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if (pid == 0) {
        struct rlimit rl = {0, 0};
        int fo, fe;
        finished = 1;
        setrlimit(RLIMIT_CORE, &rl);
        fo = open(o, O_WRONLY | O_CREAT | O_TRUNC, 0666);
        fe = open(e, O_WRONLY | O_CREAT | O_TRUNC, 0666);
        dup2(fo, 1);
        dup2(fe, 2);
        close(fo);
        close(fe);
        execv(self_path, argv);
        _exit(125);
    }
    waitpid(pid, &st, 0);
    if (WIFSIGNALED(st)) return -WTERMSIG(st);
    return WEXITSTATUS(st);
}

static int drive(const char *tag, const char *data, const char *cfg, int resume, long steps, hook_fn hook) { return drive_w(tag, data, cfg, 0, resume, steps, hook); }

static int expect_run(const char *tag, int rc, int want)
{
    char *e;
    char path[256];
    if (rc == want) return 1;
    snprintf(path, sizeof path, D "%s.err", tag);
    e = text_of(path);
    CHECK(0, "%s: exit %d, want %d; stderr ends: %s", tag, rc, want, strlen(e) > 600 ? e + strlen(e) - 600 : e);
    free(e);
    return 0;
}

static int ends_with(const char *s, const char *suffix)
{
    size_t a = strlen(s), b = strlen(suffix);
    return a >= b && strcmp(s + a - b, suffix) == 0;
}

// ---------------------------------------------------------------- hooks (statics are copied into the child by fork)

// at "commit": a copy of every committed tmp as D<name>.<batch> (state: s, last weights: w)
static void hook_copy(const char *point, size_t batch, void *arg)
{
    const char *p = arg;
    char to[300];
    if (strcmp(point, "commit")) return;
    if (ends_with(p, "_last.state.tmp")) snprintf(to, sizeof to, "%s.state_s%zu", hk_dir, batch);
    else if (ends_with(p, "_last.weights.tmp")) snprintf(to, sizeof to, "%s.last_w%zu", hk_dir, batch);
    else return;
    copy_file(p, to);
}

static void hook_log_paths(const char *point, size_t batch, void *arg)
{
    FILE *f;
    if (strcmp(point, "commit")) return;
    f = fopen(D "paths.log", "a");
    fprintf(f, "%zu %s\n", batch, (const char *)arg);
    fclose(f);
}

// SIGKILL at the state's commit of batch hk_batch
static void hook_kill(const char *point, size_t batch, void *arg)
{
    if (!strcmp(point, "commit") && (int)batch == hk_batch && ends_with(arg, "_last.state.tmp")) {
        fflush(NULL);
        kill(getpid(), SIGKILL);
    }
}

// truncates the tmp whose name ends with hk_what (0 last.weights, 1 last.state) by one byte at batch hk_batch
static void hook_truncate(const char *point, size_t batch, void *arg)
{
    struct stat sb;
    const char *suf = hk_what ? "_last.state.tmp" : "_last.weights.tmp";
    if (strcmp(point, "commit") || (int)batch != hk_batch || !ends_with(arg, suf)) return;
    if (stat(arg, &sb) == 0 && truncate(arg, sb.st_size - 1)) _exit(77);
}

// at the loss of batch hk_batch: puts a directory in the way: hk_what 0 the final _<batch>.weights, 1 the final _last.weights, 2 the tmp
static void hook_block(const char *point, size_t batch, void *arg)
{
    char p[512];
    (void)arg;
    if (strcmp(point, "loss") || (int)batch != hk_batch) return;
    if (hk_what == 0) snprintf(p, sizeof p, "%s/%s_%zu.weights", hk_dir, hk_base, batch);
    else if (hk_what == 1) snprintf(p, sizeof p, "%s/%s_last.weights", hk_dir, hk_base);
    else snprintf(p, sizeof p, "%s/%s_%zu.weights.tmp", hk_dir, hk_base, batch);
    unlink(p);
    mkdir(p, 0777);
    strcat(p, "/x");
    put(p, "x");
}

// sets one of loss, box, cls, mask at batch hk_batch to NaN, +inf or hk_value
static void hook_value(const char *point, size_t batch, void *arg)
{
    double *v = arg;
    if (!strcmp(point, "commit")) {
        hook_copy(point, batch, arg);
        return;
    }
    if (strcmp(point, "loss") || (int)batch != hk_batch) return;
    if (hk_kind_nan) {
        uint64_t bits = hk_kind_nan == 1 ? 0x7ff8000000000000ULL : 0x7ff0000000000000ULL;
        memcpy(&v[hk_what], &bits, 8);
    } else {
        v[hk_what] = hk_value;
    }
}

// after the step of batch hk_batch: weight number hk_what of layer 0 becomes NaN (the loss of that step is finite)
static void hook_weight(const char *point, size_t batch, void *arg)
{
    network *net = arg;
    uint32_t bits = hk_kind_nan == 2 ? 0x7f800000u : 0x7fc00000u;   // +inf, else a quiet NaN
    if (!strcmp(point, "commit")) {
        hook_copy(point, batch, arg);
        return;
    }
    if (strcmp(point, "weights") || (int)batch != hk_batch) return;
    memcpy(&net->layers[0].weights[hk_what], &bits, sizeof bits);
}

// ---------------------------------------------------------------- the child process of drive()
static hook_fn const HOOKS[8] = {0, hook_copy, hook_log_paths, hook_kill, hook_truncate, hook_block, hook_value, hook_weight};
static int hook_id(hook_fn h)
{
    int i;
    for (i = 0; i < 8; ++i)
        if (HOOKS[i] == h) return i;
    return 0;
}

// --drive data cfg weights resume steps hook dir base batch what value kind
static int drive_child(char **argv)
{
    int id = atoi(argv[7]), rc;
    snprintf(hk_dir, sizeof hk_dir, "%s", argv[8]);
    snprintf(hk_base, sizeof hk_base, "%s", argv[9]);
    hk_batch = atoi(argv[10]);
    hk_what = atoi(argv[11]);
    hk_value = atof(argv[12]);
    hk_kind_nan = atoi(argv[13]);
    ayt_hook = id >= 0 && id < 8 ? HOOKS[id] : 0;
    gpu_index = -1;
    rc = ayolo_train(argv[2], argv[3], argv[4][0] ? argv[4] : 0, -1, atoi(argv[5]), 0, atol(argv[6]), "./darknet");
    fflush(stdout);
    fflush(stderr);
    return rc;
}

// ---------------------------------------------------------------- the CSV
typedef struct {
    long long batch;
    double epoch, loss, box, cls, mask, lr, mos, ips, wait;
    int mem;
    char text[512];
} row_t;

// the rows of a log CSV; -1 when the header is not the D23 one; every row must have 11 fields
static int read_csv(const char *path, row_t *r, int max)
{
    char *s = text_of(path), *p, *e;
    int n = 0;
    const char *head = "batch,epoch,loss,box,cls,mask,lr,mos,ips,wait,mem\n";
    if (strncmp(s, head, strlen(head))) {
        free(s);
        return -1;
    }
    for (p = s + strlen(head); *p && n < max; p = e + 1) {
        int used = 0, commas = 0;
        const char *q;
        row_t *x = &r[n];
        e = strchr(p, '\n');
        if (!e) break;
        *e = 0;
        snprintf(x->text, sizeof x->text, "%s", p);
        for (q = p; *q; ++q) commas += *q == ',';
        if (commas != 10 || sscanf(p, "%lld,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%d%n", &x->batch, &x->epoch, &x->loss, &x->box, &x->cls, &x->mask, &x->lr, &x->mos, &x->ips, &x->wait, &x->mem, &used) != 11 ||
            p[used]) {
            free(s);
            return -2;
        }
        ++n;
    }
    free(s);
    return n;
}

// ---------------------------------------------------------------- the twin: the data stream rebuilt from the spec
typedef struct {
    ayolo_labels *L;
    char *paths[3];
    int threads, seed;
    ayolo_params P;
} twin_t;

static void twin_init(twin_t *t, float mosaic, int plane, int seed, int threads)
{
    char err[256];
    t->L = 0;
    if (ayolo_labels_read(D "p.ayl", &t->L, err, sizeof err)) CHECK(0, "the packed file: %s", err);
    t->paths[0] = (char *)IMG[0];
    t->paths[1] = (char *)IMG[1];
    t->paths[2] = (char *)IMG[2];
    t->seed = seed;
    t->threads = threads;
    t->P = ayolo_params_default();
    t->P.mosaic = mosaic;
    t->P.area_thr = plane ? 0.01f : 0.1f;
}

typedef struct {
    double loss, box, cls, mask, lr;
} step_t;

// batch b of the stream, trained: loss as train_network returns it, the parts per image and head
static step_t twin_step(twin_t *t, network *net, int b, float mosaic)
{
    load_args a;
    data d;
    pthread_t th;
    step_t s;
    double parts[DETECT_PARTS], heads = 0;
    int i, imgs = net->batch * net->subdivisions, plane = 0, head = -1, proto = -1;
    for (i = 0; i < net->n; ++i) {
        if (net->layers[i].type == PROTO) proto = i;
        if (net->layers[i].type == DETECT) head = i;
        if (net->layers[i].cost) heads += 1;
    }
    plane = proto >= 0;
    memset(&a, 0, sizeof a);
    a.type = AYOLO_DATA;
    a.w = net->w;
    a.h = net->h;
    a.n = imgs;
    a.m = 3;
    a.classes = 3;
    a.num_boxes = 6;
    a.ay_labels = t->L;
    a.paths = t->paths;
    a.ay_seed = (unsigned long long)t->seed;
    a.ay_first = (b - 1) * imgs;
    a.ay_plane = plane;
    a.ay_plane_first = plane && net->layers[proto].truth_offset < net->layers[head].truth_offset;
    a.ay = t->P;
    a.ay.mosaic = mosaic;
    a.threads = t->threads;
    a.d = &d;
    th = load_data(a);
    pthread_join(th, 0);
    network_loss_parts_reset(net);
    s.loss = train_network(net, d);
    network_loss_parts(net, parts);
    s.box = parts[0] / (heads * imgs);
    s.cls = parts[1] / (heads * imgs);
    s.mask = parts[2] / (heads * imgs);
    s.lr = get_current_rate(net);
    free_data(d);
    return s;
}

static int close_rel(double a, double b, double rel) { return fabs(a - b) <= rel * fabs(b) + 1e-300; }

// ================================================================ 8 schedule
static void stmt8_schedule(void)
{
    // step s uses b = s; below burn_in = 4: lr (b/4)^power; then min + (lr - min)(1 + cos(pi p))/2, p = (b - 4)/(10 - 4), held from p = 1:
    // b = 5: cos(pi/6) = .8660254: .01 + .09 * 1.8660254/2 = .09397114; b = 6: .01 + .09 * .75 = .0775; b = 7: .055; b = 8: .0325;
    // b = 9: .01 + .09 * (1 - .8660254)/2 = .01602886; b = 10 and 11: .01
    static const double want[11] = {0.025, 0.05, 0.075, 0.1, 0.09397114, 0.0775, 0.055, 0.0325, 0.01602886, 0.01, 0.01};
    tcfg c = tiny_default();
    row_t rows[16];
    network *net;
    int s, n;
    cur = "schedule";
    c.batch = 2;
    c.subdiv = 1;
    c.lr = 0.1;
    c.burn_in = 4;
    c.power = 1;
    c.max_batches = 10;
    c.min_lr = 0.01;
    write_tiny(D "sch.cfg", &c);
    write_data(D "sch.data", "sch", "log_every = 1\n");
    if (expect_run("sch", drive("sch", D "sch.data", D "sch.cfg", 0, 0, 0), 0)) {
        n = read_csv(D "bk_sch/sch_log.csv", rows, 16);
        CHECK(n == 10, "%d rows in the log, want 10", n);
        for (s = 0; s < n && s < 10; ++s) CHECK(rows[s].batch == s + 1 && close_rel(rows[s].lr, want[s], 1e-6), "step %d: logged lr %.10g, want %.10g", s + 1, rows[s].lr, want[s]);
    }
    net = parse_seeded(D "sch.cfg", 1);
    if (net) {
        for (s = 0; s < 10; ++s) {
            data d = synth(net, 40 + s);
            train_network(net, d);
            free_data(d);
            CHECK(close_rel(get_current_rate(net), want[s], 1e-6), "step %d: get_current_rate after the step %.10g, want %.10g", s + 1, (double)get_current_rate(net), want[s]);
        }
        *net->seen = 11 * 2;
        CHECK(close_rel(get_current_rate(net), want[10], 1e-6), "b = 11: %.10g", (double)get_current_rate(net));
        free_network(net);
    }
    // power 2: .1 * (1/4)^2 = .00625 at step 1
    c.power = 2;
    write_tiny(D "sch2.cfg", &c);
    write_data(D "sch2.data", "sch2", "log_every = 1\n");
    if (expect_run("sch2", drive("sch2", D "sch2.data", D "sch2.cfg", 0, 1, 0), 0)) {
        n = read_csv(D "bk_sch2/sch2_log.csv", rows, 16);
        CHECK(n == 1 && close_rel(rows[0].lr, 0.00625, 1e-6), "power 2 step 1: %d rows, lr %.10g", n, n > 0 ? rows[0].lr : -1.0);
    }
    // constant: lr from burn_in on
    c.power = 1;
    c.policy = "constant";
    write_tiny(D "sch3.cfg", &c);
    write_data(D "sch3.data", "sch3", "log_every = 1\n");
    if (expect_run("sch3", drive("sch3", D "sch3.data", D "sch3.cfg", 0, 6, 0), 0)) {
        static const double k[6] = {0.025, 0.05, 0.075, 0.1, 0.1, 0.1};
        n = read_csv(D "bk_sch3/sch3_log.csv", rows, 16);
        CHECK(n == 6, "constant: %d rows", n);
        for (s = 0; s < n && s < 6; ++s) CHECK(close_rel(rows[s].lr, k[s], 1e-6), "constant step %d: %.10g, want %.10g", s + 1, rows[s].lr, k[s]);
    }
    // one weight, no decay, |gradient| far above eps: AdamW's first step is lr * sign
    putf(D "one.cfg", "[net]\nbatch=1\nheight=1\nwidth=1\nchannels=1\nadamw=1\nlearning_rate=0.1\ndecay=0\nB1=0.9\nB2=0.999\neps=0.00000001\n"
                      "policy=cosine\nburn_in=4\npower=1\nmin_lr=0.01\nmax_batches=10\n\n[convolutional]\nfilters=1\nsize=1\nstride=1\npad=0\nactivation=linear\n\n[cost]\ntype=sse\n");
    net = parse_seeded(D "one.cfg", 1);
    if (net) {
        float w, b;
        net->layers[0].weights[0] = 0;
        net->layers[0].biases[0] = 0;
        net->input[0] = 1;
        net->truth[0] = 100;
        train_network_datum(net);
        w = net->layers[0].weights[0];
        b = net->layers[0].biases[0];
        CHECK(fabs(w - 0.025) <= 1e-6 * 0.025 && fabs(b - 0.025) <= 1e-6 * 0.025, "AdamW step 1: weight %.10g bias %.10g, want +0.025", (double)w, (double)b);
        free_network(net);
    } else {
        CHECK(0, "the one-weight cfg does not parse");
    }
}

// ================================================================ 9 ema
// the weights file of spec F5: int 0, 2, 0, size_t seen, the tensors; 0 when it holds exactly the values src[k] (bytes)
static int weights_hold(const char *path, uint64_t seen, int nt, const uint64_t *size, const unsigned char *const *src)
{
    size_t len = 0, at = 20;
    unsigned char *w = (unsigned char *)slurp(path, &len);
    int k, ok = 1;
    if (!w || len < 20) {
        free(w);
        return -1;
    }
    ok = le32(w) == 0 && le32(w + 4) == 2 && le32(w + 8) == 0 && le64(w + 12) == seen;
    for (k = 0; ok && k < nt; ++k) {
        size_t b = 4 * (size_t)size[k];
        ok = at + b <= len && memcmp(w + at, src[k], b) == 0;
        at += b;
    }
    ok = ok && at == len;
    free(w);
    return ok ? 0 : -2;
}

static void stmt9_ema(void)
{
    tcfg c = tiny_default();
    int grad[TXMAX], nt, s, k;
    network *w0, *twin;
    twin_t t;
    tx tw[TXMAX];
    double *e[TXMAX];
    cur = "ema";
    c.batch = 2;
    c.subdiv = 1;
    c.max_batches = 3;
    write_tiny(D "ema.cfg", &c);
    write_data(D "ema.data", "ema", "save_every = 1\nlog_every = 1\n");
    nt = grads_of(D "ema.cfg", grad);
    snprintf(hk_dir, sizeof hk_dir, D "ema");
    if (!expect_run("ema", drive("ema", D "ema.data", D "ema.cfg", 0, 0, hook_copy), 0)) return;
    w0 = parse_seeded(D "ema.cfg", 1);   // the data cfg's default seed is 1
    twin = parse_seeded(D "ema.cfg", 1);
    if (!w0 || !twin) {
        CHECK(0, "the cfg does not parse");
        return;
    }
    twin_init(&t, 0.5f, 0, 1, 2);
    tlist(w0, tw);
    for (k = 0; k < nt; ++k) {
        size_t j;
        e[k] = malloc(tw[k].n * sizeof(double));
        for (j = 0; j < tw[k].n; ++j) e[k][j] = tw[k].p[j];
    }
    for (s = 1; s <= 3; ++s) {
        char path[256];
        stf st;
        tx ttw[TXMAX];
        int bad_shadow = -1, bad_raw = -1;
        twin_step(&t, twin, s, 0.5f);
        tlist(twin, ttw);
        snprintf(path, sizeof path, D "ema.state_s%d", s);
        if (stf_read(path, grad, nt, &st) != 0) {
            CHECK(0, "step %d: no state copy at %s", s, path);
            stf_free(&st);
            continue;
        }
        CHECK(st.batch == (uint64_t)s && st.seen == (uint64_t)(2 * s) && st.t == (uint64_t)s && (st.flags & 1), "step %d: header batch %llu seen %llu t %llu flags %u", s, (unsigned long long)st.batch,
              (unsigned long long)st.seen, (unsigned long long)st.t, st.flags);
        for (k = 0; k < nt; ++k) {
            size_t j;
            const float *raw = (const float *)(const void *)st.val[k];
            if (bad_raw < 0 && memcmp(st.val[k], ttw[k].p, 4 * ttw[k].n)) bad_raw = k;
            for (j = 0; j < tw[k].n; ++j) {
                float rv, sv;
                double want, scale;
                memcpy(&rv, &raw[j], 4);
                memcpy(&sv, st.ema[k] + 4 * j, 4);
                want = 0.9 * e[k][j] + 0.1 * rv;
                scale = fabs(0.9 * e[k][j]) + fabs(0.1 * rv) + 1e-30;
                if (fabs(sv - want) > 1e-6 * scale && bad_shadow < 0) bad_shadow = k;
                e[k][j] = want;
            }
        }
        // the raw weights equal those of the twin that never checkpoints: the swap was undone and the next step is untouched
        CHECK(bad_raw < 0, "step %d: raw tensor %d differs from the twin that never checkpoints", s, bad_raw);
        CHECK(bad_shadow < 0, "step %d: shadow tensor %d is not 0.9 s + 0.1 w", s, bad_shadow);
        {
            const unsigned char *src[TXMAX];
            char wpath[256];
            for (k = 0; k < nt; ++k) src[k] = st.ema[k];
            snprintf(wpath, sizeof wpath, D "ema.last_w%d", s);
            CHECK(weights_hold(wpath, 2 * s, nt, st.size, src) == 0, "step %d: _last.weights does not hold the shadow (header 20 bytes, seen %d)", s, 2 * s);
        }
        stf_free(&st);
    }
    {
        stf st;
        const unsigned char *src[TXMAX];
        if (stf_read(D "bk_ema/ema_last.state", grad, nt, &st) == 0) {
            for (k = 0; k < nt; ++k) src[k] = st.ema[k];
            CHECK(weights_hold(D "bk_ema/ema_last.weights", 6, nt, st.size, src) == 0, "_last.weights after step 3 does not hold the shadow");
            CHECK(weights_hold(D "bk_ema/ema_3.weights", 6, nt, st.size, src) == 0, "_3.weights does not hold the shadow");
            CHECK(weights_hold(D "bk_ema/ema_final.weights", 6, nt, st.size, src) == 0, "_final.weights does not hold the shadow");
        } else {
            CHECK(0, "no final state");
        }
        stf_free(&st);
    }
    for (k = 0; k < nt; ++k) free(e[k]);
    free_network(w0);
    free_network(twin);
    // ema 0: the weights files hold the raw weights
    c.ema = 0;
    write_tiny(D "raw.cfg", &c);
    write_data(D "raw.data", "raw", "");
    if (expect_run("raw", drive("raw", D "raw.data", D "raw.cfg", 0, 0, 0), 0)) {
        stf st;
        const unsigned char *src[TXMAX];
        if (stf_read(D "bk_raw/raw_last.state", grad, nt, &st) == 0) {
            CHECK(!(st.flags & 1), "the ema 0 state has an EMA");
            for (k = 0; k < nt; ++k) src[k] = st.val[k];
            CHECK(weights_hold(D "bk_raw/raw_last.weights", 6, nt, st.size, src) == 0, "_last.weights of an ema 0 net does not hold the raw weights");
            CHECK(weights_hold(D "bk_raw/raw_final.weights", 6, nt, st.size, src) == 0, "_final.weights of an ema 0 net does not hold the raw weights");
        } else {
            CHECK(0, "no ema 0 state");
        }
        stf_free(&st);
    }
}

// ================================================================ 11 resume_exact, 15 (the log sums)
static void check_sums(const char *what, const row_t *r, int n)
{
    int i;
    for (i = 0; i < n; ++i)
        CHECK(fabs(r[i].loss - (r[i].box + r[i].cls + r[i].mask)) <= 3e-5 + 2e-6 * r[i].loss, "%s row %d: loss %.5f, box + cls + mask %.5f", what, i + 1, r[i].loss, r[i].box + r[i].cls + r[i].mask);
}

static void resume_one(const char *tag, int plane)
{
    tcfg c = tiny_default();   // imgs 4 in 2 subdivisions, max_batches 6, ema .9, adamw
    char a[64], b[64], cc[64], cfg[96], da[96], db[96], dc[96], p[256], q[256];
    int grad[TXMAX], nt, na, nb, nc, i;
    row_t ra[16], rb[16], rc[16];
    c.plane = plane;
    snprintf(cfg, sizeof cfg, D "%s.cfg", tag);
    write_tiny(cfg, &c);
    nt = grads_of(cfg, grad);
    snprintf(a, sizeof a, "%sA", tag);
    snprintf(b, sizeof b, "%sB", tag);
    snprintf(cc, sizeof cc, "%sC", tag);
    snprintf(da, sizeof da, D "%s.data", a);
    snprintf(db, sizeof db, D "%s.data", b);
    snprintf(dc, sizeof dc, D "%s.data", cc);
    write_data(da, a, "mosaic = 1\nlog_every = 1\nflip_lr = 0.5\nhsv_h = 0.05\n");
    write_data(db, b, "mosaic = 1\nlog_every = 1\nflip_lr = 0.5\nhsv_h = 0.05\n");
    write_data(dc, cc, "mosaic = 1\nlog_every = 1\nflip_lr = 0.5\nhsv_h = 0.05\n");
    if (!expect_run(a, drive(a, da, cfg, 0, 0, 0), 0)) return;
    if (!expect_run(b, drive(b, db, cfg, 0, 3, 0), 0)) return;
    snprintf(p, sizeof p, D "bk_%s/%s_3.weights", b, tag);
    CHECK(exists(p), "%s: no _3.weights after -steps 3", tag);
    copy_file(p, D "w3.weights");
    if (!expect_run(b, drive(b, db, cfg, 1, 0, 0), 0)) return;
    {
        static const char *files[3] = {"_last.state", "_last.weights", "_final.weights"};
        for (i = 0; i < 3; ++i) {
            snprintf(p, sizeof p, D "bk_%s/%s%s", a, tag, files[i]);
            snprintf(q, sizeof q, D "bk_%s/%s%s", b, tag, files[i]);
            CHECK(same_file(p, q), "%s: %s differs after 3 + resume + 3 steps", tag, files[i]);
        }
    }
    snprintf(p, sizeof p, D "bk_%s/%s_log.csv", a, tag);
    na = read_csv(p, ra, 16);
    snprintf(q, sizeof q, D "bk_%s/%s_log.csv", b, tag);
    nb = read_csv(q, rb, 16);
    CHECK(na == 6 && nb == 6, "%s: %d and %d log rows, want 6", tag, na, nb);
    for (i = 3; i < 6 && i < na && i < nb; ++i) {
        CHECK(rb[i].batch == i + 1 && ra[i].loss == rb[i].loss && ra[i].box == rb[i].box && ra[i].cls == rb[i].cls && ra[i].mask == rb[i].mask && ra[i].lr == rb[i].lr && ra[i].mos == rb[i].mos,
              "%s step %d: '%s' against '%s'", tag, i + 1, ra[i].text, rb[i].text);
    }
    check_sums(tag, ra, na > 0 ? na : 0);
    if (plane) CHECK(na == 6 && ra[0].mask > 0 && ra[5].mask > 0, "%s: no mask loss in the log", tag);
    // weights only (no state): moments, the update count and the shadow are lost, so the run is another one
    if (!expect_run(cc, drive_w(cc, dc, cfg, D "w3.weights", 0, 0, 0), 0)) return;
    snprintf(p, sizeof p, D "bk_%s/%s_log.csv", cc, tag);
    nc = read_csv(p, rc, 16);
    CHECK(nc == 3 && rc[0].batch == 4 && rc[2].batch == 6, "%s weights only: %d rows from batch %lld", tag, nc, nc > 0 ? rc[0].batch : -1);
    {
        stf sa, sc;
        int differ = 0, k, ok;
        snprintf(p, sizeof p, D "bk_%s/%s_last.state", a, tag);
        snprintf(q, sizeof q, D "bk_%s/%s_last.state", cc, tag);
        ok = stf_read(p, grad, nt, &sa) == 0;
        ok = stf_read(q, grad, nt, &sc) == 0 && ok;
        CHECK(ok, "%s: the states do not read", tag);
        if (ok) {
            for (k = 0; k < nt; ++k) differ += memcmp(sa.val[k], sc.val[k], 4 * (size_t)sa.size[k]) != 0;
            CHECK(differ > 0 && sc.t == 3 && sa.t == 6, "%s weights only: %d tensors differ, t %llu and %llu", tag, differ, (unsigned long long)sc.t, (unsigned long long)sa.t);
        }
        stf_free(&sa);
        stf_free(&sc);
    }
}

static void stmt11_resume_exact(void)
{
    cur = "resume_exact";
    resume_one("rx", 0);
    resume_one("rxp", 1);
}

// ================================================================ 13 atomic
static void keep_step1(const char *bk, const char *base)
{
    static const char *files[3] = {"_last.state", "_last.weights", "_1.weights"};
    int i;
    for (i = 0; i < 3; ++i) {
        char p[300], q[300];
        snprintf(p, sizeof p, "%s/%s%s", bk, base, files[i]);
        snprintf(q, sizeof q, D "keep_%d", i);
        unlink(q);
        CHECK(copy_file(p, q) == 0, "no %s after step 1", p);
    }
}

static int is_kept(const char *bk, const char *base, int i)
{
    static const char *files[3] = {"_last.state", "_last.weights", "_1.weights"};
    char p[300], q[300];
    snprintf(p, sizeof p, "%s/%s%s", bk, base, files[i]);
    snprintf(q, sizeof q, D "keep_%d", i);
    return same_file(p, q);
}

// a fresh run of one step in bk_<tag>, its step-1 files kept
static int one_step(const char *tag, const char *data, const char *cfg)
{
    char bk[256];
    snprintf(bk, sizeof bk, D "bk_%s", tag);
    write_data(data, tag, "save_every = 1\n");
    if (!expect_run(tag, drive(tag, data, cfg, 0, 1, 0), 0)) return 0;
    keep_step1(bk, "at");
    snprintf(hk_dir, sizeof hk_dir, "%s", bk);
    snprintf(hk_base, sizeof hk_base, "at");
    hk_batch = 2;
    return 1;
}

// ayt_commit called directly (review of M2d2): a tmp of the wrong size is removed and the final file stays as it was
static void stmt13_commit_direct(void)
{
    char err[256] = "", *t;
    cur = "atomic";
    put(D "cm.final", "old content");
    put(D "cm.tmp", "short");
    CHECK(ayt_commit(D "cm.tmp", D "cm.final", 11, err, sizeof err) == -1 && strstr(err, "cm.final: wrote 5 bytes, expected 11") != 0, "a short tmp: '%s'", err);
    CHECK(!exists(D "cm.tmp"), "a short tmp was left");
    t = text_of(D "cm.final");
    CHECK(!strcmp(t, "old content"), "a short tmp replaced the final file: '%s'", t);
    free(t);
    put(D "cm.tmp", "new content");
    CHECK(ayt_commit(D "cm.tmp", D "cm.final", 11, err, sizeof err) == 0, "a tmp of the right size: '%s'", err);
    t = text_of(D "cm.final");
    CHECK(!exists(D "cm.tmp") && !strcmp(t, "new content"), "after the commit the tmp is %s and the final file '%s'", exists(D "cm.tmp") ? "left" : "gone", t);
    free(t);
    CHECK(ayt_commit(D "cm.none", D "cm.final", 11, err, sizeof err) == -1 && strstr(err, "wrote 0 bytes, expected 11") != 0, "a missing tmp: '%s'", err);
    mkdir(D "cm.dir", 0777);
    put(D "cm.tmp", "new content");
    CHECK(ayt_commit(D "cm.tmp", D "cm.dir", 11, err, sizeof err) == -1 && strstr(err, "cannot rename") != 0 && !exists(D "cm.tmp"), "a rename onto a directory: '%s', tmp %s", err, exists(D "cm.tmp") ? "left" : "gone");
}

static void stmt13_atomic(void)
{
    tcfg c = tiny_default();
    int rc;
    cur = "atomic";
    c.batch = 2;
    c.subdiv = 1;
    c.max_batches = 3;
    write_tiny(D "at.cfg", &c);
    // (a) SIGKILL while the state's tmp exists
    if (one_step("atk", D "atk.data", D "at.cfg")) {
        rc = drive("atk", D "atk.data", D "at.cfg", 1, 0, hook_kill);
        CHECK(rc == -SIGKILL, "(a) the run ended with %d, want SIGKILL", rc);
        CHECK(is_kept(D "bk_atk", "at", 0) && is_kept(D "bk_atk", "at", 1) && is_kept(D "bk_atk", "at", 2), "(a) a kill changed _last.state, _last.weights or _1.weights");
        CHECK(exists(D "bk_atk/at_last.state.tmp"), "(a) no state tmp left by the kill");
        CHECK(!exists(D "bk_atk/at_2.weights"), "(a) _2.weights was renamed before the checkpoint was complete");
        if (expect_run("atk", drive("atk", D "atk.data", D "at.cfg", 1, 0, 0), 0)) {
            CHECK(sh("ls " D "bk_atk/*.tmp > /dev/null 2>&1") != 0, "(a) the next successful checkpoint left a tmp");
            CHECK(!is_kept(D "bk_atk", "at", 0) && exists(D "bk_atk/at_3.weights"), "(a) the resumed run did not go on");
        }
    }
    // (b) a short file: the run stops with status 1 and the final names are untouched
    for (hk_what = 0; hk_what < 2; ++hk_what) {
        const char *tag = hk_what ? "atts" : "attw";
        int what = hk_what;
        char data[96];
        snprintf(data, sizeof data, D "%s.data", tag);
        if (!one_step(tag, data, D "at.cfg")) continue;
        hk_what = what;
        rc = drive(tag, data, D "at.cfg", 1, 0, hook_truncate);
        {
            char path[320], *e;
            struct stat sb;
            char want[512];
            long full;
            char bk[128];
            snprintf(bk, sizeof bk, D "bk_%s", tag);
            snprintf(path, sizeof path, "%s/at_last.%s", bk, what ? "state" : "weights");
            full = stat(path, &sb) == 0 ? (long)sb.st_size : -1;   // the step-1 file has the size of every checkpoint file
            snprintf(want, sizeof want, "train: %s: wrote %ld bytes, expected %ld", path, full - 1, full);
            snprintf(path, sizeof path, D "%s.err", tag);
            e = text_of(path);
            CHECK(rc == 1, "(b) %s: exit %d", tag, rc);
            CHECK(strstr(e, want) != 0, "(b) %s: stderr lacks '%s': %s", tag, want, strlen(e) > 300 ? e + strlen(e) - 300 : e);
            free(e);
            CHECK(is_kept(bk, "at", 0) && is_kept(bk, "at", 1) && is_kept(bk, "at", 2), "(b) %s: a final name changed", tag);
            snprintf(path, sizeof path, "%s/at_2.weights", bk);
            CHECK(!exists(path), "(b) %s: _2.weights was renamed although a file of the checkpoint is short", tag);
        }
        hk_what = what;
    }
    // (c) the order: _<s>.weights, _last.weights, _last.state
    {
        char *log, want[1024];
        unlink(D "paths.log");
        write_data(D "ato.data", "ato", "save_every = 1\n");
        if (expect_run("ato", drive("ato", D "ato.data", D "at.cfg", 0, 2, hook_log_paths), 0)) {
            log = text_of(D "paths.log");
            snprintf(want, sizeof want, "1 %s_1.weights.tmp\n1 %s_last.weights.tmp\n1 %s_last.state.tmp\n2 %s_2.weights.tmp\n2 %s_last.weights.tmp\n2 %s_last.state.tmp\n", D "bk_ato/at", D "bk_ato/at", D "bk_ato/at",
                     D "bk_ato/at", D "bk_ato/at", D "bk_ato/at");
            CHECK(strcmp(log, want) == 0, "(c) the commits are\n%swant\n%s", log, want);
            free(log);
            // (e) the two weights files of one checkpoint are equal
            CHECK(same_file(D "bk_ato/at_2.weights", D "bk_ato/at_last.weights"), "(e) _2.weights and _last.weights differ");
        }
    }
    // the renames happen in that order: a blocked final name stops every later rename
    if (one_step("atr0", D "atr0.data", D "at.cfg")) {
        hk_what = 0;   // _2.weights blocked: the first rename fails, _last.* stay
        rc = drive("atr0", D "atr0.data", D "at.cfg", 1, 0, hook_block);
        CHECK(rc == 1, "(c) blocked _2.weights: exit %d", rc);
        CHECK(is_kept(D "bk_atr0", "at", 0) && is_kept(D "bk_atr0", "at", 1), "(c) _last.state or _last.weights renamed before _2.weights");
    }
    if (one_step("atr1", D "atr1.data", D "at.cfg")) {
        hk_what = 1;   // _last.weights blocked: _2.weights is renamed first, the state after
        rc = drive("atr1", D "atr1.data", D "at.cfg", 1, 0, hook_block);
        CHECK(rc == 1, "(c) blocked _last.weights: exit %d", rc);
        CHECK(exists(D "bk_atr1/at_2.weights"), "(c) _2.weights was not renamed first");
        CHECK(is_kept(D "bk_atr1", "at", 0), "(c) the state was renamed before _last.weights");
    }
    // (d) a backup directory that cannot take the file: a message and status 1
    if (one_step("atu", D "atu.data", D "at.cfg")) {
        char *e;
        hk_what = 2;
        rc = drive("atu", D "atu.data", D "at.cfg", 1, 0, hook_block);
        e = text_of(D "atu.err");
        CHECK(rc == 1 && strstr(e, "train: ") != 0 && strstr(e, "at_2.weights.tmp") != 0, "(d) exit %d, stderr: %s", rc, strlen(e) > 300 ? e + strlen(e) - 300 : e);
        free(e);
        CHECK(is_kept(D "bk_atu", "at", 0) && is_kept(D "bk_atu", "at", 1), "(d) a final name changed");
    }
}

// 1 when every float after the 20-byte header of a weights file has an exponent other than all ones; -1 when the file cannot be read
static int weights_file_finite(const char *path)
{
    FILE *f = fopen(path, "rb");
    unsigned char hdr[20];
    uint32_t u;
    int ok = 1;
    if (!f) return -1;
    if (fread(hdr, 1, sizeof hdr, f) != sizeof hdr) {
        fclose(f);
        return -1;
    }
    while (fread(&u, sizeof u, 1, f) == 1)
        if (((u >> 23) & 255) == 255) ok = 0;
    fclose(f);
    return ok;
}

// ================================================================ 14 nonfinite
static void stmt14_nonfinite(void)
{
    static const struct { const char *tag; int what, kind; } T[4] = {{"nf0", 0, 1}, {"nf1", 1, 2}, {"nf2", 3, 1}, {"nf3", 2, 1}};
    tcfg c = tiny_default();
    int k;
    cur = "nonfinite";
    c.batch = 2;
    c.subdiv = 1;
    c.max_batches = 5;
    write_tiny(D "nf.cfg", &c);
    for (k = 0; k < 4; ++k) {
        char data[96], copy[128], p[256], want[512], *e;
        row_t rows[16];
        int rc, n;
        snprintf(data, sizeof data, D "%s.data", T[k].tag);
        write_data(data, T[k].tag, "save_every = 2\nlog_every = 1\n");
        snprintf(hk_dir, sizeof hk_dir, D "%s", T[k].tag);
        hk_batch = 3;
        hk_what = T[k].what;
        hk_kind_nan = T[k].kind;
        rc = drive(T[k].tag, data, D "nf.cfg", 0, 0, hook_value);
        snprintf(p, sizeof p, D "%s.err", T[k].tag);
        e = text_of(p);
        CHECK(rc == 1, "%s (value %d): exit %d, want 1", T[k].tag, T[k].what, rc);
        CHECK(strstr(e, "train: loss is not finite at batch 3 (box ") && strstr(e, ", cls ") && strstr(e, ", mask "), "%s: message: %s", T[k].tag, strlen(e) > 400 ? e + strlen(e) - 400 : e);
        snprintf(want, sizeof want, "); stopping, the last checkpoint is " D "bk_%s/nf_last.state (batch 2)", T[k].tag);
        CHECK(strstr(e, want) != 0, "%s: stderr lacks '%s'", T[k].tag, want);
        free(e);
        snprintf(p, sizeof p, D "bk_%s/nf_last.state", T[k].tag);
        snprintf(copy, sizeof copy, D "%s.state_s2", T[k].tag);
        CHECK(same_file(p, copy), "%s: _last.state is not the one of batch 2", T[k].tag);
        snprintf(p, sizeof p, D "bk_%s/nf_3.weights", T[k].tag);
        CHECK(!exists(p), "%s: _3.weights was written", T[k].tag);
        snprintf(p, sizeof p, D "bk_%s/nf_final.weights", T[k].tag);
        CHECK(!exists(p), "%s: _final.weights was written", T[k].tag);
        snprintf(p, sizeof p, D "bk_%s/nf_log.csv", T[k].tag);
        n = read_csv(p, rows, 16);
        CHECK(n == 2 && rows[0].batch == 1 && rows[1].batch == 2, "%s: %d log rows", T[k].tag, n);
    }
    // before any checkpoint
    {
        char *e;
        int rc;
        write_data(D "nfn.data", "nfn", "save_every = 2\nlog_every = 1\n");
        snprintf(hk_dir, sizeof hk_dir, D "nfn");
        hk_batch = 1;
        hk_what = 0;
        hk_kind_nan = 1;
        rc = drive("nfn", D "nfn.data", D "nf.cfg", 0, 0, hook_value);
        e = text_of(D "nfn.err");
        CHECK(rc == 1 && strstr(e, "train: loss is not finite at batch 1 (") && strstr(e, "stopping, no checkpoint was written yet"), "no checkpoint yet: exit %d, %s", rc, strlen(e) > 400 ? e + strlen(e) - 400 : e);
        free(e);
        CHECK(!exists(D "bk_nfn/nf_last.state") && !exists(D "bk_nfn/nf_last.weights"), "a checkpoint was written after a NaN at step 1");
    }
    // a weight that is NaN while the loss of the step is finite (the review's case: the clamp in the detect loss hides a NaN logit)
    {
        char *e, p[256];
        int rc;
        write_data(D "nfw.data", "nfw", "save_every = 2\nlog_every = 1000\n");   // batch 3 is neither a log nor a save step
        snprintf(hk_dir, sizeof hk_dir, D "nfw");
        hk_batch = 3;
        hk_what = 5;
        hk_kind_nan = 1;
        rc = drive("nfw", D "nfw.data", D "nf.cfg", 0, 0, hook_weight);
        e = text_of(D "nfw.err");
        CHECK(rc == 1 && strstr(e, "train: weights are not finite at batch 3 (layer 0 weights, value 5); stopping, the last checkpoint is " D "bk_nfw/nf_last.state (batch 2)"), "weight NaN: exit %d, %s", rc,
              strlen(e) > 400 ? e + strlen(e) - 400 : e);
        free(e);
        snprintf(p, sizeof p, D "bk_nfw/nf_last.state");
        CHECK(same_file(p, D "nfw.state_s2"), "the state is not the one of batch 2");
        CHECK(!exists(D "bk_nfw/nf_3.weights") && !exists(D "bk_nfw/nf_final.weights"), "a checkpoint of the NaN batch was written");
        CHECK(weights_file_finite(D "bk_nfw/nf_last.weights") == 1, "_last.weights holds a non-finite value");
    }
    // an infinite weight at step 2, before any checkpoint
    {
        char *e;
        int rc;
        write_data(D "nfi.data", "nfi", "save_every = 2\nlog_every = 1000\n");
        snprintf(hk_dir, sizeof hk_dir, D "nfi");
        hk_batch = 2;
        hk_what = 7;
        hk_kind_nan = 2;
        rc = drive("nfi", D "nfi.data", D "nf.cfg", 0, 0, hook_weight);
        e = text_of(D "nfi.err");
        CHECK(rc == 1 && strstr(e, "train: weights are not finite at batch 2 (layer 0 weights, value 7); stopping, no checkpoint was written yet"), "weight inf: exit %d, %s", rc, strlen(e) > 400 ? e + strlen(e) - 400 : e);
        free(e);
        CHECK(!exists(D "bk_nfi/nf_last.state") && !exists(D "bk_nfi/nf_last.weights") && !exists(D "bk_nfi/nf_2.weights"), "a checkpoint of the batch with the infinite weight was written");
        hk_kind_nan = 0;
    }
    // a real divergence: the learning rate 1e30 drives the weights to NaN; whichever of the loss and the weights notices it first, the run
    // stops with status 1 and every file it wrote is finite
    {
        tcfg d = tiny_default();
        char *e, p[256];
        int rc, k;
        static const char *const FILES[] = {"nfd_2.weights", "nfd_4.weights", "nfd_last.weights", "nfd_final.weights"};
        d.batch = 2;
        d.subdiv = 1;
        d.max_batches = 8;
        d.burn_in = 0;
        d.lr = 1e30;
        write_tiny(D "nfd.cfg", &d);
        write_data(D "nfd.data", "nfd", "save_every = 2\nlog_every = 1\n");
        snprintf(hk_dir, sizeof hk_dir, D "nfd");
        rc = drive("nfd", D "nfd.data", D "nfd.cfg", 0, 0, 0);
        e = text_of(D "nfd.err");
        CHECK(rc == 1 && (strstr(e, "train: weights are not finite at batch ") || strstr(e, "train: loss is not finite at batch ")), "divergence: exit %d, %s", rc, strlen(e) > 400 ? e + strlen(e) - 400 : e);
        free(e);
        for (k = 0; k < 4; ++k) {
            snprintf(p, sizeof p, D "bk_nfd/%s", FILES[k]);
            CHECK(!exists(p) || weights_file_finite(p) == 1, "%s holds a non-finite value", FILES[k]);
        }
        CHECK(!exists(D "bk_nfd/nfd_final.weights"), "_final.weights was written after a divergence");
    }
    // a huge but finite loss does not stop
    {
        int rc;
        write_data(D "nfh.data", "nfh", "save_every = 2\nlog_every = 1\n");
        snprintf(hk_dir, sizeof hk_dir, D "nfh");
        hk_batch = 3;
        hk_what = 0;
        hk_kind_nan = 0;
        hk_value = 1e300;
        rc = drive("nfh", D "nfh.data", D "nf.cfg", 0, 0, hook_value);
        CHECK(rc == 0 && exists(D "bk_nfh/nf_final.weights"), "a loss of 1e300 stopped the run (exit %d)", rc);
    }
}

// ================================================================ 15 parts
static double forward_cost(network *net, double parts[DETECT_PARTS])
{
    int head = -1, i;
    for (i = 0; i < net->n; ++i)
        if (net->layers[i].type == DETECT) head = i;
    net->train = 1;
    network_loss_parts_reset(net);
    forward_network(net);
    network_loss_parts(net, parts);
    return *net->layers[head].cost;
}

static network *parts_net(const char *path, const char *extra)
{
    tcfg c = tiny_default();
    network *net;
    data d;
    FILE *f;
    c.plane = 1;
    write_tiny(path, &c);
    f = fopen(path, "ab");
    fputs(extra, f);
    fclose(f);
    net = parse_seeded(path, 5);
    if (!net) return 0;
    d = synth(net, 17);
    get_next_batch(d, net->batch, 0, net->input, net->truth);
    free_data(d);
    return net;
}

static void stmt15_parts(void)
{
    double all[DETECT_PARTS], one[DETECT_PARTS], two[DETECT_PARTS], cost, cost2;
    network *net;
    float *delta;
    int head = -1, i, k;
    cur = "parts";
    net = parts_net(D "pt.cfg", "");
    CHECK(net != 0, "the plane cfg does not parse");
    if (!net) return;
    for (i = 0; i < net->n; ++i)
        if (net->layers[i].type == DETECT) head = i;
    cost = forward_cost(net, all);
    CHECK(cost > 0 && all[0] > 0 && all[1] > 0 && all[2] > 0, "cost %g parts %g %g %g", cost, all[0], all[1], all[2]);
    CHECK(close_rel(all[0] + all[1] + all[2], cost, 1e-6), "box + cls + mask %.10g, cost %.10g", all[0] + all[1] + all[2], cost);
    CHECK(all[5] == net->batch, "images %g, want %d", all[5], net->batch);
    CHECK(all[4] > 0 && all[3] > 0 && all[3] <= 64.0 * net->batch, "positives %g, eligible %g", all[3], all[4]);
    delta = malloc((size_t)net->layers[head].outputs * net->batch * sizeof(float));
    memcpy(delta, net->layers[head].delta, (size_t)net->layers[head].outputs * net->batch * sizeof(float));
    // a second forward adds to the parts; the cost and the delta are the same again
    forward_network(net);
    network_loss_parts(net, two);
    cost2 = *net->layers[head].cost;
    CHECK(cost2 == cost && memcmp(delta, net->layers[head].delta, (size_t)net->layers[head].outputs * net->batch * sizeof(float)) == 0, "the second forward changed the cost or the delta: %g %g", cost, cost2);
    for (k = 0; k < 6; ++k) CHECK(close_rel(two[k], 2 * all[k], 1e-9), "part %d after two forwards %.10g, one %.10g", k, two[k], all[k]);
    for (k = 0; k < 40; ++k) forward_network(net);
    network_loss_parts(net, two);
    CHECK(two[6] > 0, "seconds in detect_loss %g after 42 forwards", two[6]);
    network_loss_parts_reset(net);
    network_loss_parts(net, two);
    for (k = 0; k < DETECT_PARTS; ++k) CHECK(two[k] == 0, "part %d after the reset: %g", k, two[k]);
    free(delta);
    free_network(net);
    // each part is the cost of the same net with the other two gains zeroed (mask_gain must stay positive: 1e-30)
    {
        static const char *gains[3] = {"cls_gain=0\nmask_gain=1e-30\n", "box_gain=0\nmask_gain=1e-30\n", "box_gain=0\ncls_gain=0\n"};
        for (k = 0; k < 3; ++k) {
            double c;
            net = parts_net(D "ptk.cfg", gains[k]);
            if (!net) {
                CHECK(0, "variant %d does not parse", k);
                continue;
            }
            c = forward_cost(net, one);
            CHECK(close_rel(all[k], c, 1e-5), "part %d is %.10g, the cost with the other gains zeroed %.10g", k, all[k], c);
            free_network(net);
        }
    }
    // by hand: a 4 x 4 grid, a ground truth over the whole image (all 16 cell centres inside), every predicted box as large as the image
    // (tw = th = ln 4), so every candidate has CIoU > 0: topk 10 positives, 1 eligible, 1 image
    putf(D "hand.cfg", "[net]\nbatch=1\nheight=4\nwidth=4\nchannels=1\nadamw=1\nlearning_rate=0.001\npolicy=constant\nmax_batches=1\n\n"
                       "[convolutional]\nfilters=5\nsize=1\nstride=1\npad=0\nactivation=linear\n\n[detect]\nclasses=1\nmax=1\n");
    net = parse_seeded(D "hand.cfg", 1);
    if (net) {
        float row[5] = {0.5f, 0.5f, 1.0f, 1.0f, 0};
        for (i = 0; i < net->layers[0].nweights; ++i) net->layers[0].weights[i] = 0;
        for (i = 0; i < 5; ++i) net->layers[0].biases[i] = (i == 2 || i == 3) ? 1.3862944f : 0;   // ln 4
        memcpy(net->truth, row, sizeof row);
        for (i = 0; i < 16; ++i) net->input[i] = 0.5f;
        cost = forward_cost(net, all);
        CHECK(all[3] == 10 && all[4] == 1 && all[5] == 1, "hand case: positives %g eligible %g images %g, want 10 1 1", all[3], all[4], all[5]);
        CHECK(close_rel(all[0] + all[1], cost, 1e-6) && all[2] == 0, "hand case: parts %g %g %g, cost %g", all[0], all[1], all[2], cost);
        free_network(net);
    } else {
        CHECK(0, "the hand cfg does not parse");
    }
}

// ================================================================ 17 mosaic_switch in the driver, 18 log_csv
// one stdout line of D23, parsed and re-formatted: 0 when it is exactly in the format
static int log_line(const char *line, row_t *r, long long *maxb)
{
    char again[512];
    int used = 0;
    if (sscanf(line, "batch %lld/%lld epoch %lf loss %lf box %lf cls %lf mask %lf lr %lf mos %lf ips %lf wait %lf mem %d%n", &r->batch, maxb, &r->epoch, &r->loss, &r->box, &r->cls, &r->mask, &r->lr, &r->mos,
               &r->ips, &r->wait, &r->mem, &used) != 12 || line[used])
        return -1;
    snprintf(again, sizeof again, "batch %zu/%zu epoch %.3f loss %.5f box %.5f cls %.5f mask %.5f lr %.6g mos %.2f ips %.1f wait %.3f mem %d", (size_t)r->batch, (size_t)*maxb, r->epoch, r->loss, r->box,
             r->cls, r->mask, r->lr, r->mos, r->ips, r->wait, r->mem);
    return strcmp(again, line) ? -2 : 0;
}

static int csv_format(const row_t *r)
{
    char again[512];
    snprintf(again, sizeof again, "%zu,%.4f,%.5f,%.5f,%.5f,%.5f,%.8g,%.3f,%.2f,%.4f,%d", (size_t)r->batch, r->epoch, r->loss, r->box, r->cls, r->mask, r->lr, r->mos, r->ips, r->wait, r->mem);
    return strcmp(again, r->text) == 0;
}

static void stmt18_log_csv(void)
{
    tcfg c = tiny_default();   // imgs 4 in 2 subdivisions, max_batches 6
    row_t rows[16], out[16];
    step_t st[8];
    network *net;
    twin_t t;
    int n, i, nl = 0;
    cur = "log_csv";
    write_tiny(D "log.cfg", &c);
    write_data(D "log.data", "log", "log_every = 2\n");
    put(D "bk_log/log_log.csv", "junk of an old run\n1,2,3\n");
    if (!expect_run("log", drive("log", D "log.data", D "log.cfg", 0, 4, 0), 0)) return;
    // the replay of the same stream on a twin net
    net = parse_seeded(D "log.cfg", 1);
    twin_init(&t, 0.5f, 0, 1, 2);
    for (i = 0; i < 4; ++i) st[i] = twin_step(&t, net, i + 1, 0.5f);
    free_network(net);
    n = read_csv(D "bk_log/log_log.csv", rows, 16);
    CHECK(n == 2, "%d rows (a fresh run replaces an old CSV)", n);
    for (i = 0; i < n && i < 2; ++i) {
        const step_t *a = &st[2 * i], *b = &st[2 * i + 1];
        double want[4] = {(a->loss + b->loss) / 2, (a->box + b->box) / 2, (a->cls + b->cls) / 2, (a->mask + b->mask) / 2};
        double got[4] = {rows[i].loss, rows[i].box, rows[i].cls, rows[i].mask};
        int k;
        CHECK(rows[i].batch == 2 * (i + 1), "row %d is batch %lld", i, rows[i].batch);
        // 5 decimals are printed: half a unit of the last place plus 1e-6 relative
        for (k = 0; k < 4; ++k) CHECK(fabs(got[k] - want[k]) <= 5.01e-6 + 1e-6 * want[k], "row %d value %d: %.6f, the replay's mean %.8f", i, k, got[k], want[k]);
        CHECK(close_rel(rows[i].lr, b->lr, 1e-6), "row %d: lr %.8g, the rate of the last step %.8g", i, rows[i].lr, b->lr);
        CHECK(fabs(rows[i].epoch - 2.0 * (i + 1) * 4 / 3) <= 5e-5, "row %d: epoch %.4f, want seen / 3 = %.4f", i, rows[i].epoch, 2.0 * (i + 1) * 4 / 3);
        CHECK(rows[i].mos == 0.5 && rows[i].mem == -1 && rows[i].ips >= 0 && rows[i].wait >= 0, "row %d: mos %g mem %d ips %g wait %g", i, rows[i].mos, rows[i].mem, rows[i].ips, rows[i].wait);
        CHECK(csv_format(&rows[i]), "row %d is not in the D23 formats: '%s'", i, rows[i].text);
    }
    check_sums("log", rows, n > 0 ? n : 0);
    {
        char *s = text_of(D "log.out"), *p = s, *e;
        for (; *p && nl < 16; p = e + 1) {
            long long mb = 0;
            e = strchr(p, '\n');
            if (!e) break;
            *e = 0;
            if (strncmp(p, "batch ", 6)) continue;
            CHECK(log_line(p, &out[nl], &mb) == 0 && mb == 6, "stdout line not in the D23 form: '%s'", p);
            ++nl;
        }
        CHECK(nl == 2, "%d log lines on stdout", nl);
        for (i = 0; i < nl && i < n; ++i) {
            CHECK(out[i].batch == rows[i].batch && fabs(out[i].epoch - rows[i].epoch) <= 5.1e-4 && out[i].loss == rows[i].loss && out[i].box == rows[i].box && out[i].cls == rows[i].cls && out[i].mask == rows[i].mask &&
                      close_rel(out[i].lr, rows[i].lr, 6e-6) && fabs(out[i].mos - rows[i].mos) <= 5.1e-3 && fabs(out[i].ips - rows[i].ips) <= 5.1e-2 && fabs(out[i].wait - rows[i].wait) <= 5.1e-4 &&
                      out[i].mem == rows[i].mem,
                  "stdout and CSV of row %d differ: '%s'", i, rows[i].text);
        }
        free(s);
    }
    // 5 steps with log_every 2: a third row for step 5, over that step alone
    write_data(D "log5.data", "log5", "log_every = 2\n");
    if (expect_run("log5", drive("log5", D "log5.data", D "log.cfg", 0, 5, 0), 0)) {
        step_t s5[5];
        net = parse_seeded(D "log.cfg", 1);
        for (i = 0; i < 5; ++i) s5[i] = twin_step(&t, net, i + 1, 0.5f);
        free_network(net);
        n = read_csv(D "bk_log5/log_log.csv", rows, 16);
        CHECK(n == 3 && rows[2].batch == 5 && fabs(rows[2].loss - s5[4].loss) <= 5.01e-6 + 1e-6 * s5[4].loss, "5 steps: %d rows, the last batch %lld loss %.5f (replay %.6f)", n, n > 2 ? rows[2].batch : -1,
              n > 2 ? rows[2].loss : 0, s5[4].loss);
    }
    // a resume at batch 3 of a CSV with rows to batch 5: rows 1..3 kept, 4.. appended, no batch twice
    write_data(D "logr.data", "logr", "log_every = 1\nsave_every = 3\n");
    snprintf(hk_dir, sizeof hk_dir, D "logr");
    if (expect_run("logr", drive("logr", D "logr.data", D "log.cfg", 0, 5, hook_copy), 0)) {
        row_t before[16];
        int nb = read_csv(D "bk_logr/log_log.csv", before, 16);
        CHECK(nb == 5, "the run of 5 steps wrote %d rows", nb);
        CHECK(copy_file(D "logr.state_s3", D "bk_logr/log_last.state") == 0, "no state of batch 3");
        if (expect_run("logr", drive("logr", D "logr.data", D "log.cfg", 1, 0, 0), 0)) {
            n = read_csv(D "bk_logr/log_log.csv", rows, 16);
            CHECK(n == 6, "after the resume: %d rows", n);
            for (i = 0; i < n && i < 6; ++i) CHECK(rows[i].batch == i + 1, "after the resume row %d is batch %lld", i, rows[i].batch);
            for (i = 0; i < 3 && i < n && i < nb; ++i) CHECK(strcmp(rows[i].text, before[i].text) == 0, "after the resume row %d changed: '%s' was '%s'", i, rows[i].text, before[i].text);
        }
    }
}

static void stmt17_driver(void)
{
    tcfg c = tiny_default();   // max_batches 6
    row_t rows[16];
    network *net;
    twin_t t;
    int n, i;
    step_t st[6];
    cur = "mosaic_switch";
    write_tiny(D "mos.cfg", &c);
    write_data(D "mos.data", "mos", "mosaic = 1\nclose_mosaic = 2\nlog_every = 1\n");
    // 4 steps, then the rest after a resume: the switch is counted from max_batches, not from the resume
    if (!expect_run("mos", drive("mos", D "mos.data", D "mos.cfg", 0, 4, 0), 0)) return;
    if (!expect_run("mos", drive("mos", D "mos.data", D "mos.cfg", 1, 0, 0), 0)) return;
    n = read_csv(D "bk_mos/mos_log.csv", rows, 16);
    CHECK(n == 6, "%d rows", n);
    net = parse_seeded(D "mos.cfg", 1);
    twin_init(&t, 1.0f, 0, 1, 2);
    for (i = 0; i < 6; ++i) st[i] = twin_step(&t, net, i + 1, i < 4 ? 1.0f : 0.0f);
    free_network(net);
    for (i = 0; i < n && i < 6; ++i) {
        double want = i < 4 ? 1.0 : 0.0;
        CHECK(rows[i].mos == want, "batch %d: mos %g, want %g", i + 1, rows[i].mos, want);
        // the data of batches 5 and 6 are those without mosaic
        CHECK(fabs(rows[i].loss - st[i].loss) <= 5.01e-6 + 1e-6 * st[i].loss, "batch %d: loss %.5f, the replay with mosaic %g gives %.6f", i + 1, rows[i].loss, want, st[i].loss);
    }
    {
        ayt_run r;
        char err[256] = "";
        if (run_of(D "mos.cfg", D "mos.data", &r, err, sizeof err, 0) == 0) {
            for (i = 1; i <= 6; ++i) {
                load_args a = ayt_batch_args(&r, i);
                CHECK(a.ay.mosaic == (i <= 4 ? 1.0f : 0.0f), "ayt_batch_args batch %d: mosaic %g", i, (double)a.ay.mosaic);
            }
        } else {
            CHECK(0, "run init: %s", err);
        }
    }
}

// ================================================================ 22 (library): a data cfg without `packed` is refused by the driver itself
// (the command line never gets here: it dispatches on that key; the driver also has a pre-flight that would name it, so the refusal text is what shows it)
static void stmt22_library(void)
{
    char *e;
    int rc;
    cur = "train_refused";
    {
        tcfg c = tiny_default();
        write_tiny(D "nopk.cfg", &c);
    }
    write_data(D "nopk.data", "nopk", "");
    putf(D "nopk.data", "classes = 3\ntrain = " D "train.list\nbackup = " D "bk_nopk\n");
    rc = drive("nopk", D "nopk.data", D "nopk.cfg", 0, 0, 0);
    e = text_of(D "nopk.err");
    CHECK(rc == 1 && strstr(e, "train: " D "nopk.data has no key packed\n") != 0, "no packed key: exit %d, stderr: %s", rc, strlen(e) > 300 ? e + strlen(e) - 300 : e);
    free(e);
    CHECK(!exists(D "bk_nopk/nopk_log.csv") && !exists(D "bk_nopk/nopk_last.state"), "a refused run wrote under backup");
}

// ================================================================ main
int main(int argc, char **argv)
{
    if (argc == 14 && strcmp(argv[1], "--drive") == 0) return drive_child(argv);
    self_path = argv[0];
    atexit(bail);
    gpu_index = -1;
    fixtures();
    stmt8_schedule();
    stmt9_ema();
    stmt10_round_trip();
    stmt11_resume_exact();
    stmt12_state_refused();
    stmt13_commit_direct();
    stmt13_atomic();
    stmt14_nonfinite();
    stmt15_parts();
    stmt16_batch_args();
    stmt17_mosaic();
    stmt17_driver();
    stmt18_log_csv();
    stmt19_subset_gt();
    stmt22_library();
    finished = 1;
    if (fails) {
        printf("FAIL aytrain: %d of %d checks failed\n", fails, checks);
        return 1;
    }
    printf("PASS aytrain: %d checks\n", checks);
    return 0;
}
