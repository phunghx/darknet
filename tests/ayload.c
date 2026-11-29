// The AYOLO_DATA loader of the COCO training data (M2d1, .planmcp/spec-m2d1-train-data.md statements 25 to 30): load_data on a CPU net
// with [detect] + [proto] and on a box-only net, the row layout by truth block, thread counts, resize, memory and the refusals (in
// children forked before any CUDA call). The images are small PPM files and the packed file is written by the test, all under obj/ayl/.
// Run from the repository root.
//
//   29 memory    (first: the peak resident set is the process's own)
//   30 failures  forked children: exit 1, the message on stderr, nothing on stdout
//   25 mask_net  26 box_net  27 threads  28 resize
//
// Every expected sample is a serial ayolo_sample on ayolo_state(seed, j) after p0 = below(.., m) (spec D15, D24, D26) with the F1 row
// order of load_threads: chunk i holds samples i*n/T .. (i+1)*n/T - 1 and the chunks are concatenated in REVERSE order.
#include "ayolo_data.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <malloc/malloc.h>
#endif

static int checks, fails;
static const char *cur = "";
static int finished;

// load_image_stb exits with status 0 on a file it cannot read, which `make test` would take for a pass (as tests/aycli.c): report it as a failure
static void bail(void)
{
    if (!finished) {
        printf("FAIL: the program exited before the end (a library call exited)\n");
        fflush(stdout);
        _exit(1);
    }
}

// AddressSanitizer keeps freed blocks in a quarantine (256 MB by default), so the peak resident set of an ASan build says nothing about leaks: the bound
// of statement 29 is not gated there (the leak check of ASan on Linux and the bound of the plain build cover it).
#if defined(__SANITIZE_ADDRESS__)
#define AY_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define AY_ASAN 1
#endif
#endif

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

static int finite_f(float x)
{
    uint32_t b;
    memcpy(&b, &x, sizeof b);
    return (b & 0x7f800000U) != 0x7f800000U;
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

// ---------------------------------------------------------------- the fixture
static void write_ppm(const char *path, int w, int h)
{
    FILE *f = fopen(path, "wb");
    int x, y;
    if (!f) {
        printf("FAIL: cannot write %s\n", path);
        exit(2);
    }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (y = 0; y < h; ++y)
        for (x = 0; x < w; ++x) {
            unsigned char px[3];
            px[0] = (unsigned char)(w > 1 ? x * 255 / (w - 1) : 0);
            px[1] = (unsigned char)(h > 1 ? y * 255 / (h - 1) : 0);
            px[2] = (unsigned char)((x + y) % 256);
            fwrite(px, 1, 3, f);
        }
    fclose(f);
}

// the packed file with `segm` and a.ppm of width aw; names a.ppm 80x60, b.ppm 64x64, c.ppm 100x50, missing.ppm 32x32 (no file)
static void write_table(const char *path, int segm, int aw)
{
    char t[2048];
    const char *p = segm ? "1\t" : "0\t";
    (void)p;
    snprintf(t, sizeof t,
             "AYL\t1\t%d\t4\t3\t6\n"
             "I\ta.ppm\t%d\t60\t2\n"
             "O\t0\t10\t10\t50\t40\t%s\n"
             "O\t2\t20\t20\t70\t55\t%s\n"
             "I\tb.ppm\t64\t64\t1\n"
             "O\t1\t5\t5\t60\t60\t%s\n"
             "I\tc.ppm\t100\t50\t3\n"
             "O\t0\t0\t0\t40\t25\t%s\n"
             "O\t1\t50\t10\t90\t40\t%s\n"
             "O\t2\t10\t30\t30\t48\t0\n"
             "I\tmissing.ppm\t32\t32\t0\n",
             segm, aw, segm ? "1\t10,10,50,10,50,40,10,40" : "0", segm ? "1\t20,20,70,20,45,55" : "0", segm ? "1\t5,5,60,5,60,60,5,60" : "0",
             segm ? "1\t0,0,40,0,40,25,0,25" : "0", segm ? "1\t50,10,90,10,90,40,50,40" : "0");
    put(path, t);
}

static char *paths[3] = {"obj/ayl/../ayl/a.ppm", "obj/ayl/b.ppm", "obj/ayl/c.ppm"};

static void fixture(void)
{
    mkdir("obj", 0777);
    mkdir("obj/ayl", 0777);
    write_ppm("obj/ayl/a.ppm", 80, 60);
    write_ppm("obj/ayl/b.ppm", 64, 64);
    write_ppm("obj/ayl/c.ppm", 100, 50);
    write_table("obj/ayl/ok.ayl", 1, 80);
    write_table("obj/ayl/nopoly.ayl", 0, 80);
    write_table("obj/ayl/badsize.ayl", 1, 81);
}

// ---------------------------------------------------------------- loader calls
typedef struct {
    ayolo_labels *L;
    char **paths;
    int m, n, threads, first;   // first: args.ay_first, the index of the batch's first sample
    unsigned long long seed;
    int W, H, boxes, classes, plane, plane_first;
    ayolo_params P;
} ld_t;

static ld_t ld_default(ayolo_labels *L)
{
    ld_t l;
    memset(&l, 0, sizeof l);
    l.L = L;
    l.paths = paths;
    l.m = 3;
    l.n = 7;
    l.threads = 1;
    l.seed = 11;
    l.W = l.H = 64;
    l.boxes = 6;
    l.classes = 3;
    l.plane = 1;
    l.P = ayolo_params_default();
    return l;
}

static data ld_run(const ld_t *l)
{
    load_args a;
    data d;
    pthread_t th;
    memset(&a, 0, sizeof a);
    memset(&d, 0, sizeof d);
    a.threads = l->threads;
    a.paths = l->paths;
    a.n = l->n;
    a.m = l->m;
    a.w = l->W;
    a.h = l->H;
    a.num_boxes = l->boxes;
    a.classes = l->classes;
    a.type = AYOLO_DATA;
    a.d = &d;
    a.ay_labels = (struct ayolo_labels *)l->L;
    a.ay = l->P;
    a.ay_seed = l->seed;
    a.ay_first = l->first;
    a.ay_plane = l->plane;
    a.ay_plane_first = l->plane_first;
    th = load_data(a);
    pthread_join(th, 0);
    return d;
}

// the reference of sample j: ayolo_sample on ayolo_state(seed, j) after p0 = below(.., m); y laid out as the loader does
static void ref_sample(const ld_t *l, int j, float *x, float *y)
{
    ayolo_source src;
    ayolo_paths store;
    uint64_t st = ayolo_state(l->seed, (uint64_t)j);
    int p0, hp = l->H / 4, wp = l->W / 4, ycols = 5 * l->boxes + (l->plane ? hp * wp : 0);
    float *rows = y + (l->plane && l->plane_first ? hp * wp : 0), *plane = l->plane ? (l->plane_first ? y : y + 5 * l->boxes) : 0;
    ayolo_stats stats;
    char err[256] = "";
    ayolo_source_paths(&src, &store, l->L, l->paths, l->m);
    p0 = ayolo_below(&st, l->m);
    memset(y, 0, (size_t)ycols * sizeof(float));
    if (ayolo_sample(l->L, &src, p0, l->W, l->H, &l->P, &st, l->boxes, x, rows, plane, &stats, err, sizeof err)) {
        printf("FAIL %s: the reference sample %d failed: %s\n", cur, j, err);
        ++fails;
    }
}

// row `r` of d against the reference sample `j`: X and y bytes
static int row_equals(const data *d, int r, const ld_t *l, int j)
{
    int hp = l->H / 4, wp = l->W / 4, ycols = 5 * l->boxes + (l->plane ? hp * wp : 0), ok;
    float *x = malloc((size_t)3 * l->W * l->H * sizeof(float)), *y = malloc((size_t)ycols * sizeof(float));
    ref_sample(l, j, x, y);
    ok = d->X.cols == 3 * l->W * l->H && d->y.cols == ycols && memcmp(d->X.vals[r], x, (size_t)3 * l->W * l->H * sizeof(float)) == 0 &&
         memcmp(d->y.vals[r], y, (size_t)ycols * sizeof(float)) == 0;
    free(x);
    free(y);
    return ok;
}

static long peak_rss_bytes(void)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return (long)ru.ru_maxrss;
#else
    return (long)ru.ru_maxrss * 1024;
#endif
}

// The number of blocks the allocator holds in use: exact on macOS (malloc_zone_statistics) and on glibc (this program replaces malloc, calloc,
// realloc and free by counting wrappers around the C library's own; mallinfo wanders by 15 KB with the per-thread cache of freed chunks and cannot
// tell a small leak from that); -1 where neither is available (sanitizer builds, other systems).
// The peak resident set cannot see a leak of a few bytes per sample (the review of M2d1: two mutants that dropped a free of the polygon parts and
// of the rows survived it, at 35 million samples of a COCO run); the delta of this count does.
#if defined(__GLIBC__) && !defined(AY_ASAN)
#define AY_COUNT_BLOCKS 1
extern void *__libc_malloc(size_t n);
extern void *__libc_calloc(size_t n, size_t m);
extern void *__libc_realloc(void *p, size_t n);
extern void __libc_free(void *p);
static long live_blocks;
void *malloc(size_t n)
{
    void *p = __libc_malloc(n);
    if (p) __atomic_add_fetch(&live_blocks, 1, __ATOMIC_RELAXED);
    return p;
}
void *calloc(size_t n, size_t m)
{
    void *p = __libc_calloc(n, m);
    if (p) __atomic_add_fetch(&live_blocks, 1, __ATOMIC_RELAXED);
    return p;
}
void *realloc(void *p, size_t n)
{
    void *q = __libc_realloc(p, n);
    if (!p && q) __atomic_add_fetch(&live_blocks, 1, __ATOMIC_RELAXED);        // a new block
    else if (p && n == 0 && !q) __atomic_sub_fetch(&live_blocks, 1, __ATOMIC_RELAXED);   // freed
    return q;
}
void free(void *p)
{
    if (p) __atomic_sub_fetch(&live_blocks, 1, __ATOMIC_RELAXED);
    __libc_free(p);
}
#endif

static long heap_in_use(void)
{
#ifdef AY_ASAN
    return -1;   // the sanitizer's allocator replaces malloc: the system's statistics see nothing
#elif defined(__APPLE__)
    malloc_statistics_t s;
    malloc_zone_statistics(NULL, &s);
    return (long)s.blocks_in_use;
#elif defined(AY_COUNT_BLOCKS)
    return __atomic_load_n(&live_blocks, __ATOMIC_RELAXED);
#else
    return -1;
#endif
}

// ---------------------------------------------------------------- 29 memory
static void st_memory(void)
{
    ayolo_labels *L = 0;
    char err[256];
    ld_t l;
    int i;
    long before, after;
    uint64_t h0, h1;
    cur = "memory";
    if (ayolo_labels_read("obj/ayl/ok.ayl", &L, err, sizeof err)) {
        CHECK(0, "cannot read the table: %s", err);
        return;
    }
    h0 = ayolo_labels_hash(L);
    l = ld_default(L);
    l.W = l.H = 128;
    l.n = 8;
    l.threads = 2;
    for (i = 0; i < 3; ++i) {   // 24 warm-up samples
        data d;
        l.seed = 100 + (unsigned long long)i;
        d = ld_run(&l);
        free_data(d);
    }
    before = peak_rss_bytes();
    for (i = 0; i < 25; ++i) {   // 200 samples
        data d;
        l.seed = 200 + (unsigned long long)i;
        d = ld_run(&l);
        CHECK(d.X.rows == 8, "batch %d has %d rows", i, d.X.rows);
        free_data(d);
    }
    after = peak_rss_bytes();
    h1 = ayolo_labels_hash(L);
#ifdef AY_ASAN
    printf("INFO memory: the peak resident set grew by %ld bytes over 200 samples; not gated under AddressSanitizer (its quarantine holds the freed blocks)\n", after - before);
#else
    CHECK(after - before < 8L * 1024 * 1024, "the peak resident set grew by %ld bytes over 200 samples (a leaked 128x128x3 float image per sample is 39 MB)", after - before);
#endif
    CHECK(h0 == h1, "the table changed during the loads: hash %016" PRIx64 " then %016" PRIx64, h0, h1);
    {   // a leak of a few bytes per sample: the allocator's in-use count after 400 serial samples (plane on, polygons, the max cut, outside objects)
        ld_t s = ld_default(L);
        float *x = malloc((size_t)3 * s.W * s.H * sizeof(float)), *y = malloc((size_t)(5 * s.boxes + (s.H / 4) * (s.W / 4)) * sizeof(float));
        long u0, u1;
        int j;
        s.seed = 909;
        // warm-up: what the C library allocates lazily and keeps
        for (j = 0; j < 200; ++j) ref_sample(&s, j, x, y);
        u0 = heap_in_use();
        for (j = 200; j < 600; ++j) ref_sample(&s, j, x, y);
        u1 = heap_in_use();
        if (u0 < 0) {
            printf("INFO memory: no allocator statistics on this system, the leak count is not gated\n");
        } else {
            CHECK(u1 - u0 <= 2, "400 samples left %ld more blocks in use", u1 - u0);   // the mutants that drop a free leak 379 and 1495 blocks
        }
        free(x);
        free(y);
    }
    ayolo_labels_free(L);
}

// ---------------------------------------------------------------- 30 failures
// runs the loader call in a child; returns the exit status, stderr in err, stdout length in *outlen
static int child_run(const ld_t *l, char *err, size_t errcap, long *outlen)
{
    pid_t pid;
    int status = 0;
    size_t n = 0;
    char *e;
    remove("obj/ayl/child.out");
    remove("obj/ayl/child.err");
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if (pid < 0) {
        printf("FAIL: fork failed\n");
        exit(2);
    }
    if (pid == 0) {
        data d;
        finished = 1;   // the child's exits are the ones under test: no guard
        if (!freopen("obj/ayl/child.out", "w", stdout) || !freopen("obj/ayl/child.err", "w", stderr)) _exit(99);
        d = ld_run(l);
        free_data(d);
        fflush(stdout);
        fflush(stderr);
        _exit(0);
    }
    waitpid(pid, &status, 0);
    e = slurp("obj/ayl/child.err", &n);
    snprintf(err, errcap, "%s", e ? e : "");
    free(e);
    e = slurp("obj/ayl/child.out", &n);
    *outlen = e ? (long)n : -1;
    free(e);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static void expect_failure(const char *what, const ld_t *l, const char *msg)
{
    char err[1024], want[1024];
    long outlen;
    int st = child_run(l, err, sizeof err, &outlen);
    snprintf(want, sizeof want, "%s\n", msg);
    CHECK(st == 1, "%s: exit status %d, want 1", what, st);
    CHECK(strcmp(err, want) == 0, "%s: stderr \"%s\", want \"%s\"", what, err, want);
    CHECK(outlen == 0, "%s: stdout holds %ld bytes", what, outlen);
}

static void st_failures(void)
{
    ayolo_labels *L = 0, *Lnp = 0, *Lbad = 0;
    char err[256], msg[512];
    ld_t l;
    cur = "failures";
    if (ayolo_labels_read("obj/ayl/ok.ayl", &L, err, sizeof err) || ayolo_labels_read("obj/ayl/nopoly.ayl", &Lnp, err, sizeof err) ||
        ayolo_labels_read("obj/ayl/badsize.ayl", &Lbad, err, sizeof err)) {
        CHECK(0, "cannot read a table: %s", err);
        return;
    }
    {   // a basename that is not in the file: a list entry whose file exists but whose name the packed file does not know
        char *p2[3] = {"obj/ayl/a.ppm", "obj/ayl/d.ppm", "obj/ayl/c.ppm"};
        write_ppm("obj/ayl/d.ppm", 16, 16);
        l = ld_default(L);
        l.paths = p2;
        l.n = 40;   // every list position is drawn many times over
        snprintf(msg, sizeof msg, "ayolo: obj/ayl/d.ppm is not in the packed file");
        expect_failure("a basename that is not in the file", &l, msg);
    }
    l = ld_default(Lbad);
    l.n = 40;
    expect_failure("a decoded image of another size", &l, "ayolo: image obj/ayl/../ayl/a.ppm is 80x60, the packed file says 81x60");
    {
        char *p3[3] = {"obj/ayl/missing.ppm", "obj/ayl/missing.ppm", "obj/ayl/missing.ppm"};
        l = ld_default(L);
        l.paths = p3;
        expect_failure("a missing image", &l, "ayolo: cannot open obj/ayl/missing.ppm");
    }
    l = ld_default(L);
    l.classes = 2;
    expect_failure("classes unequal to NC", &l, "ayolo: classes: the net has 2, the packed file 3");
    l = ld_default(0);
    expect_failure("ay_labels NULL", &l, "ayolo: AYOLO_DATA needs ay_labels");
    l = ld_default(Lnp);
    expect_failure("a plane with a file without polygons", &l, "ayolo: the net has a plane, the packed file has no polygons");
    l = ld_default(L);
    l.W = 64;
    l.H = 32;
    expect_failure("mosaic on a non-square net", &l, "ayolo: mosaic needs a square net of even side, this one is 64x32");
    l = ld_default(L);
    l.W = l.H = 66;
    {
        char e2[1024];
        long outlen;
        int st = child_run(&l, e2, sizeof e2, &outlen);
        CHECK(st == 1 && strncmp(e2, "ayolo: ", 7) == 0 && strstr(e2, "66x66") != 0 && outlen == 0, "a plane on a net of 66x66: exit %d, stderr \"%s\", stdout %ld bytes", st, e2, outlen);
    }
    l = ld_default(L);
    l.m = 0;
    {
        char e2[1024];
        long outlen;
        int st = child_run(&l, e2, sizeof e2, &outlen);
        CHECK(st == 1 && strncmp(e2, "ayolo: ", 7) == 0 && outlen == 0, "m 0: exit %d, stderr \"%s\", stdout %ld bytes", st, e2, outlen);
    }
    l = ld_default(L);
    l.P.mosaic = 2;
    expect_failure("an invalid param", &l, "ayolo: mosaic must be from 0 to 1");
    l = ld_default(L);
    l.P.scale = 1;
    expect_failure("scale 1", &l, "ayolo: scale must be from 0 to below 1");
    ayolo_labels_free(L);
    ayolo_labels_free(Lnp);
    ayolo_labels_free(Lbad);
}

// ---------------------------------------------------------------- cfgs
static const char *cfg_head =
    "[net]\nbatch=2\nheight=64\nwidth=64\nchannels=3\nlearning_rate=0.01\nmomentum=0.9\ndecay=0.0005\npolicy=constant\nmax_batches=100\n\n";

// heads in truth block `hb`, [proto] in block `pb`
static void write_mask_cfg(const char *path, int hb, int pb)
{
    char t[2048];
    snprintf(t, sizeof t,
             "%s[convolutional]\nfilters=10\nsize=1\nstride=4\npad=0\nactivation=linear\n\n"
             "[convolutional]\nfilters=3\nsize=1\nstride=1\npad=0\nactivation=linear\n\n"
             "[proto]\ntruth_block=%d\n\n"
             "[route]\nlayers=0\n\n"
             "[detect]\nclasses=3\nmax=6\nmask=3\nproto=-2\ntruth_block=%d\n",
             cfg_head, pb, hb);
    put(path, t);
}

static void write_box_cfg(const char *path)
{
    char t[2048];
    snprintf(t, sizeof t, "%s[convolutional]\nfilters=7\nsize=1\nstride=4\npad=0\nactivation=linear\n\n[detect]\nclasses=3\nmax=6\n", cfg_head);
    put(path, t);
}

static network *load_cpu_net(const char *path)
{
    gpu_index = -1;
    return parse_network_cfg((char *)path);
}

static int find_layer(network *net, LAYER_TYPE type)
{
    int i;
    for (i = 0; i < net->n; ++i)
        if (net->layers[i].type == type) return i;
    return -1;
}

// all values of the matrix finite; the number of values outside [lo, hi]
static int count_outside(matrix m, float lo, float hi)
{
    int r, c, bad = 0;
    for (r = 0; r < m.rows; ++r)
        for (c = 0; c < m.cols; ++c)
            if (!finite_f(m.vals[r][c]) || m.vals[r][c] < lo || m.vals[r][c] > hi) ++bad;
    return bad;
}

// stdout and stderr of the calls between begin and end are captured: the loader prints nothing
static int saved_out = -1, saved_err = -1;

static void capture_begin(void)
{
    fflush(stdout);
    fflush(stderr);
    saved_out = dup(1);
    saved_err = dup(2);
    if (!freopen("obj/ayl/cap.out", "w", stdout)) exit(2);
    if (!freopen("obj/ayl/cap.err", "w", stderr)) exit(2);
}

static void capture_end(long *outlen, long *errlen)
{
    size_t n = 0;
    char *e;
    fflush(stdout);
    fflush(stderr);
    dup2(saved_out, 1);
    dup2(saved_err, 2);
    close(saved_out);
    close(saved_err);
    clearerr(stdout);
    clearerr(stderr);
    e = slurp("obj/ayl/cap.out", &n);
    *outlen = e ? (long)n : -1;
    free(e);
    e = slurp("obj/ayl/cap.err", &n);
    *errlen = e ? (long)n : -1;
    free(e);
}

// ---------------------------------------------------------------- 25 mask_net
static float delta_bad(const layer *l)
{
    int i, bad = 0;
    for (i = 0; i < l->outputs * l->batch; ++i)
        if (!finite_f(l->delta[i])) ++bad;
    return (float)bad;
}

static void st_mask_net(void)
{
    ayolo_labels *L = 0;
    char err[256];
    network *net, *net2;
    int th, i, hd, pr;
    static const int threads[] = {1, 3};
    cur = "mask_net";
    if (ayolo_labels_read("obj/ayl/ok.ayl", &L, err, sizeof err)) {
        CHECK(0, "cannot read the table: %s", err);
        return;
    }
    write_mask_cfg("obj/ayl_mask.cfg", 0, 1);
    write_mask_cfg("obj/ayl_mask_swapped.cfg", 1, 0);
    net = load_cpu_net("obj/ayl_mask.cfg");
    hd = find_layer(net, DETECT);
    pr = find_layer(net, PROTO);
    CHECK(net->truths == 30 + 256, "net->truths is %d, want 286", net->truths);
    CHECK(hd >= 0 && pr >= 0 && net->layers[hd].truth_offset == 0 && net->layers[pr].truth_offset == 30, "the layout of the mask net: head offset %d, proto offset %d", hd >= 0 ? net->layers[hd].truth_offset : -1,
          pr >= 0 ? net->layers[pr].truth_offset : -1);
    for (th = 0; th < 2; ++th) {
        ld_t l = ld_default(L);
        data d;
        long o, e;
        int r;
        l.threads = threads[th];
        l.plane_first = net->layers[pr].truth_offset < net->layers[hd].truth_offset;
        capture_begin();
        d = ld_run(&l);
        capture_end(&o, &e);
        CHECK(o == 0 && e == 0, "threads %d: the loader printed %ld bytes on stdout and %ld on stderr", threads[th], o, e);
        CHECK(d.X.rows == 7 && d.X.cols == 12288 && d.y.rows == 7 && d.y.cols == 286, "threads %d: X %dx%d, y %dx%d, want 7x12288 and 7x286", threads[th], d.X.rows, d.X.cols, d.y.rows, d.y.cols);
        CHECK(d.y.cols == net->truths, "d.y.cols %d is not net->truths %d", d.y.cols, net->truths);
        CHECK(count_outside(d.X, 0, 1) == 0, "threads %d: X holds a value outside [0,1]", threads[th]);
        for (r = 0; r < d.y.rows; ++r) {
            int nrows = 0, k, bad = 0;
            for (k = 0; k < 6; ++k) {
                const float *row = d.y.vals[r] + 5 * k;
                if (row[0] > 0) {
                    ++nrows;
                    if (row[1] <= 0 || row[2] <= 0 || row[3] <= 0 || row[4] < 0 || row[4] >= 3) ++bad;
                    if (nrows != k + 1) ++bad;   // a row after a gap
                }
            }
            for (k = 30; k < 286; ++k) {
                float v = d.y.vals[r][k];
                if (!(v >= 0 && v <= (float)nrows && v == (float)(int)v)) ++bad;
            }
            CHECK(bad == 0, "threads %d, row %d: %d invalid values (rows %d)", threads[th], r, bad, nrows);
        }
        free_data(d);
    }
    {   // the blocks swapped: the plane at 0, the boxes at 256
        ld_t a = ld_default(L), b = ld_default(L);
        data da, db;
        int r, hd2, pr2;
        net2 = load_cpu_net("obj/ayl_mask_swapped.cfg");
        hd2 = find_layer(net2, DETECT);
        pr2 = find_layer(net2, PROTO);
        CHECK(net2->truths == 286 && net2->layers[hd2].truth_offset == 256 && net2->layers[pr2].truth_offset == 0, "the swapped layout: truths %d, head offset %d, proto offset %d", net2->truths,
              net2->layers[hd2].truth_offset, net2->layers[pr2].truth_offset);
        a.plane_first = 0;
        b.plane_first = net2->layers[pr2].truth_offset < net2->layers[hd2].truth_offset;
        CHECK(b.plane_first == 1, "the driver's rule (proto offset below the head's) does not give plane_first for the swapped net");
        da = ld_run(&a);
        db = ld_run(&b);
        CHECK(db.y.cols == 286 && da.y.cols == 286 && da.y.rows == db.y.rows, "swapped: y.cols %d and %d", da.y.cols, db.y.cols);
        for (r = 0; r < da.y.rows && r < db.y.rows; ++r) {
            CHECK(memcmp(db.y.vals[r], da.y.vals[r] + 30, 256 * sizeof(float)) == 0, "row %d: the plane of the swapped layout is not at column 0", r);
            CHECK(memcmp(db.y.vals[r] + 256, da.y.vals[r], 30 * sizeof(float)) == 0, "row %d: the boxes of the swapped layout are not at column 256", r);
            CHECK(memcmp(db.X.vals[r], da.X.vals[r], 12288 * sizeof(float)) == 0, "row %d: X differs between the layouts", r);
        }
        free_data(da);
        free_data(db);
        // training on the swapped net: finite loss and deltas
        {
            ld_t t = b;
            data d;
            float loss;
            t.n = 8;
            d = ld_run(&t);
            loss = train_network(net2, d);
            CHECK(finite_f(loss), "train_network on the swapped layout: the loss is %g", (double)loss);
            CHECK(delta_bad(&net2->layers[hd2]) == 0 && delta_bad(&net2->layers[pr2]) == 0, "the deltas of the swapped layout are not finite");
            free_data(d);
        }
    }
    {   // train_network on the net with the plane after the boxes
        ld_t t = ld_default(L);
        data d;
        float loss;
        t.n = 8;
        t.plane_first = 0;
        d = ld_run(&t);
        loss = train_network(net, d);
        CHECK(finite_f(loss), "train_network: the loss is %g", (double)loss);
        CHECK(delta_bad(&net->layers[hd]) == 0 && delta_bad(&net->layers[pr]) == 0, "the deltas of the head or of [proto] are not finite");
        for (i = 0; i < net->n; ++i) CHECK(net->layers[i].delta == 0 || delta_bad(&net->layers[i]) == 0, "layer %d has a delta that is not finite", i);
        free_data(d);
    }
    ayolo_labels_free(L);
}

// ---------------------------------------------------------------- 26 box_net
static void st_box_net(void)
{
    ayolo_labels *L = 0;
    char err[256];
    network *net, *mask;
    ld_t l;
    data d;
    float loss;
    cur = "box_net";
    if (ayolo_labels_read("obj/ayl/ok.ayl", &L, err, sizeof err)) {
        CHECK(0, "cannot read the table: %s", err);
        return;
    }
    write_box_cfg("obj/ayl_box.cfg");
    net = load_cpu_net("obj/ayl_box.cfg");
    CHECK(net->truths == 30, "the box-only net has truths %d, want 30", net->truths);
    l = ld_default(L);
    l.plane = 0;
    l.n = 8;
    d = ld_run(&l);
    CHECK(d.X.rows == 8 && d.y.rows == 8 && d.y.cols == 30 && d.y.cols == net->truths, "box net: y %dx%d, truths %d", d.y.rows, d.y.cols, net->truths);
    CHECK(count_outside(d.X, 0, 1) == 0, "box net: X holds a value outside [0,1]");
    loss = train_network(net, d);
    CHECK(finite_f(loss), "box net: the loss is %g", (double)loss);
    free_data(d);
    // ay_plane 0 on the mask net: y.cols 30
    write_mask_cfg("obj/ayl_mask.cfg", 0, 1);
    mask = load_cpu_net("obj/ayl_mask.cfg");
    (void)mask;
    l = ld_default(L);
    l.plane = 0;
    d = ld_run(&l);
    CHECK(d.y.cols == 30 && d.y.rows == 7, "ay_plane 0 on the mask net: y %dx%d, want 7x30", d.y.rows, d.y.cols);
    free_data(d);
    ayolo_labels_free(L);
}

// ---------------------------------------------------------------- 27 threads
static void st_threads(void)
{
    ayolo_labels *L = 0;
    char err[256];
    static const int tcount[] = {1, 2, 3, 4, 7};
    int ti, i;
    cur = "threads";
    if (ayolo_labels_read("obj/ayl/ok.ayl", &L, err, sizeof err)) {
        CHECK(0, "cannot read the table: %s", err);
        return;
    }
    for (ti = 0; ti < 5; ++ti) {
        ld_t l = ld_default(L);
        data d;
        int T = tcount[ti], row = 0, c;
        l.threads = T;
        l.seed = 31337;
        d = ld_run(&l);
        CHECK(d.X.rows == 7 && d.y.rows == 7, "threads %d: %d rows", T, d.X.rows);
        // chunk i holds samples i*7/T ... (i+1)*7/T - 1; the chunks come last first
        for (c = T - 1; c >= 0; --c) {
            int first = c * 7 / T, last = (c + 1) * 7 / T;
            for (i = first; i < last; ++i, ++row)
                if (row < d.X.rows) CHECK(row_equals(&d, row, &l, i), "threads %d: row %d is not sample %d", T, row, i);
        }
        CHECK(row == 7, "the test's own row bookkeeping gave %d rows", row);
        free_data(d);
    }
    {   // another number of box rows: the plane starts at column 5 * boxes (here 20), or at 0 when it comes first
        int pf;
        for (pf = 0; pf < 2; ++pf) {
            ld_t l = ld_default(L);
            data d;
            l.boxes = 4;
            l.threads = 2;
            l.plane_first = pf;
            l.seed = 77;
            d = ld_run(&l);
            CHECK(d.y.cols == 20 + 256 && d.X.rows == 7, "boxes 4: y.cols %d, want 276", d.y.cols);
            CHECK(row_equals(&d, 0, &l, 3) && row_equals(&d, 3, &l, 6) && row_equals(&d, 6, &l, 2), "boxes 4, plane_first %d: rows 0, 3, 6 are not the samples 3, 6, 2 (2 threads: chunks 3..6 then 0..2)", pf);
            free_data(d);
        }
    }
    {   // ay_first is the index of the batch's first sample (review of M2d1: load_threads used to discard it, so a driver with one ay_seed
        // trained on one repeated batch): a batch with ay_first 5 holds the samples 5 .. 8, in the chunk order of load_threads
        int T;
        for (T = 1; T <= 2; ++T) {
            ld_t l = ld_default(L);
            data d;
            l.n = 4;
            l.threads = T;
            l.first = 5;
            l.seed = 4242;
            d = ld_run(&l);
            CHECK(d.X.rows == 4, "ay_first 5, %d threads: %d rows", T, d.X.rows);
            if (T == 1) {
                CHECK(row_equals(&d, 0, &l, 5) && row_equals(&d, 1, &l, 6) && row_equals(&d, 3, &l, 8), "ay_first 5, 1 thread: rows 0, 1, 3 are not the samples 5, 6, 8");
            } else {   // chunks of 2: the second chunk (samples 7, 8) comes first
                CHECK(row_equals(&d, 0, &l, 7) && row_equals(&d, 1, &l, 8) && row_equals(&d, 2, &l, 5) && row_equals(&d, 3, &l, 6),
                      "ay_first 5, 2 threads: the rows are not the samples 7, 8, 5, 6");
            }
            free_data(d);
        }
    }
    {   // the plane before the boxes holds the same samples
        ld_t l = ld_default(L);
        data d;
        l.threads = 3;
        l.plane_first = 1;
        l.seed = 5;
        d = ld_run(&l);
        CHECK(row_equals(&d, 0, &l, 4) && row_equals(&d, 3, &l, 2) && row_equals(&d, 5, &l, 0), "plane_first: rows 0, 3, 5 are not the samples 4, 2, 0");
        free_data(d);
    }
    {   // n 0 gives 0 rows; n 1 with 3 threads works
        ld_t l = ld_default(L);
        data d;
        l.n = 0;
        l.threads = 3;
        d = ld_run(&l);
        CHECK(d.X.rows == 0 && d.y.rows == 0, "n 0: %d rows", d.X.rows);
        free_data(d);
        l.n = 1;
        d = ld_run(&l);
        CHECK(d.X.rows == 1 && d.y.rows == 1 && row_equals(&d, 0, &l, 0), "n 1 with 3 threads: %d rows or not sample 0", d.X.rows);
        free_data(d);
    }
    {   // two load_data calls running at the same time (different seeds, one table) give what two serial calls give
        ld_t a = ld_default(L), b = ld_default(L);
        load_args xa, xb;
        data da, db;
        pthread_t ta, tb;
        a.seed = 1;
        a.threads = 2;
        b.seed = 2;
        b.threads = 3;
        a.n = b.n = 6;
        memset(&xa, 0, sizeof xa);
        memset(&xb, 0, sizeof xb);
        memset(&da, 0, sizeof da);
        memset(&db, 0, sizeof db);
        xa.threads = a.threads; xa.paths = a.paths; xa.n = a.n; xa.m = a.m; xa.w = a.W; xa.h = a.H; xa.num_boxes = a.boxes; xa.classes = a.classes; xa.type = AYOLO_DATA;
        xa.d = &da; xa.ay_labels = (struct ayolo_labels *)L; xa.ay = a.P; xa.ay_seed = a.seed; xa.ay_plane = 1;
        xb = xa;
        xb.threads = b.threads; xb.d = &db; xb.ay_seed = b.seed;
        ta = load_data(xa);
        tb = load_data(xb);
        pthread_join(ta, 0);
        pthread_join(tb, 0);
        {
            int row = 0, c, ok = 1;
            for (c = a.threads - 1; c >= 0; --c) {
                int j;
                for (j = c * 6 / a.threads; j < (c + 1) * 6 / a.threads; ++j, ++row) ok &= row_equals(&da, row, &a, j);
            }
            row = 0;
            for (c = b.threads - 1; c >= 0; --c) {
                int j;
                for (j = c * 6 / b.threads; j < (c + 1) * 6 / b.threads; ++j, ++row) ok &= row_equals(&db, row, &b, j);
            }
            CHECK(ok, "two concurrent load_data calls do not give what two serial calls give");
        }
        free_data(da);
        free_data(db);
    }
    ayolo_labels_free(L);
}

// ---------------------------------------------------------------- 28 resize
static void st_resize(void)
{
    ayolo_labels *L = 0;
    char err[256];
    network *net;
    ld_t l;
    data d;
    int hd, pr, bad, r, k;
    cur = "resize";
    if (ayolo_labels_read("obj/ayl/ok.ayl", &L, err, sizeof err)) {
        CHECK(0, "cannot read the table: %s", err);
        return;
    }
    write_mask_cfg("obj/ayl_mask.cfg", 0, 1);
    net = load_cpu_net("obj/ayl_mask.cfg");
    hd = find_layer(net, DETECT);
    pr = find_layer(net, PROTO);
    l = ld_default(L);
    resize_network(net, 96, 96);
    CHECK(net->w == 96 && net->h == 96 && net->truths == 30 + 576, "after resize_network(96, 96): %dx%d, truths %d, want 96x96 and 606", net->w, net->h, net->truths);
    l.W = l.H = 96;
    l.plane_first = net->layers[pr].truth_offset < net->layers[hd].truth_offset;
    d = ld_run(&l);
    CHECK(d.X.cols == 27648 && d.y.cols == 606 && d.y.cols == net->truths, "96x96: X.cols %d, y.cols %d (net->truths %d)", d.X.cols, d.y.cols, net->truths);
    bad = 0;
    for (r = 0; r < d.y.rows; ++r) {
        int nrows = 0;
        for (k = 0; k < 6; ++k)
            if (d.y.vals[r][5 * k] > 0) ++nrows;
        for (k = 30; k < 606; ++k) {
            float v = d.y.vals[r][k];
            if (!(v >= 0 && v <= (float)nrows && v == (float)(int)v)) ++bad;
        }
    }
    CHECK(bad == 0, "96x96: %d plane values exceed the row count or are not integers", bad);
    CHECK(count_outside(d.X, 0, 1) == 0, "96x96: X holds a value outside [0,1]");
    free_data(d);
    resize_network(net, 64, 64);
    l.W = l.H = 64;
    d = ld_run(&l);
    CHECK(d.X.cols == 12288 && d.y.cols == 286 && net->truths == 286, "back to 64x64: X.cols %d, y.cols %d, truths %d", d.X.cols, d.y.cols, net->truths);
    free_data(d);
    ayolo_labels_free(L);
}

int main(void)
{
    atexit(bail);
    fixture();
    st_memory();      // first: the peak resident set must be the process's own
    st_failures();    // forked children, before any net is built
    st_mask_net();
    st_box_net();
    st_threads();
    st_resize();
    finished = 1;
    if (fails) {
        printf("ayload: FAILED %d of %d checks\n", fails, checks);
        return 1;
    }
    printf("ayload: PASS (%d checks)\n", checks);
    return 0;
}
