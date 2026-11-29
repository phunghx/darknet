// The sampler of the COCO training data (M2d1, .planmcp/spec-m2d1-train-data.md statements 8 to 24): the generator, the letterbox and
// mosaic geometry, the affine, the flip, HSV, the border, the object rows, the box filter, the max cut, the instance plane, a random
// comparison against an independent oracle, purity, refusals and extreme input, all through ayolo_sample_u (src/ayolo_data.c).
//
// The hand numbers come from spec D16 to D19 and D30, derived by hand (each case carries its derivation) and re-derived in exact
// rational arithmetic outside the code under test. The source image of position p has channel 0 = x/1024, channel 1 = y/1024 and
// channel 2 = (p+1)/16 (D30): linear in x and y, so a bilinear sample reads the continuous source coordinate back. A pixel is
// ((o_x - .5)/1024, (o_y - .5)/1024), each coordinate clamped to [0, w-1], and (p+1)/16.
// Tolerances: pixel 2e-6, row 1e-6, HSV 1e-5. Built -Ofast like the library's other files, so finiteness goes through bit patterns.
//
//    8 rng          draws         10 letterbox   11 mosaic     12 affine     13 border      14 hsv
//   15 rows         16 clip       17 candidates  18 cut        19 plane      20 oracle      21 pure
//   22 refused      23 extreme    24 speed
#include "ayolo_data.h"
#include "proto_layer.h"

#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

static int checks, fails;
static const char *cur = "";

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

static const uint64_t GAMMA = 0x9E3779B97F4A7C15ULL;
#define BORDER_F (114.0f / 255.0f)
#define SENTINEL (-7.0f)

static int finite_d(double x)
{
    uint64_t b;
    memcpy(&b, &x, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

static int finite_f(float x)
{
    uint32_t b;
    memcpy(&b, &x, sizeof b);
    return (b & 0x7f800000U) != 0x7f800000U;
}

// ---------------------------------------------------------------- the test's own generator (published splitmix64 constants)
static uint64_t t_next(uint64_t *st)
{
    uint64_t z;
    *st += GAMMA;
    z = *st;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double t_u01(uint64_t *st)
{
    return (double)(t_next(st) >> 11) * (1.0 / 9007199254740992.0);
}

// ---------------------------------------------------------------- label tables written as text
typedef struct {
    char *t;
    size_t n, cap;
    int ni, no, segm, nc;
} tb_t;

static void tb_add(tb_t *b, const char *fmt, ...)
{
    va_list ap;
    int k;
    if (b->cap - b->n < 4096) {
        b->cap = b->cap * 2 + 8192;
        b->t = realloc(b->t, b->cap);
    }
    va_start(ap, fmt);
    k = vsnprintf(b->t + b->n, b->cap - b->n, fmt, ap);
    va_end(ap);
    if (k < 0 || (size_t)k >= b->cap - b->n) {
        printf("FAIL: the table builder overflowed\n");
        exit(2);
    }
    b->n += (size_t)k;
}

static void tb_init(tb_t *b, int segm, int nc)
{
    memset(b, 0, sizeof *b);
    b->segm = segm;
    b->nc = nc;
}

static void tb_image(tb_t *b, const char *name, int w, int h, int nobj)
{
    tb_add(b, "I\t%s\t%d\t%d\t%d\n", name, w, h, nobj);
    ++b->ni;
}

// polys: parts separated by ';', each "x,y,x,y,..." ; NULL for none
static void tb_obj(tb_t *b, int cls, double x1, double y1, double x2, double y2, const char *polys)
{
    int np = 0;
    const char *p;
    tb_add(b, "O\t%d\t%.17g\t%.17g\t%.17g\t%.17g\t", cls, x1, y1, x2, y2);
    if (polys && polys[0]) {
        np = 1;
        for (p = polys; *p; ++p)
            if (*p == ';') ++np;
    }
    tb_add(b, "%d", np);
    if (np) {
        tb_add(b, "\t");
        for (p = polys; *p; ++p) tb_add(b, "%c", *p == ';' ? '\t' : *p);
    }
    tb_add(b, "\n");
    ++b->no;
}

static ayolo_labels *tb_done(tb_t *b)
{
    char hdr[128], err[512];
    size_t hl;
    char *all;
    ayolo_labels *L = 0;
    int r;
    hl = (size_t)snprintf(hdr, sizeof hdr, "AYL\t1\t%d\t%d\t%d\t%d\n", b->segm, b->ni, b->nc, b->no);
    all = malloc(hl + b->n);
    memcpy(all, hdr, hl);
    memcpy(all + hl, b->t, b->n);
    r = ayolo_labels_parse("aygeom", all, hl + b->n, &L, err, sizeof err);
    if (r != 0 || !L) {
        printf("FAIL %s: the table the test wrote is refused: %s\n", cur, err);
        ++fails;
    }
    free(all);
    free(b->t);
    memset(b, 0, sizeof *b);
    return L;
}

typedef struct {
    int cls;
    double b[4];
    const char *polys;
} ob_t;

typedef struct {
    int w, h, n;
    const ob_t *o;
} im_t;

static ayolo_labels *mkn(int segm, int nc, const im_t *im, int ni)
{
    tb_t b;
    int i, j;
    char name[32];
    tb_init(&b, segm, nc);
    for (i = 0; i < ni; ++i) {
        snprintf(name, sizeof name, "i%d.jpg", i);
        tb_image(&b, name, im[i].w, im[i].h, im[i].n);
        for (j = 0; j < im[i].n; ++j) tb_obj(&b, im[i].o[j].cls, im[i].o[j].b[0], im[i].o[j].b[1], im[i].o[j].b[2], im[i].o[j].b[3], segm ? im[i].o[j].polys : 0);
    }
    return tb_done(&b);
}

static ayolo_labels *mk1(int segm, int nc, int w, int h, const ob_t *o, int n)
{
    im_t im;
    im.w = w;
    im.h = h;
    im.n = n;
    im.o = o;
    return mkn(segm, nc, &im, 1);
}

// ---------------------------------------------------------------- the D30 source: position p is packed image p
typedef struct {
    const ayolo_labels *L;
    int n;
    int fail_entry, fail_load;   // positions that fail, -1 none
    int wrong_size;              // a position whose image has another size than the table's, -1 none
} ts_t;

static int ts_entry(void *ctx, int p, char *err, size_t n)
{
    ts_t *t = ctx;
    if (p == t->fail_entry) {
        snprintf(err, n, "entry failed at %d", p);
        return -1;
    }
    if (p < 0 || p >= t->n) {
        snprintf(err, n, "position %d out of range", p);
        return -1;
    }
    return p;
}

static int ts_load(void *ctx, int p, image *out, char *err, size_t n)
{
    ts_t *t = ctx;
    const char *name;
    int w, h, first, nobj, x, y;
    image im;
    if (p == t->fail_load) {
        snprintf(err, n, "load failed at %d", p);
        return -1;
    }
    ayolo_labels_image(t->L, p, &name, &w, &h, &first, &nobj);
    if (p == t->wrong_size) h = h * 2 / 3 > 0 ? h * 2 / 3 : h + 1;
    im = make_image(w, h, 3);
    for (y = 0; y < h; ++y) {
        for (x = 0; x < w; ++x) {
            im.data[(size_t)y * w + x] = (float)x / 1024.0f;
            im.data[(size_t)h * w + (size_t)y * w + x] = (float)y / 1024.0f;
            im.data[2 * (size_t)h * w + (size_t)y * w + x] = (float)(p + 1) / 16.0f;
        }
    }
    *out = im;
    return 0;
}

static void ts_source(ayolo_source *s, ts_t *t, const ayolo_labels *L, int n)
{
    memset(t, 0, sizeof *t);
    t->L = L;
    t->n = n;
    t->fail_entry = t->fail_load = t->wrong_size = -1;
    s->n = n;
    s->entry = ts_entry;
    s->load = ts_load;
    s->ctx = t;
}

// ---------------------------------------------------------------- one sample
typedef struct {
    int W, H, max, p0, plane;
    ayolo_params P;
    double u[13];
} cs_t;

typedef struct {
    float *x, *rows, *plane;
    ayolo_stats st;
    int rc, W, H, max;
    char err[256];
} res_t;

static cs_t cs_default(int W, int H)
{
    cs_t c;
    int i;
    memset(&c, 0, sizeof c);
    c.W = W;
    c.H = H;
    c.max = 6;
    c.P.area_thr = 0.1f;
    for (i = 0; i < 13; ++i) c.u[i] = 0.5;
    return c;
}

static void run(const ayolo_labels *L, const ayolo_source *src, const cs_t *c, res_t *r)
{
    size_t i, nx = (size_t)3 * c->W * c->H, np = (size_t)(c->W / 4) * (c->H / 4);
    memset(r, 0, sizeof *r);
    r->W = c->W;
    r->H = c->H;
    r->max = c->max;
    r->x = malloc(nx * sizeof(float));
    r->rows = malloc((size_t)(c->max > 0 ? 5 * c->max : 1) * sizeof(float));
    r->plane = c->plane ? malloc(np * sizeof(float)) : 0;
    for (i = 0; i < nx; ++i) r->x[i] = SENTINEL;
    for (i = 0; i < (size_t)(5 * c->max); ++i) r->rows[i] = SENTINEL;
    if (r->plane)
        for (i = 0; i < np; ++i) r->plane[i] = SENTINEL;
    r->rc = ayolo_sample_u(L, src, c->p0, c->W, c->H, &c->P, c->u, c->max, r->x, r->rows, r->plane, &r->st, r->err, sizeof r->err);
}

static void res_free(res_t *r)
{
    free(r->x);
    free(r->rows);
    free(r->plane);
    memset(r, 0, sizeof *r);
}

static float PX(const res_t *r, int i, int j, int c)
{
    return r->x[((size_t)c * r->H + j) * r->W + i];
}

static void chk_px(const char *what, const res_t *r, int i, int j, double a, double b, double c)
{
    double e[3], g[3];
    int k;
    e[0] = a; e[1] = b; e[2] = c;
    for (k = 0; k < 3; ++k) g[k] = PX(r, i, j, k);
    for (k = 0; k < 3; ++k)
        CHECK(finite_d(g[k]) && fabs(g[k] - e[k]) <= 2e-6, "%s: pixel (%d,%d) channel %d is %.9g, want %.12g", what, i, j, k, g[k], e[k]);
}

static void chk_border(const char *what, const res_t *r, int i, int j)
{
    int k;
    for (k = 0; k < 3; ++k) {
        float v = PX(r, i, j, k);
        float bf = BORDER_F;
        CHECK(memcmp(&v, &bf, sizeof v) == 0, "%s: pixel (%d,%d) channel %d is %.9g, want the border %.9g", what, i, j, k, v, (double)BORDER_F);
    }
}

// the row j: x y w h class
static void chk_row(const char *what, const res_t *r, int j, double x, double y, double w, double h, double cls)
{
    const float *p = r->rows + 5 * j;
    CHECK(j < r->max && finite_f(p[0]) && fabs(p[0] - x) <= 1e-6 && fabs(p[1] - y) <= 1e-6 && fabs(p[2] - w) <= 1e-6 && fabs(p[3] - h) <= 1e-6 && p[4] == (float)cls,
          "%s: row %d is (%.9g %.9g %.9g %.9g %.9g), want (%.9g %.9g %.9g %.9g %.9g)", what, j, p[0], p[1], p[2], p[3], p[4], x, y, w, h, cls);
}

// the rows from `from` on are all zero
static void chk_rows_zero(const char *what, const res_t *r, int from)
{
    int k, bad = 0;
    for (k = 5 * from; k < 5 * r->max; ++k)
        if (r->rows[k] != 0.0f) ++bad;
    CHECK(bad == 0, "%s: %d of the floats after row %d are not 0", what, bad, from);
}

static void chk_stats(const char *what, const res_t *r, int objects, int outside, int filtered, int cut, int kept, int mosaic)
{
    CHECK(r->st.objects == objects && r->st.outside == outside && r->st.filtered == filtered && r->st.cut == cut && r->st.kept == kept && r->st.mosaic == mosaic,
          "%s: stats objects %d outside %d filtered %d cut %d kept %d mosaic %d, want %d %d %d %d %d %d", what, r->st.objects, r->st.outside, r->st.filtered, r->st.cut,
          r->st.kept, r->st.mosaic, objects, outside, filtered, cut, kept, mosaic);
}

// every float written (no sentinel left), finite
static void chk_written(const char *what, const res_t *r)
{
    size_t i, nx = (size_t)3 * r->W * r->H, bad = 0, np = (size_t)(r->W / 4) * (r->H / 4);
    for (i = 0; i < nx; ++i)
        if (r->x[i] == SENTINEL || !finite_f(r->x[i])) ++bad;
    CHECK(bad == 0, "%s: %zu pixel values are not written or not finite", what, bad);
    bad = 0;
    for (i = 0; i < (size_t)(5 * r->max); ++i)
        if (r->rows[i] == SENTINEL || !finite_f(r->rows[i])) ++bad;
    CHECK(bad == 0, "%s: %zu row floats are not written or not finite", what, bad);
    bad = 0;
    if (r->plane)
        for (i = 0; i < np; ++i)
            if (r->plane[i] == SENTINEL || !finite_f(r->plane[i])) ++bad;
    CHECK(bad == 0, "%s: %zu plane values are not written or not finite", what, bad);
}

// the plane of r as 8 lines of digits ("0" .. "9"), for hp rows
static void plane_text(const res_t *r, char *out, size_t cap)
{
    int hp = r->H / 4, wp = r->W / 4, y, x;
    size_t n = 0;
    for (y = 0; y < hp; ++y) {
        for (x = 0; x < wp; ++x) {
            float v = r->plane[(size_t)y * wp + x];
            if (n + 2 < cap) out[n++] = (v >= 0 && v < 10 && v == (float)(int)v) ? (char)('0' + (int)v) : '?';
        }
        if (y + 1 < hp && n + 2 < cap) out[n++] = '/';
    }
    out[n] = 0;
}

// ---------------------------------------------------------------- 8 rng
static void st_rng(void)
{
    static const uint64_t s0[5] = {0xe220a8397b1dcdafULL, 0x6e789e6aa1b965f4ULL, 0x06c45d188009454fULL, 0xf88bb8a8724c81ecULL, 0x1b39896a51a8749bULL};
    static const uint64_t s1[3] = {0x910a2dec89025cc1ULL, 0xbeeb8da1658eec67ULL, 0xf893a2eefb32555eULL};
    static const double u0[5] = {0.8833108082136426, 0.43152799704850997, 0.026433771592597743, 0.9708819781538285, 0.10634669156721244};
    static const int b10[5] = {8, 4, 0, 9, 1}, b7[5] = {6, 3, 0, 6, 0};
    uint64_t st, a, ref;
    int i;
    cur = "rng";
    st = 0;
    for (i = 0; i < 5; ++i) {
        uint64_t before = st;
        a = ayolo_next(&st);
        CHECK(a == s0[i], "state 0, output %d is %016" PRIx64 ", want %016" PRIx64, i, a, s0[i]);
        CHECK(st == before + GAMMA, "a draw adds 0x9E3779B97F4A7C15 to the state: %016" PRIx64 " after %016" PRIx64, st, before);
    }
    st = 1;
    for (i = 0; i < 3; ++i) {
        a = ayolo_next(&st);
        CHECK(a == s1[i], "state 1, output %d is %016" PRIx64 ", want %016" PRIx64, i, a, s1[i]);
    }
    st = 0;
    ref = 0;
    for (i = 0; i < 5; ++i) {
        CHECK(ayolo_state(0, (uint64_t)i) == s0[i], "ayolo_state(0, %d) = %016" PRIx64 ", want %016" PRIx64, i, ayolo_state(0, (uint64_t)i), s0[i]);
        CHECK(ayolo_state(0, (uint64_t)i) == t_next(&ref), "ayolo_state(0, %d) differs from the test's generator", i);
    }
    CHECK(ayolo_state(1, 0) == s1[0], "ayolo_state(1, 0) = %016" PRIx64 ", want %016" PRIx64, ayolo_state(1, 0), s1[0]);
    st = 0;
    for (i = 0; i < 5; ++i) {
        double u = ayolo_u01(&st);
        CHECK(u == u0[i], "u01 %d of state 0 is %.17g, want %.17g", i, u, u0[i]);
    }
    st = 0;
    for (i = 0; i < 5; ++i) CHECK(ayolo_below(&st, 10) == b10[i], "below(.., 10) %d is wrong", i);
    st = 0;
    for (i = 0; i < 5; ++i) CHECK(ayolo_below(&st, 7) == b7[i], "below(.., 7) %d is wrong", i);
    st = 0;
    for (i = 0; i < 5; ++i) CHECK(ayolo_below(&st, 1) == 0, "below(.., 1) %d is not 0", i);
    st = 12345;
    for (i = 0; i < 200; ++i) {
        uint64_t before = st;
        int v = ayolo_below(&st, 640);
        CHECK(v >= 0 && v < 640 && st == before + GAMMA, "below(.., 640) = %d or the state moved by another amount", v);
    }
}

// ---------------------------------------------------------------- the 4-source table of statements 9, 11, 15 to 17
static const ob_t T4_o0[] = {{1, {250, 200, 310, 239}, "250,200,310,200,310,239,250,239"}};
static const ob_t T4_o1[] = {{2, {0, 0, 40, 120}, "0,0,40,0,40,120,0,120"}, {3, {0, 280, 40, 320}, "0,280,40,280,40,320,0,320"}};
static const ob_t T4_o2[] = {{4, {500, 100, 600, 300}, "500,100,600,100,600,300,500,300"}};
static const ob_t T4_o3[] = {{5, {10, 10, 20, 20}, "10,10,20,10,20,20,10,20"}};
static const im_t T4[4] = {{320, 240, 1, T4_o0}, {160, 320, 2, T4_o1}, {640, 640, 1, T4_o2}, {100, 50, 1, T4_o3}};
static const im_t T4_empty[4] = {{320, 240, 0, 0}, {160, 320, 0, 0}, {640, 640, 0, 0}, {100, 50, 0, 0}};

// the mosaic case of statement 11 (a): S = 320, mosaic 1, identity affine, u[0] = 0, positions 1, 2, 3
static cs_t mosaic_case(double u4, double u5)
{
    cs_t c = cs_default(320, 320);
    c.P.mosaic = 1;
    c.u[0] = 0;
    c.u[1] = 0.25;
    c.u[2] = 0.5;
    c.u[3] = 0.75;
    c.u[4] = u4;
    c.u[5] = u5;
    return c;
}

// ---------------------------------------------------------------- 9 draws
static int same_bytes(const res_t *a, const res_t *b)
{
    size_t nx = (size_t)3 * a->W * a->H, np = (size_t)(a->W / 4) * (a->H / 4);
    if (memcmp(a->x, b->x, nx * sizeof(float))) return 0;
    if (memcmp(a->rows, b->rows, (size_t)5 * a->max * sizeof(float))) return 0;
    if ((a->plane != 0) != (b->plane != 0)) return 0;
    if (a->plane && memcmp(a->plane, b->plane, np * sizeof(float))) return 0;
    return 1;
}

static void st_draws(void)
{
    ayolo_labels *L4 = mkn(1, 6, T4, 4), *L1 = mkn(1, 6, T4, 1);
    ts_t t4, t1;
    ayolo_source s4, s1;
    int plane, mosaic, k, a;
    cur = "draws";
    ts_source(&s4, &t4, L4, 4);
    ts_source(&s1, &t1, L1, 1);
    for (mosaic = 0; mosaic < 2; ++mosaic) {
        for (plane = 0; plane < 2; ++plane) {
            for (k = 0; k < 2; ++k) {
                const ayolo_labels *L = k ? L1 : L4;
                const ayolo_source *s = k ? &s1 : &s4;
                cs_t c = cs_default(128, 128);
                res_t r1, r2;
                uint64_t st, st0, rep;
                ayolo_stats stats;
                char err[256] = "";
                int rc;
                c.P.mosaic = (float)mosaic;
                c.P.scale = 0.4f;
                c.P.translate = 0.1f;
                c.P.flip_lr = 0.5f;
                c.P.hsv_h = 0.1f;
                c.P.hsv_s = 0.5f;
                c.P.hsv_v = 0.3f;
                c.plane = plane;
                c.max = 6;
                st0 = st = ayolo_state(99, (uint64_t)(mosaic * 4 + plane * 2 + k));
                rep = st0;
                for (a = 0; a < 13; ++a) c.u[a] = t_u01(&rep);
                // ayolo_sample: the draws come from the state
                memset(&r1, 0, sizeof r1);
                r1.W = r1.H = 128;
                r1.max = c.max;
                r1.x = malloc((size_t)3 * 128 * 128 * sizeof(float));
                r1.rows = malloc(5 * 6 * sizeof(float));
                r1.plane = plane ? malloc(32 * 32 * sizeof(float)) : 0;
                rc = ayolo_sample(L, s, 0, 128, 128, &c.P, &st, c.max, r1.x, r1.rows, r1.plane, &stats, err, sizeof err);
                CHECK(rc == 0, "ayolo_sample (mosaic %d plane %d table %d): %s", mosaic, plane, k, err);
                CHECK(st == st0 + 13 * GAMMA, "mosaic %d plane %d table %d: the state is %016" PRIx64 " after the sample, want %016" PRIx64, mosaic, plane, k, st, st0 + 13 * GAMMA);
                CHECK(stats.mosaic == (c.u[0] < c.P.mosaic ? 1 : 0), "mosaic %d: stats.mosaic %d", mosaic, stats.mosaic);
                run(L, s, &c, &r2);
                CHECK(r2.rc == 0, "ayolo_sample_u replay: %s", r2.err);
                CHECK(same_bytes(&r1, &r2), "mosaic %d plane %d table %d: ayolo_sample and ayolo_sample_u on the replayed draws give other bytes", mosaic, plane, k);
                CHECK(memcmp(&stats, &r2.st, sizeof stats) == 0, "mosaic %d plane %d table %d: the stats differ", mosaic, plane, k);
                res_free(&r1);
                res_free(&r2);
            }
        }
    }
    {   // a swapped pair of draws changes the bytes (scale, translation, flip and HSV all differ, mosaic on)
        cs_t c = cs_default(128, 128);
        static const double uu[13] = {0.25, 0.6, 0.8, 0.1, 0.2, 0.7, 0.85, 0.1, 0.65, 0.15, 0.8, 0.05, 0.95};
        res_t ref;
        int pair;
        for (a = 0; a < 13; ++a) c.u[a] = uu[a];
        c.P.mosaic = 0.5f;
        c.P.scale = 0.4f;
        c.P.translate = 0.1f;
        c.P.flip_lr = 0.5f;
        c.P.hsv_h = 0.1f;
        c.P.hsv_s = 0.5f;
        c.P.hsv_v = 0.3f;
        c.plane = 1;
        run(L4, &s4, &c, &ref);
        CHECK(ref.rc == 0 && ref.st.mosaic == 1, "the reference case of the swap test: rc %d mosaic %d", ref.rc, ref.st.mosaic);
        for (pair = 0; pair < 12; ++pair) {
            cs_t d = c;
            res_t sw;
            d.u[pair] = c.u[pair + 1];
            d.u[pair + 1] = c.u[pair];
            run(L4, &s4, &d, &sw);
            CHECK(sw.rc == 0 && !same_bytes(&ref, &sw), "swapping draws %d and %d leaves the bytes unchanged: the order of the draws is not pinned", pair, pair + 1);
            res_free(&sw);
        }
        res_free(&ref);
    }
    {   // mosaic iff u[0] < mosaic; tile positions floor(u * nset), clamped
        res_t r;
        cs_t c = mosaic_case(0.25, 0.125);
        c.P.mosaic = 0.5f;
        c.u[0] = 0.5;
        run(L4, &s4, &c, &r);
        CHECK(r.rc == 0 && r.st.mosaic == 0, "u[0] = .5 with mosaic .5 must be a letterbox (stats.mosaic %d)", r.st.mosaic);
        res_free(&r);
        c.u[0] = 0.25;
        run(L4, &s4, &c, &r);
        CHECK(r.rc == 0 && r.st.mosaic == 1, "u[0] = .25 with mosaic .5 must be a mosaic (stats.mosaic %d)", r.st.mosaic);
        res_free(&r);
        {   // the position of tile 1 is read at pixel (80, 0) of statement 11 (a): channel 2 = (position + 1) / 16
            static const double us[] = {0.0, 0.25, 0.5, 0.75, 1.0 - 1.0 / 9007199254740992.0};
            static const int want4[] = {0, 1, 2, 3, 3};
            int i;
            c.P.mosaic = 1;
            c.u[0] = 0;
            for (i = 0; i < 5; ++i) {
                c.u[1] = us[i];
                run(L4, &s4, &c, &r);
                CHECK(r.rc == 0 && fabs(PX(&r, 80, 0, 2) - (want4[i] + 1) / 16.0) <= 1e-7, "u[1] = %.17g with 4 positions: channel 2 is %.9g, want position %d", us[i], PX(&r, 80, 0, 2), want4[i]);
                res_free(&r);
            }
        }
        {   // 3 positions: floor(u * 3)
            ts_t t3;
            ayolo_source s3;
            ayolo_labels *L3 = mkn(1, 6, T4, 3);
            static const double us[] = {0.3, 0.34, 0.67, 0.999999};
            static const int want3[] = {0, 1, 2, 2};
            int i;
            ts_source(&s3, &t3, L3, 3);
            for (i = 0; i < 4; ++i) {
                c.u[1] = us[i];
                run(L3, &s3, &c, &r);
                CHECK(r.rc == 0 && fabs(PX(&r, 80, 0, 2) - (want3[i] + 1) / 16.0) <= 1e-7, "u[1] = %g with 3 positions: channel 2 is %.9g, want position %d", us[i], PX(&r, 80, 0, 2), want3[i]);
                res_free(&r);
            }
            ayolo_labels_free(L3);
        }
    }
    ayolo_labels_free(L4);
    ayolo_labels_free(L1);
}

// ---------------------------------------------------------------- 10 letterbox
// mosaic 0, scale 0, translate 0, flip_lr 0, hsv 0, no plane, max 4; the u are irrelevant
static void letterbox_case(const char *what, int sw, int sh, int W, int H, cs_t *c, res_t *r)
{
    ayolo_labels *L = mk1(1, 1, sw, sh, 0, 0);
    ts_t t;
    ayolo_source s;
    ts_source(&s, &t, L, 1);
    *c = cs_default(W, H);
    c->max = 4;
    run(L, &s, c, r);
    CHECK(r->rc == 0, "%s: %s", what, r->err);
    if (r->rc == 0) chk_written(what, r);
    ayolo_labels_free(L);
}

static void st_letterbox(void)
{
    cs_t c;
    res_t r;
    int i, j, bad;
    cur = "letterbox";
    // (a) 640x480 into 320x320: tile 320x240 (nh = (480*320 + 639)/640 = 240), pad (0, 40); rx = ry = .5; pixel (10,50): o = (21, 21),
    // read at (20.5, 20.5): 20.5/1024 = 0.02001953125
    letterbox_case("10a", 640, 480, 320, 320, &c, &r);
    chk_px("10a", &r, 10, 50, 0.02001953125, 0.02001953125, 1 / 16.0);
    chk_px("10a", &r, 10, 40, 0.02001953125, 0.00048828125, 1 / 16.0);
    chk_px("10a", &r, 10, 279, 0.02001953125, 0.46728515625, 1 / 16.0);
    chk_border("10a", &r, 10, 39);
    chk_border("10a", &r, 10, 280);
    chk_border("10a", &r, 0, 0);
    chk_border("10a", &r, 319, 319);
    res_free(&r);
    // (b) into 640x640: tile 640x480 (nh = (480*640 + 639)/640 = 480), pad (0, 80), r = 1
    letterbox_case("10b", 640, 480, 640, 640, &c, &r);
    chk_px("10b", &r, 10, 80, 0.009765625, 0, 1 / 16.0);
    chk_px("10b", &r, 10, 559, 0.009765625, 0.4677734375, 1 / 16.0);
    chk_border("10b", &r, 10, 79);
    chk_border("10b", &r, 10, 560);
    res_free(&r);
    // (c) 320x640 into 320x320: 320*640 > 320*320 so nh = 320, nw = (320*320 + 639)/640 = 160, pad (80, 0), r = .5
    letterbox_case("10c", 320, 640, 320, 320, &c, &r);
    chk_px("10c", &r, 80, 0, 0.00048828125, 0.00048828125, 1 / 16.0);
    chk_px("10c", &r, 239, 319, 0.31103515625, 0.62353515625, 1 / 16.0);
    chk_border("10c", &r, 79, 0);
    chk_border("10c", &r, 240, 0);
    res_free(&r);
    // (d) 100x50 into 320x320 (upscale): 320*50 <= 320*100, nw = 320, nh = (50*320 + 99)/100 = 160, pad (0, 80), r = 3.2
    letterbox_case("10d", 100, 50, 320, 320, &c, &r);
    chk_px("10d", &r, 0, 80, 0, 0, 1 / 16.0);                              // o = (.15625, .15625): read at -.34375, clamped to 0
    chk_px("10d", &r, 160, 160, 0.048492431640625, 0.024078369140625, 1 / 16.0);
    chk_border("10d", &r, 0, 79);
    res_free(&r);
    // (e) 5x2 into 12x12: nw = 12, nh = (2*12 + 4)/5 = 5, pad (0, (12-5)/2 = 3): the odd pixel goes below; rx = 2.4, ry = 2.5
    letterbox_case("10e", 5, 2, 12, 12, &c, &r);
    for (i = 0; i < 12; ++i) {
        chk_border("10e row 2", &r, i, 2);
        chk_border("10e row 8", &r, i, 8);
    }
    chk_px("10e", &r, 6, 5, 0.0021565755208333335, 0.00048828125, 1 / 16.0);   // o = (6.5/2.4, 2.5/2.5): (2.2083333 / 1024, .5 / 1024)
    chk_px("10e", &r, 6, 3, 0.0021565755208333335, 0, 1 / 16.0);               // o_y = .2: read at -.3, clamped to the first row
    chk_px("10e", &r, 6, 7, 0.0021565755208333335, 0.0009765625, 1 / 16.0);    // o_y = 1.8: read at 1.3, clamped to the last row (y = 1)
    res_free(&r);
    // (f) 640x480 into a 64x32 net: 64*480 > 32*640 so nh = 32, nw = (640*32 + 479)/480 = 43, pad ((64-43)/2 = 10, 0)
    letterbox_case("10f", 640, 480, 64, 32, &c, &r);
    for (j = 0; j < 32; ++j) {
        chk_border("10f col 9", &r, 9, j);
        chk_border("10f col 53", &r, 53, j);
        CHECK(fabs(PX(&r, 10, j, 2) - 1 / 16.0) <= 1e-7 && fabs(PX(&r, 52, j, 2) - 1 / 16.0) <= 1e-7, "10f: the tile does not fill columns 10 and 52 at row %d", j);
    }
    // pixel (10, 0): o = (.5 * 640/43, .5 * 480/32) = (7.4418605, 7.5): read at (6.9418605, 7), written as plain division
    chk_px("10f", &r, 10, 0, (0.5 * 640.0 / 43.0 - 0.5) / 1024.0, 7.0 / 1024.0, 1 / 16.0);
    res_free(&r);
    // (g) a 1x1 image into 64x64: tile 64x64 (nw = 64, nh = (1*64 + 0)/1 = 64), constant (clamped to pixel (0,0))
    letterbox_case("10g 1x1", 1, 1, 64, 64, &c, &r);
    bad = 0;
    for (i = 0; i < 64; ++i)
        for (j = 0; j < 64; ++j)
            if (PX(&r, i, j, 0) != 0 || PX(&r, i, j, 1) != 0 || fabs(PX(&r, i, j, 2) - 1 / 16.0) > 1e-7) ++bad;
    CHECK(bad == 0, "10g: %d pixels of the 1x1 upscale are not the single pixel", bad);
    res_free(&r);
    // and a 1048576x1 image: nw = 64, nh = (1*64 + 1048575)/1048576 = 1, pad (0, 31); o_x = (i + .5) * 16384, read at o_x - .5
    letterbox_case("10g 1048576x1", 1048576, 1, 64, 64, &c, &r);
    for (i = 0; i < 64; ++i) {
        chk_px("10g long", &r, i, 31, ((i + 0.5) * 16384.0 - 0.5) / 1024.0, 0, 1 / 16.0);
        chk_border("10g long row 30", &r, i, 30);
        chk_border("10g long row 32", &r, i, 32);
    }
    res_free(&r);
}

// ---------------------------------------------------------------- 11 mosaic
static void st_mosaic(void)
{
    ayolo_labels *L = mkn(1, 6, T4_empty, 4);
    ts_t t;
    ayolo_source s;
    cs_t c;
    res_t r;
    double e = 1.0 - 1.0 / 1048576.0;
    cur = "mosaic";
    ts_source(&s, &t, L, 4);
    // tiles of S = 320: 320x240 (nh = (240*320 + 319)/320 = 240), 160x320, 320x320 (rx = .5), 320x160 (nh = (50*320 + 99)/100 = 160, rx = ry = 3.2).
    // with scale 0 and translate 0 the affine is q = p - 160 (s = 1, t = (160,160), c = (320,320)).
    // (a) u4 = .25, u5 = .125: xc = 160 + 80 = 240, yc = 160 + 40 = 200; pads (-80,-40), (240,-120), (-80,200), (240,200)
    c = mosaic_case(0.25, 0.125);
    run(L, &s, &c, &r);
    CHECK(r.rc == 0, "11a: %s", r.err);
    chk_written("11a", &r);
    chk_px("11a", &r, 0, 0, 0.234375, 0.1953125, 1 / 16.0);                // p = (160.5, 160.5): tile 0, o = (240.5, 200.5)
    chk_px("11a", &r, 79, 0, 0.3115234375, 0.1953125, 1 / 16.0);           // p.x = 239.5 < 240: still tile 0
    chk_px("11a", &r, 80, 0, 0, 0.2734375, 2 / 16.0);                      // p.x = 240.5: tile 1, o = (.5, 280.5)
    chk_px("11a", &r, 0, 39, 0.234375, 0.2333984375, 1 / 16.0);            // p.y = 199.5 < 200: tile 0
    chk_px("11a", &r, 80, 39, 0, 0.3115234375, 2 / 16.0);
    chk_px("11a", &r, 0, 40, 0.46923828125, 0.00048828125, 3 / 16.0);      // p.y = 200.5: tile 2, o = (481, 1)
    chk_px("11a", &r, 80, 40, 0, 0, 4 / 16.0);                             // tile 3, o = (.156, .156): clamped
    chk_px("11a", &r, 100, 100, 0.005767822265625, 0.017974853515625, 4 / 16.0);
    chk_border("11a", &r, 319, 319);                                       // p = (479.5, 479.5): below tile 3 (200 + 160 = 360)
    res_free(&r);
    // (b) u4 = u5 = 0: centre (160,160), pads (-160,-80), (160,-160), (-160,160), (160,160)
    c = mosaic_case(0, 0);
    run(L, &s, &c, &r);
    CHECK(r.rc == 0, "11b: %s", r.err);
    chk_px("11b", &r, 0, 0, 0, 0, 4 / 16.0);
    chk_px("11b", &r, 0, 79, 0, 0.023773193359375, 4 / 16.0);
    chk_px("11b", &r, 319, 100, 0.0966796875, 0.030181884765625, 4 / 16.0);   // a_x = 99.34 clamped to the last column (99)
    chk_border("11b", &r, 318, 318);
    chk_border("11b", &r, 319, 319);
    chk_border("11b", &r, 0, 319);
    res_free(&r);
    // (c) u4 = u5 = 1 - 2^-20: floor(319.9997) = 319, centre (479,479) = 3S/2 - 1; pads (159,239), (479,159), (159,479), (479,479)
    c = mosaic_case(e, e);
    run(L, &s, &c, &r);
    CHECK(r.rc == 0, "11c: %s", r.err);
    chk_border("11c", &r, 0, 0);
    chk_px("11c", &r, 0, 79, 0.0009765625, 0, 1 / 16.0);
    chk_px("11c", &r, 318, 318, 0.3115234375, 0.2333984375, 1 / 16.0);
    chk_px("11c", &r, 319, 319, 0, 0, 4 / 16.0);
    chk_px("11c", &r, 319, 100, 0, 0.0986328125, 2 / 16.0);
    chk_px("11c", &r, 0, 319, 0.00244140625, 0.00048828125, 3 / 16.0);
    res_free(&r);
    // (d) scale .5, u6 = 0: s = .5, p = 2q + 160 - ... centre (240,200): pixel (0,0): p = (q - 160)/.5 + 320 = (0.5 - 160)*2 + 320 = 1
    c = mosaic_case(0.25, 0.125);
    c.P.scale = 0.5f;
    c.u[6] = 0;
    run(L, &s, &c, &r);
    CHECK(r.rc == 0, "11d: %s", r.err);
    chk_px("11d", &r, 0, 0, 0.07861328125, 0.03955078125, 1 / 16.0);
    chk_px("11d", &r, 119, 99, 0.31103515625, 0.23291015625, 1 / 16.0);
    chk_px("11d", &r, 120, 99, 0.00048828125, 0.31103515625, 2 / 16.0);
    chk_border("11d", &r, 319, 319);
    res_free(&r);
    // repeated positions: u1 = u2 = u3 = .25 shows position 1 in tiles 1 to 3, each at its own pad (240,-120), (80,200), (240,200)
    c = mosaic_case(0.25, 0.125);
    c.u[2] = 0.25;
    c.u[3] = 0.25;
    run(L, &s, &c, &r);
    CHECK(r.rc == 0, "11 repeated: %s", r.err);
    chk_px("11 repeated tile 1", &r, 80, 0, 0, 0.2734375, 2 / 16.0);
    // tile 2 is the 160x320 image at pad (80,200): pixel (0,40): p = (160.5, 200.5) -> o = (80.5, .5) -> a = (80, 0)
    chk_px("11 repeated tile 2", &r, 0, 40, 80.0 / 1024.0, 0, 2 / 16.0);
    // tile 3 at pad (240,200): pixel (80,40): p = (240.5, 200.5) -> o = (.5, .5) -> a = (0, 0)
    chk_px("11 repeated tile 3", &r, 80, 40, 0, 0, 2 / 16.0);
    res_free(&r);
    ayolo_labels_free(L);
}

// ---------------------------------------------------------------- 12 affine, 13 border
static cs_t affine_case(int flip)
{
    cs_t c = cs_default(320, 320);
    c.P.scale = 0.5f;
    c.P.translate = 0.1f;   // the float .1f is not .1: the translation below is .1f's value, within the pixel tolerance
    c.u[6] = 0.75;
    c.u[7] = 0.75;
    c.u[8] = 0.25;
    c.u[9] = 0;
    c.P.flip_lr = flip ? 1.0f : 0.0f;
    return c;
}

static void st_affine(void)
{
    ayolo_labels *L = mk1(1, 1, 640, 480, 0, 0);
    ts_t t;
    ayolo_source s;
    cs_t c;
    res_t a, b;
    int i, j, bad = 0;
    cur = "affine";
    ts_source(&s, &t, L, 1);
    // letterbox 640x480 into 320: tile 320x240 pad (0,40), rx = .5. scale .5, u6 = .75: s = 1 - .5 + 2*.5*.75 = 1.25; translate .1:
    // t = ((.5 - .1 + .2*.75) * 320, (.5 - .1 + .2*.25) * 320) = (176, 144); c = (160,160). Pixel (176,144): q = (176.5, 144.5),
    // p = (q - t)/s + c = (160.4, 160.4), o = (320.8, (160.4 - 40)/.5 = 240.8), read at (320.3, 240.3): (.31279296875, .23466796875)
    c = affine_case(0);
    run(L, &s, &c, &a);
    CHECK(a.rc == 0, "12: %s", a.err);
    chk_px("12", &a, 176, 144, 0.31279296875, 0.23466796875, 1 / 16.0);
    chk_px("12", &a, 0, 0, 0.03779296875, 0.00966796875, 1 / 16.0);
    // flipped: q.x = W - q.x: pixel (176,144) reads what the unflipped affine puts at x = 320 - 176.5 = 143.5, and so on
    c = affine_case(1);
    run(L, &s, &c, &b);
    CHECK(b.rc == 0, "12 flip: %s", b.err);
    chk_px("12 flip", &b, 176, 144, 0.26123046875, 0.23466796875, 1 / 16.0);
    chk_px("12 flip", &b, 0, 0, 0.53623046875, 0.00966796875, 1 / 16.0);
    for (j = 0; j < 320; ++j) {
        for (i = 0; i < 320; ++i) {
            int k;
            for (k = 0; k < 3; ++k)
                if (fabs(PX(&b, i, j, k) - PX(&a, 319 - i, j, k)) > 2e-6) ++bad;
        }
    }
    CHECK(bad == 0, "12: %d values of the flipped sample differ from the unflipped one at (W-1-i, j)", bad);
    res_free(&b);
    // flip_lr 0 with u9 = 0 does not flip (strict <): the sample is the unflipped one
    c = affine_case(0);
    c.u[9] = 0;
    run(L, &s, &c, &b);
    CHECK(b.rc == 0 && memcmp(a.x, b.x, (size_t)3 * 320 * 320 * sizeof(float)) == 0, "12: flip_lr 0 with u[9] = 0 flipped the sample");
    res_free(&b);
    // flip_lr .5 with u9 = .5 does not flip either; with u9 = .4999 it does
    c = affine_case(0);
    c.P.flip_lr = 0.5f;
    c.u[9] = 0.5;
    run(L, &s, &c, &b);
    CHECK(b.rc == 0 && memcmp(a.x, b.x, (size_t)3 * 320 * 320 * sizeof(float)) == 0, "12: u[9] = flip_lr flipped the sample");
    res_free(&b);
    c.u[9] = 0.4999;
    run(L, &s, &c, &b);
    CHECK(b.rc == 0 && fabs(PX(&b, 0, 0, 0) - 0.53623046875) <= 2e-6, "12: u[9] just below flip_lr did not flip");
    res_free(&b);
    res_free(&a);
    ayolo_labels_free(L);
}

static void st_border(void)
{
    ayolo_labels *L = mk1(1, 1, 640, 480, 0, 0), *L4 = mkn(1, 6, T4_empty, 4);
    ts_t t, t4;
    ayolo_source s, s4;
    cs_t c;
    res_t r;
    int i, j;
    uint32_t want, got;
    float bf = BORDER_F;
    cur = "border";
    ts_source(&s, &t, L, 1);
    ts_source(&s4, &t4, L4, 4);
    memcpy(&want, &bf, sizeof want);
    c = cs_default(320, 320);
    run(L, &s, &c, &r);
    CHECK(r.rc == 0, "13: %s", r.err);
    for (j = 0; j < 40; ++j)
        for (i = 0; i < 320; i += 7) {
            int k;
            for (k = 0; k < 3; ++k) {
                memcpy(&got, &r.x[((size_t)k * 320 + j) * 320 + i], sizeof got);
                CHECK(got == want, "13: pixel (%d,%d) channel %d has bits %08x, want %08x (114.0f/255.0f)", i, j, k, got, want);
            }
        }
    CHECK(bf != 0.5f && bf != 114.0f / 256.0f, "the border must be neither .5 nor 114/256");
    res_free(&r);
    // outside the canvas: the rim case of 16 (mosaic, s = .5, q = .5 p + (80, 0)): output columns 0 to 79 are border
    c = mosaic_case(0.25, 0.125);
    c.P.scale = 0.5f;
    c.P.translate = 0.5f;
    c.u[6] = 0;
    c.u[7] = 0.75;
    c.u[8] = 0.5;
    run(L4, &s4, &c, &r);
    CHECK(r.rc == 0, "13 rim: %s", r.err);
    for (j = 0; j < 320; j += 13)
        for (i = 0; i < 80; ++i) {
            int k;
            for (k = 0; k < 3; ++k) {
                memcpy(&got, &r.x[((size_t)k * 320 + j) * 320 + i], sizeof got);
                CHECK(got == want, "13 rim: pixel (%d,%d) channel %d has bits %08x, want %08x", i, j, k, got, want);
            }
        }
    CHECK(fabs(PX(&r, 80, 0, 2) - 1 / 16.0) <= 1e-7, "13 rim: pixel (80,0) is not tile 0");
    res_free(&r);
    ayolo_labels_free(L);
    ayolo_labels_free(L4);
}

// ---------------------------------------------------------------- 14 hsv
// a source whose images are constant colour
typedef struct {
    const ayolo_labels *L;
    float c[3];
} cn_t;

static int cn_entry(void *ctx, int p, char *err, size_t n)
{
    (void)ctx;
    (void)err;
    (void)n;
    return p;
}

static int cn_load(void *ctx, int p, image *out, char *err, size_t n)
{
    cn_t *t = ctx;
    const char *name;
    int w, h, first, nobj, k;
    size_t i;
    (void)err;
    (void)n;
    ayolo_labels_image(t->L, p, &name, &w, &h, &first, &nobj);
    *out = make_image(w, h, 3);
    for (k = 0; k < 3; ++k)
        for (i = 0; i < (size_t)w * h; ++i) out->data[(size_t)k * w * h + i] = t->c[k];
    return 0;
}

static void hsv_run(const ayolo_labels *L, float r, float g, float b, const cs_t *c, res_t *res)
{
    cn_t t;
    ayolo_source s;
    t.L = L;
    t.c[0] = r;
    t.c[1] = g;
    t.c[2] = b;
    s.n = 1;
    s.entry = cn_entry;
    s.load = cn_load;
    s.ctx = &t;
    run(L, &s, c, res);
}

static void st_hsv(void)
{
    ayolo_labels *L = mk1(0, 1, 8, 8, 0, 0);
    cs_t c = cs_default(8, 8);
    res_t r;
    int i, k, same;
    cur = "hsv";
    // gains: 1 + (2*u - 1)*gain: hue 1 + .5*.25 = 1.125, saturation 1 + (-.5)*.5 = .75, value 1 + .75*.25 = 1.1875
    c.P.hsv_h = 0.25f;
    c.P.hsv_s = 0.5f;
    c.P.hsv_v = 0.25f;
    c.u[10] = 0.75;
    c.u[11] = 0.25;
    c.u[12] = 0.875;
    // (.8,.4,.2): v = .8, s = .6/.8 = .75, h = (.4 - .2)/.6/6 = .0555..; h' = frac(.0555..*1.125) = .0625, s' = .5625, v' = .95. Sector 0 (h'*6 = .375):
    // p = v(1 - s') = .415625, t = v(1 - s'(1 - .375)) = .95 * .6484375 = .616015625: (v, t, p)
    hsv_run(L, 0.8f, 0.4f, 0.2f, &c, &r);
    CHECK(r.rc == 0, "14: %s", r.err);
    for (i = 0; i < 64; ++i) {
        int x = i % 8, y = i / 8;
        if (fabs(PX(&r, x, y, 0) - 0.95) > 1e-5 || fabs(PX(&r, x, y, 1) - 0.616015625) > 1e-5 || fabs(PX(&r, x, y, 2) - 0.415625) > 1e-5) {
            CHECK(0, "14 (.8,.4,.2): pixel %d is (%.7g %.7g %.7g), want (.95 .616015625 .415625)", i, PX(&r, x, y, 0), PX(&r, x, y, 1), PX(&r, x, y, 2));
            break;
        }
    }
    res_free(&r);
    // (.8,.2,.4): h = (.2 - .4)/.6 = -1/3 + 6 = 5.6667 -> .9444; .9444*1.125 = 1.0625 -> frac .0625: the same colour
    hsv_run(L, 0.8f, 0.2f, 0.4f, &c, &r);
    CHECK(r.rc == 0, "14b: %s", r.err);
    chk_px("14 (.8,.2,.4)", &r, 3, 3, 0.95, 0.616015625, 0.415625);
    res_free(&r);
    // the gray 114/255: s = 0, v' = .4470588 * 1.1875 = .5308823529 in every channel
    hsv_run(L, 114.0f / 255.0f, 114.0f / 255.0f, 114.0f / 255.0f, &c, &r);
    chk_px("14 gray", &r, 0, 0, 0.5308823529, 0.5308823529, 0.5308823529);
    chk_px("14 gray", &r, 7, 7, 0.5308823529, 0.5308823529, 0.5308823529);
    res_free(&r);
    // (1,1,1): the value clip leaves it; (0,0,0) stays
    hsv_run(L, 1, 1, 1, &c, &r);
    chk_px("14 white", &r, 2, 5, 1, 1, 1);
    res_free(&r);
    hsv_run(L, 0, 0, 0, &c, &r);
    chk_px("14 black", &r, 2, 5, 0, 0, 0);
    res_free(&r);
    // saturation clip: (.9,.1,.1): s = .8/.9 = .8889 * .75 = .6667; no clip. A saturated colour (1,0,0): s = 1 -> .75; hue 0 stays 0:
    // (v, t, p) with h' = 0: (1.1875 clipped to 1, 1 - .75*... ) = (1, 0.25, 0.25)
    hsv_run(L, 1, 0, 0, &c, &r);
    chk_px("14 red", &r, 1, 1, 1, 0.25, 0.25);
    res_free(&r);
    // a hue that wraps and a saturation that clips: gains hue .25 -> u10 = 1 - tiny would be 1.25; use u11 = 1 - 2^-20 for r_s = 1 + .5 = 1.5 -> s' = min(1.5*.75, 1) = 1
    c.u[11] = 0.99999;
    // (.8,.4,.2): r_s = 1 + (2*.99999 - 1)*.5 = 1.499995: s' = min(.75 * 1.499995, 1) = 1; v' = .95; sector 0, h' = .0625: p = 0, t = v(1 - (1 - .375)) = .95 * .375
    hsv_run(L, 0.8f, 0.4f, 0.2f, &c, &r);
    chk_px("14 s clip", &r, 4, 4, 0.95, 0.95 * 0.375, 0);
    res_free(&r);
    // with all three params 0 the sample is bit-identical to the source (here the D30 source of position 0), whatever the u
    {
        ayolo_labels *L2 = mk1(0, 1, 8, 8, 0, 0);
        ts_t t;
        ayolo_source s;
        image src;
        char err[64];
        int pass;
        ts_source(&s, &t, L2, 1);
        ts_load(&t, 0, &src, err, sizeof err);
        for (pass = 0; pass < 3; ++pass) {
            cs_t z = cs_default(8, 8);
            for (k = 0; k < 13; ++k) z.u[k] = pass == 0 ? 0.0 : pass == 1 ? 0.999 : 0.1 * (k % 10);
            z.u[0] = 0.5;
            run(L2, &s, &z, &r);
            same = r.rc == 0 && memcmp(r.x, src.data, (size_t)3 * 64 * sizeof(float)) == 0;
            CHECK(same, "14: with the three HSV params 0 the sample is not bit-identical to the source (u pass %d)", pass);
            res_free(&r);
        }
        free_image(src);
        ayolo_labels_free(L2);
    }
    ayolo_labels_free(L);
}

// ---------------------------------------------------------------- 15 rows
static ayolo_labels *rows_table(int nc, int w, int h, const ob_t *o, int n)
{
    return mk1(0, nc, w, h, o, n);
}

static void st_rows(void)
{
    ts_t t;
    ayolo_source s;
    cs_t c;
    res_t r;
    cur = "rows";
    {   // (a) letterbox 640x480 into 320, identity: tile 320x240, pad (0,40), r = .5: canvas box (50,90,150,140); row (200/2/320, 230/2/320... )
        static const ob_t o[] = {{7, {100, 100, 300, 200}, 0}};
        ayolo_labels *L = rows_table(80, 640, 480, o, 1);
        ts_source(&s, &t, L, 1);
        c = cs_default(320, 320);
        run(L, &s, &c, &r);
        CHECK(r.rc == 0, "15a: %s", r.err);
        chk_row("15a", &r, 0, 0.3125, 0.359375, 0.3125, 0.15625, 7);
        chk_rows_zero("15a", &r, 1);
        chk_stats("15a", &r, 1, 0, 0, 0, 1, 0);
        chk_written("15a", &r);
        res_free(&r);
        // (b) the affine of 12: s = 1.25, t = (176,144), c = (160,160): x 1.25*(50 - 160) + 176 = 38.5 .. 163.5, y 56.5 .. 119
        c = affine_case(0);
        run(L, &s, &c, &r);
        chk_row("15b", &r, 0, 0.315625, 0.27421875, 0.390625, 0.1953125, 7);
        chk_stats("15b", &r, 1, 0, 0, 0, 1, 0);
        res_free(&r);
        c = affine_case(1);
        run(L, &s, &c, &r);
        chk_row("15b flip", &r, 0, 0.684375, 0.27421875, 0.390625, 0.1953125, 7);
        res_free(&r);
        ayolo_labels_free(L);
    }
    {   // (c) the mosaic of 11 a with objects at its four positions
        ayolo_labels *L = mkn(0, 6, T4, 4);
        ts_source(&s, &t, L, 4);
        c = mosaic_case(0.25, 0.125);
        run(L, &s, &c, &r);
        CHECK(r.rc == 0, "15c: %s", r.err);
        chk_row("15c row 0", &r, 0, 0.125, 0.0609375, 0.1875, 0.121875, 1);
        chk_row("15c row 1", &r, 1, 0.3125, 0.0625, 0.125, 0.125, 3);
        chk_row("15c row 2", &r, 2, 0.109375, 0.4375, 0.15625, 0.3125, 4);
        chk_row("15c row 3", &r, 3, 0.4, 0.275, 0.1, 0.1, 5);
        chk_rows_zero("15c", &r, 4);
        chk_stats("15c", &r, 5, 1, 0, 0, 4, 1);
        res_free(&r);
        ayolo_labels_free(L);
    }
    {   // (d) a 64x32 net: tile 43x32, pad (10,0), rx = 43/640, ry = 32/480; box (100,100,300,200): canvas x (100*43/640 + 10, 300*43/640 + 10),
        // y (100*32/480, 200*32/480); x and w divided by 64, y and h by 32
        static const ob_t o[] = {{2, {100, 100, 300, 200}, 0}};
        ayolo_labels *L = rows_table(80, 640, 480, o, 1);
        double x1 = 100 * 43.0 / 640 + 10, x2 = 300 * 43.0 / 640 + 10, y1 = 100 * 32.0 / 480, y2 = 200 * 32.0 / 480;
        ts_source(&s, &t, L, 1);
        c = cs_default(64, 32);
        run(L, &s, &c, &r);
        CHECK(r.rc == 0, "15d: %s", r.err);
        chk_row("15d", &r, 0, (x1 + x2) / 2 / 64, (y1 + y2) / 2 / 32, (x2 - x1) / 64, (y2 - y1) / 32, 2);
        res_free(&r);
        ayolo_labels_free(L);
    }
    {   // (e) the classes 0..79 are exact floats: 80 boxes of 4 x 4 on a 320 x 320 image
        ob_t o[80];
        ayolo_labels *L;
        int k, bad = 0;
        for (k = 0; k < 80; ++k) {
            o[k].cls = k;
            o[k].b[0] = 4.0 * (k % 20);
            o[k].b[1] = 4.0 * (k / 20) * 5;
            o[k].b[2] = o[k].b[0] + 4;
            o[k].b[3] = o[k].b[1] + 4;
            o[k].polys = 0;
        }
        L = rows_table(80, 320, 320, o, 80);
        ts_source(&s, &t, L, 1);
        c = cs_default(320, 320);
        c.max = 80;
        run(L, &s, &c, &r);
        CHECK(r.rc == 0, "15e: %s", r.err);
        for (k = 0; k < 80; ++k)
            if (r.rows[5 * k + 4] != (float)k) ++bad;
        CHECK(bad == 0, "15e: %d classes are not the exact floats 0..79", bad);
        chk_stats("15e", &r, 80, 0, 0, 0, 80, 0);
        res_free(&r);
        ayolo_labels_free(L);
    }
    {   // (f) an image with no objects: all zeros
        ayolo_labels *L = rows_table(80, 320, 320, 0, 0);
        ts_source(&s, &t, L, 1);
        c = cs_default(320, 320);
        run(L, &s, &c, &r);
        CHECK(r.rc == 0, "15f: %s", r.err);
        chk_rows_zero("15f", &r, 0);
        chk_stats("15f", &r, 0, 0, 0, 0, 0, 0);
        res_free(&r);
        ayolo_labels_free(L);
    }
}

// ---------------------------------------------------------------- 16 clip
static void st_clip(void)
{
    ts_t t;
    ayolo_source s;
    cs_t c;
    res_t r;
    static const ob_t o[] = {{0, {0, 100, 200, 300}, "0,100,200,100,0,300"}};
    ayolo_labels *L = mk1(1, 1, 640, 480, o, 1);
    int plane;
    cur = "clip";
    ts_source(&s, &t, L, 1);
    // letterbox 640x480 into 320 (tile 320x240, pad (0,40), r = .5), translate .1, u7 = 0, u8 = .5: t = ((.5 - .1)*320, (.5 - .1 + .1)*320) = (128, 160),
    // c = (160,160): q = p + (-32, 0). Box (0,100,200,300) -> canvas (0,90,100,190) -> (-32,90,68,190); triangle (0,100),(200,100),(0,300) ->
    // (-32,90),(68,90),(-32,190), clipped by x >= 0 to (0,90),(68,90),(0,158) (the hypotenuse x + y = 158 at x = 0)
    for (plane = 1; plane >= 0; --plane) {
        c = cs_default(320, 320);
        c.P.translate = 0.1f;
        c.u[7] = 0;
        c.u[8] = 0.5;
        c.plane = plane;
        run(L, &s, &c, &r);
        CHECK(r.rc == 0, "16 plane %d: %s", plane, r.err);
        if (plane) chk_row("16 plane", &r, 0, 0.10625, 0.3875, 0.2125, 0.2125, 0);      // box (0,90,68,158): the polygon's
        else chk_row("16 no plane", &r, 0, 0.10625, 0.4375, 0.2125, 0.3125, 0);         // box (0,90,68,190): the annotation's, clipped
        chk_stats(plane ? "16 plane" : "16 no plane", &r, 1, 0, 0, 0, 1, 0);
        res_free(&r);
    }
    // an object entirely outside: translate .5, u7 = 0: t.x = 0, q = p + (-160, 0); box (0,100,100,164) -> canvas (0,90,50,122) -> x in [-160,-110]; Rv = [0,160]
    {
        static const ob_t o2[] = {{0, {0, 100, 100, 164}, "0,100,100,100,100,164,0,164"}};
        ayolo_labels *L2 = mk1(1, 1, 640, 480, o2, 1);
        ts_source(&s, &t, L2, 1);
        for (plane = 0; plane < 2; ++plane) {
            c = cs_default(320, 320);
            c.P.translate = 0.5f;
            c.u[7] = 0;
            c.u[8] = 0.5;
            c.plane = plane;
            run(L2, &s, &c, &r);
            CHECK(r.rc == 0, "16 outside: %s", r.err);
            chk_stats(plane ? "16 outside plane" : "16 outside box", &r, 1, 1, 0, 0, 0, 0);
            chk_rows_zero("16 outside", &r, 0);
            res_free(&r);
        }
        ayolo_labels_free(L2);
    }
    ayolo_labels_free(L);
    // THE CANVAS RIM: the mosaic of 11 a with scale .5, translate .5, u6 = 0, u7 = .75, u8 = .5: s = .5, t = (240, 160), c = (320,320): q = .5 p + (80, 0).
    // An object of position 0 at (0,0,160,100): canvas (-80,-40,80,60), box1 = (0,0,80,60); q = (40,-20,120,30); Rv = [80,320] x [0,320] (the canvas
    // maps to [80,400] x [0,320]), so the box is (80,0,120,30): row (100/320, 15/320, 40/320, 30/320); an Rv of [0,W] alone would give (40,0,120,30)
    {
        static const ob_t p0[] = {{3, {0, 0, 160, 100}, "0,0,160,0,160,100,0,100"}};
        im_t im[4];
        ayolo_labels *L4;
        int flip;
        im[0].w = 320; im[0].h = 240; im[0].n = 1; im[0].o = p0;
        im[1] = T4_empty[1]; im[2] = T4_empty[2]; im[3] = T4_empty[3];
        L4 = mkn(1, 6, im, 4);
        ts_source(&s, &t, L4, 4);
        for (flip = 0; flip < 2; ++flip) {
            for (plane = 0; plane < 2; ++plane) {
                c = mosaic_case(0.25, 0.125);
                c.P.scale = 0.5f;
                c.P.translate = 0.5f;
                c.P.flip_lr = flip ? 1.0f : 0.0f;
                c.u[6] = 0;
                c.u[7] = 0.75;
                c.u[8] = 0.5;
                c.u[9] = 0;
                c.plane = plane;
                run(L4, &s, &c, &r);
                CHECK(r.rc == 0, "16 rim: %s", r.err);
                chk_row("16 rim", &r, 0, flip ? 1 - 0.3125 : 0.3125, 0.046875, 0.125, 0.09375, 3);
                chk_stats("16 rim", &r, 1, 0, 0, 0, 1, 1);
                if (!flip) {
                    chk_border("16 rim", &r, 79, 0);
                    CHECK(fabs(PX(&r, 80, 0, 2) - 1 / 16.0) <= 1e-7, "16 rim: pixel (80,0) is not tile 0");
                } else {
                    chk_border("16 rim flip", &r, 240, 0);
                    CHECK(fabs(PX(&r, 239, 0, 2) - 1 / 16.0) <= 1e-7, "16 rim flip: pixel (239,0) is not tile 0");
                }
                res_free(&r);
            }
        }
        ayolo_labels_free(L4);
    }
}

// ---------------------------------------------------------------- 17 candidates
// a 320x320 image into 320 (rows are original coordinates), one object per case; returns 1 when the object became a row
static int cand_case(const char *what, double x1, double y1, double x2, double y2, float scale, float translate, double u6, double u7, double u8, float thr, res_t *r)
{
    ob_t o;
    ayolo_labels *L;
    ts_t t;
    ayolo_source s;
    cs_t c = cs_default(320, 320);
    int kept;
    o.cls = 0;
    o.b[0] = x1; o.b[1] = y1; o.b[2] = x2; o.b[3] = y2;
    o.polys = 0;
    L = mk1(0, 1, 320, 320, &o, 1);
    ts_source(&s, &t, L, 1);
    c.P.scale = scale;
    c.P.translate = translate;
    c.P.area_thr = thr;
    c.u[6] = u6;
    c.u[7] = u7;
    c.u[8] = u8;
    run(L, &s, &c, r);
    CHECK(r->rc == 0, "17 %s: %s", what, r->err);
    kept = r->rc == 0 && r->st.kept == 1;
    if (r->rc == 0) CHECK(r->st.kept + r->st.filtered + r->st.outside + r->st.cut == 1, "17 %s: stats do not add up", what);
    ayolo_labels_free(L);
    return kept;
}

static void cand_expect(const char *what, int want_kept, double x1, double y1, double x2, double y2, float thr)
{
    res_t r;
    int kept = cand_case(what, x1, y1, x2, y2, 0, 0, 0.5, 0.5, 0.5, thr, &r);
    CHECK(kept == want_kept, "17 %s: kept %d, want %d (stats outside %d filtered %d)", what, kept, want_kept, r.st.outside, r.st.filtered);
    if (!want_kept) CHECK(r.st.filtered == 1 && r.st.outside == 0, "17 %s: not counted as filtered (filtered %d outside %d)", what, r.st.filtered, r.st.outside);
    res_free(&r);
}

static void st_candidates(void)
{
    res_t r;
    int kept;
    cur = "candidates";
    // width and height: strictly more than 2 output pixels
    cand_expect("width 2", 0, 10, 10, 12, 50, 0.75f);
    cand_expect("width 2.25", 1, 10, 10, 12.25, 50, 0.75f);
    cand_expect("height 2", 0, 10, 10, 50, 12, 0.75f);
    cand_expect("height 2.25", 1, 10, 10, 50, 12.25, 0.75f);
    // aspect: w < 100 h strictly
    cand_expect("aspect w = 100 h", 0, 10, 10, 310, 13, 0.75f);
    cand_expect("aspect w < 100 h", 1, 10, 10, 309.75, 13, 0.75f);
    cand_expect("aspect w > 100 h", 0, 10, 10, 310.25, 13, 0.75f);
    cand_expect("aspect h = 100 w", 0, 10, 10, 13, 310, 0.75f);
    cand_expect("aspect h < 100 w", 1, 10, 10, 13, 309.75, 0.75f);
    cand_expect("aspect h > 100 w", 0, 10, 10, 13, 310.25, 0.75f);
    // area: translate .25, u7 = 0, u8 = .5 (t = (80,160): shift -80), box (0,100,320,164) -> (-80,100,240,164) -> clip (0,100,240,164): 15360 / 20480 = .75
    kept = cand_case("area .75 vs .75", 0, 100, 320, 164, 0, 0.25f, 0.5, 0, 0.5, 0.75f, &r);
    CHECK(!kept && r.st.filtered == 1 && r.st.outside == 0, "17 area ratio .75 with area_thr .75 (strict): kept %d filtered %d", kept, r.st.filtered);
    res_free(&r);
    kept = cand_case("area .75 vs .7", 0, 100, 320, 164, 0, 0.25f, 0.5, 0, 0.5, 0.7f, &r);
    CHECK(kept == 1, "17 area ratio .75 with area_thr .7: kept %d", kept);
    if (kept) chk_row("17 area .7", &r, 0, 120.0 / 320, 132.0 / 320, 240.0 / 320, 64.0 / 320, 0);
    res_free(&r);
    kept = cand_case("area .75 vs .8", 0, 100, 320, 164, 0, 0.25f, 0.5, 0, 0.5, 0.8f, &r);
    CHECK(!kept && r.st.filtered == 1, "17 area ratio .75 with area_thr .8: kept %d filtered %d", kept, r.st.filtered);
    res_free(&r);
    // s^2: scale .5, u6 = 0 (s = .5), box (0,100,64,164) -> (80,130,112,162): ratio 32*32 / (64*64 * .25) = 1
    kept = cand_case("s2 .75", 0, 100, 64, 164, 0.5f, 0, 0, 0.5, 0.5, 0.75f, &r);
    CHECK(kept == 1, "17 s^2 at area_thr .75: kept %d (without s^2 the ratio would be .25)", kept);
    if (kept) chk_row("17 s2", &r, 0, 96.0 / 320, 146.0 / 320, 32.0 / 320, 32.0 / 320, 0);
    res_free(&r);
    kept = cand_case("s2 .9375", 0, 100, 64, 164, 0.5f, 0, 0, 0.5, 0.5, 0.9375f, &r);
    CHECK(kept == 1, "17 s^2 at area_thr .9375: kept %d", kept);
    res_free(&r);
    kept = cand_case("s2 1", 0, 100, 64, 164, 0.5f, 0, 0, 0.5, 0.5, 1.0f, &r);
    CHECK(!kept && r.st.filtered == 1, "17 s^2 at area_thr 1 (strict): kept %d filtered %d", kept, r.st.filtered);
    res_free(&r);
    // the canvas-clipped a1: the mosaic of 11 a with scale .5, u6 = 0, translate 0, object of position 0 (0,0,160,100): box1 (0,0,80,60), box (0,0,40,30)
    {
        static const ob_t p0[] = {{0, {0, 0, 160, 100}, 0}};
        im_t im[4];
        ayolo_labels *L4;
        ts_t t;
        ayolo_source s;
        float thr[2] = {0.9375f, 1.0f};
        int i;
        im[0].w = 320; im[0].h = 240; im[0].n = 1; im[0].o = p0;
        im[1] = T4_empty[1]; im[2] = T4_empty[2]; im[3] = T4_empty[3];
        L4 = mkn(0, 1, im, 4);
        ts_source(&s, &t, L4, 4);
        for (i = 0; i < 2; ++i) {
            cs_t c = mosaic_case(0.25, 0.125);
            c.P.scale = 0.5f;
            c.u[6] = 0;
            c.P.area_thr = thr[i];
            run(L4, &s, &c, &r);
            CHECK(r.rc == 0, "17 a1: %s", r.err);
            if (i == 0) {
                CHECK(r.st.kept == 1 && r.st.filtered == 0, "17 canvas-clipped a1 at area_thr .9375: kept %d filtered %d (an unclipped a1 would drop it)", r.st.kept, r.st.filtered);
                chk_row("17 a1", &r, 0, 20.0 / 320, 15.0 / 320, 40.0 / 320, 30.0 / 320, 0);
            } else CHECK(r.st.kept == 0 && r.st.filtered == 1, "17 canvas-clipped a1 at area_thr 1 (strict): kept %d filtered %d", r.st.kept, r.st.filtered);
            res_free(&r);
        }
        ayolo_labels_free(L4);
    }
}

// ---------------------------------------------------------------- 18 cut
static void st_cut(void)
{
    // a 320x320 image into 320, five objects of classes 0..4 in file order, each with a polygon; the second is 2 pixels wide
    static const ob_t o[5] = {
        {0, {10, 10, 50, 50}, "10,10,50,10,50,50,10,50"},
        {1, {100, 10, 102, 60}, "100,10,102,10,102,60,100,60"},
        {2, {100, 100, 150, 150}, "100,100,150,100,150,150,100,150"},
        {3, {200, 100, 250, 160}, "200,100,250,100,250,160,200,160"},
        {4, {60, 200, 120, 260}, "60,200,120,200,120,260,60,260"},
    };
    ayolo_labels *L = mk1(1, 5, 320, 320, o, 5);
    ts_t t;
    ayolo_source s;
    cs_t c;
    res_t r;
    int plane, k, seen[8];
    cur = "cut";
    ts_source(&s, &t, L, 1);
    for (plane = 0; plane < 2; ++plane) {
        c = cs_default(320, 320);
        c.max = 3;
        c.plane = plane;
        run(L, &s, &c, &r);
        CHECK(r.rc == 0, "18: %s", r.err);
        chk_row("18 row 0", &r, 0, 30.0 / 320, 30.0 / 320, 40.0 / 320, 40.0 / 320, 0);
        chk_row("18 row 1", &r, 1, 125.0 / 320, 125.0 / 320, 50.0 / 320, 50.0 / 320, 2);
        chk_row("18 row 2", &r, 2, 225.0 / 320, 130.0 / 320, 50.0 / 320, 60.0 / 320, 3);
        chk_stats("18", &r, 5, 0, 1, 1, 3, 0);
        if (plane) {
            size_t i;
            memset(seen, 0, sizeof seen);
            for (i = 0; i < 80 * 80; ++i) {
                int v = (int)r.plane[i];
                if (v >= 0 && v < 8 && (float)v == r.plane[i]) ++seen[v];
                else seen[7] += 1000;
            }
            CHECK(seen[1] > 0 && seen[2] > 0 && seen[3] > 0 && seen[4] == 0 && seen[5] == 0 && seen[6] == 0 && seen[7] == 0,
                  "18 plane: values 1..3 must appear and nothing above (counts %d %d %d %d %d %d, odd %d)", seen[1], seen[2], seen[3], seen[4], seen[5], seen[6], seen[7]);
        }
        res_free(&r);
    }
    // max 0: no row, cut = the survivors (4), kept 0
    c = cs_default(320, 320);
    c.max = 0;
    run(L, &s, &c, &r);
    CHECK(r.rc == 0, "18 max 0: %s", r.err);
    chk_stats("18 max 0", &r, 5, 0, 1, 4, 0, 0);
    res_free(&r);
    ayolo_labels_free(L);
    {   // another file order: rows follow the file, not the size
        static const ob_t o2[5] = {
            {3, {200, 100, 250, 160}, "200,100,250,100,250,160,200,160"},
            {1, {100, 10, 102, 60}, "100,10,102,10,102,60,100,60"},
            {4, {60, 200, 120, 260}, "60,200,120,200,120,260,60,260"},
            {0, {10, 10, 50, 50}, "10,10,50,10,50,50,10,50"},
            {2, {100, 100, 150, 150}, "100,100,150,100,150,150,100,150"},
        };
        ayolo_labels *L2 = mk1(1, 5, 320, 320, o2, 5);
        ts_source(&s, &t, L2, 1);
        c = cs_default(320, 320);
        c.max = 3;
        run(L2, &s, &c, &r);
        chk_row("18 reordered row 0", &r, 0, 225.0 / 320, 130.0 / 320, 50.0 / 320, 60.0 / 320, 3);
        chk_row("18 reordered row 1", &r, 1, 90.0 / 320, 230.0 / 320, 60.0 / 320, 60.0 / 320, 4);
        chk_row("18 reordered row 2", &r, 2, 30.0 / 320, 30.0 / 320, 40.0 / 320, 40.0 / 320, 0);
        chk_stats("18 reordered", &r, 5, 0, 1, 1, 3, 0);
        res_free(&r);
        ayolo_labels_free(L2);
    }
    (void)k;
}

// ---------------------------------------------------------------- 19 plane
static void st_plane(void)
{
    // net 32x32, plane 8x8; image 160x120: tile 32x24 (nh = (120*32 + 159)/160 = 24), pad (0,4), r = .2
    static const ob_t tri_rect[2] = {
        {0, {0, 0, 160, 120}, "0,0,160,0,0,120"},                        // canvas (0,4),(32,4),(0,28): plane (0,1),(8,1),(0,7)
        {1, {80, 0, 160, 120}, "80,0,160,0,160,120,80,120"},             // canvas (16,4)..(32,28): plane (4,1),(8,1),(8,7),(4,7)
    };
    static const ob_t rect_tri[2] = {
        {1, {80, 0, 160, 120}, "80,0,160,0,160,120,80,120"},
        {0, {0, 0, 160, 120}, "0,0,160,0,0,120"},
    };
    static const ob_t empty_tri[2] = {
        {0, {0, 0, 160, 120}, 0},
        {1, {0, 0, 160, 120}, "0,0,160,0,0,120"},
    };
    ts_t t;
    ayolo_source s;
    cs_t c;
    res_t r;
    char txt[128];
    ayolo_labels *L;
    cur = "plane";
    L = mk1(1, 2, 160, 120, tri_rect, 2);
    ts_source(&s, &t, L, 1);
    c = cs_default(32, 32);
    c.plane = 1;
    run(L, &s, &c, &r);
    CHECK(r.rc == 0, "19: %s", r.err);
    chk_row("19 row 0", &r, 0, 0.5, 0.5, 1, 0.75, 0);
    chk_row("19 row 1", &r, 1, 0.75, 0.5, 0.5, 0.75, 1);
    plane_text(&r, txt, sizeof txt);
    CHECK(strcmp(txt, "00000000/11112222/11112222/11112222/11102222/11002222/10002222/00000000") == 0, "19 plane: %s", txt);
    chk_written("19", &r);
    res_free(&r);
    // flipped: flip_lr 1, u9 = 0: the first plane mirrored, rows x .5 and .25
    c.P.flip_lr = 1.0f;
    c.u[9] = 0;
    run(L, &s, &c, &r);
    chk_row("19 flip row 0", &r, 0, 0.5, 0.5, 1, 0.75, 0);
    chk_row("19 flip row 1", &r, 1, 0.25, 0.5, 0.5, 0.75, 1);
    plane_text(&r, txt, sizeof txt);
    CHECK(strcmp(txt, "00000000/22221111/22221111/22221111/22220111/22220011/22220001/00000000") == 0, "19 flipped plane: %s", txt);
    res_free(&r);
    ayolo_labels_free(L);
    // the rectangle first (row 0), the triangle second (row 1): the later row wins
    L = mk1(1, 2, 160, 120, rect_tri, 2);
    ts_source(&s, &t, L, 1);
    c = cs_default(32, 32);
    c.plane = 1;
    run(L, &s, &c, &r);
    plane_text(&r, txt, sizeof txt);
    CHECK(strcmp(txt, "00000000/22222221/22222211/22222111/22201111/22001111/20001111/00000000") == 0, "19 reversed plane: %s", txt);
    res_free(&r);
    ayolo_labels_free(L);
    // an object with npoly 0 as row 0 and the triangle as row 1: the plane holds only the value 2
    L = mk1(1, 2, 160, 120, empty_tri, 2);
    ts_source(&s, &t, L, 1);
    run(L, &s, &c, &r);
    CHECK(r.rc == 0, "19 empty: %s", r.err);
    chk_row("19 empty row 0", &r, 0, 0.5, 0.5, 1, 0.75, 0);
    chk_row("19 empty row 1", &r, 1, 0.5, 0.5, 1, 0.75, 1);
    plane_text(&r, txt, sizeof txt);
    CHECK(strcmp(txt, "00000000/22222220/22222200/22222000/22200000/22000000/20000000/00000000") == 0, "19 empty-object plane (only the value 2): %s", txt);
    res_free(&r);
    ayolo_labels_free(L);
    {   // a polygon (4,4),(7,4),(4,7) on a 32x32 identity letterbox (w2 = 3: kept) covers no plane pixel: its row exists, the value 1 never
        // appears and the next object keeps the value 2
        static const ob_t small[2] = {
            {0, {4, 4, 7, 7}, "4,4,7,4,4,7"},
            {1, {16, 16, 28, 28}, "16,16,28,16,28,28,16,28"},
        };
        L = mk1(1, 2, 32, 32, small, 2);
        ts_source(&s, &t, L, 1);
        run(L, &s, &c, &r);
        CHECK(r.rc == 0, "19 small: %s", r.err);
        chk_row("19 small row 0", &r, 0, 5.5 / 32, 5.5 / 32, 3.0 / 32, 3.0 / 32, 0);
        chk_row("19 small row 1", &r, 1, 22.0 / 32, 22.0 / 32, 12.0 / 32, 12.0 / 32, 1);
        plane_text(&r, txt, sizeof txt);
        CHECK(strcmp(txt, "00000000/00000000/00000000/00000000/00002220/00002220/00002220/00000000") == 0, "19 small plane: %s", txt);
        res_free(&r);
        ayolo_labels_free(L);
    }
    {   // no plane: the plane is not written, the rows come from the annotation boxes (here the same boxes)
        L = mk1(1, 2, 160, 120, tri_rect, 2);
        ts_source(&s, &t, L, 1);
        c = cs_default(32, 32);
        c.plane = 0;
        run(L, &s, &c, &r);
        CHECK(r.rc == 0 && r.plane == 0, "19 no plane: rc %d", r.rc);
        chk_row("19 no plane row 0", &r, 0, 0.5, 0.5, 1, 0.75, 0);
        chk_row("19 no plane row 1", &r, 1, 0.75, 0.5, 0.5, 0.75, 1);
        res_free(&r);
        ayolo_labels_free(L);
    }
}

// ---------------------------------------------------------------- 20 oracle
// An independent re-implementation of the whole sampler in double precision, with another structure: 3x3 matrices composed and
// inverted by cofactors, the canvas materialised as a grid of tile ids read by floor(p), the tile found by that grid, bilinear
// sampling as one 2D formula, HSV in the chroma form, polygons clipped by its own code, the plane built by mask_plane_build on
// ITS polygons. A case in which a decision lies inside rounding is redrawn (D31).
typedef struct {
    double m[9];
} m3;

static m3 m3_mul(m3 a, m3 b)
{
    m3 r;
    int i, j, k;
    for (i = 0; i < 3; ++i)
        for (j = 0; j < 3; ++j) {
            double s = 0;
            for (k = 0; k < 3; ++k) s += a.m[3 * i + k] * b.m[3 * k + j];
            r.m[3 * i + j] = s;
        }
    return r;
}

// the inverse by cofactors: adj(A)/det(A)
static m3 m3_inv(m3 a)
{
    const double *m = a.m;
    double c00 = m[4] * m[8] - m[5] * m[7], c01 = m[5] * m[6] - m[3] * m[8], c02 = m[3] * m[7] - m[4] * m[6];
    double c10 = m[2] * m[7] - m[1] * m[8], c11 = m[0] * m[8] - m[2] * m[6], c12 = m[1] * m[6] - m[0] * m[7];
    double c20 = m[1] * m[5] - m[2] * m[4], c21 = m[2] * m[3] - m[0] * m[5], c22 = m[0] * m[4] - m[1] * m[3];
    double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    m3 r;
    r.m[0] = c00 / det; r.m[1] = c10 / det; r.m[2] = c20 / det;
    r.m[3] = c01 / det; r.m[4] = c11 / det; r.m[5] = c21 / det;
    r.m[6] = c02 / det; r.m[7] = c12 / det; r.m[8] = c22 / det;
    return r;
}

static void m3_apply(m3 a, double x, double y, double *ox, double *oy)
{
    *ox = a.m[0] * x + a.m[1] * y + a.m[2];
    *oy = a.m[3] * x + a.m[4] * y + a.m[5];
}

static m3 m3_make(double a, double b, double c, double d, double e, double f)
{
    m3 r;
    r.m[0] = a; r.m[1] = b; r.m[2] = c;
    r.m[3] = d; r.m[4] = e; r.m[5] = f;
    r.m[6] = 0; r.m[7] = 0; r.m[8] = 1;
    return r;
}

typedef struct {
    int cls;
    double b[4];
    int np, k[3];
    double xy[3][16];
} go_t;

typedef struct {
    int w, h, n;
    go_t o[8];
} gi_t;

typedef struct {
    int ni, nc;
    gi_t im[4];
} gt_t;

typedef struct {
    uint64_t st;
} rg_t;

static double rg_real(rg_t *g, double lo, double hi)
{
    return lo + (hi - lo) * t_u01(&g->st);
}

static int rg_int(rg_t *g, int lo, int hi)
{
    int v = lo + (int)floor(t_u01(&g->st) * (hi - lo + 1));
    return v > hi ? hi : v;
}

static double dmin(double a, double b) { return a < b ? a : b; }
static double dmax(double a, double b) { return a > b ? a : b; }

static void gen_table(rg_t *g, gt_t *T, int segm)
{
    int i, j, q, v;
    memset(T, 0, sizeof *T);
    T->ni = rg_int(g, 1, 4);
    T->nc = 80;
    for (i = 0; i < T->ni; ++i) {
        gi_t *im = &T->im[i];
        int small = rg_int(g, 0, 3) == 0;
        im->w = small ? rg_int(g, 1, 40) : rg_int(g, 1, 700);
        im->h = small ? rg_int(g, 1, 40) : rg_int(g, 1, 500);
        im->n = rg_int(g, 0, 8);
        for (j = 0; j < im->n; ++j) {
            go_t *o = &im->o[j];
            int mode = rg_int(g, 0, 5), ax;
            double dim[2];
            dim[0] = im->w;
            dim[1] = im->h;
            o->cls = rg_int(g, 0, T->nc - 1);
            for (ax = 0; ax < 2; ++ax) {
                double a = rg_real(g, 0, dim[ax]), b = rg_real(g, 0, dim[ax]), lo = dmin(a, b), hi = dmax(a, b);
                if (mode == 1 || mode == 2) lo = 0;            // touches the low border
                if (mode == 2 || mode == 3) hi = dim[ax];      // touches the high border
                if (mode == 4) hi = lo + 1;                    // one pixel
                if (hi > dim[ax]) {
                    hi = dim[ax];
                    lo = dim[ax] - 1 > 0 ? dim[ax] - 1 : 0;
                }
                if (!(hi > lo)) {
                    lo = 0;
                    hi = dim[ax] < 1 ? dim[ax] : 1;
                    if (!(hi > lo)) hi = lo + 1;
                }
                o->b[ax] = lo;
                o->b[2 + ax] = hi;
            }
            o->np = segm ? rg_int(g, 0, 3) : 0;
            for (q = 0; q < o->np; ++q) {
                int k = rg_int(g, 3, 8);
                o->k[q] = k;
                for (v = 0; v < k; ++v) {
                    o->xy[q][2 * v] = rg_real(g, -0.3 * im->w, 1.3 * im->w);
                    o->xy[q][2 * v + 1] = rg_real(g, -0.3 * im->h, 1.3 * im->h);
                }
                if (rg_int(g, 0, 3) == 0) {   // a part that follows the box
                    o->k[q] = 4;
                    o->xy[q][0] = o->b[0]; o->xy[q][1] = o->b[1];
                    o->xy[q][2] = o->b[2]; o->xy[q][3] = o->b[1];
                    o->xy[q][4] = o->b[2]; o->xy[q][5] = o->b[3];
                    o->xy[q][6] = o->b[0]; o->xy[q][7] = o->b[3];
                }
            }
        }
    }
}

static ayolo_labels *table_from(const gt_t *T, int segm)
{
    tb_t b;
    int i, j, q, v;
    char name[32];
    tb_init(&b, segm, T->nc);
    for (i = 0; i < T->ni; ++i) {
        snprintf(name, sizeof name, "i%d.jpg", i);
        tb_image(&b, name, T->im[i].w, T->im[i].h, T->im[i].n);
        for (j = 0; j < T->im[i].n; ++j) {
            const go_t *o = &T->im[i].o[j];
            char poly[3 * 16 * 32];
            size_t n = 0;
            poly[0] = 0;
            for (q = 0; q < o->np; ++q) {
                if (q) poly[n++] = ';';
                for (v = 0; v < 2 * o->k[q]; ++v) n += (size_t)snprintf(poly + n, sizeof poly - n, "%s%.17g", v ? "," : "", o->xy[q][v]);
            }
            tb_obj(&b, o->cls, o->b[0], o->b[1], o->b[2], o->b[3], segm && o->np ? poly : 0);
        }
    }
    return tb_done(&b);
}

// one Sutherland-Hodgman pass of the polygon `in` (n points) against axis >= bound (ge) or axis <= bound; returns the new count
static int sh_pass(const double *in, int n, int axis, double bound, int ge, double *out)
{
    int i, m = 0;
    for (i = 0; i < n; ++i) {
        const double *a = in + 2 * ((i + n - 1) % n), *b = in + 2 * i;
        int ina = ge ? a[axis] >= bound : a[axis] <= bound, inb = ge ? b[axis] >= bound : b[axis] <= bound;
        double hit[2];
        if (ina != inb) {
            double tt = (bound - a[axis]) / (b[axis] - a[axis]);
            hit[0] = a[0] + tt * (b[0] - a[0]);
            hit[1] = a[1] + tt * (b[1] - a[1]);
            hit[axis] = bound;
        }
        if (inb) {
            if (!ina) {
                out[2 * m] = hit[0];
                out[2 * m + 1] = hit[1];
                ++m;
            }
            out[2 * m] = b[0];
            out[2 * m + 1] = b[1];
            ++m;
        } else if (ina) {
            out[2 * m] = hit[0];
            out[2 * m + 1] = hit[1];
            ++m;
        }
    }
    return m;
}

// clip against [x1,x2] x [y1,y2]: left, right, top, bottom
static int sh_clip(const double *in, int n, double x1, double y1, double x2, double y2, double *out)
{
    double a[2 * 256], b[2 * 256];
    int m;
    m = sh_pass(in, n, 0, x1, 1, a);
    if (m) m = sh_pass(a, m, 0, x2, 0, b);
    if (m) m = sh_pass(b, m, 1, y1, 1, a);
    if (m) m = sh_pass(a, m, 1, y2, 0, out);
    return m;
}

// HSV in the chroma form (the library uses the sector form)
static void hsv_oracle(const double in[3], double gh, double gs, double gv, double out[3], int *near_wrap)
{
    double mx = dmax(in[0], dmax(in[1], in[2])), mn = dmin(in[0], dmin(in[1], in[2])), d = mx - mn;
    double h = 0, s = mx > 0 ? d / mx : 0, v = mx, c, hp, x, m, r = 0, g = 0, b = 0;
    int sec;
    if (d > 0) {
        if (mx == in[0]) h = (in[1] - in[2]) / d;
        else if (mx == in[1]) h = (in[2] - in[0]) / d + 2;
        else h = (in[0] - in[1]) / d + 4;
        if (h < 0) h += 6;
        h /= 6;
        if (h < 1e-5 || h > 1 - 1e-5) *near_wrap = 1;
    }
    h = h * gh;
    h -= floor(h);
    s = dmin(s * gs, 1);
    v = dmin(v * gv, 1);
    c = v * s;
    hp = h * 6;
    sec = (int)floor(hp);
    if (sec > 5) sec = 5;
    x = c * (1 - fabs(fmod(hp, 2) - 1));
    m = v - c;
    switch (sec) {
    case 0: r = c; g = x; b = 0; break;
    case 1: r = x; g = c; b = 0; break;
    case 2: r = 0; g = c; b = x; break;
    case 3: r = 0; g = x; b = c; break;
    case 4: r = x; g = 0; b = c; break;
    default: r = c; g = 0; b = x; break;
    }
    out[0] = r + m;
    out[1] = g + m;
    out[2] = b + m;
}

typedef struct {
    int mosaic, flip, plane_on, cut, outside, filtered, rim, small_src, hsv_on;
    int undecided;
} flags_t;

typedef struct {
    double *pix;          // 3*W*H
    float rows[5 * 24];
    float *plane;         // Hp*Wp
    ayolo_stats st;
    flags_t fl;
} orc_t;

typedef struct {
    int has;                  // survivors only
    int cls;
    double box[4];
    int np;                   // clipped parts
    double *xy[3];
    int k[3];
} surv_t;

static void orc_free(orc_t *o)
{
    free(o->pix);
    free(o->plane);
    memset(o, 0, sizeof *o);
}

static void oracle(const gt_t *T, int p0, int W, int H, const ayolo_params *P, const double *u, int max, int plane_on, orc_t *O)
{
    int mosaic = u[0] < (double)P->mosaic, nset = T->ni, pos[4], nt = mosaic ? 4 : 1, k, S = W, Cw, Ch;
    long nw[4], nh[4], padx[4], pady[4];
    int *grid;
    double scale = P->scale, tr = P->translate, s, tx, ty, cx, cy, thr = P->area_thr;
    m3 A, F, FA, FAinv, Mk[4], Mkinv[4], G[4];
    int flip = u[9] < (double)P->flip_lr, i, j, hsv_on = P->hsv_h > 0 || P->hsv_s > 0 || P->hsv_v > 0;
    double gh = 1 + (2 * u[10] - 1) * (double)P->hsv_h, gs = 1 + (2 * u[11] - 1) * (double)P->hsv_s, gv = 1 + (2 * u[12] - 1) * (double)P->hsv_v;
    double bx[10], by[10];
    int nb = 0;
    surv_t sv[32];
    int nsurv = 0, nobj = 0;
    double Rx1, Ry1, Rx2, Ry2;
    memset(O, 0, sizeof *O);
    O->fl.mosaic = mosaic;
    O->fl.flip = flip;
    O->fl.plane_on = plane_on;
    O->fl.hsv_on = hsv_on;
    pos[0] = p0;
    for (k = 1; k < 4; ++k) {
        pos[k] = (int)floor(u[k] * nset);
        if (pos[k] > nset - 1) pos[k] = nset - 1;
    }
    if (mosaic) {
        long xc, yc;
        int a = (int)floor(u[4] * S), b = (int)floor(u[5] * S);
        if (a > S - 1) a = S - 1;
        if (b > S - 1) b = S - 1;
        xc = S / 2 + a;
        yc = S / 2 + b;
        Cw = Ch = 2 * S;
        for (k = 0; k < 4; ++k) {
            long w = T->im[pos[k]].w, h = T->im[pos[k]].h, m = w > h ? w : h;
            nw[k] = (w * S + m - 1) / m;
            nh[k] = (h * S + m - 1) / m;
        }
        padx[0] = xc - nw[0]; pady[0] = yc - nh[0];
        padx[1] = xc;         pady[1] = yc - nh[1];
        padx[2] = xc - nw[2]; pady[2] = yc;
        padx[3] = xc;         pady[3] = yc;
    } else {
        long w = T->im[p0].w, h = T->im[p0].h;
        Cw = W;
        Ch = H;
        if ((long)W * h <= (long)H * w) {
            nw[0] = W;
            nh[0] = (h * W + w - 1) / w;
        } else {
            nh[0] = H;
            nw[0] = (w * H + h - 1) / h;
        }
        padx[0] = (W - nw[0]) / 2;
        pady[0] = (H - nh[0]) / 2;
    }
    s = 1 - scale + 2 * scale * u[6];
    tx = (0.5 - tr + 2 * tr * u[7]) * W;
    ty = (0.5 - tr + 2 * tr * u[8]) * H;
    cx = Cw / 2.0;
    cy = Ch / 2.0;
    A = m3_mul(m3_make(1, 0, tx, 0, 1, ty), m3_mul(m3_make(s, 0, 0, 0, s, 0), m3_make(1, 0, -cx, 0, 1, -cy)));
    F = flip ? m3_make(-1, 0, W, 0, 1, 0) : m3_make(1, 0, 0, 0, 1, 0);
    FA = m3_mul(F, A);
    FAinv = m3_inv(FA);
    for (k = 0; k < nt; ++k) {
        int w = T->im[pos[k]].w, h = T->im[pos[k]].h;
        Mk[k] = m3_make((double)nw[k] / w, 0, (double)padx[k], 0, (double)nh[k] / h, (double)pady[k]);
        Mkinv[k] = m3_inv(Mk[k]);
        G[k] = m3_mul(FA, Mk[k]);
        if (T->im[pos[k]].w < nw[k] || T->im[pos[k]].h < nh[k]) O->fl.small_src = 1;
        bx[nb] = (double)padx[k]; by[nb++] = (double)pady[k];
        bx[nb] = (double)(padx[k] + nw[k]); by[nb++] = (double)(pady[k] + nh[k]);
    }
    bx[nb] = 0; by[nb++] = 0;
    bx[nb] = Cw; by[nb++] = Ch;
    // the canvas as a grid of tile ids
    grid = malloc((size_t)Cw * Ch * sizeof(int));
    for (i = 0; i < Cw * Ch; ++i) grid[i] = -1;
    for (k = 0; k < nt; ++k) {
        long a, b;
        for (b = pady[k]; b < pady[k] + nh[k]; ++b)
            for (a = padx[k]; a < padx[k] + nw[k]; ++a)
                if (a >= 0 && a < Cw && b >= 0 && b < Ch) grid[b * Cw + a] = k;
    }
    O->pix = malloc((size_t)3 * W * H * sizeof(double));
    for (j = 0; j < H; ++j) {
        for (i = 0; i < W; ++i) {
            double px, py, v[3], o_x, o_y;
            int id = -1, c, near_wrap = 0, e;
            m3_apply(FAinv, i + 0.5, j + 0.5, &px, &py);
            for (e = 0; e < nb; ++e)
                if (fabs(px - bx[e]) < 1e-7 || fabs(py - by[e]) < 1e-7) O->fl.undecided = 1;
            if (px >= 0 && py >= 0 && px < Cw && py < Ch) id = grid[(long)floor(py) * Cw + (long)floor(px)];
            if (id < 0) {
                v[0] = v[1] = v[2] = 114.0 / 255.0;
            } else {
                int w = T->im[pos[id]].w, h = T->im[pos[id]].h, x0, y0, x1, y1;
                double ax, ay, fx, fy, p, c0, c1;
                m3_apply(Mkinv[id], px, py, &o_x, &o_y);
                ax = dmin(dmax(o_x - 0.5, 0), w - 1);
                ay = dmin(dmax(o_y - 0.5, 0), h - 1);
                x0 = (int)floor(ax); y0 = (int)floor(ay);
                fx = ax - x0; fy = ay - y0;
                x1 = x0 + 1 < w ? x0 + 1 : w - 1;
                y1 = y0 + 1 < h ? y0 + 1 : h - 1;
                p = pos[id] + 1;
                // channels 0 and 1 are x/1024 and y/1024, channel 2 is (p+1)/16, as the D30 source
                c0 = (1 - fx) * (1 - fy) * x0 + fx * (1 - fy) * x1 + (1 - fx) * fy * x0 + fx * fy * x1;
                c1 = (1 - fx) * (1 - fy) * y0 + fx * (1 - fy) * y0 + (1 - fx) * fy * y1 + fx * fy * y1;
                v[0] = c0 / 1024;
                v[1] = c1 / 1024;
                v[2] = p / 16;
            }
            if (hsv_on) {
                double out[3];
                hsv_oracle(v, gh, gs, gv, out, &near_wrap);
                if (near_wrap) O->fl.undecided = 1;
                for (c = 0; c < 3; ++c) v[c] = out[c];
            }
            for (c = 0; c < 3; ++c) O->pix[((size_t)c * H + j) * W + i] = v[c];
        }
    }
    free(grid);
    // the visible rectangle: [0,W] x [0,H] and the canvas as the matrix FA maps it
    {
        double ax, ay, bx2, by2;
        m3_apply(FA, 0, 0, &ax, &ay);
        m3_apply(FA, Cw, Ch, &bx2, &by2);
        Rx1 = dmax(dmin(ax, bx2), 0);
        Rx2 = dmin(dmax(ax, bx2), W);
        Ry1 = dmax(dmin(ay, by2), 0);
        Ry2 = dmin(dmax(ay, by2), H);
    }
    for (k = 0; k < nt; ++k) {
        const gi_t *im = &T->im[pos[k]];
        for (j = 0; j < im->n; ++j) {
            const go_t *o = &im->o[j];
            double X1, Y1, X2, Y2, w1, h1, a1, g1x, g1y, g2x, g2y, b2[4], w2, h2, a2;
            double parts[3][2 * 256];
            int pk[3], np = 0, q, outside = 0, gone = 0;
            ++nobj;
            m3_apply(Mk[k], o->b[0], o->b[1], &X1, &Y1);
            m3_apply(Mk[k], o->b[2], o->b[3], &X2, &Y2);
            w1 = dmin(X2, Cw) - dmax(X1, 0);
            h1 = dmin(Y2, Ch) - dmax(Y1, 0);
            a1 = w1 * h1;
            if (plane_on && o->np > 0) {
                double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300};
                for (q = 0; q < o->np; ++q) {
                    double mapped[2 * 16];
                    int v, m, anyout = 0;
                    for (v = 0; v < o->k[q]; ++v) m3_apply(G[k], o->xy[q][2 * v], o->xy[q][2 * v + 1], mapped + 2 * v, mapped + 2 * v + 1);
                    for (v = 0; v < o->k[q]; ++v)
                        if (mapped[2 * v] < Rx1 || mapped[2 * v] > Rx2 || mapped[2 * v + 1] < Ry1 || mapped[2 * v + 1] > Ry2) anyout = 1;
                    if (anyout && (Rx1 > 1e-9 || Rx2 < W - 1e-9 || Ry1 > 1e-9 || Ry2 < H - 1e-9)) O->fl.rim = 1;
                    m = sh_clip(mapped, o->k[q], Rx1, Ry1, Rx2, Ry2, parts[np]);
                    if (m == 0) continue;
                    pk[np] = m;
                    for (v = 0; v < m; ++v) {
                        lo[0] = dmin(lo[0], parts[np][2 * v]);
                        hi[0] = dmax(hi[0], parts[np][2 * v]);
                        lo[1] = dmin(lo[1], parts[np][2 * v + 1]);
                        hi[1] = dmax(hi[1], parts[np][2 * v + 1]);
                    }
                    ++np;
                }
                if (np == 0) gone = 1;
                b2[0] = lo[0]; b2[1] = lo[1]; b2[2] = hi[0]; b2[3] = hi[1];
            } else {
                m3_apply(G[k], o->b[0], o->b[1], &g1x, &g1y);
                m3_apply(G[k], o->b[2], o->b[3], &g2x, &g2y);
                b2[0] = dmax(dmin(g1x, g2x), Rx1);
                b2[1] = dmax(dmin(g1y, g2y), Ry1);
                b2[2] = dmin(dmax(g1x, g2x), Rx2);
                b2[3] = dmin(dmax(g1y, g2y), Ry2);
            }
            w2 = b2[2] - b2[0];
            h2 = b2[3] - b2[1];
            a2 = w2 * h2;
            if (!gone && (fabs(w1) < 1e-9 || fabs(h1) < 1e-9 || fabs(w2) < 1e-9 || fabs(h2) < 1e-9)) O->fl.undecided = 1;
            if (gone || w1 <= 0 || h1 <= 0 || w2 <= 0 || h2 <= 0) outside = 1;
            if (outside) {
                ++O->st.outside;
                O->fl.outside = 1;
                continue;
            }
            {   // box_candidates, and how close each rule is
                double lim = thr * a1 * s * s, q1 = w2 - 2, q2 = h2 - 2, q3 = 100 * h2 - w2, q4 = 100 * w2 - h2, q5 = a2 - lim;
                int ok = w2 > 2 && h2 > 2 && w2 < 100 * h2 && h2 < 100 * w2 && a2 > lim;
                if (fabs(q1) <= 1e-6 * dmax(1, w2) || fabs(q2) <= 1e-6 * dmax(1, h2) || fabs(q3) <= 1e-6 * dmax(1, 100 * h2) || fabs(q4) <= 1e-6 * dmax(1, 100 * w2) ||
                    fabs(q5) <= 1e-6 * dmax(1, a2))
                    O->fl.undecided = 1;
                if (!ok) {
                    ++O->st.filtered;
                    O->fl.filtered = 1;
                    continue;
                }
            }
            if (nsurv < 32) {
                surv_t *sp = &sv[nsurv];
                memset(sp, 0, sizeof *sp);
                sp->has = 1;
                sp->cls = o->cls;
                memcpy(sp->box, b2, sizeof b2);
                sp->np = plane_on && o->np > 0 ? np : 0;
                for (q = 0; q < sp->np; ++q) {
                    sp->k[q] = pk[q];
                    sp->xy[q] = malloc((size_t)2 * pk[q] * sizeof(double));
                    memcpy(sp->xy[q], parts[q], (size_t)2 * pk[q] * sizeof(double));
                }
                ++nsurv;
            }
        }
    }
    O->st.objects = nobj;
    O->st.mosaic = mosaic;
    {
        int nrows = nsurv < max ? nsurv : max, r;
        O->st.kept = nrows;
        O->st.cut = nsurv - nrows;
        if (O->st.cut) O->fl.cut = 1;
        for (r = 0; r < nrows; ++r) {
            O->rows[5 * r + 0] = (float)((sv[r].box[0] + sv[r].box[2]) / 2 / W);
            O->rows[5 * r + 1] = (float)((sv[r].box[1] + sv[r].box[3]) / 2 / H);
            O->rows[5 * r + 2] = (float)((sv[r].box[2] - sv[r].box[0]) / W);
            O->rows[5 * r + 3] = (float)((sv[r].box[3] - sv[r].box[1]) / H);
            O->rows[5 * r + 4] = (float)sv[r].cls;
        }
        if (plane_on) {
            mask_obj mo[24];
            const double *xyp[24][3];
            int kk[24][3], q;
            const char *why = "";
            O->plane = calloc((size_t)(W / 4) * (H / 4), sizeof(float));
            for (r = 0; r < nrows; ++r) {
                mo[r].npoly = sv[r].np;
                mo[r].rle = 0;
                for (q = 0; q < sv[r].np; ++q) {
                    int v;
                    xyp[r][q] = sv[r].xy[q];
                    kk[r][q] = sv[r].k[q];
                    for (v = 0; v < sv[r].k[q]; ++v) {
                        double tx2 = sv[r].xy[q][2 * v] * 0.25 * 5 + 0.5, ty2 = sv[r].xy[q][2 * v + 1] * 0.25 * 5 + 0.5;
                        if (fabs(tx2 - floor(tx2 + 0.5)) < 1e-6 || fabs(ty2 - floor(ty2 + 0.5)) < 1e-6) O->fl.undecided = 1;
                    }
                }
                mo[r].xy = sv[r].np ? xyp[r] : 0;
                mo[r].k = sv[r].np ? kk[r] : 0;
            }
            if (mask_plane_build(O->plane, W, H, nrows ? mo : 0, nrows, &why)) {
                printf("FAIL %s: the oracle's mask_plane_build failed: %s\n", cur, why);
                ++fails;
            }
        }
    }
    for (i = 0; i < nsurv; ++i)
        for (j = 0; j < sv[i].np; ++j) free(sv[i].xy[j]);
}

static void st_oracle(void)
{
    enum { NCASE = 300 };
    int ci, redraws = 0;
    int cov[10] = {0};
    static const char *covname[10] = {"mosaic", "letterbox", "flip", "plane on", "cut by max", "outside", "filtered", "rim-clipped polygon", "source smaller than the net", "HSV on"};
    cur = "oracle";
    for (ci = 0; ci < NCASE; ++ci) {
        uint64_t seed = (uint64_t)ci;
        for (;;) {
            rg_t g;
            gt_t T;
            cs_t c;
            ayolo_labels *L;
            ts_t t;
            ayolo_source s;
            orc_t O;
            res_t r;
            int segm, W, H, kind, i, bad;
            double tol;
            g.st = ayolo_state(20261129ULL, seed);
            segm = 1;
            gen_table(&g, &T, segm);
            c = cs_default(64, 64);
            c.plane = rg_int(&g, 0, 1);
            kind = rg_int(&g, 0, 2);   // 0: square mosaic 0, 1: square mosaic 1, 2: mosaic fraction or non-square letterbox
            if (kind == 0) c.P.mosaic = 0;
            else if (kind == 1) c.P.mosaic = 1;
            else c.P.mosaic = (float)rg_real(&g, 0, 1);
            {
                int step = c.plane ? 4 : 2;
                int lo = 32 / step, hi = 128 / step;
                W = H = step * rg_int(&g, lo, hi);
                if (kind == 2 && rg_int(&g, 0, 1)) {   // a non-square net: no mosaic
                    c.P.mosaic = 0;
                    W = step * rg_int(&g, lo, hi);
                    H = step * rg_int(&g, lo, hi);
                    if (!c.plane && rg_int(&g, 0, 2) == 0) {
                        W = rg_int(&g, 20, 130);
                        H = rg_int(&g, 20, 130);
                    }
                }
            }
            c.W = W;
            c.H = H;
            c.P.scale = (float)rg_real(&g, 0, 0.9);
            c.P.translate = (float)rg_real(&g, 0, 0.5);
            c.P.flip_lr = rg_int(&g, 0, 2) == 0 ? 0.0f : 0.5f;
            if (rg_int(&g, 0, 9) < 6) {
                c.P.hsv_h = (float)rg_real(&g, 0, 1);
                c.P.hsv_s = (float)rg_real(&g, 0, 1);
                c.P.hsv_v = (float)rg_real(&g, 0, 1);
            }
            c.P.area_thr = (float)rg_real(&g, 0, 1);
            c.max = rg_int(&g, 0, 4) < 2 ? rg_int(&g, 1, 4) : rg_int(&g, 1, 20);
            for (i = 0; i < 13; ++i) c.u[i] = t_u01(&g.st);
            c.p0 = rg_int(&g, 0, T.ni - 1);
            L = table_from(&T, segm);
            if (!L) return;
            ts_source(&s, &t, L, T.ni);
            oracle(&T, c.p0, W, H, &c.P, c.u, c.max, c.plane, &O);
            if (O.fl.undecided) {
                ++redraws;
                seed += NCASE;
                orc_free(&O);
                ayolo_labels_free(L);
                continue;
            }
            run(L, &s, &c, &r);
            CHECK(r.rc == 0, "case %d (seed %" PRIu64 "): ayolo_sample_u failed: %s", ci, seed, r.err);
            if (r.rc == 0) {
                size_t n3 = (size_t)3 * W * H;
                int badpx = 0;
                tol = O.fl.hsv_on ? 1e-5 : 2e-6;
                for (i = 0; i < (int)n3; ++i)
                    if (!finite_f(r.x[i]) || fabs((double)r.x[i] - O.pix[i]) > tol) ++badpx;
                CHECK(badpx == 0, "case %d (seed %" PRIu64 ", W %d H %d, mosaic %d): %d of %zu pixel values differ from the oracle by more than %g", ci, seed, W, H, O.fl.mosaic, badpx, n3, tol);
                if (badpx) {
                    for (i = 0; i < (int)n3; ++i)
                        if (!finite_f(r.x[i]) || fabs((double)r.x[i] - O.pix[i]) > tol) {
                            int ch = i / (W * H), yy = (i % (W * H)) / W, xx = i % W;
                            printf("  first: channel %d pixel (%d,%d): library %.9g, oracle %.9g\n", ch, xx, yy, r.x[i], O.pix[i]);
                            break;
                        }
                }
                bad = 0;
                for (i = 0; i < 5 * c.max; ++i) {
                    float want = i < 5 * O.st.kept ? O.rows[i] : 0.0f, got = r.rows[i];
                    if (!finite_f(got) || fabs((double)got - want) > 1e-6) ++bad;
                }
                CHECK(bad == 0, "case %d (seed %" PRIu64 "): %d row floats differ from the oracle (kept %d, library kept %d)", ci, seed, bad, O.st.kept, r.st.kept);
                CHECK(r.st.objects == O.st.objects && r.st.outside == O.st.outside && r.st.filtered == O.st.filtered && r.st.cut == O.st.cut && r.st.kept == O.st.kept &&
                          r.st.mosaic == O.st.mosaic,
                      "case %d (seed %" PRIu64 "): stats %d %d %d %d %d %d, oracle %d %d %d %d %d %d", ci, seed, r.st.objects, r.st.outside, r.st.filtered, r.st.cut, r.st.kept, r.st.mosaic,
                      O.st.objects, O.st.outside, O.st.filtered, O.st.cut, O.st.kept, O.st.mosaic);
                if (c.plane) {
                    size_t np = (size_t)(W / 4) * (H / 4);
                    int badp = 0;
                    for (i = 0; i < (int)np; ++i)
                        if (r.plane[i] != O.plane[i]) ++badp;
                    CHECK(badp == 0, "case %d (seed %" PRIu64 "): %d plane values differ from the oracle", ci, seed, badp);
                }
            }
            cov[0] += O.fl.mosaic;
            cov[1] += !O.fl.mosaic;
            cov[2] += O.fl.flip;
            cov[3] += O.fl.plane_on;
            cov[4] += O.fl.cut;
            cov[5] += O.fl.outside;
            cov[6] += O.fl.filtered;
            cov[7] += O.fl.rim;
            cov[8] += O.fl.small_src;
            cov[9] += O.fl.hsv_on;
            res_free(&r);
            orc_free(&O);
            ayolo_labels_free(L);
            break;
        }
    }
    printf("INFO oracle: %d cases, %d redraws; coverage:", NCASE, redraws);
    {
        int k;
        for (k = 0; k < 10; ++k) {
            printf(" %s %d%s", covname[k], cov[k], k < 9 ? "," : "\n");
            CHECK(cov[k] >= 40, "coverage of '%s' is %d cases, at least 40 are required", covname[k], cov[k]);
        }
    }
}

// ---------------------------------------------------------------- 21 pure
typedef struct {
    const ayolo_labels *L;
    const ayolo_source *src;
    uint64_t seed;
    int n;
    float *x, *rows, *plane;
    int rc;
} job_t;

static ayolo_params mosaic_params(void)
{
    ayolo_params P = ayolo_params_default();
    P.mosaic = 1;
    return P;
}

static void *job_run(void *arg)
{
    job_t *j = arg;
    ayolo_params P = mosaic_params();
    int i;
    j->rc = 0;
    for (i = 0; i < j->n; ++i) {
        uint64_t st = ayolo_state(j->seed, (uint64_t)i);
        int p0 = ayolo_below(&st, 4);
        ayolo_stats stats;
        char err[128];
        if (ayolo_sample(j->L, j->src, p0, 64, 64, &P, &st, 6, j->x + (size_t)i * 3 * 64 * 64, j->rows + (size_t)i * 30, j->plane + (size_t)i * 256, &stats, err, sizeof err))
            j->rc = -1;
    }
    return 0;
}

static void job_alloc(job_t *j, const ayolo_labels *L, const ayolo_source *s, uint64_t seed, int n)
{
    j->L = L;
    j->src = s;
    j->seed = seed;
    j->n = n;
    j->x = calloc((size_t)n * 3 * 64 * 64, sizeof(float));
    j->rows = calloc((size_t)n * 30, sizeof(float));
    j->plane = calloc((size_t)n * 256, sizeof(float));
}

static void job_free(job_t *j)
{
    free(j->x);
    free(j->rows);
    free(j->plane);
}

static void st_pure(void)
{
    ayolo_labels *L = mkn(1, 6, T4, 4);
    ts_t t;
    ayolo_source s;
    ayolo_params P = mosaic_params();
    float *xa = malloc((size_t)3 * 64 * 64 * sizeof(float)), *xb = malloc((size_t)3 * 64 * 64 * sizeof(float));
    float ra[30], rb[30], pa[256], pb[256];
    ayolo_stats stats;
    char err[128];
    uint64_t st, st0;
    int a, b, i;
    cur = "pure";
    ts_source(&s, &t, L, 4);
    P.scale = 0.5f;
    P.hsv_h = 0.015f;
    P.hsv_s = 0.7f;
    P.hsv_v = 0.4f;
    srand(77);
    a = rand();
    srand(77);
    st0 = st = ayolo_state(5, 3);
    CHECK(ayolo_sample(L, &s, 1, 64, 64, &P, &st, 6, xa, ra, pa, &stats, err, sizeof err) == 0, "sample: %s", err);
    b = rand();
    CHECK(a == b, "ayolo_sample called the global rand(): %d then %d", a, b);
    CHECK(st == st0 + 13 * GAMMA, "the state did not advance by 13 draws");
    st = st0;
    CHECK(ayolo_sample(L, &s, 1, 64, 64, &P, &st, 6, xb, rb, pb, &stats, err, sizeof err) == 0, "second sample: %s", err);
    CHECK(memcmp(xa, xb, (size_t)3 * 64 * 64 * sizeof(float)) == 0 && memcmp(ra, rb, sizeof ra) == 0 && memcmp(pa, pb, sizeof pa) == 0, "the same state and sources gave other bytes");
    st = ayolo_state(5, 4);
    CHECK(ayolo_sample(L, &s, 1, 64, 64, &P, &st, 6, xb, rb, pb, &stats, err, sizeof err) == 0, "third sample: %s", err);
    CHECK(memcmp(xa, xb, (size_t)3 * 64 * 64 * sizeof(float)) != 0, "a different state gave the same X");
    for (i = 0; i < 20; ++i) {   // the state of consecutive samples differs and every one advances by 13 draws
        uint64_t s1 = ayolo_state(9, (uint64_t)i), s2 = s1;
        ayolo_sample(L, &s, 0, 64, 64, &P, &s2, 6, xb, rb, pb, &stats, err, sizeof err);
        CHECK(s2 == s1 + 13 * GAMMA, "sample %d: the state advanced by another number of draws", i);
    }
    free(xa);
    free(xb);
    {   // two threads on different states over one table give what a serial run gives
        job_t serial[2], par[2];
        pthread_t th[2];
        int k;
        for (k = 0; k < 2; ++k) {
            job_alloc(&serial[k], L, &s, 1000 + (uint64_t)k, 50);
            job_alloc(&par[k], L, &s, 1000 + (uint64_t)k, 50);
        }
        for (k = 0; k < 2; ++k) job_run(&serial[k]);
        for (k = 0; k < 2; ++k) pthread_create(&th[k], 0, job_run, &par[k]);
        for (k = 0; k < 2; ++k) pthread_join(th[k], 0);
        for (k = 0; k < 2; ++k) {
            CHECK(serial[k].rc == 0 && par[k].rc == 0, "thread %d: a sample failed", k);
            CHECK(memcmp(serial[k].x, par[k].x, (size_t)50 * 3 * 64 * 64 * sizeof(float)) == 0, "thread %d: X differs from the serial run", k);
            CHECK(memcmp(serial[k].rows, par[k].rows, (size_t)50 * 30 * sizeof(float)) == 0, "thread %d: rows differ from the serial run", k);
            CHECK(memcmp(serial[k].plane, par[k].plane, (size_t)50 * 256 * sizeof(float)) == 0, "thread %d: planes differ from the serial run", k);
            job_free(&serial[k]);
            job_free(&par[k]);
        }
        CHECK(1, "threads");
    }
    ayolo_labels_free(L);
}

// ---------------------------------------------------------------- 22 refused
static float bits_f(uint32_t b)
{
    float f;
    memcpy(&f, &b, sizeof f);
    return f;
}

static double bits_d(uint64_t b)
{
    double d;
    memcpy(&d, &b, sizeof d);
    return d;
}

static void params_refused(const char *what, ayolo_params P)
{
    char err[160] = "";
    int r = ayolo_params_check(&P, err, sizeof err);
    CHECK(r == -1 && err[0], "params %s: accepted (%d) or no message", what, r);
}

static void st_refused(void)
{
    ayolo_params P = ayolo_params_default();
    char err[256];
    float *fld[8];
    const char *name[8] = {"mosaic", "scale", "translate", "flip_lr", "hsv_h", "hsv_s", "hsv_v", "area_thr"};
    int i, k;
    float bad[4];
    cur = "refused";
    CHECK(ayolo_params_check(&P, err, sizeof err) == 0, "the defaults are refused: %s", err);
    CHECK(P.mosaic == 1 && P.scale == 0.5f && P.translate == 0.1f && P.flip_lr == 0.5f && P.hsv_h == 0.015f && P.hsv_s == 0.7f && P.hsv_v == 0.4f && P.area_thr == 0.1f,
          "the defaults are not mosaic 1 scale .5 translate .1 flip_lr .5 hsv .015 .7 .4 area_thr .1");
    {
        ayolo_params Z = {0, 0, 0, 0, 0, 0, 0, 0}, O = {1, 0.999f, 0.5f, 1, 1, 1, 1, 1};
        CHECK(ayolo_params_check(&Z, err, sizeof err) == 0, "all-zero params are refused: %s", err);
        CHECK(ayolo_params_check(&O, err, sizeof err) == 0, "the upper boundary values are refused: %s", err);
    }
    bad[0] = bits_f(0x7fc00000u);
    bad[1] = bits_f(0x7f800000u);
    bad[2] = -1e-6f;
    bad[3] = 1.000001f;
    for (k = 0; k < 8; ++k) {
        for (i = 0; i < 4; ++i) {
            ayolo_params Q = ayolo_params_default();
            fld[0] = &Q.mosaic; fld[1] = &Q.scale; fld[2] = &Q.translate; fld[3] = &Q.flip_lr; fld[4] = &Q.hsv_h; fld[5] = &Q.hsv_s; fld[6] = &Q.hsv_v; fld[7] = &Q.area_thr;
            *fld[k] = bad[i];
            params_refused(name[k], Q);
            if (k == 2 && i == 3) {   // translate .5000001 is above .5 (1.000001 was tested above, which is also over)
                ayolo_params T = ayolo_params_default();
                T.translate = 0.5000001f;
                params_refused("translate .5000001", T);
            }
        }
    }
    {
        ayolo_params Q = ayolo_params_default();
        Q.scale = 1.0f;
        params_refused("scale 1.0", Q);
        Q = ayolo_params_default();
        Q.translate = 0.5000001f;
        params_refused("translate .5000001", Q);
    }
    {   // ayolo_params_read on a data file
        static const char *cases[][3] = {
            {"mosaic = abc", "mosaic is not a number: abc", 0},
            {"mosaic = 2", "mosaic must be from 0 to 1", 0},
            {"scale = 1", "scale must be from 0 to below 1", 0},
            {"translate = .6", "translate must be from 0 to 0.5", 0},
            {"flip_lr = -1", "flip_lr must be from 0 to 1", 0},
            {"hsv_h = 1.5", "hsv_h must be from 0 to 1", 0},
            {"hsv_s = x1", "hsv_s is not a number: x1", 0},
            {"hsv_v = 7", "hsv_v must be from 0 to 1", 0},
            {"area_thr = 3", "area_thr must be from 0 to 1", 0},
            {"mosaic = nan", "mosaic must be from 0 to 1", 0},
            {"mosaic = 1e999", "mosaic must be from 0 to 1", 0},
            {"mosaic = 0.5x", "mosaic is not a number: 0.5x", 0},
        };
        for (i = 0; i < (int)(sizeof cases / sizeof cases[0]); ++i) {
            FILE *f = fopen("obj/ay_params.data", "w");
            list *opts;
            ayolo_params R = ayolo_params_default();
            int r;
            fprintf(f, "classes = 3\ntrain = x\n%s\n", cases[i][0]);
            fclose(f);
            opts = read_data_cfg("obj/ay_params.data");
            r = ayolo_params_read(opts, &R, err, sizeof err);
            CHECK(r == -1 && strcmp(err, cases[i][1]) == 0, "params_read \"%s\": %d \"%s\", want \"%s\"", cases[i][0], r, err, cases[i][1]);
        }
        {   // absent keys give the defaults; given keys are read
            FILE *f = fopen("obj/ay_params.data", "w");
            list *opts;
            ayolo_params R, D = ayolo_params_default();
            int r;
            fprintf(f, "classes = 3\ntrain = x\nscale = 0.25\nhsv_v = 0\n");
            fclose(f);
            opts = read_data_cfg("obj/ay_params.data");
            memset(&R, 0xee, sizeof R);
            r = ayolo_params_read(opts, &R, err, sizeof err);
            CHECK(r == 0, "params_read: %s", err);
            CHECK(R.mosaic == D.mosaic && R.scale == 0.25f && R.translate == D.translate && R.flip_lr == D.flip_lr && R.hsv_h == D.hsv_h && R.hsv_s == D.hsv_s && R.hsv_v == 0 &&
                      R.area_thr == D.area_thr,
                  "params_read: absent keys are not the defaults");
        }
    }
    {   // ayolo_sample_u
        static const ob_t o[] = {{0, {0, 0, 32, 32}, "0,0,32,0,32,32,0,32"}};
        ayolo_labels *L = mk1(1, 1, 64, 48, o, 1), *Lbox = mk1(0, 1, 64, 48, o, 1);
        ts_t t;
        ayolo_source s;
        cs_t c;
        res_t r;
        ayolo_params D = ayolo_params_default();
        double u[13];
        float x[3 * 64 * 64], rows[20], plane[16 * 16];
        ayolo_stats st;
        int rc;
        ts_source(&s, &t, L, 1);
        for (i = 0; i < 13; ++i) u[i] = 0.5;
        D.mosaic = 0;
#define SU(W_, H_, Pp, uu, mx, pl, lab, srcp, Lp)                                                                    \
    do {                                                                                                         \
        err[0] = 0;                                                                                              \
        rc = ayolo_sample_u((Lp), (srcp), 0, (W_), (H_), (Pp), (uu), (mx), x, rows, (pl), &st, err, sizeof err); \
        CHECK(rc == -1 && err[0], "%s: rc %d message \"%s\"", lab, rc, err);                                      \
    } while (0)
        rc = ayolo_sample_u(L, &s, 0, 64, 64, &D, u, 4, x, rows, plane, &st, err, sizeof err);
        CHECK(rc == 0, "the reference call is refused: %s", err);
        {
            double bu[13];
            double badu[4];
            badu[0] = 1.0; badu[1] = -1e-9; badu[2] = bits_d(0x7ff8000000000000ULL); badu[3] = bits_d(0x7ff0000000000000ULL);
            for (k = 0; k < 4; ++k) {
                int m;
                for (m = 0; m < 13; ++m) {
                    memcpy(bu, u, sizeof bu);
                    bu[m] = badu[k];
                    SU(64, 64, &D, bu, 4, plane, "u outside [0,1)", &s, L);
                }
            }
        }
        SU(0, 64, &D, u, 4, 0, "W 0", &s, L);
        SU(64, 0, &D, u, 4, 0, "H 0", &s, L);
        SU(-64, 64, &D, u, 4, 0, "W negative", &s, L);
        SU(64, -4, &D, u, 4, 0, "H negative", &s, L);
        SU(62, 64, &D, u, 4, plane, "plane with W 62", &s, L);
        SU(64, 62, &D, u, 4, plane, "plane with H 62", &s, L);
        rc = ayolo_sample_u(L, &s, 0, 62, 64, &D, u, 4, x, rows, 0, &st, err, sizeof err);
        CHECK(rc == 0, "a net of 62 x 64 without a plane is refused: %s", err);
        {   // mosaic: a non-square or an odd net is refused when u[0] < mosaic, a letterbox otherwise
            ayolo_params M = D;
            M.mosaic = 0.5f;
            u[0] = 0.25;
            SU(64, 32, &M, u, 4, 0, "mosaic on a non-square net", &s, L);
            SU(62 + 1, 63, &M, u, 4, 0, "mosaic on an odd net", &s, L);
            u[0] = 0.5;
            rc = ayolo_sample_u(L, &s, 0, 64, 32, &M, u, 4, x, rows, 0, &st, err, sizeof err);
            CHECK(rc == 0 && st.mosaic == 0, "u[0] >= mosaic on a non-square net is a letterbox: rc %d %s", rc, err);
            u[0] = 0.5;
        }
        {
            ayolo_source s0 = s;
            s0.n = 0;
            SU(64, 64, &D, u, 4, 0, "src->n 0", &s0, L);
        }
        SU(64, 64, &D, u, -1, 0, "max negative", &s, L);
        {
            ts_t tb;
            ayolo_source sb;
            ts_source(&sb, &tb, Lbox, 1);
            SU(64, 64, &D, u, 4, plane, "a plane from a table without polygons", &sb, Lbox);
            rc = ayolo_sample_u(Lbox, &sb, 0, 64, 64, &D, u, 4, x, rows, 0, &st, err, sizeof err);
            CHECK(rc == 0, "a table without polygons and no plane is refused: %s", err);
        }
        {   // the source: a size that differs, a load or an entry that fails (the message passes through)
            ts_t t2;
            ayolo_source s2;
            ts_source(&s2, &t2, L, 1);
            t2.wrong_size = 0;
            SU(64, 64, &D, u, 4, 0, "a wrong-size image", &s2, L);
            CHECK(strcmp(err, "image 0 is 64x32, the packed file says 64x48") == 0, "wrong-size message: \"%s\"", err);
            ts_source(&s2, &t2, L, 1);
            t2.fail_load = 0;
            SU(64, 64, &D, u, 4, 0, "a failing load", &s2, L);
            CHECK(strstr(err, "load failed at 0") != 0, "the load message is not passed through: \"%s\"", err);
            ts_source(&s2, &t2, L, 1);
            t2.fail_entry = 0;
            SU(64, 64, &D, u, 4, 0, "a failing entry", &s2, L);
            CHECK(strstr(err, "entry failed at 0") != 0, "the entry message is not passed through: \"%s\"", err);
        }
        (void)c;
        (void)r;
        ayolo_labels_free(L);
        ayolo_labels_free(Lbox);
    }
}

// ---------------------------------------------------------------- 23 extreme
static void st_extreme(void)
{
    ts_t t;
    ayolo_source s;
    cs_t c;
    res_t r;
    size_t i, np;
    int plane, bad;
    cur = "extreme";
    {   // a polygon of +-1048576 on a 4x4 source into 640x640 (scale 160, coordinates about 1.7e8): the clip leaves the triangle (0,0),(640,0),(640,640)
        static const ob_t o[] = {{3, {0, 0, 4, 4}, "-1048576,-1048576,1048576,-1048576,1048576,1048576"}};
        ayolo_labels *L = mk1(1, 4, 4, 4, o, 1);
        ts_source(&s, &t, L, 1);
        for (plane = 0; plane < 2; ++plane) {
            c = cs_default(640, 640);
            c.plane = plane;
            run(L, &s, &c, &r);
            CHECK(r.rc == 0, "23 huge polygon (plane %d): %s", plane, r.err);
            if (r.rc == 0) {
                chk_written("23 huge polygon", &r);
                chk_row("23 huge polygon", &r, 0, 0.5, 0.5, 1, 1, 3);
                chk_stats("23 huge polygon", &r, 1, 0, 0, 0, 1, 0);
                if (plane) {
                    np = (size_t)160 * 160;
                    bad = 0;
                    for (i = 0; i < np; ++i)
                        if (!(r.plane[i] == 0 || r.plane[i] == 1)) ++bad;
                    CHECK(bad == 0, "23: %d plane values are neither 0 nor 1", bad);
                    // the triangle (0,0),(640,0),(640,640) is the region y <= x: plane pixels (row, column) = (0,159) and (100,150) are inside, (150,100) and (159,0) outside
                    CHECK(r.plane[0 * 160 + 159] == 1 && r.plane[100 * 160 + 150] == 1 && r.plane[150 * 160 + 100] == 0 && r.plane[159 * 160 + 0] == 0,
                          "23: the clipped triangle is not on the plane (values %g %g %g %g)", r.plane[159], r.plane[100 * 160 + 150], r.plane[150 * 160 + 100], r.plane[159 * 160]);
                }
            }
            res_free(&r);
        }
        ayolo_labels_free(L);
    }
    {   // a 1x1 source into 640x640; a box of width 1e-9 (filtered); every polygon coordinate 0 (a polygon of one point: no area, outside)
        static const ob_t o1[] = {{0, {0, 0, 1, 1}, "0,0,1,0,1,1,0,1"}};
        static const ob_t o2[] = {{0, {1, 1, 1.000000001, 3}, "1,1,1.000000001,1,1.000000001,3,1,3"}};
        static const ob_t o3[] = {{0, {0, 0, 4, 4}, "0,0,0,0,0,0"}};
        ayolo_labels *L;
        int which;
        for (which = 0; which < 3; ++which) {
            int w = which == 0 ? 1 : 4;
            L = mk1(1, 1, w, w, which == 0 ? o1 : which == 1 ? o2 : o3, 1);
            ts_source(&s, &t, L, 1);
            for (plane = 0; plane < 2; ++plane) {
                c = cs_default(640, 640);
                c.plane = plane;
                c.P.scale = 0.5f;
                c.P.translate = 0.2f;
                c.u[6] = 0.3;
                run(L, &s, &c, &r);
                CHECK(r.rc == 0, "23 case %d plane %d: %s", which, plane, r.err);
                if (r.rc == 0) {
                    chk_written("23", &r);
                    if (which == 1) CHECK(r.st.filtered == 1 && r.st.kept == 0, "23 a box of width 1e-9: filtered %d kept %d", r.st.filtered, r.st.kept);
                    if (which == 2 && plane) CHECK(r.st.outside == 1 && r.st.kept == 0, "23 a polygon of zeros: outside %d kept %d", r.st.outside, r.st.kept);
                    if (which == 2 && !plane) CHECK(r.st.kept == 1, "23 a polygon of zeros without a plane (the box is used): kept %d", r.st.kept);
                    if (which == 0) CHECK(r.st.kept == 1 || r.st.filtered == 1 || r.st.outside == 1, "23 a 1x1 source: stats %d %d %d", r.st.kept, r.st.filtered, r.st.outside);
                }
                res_free(&r);
            }
            ayolo_labels_free(L);
        }
    }
}

// ---------------------------------------------------------------- 24 speed
typedef struct {
    const ayolo_labels *L;
    image im;
} sp_t;

static int sp_entry(void *ctx, int p, char *err, size_t n)
{
    (void)ctx;
    (void)err;
    (void)n;
    return p;
}

static int sp_load(void *ctx, int p, image *out, char *err, size_t n)
{
    sp_t *t = ctx;
    (void)p;
    (void)err;
    (void)n;
    *out = copy_image(t->im);
    return 0;
}

static double now(void)
{
    struct timeval tv;
    gettimeofday(&tv, 0);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

static void st_speed(void)
{
    ob_t o[8];
    im_t im[4];
    ayolo_labels *L;
    sp_t sp;
    ayolo_source s;
    int k, plane, n = 20;
    cur = "speed";
    for (k = 0; k < 8; ++k) {
        static const char *polys[8] = {"10,10,200,10,200,200,10,200", "300,100,500,100,400,300", "0,0,100,0,100,100,0,100", "50,50,600,60,550,400,40,300", "5,5,60,5,60,60,5,60",
                                       "400,300,600,300,600,470,400,470", "100,100,300,120,280,300,120,280", "20,200,300,220,320,400,40,380"};
        o[k].cls = k;
        o[k].b[0] = 5 + 20 * k;
        o[k].b[1] = 5 + 10 * k;
        o[k].b[2] = 350 + 30 * k;
        o[k].b[3] = 300 + 20 * k;
        o[k].polys = polys[k];
    }
    for (k = 0; k < 4; ++k) {
        im[k].w = 640;
        im[k].h = 480;
        im[k].n = 8;
        im[k].o = o;
    }
    L = mkn(1, 8, im, 4);
    sp.L = L;
    sp.im = make_image(640, 480, 3);
    for (k = 0; k < 640 * 480 * 3; ++k) sp.im.data[k] = (float)(k % 251) / 251.0f;
    s.n = 4;
    s.entry = sp_entry;
    s.load = sp_load;
    s.ctx = &sp;
    for (plane = 0; plane < 2; ++plane) {
        ayolo_params P = ayolo_params_default();
        float *x = malloc((size_t)3 * 640 * 640 * sizeof(float)), *rows = malloc(100 * 5 * sizeof(float)), *pl = plane ? malloc((size_t)160 * 160 * sizeof(float)) : 0;
        double t0 = now(), dt;
        for (k = 0; k < n; ++k) {
            uint64_t st = ayolo_state(1, (uint64_t)k);
            ayolo_stats stats;
            char err[128];
            if (ayolo_sample(L, &s, ayolo_below(&st, 4), 640, 640, &P, &st, 100, x, rows, pl, &stats, err, sizeof err)) {
                printf("INFO speed: a sample failed: %s\n", err);
                break;
            }
        }
        dt = now() - t0;
        printf("INFO speed: pure sampler, 640x480 sources, S = 640, mosaic 1, %s: %.1f samples/s per thread (synthetic source, no decode)\n", plane ? "with a plane" : "without a plane", n / dt);
        free(x);
        free(rows);
        free(pl);
    }
    free_image(sp.im);
    ayolo_labels_free(L);
}

int main(void)
{
    st_rng();
    st_draws();
    st_letterbox();
    st_mosaic();
    st_affine();
    st_border();
    st_hsv();
    st_rows();
    st_clip();
    st_candidates();
    st_cut();
    st_plane();
    st_oracle();
    st_pure();
    st_refused();
    st_extreme();
    st_speed();
    if (fails) {
        printf("aygeom: FAILED %d of %d checks\n", fails, checks);
        return 1;
    }
    printf("aygeom: PASS (%d checks)\n", checks);
    return 0;
}
