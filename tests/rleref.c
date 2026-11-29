// COCO run-length masks (src/rle.c): hand cases whose answers are worked out on paper; no number here comes from
// src/rle.c. Statements 1-15 of .planmcp/spec-m2c1-segm-ap.md. The values marked "oracle" were produced by
// pycocotools 2.0.11 through the probes of the spec and are re-proved by `tools/gen_segm_golden.py --selftest`.
//
// A mask is h rows by w columns, stored column-major (the pixel of row y, column x is byte x*h+y); counts alternate
// 0-runs and 1-runs and start with a 0-run. The cases are written as pictures (rows of 0 and 1) and as run lists.
//
// Comparators fail on a non-finite value first, by bit pattern (-Ofast lets the compiler assume isnan() is false).
#include "rle.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int rr_checks, rr_fails;

#define RR_CHECK(cond, ...)                \
    do {                                   \
        ++rr_checks;                       \
        if (!(cond)) {                     \
            ++rr_fails;                    \
            printf("  FAIL ");             \
            printf(__VA_ARGS__);           \
            printf("\n");                  \
        }                                  \
    } while (0)

// Non-finite by exponent bits of a value read back from a volatile object: -Ofast on Apple clang assumes that a double
// that is later used in arithmetic is never NaN or infinite, and folds a test on the bits of that very value to "finite".
static int rr_finite(double x)
{
    volatile double v = x;
    double w = v;
    uint64_t b;
    memcpy(&b, &w, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

static double rr_from_bits(uint64_t b)
{
    double d;
    memcpy(&d, &b, sizeof d);
    return d;
}

#define ARR(a) (sizeof(a) / sizeof((a)[0]))

// ---------------------------------------------------------------- helpers
static int rr_counts_equal(const rle_t *r, const uint32_t *want, size_t m)
{
    return r->cnts && r->m == m && memcmp(r->cnts, want, m * sizeof(uint32_t)) == 0;
}

static void rr_print_counts(const char *label, const uint32_t *c, size_t m)
{
    size_t i;
    printf("    %s [", label);
    for (i = 0; i < m && i < 40; ++i) printf("%s%u", i ? "," : "", (unsigned)c[i]);
    printf(i < m ? ",...]\n" : "]\n");
}

#define EXPECT_COUNTS(what, r, ...)                                                                 \
    do {                                                                                            \
        static const uint32_t w_[] = {__VA_ARGS__};                                                 \
        int ok_ = rr_counts_equal(&(r), w_, ARR(w_));                                               \
        RR_CHECK(ok_, "%s: counts differ", what);                                                   \
        if (!ok_) {                                                                                 \
            rr_print_counts("got ", (r).cnts, (r).m);                                               \
            rr_print_counts("want", w_, ARR(w_));                                                   \
        }                                                                                           \
    } while (0)

static rle_t rr_poly(const char *name, const double *xy, size_t k, uint32_t h, uint32_t w)
{
    rle_t r;
    const char *why = 0;
    memset(&r, 0, sizeof r);
    if (rle_from_poly(&r, xy, k, h, w, &why) != 0) {
        RR_CHECK(0, "%s: refused (%s)", name, why ? why : "no reason");
        memset(&r, 0, sizeof r);
    }
    return r;
}

#define UNP(...) __VA_ARGS__
#define POLY_EQ(name, h, w, xy_list, ...)                                                           \
    do {                                                                                            \
        static const double xy_[] = {UNP xy_list};                                                        \
        rle_t r_ = rr_poly(name, xy_, ARR(xy_) / 2, (h), (w));                                      \
        EXPECT_COUNTS(name, r_, __VA_ARGS__);                                                       \
        rle_free(&r_);                                                                              \
    } while (0)

// a mask from a list of rows ("0110"), top row first; h rows, w columns; the result is column-major
static void rr_picture(uint8_t *m, uint32_t h, uint32_t w, const char *const *rows)
{
    uint32_t x, y;
    for (y = 0; y < h; ++y) {
        for (x = 0; x < w; ++x) m[(size_t)x * h + y] = (uint8_t)(rows[y][x] == '1');
    }
}

// a borrowed view of a run list
static rle_t rr_view(uint32_t h, uint32_t w, const uint32_t *c, size_t m)
{
    rle_t r;
    r.h = h;
    r.w = w;
    r.m = m;
    r.cnts = (uint32_t *)(uintptr_t)c;
    return r;
}

static rle_t rr_enc(const uint8_t *m, uint32_t h, uint32_t w)
{
    rle_t r;
    memset(&r, 0, sizeof r);
    RR_CHECK(rle_encode(&r, m, h, w) == 0, "rr_enc: encode refused a %ux%u mask", (unsigned)h, (unsigned)w);
    return r;
}

static void rr_bbox_is(const char *name, uint32_t h, const rle_t *r, double x, double y, double w, double hh)
{
    double bb[4];
    rle_bbox(h, r->cnts, r->m, bb);
    RR_CHECK(bb[0] == x && bb[1] == y && bb[2] == w && bb[3] == hh, "%s: bbox [%g,%g,%g,%g], expected [%g,%g,%g,%g]", name, bb[0], bb[1], bb[2], bb[3], x, y, w, hh);
}

// ---------------------------------------------------------------- 1 encode
static void rr_encode(void)
{
    // 4 rows x 3 columns:  010 / 011 / 110 / 000. Column 0 is 0,0,1,0; column 1 is 1,1,1,0; column 2 is 0,1,0,0.
    // The byte string 0010 1110 0100 has the runs 00 | 1 | 0 | 111 | 00 | 1 | 00: [2,1,1,3,2,1,2], area 1+3+1 = 5,
    // and the pixels span columns 0-2 and rows 0-2: bbox [0,0,3,3].
    static const char *rows[4] = {"010", "011", "110", "000"};
    uint8_t m[12], back[12];
    rle_t r;
    rr_picture(m, 4, 3, rows);
    r = rr_enc(m, 4, 3);
    EXPECT_COUNTS("1 encode 4x3", r, 2, 1, 1, 3, 2, 1, 2);
    RR_CHECK(r.h == 4 && r.w == 3, "1 encode: size %ux%u", (unsigned)r.h, (unsigned)r.w);
    RR_CHECK(rle_area(r.cnts, r.m) == 5, "1 area of the 4x3 mask is %llu", (unsigned long long)rle_area(r.cnts, r.m));
    rr_bbox_is("1 bbox 4x3", 4, &r, 0, 0, 3, 3);
    memset(back, 7, sizeof back);
    RR_CHECK(rle_decode(&r, back) == 0, "1 decode refused");
    RR_CHECK(memcmp(back, m, sizeof m) == 0, "1 decode returned another mask");
    rle_free(&r);
    // a 3x2 zero mask is [6]; all ones is [0,6]; 1x1 one is [0,1]
    {
        uint8_t z[6] = {0, 0, 0, 0, 0, 0}, o[6] = {1, 1, 1, 1, 1, 1}, one[1] = {1};
        r = rr_enc(z, 3, 2);
        EXPECT_COUNTS("1 zero mask", r, 6);
        rle_free(&r);
        r = rr_enc(o, 3, 2);
        EXPECT_COUNTS("1 ones mask", r, 0, 6);
        RR_CHECK(rle_area(r.cnts, r.m) == 6, "1 area of the ones mask");
        rle_free(&r);
        r = rr_enc(one, 1, 1);
        EXPECT_COUNTS("1 1x1 one", r, 0, 1);
        rle_free(&r);
        memset(&r, 0, sizeof r);
        RR_CHECK(rle_encode(&r, z, 0, 2) == -1 && rle_encode(&r, z, 3, 0) == -1, "1 encode accepted h or w of 0");
    }
}

// ---------------------------------------------------------------- 2 string, 3 string_refused
typedef struct {
    const uint32_t *c;
    size_t m;
    const char *s;
} strrow;

static void rr_string(void)
{
    // [7,2,4,2,4,2,27]: counts 0-2 are written as they are: '7' '2' '4'. From index 3 the delta against index i-2:
    // i=3: 2-2 = 0, i=4: 4-4 = 0, i=5: 2-2 = 0, i=6: 27-4 = 23 = 10111, which has the sign bit (16) set, so it needs a second
    // group: the first group 10111 | 32 (more) = 55 -> 'g', the second group 0 -> '0'. Hence "724" "000" "g0".
    // [2,1,1,3,2,1,2]: i=3: 3-1 = 2, i=4: 2-1 = 1, i=5: 1-3 = -2 = 11110 -> 30 -> 'N', i=6: 2-2 = 0: "211" "2" "1" "N" "0".
    static const uint32_t c1[] = {7, 2, 4, 2, 4, 2, 27}, c2[] = {2, 1, 1, 3, 2, 1, 2}, c3[] = {5, 30, 5, 10, 8}, c4[] = {1000, 1, 1, 1, 1},
                          c5[] = {4294967295u}, c6[] = {7, 2, 9, 2, 1}, c7[] = {7, 2, 4, 2};
    static const strrow rows[] = {{c1, 7, "724000g0"}, {c2, 7, "21121N0"}, {c3, 5, "5n05\\O3"}, {c4, 5, "Xo01100"},
                                  {c5, 1, "oooooo3"},  {c6, 5, "7290H"},   {c7, 4, "7240"}};
    size_t i;
    for (i = 0; i < ARR(rows); ++i) {
        char *s = rle_to_string(rows[i].c, rows[i].m);
        rle_t r;
        const char *why = 0;
        size_t off = 99;
        RR_CHECK(s && strcmp(s, rows[i].s) == 0, "2 to_string of row %zu: '%s', expected '%s'", i, s ? s : "(null)", rows[i].s);
        memset(&r, 0, sizeof r);
        if (rle_from_string(&r, rows[i].s, strlen(rows[i].s), 1, 1, &off, &why) == 0) {
            RR_CHECK(r.m == rows[i].m && memcmp(r.cnts, rows[i].c, rows[i].m * sizeof(uint32_t)) == 0, "2 from_string of '%s' gives other counts", rows[i].s);
            RR_CHECK(r.h == 1 && r.w == 1, "2 from_string kept no size");
            rle_free(&r);
        } else {
            RR_CHECK(0, "2 from_string refused '%s': %s at %zu", rows[i].s, why ? why : "", off);
        }
        free(s);
    }
}

typedef struct {
    const char *s;
    size_t n;
    size_t off;
    const char *why;
} refrow;

static void rr_string_refused(void)
{
    // each row: the bytes, the index the message must name, a word of the reason. (off = the char, or the first char of a bad value)
    static const refrow rows[] = {
        {"5/", 2, 1, "outside"},                         // 47
        {"7p", 2, 1, "outside"},                         // 112
        {"P", 1, 0, "end"},                              // the last char has bit 32 set: the group is open
        {"72P", 3, 2, "end"},                            // an open group after two values
        {"PPPPPPP0", 8, 0, "7 groups"},                  // 8 groups
        {"111N", 4, 3, "below 0"},                       // the 4th count: -2 + 1
        {"oooooo7", 7, 0, "above"},                      // 2^33 - 1
        {"", 0, 0, "empty"},
    };
    size_t i;
    for (i = 0; i < ARR(rows); ++i) {
        rle_t r;
        const char *why = 0;
        size_t off = 99;
        int rc;
        memset(&r, 0, sizeof r);
        rc = rle_from_string(&r, rows[i].s, rows[i].n, 1, 1, &off, &why);
        RR_CHECK(rc == -1, "3 row %zu ('%s'): accepted", i, rows[i].s);
        if (rc == 0) {
            rle_free(&r);
            continue;
        }
        RR_CHECK(off == rows[i].off, "3 row %zu ('%s'): offset %zu, expected %zu", i, rows[i].s, off, rows[i].off);
        RR_CHECK(why && strstr(why, rows[i].why), "3 row %zu ('%s'): reason '%s' lacks '%s'", i, rows[i].s, why ? why : "(none)", rows[i].why);
        RR_CHECK(r.cnts == 0, "3 row %zu: a refusal left counts", i);
    }
    // the same bytes without a terminating NUL are read with n: a buffer of exactly n bytes
    {
        char *b = malloc(4);
        rle_t r;
        const char *why = 0;
        size_t off = 0;
        memcpy(b, "7240", 4);
        RR_CHECK(rle_from_string(&r, b, 4, 1, 1, &off, &why) == 0, "3 exact-size buffer refused");
        rle_free(&r);
        free(b);
    }
}

// ---------------------------------------------------------------- 4 .. 9 polygons
static void rr_poly_rect(void)
{
    // P1: the corners (1,1),(4,1),(4,3),(1,3) on 6x8. Scaled by 5 (+.5): x 5,20,20,5 and y 5,5,15,15. The walk along the
    // top and bottom edges crosses the pixel columns 1, 2, 3 (u from 5 to 20: the downsampled boundary points are at
    // columns 1-3) at rows 1 and 3: the indices x*6+y are 7,9, 13,15, 19,21. With the sentinel 48 sorted:
    // 7 9 13 15 19 21 48; the differences 7,2,4,2,4,2,27.
    POLY_EQ("4 rectangle", 6, 8, (1, 1, 4, 1, 4, 3, 1, 3), 7, 2, 4, 2, 4, 2, 27);
    // 1.5*5+.5 = 8 exactly: the corners are 8 and 18 in both directions, the pixel columns 2 and 3, rows 2 and 3
    POLY_EQ("4 fractional 1.5..3.5", 6, 8, (1.5, 1.5, 3.5, 1.5, 3.5, 3.5, 1.5, 3.5), 14, 2, 4, 2, 26);
    POLY_EQ("4 fractional 1.2..3.4 x 1.2..2.8", 6, 8, (1.2, 1.2, 3.4, 1.2, 3.4, 2.8, 1.2, 2.8), 7, 2, 4, 2, 33);
    // the 100x100 square (10,10)..(60,60): the first boundary point is column 10 row 10 = 1010, then 50 ones, 50 zeros (40 rows
    // below the square and 10 above the next column), 49 times, then the last column's 50 ones and 4040 zeros: 101 counts
    {
        static const double xy[] = {10, 10, 60, 10, 60, 60, 10, 60};
        rle_t r = rr_poly("4 square", xy, 4, 100, 100);
        uint32_t want[101];
        size_t i;
        want[0] = 1010;
        for (i = 0; i < 49; ++i) {
            want[1 + 2 * i] = 50;
            want[2 + 2 * i] = 50;
        }
        want[99] = 50;
        want[100] = 4040;
        RR_CHECK(rr_counts_equal(&r, want, 101), "4 square: counts differ (%zu of them)", r.m);
        RR_CHECK(rle_area(r.cnts, r.m) == 2500, "4 square: area %llu", (unsigned long long)rle_area(r.cnts, r.m));
        rle_free(&r);
    }
}

static void rr_poly_triangle(void)
{
    // (0,0),(3,0),(0,3) on 4x4: scaled (0,0),(15,0),(0,15). The top edge walks u = 0..15 at v = 0, the diagonal from (15,0) back to
    // (0,15) has dx = dy: flipped, then u = 0..15 with v = 15-u... the downsampled points are (0,0),(1,0),(2,0) from the top edge
    // and (2,0),(1,1),(0,2) from the diagonal; the repeated (2,0) cancels in the zero fold. Values x*4+y: 0, 4, 8 and 8, 5, 2,
    // with the sentinel 16, sorted 0 2 4 5 8 8 16: differences 0 2 2 1 3 0 8; the zero gives 3 + 8 = 11.
    POLY_EQ("5 triangle", 4, 4, (0, 0, 3, 0, 0, 3), 0, 2, 2, 1, 11);
}

static void rr_poly_clip(void)
{
    // P3 on 6x8, corners listed (x0,y0),(x1,y0),(x1,y1),(x0,y1)
    POLY_EQ("6 whole image", 6, 8, (0, 0, 8, 0, 8, 6, 0, 6), 0, 48);
    POLY_EQ("6 larger than the image", 6, 8, (-3, -3, 20, -3, 20, 20, -3, 20), 0, 48);
    // x -2..3: columns 0-2; y 1..4: rows 1-3
    POLY_EQ("6 left clip", 6, 8, (-2, 1, 3, 1, 3, 4, -2, 4), 1, 3, 3, 3, 3, 3, 32);
    // x 6..10: columns 6-7 (clipped at the right)
    POLY_EQ("6 right clip", 6, 8, (6, 1, 10, 1, 10, 3, 6, 3), 37, 2, 4, 2, 3);
    // y 4..9: rows 4-5
    POLY_EQ("6 bottom clip", 6, 8, (1, 4, 4, 4, 4, 9, 1, 9), 10, 2, 4, 2, 4, 2, 24);
    // y -3..2: rows 0-1
    POLY_EQ("6 top clip", 6, 8, (1, -3, 4, -3, 4, 2, 1, 2), 6, 2, 4, 2, 4, 2, 28);
    POLY_EQ("6 wholly outside", 6, 8, (-5, -5, -1, -5, -1, -1, -5, -1), 48);
}

static void rr_poly_closing(void)
{
    // (0,0),(4,0),(4,4),(1,3): the last edge (1,3)->(0,0) is not axis aligned; oracle
    POLY_EQ("7 slanted closing edge", 6, 8, (0, 0, 4, 0, 4, 4, 1, 3), 0, 1, 5, 3, 3, 3, 3, 4, 26);
}

static void rr_poly_degenerate(void)
{
    // everything that covers no pixel centre is [48] on 6x8
    POLY_EQ("8 one point", 6, 8, (2.5, 2.5), 48);
    POLY_EQ("8 two points", 6, 8, (2.5, 2.5, 3.5, 3.5), 48);
    POLY_EQ("8 four equal points", 6, 8, (2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5), 48);
    POLY_EQ("8 collinear", 6, 8, (1, 1, 2, 2, 3, 3, 4, 4), 48);
    POLY_EQ("8 tiny", 6, 8, (2.0, 2.0, 2.1, 2.0, 2.1, 2.1, 2.0, 2.1), 48);
    POLY_EQ("8 negative only", 6, 8, (-5, -5, -1, -5, -1, -1, -5, -1), 48);
    POLY_EQ("8 whole image", 6, 8, (0, 0, 8, 0, 8, 6, 0, 6), 0, 48);
    POLY_EQ("8 larger than the image", 6, 8, (-3, -3, 20, -3, 20, 20, -3, 20), 0, 48);
    // the rectangle of P1 with a repeated first vertex, a repeated last vertex, the corners reversed, a 9th junk number
    POLY_EQ("8 repeated first vertex", 6, 8, (1, 1, 1, 1, 4, 1, 4, 3, 1, 3), 7, 2, 4, 2, 4, 2, 27);
    POLY_EQ("8 repeated last vertex", 6, 8, (1, 1, 4, 1, 4, 3, 1, 3, 1, 3), 7, 2, 4, 2, 4, 2, 27);
    POLY_EQ("8 reversed corners", 6, 8, (1, 3, 4, 3, 4, 1, 1, 1), 7, 2, 4, 2, 4, 2, 27);
    {
        // 9 numbers: k = 9 div 2 = 4 points; 7 numbers: k = 3 (the last number is ignored)
        static const double nine[] = {1, 1, 4, 1, 4, 3, 1, 3, 9}, seven[] = {0, 0, 5, 0, 5, 5, 9}, six[] = {0, 0, 5, 0, 5, 5};
        rle_t a = rr_poly("8 nine numbers", nine, 9 / 2, 6, 8), b = rr_poly("8 seven numbers", seven, 7 / 2, 6, 8), c = rr_poly("8 six numbers", six, 3, 6, 8);
        EXPECT_COUNTS("8 nine numbers", a, 7, 2, 4, 2, 4, 2, 27);
        RR_CHECK(rr_counts_equal(&b, c.cnts, c.m), "8 seven numbers differ from the first six");
        rle_free(&a);
        rle_free(&b);
        rle_free(&c);
    }
    {
        double none[2] = {1, 1};
        rle_t r;
        const char *why = 0;
        memset(&r, 0, sizeof r);
        RR_CHECK(rle_from_poly(&r, none, 0, 6, 8, &why) == -1 && why, "8 k = 0 accepted");
    }
}

static void rr_poly_fma(void)
{
    // oracle (P4): the u-walk needs fma(s,t,xs): plain arithmetic gives [10,1,25]; the v-walk needs fma(s,t,ys): plain gives
    // [10,1,4,2,3,3,3,2,8]
    POLY_EQ("9 u-walk", 6, 6, (3.5, 0.9, 0.9, 4.7, 0.7, 5.7), 36);
    POLY_EQ("9 v-walk", 6, 6, (5.9, 0.2, 4.2, 4.8, 0.4, 5.3), 10, 1, 4, 2, 3, 3, 2, 3, 8);
}

// ---------------------------------------------------------------- 10 bbox
static void rr_bbox(void)
{
    // A: 4x4, rows 0-1, columns 0-1
    uint8_t a[16], b[16], u[16];
    rle_t ra, rb, ru, rs[2];
    static const char *ra_rows[4] = {"1100", "1100", "0000", "0000"}, *rb_rows[4] = {"0000", "0110", "0110", "0000"};
    uint32_t i;
    rr_picture(a, 4, 4, ra_rows);
    rr_picture(b, 4, 4, rb_rows);
    ra = rr_enc(a, 4, 4);
    rb = rr_enc(b, 4, 4);
    rr_bbox_is("10 A", 4, &ra, 0, 0, 2, 2);
    for (i = 0; i < 16; ++i) u[i] = (uint8_t)(a[i] | b[i]);
    ru = rr_enc(u, 4, 4);
    rr_bbox_is("10 union by pixels", 4, &ru, 0, 0, 3, 3);
    rs[0] = ra;
    rs[1] = rb;
    {
        rle_t m;
        RR_CHECK(rle_merge(&m, rs, 2) == 0, "10 merge refused");
        rr_bbox_is("10 union by merge", 4, &m, 0, 0, 3, 3);
        rle_free(&m);
    }
    rle_free(&ra);
    rle_free(&rb);
    rle_free(&ru);
    // the 6x2 mask with ones at column 0 rows 4-5 and column 1 rows 0-1: the bytes 000011 110000, counts [4,4,4]: the single
    // 1-run crosses the column boundary, so the box takes all rows: [0,0,2,6]
    {
        uint8_t m[12] = {0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0};
        rle_t r = rr_enc(m, 6, 2);
        EXPECT_COUNTS("10 crossing counts", r, 4, 4, 4);
        rr_bbox_is("10 crossing", 6, &r, 0, 0, 2, 6);
        rle_free(&r);
    }
    {
        uint8_t z[48], f[48], p[48];
        rle_t r;
        memset(z, 0, sizeof z);
        memset(f, 1, sizeof f);
        memset(p, 0, sizeof p);
        p[7 * 6 + 5] = 1;   // the last column, the last row
        r = rr_enc(z, 6, 8);
        rr_bbox_is("10 empty", 6, &r, 0, 0, 0, 0);
        rle_free(&r);
        r = rr_enc(f, 6, 8);
        rr_bbox_is("10 full", 6, &r, 0, 0, 8, 6);
        rle_free(&r);
        r = rr_enc(p, 6, 8);
        rr_bbox_is("10 last pixel", 6, &r, 7, 5, 1, 1);
        rle_free(&r);
    }
}

// ---------------------------------------------------------------- 11 merge
static void rr_merge(void)
{
    static const uint32_t ca[] = {0, 2, 2, 2, 10}, cb[] = {5, 2, 2, 2, 5};
    rle_t rs[2], m;
    // A: rows 0-1 of columns 0-1; B: rows 1-2 of columns 1-2 (4x4). Union pixels 0,1,4,5,6,9,10 (index x*4+y).
    rs[0] = rr_view(4, 4, ca, 5);
    rs[1] = rr_view(4, 4, cb, 5);
    RR_CHECK(rle_merge(&m, rs, 2) == 0, "11 merge refused");
    EXPECT_COUNTS("11 union", m, 0, 2, 2, 3, 2, 2, 5);
    RR_CHECK(rle_area(m.cnts, m.m) == 7, "11 union area %llu", (unsigned long long)rle_area(m.cnts, m.m));
    rr_bbox_is("11 union bbox", 4, &m, 0, 0, 3, 3);
    RR_CHECK(m.h == 4 && m.w == 4, "11 union size");
    rle_free(&m);
    // the polygons (0,0)..(2,2) and (4,3)..(6,5) on 6x8: oracle
    {
        static const double p1[] = {0, 0, 2, 0, 2, 2, 0, 2}, p2[] = {4, 3, 6, 3, 6, 5, 4, 5};
        rle_t q[2];
        q[0] = rr_poly("11 polygon 1", p1, 4, 6, 8);
        q[1] = rr_poly("11 polygon 2", p2, 4, 6, 8);
        RR_CHECK(rle_merge(&m, q, 2) == 0, "11 polygon merge refused");
        EXPECT_COUNTS("11 two polygons", m, 0, 2, 4, 2, 19, 2, 4, 2, 13);
        rle_free(&m);
        // one RLE is copied (a distinct buffer with the same counts)
        RR_CHECK(rle_merge(&m, q, 1) == 0, "11 merge of one refused");
        RR_CHECK(rr_counts_equal(&m, q[0].cnts, q[0].m) && m.cnts != q[0].cnts && m.h == 6 && m.w == 8, "11 one RLE is not copied");
        rle_free(&m);
        rle_free(&q[0]);
        rle_free(&q[1]);
    }
    // three: a union is associative
    {
        static const uint32_t c1[] = {0, 1, 15}, c2[] = {4, 1, 11}, c3[] = {15, 1};
        rle_t t[3];
        t[0] = rr_view(4, 4, c1, 3);
        t[1] = rr_view(4, 4, c2, 3);
        t[2] = rr_view(4, 4, c3, 2);
        RR_CHECK(rle_merge(&m, t, 3) == 0, "11 merge of three refused");
        EXPECT_COUNTS("11 union of three single pixels", m, 0, 1, 3, 1, 10, 1);   // pixels 0, 4, 15: runs 0 | 1 | 3 | 1 | 10 | 1
        rle_free(&m);
    }
    // n = 0 and a size mismatch are refused
    {
        rle_t x[2];
        memset(&m, 0, sizeof m);
        RR_CHECK(rle_merge(&m, rs, 0) == -1, "11 merge of none accepted");
        x[0] = rr_view(4, 4, ca, 5);
        x[1] = rr_view(2, 8, cb, 5);
        RR_CHECK(rle_merge(&m, x, 2) == -1, "11 merge of two sizes accepted");
        x[1] = rr_view(4, 5, cb, 5);
        RR_CHECK(rle_merge(&m, x, 2) == -1, "11 merge of two widths accepted");
    }
}

// ---------------------------------------------------------------- 12 iou
static void rr_iou(void)
{
    static const char *a4[4] = {"1100", "1100", "0000", "0000"}, *b4[4] = {"0000", "0110", "0110", "0000"};
    static const char *a6[6] = {"11100000", "11100000", "00000000", "00000000", "00000000", "00000000"};
    static const char *far6[6] = {"00000110", "00000110", "00000000", "00000000", "00000000", "00000000"};
    uint8_t A[16], B[16], A6[48], F6[48], FULL[48], ZERO[48], Z4[16];
    rle_t ra, rb, r6, rf, rfull, rz, rz4;
    double v;
    rr_picture(A, 4, 4, a4);
    rr_picture(B, 4, 4, b4);
    rr_picture(A6, 6, 8, a6);
    rr_picture(F6, 6, 8, far6);
    memset(FULL, 1, sizeof FULL);
    memset(ZERO, 0, sizeof ZERO);
    memset(Z4, 0, sizeof Z4);
    ra = rr_enc(A, 4, 4);
    rb = rr_enc(B, 4, 4);
    r6 = rr_enc(A6, 6, 8);
    rf = rr_enc(F6, 6, 8);
    rfull = rr_enc(FULL, 6, 8);
    rz = rr_enc(ZERO, 6, 8);
    rz4 = rr_enc(Z4, 4, 4);
#define IOU_IS(name, d, g, crowd, want)                                                                                    \
    do {                                                                                                                  \
        double got_ = rle_iou((d), (g), (crowd));                                                                         \
        double dbb_[4], gbb_[4];                                                                                          \
        double got2_;                                                                                                     \
        rle_bbox((d)->h, (d)->cnts, (d)->m, dbb_);                                                                        \
        rle_bbox((g)->h, (g)->cnts, (g)->m, gbb_);                                                                        \
        got2_ = rle_iou_bb((d), dbb_, (g), gbb_, (crowd));                                                                \
        RR_CHECK(rr_finite(got_) && got_ == (want), "12 %s: %.17g, expected %.17g", name, got_, (double)(want));          \
        RR_CHECK(rr_finite(got2_) && got2_ == got_, "12 %s: rle_iou_bb %.17g differs from rle_iou %.17g", name, got2_, got_); \
    } while (0)
    // A and B share the pixel (1,1): 1 / (4 + 4 - 1)
    IOU_IS("A against B", &ra, &rb, 0, 1.0 / 7.0);
    // crowd gt B: the union is the dt's area 4: 1/4
    IOU_IS("dt A, gt B crowd", &ra, &rb, 1, 0.25);
    IOU_IS("identical", &ra, &ra, 0, 1.0);
    // dt A6 (6 pixels) inside gt full: crowd union = dt area 6 -> 6/6; dt full, gt A6 crowd: union = 48 -> 6/48
    IOU_IS("dt A, gt full, crowd", &r6, &rfull, 1, 1.0);
    IOU_IS("dt full, gt A, crowd", &rfull, &r6, 1, 0.125);
    IOU_IS("dt A, gt full", &r6, &rfull, 0, 0.125);
    // disjoint boxes: A6 columns 0-2, far6 columns 5-6
    IOU_IS("disjoint boxes", &r6, &rf, 0, 0.0);
    // touching boxes: column 0 and column 1 of the 6x8 image: the box intersection has width 0
    {
        static const uint32_t c0[] = {0, 6, 42}, c1[] = {6, 6, 36};
        rle_t d = rr_view(6, 8, c0, 3), g = rr_view(6, 8, c1, 3);
        IOU_IS("touching boxes", &d, &g, 0, 0.0);
        IOU_IS("touching boxes, crowd", &d, &g, 1, 0.0);
    }
    // an empty dt, an empty gt, both: 0 with and without crowd, never 0/0
    IOU_IS("empty dt", &rz, &r6, 0, 0.0);
    IOU_IS("empty dt, crowd", &rz, &r6, 1, 0.0);
    IOU_IS("empty gt", &r6, &rz, 0, 0.0);
    IOU_IS("empty gt, crowd", &r6, &rz, 1, 0.0);
    IOU_IS("empty both", &rz, &rz, 0, 0.0);
    IOU_IS("empty both, crowd", &rz, &rz, 1, 0.0);
    // the entry that takes the boxes may be given boxes that overlap although a mask is empty: still 0, never 0/0 (an empty union)
    {
        static const double bb[4] = {0, 0, 8, 6};
        double v0 = rle_iou_bb(&rz, bb, &rz, bb, 0), v1 = rle_iou_bb(&rz, bb, &r6, bb, 1), v2 = rle_iou_bb(&r6, bb, &rz, bb, 1);
        RR_CHECK(rr_finite(v0) && v0 == 0.0, "12 rle_iou_bb of two empty masks with overlapping boxes: %g", v0);
        RR_CHECK(rr_finite(v1) && v1 == 0.0, "12 rle_iou_bb of an empty dt, crowd, overlapping boxes: %g", v1);
        RR_CHECK(rr_finite(v2) && v2 == 0.0, "12 rle_iou_bb of an empty gt, crowd, overlapping boxes: %g", v2);
    }
    // another size: -1 when the boxes overlap (A on 4x4 against A6 on 6x8), 0 when they are disjoint
    IOU_IS("other size, boxes overlap", &ra, &r6, 0, -1.0);
    IOU_IS("other size, boxes overlap, crowd", &ra, &r6, 1, -1.0);
    {
        uint8_t p[16];
        rle_t rp;
        memset(p, 0, sizeof p);
        p[3 * 4 + 3] = 1;   // the pixel (3,3): box [3,3,1,1] against [0,0,3,2]
        rp = rr_enc(p, 4, 4);
        IOU_IS("other size, boxes disjoint", &rp, &r6, 0, 0.0);
        rle_free(&rp);
    }
    // the matrix: rows dt, columns gt, crowd per column
    {
        rle_t d[2], g[2];
        uint8_t crowd[2] = {0, 1};
        double out[4];
        d[0] = ra;
        d[1] = rb;
        g[0] = rb;
        g[1] = ra;
        rle_iou_matrix(d, 2, g, 2, crowd, out);
        RR_CHECK(out[0] == 1.0 / 7.0 && out[1] == 1.0 && out[2] == 1.0 && out[3] == 0.25, "12 matrix: %.17g %.17g %.17g %.17g", out[0], out[1], out[2], out[3]);
        rle_iou_matrix(d, 2, g, 2, NULL, out);
        RR_CHECK(out[0] == 1.0 / 7.0 && out[1] == 1.0 && out[2] == 1.0 && out[3] == 1.0 / 7.0, "12 matrix without crowd: %.17g %.17g %.17g %.17g", out[0], out[1], out[2], out[3]);
    }
    // two lists that do not add up to the same total: pycocotools never returns; here the walk stops (not a statement of the spec)
    {
        static const uint32_t s20[] = {10, 10}, s48[] = {24, 24};
        rle_t d = rr_view(4, 5, s20, 2), g = rr_view(4, 5, s48, 2);
        v = rle_iou(&d, &g, 0);
        RR_CHECK(rr_finite(v), "12 a pair that does not add up: %g", v);
    }
    // the same with boxes that overlap, so that the run walk is reached (the pair above returns at the box test), in both orders:
    // without the guard of rle_iou_bb and of rle_merge the walk never ends, and the alarm kills the test (a failure)
    {
        static const uint32_t s20[] = {0, 2, 18}, s6[] = {0, 3, 3};   // 4x5 = 20 pixels: the runs of 20 against the runs of 6
        int k;
        for (k = 0; k < 2; ++k) {
            rle_t d = rr_view(4, 5, k ? s6 : s20, 3), g = rr_view(4, 5, k ? s20 : s6, 3), mm, rs[2];
            int rc;
            alarm(20);
            v = rle_iou(&d, &g, 0);
            alarm(0);
            RR_CHECK(rr_finite(v) && v >= 0.0 && v <= 1.0, "12 unequal totals %d: rle_iou %g", k, v);
            rs[0] = d;
            rs[1] = g;
            alarm(20);
            rc = rle_merge(&mm, rs, 2);
            alarm(0);
            RR_CHECK(rc == 0 || rc == -1, "12 unequal totals %d: rle_merge returned %d", k, rc);
            if (rc == 0) rle_free(&mm);
        }
    }
    (void)v;
    rle_free(&ra);
    rle_free(&rb);
    rle_free(&r6);
    rle_free(&rf);
    rle_free(&rfull);
    rle_free(&rz);
    rle_free(&rz4);
}

// ---------------------------------------------------------------- 13 frbbox
static void rr_frbbox(void)
{
    rle_t r;
    const char *why = 0;
    {
        static const double bb[4] = {1, 1, 3, 2};
        RR_CHECK(rle_from_bbox(&r, bb, 6, 8, &why) == 0, "13 frbbox refused");
        EXPECT_COUNTS("13 frbbox [1,1,3,2]", r, 7, 2, 4, 2, 4, 2, 27);
        rle_free(&r);
    }
    {
        static const double bb[4] = {1.5, 1.5, 2, 2};
        RR_CHECK(rle_from_bbox(&r, bb, 6, 8, &why) == 0, "13 frbbox refused");
        EXPECT_COUNTS("13 frbbox [1.5,1.5,2,2]", r, 14, 2, 4, 2, 26);
        rle_free(&r);
    }
    {
        static const double bb[4] = {1, 1, 0, 2};
        RR_CHECK(rle_from_bbox(&r, bb, 6, 8, &why) == 0, "13 frbbox width 0 refused");
        EXPECT_COUNTS("13 frbbox width 0", r, 48);
        rle_free(&r);
    }
    {
        static const double bb[4] = {1, 1, 3, 2};
        why = 0;
        RR_CHECK(rle_from_bbox(&r, bb, 0, 8, &why) == -1 && why, "13 frbbox on h = 0 accepted");
    }
}

// ---------------------------------------------------------------- 14 limits
static void rr_limits(void)
{
    rle_t r;
    const char *why;
    double nan_ = rr_from_bits(0x7ff8000000000000ULL), inf_ = rr_from_bits(0x7ff0000000000000ULL);
    {
        double xy[6] = {0, 0, 1048577.0, 0, 0, 1};
        why = 0;
        RR_CHECK(rle_from_poly(&r, xy, 3, 100, 100, &why) == -1 && why, "14 coordinate 2^20+1 accepted");
        xy[2] = -1048577.0;
        why = 0;
        RR_CHECK(rle_from_poly(&r, xy, 3, 100, 100, &why) == -1 && why, "14 coordinate -(2^20+1) accepted");
        xy[2] = nan_;
        why = 0;
        RR_CHECK(rle_from_poly(&r, xy, 3, 100, 100, &why) == -1 && why && strstr(why, "finite"), "14 NaN coordinate accepted, or its reason does not say it is not finite");
        xy[2] = inf_;
        why = 0;
        RR_CHECK(rle_from_poly(&r, xy, 3, 100, 100, &why) == -1 && why && strstr(why, "finite"), "14 infinite coordinate accepted, or its reason does not say it is not finite");
        xy[2] = -inf_;
        why = 0;
        RR_CHECK(rle_from_poly(&r, xy, 3, 100, 100, &why) == -1 && why && strstr(why, "finite"), "14 -infinity accepted, or its reason does not say it is not finite");
    }
    {
        // a 4-point square of side 10^6: the coordinates pass, the walk is 4 * (5*10^6 + 1) = 2*10^7 > 2^24
        double sq[8] = {0, 0, 1e6, 0, 1e6, 1e6, 0, 1e6};
        why = 0;
        RR_CHECK(rle_from_poly(&r, sq, 4, 100, 100, &why) == -1 && why, "14 a walk over 2^24 accepted");
    }
    {
        double xy[6] = {0, 0, 1, 0, 0, 1};
        why = 0;
        RR_CHECK(rle_from_poly(&r, xy, 3, 65536, 32768, &why) == -1 && why, "14 h*w = 2^31 accepted");
        why = 0;
        RR_CHECK(rle_from_poly(&r, xy, 3, 0, 5, &why) == -1 && why, "14 h = 0 accepted");
        why = 0;
        RR_CHECK(rle_from_poly(&r, xy, 3, 5, 0, &why) == -1 && why, "14 w = 0 accepted");
    }
    {
        // a coordinate of exactly 2^20, and a walk below 2^24: the triangle (0,0),(2^20,0),(2^20,1) on 100x100
        double xy[6] = {0, 0, 1048576.0, 0, 1048576.0, 1};
        why = 0;
        if (rle_from_poly(&r, xy, 3, 100, 100, &why) == 0) {
            RR_CHECK(r.h == 100 && r.w == 100 && r.m >= 1, "14 the triangle of 2^20 gave a bad mask");
            rle_free(&r);
        } else {
            RR_CHECK(0, "14 the triangle of 2^20 was refused: %s", why ? why : "");
        }
    }
    {
        // the h*w limit itself: 2^31-1 pixels is accepted for a polygon that covers nothing (a 1-point polygon on 46340 x 46341)
        double xy[2] = {1, 1};
        why = 0;
        RR_CHECK(rle_from_poly(&r, xy, 1, 46340, 46341, &why) == 0, "14 h*w just below 2^31 refused: %s", why ? why : "");
        EXPECT_COUNTS("14 big empty image", r, 2147441940u);
        rle_free(&r);
    }
}

// ---------------------------------------------------------------- 15 check
static void rr_check(void)
{
    static const uint32_t ok1[] = {0, 48}, ok2[] = {48}, ok3[] = {7, 2, 4, 2, 4, 2, 27}, zero_at_1[] = {5, 0, 43}, zero_at_end[] = {10, 38, 0}, plus1[] = {7, 2, 4, 2, 4, 2, 28},
                          minus1[] = {7, 2, 4, 2, 4, 2, 26};
    rle_t r;
    const char *why;
    r = rr_view(6, 8, ok1, 2);
    why = 0;
    RR_CHECK(rle_check(&r, &why) == 0, "15 [0,h*w] refused: %s", why ? why : "");
    r = rr_view(6, 8, ok2, 1);
    RR_CHECK(rle_check(&r, &why) == 0, "15 [h*w] refused");
    r = rr_view(6, 8, ok3, 7);
    RR_CHECK(rle_check(&r, &why) == 0, "15 a canonical list refused");
    r = rr_view(6, 8, ok1, 0);
    why = 0;
    RR_CHECK(rle_check(&r, &why) == -1 && why, "15 m = 0 accepted");
    r = rr_view(6, 8, zero_at_1, 3);
    why = 0;
    RR_CHECK(rle_check(&r, &why) == -1 && why, "15 a zero count at index 1 accepted");
    r = rr_view(6, 8, zero_at_end, 3);
    why = 0;
    RR_CHECK(rle_check(&r, &why) == -1 && why, "15 a zero count at the end accepted");
    r = rr_view(6, 8, plus1, 7);
    why = 0;
    RR_CHECK(rle_check(&r, &why) == -1 && why, "15 a sum of h*w+1 accepted");
    r = rr_view(6, 8, minus1, 7);
    why = 0;
    RR_CHECK(rle_check(&r, &why) == -1 && why, "15 a sum of h*w-1 accepted");
    r = rr_view(0, 8, ok2, 1);
    why = 0;
    RR_CHECK(rle_check(&r, &why) == -1 && why, "15 h = 0 accepted");
    r = rr_view(6, 0, ok2, 1);
    why = 0;
    RR_CHECK(rle_check(&r, &why) == -1 && why, "15 w = 0 accepted");
    {
        // counts that add up to h*w = 0 do not make a mask of an image with no pixel
        static const uint32_t none[] = {0};
        r = rr_view(0, 8, none, 1);
        why = 0;
        RR_CHECK(rle_check(&r, &why) == -1 && why && strstr(why, "no pixel"), "15 h = 0 with counts [0] accepted");
        r = rr_view(6, 0, none, 1);
        why = 0;
        RR_CHECK(rle_check(&r, &why) == -1 && why && strstr(why, "no pixel"), "15 w = 0 with counts [0] accepted");
    }
    {
        static const uint32_t big[] = {0x80000000u};
        r = rr_view(65536, 32768, big, 1);
        why = 0;
        RR_CHECK(rle_check(&r, &why) == -1 && why, "15 h*w = 2^31 accepted");
    }
}

int main(void)
{
    printf("encode\n");
    rr_encode();
    printf("string\n");
    rr_string();
    printf("string_refused\n");
    rr_string_refused();
    printf("poly_rect\n");
    rr_poly_rect();
    printf("poly_triangle\n");
    rr_poly_triangle();
    printf("poly_clip\n");
    rr_poly_clip();
    printf("poly_closing\n");
    rr_poly_closing();
    printf("poly_degenerate\n");
    rr_poly_degenerate();
    printf("poly_fma\n");
    rr_poly_fma();
    printf("bbox\n");
    rr_bbox();
    printf("merge\n");
    rr_merge();
    printf("iou\n");
    rr_iou();
    printf("frbbox\n");
    rr_frbbox();
    printf("limits\n");
    rr_limits();
    printf("check\n");
    rr_check();
    if (rr_fails) {
        printf("rleref: FAIL (%d of %d checks)\n", rr_fails, rr_checks);
        return 1;
    }
    printf("rleref: PASS (%d checks)\n", rr_checks);
    return 0;
}
