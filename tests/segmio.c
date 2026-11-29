// Mask AP (src/map.c): the readers. The ground-truth TSV version 2 (the segmentation field: polygons, uncompressed counts,
// compressed string) and the detections JSON for MAP_SEGM (a segmentation object, an optional bbox), every acceptance and
// every refusal. Statements 38-44 of .planmcp/spec-m2c1-segm-ap.md.
//
//   38 roundtrip        tests/golden/segm_roundtrip.tsv (tools/coco2tsv.py --segm on segm_roundtrip.json) read back: every field,
//                       the stored runs and bounding box of every mask, against constants worked out by hand
//   39 tsv2_refused     one row per refusal: the bytes, the reason, and the offset of the offending byte, marked with '@'
//   40 json_segm_accepted  mask mode and box mode objects, escapes, key order, extra keys, whitespace, depth 32
//   41 json_segm_refused   the same kind of rows for the segmentation reader
//   42 bbox_reader      map_dets_parse is the box reader: it requires bbox and skips a segmentation of any shape
//   43 sweep            every proper prefix is refused; one byte substituted at every offset never overreads
//   44 limits           map_limit_runs and map_limit_dets lowered: a file one over is refused, nothing leaks
//
// Buffers are exact-size malloc blocks, so an overread shows under AddressSanitizer. A row's '@' marks the byte before which
// the message must put its offset; it is removed before the parse.
#include "map.h"
#include "rle.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int si_checks, si_fails;

#define SI_CHECK(cond, ...)                \
    do {                                   \
        ++si_checks;                       \
        if (!(cond)) {                     \
            ++si_fails;                    \
            printf("  FAIL ");             \
            printf(__VA_ARGS__);           \
            printf("\n");                  \
        }                                  \
    } while (0)

// Non-finite by exponent bits of a value read back from a volatile object: -Ofast on Apple clang assumes that a double
// that is later used in arithmetic is never NaN or infinite, and folds a test on the bits of that very value to "finite".
static int si_finite(double x)
{
    volatile double v = x;
    double w = v;
    uint64_t b;
    memcpy(&b, &w, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

// an exact-size malloc copy
static char *si_dup(const char *s, size_t n)
{
    char *b = malloc(n ? n : 1);
    if (n) memcpy(b, s, n);
    return b;
}

// remove the first '@' of s[0..n): returns the new length and its offset
static size_t si_strip(const char *s, size_t n, char **out, size_t *off)
{
    const char *at = memchr(s, '@', n);
    char *b;
    if (!at) {
        *off = (size_t)-1;
        *out = si_dup(s, n);
        return n;
    }
    *off = (size_t)(at - s);
    b = malloc(n);
    memcpy(b, s, *off);
    memcpy(b + *off, at + 1, n - *off - 1);
    *out = b;
    return n - 1;
}

typedef struct {
    const char *text;
    size_t len;
    const char *reason;
} row;

#define ROW(lit, reason) {lit, sizeof(lit) - 1, reason}

// kind: 0 TSV, 1 JSON for MAP_SEGM, 2 JSON for MAP_BBOX
static void si_refused(int kind, const row *r, int idx, const char *tag)
{
    char *buf, err[512], want[64];
    size_t off, n;
    void *out = (void *)1;
    int rc;
    const char *name = kind ? "t.json" : "t.tsv";
    n = si_strip(r->text, r->len, &buf, &off);
    err[0] = 0;
    if (kind == 1) rc = map_dets_parse_ex(name, buf, n, MAP_SEGM, (map_dets **)&out, err, sizeof err);
    else if (kind == 2) rc = map_dets_parse(name, buf, n, (map_dets **)&out, err, sizeof err);
    else rc = map_gt_parse(name, buf, n, (map_gt **)&out, err, sizeof err);
    SI_CHECK(rc == -1, "%s row %d (%s): accepted", tag, idx, r->reason);
    SI_CHECK(rc != 0 || out == 0, "%s row %d: a refusal left a result", tag, idx);
    if (rc == 0) {
        if (kind) map_dets_free((map_dets *)out);
        else map_gt_free((map_gt *)out);
    } else {
        SI_CHECK(out == 0, "%s row %d: *out not cleared on a refusal", tag, idx);
        if (off == (size_t)-1) {
            SI_CHECK(0, "%s row %d: no '@' marker", tag, idx);
        } else {
            snprintf(want, sizeof want, "%s: byte %zu: ", name, off);
            SI_CHECK(strncmp(err, want, strlen(want)) == 0, "%s row %d (%s): message '%s', expected it to start '%s'", tag, idx, r->reason, err, want);
        }
        SI_CHECK(strstr(err, r->reason) != 0, "%s row %d: message '%s' lacks '%s'", tag, idx, err, r->reason);
    }
    free(buf);
}

// ---------------------------------------------------------------- 38 roundtrip
static void si_roundtrip(void)
{
    // the hand constants of tools/gen_segm_golden.py ROUNDTRIP (which also proves them against pycocotools)
    static const uint32_t r0[] = {7, 2, 1, 2, 1, 2, 1, 2, 12, 2, 4, 2, 10}, r1[] = {0, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 11}, r2[] = {12, 12, 24},
                                 r3[] = {0, 5, 55};
    static const struct {
        int img, cat;
        double box[4], area;
        int crowd;
        uint32_t h, w;
        const uint32_t *runs;
        size_t m;
        double mbb[4];
    } want[4] = {
        {7, 18, {1.0, 0.0, 6.0, 6.0}, 16.0, 0, 6, 8, r0, 13, {1, 0, 6, 6}},
        {3, 1, {0.5, 0.25, 9.5, 3.75}, 40.5, 0, 5, 12, r1, 21, {0, 0, 10, 4}},
        {7, 18, {2.0, 0.0, 2.0, 6.0}, 12.0, 1, 6, 8, r2, 3, {2, 0, 2, 6}},
        {3, 1, {0.0, 0.0, 1.0, 5.0}, 5.0, 0, 5, 12, r3, 3, {0, 0, 1, 5}},
    };
    map_gt *g = 0;
    char err[512];
    int ni, nc, na, i, k;
    if (map_gt_read("tests/golden/segm_roundtrip.tsv", &g, err, sizeof err)) {
        SI_CHECK(0, "roundtrip: %s", err);
        return;
    }
    SI_CHECK(map_gt_version(g) == 2, "roundtrip: version %d", map_gt_version(g));
    map_gt_counts(g, &ni, &nc, &na);
    SI_CHECK(ni == 2 && nc == 2 && na == 4, "roundtrip: counts %d %d %d", ni, nc, na);
    for (i = 0; i < na && i < 4; ++i) {
        int img, cat, crowd;
        double box[4], area, mbb[4];
        uint32_t h = 0, w = 0;
        size_t m = 0;
        const uint32_t *runs = 0;
        map_gt_ann(g, i, &img, &cat, box, &area, &crowd);
        SI_CHECK(img == want[i].img && cat == want[i].cat && crowd == want[i].crowd, "roundtrip ann %d: ids %d %d crowd %d", i, img, cat, crowd);
        for (k = 0; k < 4; ++k) SI_CHECK(box[k] == want[i].box[k], "roundtrip ann %d: box[%d] is %.17g, expected %.17g", i, k, box[k], want[i].box[k]);
        SI_CHECK(area == want[i].area, "roundtrip ann %d: area %.17g", i, area);
        SI_CHECK(map_gt_mask(g, i, &h, &w, &m, &runs, mbb) == 0, "roundtrip ann %d: no mask", i);
        SI_CHECK(h == want[i].h && w == want[i].w, "roundtrip ann %d: mask size %ux%u, expected %ux%u", i, (unsigned)h, (unsigned)w, (unsigned)want[i].h, (unsigned)want[i].w);
        SI_CHECK(m == want[i].m && runs && memcmp(runs, want[i].runs, want[i].m * sizeof(uint32_t)) == 0, "roundtrip ann %d: stored runs differ (%zu of them)", i, m);
        for (k = 0; k < 4; ++k) SI_CHECK(mbb[k] == want[i].mbb[k], "roundtrip ann %d: mask bbox[%d] is %g, expected %g", i, k, mbb[k], want[i].mbb[k]);
    }
    map_gt_free(g);
    // a version 1 file has no masks
    if (map_gt_read("tests/golden/map_roundtrip.tsv", &g, err, sizeof err)) {
        SI_CHECK(0, "roundtrip v1: %s", err);
        return;
    }
    SI_CHECK(map_gt_version(g) == 1, "roundtrip v1: version %d", map_gt_version(g));
    SI_CHECK(map_gt_mask(g, 0, 0, 0, 0, 0, 0) == -1, "roundtrip v1: map_gt_mask gave a mask");
    map_gt_free(g);
}

// ---------------------------------------------------------------- 39 tsv2_refused
#define V2H "MAPGT\t2\t1\t1\t1\n"
#define IM "1\t8\t6\n"   // image 1: width 8, height 6
#define CT "1\n"
#define PRE "1\t1\t1.0\t1.0\t3.0\t2.0\t6.0\t0\t"
#define T2(seg) V2H IM CT PRE seg "\n"
#define PSQ "1.0,1.0,4.0,1.0,4.0,3.0"

static void si_tsv2_refused(void)
{
    static const row rows[] = {
        ROW("MAPGT\t@3\t1\t1\t1\n" IM CT PRE "P" PSQ "\n", "version"),
        ROW("MAPGT\t@2\t1\t1\t1\n" IM CT "1\t1\t1.0\t1.0\t3.0\t2.0\t6.0\t0\n", "version 2 needs 9 fields per annotation line, found 8"),
        ROW("MAPGT\t1\t1\t1\t1\n" IM CT "@" PRE "P" PSQ "\n", "annotation line needs 8 fields"),
        ROW(V2H IM CT "@" PRE "P" PSQ "\tx\n", "annotation line needs 9 fields"),
        ROW(V2H IM CT PRE "@\n", "segmentation is empty"),
        ROW(T2("@X1,2,3"), "unknown segmentation tag"),
        ROW(T2("@p" PSQ), "unknown segmentation tag"),
        // polygons: the count of numbers
        ROW(T2("P@1.0,2.0,3.0,4.0,5.0"), "at least 6 numbers, found 5"),
        ROW(T2("P@1.0,2.0,3.0,4.0,5.0,6.0,7.0"), "at least 6 numbers, found 7"),
        ROW(T2("P@1.0,2.0,3.0,4.0"), "at least 6 numbers, found 4"),
        ROW(T2("P" PSQ ";@1.0,2.0,3.0,4.0,5.0"), "at least 6 numbers, found 5"),
        ROW(T2("P" PSQ ";@;" PSQ), "polygon is empty"),
        ROW(T2("P" PSQ ";@"), "polygon is empty"),
        ROW(T2("P@;" PSQ), "polygon is empty"),
        // polygons: the reals
        ROW(T2("P1.0,@inf,4.0,1.0,4.0,3.0"), "not a number"),
        ROW(T2("P1.0,@nan,4.0,1.0,4.0,3.0"), "not a number"),
        ROW(T2("P1.0,@.5,4.0,1.0,4.0,3.0"), "not a number"),
        ROW(T2("P1.0,@5.,4.0,1.0,4.0,3.0"), "not a number"),
        ROW(T2("P1.0,@1e,4.0,1.0,4.0,3.0"), "not a number"),
        ROW(T2("P1.0,@+1,4.0,1.0,4.0,3.0"), "not a number"),
        ROW(T2("P1.0,@,4.0,1.0,4.0,3.0"), "not a number"),
        ROW(T2("P1.0,@1e999,4.0,1.0,4.0,3.0"), "not finite"),
        ROW(T2("P1.0,@1e-999,4.0,1.0,4.0,3.0"), "not finite"),
        ROW(T2("P1.0,@1048577.0,4.0,1.0,4.0,3.0"), "beyond"),
        ROW(T2("P1.0,@-1048577.0,4.0,1.0,4.0,3.0"), "beyond"),
        ROW(T2("P1.0,@1e7,4.0,1.0,4.0,3.0"), "beyond"),
        // a walk over 2^24 points: a square of side 10^6 (every coordinate passes)
        ROW(T2("P@0.0,0.0,1000000.0,0.0,1000000.0,1000000.0,0.0,1000000.0"), "walk"),
        // U: the size
        ROW(T2("U@5x8:40,8"), "differs from the image's"),
        ROW(T2("U@6x7:42,6"), "differs from the image's"),
        ROW(T2("U@8x6:48"), "differs from the image's"),
        ROW(T2("U@68:48"), "no 'x'"),
        ROW(T2("U6x@x8:48"), "width is not a canonical integer"),
        ROW(T2("U@06x8:48"), "height is not a canonical integer"),
        ROW(T2("U@x8:48"), "height is not a canonical integer"),
        ROW(T2("U6x@8"), "':'"),
        ROW(T2("U6x@:48"), "width is not a canonical integer"),
        ROW(T2("U@2147483648x8:48"), "height is not below 2^31"),
        ROW(T2("U6x@2147483648:48"), "width is not below 2^31"),
        // U: the counts
        ROW(T2("U6x8:@01,47"), "not a canonical integer"),
        ROW(T2("U6x8:@4294967296"), "below 2^32"),
        ROW(T2("U6x8:@-1,49"), "not a canonical integer"),
        ROW(T2("U6x8:@1.5"), "not a canonical integer"),
        ROW(T2("U6x8:@"), "counts list is empty"),
        ROW(T2("U6x8:1,@,47"), "not a canonical integer"),
        ROW(T2("U6x8:1,47,@"), "not a canonical integer"),
        ROW(T2("U6x8:@49"), "add up to h*w"),
        ROW(T2("U6x8:@47"), "add up to h*w"),
        ROW(T2("U6x8:@10,10,0,28"), "zero count"),
        ROW(T2("U6x8:@10,38,0"), "zero count"),
        // S: the string
        ROW(T2("S6x8:7@/"), "outside 48..111"),
        ROW(T2("S6x8:7@p"), "outside 48..111"),
        ROW(T2("S6x8:7@P"), "ends inside a group"),
        ROW(T2("S6x8:@PPPPPPP0"), "more than 7 groups"),
        ROW(T2("S6x8:111@N"), "below 0"),
        ROW(T2("S6x8:@oooooo7"), "above 2^32-1"),
        ROW(T2("S6x8:@7240"), "add up to h*w"),
        ROW(T2("S6x8:@"), "empty"),
        ROW(T2("S@5x8:40"), "differs from the image's"),
        // the second annotation line is the bad one: the offset is in the second line
        ROW("MAPGT\t2\t1\t1\t2\n" IM CT PRE "P" PSQ "\n" PRE "U6x8:@49\n", "add up to h*w"),
    };
    int i;
    for (i = 0; i < (int)(sizeof rows / sizeof rows[0]); ++i) si_refused(0, &rows[i], i, "tsv2");
    // the size 65536 x 32768 is 2^31 pixels: over the limit of a mask (the image line says width 32768, height 65536)
    {
        row r = ROW("MAPGT\t2\t1\t1\t1\n1\t32768\t65536\n1\n" PRE "U65536x32768:@2147483648\n", "2^31");
        si_refused(0, &r, 900, "tsv2");
        r = (row)ROW("MAPGT\t2\t1\t1\t1\n1\t32768\t65536\n1\n" PRE "P@1.0,1.0,4.0,1.0,4.0,3.0\n", "2^31");
        si_refused(0, &r, 901, "tsv2");
    }
    // counts that cannot fit the bytes after the header: NA*23 for version 2 (the 16 of version 1 would pass these 36 bytes), refused before any allocation
    {
        row r = ROW("@MAPGT\t2\t0\t0\t2\n" "1\t1\t1\t1\t1\t1\t1\t0\tP\n" "1\t1\t1\t1\t1\t1\t1\t0\tP\n", "cannot fit");
        si_refused(0, &r, 902, "tsv2");
        r = (row)ROW("@MAPGT\t2\t16777216\t65536\t67108864\n" "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "cannot fit");
        si_refused(0, &r, 903, "tsv2");
    }
    // the run pool: with the limit lowered to 10, 11 counts are refused at the 11th, 10 are accepted
    {
        size_t saved = map_limit_runs;
        row r1 = ROW(T2("U6x8:1,1,1,1,1,1,1,1,1,1,@38"), "run pool over the limit");
        row r2 = ROW(T2("@S6x8:1110000000U1"), "run pool over the limit");
        row r3 = ROW(T2("@P" PSQ), "run pool over the limit");
        char err[256];
        map_gt *g = 0;
        static const char ok10[] = T2("U6x8:1,1,1,1,1,1,1,1,1,39");
        char *b;
        map_limit_runs = 10;
        si_refused(0, &r1, 904, "tsv2");
        si_refused(0, &r2, 905, "tsv2");
        map_limit_runs = 2;   // the rectangle of PSQ has 7 counts
        si_refused(0, &r3, 906, "tsv2");
        map_limit_runs = 10;
        b = si_dup(ok10, sizeof ok10 - 1);
        SI_CHECK(map_gt_parse("ok.tsv", b, sizeof ok10 - 1, &g, err, sizeof err) == 0, "tsv2: 10 counts with a limit of 10: %s", err);
        map_gt_free(g);
        free(b);
        map_limit_runs = saved;
    }
    // more than map_limit_polys polygons: the third is refused when the limit is 2, reported at its start
    {
        int saved = map_limit_polys;
        row r = ROW(T2("P" PSQ ";" PSQ ";@" PSQ), "more than 2 polygons");
        map_limit_polys = 2;
        si_refused(0, &r, 907, "tsv2");
        map_limit_polys = saved;
    }
    // a polygon of 2^20 + 2 numbers (the limit is 2^20), reported at the start of the polygon
    {
        size_t n = (size_t)(1 << 20) + 2, i2, pos = 0;
        size_t cap = sizeof V2H + sizeof IM + sizeof CT + sizeof PRE + 2 * n + 16;
        char *t = malloc(cap);
        row r;
        pos += (size_t)snprintf(t + pos, cap - pos, "%s%s%s%sP@", V2H, IM, CT, PRE);
        for (i2 = 0; i2 < n; ++i2) pos += (size_t)snprintf(t + pos, cap - pos, i2 ? ",0" : "0");
        pos += (size_t)snprintf(t + pos, cap - pos, "\n");
        r.text = t;
        r.len = pos;
        r.reason = "more than 1048576 numbers";
        si_refused(0, &r, 908, "tsv2");
        free(t);
    }
    // accepted: a coordinate of exactly 2^20 (the polygon is a thin triangle, its walk is under 2^24) and tags in every position
    {
        static const char ok[] = "MAPGT\t2\t1\t1\t3\n" IM CT PRE "P" "0.0,0.0,1048576.0,0.0,1048576.0,1.0" "\n" PRE "U6x8:48\n" PRE "S6x8:0`1";
        char err[256];
        map_gt *g = 0;
        char *b = si_dup(ok, sizeof ok - 1);
        // (the last line has no LF: refused; with the LF and a valid string it is accepted)
        SI_CHECK(map_gt_parse("ok.tsv", b, sizeof ok - 1, &g, err, sizeof err) == -1, "tsv2: a file without the final LF was accepted");
        free(b);
    }
    {
        static const char ok[] = "MAPGT\t2\t1\t1\t3\n" IM CT PRE "P" "0.0,0.0,1048576.0,0.0,1048576.0,1.0" "\n" PRE "U6x8:48\n" PRE "S6x8:0`1\n";
        char err[256];
        map_gt *g = 0;
        char *b = si_dup(ok, sizeof ok - 1);
        int rc = map_gt_parse("ok.tsv", b, sizeof ok - 1, &g, err, sizeof err);
        SI_CHECK(rc == 0, "tsv2: a coordinate of exactly 2^20 / a string: %s", err);
        if (rc == 0) {
            uint32_t h, w;
            size_t m;
            const uint32_t *runs;
            double bb[4];
            SI_CHECK(map_gt_mask(g, 2, &h, &w, &m, &runs, bb) == 0 && m == 2 && runs[0] == 0 && runs[1] == 48, "tsv2: S6x8:0`1 did not read [0,48]");
            SI_CHECK(map_gt_mask(g, 1, &h, &w, &m, &runs, bb) == 0 && m == 1 && runs[0] == 48 && bb[2] == 0, "tsv2: U6x8:48 did not read [48]");
            map_gt_free(g);
        }
        free(b);
    }
}

// ---------------------------------------------------------------- 40 json_segm_accepted
typedef struct {
    int img, cat;
    double score;
    int has_mask;
    uint32_t h, w;
    size_t m;
    uint32_t runs[8];
    double mbb[4];
    double area;
    double bbox[4];
} want_seg;

static void si_accepted(const char *what, const char *text, size_t len, int n, int box_mode, const want_seg *w)
{
    char *buf = si_dup(text, len), err[512];
    map_dets *d = 0;
    int i, k;
    if (map_dets_parse_ex("a.json", buf, len, MAP_SEGM, &d, err, sizeof err)) {
        SI_CHECK(0, "json_segm_accepted %s: refused: %s", what, err);
        free(buf);
        return;
    }
    SI_CHECK(map_dets_count(d) == n, "json_segm_accepted %s: %d detections, expected %d", what, map_dets_count(d), n);
    SI_CHECK(map_dets_box_mode(d) == box_mode, "json_segm_accepted %s: box mode %d, expected %d", what, map_dets_box_mode(d), box_mode);
    for (i = 0; i < n && i < map_dets_count(d); ++i) {
        int img, cat, rc;
        double b[4], s, mbb[4], area = -1;
        uint32_t h = 0, wd = 0;
        size_t m = 0;
        const uint32_t *runs = 0;
        map_dets_get(d, i, &img, &cat, b, &s);
        SI_CHECK(img == w[i].img && cat == w[i].cat, "json_segm_accepted %s det %d: ids %d %d, expected %d %d", what, i, img, cat, w[i].img, w[i].cat);
        SI_CHECK(si_finite(s) && s == w[i].score, "json_segm_accepted %s det %d: score %.17g", what, i, s);
        for (k = 0; k < 4; ++k) SI_CHECK(b[k] == w[i].bbox[k], "json_segm_accepted %s det %d: bbox[%d] %g, expected %g", what, i, k, b[k], w[i].bbox[k]);
        rc = map_dets_mask(d, i, &h, &wd, &m, &runs, mbb, &area);
        SI_CHECK(area == w[i].area, "json_segm_accepted %s det %d: area %g, expected %g", what, i, area, w[i].area);
        if (!w[i].has_mask) {
            SI_CHECK(rc == -1, "json_segm_accepted %s det %d: a mask where there is none", what, i);
            continue;
        }
        SI_CHECK(rc == 0, "json_segm_accepted %s det %d: no mask", what, i);
        if (rc) continue;
        SI_CHECK(h == w[i].h && wd == w[i].w, "json_segm_accepted %s det %d: size %ux%u, expected %ux%u", what, i, (unsigned)h, (unsigned)wd, (unsigned)w[i].h, (unsigned)w[i].w);
        SI_CHECK(m == w[i].m && memcmp(runs, w[i].runs, w[i].m * sizeof(uint32_t)) == 0, "json_segm_accepted %s det %d: runs differ (%zu of them)", what, i, m);
        for (k = 0; k < 4; ++k) SI_CHECK(mbb[k] == w[i].mbb[k], "json_segm_accepted %s det %d: mask bbox[%d] %g, expected %g", what, i, k, mbb[k], w[i].mbb[k]);
    }
    map_dets_free(d);
    free(buf);
}

#define ACC(what, lit, n, box, ...)                         \
    do {                                                    \
        static const want_seg w_[] = {__VA_ARGS__};         \
        si_accepted(what, lit, sizeof(lit) - 1, n, box, w_); \
    } while (0)

#define DETS "{\"image_id\":1,\"category_id\":2,\"score\":0.5,\"segmentation\":"
#define Z4 {0, 0, 0, 0}

static void si_json_segm_accepted(void)
{
    static const want_seg none[1] = {{0, 0, 0, 0, 0, 0, 0, {0}, Z4, 0, Z4}};
    si_accepted("[]", "[]", 2, 0, 0, none);
    si_accepted("[ newline ]", "[\n]\n", 4, 0, 0, none);
    // [5,30,5,10,8] on a 58 x 1 image: the string 5n05\O3 (a backslash), area 30 + 10 = 40, the box of rows 5..49 of column 0
    ACC("string with \\\\", "[" DETS "{\"size\":[58,1],\"counts\":\"5n05\\\\O3\"}}]", 1, 0, {1, 2, 0.5, 1, 58, 1, 5, {5, 30, 5, 10, 8}, {0, 5, 1, 45}, 40, Z4});
    ACC("string with \\u005c", "[" DETS "{\"size\":[58,1],\"counts\":\"5n05\\u005cO3\"}}]", 1, 0, {1, 2, 0.5, 1, 58, 1, 5, {5, 30, 5, 10, 8}, {0, 5, 1, 45}, 40, Z4});
    // uncompressed counts: the rectangle (1,1)..(4,3) of 6x8, area 6
    ACC("uncompressed counts", "[" DETS "{\"size\":[6,8],\"counts\":[7,2,4,2,4,2,27]}}]", 1, 0, {1, 2, 0.5, 1, 6, 8, 7, {7, 2, 4, 2, 4, 2, 27}, {1, 1, 3, 2}, 6, Z4});
    // size after counts, extra keys inside segmentation and in the object, an empty bbox, size [6, 8.0]
    ACC("key order and extra keys",
        "[{\"x\":{\"a\":[1,{\"b\":null}]},\"image_id\":1,\"bbox\":[],\"segmentation\":{\"counts\":[7,2,4,2,4,2,27],\"note\":{\"q\":[[],{}]},\"size\":[6, 8.0],\"z\":true},"
        "\"category_id\":2,\"score\":0.5,\"y\":\"s\\n\"}]",
        1, 0, {1, 2, 0.5, 1, 6, 8, 7, {7, 2, 4, 2, 4, 2, 27}, {1, 1, 3, 2}, 6, Z4});
    // a non-square size is [h, w]: 3 rows, 5 columns: the empty mask [15]
    ACC("non-square", "[" DETS "{\"size\":[3,5],\"counts\":[15]}}]", 1, 0, {1, 2, 0.5, 1, 3, 5, 1, {15}, Z4, 0, Z4});
    // whitespace of every kind
    ACC("whitespace", "[\r\n\t{\r\n\t\t\"image_id\"\t:\t1\r\n\t,\"category_id\":2,\t\"score\"\r:0.5,\"segmentation\" : { \"size\" : [ 6 ,\n 8 ] , \"counts\" : [ 7 , 2,4,2,4,2,27 ] }\r\n}\r\n\t]\r\n", 1, 0,
        {1, 2, 0.5, 1, 6, 8, 7, {7, 2, 4, 2, 4, 2, 27}, {1, 1, 3, 2}, 6, Z4});
    // box mode: the first detection has a bbox; its area is bbox w*h whatever the mask is; a detection without a mask has the area of its bbox
    ACC("box mode",
        "[{\"image_id\":1,\"category_id\":2,\"bbox\":[1.5,2,3,4],\"score\":0.5,\"segmentation\":{\"size\":[6,8],\"counts\":[7,2,4,2,4,2,27]}},"
        "{\"image_id\":1,\"category_id\":2,\"bbox\":[0,0,10,5],\"score\":0.25}]",
        2, 1, {1, 2, 0.5, 1, 6, 8, 7, {7, 2, 4, 2, 4, 2, 27}, {1, 1, 3, 2}, 12, {1.5, 2, 3, 4}}, {1, 2, 0.25, 0, 0, 0, 0, {0}, Z4, 50, {0, 0, 10, 5}});
    // mask mode: the later bboxes are kept and ignored
    ACC("mask mode with later bboxes",
        "[{\"image_id\":1,\"category_id\":2,\"score\":0.5,\"segmentation\":{\"size\":[6,8],\"counts\":[7,2,4,2,4,2,27]}},"
        "{\"image_id\":1,\"category_id\":2,\"bbox\":[0,0,10,5],\"score\":0.25,\"segmentation\":{\"size\":[6,8],\"counts\":[48]}}]",
        2, 0, {1, 2, 0.5, 1, 6, 8, 7, {7, 2, 4, 2, 4, 2, 27}, {1, 1, 3, 2}, 6, Z4}, {1, 2, 0.25, 1, 6, 8, 1, {48}, Z4, 0, {0, 0, 10, 5}});
    // depth 32: the array, the detection, the segmentation object and 29 nested arrays
    {
        char text[512] = "[" DETS "{\"size\":[6,8],\"counts\":[48],\"deep\":";
        int i;
        static const want_seg w = {1, 2, 0.5, 1, 6, 8, 1, {48}, Z4, 0, Z4};
        for (i = 0; i < 29; ++i) strcat(text, "[");
        for (i = 0; i < 29; ++i) strcat(text, "]");
        strcat(text, "}}]");
        si_accepted("depth 32", text, strlen(text), 1, 0, &w);
    }
}

// ---------------------------------------------------------------- 41 json_segm_refused
#define SEGROW(seg) "[" DETS seg "}]"
#define OKSEG "{\"size\":[6,8],\"counts\":[7,2,4,2,4,2,27]}"
#define DETBOX "{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5,\"segmentation\":" OKSEG "}"

static void si_json_segm_refused(void)
{
    static const row rows[] = {
        ROW(SEGROW("@[[1,2,3,4,5,6]]"), "polygons"),
        ROW(SEGROW("@[]"), "polygons"),
        ROW(SEGROW("@null"), "must be an object"),
        ROW(SEGROW("@5"), "must be an object"),
        ROW(SEGROW("@\"abc\""), "must be an object"),
        ROW(SEGROW("@{\"counts\":[48]}"), "\"size\""),
        ROW(SEGROW("@{\"size\":[6,8]}"), "\"counts\""),
        ROW(SEGROW("@{}"), "\"size\""),
        ROW(SEGROW("{\"size\":[6@],\"counts\":[48]}"), "exactly 2 numbers, found 1"),
        ROW(SEGROW("{\"size\":[@],\"counts\":[48]}"), "exactly 2 numbers, found 0"),
        ROW(SEGROW("{\"size\":[6,8,@3],\"counts\":[48]}"), "found more"),
        ROW(SEGROW("{\"size\":[@0,8],\"counts\":[48]}"), "out of range"),
        ROW(SEGROW("{\"size\":[6,@-8],\"counts\":[48]}"), "out of range"),
        ROW(SEGROW("{\"size\":[@\"6\",8],\"counts\":[48]}"), "must be a number"),
        ROW(SEGROW("{\"size\":[6,@8.5],\"counts\":[48]}"), "must be an integral number"),
        ROW(SEGROW("{\"size\":[@2147483648,8],\"counts\":[48]}"), "out of range"),
        ROW(SEGROW("{\"size\":@6,\"counts\":[48]}"), "array of 2 integers"),
        ROW(SEGROW("{\"size\":@null,\"counts\":[48]}"), "array of 2 integers"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":@5}"), "must be a string or an array"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":@null}"), "must be a string or an array"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":@{}}"), "must be a string or an array"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":[48,@\"a\"]}"), "must be a number"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":[@-1,49]}"), "out of range"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":[@4294967296]}"), "out of range"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":[@1.5]}"), "must be an integral number"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":@[]}"), "no count"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":\"@\"}"), "empty"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":\"7@/\"}"), "outside 48..111"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":\"7@p\"}"), "outside 48..111"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":\"7@\\u00e9\"}"), "outside 48..111"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":\"7\\u0030@\\u00e9\"}"), "outside 48..111"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":\"7@P\"}"), "ends inside a group"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":\"@PPPPPPP0\"}"), "more than 7 groups"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":\"111@N\"}"), "below 0"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":\"@oooooo7\"}"), "above 2^32-1"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":@\"7240\"}"), "add up to h*w"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":@[48,1]}"), "add up to h*w"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":@[5,0,43]}"), "zero count"),
        ROW(SEGROW("{\"size\":[6,8],\"counts\":[48],@\"counts\":[48]}"), "repeated key \"counts\""),
        ROW(SEGROW("{\"size\":[6,8],@\"size\":[6,8],\"counts\":[48]}"), "repeated key \"size\""),
        ROW("[{\"image_id\":1,\"category_id\":2,\"score\":0.5,\"segmentation\":" OKSEG ",@\"segmentation\":" OKSEG "}]", "repeated key \"segmentation\""),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],@\"bbox\":[1,2,3,4],\"score\":0.5,\"segmentation\":" OKSEG "}]", "repeated key \"bbox\""),
        // the mode: the first detection decides
        ROW("[@{\"image_id\":1,\"category_id\":2,\"score\":0.5}]", "neither a bbox of 4 numbers"),
        ROW("[@{\"image_id\":1,\"category_id\":2,\"bbox\":[],\"score\":0.5}]", "neither a bbox of 4 numbers"),
        ROW("[" DETS OKSEG "},@{\"image_id\":1,\"category_id\":2,\"score\":0.5}]", "missing key \"segmentation\""),
        ROW("[" DETS OKSEG "},@{\"image_id\":1,\"category_id\":2,\"bbox\":[0,0,10,5],\"score\":0.5}]", "missing key \"segmentation\""),
        ROW("[" DETBOX ",@{\"image_id\":1,\"category_id\":2,\"score\":0.5,\"segmentation\":" OKSEG "}]", "missing key \"bbox\""),
        ROW("[" DETBOX ",@{\"image_id\":1,\"category_id\":2,\"bbox\":[],\"score\":0.5,\"segmentation\":" OKSEG "}]", "missing key \"bbox\""),
        ROW("[" DETBOX ",{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3@],\"score\":0.5}]", "exactly 4 numbers, found 3"),
        ROW("[" DETBOX ",{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4,@5],\"score\":0.5}]", "found more"),
        ROW("[@{\"category_id\":2,\"score\":0.5,\"segmentation\":" OKSEG "}]", "missing key \"image_id\""),
        ROW("[@{\"image_id\":1,\"score\":0.5,\"segmentation\":" OKSEG "}]", "missing key \"category_id\""),
        ROW("[@{\"image_id\":1,\"category_id\":2,\"segmentation\":" OKSEG "}]", "missing key \"score\""),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":@5,\"score\":0.5,\"segmentation\":" OKSEG "}]", "bbox must be an array"),
        ROW("[{\"image_id\":@\"1\",\"category_id\":2,\"score\":0.5,\"segmentation\":" OKSEG "}]", "image_id must be a number"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"score\":@\"a\",\"segmentation\":" OKSEG "}]", "score must be a number"),
        // the punctuation of the bbox, the size and the objects: the readers of the segm layout have their own copies of these tests
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1 @2,3,4],\"score\":0.5,\"segmentation\":" OKSEG "}]", "expected ',' or ']' in bbox"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4 @5],\"score\":0.5,\"segmentation\":" OKSEG "}]", "expected ',' or ']' in bbox"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,@],\"score\":0.5,\"segmentation\":" OKSEG "}]", "exactly 4 numbers, found 3"),
        ROW(SEGROW("{\"size\":[6 @8],\"counts\":[48]}"), "expected ',' or ']' in size"),
        ROW(SEGROW("{\"size\":[6,8 @9],\"counts\":[48]}"), "expected ',' or ']' in size"),
        ROW(SEGROW("{@1:2}"), "expected a string key"),
        ROW(SEGROW("{\"size\"@[6,8]}"), "expected ':' after a key"),
        ROW(SEGROW("{\"size\":[6,8],@}"), "expected a string key"),
        ROW(SEGROW("{\"size\":[6,8] @\"counts\":[48]}"), "expected ',' or '}'"),
        ROW("[{@1:2}]", "expected a string key"),
        ROW("[{\"image_id\"@1}]", "expected ':' after a key"),
        ROW("[{\"image_id\":1 @\"category_id\":2}]", "expected ',' or '}'"),
        // cut off inside a segmentation
        ROW("[" DETS "{\"size\":[6,8],\"counts\":\"72@", "unterminated string"),
        ROW("[" DETS "{\"size\":[6,8],\"counts\":[7,2@", "unterminated counts"),
        ROW("[" DETS "{\"size\":[6,@", "unterminated size"),
        ROW("[" DETS "{\"size\":[6,8],@", "unterminated object"),
    };
    int i;
    for (i = 0; i < (int)(sizeof rows / sizeof rows[0]); ++i) si_refused(1, &rows[i], i, "json_segm");
    // nesting: 30 nested arrays inside the segmentation object make depth 33 (the array, the detection, the object and 30): the 30th is refused
    {
        char text[512] = "[" DETS "{\"size\":[6,8],\"counts\":[48],\"deep\":";
        int i2;
        row r;
        for (i2 = 0; i2 < 29; ++i2) strcat(text, "[");
        strcat(text, "@[");
        for (i2 = 0; i2 < 30; ++i2) strcat(text, "]");
        strcat(text, "}}]");
        r.text = text;
        r.len = strlen(text);
        r.reason = "nesting deeper than 32";
        si_refused(1, &r, 1000, "json_segm");
    }
    // the run pool: counts arrays and strings over map_limit_runs
    {
        size_t saved = map_limit_runs;
        row a = ROW(SEGROW("{\"size\":[6,8],\"counts\":[1,1,1,1,1,@43]}"), "run pool over the limit");
        row b = ROW(SEGROW("{\"size\":[6,8],\"counts\":@\"724000g0\"}"), "run pool over the limit");
        map_limit_runs = 5;
        si_refused(1, &a, 1001, "json_segm");
        map_limit_runs = 2;
        si_refused(1, &b, 1002, "json_segm");
        map_limit_runs = saved;
        // a second detection that does not fit: the pool of the detections is bounded, not the pool of one object
        {
            row c = ROW("[" DETS "{\"size\":[6,8],\"counts\":[7,2,4,2,4,2,27]}}," DETS "{\"size\":[6,8],\"counts\":@[48,1]}}]", "run pool over the limit");
            c = (row)ROW("[" DETS "{\"size\":[6,8],\"counts\":[7,2,4,2,4,2,27]}}," DETS "{\"size\":[6,8],\"counts\":[7,2,4,2,4,2,@27]}}]", "run pool over the limit");
            map_limit_runs = 13;
            si_refused(1, &c, 1003, "json_segm");
            map_limit_runs = saved;
        }
    }
}

// ---------------------------------------------------------------- 42 bbox_reader
static void si_bbox_reader(void)
{
    char *buf, err[512];
    map_dets *d = 0;
    int rc;
    static const char t[] =
        "[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5,\"segmentation\":[[1.0,2.0,3.5,4.0,5,6],[]]},"
        "{\"image_id\":1,\"category_id\":2,\"bbox\":[5,6,7,8],\"score\":0.25,\"segmentation\":{\"size\":[1,2,3],\"counts\":{\"a\":null}}},"
        "{\"image_id\":1,\"category_id\":2,\"bbox\":[9,10,11,12],\"score\":0.125,\"segmentation\":{\"size\":[6,8],\"counts\":\"72/\"}}]";
    buf = si_dup(t, sizeof t - 1);
    rc = map_dets_parse("b.json", buf, sizeof t - 1, &d, err, sizeof err);
    SI_CHECK(rc == 0 && map_dets_count(d) == 3, "bbox_reader: segmentations are skipped: %s", err);
    if (rc == 0) {
        int img, cat;
        double bb[4], s;
        uint32_t h = 0, w = 0;
        double area = -1;
        map_dets_get(d, 2, &img, &cat, bb, &s);
        SI_CHECK(bb[0] == 9 && bb[3] == 12 && s == 0.125, "bbox_reader: det 2 read as %g %g %g", bb[0], bb[3], s);
        SI_CHECK(map_dets_mask(d, 0, &h, &w, 0, 0, 0, &area) == -1 && area == 12, "bbox_reader: a bbox read holds no mask (area %g)", area);
        SI_CHECK(map_dets_box_mode(d) == 0, "bbox_reader: box mode");
        map_dets_free(d);
    }
    free(buf);
    // it still requires bbox
    {
        row r = ROW("[@{\"image_id\":1,\"category_id\":2,\"score\":0.5,\"segmentation\":{\"size\":[6,8],\"counts\":[48]}}]", "missing key \"bbox\"");
        si_refused(2, &r, 0, "bbox_reader");
    }
}

// ---------------------------------------------------------------- 43 sweep
static void si_sweep(void)
{
    static const char tsv[] = "MAPGT\t2\t2\t1\t3\n7\t8\t6\n3\t12\t5\n18\n"
                              "7\t18\t1.0\t1.0\t3.0\t2.0\t6.0\t0\tP1.0,1.0,4.0,1.0,4.0,3.0,1.0,3.0\n"
                              "7\t18\t2.0\t0.0\t2.0\t6.0\t12.0\t1\tU6x8:12,12,24\n"
                              "3\t18\t0.0\t0.0\t1.0\t5.0\t5.0\t0\tS5x12:05g1\n";
    static const char json[] =
        "[{\"image_id\":1,\"category_id\":2,\"score\":0.5,\"bbox\":[],\"segmentation\":{\"size\":[6,8],\"counts\":[7,2,4,2,4,2,27]}},"
        "{\"image_id\":3.0,\"category_id\":1e1,\"score\":-1,\"bbox\":[1,2.5,3,4],\"segmentation\":{\"counts\":\"724000g0\",\"size\":[6,8],\"x\":[true,null]}}]";
    static const unsigned char subst[12] = {0x00, 0xff, '"', '\\', ',', '-', '\n', ':', ';', 'P', 'U', 'S'};
    size_t len, i, s;
    int pass;
    for (pass = 0; pass < 2; ++pass) {
        const char *src = pass ? json : tsv;
        len = pass ? sizeof json - 1 : sizeof tsv - 1;
        // the valid file parses
        {
            char *b = si_dup(src, len), err[256];
            void *out = 0;
            int rc = pass ? map_dets_parse_ex("s", b, len, MAP_SEGM, (map_dets **)&out, err, sizeof err) : map_gt_parse("s", b, len, (map_gt **)&out, err, sizeof err);
            SI_CHECK(rc == 0, "sweep: the valid %s was refused: %s", pass ? "JSON" : "TSV", err);
            if (rc == 0) {
                if (pass) map_dets_free(out);
                else map_gt_free(out);
            }
            free(b);
        }
        // every proper prefix is refused
        for (i = 0; i < len; ++i) {
            char *b = si_dup(src, i), err[256];
            void *out = 0;
            int rc = pass ? map_dets_parse_ex("p", b, i, MAP_SEGM, (map_dets **)&out, err, sizeof err) : map_gt_parse("p", b, i, (map_gt **)&out, err, sizeof err);
            SI_CHECK(rc == -1 && out == 0, "sweep: the %s prefix of %zu bytes was accepted", pass ? "JSON" : "TSV", i);
            if (rc == 0) {
                if (pass) map_dets_free(out);
                else map_gt_free(out);
            }
            free(b);
        }
        // one byte substituted at every offset
        for (i = 0; i < len; ++i) {
            for (s = 0; s < sizeof subst; ++s) {
                char *b = si_dup(src, len), err[256];
                void *out = 0;
                int rc;
                b[i] = (char)subst[s];
                rc = pass ? map_dets_parse_ex("m", b, len, MAP_SEGM, (map_dets **)&out, err, sizeof err) : map_gt_parse("m", b, len, (map_gt **)&out, err, sizeof err);
                if (rc == 0) {
                    if (pass) {
                        SI_CHECK(map_dets_count(out) == 2, "sweep: JSON byte %zu -> 0x%02x gave %d objects", i, subst[s], map_dets_count(out));
                        map_dets_free(out);
                    } else {
                        int ni, nc, na;
                        map_gt_counts(out, &ni, &nc, &na);
                        SI_CHECK(ni == 2 && nc == 1 && na == 3, "sweep: TSV byte %zu -> 0x%02x gave counts %d %d %d", i, subst[s], ni, nc, na);
                        map_gt_free(out);
                    }
                } else {
                    SI_CHECK(out == 0, "sweep: a refusal left a result");
                }
                free(b);
            }
        }
    }
}

// ---------------------------------------------------------------- 44 limits
static void si_limits(void)
{
    size_t saved_runs = map_limit_runs;
    int saved_dets = map_limit_dets;
    char err[256];
    map_gt *g = 0;
    map_dets *d = 0;
    // a file one run over map_limit_runs: the ground truth holds 7 + 3 + 3 = 13 counts
    {
        static const char tsv[] = "MAPGT\t2\t2\t1\t3\n7\t8\t6\n3\t12\t5\n18\n"
                                  "7\t18\t1.0\t1.0\t3.0\t2.0\t6.0\t0\tP1.0,1.0,4.0,1.0,4.0,3.0,1.0,3.0\n"
                                  "7\t18\t2.0\t0.0\t2.0\t6.0\t12.0\t1\tU6x8:12,12,24\n"
                                  "3\t18\t0.0\t0.0\t1.0\t5.0\t5.0\t0\tS5x12:05g1\n";
        char *b = si_dup(tsv, sizeof tsv - 1);
        map_limit_runs = 13;
        SI_CHECK(map_gt_parse("l.tsv", b, sizeof tsv - 1, &g, err, sizeof err) == 0, "limits: 13 runs with a limit of 13: %s", err);
        map_gt_free(g);
        g = 0;
        map_limit_runs = 12;
        SI_CHECK(map_gt_parse("l.tsv", b, sizeof tsv - 1, &g, err, sizeof err) == -1 && g == 0 && strstr(err, "run pool"), "limits: 13 runs with a limit of 12: '%s'", err);
        free(b);
    }
    // detections: 7 + 1 counts, one over a limit of 7
    {
        static const char json[] = "[" DETS "{\"size\":[6,8],\"counts\":[7,2,4,2,4,2,27]}}," DETS "{\"size\":[6,8],\"counts\":[48]}}]";
        char *b = si_dup(json, sizeof json - 1);
        map_limit_runs = 8;
        SI_CHECK(map_dets_parse_ex("l.json", b, sizeof json - 1, MAP_SEGM, &d, err, sizeof err) == 0, "limits: 8 counts with a limit of 8: %s", err);
        map_dets_free(d);
        d = 0;
        map_limit_runs = 7;
        SI_CHECK(map_dets_parse_ex("l.json", b, sizeof json - 1, MAP_SEGM, &d, err, sizeof err) == -1 && d == 0 && strstr(err, "run pool"), "limits: 8 counts with a limit of 7: '%s'", err);
        free(b);
    }
    map_limit_runs = saved_runs;
    // map_limit_dets: 3 objects with a limit of 2
    {
        static const char json[] = "[" DETS OKSEG "}," DETS OKSEG "}," DETS OKSEG "}]";
        char *b = si_dup(json, sizeof json - 1);
        map_limit_dets = 2;
        SI_CHECK(map_dets_parse_ex("l.json", b, sizeof json - 1, MAP_SEGM, &d, err, sizeof err) == -1 && d == 0 && strstr(err, "more than 2 detections"), "limits: 3 objects with a limit of 2: '%s'", err);
        map_limit_dets = 3;
        SI_CHECK(map_dets_parse_ex("l.json", b, sizeof json - 1, MAP_SEGM, &d, err, sizeof err) == 0 && map_dets_count(d) == 3, "limits: 3 objects with a limit of 3: %s", err);
        map_dets_free(d);
        free(b);
    }
    map_limit_dets = saved_dets;
}

int main(void)
{
    printf("roundtrip\n");
    si_roundtrip();
    printf("tsv2_refused\n");
    si_tsv2_refused();
    printf("json_segm_accepted\n");
    si_json_segm_accepted();
    printf("json_segm_refused\n");
    si_json_segm_refused();
    printf("bbox_reader\n");
    si_bbox_reader();
    printf("sweep\n");
    si_sweep();
    printf("limits\n");
    si_limits();
    if (si_fails) {
        printf("segmio: FAIL (%d of %d checks)\n", si_fails, si_checks);
        return 1;
    }
    printf("segmio: PASS (%d checks)\n", si_checks);
    return 0;
}
