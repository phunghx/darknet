// Mask AP (src/map.c, MAP_SEGM): hand cases whose answers are worked out on paper. The expected values were also run
// through pycocotools 2.0.11 when the cases were written (tools/gen_segm_golden.py --selftest re-proves them); no number
// here comes from src/map.c. Statements 24-37 of .planmcp/spec-m2c1-segm-ap.md.
//
// Every case is on a 100 x 100 image (id 1, category 1) with the ground truth polygon (10,10)..(60,60) (2500 pixels, area
// field 2500, a "medium" object) unless it says otherwise. The detection mask `sq` is the same square, `small` is
// (70,70)..(80,80) = 100 pixels. Detection masks are run lists ("counts" as an array), made here from rectangles by a
// run-length loop of this file, not by src/rle.c. Expected values are listed AP, AP50, AP75, APs, APm, APl, AR1, AR10, AR100,
// ARs, ARm, ARl.
//
// Comparators fail on a non-finite value first, by bit pattern (-Ofast lets the compiler assume isnan() is false).
#include "map.h"
#include "rle.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int sr_checks, sr_fails;

#define SR_CHECK(cond, ...)                \
    do {                                   \
        ++sr_checks;                       \
        if (!(cond)) {                     \
            ++sr_fails;                    \
            printf("  FAIL ");             \
            printf(__VA_ARGS__);           \
            printf("\n");                  \
        }                                  \
    } while (0)

// Non-finite by exponent bits of a value read back from a volatile object: -Ofast on Apple clang assumes that a double
// that is later used in arithmetic is never NaN or infinite, and folds a test on the bits of that very value to "finite".
static int sr_finite(double x)
{
    volatile double v = x;
    double w = v;
    uint64_t b;
    memcpy(&b, &w, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

// ---------------------------------------------------------------- masks as run lists (independent of src/rle.c)
typedef struct {
    int x0, y0, x1, y1;   // pixels [x0,x1) x [y0,y1)
} rect;

// the counts of the union of the rectangles on an h x w image, as the text of a JSON array
static char *sr_counts(const rect *rs, int nr, int h, int w)
{
    uint8_t *m = calloc((size_t)h * w, 1);
    size_t cap = 64 + (size_t)h * w * 4, n = 0;
    char *s = malloc(cap);
    int i, x, y;
    long run = 0;
    int cur = 0, first = 1;
    for (i = 0; i < nr; ++i) {
        for (x = rs[i].x0; x < rs[i].x1; ++x) {
            for (y = rs[i].y0; y < rs[i].y1; ++y) m[(size_t)x * h + y] = 1;
        }
    }
    n += (size_t)snprintf(s + n, cap - n, "[");
    for (i = 0; i < h * w; ++i) {
        if (m[i] != cur) {
            n += (size_t)snprintf(s + n, cap - n, "%s%ld", first ? "" : ",", run);
            first = 0;
            run = 0;
            cur = m[i];
        }
        ++run;
    }
    n += (size_t)snprintf(s + n, cap - n, "%s%ld]", first ? "" : ",", run);
    free(m);
    return s;
}

// {"size":[h,w],"counts":[...]} of the union of rectangles
static char *sr_mask(const rect *rs, int nr, int h, int w)
{
    char *c = sr_counts(rs, nr, h, w), *s = malloc(strlen(c) + 64);
    snprintf(s, strlen(c) + 64, "{\"size\":[%d,%d],\"counts\":%s}", h, w, c);
    free(c);
    return s;
}

// ---------------------------------------------------------------- builders
typedef struct {
    const char *seg;    // the 9th field
    double box[4];
    double area;
    int crowd;
} sgt;

typedef struct {
    int cat;
    const char *segm;   // the segmentation object, or 0
    const char *bbox;   // the text of the bbox array, or 0
    double score;
} sdt;

#define P_SQ "P10.0,10.0,60.0,10.0,60.0,60.0,10.0,60.0"

static char *sr_tsv(int h, int w, const int *cats, int nc, const sgt *g, int na)
{
    size_t cap = 512 + (size_t)na * 4096, n = 0;
    char *s = malloc(cap);
    int i;
    n += (size_t)snprintf(s + n, cap - n, "MAPGT\t2\t1\t%d\t%d\n1\t%d\t%d\n", nc, na, w, h);
    for (i = 0; i < nc; ++i) n += (size_t)snprintf(s + n, cap - n, "%d\n", cats[i]);
    for (i = 0; i < na; ++i)
        n += (size_t)snprintf(s + n, cap - n, "1\t1\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%d\t%s\n", g[i].box[0], g[i].box[1], g[i].box[2], g[i].box[3], g[i].area, g[i].crowd, g[i].seg);
    return s;
}

static char *sr_json(const sdt *d, int nd)
{
    size_t cap = 256, n = 0;
    char *s;
    int i;
    for (i = 0; i < nd; ++i) cap += 256 + (d[i].segm ? strlen(d[i].segm) : 0) + (d[i].bbox ? strlen(d[i].bbox) : 0);
    s = malloc(cap);
    n += (size_t)snprintf(s + n, cap - n, "[\n");
    for (i = 0; i < nd; ++i) {
        n += (size_t)snprintf(s + n, cap - n, "{\"image_id\":1, \"category_id\":%d", d[i].cat);
        if (d[i].bbox) n += (size_t)snprintf(s + n, cap - n, ", \"bbox\":%s", d[i].bbox);
        if (d[i].segm) n += (size_t)snprintf(s + n, cap - n, ", \"segmentation\":%s", d[i].segm);
        n += (size_t)snprintf(s + n, cap - n, ", \"score\":%.17g}%s\n", d[i].score, i + 1 < nd ? "," : "");
    }
    snprintf(s + n, cap - n, "]\n");
    return s;
}

// parse both (the detections for segm), evaluate with MAP_SEGM, summarize. 0 when everything succeeded
static int sr_eval(const char *tsv, const char *json, map_result *r, char *err, size_t errlen, int *box_mode)
{
    map_gt *g = 0;
    map_dets *d = 0;
    map_params p;
    int rc;
    memset(r, 0, sizeof *r);
    if (map_gt_parse("hand.tsv", tsv, strlen(tsv), &g, err, errlen)) return -2;
    if (map_dets_parse_ex("hand.json", json, strlen(json), MAP_SEGM, &d, err, errlen)) {
        map_gt_free(g);
        return -3;
    }
    if (box_mode) *box_mode = map_dets_box_mode(d);
    map_params_default(&p);
    p.iou_type = MAP_SEGM;
    rc = map_evaluate(g, d, &p, r, err, errlen);
    if (rc == 0) map_summarize(&p, r);
    map_gt_free(g);
    map_dets_free(d);
    return rc;
}

static void sr_cmp(const char *name, const map_result *r, const double *exp)
{
    static const char *lbl[12] = {"AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"};
    int i;
    for (i = 0; i < 12; ++i) {
        double v = r->stats[i];
        SR_CHECK(sr_finite(v), "%s %s: not finite", name, lbl[i]);
        if (!sr_finite(v)) continue;
        SR_CHECK(fabs(v - exp[i]) <= 1e-12, "%s %s: got %.17g, expected %.17g", name, lbl[i], v, exp[i]);
    }
}

// one case: GT lines and detections in, 12 values out (and the mode the detections were read in)
static void sr_case(const char *name, const sgt *g, int na, const sdt *d, int nd, const double *exp, int want_box_mode)
{
    static const int cats[1] = {1};
    char *tsv = sr_tsv(100, 100, cats, 1, g, na), *json = sr_json(d, nd), err[512];
    map_result r;
    int rc, box = -1;
    err[0] = 0;
    rc = sr_eval(tsv, json, &r, err, sizeof err, &box);
    SR_CHECK(rc == 0, "%s: could not evaluate (%d): %s", name, rc, err);
    if (rc == 0) {
        sr_cmp(name, &r, exp);
        SR_CHECK(box == want_box_mode, "%s: box mode %d, expected %d", name, box, want_box_mode);
        map_result_free(&r);
    }
    free(tsv);
    free(json);
}

#define GT_SQ(area) {P_SQ, {10, 10, 50, 50}, area, 0}

// ---------------------------------------------------------------- 24 .. 31
static const double E_PERFECT[12] = {1, 1, 1, -1, 1, -1, 1, 1, 1, -1, 1, -1};
static const double E_HALF[12] = {.5, .5, .5, -1, 1, -1, 0, 1, 1, -1, 1, -1};

static void sr_perfect(void)
{
    // 24: dt sq .8: the single dt matches at every threshold (IoU 1): AP 1 (within 2.2e-16), AR 1, small and large empty -1
    sgt g[1] = {GT_SQ(2500)};
    rect sq = {10, 10, 60, 60};
    char *m = sr_mask(&sq, 1, 100, 100);
    sdt d[1] = {{1, m, 0, .8}};
    sr_case("24 perfect", g, 1, d, 1, E_PERFECT, 0);
    free(m);
}

static void sr_mask_area(void)
{
    // 25: mask mode (no bbox). The small dt (100 pixels, .9) is unmatched: a false positive for `all` (precision .5 once the true
    // positive comes: AP .5), but outside the medium range [1024, 9216], so ignored there: medium AP 1. AR1 sees the top dt only: 0.
    sgt g[1] = {GT_SQ(2500)};
    rect sq = {10, 10, 60, 60}, small = {70, 70, 80, 80}, none = {0, 0, 0, 0};
    char *msq = sr_mask(&sq, 1, 100, 100), *msm = sr_mask(&small, 1, 100, 100), *mem = sr_mask(&none, 1, 100, 100);
    sdt d1[2] = {{1, msm, 0, .9}, {1, msq, 0, .8}};
    sdt d2[2] = {{1, mem, 0, .9}, {1, msq, 0, .8}};
    sr_case("25 mask area: a small unmatched dt", g, 1, d1, 2, E_HALF, 0);
    // an empty mask: area 0 (inside the `small` range, but there is no small ground truth), IoU 0: the same twelve
    sr_case("25 mask area: an empty-mask dt", g, 1, d2, 2, E_HALF, 0);
    free(msq);
    free(msm);
    free(mem);
}

static void sr_box_area(void)
{
    // 26: box mode: the first dt has a bbox. The area of every dt is bbox w*h: the small mask with the bbox [70,70,40,40] has area
    // 1600, which is medium: its unmatched dt is a false positive there (medium AP .5, not 1)
    sgt g[1] = {GT_SQ(2500)};
    rect sq = {10, 10, 60, 60}, small = {70, 70, 80, 80};
    char *msq = sr_mask(&sq, 1, 100, 100), *msm = sr_mask(&small, 1, 100, 100);
    sdt d[2] = {{1, msm, "[70,70,40,40]", .9}, {1, msq, "[10,10,50,50]", .8}};
    static const double e[12] = {.5, .5, .5, -1, .5, -1, 0, 1, 1, -1, 1, -1};
    sr_case("26 box area", g, 1, d, 2, e, 1);
    free(msq);
    free(msm);
}

static void sr_box_only(void)
{
    // 27: two dts with a bbox and no mask: the rectangle polygons. [70,70,10,10] (area 100) and [10,10,50,50] = the ground truth
    sgt g[1] = {GT_SQ(2500)};
    sdt d[2] = {{1, 0, "[70,70,10,10]", .9}, {1, 0, "[10,10,50,50]", .8}};
    sr_case("27 box only", g, 1, d, 2, E_HALF, 1);
}

static void sr_gt_area(void)
{
    // 28: the area field 500 (small), the same mask: the field decides the range, not the 2500 pixels
    sgt g[1] = {GT_SQ(500)};
    rect sq = {10, 10, 60, 60};
    char *m = sr_mask(&sq, 1, 100, 100);
    sdt d[1] = {{1, m, 0, .8}};
    static const double e[12] = {1, 1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1};
    sr_case("28 gt area", g, 1, d, 1, e, 0);
    free(m);
}

static void sr_union(void)
{
    // 29: a ground truth of two polygons is the union of their pixels. (10,10)..(40,40) and (30,30)..(60,60): 900 + 900 - 100 = 1700
    static const double e_first[12] = {.1, 1, 0, -1, .1, -1, .1, .1, .1, -1, .1, -1};
    static const double e_zero[12] = {0, 0, 0, -1, 0, -1, 0, 0, 0, -1, 0, -1};
    static const double e_small[12] = {1, 1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1};
    static const double e_small_first[12] = {.3, 1, 0, .3, -1, -1, .3, .3, .3, .3, -1, -1};
    sgt g1[1] = {{"P10.0,10.0,40.0,10.0,40.0,40.0,10.0,40.0;30.0,30.0,60.0,30.0,60.0,60.0,30.0,60.0", {10, 10, 50, 50}, 1700, 0}};
    rect two[2] = {{10, 10, 40, 40}, {30, 30, 60, 60}}, first[1] = {{10, 10, 40, 40}}, inter[1] = {{30, 30, 40, 40}};
    char *mu = sr_mask(two, 2, 100, 100), *mf = sr_mask(first, 1, 100, 100), *mi = sr_mask(inter, 1, 100, 100);
    sdt d1[1] = {{1, mu, 0, .8}}, d2[1] = {{1, mf, 0, .8}}, d3[1] = {{1, mi, 0, .8}};
    // dt = the union: IoU 1. dt = the first square only: IoU 900/1700 = .529: matched at .5 only (AP .1). dt = the intersection: IoU 100/1700
    sr_case("29 union: dt = the union", g1, 1, d1, 1, E_PERFECT, 0);
    sr_case("29 union: dt = the first square", g1, 1, d2, 1, e_first, 0);
    sr_case("29 union: dt = the intersection", g1, 1, d3, 1, e_zero, 0);
    // two rectangles of 600 + 400 pixels, area field 1000 (small): (10,10)..(40,30) and (50,10)..(60,50)
    {
        sgt g2[1] = {{"P10.0,10.0,40.0,10.0,40.0,30.0,10.0,30.0;50.0,10.0,60.0,10.0,60.0,50.0,50.0,50.0", {10, 10, 50, 40}, 1000, 0}};
        rect two2[2] = {{10, 10, 40, 30}, {50, 10, 60, 50}}, one[1] = {{10, 10, 40, 30}};
        char *mu2 = sr_mask(two2, 2, 100, 100), *m1 = sr_mask(one, 1, 100, 100);
        sdt da[1] = {{1, mu2, 0, .8}}, db[1] = {{1, m1, 0, .8}};
        // the first rectangle alone: IoU 600/1000 = .6, which equals the threshold .6 and matches (AP .3 = thresholds .5, .55, .6)
        sr_case("29 union 600+400: dt = the union", g2, 1, da, 1, e_small, 0);
        sr_case("29 union 600+400: dt = the first rectangle", g2, 1, db, 1, e_small_first, 0);
        free(mu2);
        free(m1);
    }
    free(mu);
    free(mf);
    free(mi);
}

static void sr_crowd_rle(void)
{
    // 30: a second ground truth, a crowd given as uncompressed counts: rows 70-99 (counts [70,30] a hundred times), area 3000. A dt
    // inside a crowd has IoU 1 with it, matches it and is ignored; the crowd takes many dts. The ignored dts do not count in AR1.
    char *seg = malloc(100 * 8 + 32), *p;
    int i;
    sgt g[2];
    rect sq = {10, 10, 60, 60}, in1 = {5, 75, 25, 95}, in2 = {40, 72, 90, 98};
    char *msq = sr_mask(&sq, 1, 100, 100), *m1 = sr_mask(&in1, 1, 100, 100), *m2 = sr_mask(&in2, 1, 100, 100);
    sdt d[3] = {{1, m1, 0, .9}, {1, m2, 0, .85}, {1, msq, 0, .8}};
    static const double e[12] = {1, 1, 1, -1, 1, -1, 0, 1, 1, -1, 1, -1};
    p = seg + snprintf(seg, 100 * 8 + 32, "U100x100:");
    for (i = 0; i < 100; ++i) p += snprintf(p, (size_t)(seg + 100 * 8 + 32 - p), "%s70,30", i ? "," : "");
    g[0].seg = P_SQ;
    g[0].box[0] = 10, g[0].box[1] = 10, g[0].box[2] = 50, g[0].box[3] = 50;
    g[0].area = 2500;
    g[0].crowd = 0;
    g[1].seg = seg;
    g[1].box[0] = 0, g[1].box[1] = 70, g[1].box[2] = 100, g[1].box[3] = 30;
    g[1].area = 3000;
    g[1].crowd = 1;
    sr_case("30 crowd_rle", g, 2, d, 3, e, 0);
    free(seg);
    free(msq);
    free(m1);
    free(m2);
}

static void sr_first_dt_rule(void)
{
    // 31: the mode follows the first dt of the file even when its category is not listed. The dts of 26 behind a first dt of category 99
    // that has a mask and a bbox: box mode. Behind a first dt that has a mask and no bbox: mask mode, the later bboxes ignored.
    sgt g[1] = {GT_SQ(2500)};
    rect sq = {10, 10, 60, 60}, small = {70, 70, 80, 80};
    char *msq = sr_mask(&sq, 1, 100, 100), *msm = sr_mask(&small, 1, 100, 100);
    sdt d1[3] = {{99, msm, "[0,0,5,5]", .95}, {1, msm, "[70,70,40,40]", .9}, {1, msq, "[10,10,50,50]", .8}};
    sdt d2[3] = {{99, msm, 0, .95}, {1, msm, "[70,70,40,40]", .9}, {1, msq, "[10,10,50,50]", .8}};
    static const double e_box[12] = {.5, .5, .5, -1, .5, -1, 0, 1, 1, -1, 1, -1};
    sr_case("31 first dt of category 99 with a bbox: box mode", g, 1, d1, 3, e_box, 1);
    sr_case("31 first dt of category 99 without a bbox: mask mode", g, 1, d2, 3, E_HALF, 0);
    // a dt without a bbox in a box-mode file is refused by the reader
    {
        static const int cats[1] = {1};
        char *tsv = sr_tsv(100, 100, cats, 1, g, 1), err[512];
        sdt d3[2] = {{1, msm, "[70,70,40,40]", .9}, {1, msq, 0, .8}};
        char *json = sr_json(d3, 2);
        map_result r;
        int rc = sr_eval(tsv, json, &r, err, sizeof err, 0);
        SR_CHECK(rc == -3 && strstr(err, "bbox"), "31 a box-mode file with a dt without a bbox: rc %d '%s'", rc, err);
        free(json);
        free(tsv);
    }
    free(msq);
    free(msm);
}

// ---------------------------------------------------------------- 32 size_refused, 33 modes_refused, 34 unknown
static void sr_size_refused(void)
{
    static const int cats[1] = {1};
    sgt g[1] = {GT_SQ(2500)};
    char *tsv = sr_tsv(100, 100, cats, 1, g, 1), err[512];
    rect sq = {10, 10, 60, 60}, wide = {10, 10, 60, 40};
    char *msq = sr_mask(&sq, 1, 100, 100), *mwide = sr_mask(&wide, 1, 50, 200), *json;
    map_result r;
    int rc;
    // a dt of size [50, 200] on the 100 x 100 image: refused, the message holds the detection number and both sizes
    {
        sdt d[2] = {{1, msq, 0, .9}, {1, mwide, 0, .8}};
        json = sr_json(d, 2);
        rc = sr_eval(tsv, json, &r, err, sizeof err, 0);
        SR_CHECK(rc == -1, "32 size [50,200] on a 100x100 image: rc %d", rc);
        SR_CHECK(strstr(err, "detection 1 ") && strstr(err, "50x200") && strstr(err, "100x100"), "32 message '%s' lacks the detection number or a size", err);
        SR_CHECK(r.precision == 0 && r.recall == 0, "32 the result is not cleared");
        free(json);
    }
    // the same dt with an unlisted category is not refused and is counted as dropped
    {
        sdt d[2] = {{1, msq, 0, .9}, {99, mwide, 0, .8}};
        json = sr_json(d, 2);
        rc = sr_eval(tsv, json, &r, err, sizeof err, 0);
        SR_CHECK(rc == 0 && r.n_dropped == 1, "32 an unlisted category was size-checked: rc %d dropped %d (%s)", rc, rc == 0 ? r.n_dropped : -1, err);
        if (rc == 0) map_result_free(&r);
        free(json);
    }
    free(tsv);
    // a transposed size on an 80 x 120 image (height 80, width 120)
    {
        sgt g2[1] = {{"P10.0,10.0,60.0,10.0,60.0,60.0,10.0,60.0", {10, 10, 50, 50}, 2500, 0}};
        rect a = {10, 10, 60, 60};
        char *ok = sr_mask(&a, 1, 80, 120), *tr = sr_mask(&a, 1, 120, 80);
        char *t2 = sr_tsv(80, 120, cats, 1, g2, 1);
        sdt d[1] = {{1, tr, 0, .9}};
        sdt dok[1] = {{1, ok, 0, .9}};
        json = sr_json(d, 1);
        rc = sr_eval(t2, json, &r, err, sizeof err, 0);
        SR_CHECK(rc == -1 && strstr(err, "120x80") && strstr(err, "80x120"), "32 a transposed size: rc %d '%s'", rc, err);
        free(json);
        json = sr_json(dok, 1);
        rc = sr_eval(t2, json, &r, err, sizeof err, 0);
        SR_CHECK(rc == 0, "32 the right size on 80x120 was refused: %s", err);
        if (rc == 0) {
            SR_CHECK(fabs(r.stats[0] - 1) < 1e-12, "32 AP on 80x120 is %.17g", r.stats[0]);
            map_result_free(&r);
        }
        free(json);
        free(t2);
        free(ok);
        free(tr);
    }
    free(msq);
    free(mwide);
}

static void sr_modes_refused(void)
{
    static const int cats[1] = {1};
    sgt g[1] = {GT_SQ(2500)};
    char *tsv = sr_tsv(100, 100, cats, 1, g, 1);
    rect sq = {10, 10, 60, 60};
    char *msq = sr_mask(&sq, 1, 100, 100), err[512];
    sdt d[1] = {{1, msq, "[10,10,50,50]", .8}};
    char *json = sr_json(d, 1);
    map_gt *gt = 0, *g1 = 0;
    map_dets *ds = 0, *db = 0;
    map_params p;
    map_result r;
    static const char v1[] = "MAPGT\t1\t1\t1\t1\n1\t100\t100\n1\n1\t1\t10\t10\t50\t50\t2500\t0\n";
    int rc;
    SR_CHECK(map_gt_parse("g", tsv, strlen(tsv), &gt, err, sizeof err) == 0, "33 setup: %s", err);
    SR_CHECK(map_gt_parse("g1", v1, sizeof v1 - 1, &g1, err, sizeof err) == 0, "33 setup v1: %s", err);
    SR_CHECK(map_dets_parse_ex("d", json, strlen(json), MAP_SEGM, &ds, err, sizeof err) == 0, "33 setup dets: %s", err);
    SR_CHECK(map_dets_parse("d", json, strlen(json), &db, err, sizeof err) == 0, "33 setup bbox dets: %s", err);
    map_params_default(&p);
    // a version 1 ground truth with MAP_SEGM
    p.iou_type = MAP_SEGM;
    memset(&r, 7, sizeof r);
    err[0] = 0;
    rc = map_evaluate(g1, ds, &p, &r, err, sizeof err);
    SR_CHECK(rc == -1 && strstr(err, "version 1") && strstr(err, "coco2tsv.py --segm"), "33 a v1 ground truth with MAP_SEGM: rc %d '%s'", rc, err);
    SR_CHECK(r.precision == 0 && r.recall == 0, "33 the result is not cleared after a v1 refusal");
    // detections read for bbox given to MAP_SEGM
    err[0] = 0;
    rc = map_evaluate(gt, db, &p, &r, err, sizeof err);
    SR_CHECK(rc == -1 && err[0] && r.precision == 0 && r.recall == 0, "33 bbox-read detections with MAP_SEGM: rc %d '%s'", rc, err);
    // detections read for segm given to MAP_BBOX
    p.iou_type = MAP_BBOX;
    err[0] = 0;
    rc = map_evaluate(gt, ds, &p, &r, err, sizeof err);
    SR_CHECK(rc == -1 && err[0] && r.precision == 0 && r.recall == 0, "33 segm-read detections with MAP_BBOX: rc %d '%s'", rc, err);
    // iou_type 2 and -1, with detections of either reading (a consistent pair would evaluate as boxes if the type were accepted)
    p.iou_type = 2;
    err[0] = 0;
    rc = map_evaluate(gt, db, &p, &r, err, sizeof err);
    SR_CHECK(rc == -1 && strstr(err, "iou_type 2") && r.precision == 0 && r.recall == 0, "33 iou_type 2: rc %d '%s'", rc, err);
    err[0] = 0;
    rc = map_evaluate(gt, ds, &p, &r, err, sizeof err);
    SR_CHECK(rc == -1 && strstr(err, "iou_type 2") && r.precision == 0 && r.recall == 0, "33 iou_type 2 with segm detections: rc %d '%s'", rc, err);
    p.iou_type = -1;
    err[0] = 0;
    rc = map_evaluate(gt, db, &p, &r, err, sizeof err);
    SR_CHECK(rc == -1 && strstr(err, "iou_type -1") && r.precision == 0 && r.recall == 0, "33 iou_type -1: rc %d '%s'", rc, err);
    // and the parser refuses an iou_type that it does not know
    {
        map_dets *x = (map_dets *)1;
        err[0] = 0;
        SR_CHECK(map_dets_parse_ex("d", json, strlen(json), 2, &x, err, sizeof err) == -1 && x == 0 && err[0], "33 map_dets_parse_ex with iou_type 2: '%s'", err);
    }
    // the same pair evaluates when the types agree
    p.iou_type = MAP_SEGM;
    rc = map_evaluate(gt, ds, &p, &r, err, sizeof err);
    SR_CHECK(rc == 0, "33 a consistent pair was refused: %s", err);
    if (rc == 0) map_result_free(&r);
    map_gt_free(gt);
    map_gt_free(g1);
    map_dets_free(ds);
    map_dets_free(db);
    free(tsv);
    free(msq);
    free(json);
}

static void sr_unknown(void)
{
    static const int cats[1] = {1};
    sgt g[1] = {GT_SQ(2500)};
    char *tsv = sr_tsv(100, 100, cats, 1, g, 1), err[512];
    rect sq = {10, 10, 60, 60};
    char *msq = sr_mask(&sq, 1, 100, 100);
    map_result r;
    int rc;
    // an unknown image id: refused with the message of the box evaluator
    {
        char json[1024];
        snprintf(json, sizeof json, "[{\"image_id\":5, \"category_id\":1, \"segmentation\":%s, \"score\":0.5}]", msq);
        rc = sr_eval(tsv, json, &r, err, sizeof err, 0);
        SR_CHECK(rc == -1 && strstr(err, "detection 0 (0-based): image id 5 is not in the ground truth"), "34 an unknown image id: rc %d '%s'", rc, err);
    }
    // an unknown category is dropped, not size-checked (its mask has another size)
    {
        rect a = {1, 1, 4, 4};
        char *mo = sr_mask(&a, 1, 10, 10), json[2048];
        snprintf(json, sizeof json, "[{\"image_id\":1, \"category_id\":7, \"segmentation\":%s, \"score\":0.9}, {\"image_id\":1, \"category_id\":1, \"segmentation\":%s, \"score\":0.8}]",
                 mo, msq);
        rc = sr_eval(tsv, json, &r, err, sizeof err, 0);
        SR_CHECK(rc == 0 && r.n_dropped == 1 && fabs(r.stats[0] - 1) < 1e-12, "34 an unknown category: rc %d '%s'", rc, err);
        if (rc == 0) map_result_free(&r);
        free(mo);
    }
    free(tsv);
    free(msq);
}

// ---------------------------------------------------------------- 35 bbox_same
static char *sr_slurp(const char *path)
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
    return b;
}

static void sr_bbox_same(void)
{
    // the v2 file and the v1 file of the same dataset, evaluated as boxes with the same detections: the same bits; and both agree with
    // pycocotools' bbox answer on the box view of the jitter set
    map_gt *g2 = 0, *g1 = 0;
    map_dets *d = 0;
    map_params p;
    map_result r2, r1;
    char err[512], *exp, *line, *save = 0;
    int i, nrec = 0, nstat = 0;
    if (map_gt_read("tests/golden/segm_jitter.tsv", &g2, err, sizeof err) || map_gt_read("tests/golden/segm_jitter_v1.tsv", &g1, err, sizeof err) ||
        map_dets_read("tests/golden/segm_jitter_bbox.json", &d, err, sizeof err)) {
        SR_CHECK(0, "35 setup: %s", err);
        return;
    }
    SR_CHECK(map_gt_version(g2) == 2 && map_gt_version(g1) == 1, "35 versions %d and %d", map_gt_version(g2), map_gt_version(g1));
    map_params_default(&p);
    if (map_evaluate(g2, d, &p, &r2, err, sizeof err) || map_evaluate(g1, d, &p, &r1, err, sizeof err)) {
        SR_CHECK(0, "35 evaluate: %s", err);
        return;
    }
    map_summarize(&p, &r2);
    map_summarize(&p, &r1);
    SR_CHECK(memcmp(r2.stats, r1.stats, sizeof r2.stats) == 0, "35 the stats of the v2 and the v1 file differ");
    {
        size_t np = (size_t)r2.T * r2.R * r2.K * r2.A * r2.M, nr = (size_t)r2.T * r2.K * r2.A * r2.M;
        SR_CHECK(r1.T == r2.T && r1.K == r2.K && memcmp(r2.precision, r1.precision, np * sizeof(double)) == 0, "35 the precision of the v2 and the v1 file differ");
        SR_CHECK(memcmp(r2.recall, r1.recall, nr * sizeof(double)) == 0, "35 the recall of the v2 and the v1 file differ");
    }
    exp = sr_slurp("tests/golden/segm_jitter_bbox.exp");
    SR_CHECK(exp != 0, "35 cannot read segm_jitter_bbox.exp");
    for (line = exp ? strtok_r(exp, "\n", &save) : 0; line; line = strtok_r(0, "\n", &save)) {
        char *s2 = 0, *tag = strtok_r(line, "\t", &s2), *f[16];
        int nf = 0;
        if (!tag) continue;
        while (nf < 16 && (f[nf] = strtok_r(0, "\t", &s2))) ++nf;
        if (strcmp(tag, "stats") == 0 && nf == 12) {
            for (i = 0; i < 12; ++i) {
                double want = strtod(f[i], 0);
                SR_CHECK(sr_finite(r2.stats[i]) && fabs(r2.stats[i] - want) <= 1e-9, "35 stat %d: %.17g, pycocotools %.17g", i, r2.stats[i], want);
            }
            ++nstat;
        } else if (strcmp(tag, "recall") == 0 && nf == 5) {
            int t = atoi(f[0]), k = atoi(f[1]), a = atoi(f[2]), m = atoi(f[3]);
            double want = strtod(f[4], 0), got = MAP_R(&r2, t, k, a, m);
            SR_CHECK(sr_finite(got) && fabs(got - want) <= 1e-9, "35 recall(%d,%d,%d,%d): %.17g, pycocotools %.17g", t, k, a, m, got, want);
            ++nrec;
        }
    }
    SR_CHECK(nstat == 1 && nrec == r2.T * r2.K * r2.A * r2.M, "35 %d stats lines and %d recall lines", nstat, nrec);
    free(exp);
    map_result_free(&r2);
    map_result_free(&r1);
    map_gt_free(g2);
    map_gt_free(g1);
    map_dets_free(d);
}

// ---------------------------------------------------------------- 36 print, 37 v1_default
static void sr_check_lines(const char *name, const map_result *r, const map_params *p, const char *const want[12])
{
    char *tmp = 0;
    FILE *f = tmpfile();
    long n;
    int i = 0;
    char *line, *save = 0;
    map_print_summary(f, p, r->stats);
    n = ftell(f);
    rewind(f);
    tmp = calloc((size_t)n + 1, 1);
    SR_CHECK(fread(tmp, 1, (size_t)n, f) == (size_t)n, "%s: cannot read the summary back", name);
    fclose(f);
    for (line = strtok_r(tmp, "\n", &save); line; line = strtok_r(0, "\n", &save), ++i) {
        SR_CHECK(i < 12 && strcmp(line, want[i]) == 0, "%s: line %d\n  got  '%s'\n  want '%s'", name, i, line, i < 12 ? want[i] : "(none)");
    }
    SR_CHECK(i == 12, "%s: %d lines", name, i);
    free(tmp);
}

static void sr_print(void)
{
    static const int cats[1] = {1};
    sgt g[1] = {GT_SQ(2500)};
    char *tsv = sr_tsv(100, 100, cats, 1, g, 1), err[512];
    rect sq = {10, 10, 60, 60}, small = {70, 70, 80, 80};
    char *msq = sr_mask(&sq, 1, 100, 100), *msm = sr_mask(&small, 1, 100, 100);
    map_params p;
    map_result r;
    // 24: the perfect case: AP prints as 1.000 although it is 1 - 2.2e-16
    static const char *const w24[12] = {
        " Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 1.000", " Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 1.000",
        " Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 1.000", " Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = -1.000",
        " Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 1.000", " Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = -1.000",
        " Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 1.000", " Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 1.000",
        " Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 1.000", " Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = -1.000",
        " Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 1.000", " Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = -1.000"};
    // 26: the box-area case
    static const char *const w26[12] = {
        " Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.500", " Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.500",
        " Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.500", " Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = -1.000",
        " Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.500", " Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = -1.000",
        " Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.000", " Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 1.000",
        " Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 1.000", " Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = -1.000",
        " Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 1.000", " Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = -1.000"};
    map_params_default(&p);
    p.iou_type = MAP_SEGM;
    {
        sdt d[1] = {{1, msq, 0, .8}};
        char *json = sr_json(d, 1);
        SR_CHECK(sr_eval(tsv, json, &r, err, sizeof err, 0) == 0, "36 case 24: %s", err);
        sr_check_lines("36 print of 24", &r, &p, w24);
        map_result_free(&r);
        free(json);
    }
    {
        sdt d[2] = {{1, msm, "[70,70,40,40]", .9}, {1, msq, "[10,10,50,50]", .8}};
        char *json = sr_json(d, 2);
        SR_CHECK(sr_eval(tsv, json, &r, err, sizeof err, 0) == 0, "36 case 26: %s", err);
        sr_check_lines("36 print of 26", &r, &p, w26);
        map_result_free(&r);
        free(json);
    }
    free(tsv);
    free(msq);
    free(msm);
}

static void sr_v1_default(void)
{
    map_params p;
    memset(&p, 9, sizeof p);
    map_params_default(&p);
    SR_CHECK(p.iou_type == MAP_BBOX && MAP_BBOX == 0, "37 map_params_default sets iou_type %d", p.iou_type);
    SR_CHECK(MAP_SEGM == 1, "37 MAP_SEGM is %d", MAP_SEGM);
}

int main(void)
{
    printf("perfect\n");
    sr_perfect();
    printf("mask_area\n");
    sr_mask_area();
    printf("box_area\n");
    sr_box_area();
    printf("box_only\n");
    sr_box_only();
    printf("gt_area\n");
    sr_gt_area();
    printf("union\n");
    sr_union();
    printf("crowd_rle\n");
    sr_crowd_rle();
    printf("first_dt_rule\n");
    sr_first_dt_rule();
    printf("size_refused\n");
    sr_size_refused();
    printf("modes_refused\n");
    sr_modes_refused();
    printf("unknown\n");
    sr_unknown();
    printf("bbox_same\n");
    sr_bbox_same();
    printf("print\n");
    sr_print();
    printf("v1_default\n");
    sr_v1_default();
    if (sr_fails) {
        printf("segmref: FAIL (%d of %d checks)\n", sr_fails, sr_checks);
        return 1;
    }
    printf("segmref: PASS (%d checks)\n", sr_checks);
    return 0;
}
