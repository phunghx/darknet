// COCO box AP (src/map.c): hand cases whose answers are worked out on paper, and
// the stable sort. The expected values were also run through pycocotools 2.0.11
// when the cases were written; no number here comes from src/map.c.
//
// Every case is a table of ground-truth and detection boxes in the source; the
// builders below turn it into the TSV and JSON text the readers take. Expected
// values are listed AP, AP50, AP75, APs, APm, APl, AR1, AR10, AR100, ARs, ARm, ARl.
// X marks a value the spec does not give for a case; it is not compared.
//
// A "far" detection is a 50x50 box at (300 + 60 j, 300): IoU 0 with every ground
// truth below.
//
// Comparators fail on a non-finite value first, by bit pattern (-Ofast lets the
// compiler assume isnan() is false).
#include "map.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int mr_checks, mr_fails;

// A deliberately unstable qsort (heap sort). libdarknet.a is linked statically, so every qsort of the code under test
// binds to this one. glibc's qsort is a stable merge sort and would hide a map_sort_desc that fell back on qsort (the
// ties of the evaluation must come out in input order); this one puts equal keys in heap order, so such a fallback
// fails the sort checks on Linux too, not only on macOS. It sorts correctly: a larger element is after a smaller one.
static void mr_swap(char *x, char *y, size_t size)
{
    size_t k;
    for (k = 0; k < size; ++k) {
        char t = x[k];
        x[k] = y[k];
        y[k] = t;
    }
}

static void mr_sift(char *a, size_t size, size_t root, size_t end, int (*cmp)(const void *, const void *))
{
    while (2 * root + 1 <= end) {
        size_t child = 2 * root + 1, big = root;
        if (cmp(a + big * size, a + child * size) < 0) big = child;
        if (child + 1 <= end && cmp(a + big * size, a + (child + 1) * size) < 0) big = child + 1;
        if (big == root) return;
        mr_swap(a + root * size, a + big * size, size);
        root = big;
    }
}

void qsort(void *base, size_t n, size_t size, int (*cmp)(const void *, const void *))
{
    char *a = (char *)base;
    size_t start, end;
    if (n < 2 || size == 0) return;
    for (start = (n - 2) / 2 + 1; start-- > 0;) mr_sift(a, size, start, n - 1, cmp);
    for (end = n - 1; end > 0; --end) {
        mr_swap(a, a + end * size, size);
        mr_sift(a, size, 0, end - 1, cmp);
    }
}

#define MR_CHECK(cond, ...)                \
    do {                                   \
        ++mr_checks;                       \
        if (!(cond)) {                     \
            ++mr_fails;                    \
            printf("  FAIL ");             \
            printf(__VA_ARGS__);           \
            printf("\n");                  \
        }                                  \
    } while (0)

// Non-finite by exponent bits of a value read back from a volatile object: -Ofast on Apple clang assumes that a double
// that is later used in arithmetic is never NaN or infinite, and folds a test on the bits of that very value to "finite".
static int mr_finite(double x)
{
    volatile double v = x;
    double w = v;
    uint64_t b;
    memcpy(&b, &w, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

#define X 99.0   // not compared

// ---------------------------------------------------------------- builders
typedef struct {
    int img, cat;
    double b[4];
    double area;   // < 0: w * h
    int crowd;
} gbox;

typedef struct {
    int img, cat;
    double b[4];
    double score;
} dbox;

#define GT(i, c, x, y, w, h) {i, c, {x, y, w, h}, -1, 0}
#define GTA(i, c, x, y, w, h, a, cr) {i, c, {x, y, w, h}, a, cr}
#define DT(i, c, x, y, w, h, s) {i, c, {x, y, w, h}, s}
#define DTF(i, c, j, s) {i, c, {300 + 60 * (j), 300, 50, 50}, s}   // a far box

static char *mr_tsv(const int *imgs, int ni, const int *cats, int nc, const gbox *g, int na)
{
    size_t cap = 256 + (size_t)(ni + nc + na) * 200, n = 0;
    char *s = malloc(cap);
    int i;
    n += (size_t)snprintf(s + n, cap - n, "MAPGT\t1\t%d\t%d\t%d\n", ni, nc, na);
    for (i = 0; i < ni; ++i) n += (size_t)snprintf(s + n, cap - n, "%d\t1000\t1000\n", imgs[i]);
    for (i = 0; i < nc; ++i) n += (size_t)snprintf(s + n, cap - n, "%d\n", cats[i]);
    for (i = 0; i < na; ++i) {
        double area = g[i].area < 0 ? g[i].b[2] * g[i].b[3] : g[i].area;
        n += (size_t)snprintf(s + n, cap - n, "%d\t%d\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%d\n", g[i].img, g[i].cat,
                              g[i].b[0], g[i].b[1], g[i].b[2], g[i].b[3], area, g[i].crowd);
    }
    return s;
}

static char *mr_json(const dbox *d, int nd)
{
    size_t cap = 64 + (size_t)nd * 200, n = 0;
    char *s = malloc(cap);
    int i;
    n += (size_t)snprintf(s + n, cap - n, "[\n");
    for (i = 0; i < nd; ++i)
        n += (size_t)snprintf(s + n, cap - n, "{\"image_id\":%d, \"category_id\":%d, \"bbox\":[%.17g, %.17g, %.17g, %.17g], \"score\":%.17g}%s\n",
                              d[i].img, d[i].cat, d[i].b[0], d[i].b[1], d[i].b[2], d[i].b[3], d[i].score, i + 1 < nd ? "," : "");
    snprintf(s + n, cap - n, "]\n");
    return s;
}

// Parse, evaluate, summarize. 0 when everything succeeded.
static int mr_eval(const char *tsv, const char *json, const map_params *p, map_result *r, int *sumrc)
{
    map_gt *g = 0;
    map_dets *d = 0;
    map_params def;
    char err[512];
    int rc;
    if (map_gt_parse("hand.tsv", tsv, strlen(tsv), &g, err, sizeof err)) {
        printf("  tsv refused: %s\n", err);
        return -1;
    }
    if (map_dets_parse("hand.json", json, strlen(json), &d, err, sizeof err)) {
        printf("  json refused: %s\n", err);
        map_gt_free(g);
        return -1;
    }
    if (!p) {
        map_params_default(&def);
        p = &def;
    }
    rc = map_evaluate(g, d, p, r, err, sizeof err);
    if (rc) printf("  evaluate refused: %s\n", err);
    else {
        int s = map_summarize(p, r);
        if (sumrc) *sumrc = s;
    }
    map_gt_free(g);
    map_dets_free(d);
    return rc;
}

static void mr_cmp(const char *name, const map_result *r, const double exp[12], double tol)
{
    static const char *lbl[12] = {"AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"};
    int i;
    for (i = 0; i < 12; ++i) {
        double v = r->stats[i];
        if (exp[i] == X) continue;
        MR_CHECK(mr_finite(v), "%s %s: not finite", name, lbl[i]);
        if (!mr_finite(v)) continue;
        MR_CHECK(fabs(v - exp[i]) <= tol, "%s %s: got %.17g, expected %.17g", name, lbl[i], v, exp[i]);
    }
}

// One case: tables in, 12 values out.
static void mr_case(const char *name, const int *imgs, int ni, const int *cats, int nc, const gbox *g, int na, const dbox *d, int nd,
                    const double exp[12])
{
    map_result r;
    char *tsv = mr_tsv(imgs, ni, cats, nc, g, na);
    char *json = mr_json(d, nd);
    memset(&r, 0, sizeof r);
    if (mr_eval(tsv, json, 0, &r, 0) == 0) {
        mr_cmp(name, &r, exp, 1e-12);
        map_result_free(&r);
    } else {
        MR_CHECK(0, "%s: could not evaluate", name);
    }
    free(tsv);
    free(json);
}

#define ARR(a) (int)(sizeof(a) / sizeof((a)[0]))
#define CASE(name, imgs, cats, gts, dts, exp) \
    mr_case(name, imgs, ARR(imgs), cats, ARR(cats), gts, ARR(gts), dts, ARR(dts), exp)

static const int I1[] = {1}, I12[] = {1, 2}, I21[] = {2, 1}, I123[] = {1, 2, 3}, C1[] = {1}, C12[] = {1, 2}, C13[] = {1, 3};

// ---------------------------------------------------------------- 1 sort
static void mr_sort(void)
{
    enum { N = 2000, BIG = 100000 };
    static const double v5[5] = {1.0, 0.5, 0.25, 0.0, -0.0};
    double eq[12], sc[N];
    int idx[N], ord[N], i, j, ok;
    uint32_t s = 12345u;
    for (i = 0; i < 12; ++i) eq[i] = 0.5;
    map_sort_desc(eq, 12, idx);
    ok = 1;
    for (i = 0; i < 12; ++i) ok = ok && idx[i] == i;
    MR_CHECK(ok, "sort: 12 equal scores are not returned 0..11");
    for (i = 0; i < N; ++i) {
        s = s * 1664525u + 1013904223u;
        sc[i] = v5[(s >> 16) % 5];
    }
    map_sort_desc(sc, N, idx);
    // insertion-sort oracle: stable, highest first
    for (i = 0; i < N; ++i) ord[i] = i;
    for (i = 1; i < N; ++i) {
        int x = ord[i];
        j = i - 1;
        while (j >= 0 && sc[ord[j]] < sc[x]) {
            ord[j + 1] = ord[j];
            --j;
        }
        ord[j + 1] = x;
    }
    ok = 1;
    for (i = 0; i < N; ++i) ok = ok && idx[i] == ord[i];
    MR_CHECK(ok, "sort: 2000 scores of 5 values differ from the insertion-sort oracle");
    // n = 0 and 1
    idx[0] = -7;
    map_sort_desc(sc, 0, idx);
    MR_CHECK(idx[0] == -7, "sort: n = 0 wrote an index");
    idx[0] = -7;
    map_sort_desc(sc, 1, idx);
    MR_CHECK(idx[0] == 0, "sort: n = 1 gave %d", idx[0]);
    // speed
    {
        double *big = malloc(BIG * sizeof(double));
        int *bi = malloc(BIG * sizeof(int));
        clock_t t0, t1;
        for (i = 0; i < BIG; ++i) {
            s = s * 1664525u + 1013904223u;
            big[i] = (double)(s >> 8) / 16777216.0;
        }
        t0 = clock();
        map_sort_desc(big, BIG, bi);
        t1 = clock();
        MR_CHECK((double)(t1 - t0) / CLOCKS_PER_SEC < 1.0, "sort: 100000 elements took %.3f s", (double)(t1 - t0) / CLOCKS_PER_SEC);
        ok = 1;
        for (i = 1; i < BIG; ++i) ok = ok && big[bi[i - 1]] >= big[bi[i]];
        MR_CHECK(ok, "sort: 100000 elements not in descending order");
        free(big);
        free(bi);
    }
}

// ---------------------------------------------------------------- 2..23
static void mr_cases(void)
{
    // 2 perfect
    {
        static const gbox g[] = {GT(1, 1, 10, 10, 50, 50)};
        static const dbox d[] = {DT(1, 1, 10, 10, 50, 50, .9)};
        static const double e[12] = {1, 1, 1, -1, 1, -1, 1, 1, 1, -1, 1, -1};
        CASE("2 perfect", I1, C1, g, d, e);
    }
    // 3 fp_first: the envelope lifts pr[0]; AR1 sees only the FP
    {
        static const gbox g[] = {GT(1, 1, 10, 10, 50, 50)};
        static const dbox d[] = {DTF(1, 1, 0, .9), DT(1, 1, 10, 10, 50, 50, .8)};
        static const double e[12] = {.5, .5, .5, -1, .5, -1, 0, 1, 1, -1, 1, -1};
        CASE("3 fp_first", I1, C1, g, d, e);
    }
    // 4 envelope: pr 0, 1/2, 2/3 and rc 0, .5, 1
    {
        static const gbox g[] = {GT(1, 1, 0, 0, 50, 50), GT(1, 1, 100, 0, 50, 50)};
        static const dbox d[] = {DTF(1, 1, 0, .9), DT(1, 1, 0, 0, 50, 50, .8), DT(1, 1, 100, 0, 50, 50, .7)};
        static const double e[12] = {2. / 3, 2. / 3, 2. / 3, -1, 2. / 3, -1, 0, 1, 1, -1, 1, -1};
        CASE("4 envelope", I1, C1, g, d, e);
    }
    // 5 iou_boxes: the IoU comes from the bbox (.5 exactly), equal to t matches; the area field 90000 is "large"
    {
        static const gbox g[] = {GTA(1, 1, 0, 0, 10, 10, 90000, 0)};
        static const dbox d[] = {DT(1, 1, 0, 0, 10, 5, .9)};
        static const double e[12] = {.1, 1, 0, -1, -1, .1, .1, .1, .1, -1, -1, .1};
        CASE("5 iou_boxes", I1, C1, g, d, e);
    }
    // 6 iou_grid
    {
        static const gbox ga[] = {GT(1, 1, 0, 0, 100, 100)};
        static const dbox da[] = {DT(1, 1, 0, 0, 100, 72, .9)};
        static const double ea[12] = {.5, 1, 0, -1, -1, .5, .5, .5, .5, -1, -1, .5};
        static const gbox gb[] = {GT(1, 1, 0, 0, 40, 40)};
        static const dbox db[] = {DT(1, 1, 0, 0, 40, 30, .9)};
        static const double eb[12] = {.6, 1, 1, -1, .6, -1, .6, .6, .6, -1, .6, -1};
        CASE("6a iou_grid", I1, C1, ga, da, ea);
        CASE("6b iou_grid", I1, C1, gb, db, eb);
    }
    // 7 tie_gt: an equal IoU lets the later GT win; for t <= .65 dt1 takes b and dt2 takes a
    {
        static const gbox g[] = {GT(1, 1, 0, 0, 10, 10), GT(1, 1, 4, 0, 10, 10)};
        static const dbox d[] = {DT(1, 1, 2, 0, 10, 10, .9), DT(1, 1, 0, 0, 10, 10, .8)};
        static const double e[12] = {.551485148515, 1, .252475247525, .551485148515, -1, -1, .2, .7, .7, .7, -1, -1};
        map_result r;
        char *tsv = mr_tsv(I1, 1, C1, 1, g, 2), *json = mr_json(d, 2);
        memset(&r, 0, sizeof r);
        if (mr_eval(tsv, json, 0, &r, 0) == 0) {
            mr_cmp("7 tie_gt", &r, e, 1e-12);
            // the exact value, (4 + 6 * 25.5 / 101) / 10
            MR_CHECK(fabs(r.stats[0] - (4 + 6 * 25.5 / 101) / 10) <= 1e-12, "7 tie_gt: AP %.17g", r.stats[0]);
            map_result_free(&r);
        } else MR_CHECK(0, "7 tie_gt: could not evaluate");
        free(tsv);
        free(json);
    }
    // 8 crowd: a crowd takes many dts, they are ignored; a missed crowd is no miss
    {
        static const gbox g[] = {GT(1, 1, 0, 0, 50, 50), GTA(1, 1, 100, 100, 200, 200, 40000, 1), GTA(2, 1, 0, 0, 100, 100, 10000, 1)};
        static const dbox d[] = {DT(1, 1, 120, 120, 50, 50, .9), DT(1, 1, 150, 150, 50, 50, .85), DT(1, 1, 0, 0, 50, 50, .8)};
        static const double e[12] = {1, 1, 1, -1, 1, -1, 0, 1, 1, -1, 1, -1};
        CASE("8 crowd", I12, C1, g, d, e);
    }
    // 9 crowd_order: ignored GTs sort last, the loop stops at an ignored GT once matched; t >= .7 the crowd takes the dt
    {
        static const gbox g[] = {GTA(1, 1, 0, 0, 20, 20, 400, 1), GT(1, 1, 2, 0, 10, 10)};
        static const dbox d[] = {DT(1, 1, 0, 0, 10, 10, .9)};
        static const double e[12] = {.4, 1, 0, .4, -1, -1, .4, .4, .4, .4, -1, -1};
        CASE("9 crowd_order", I1, C1, g, d, e);
    }
    // 10 areas: bounds inclusive; rc = .5 equals recThrs[50], `left` includes it
    {
        static const gbox g[] = {GTA(1, 1, 0, 0, 10, 10, 1023, 0), GTA(1, 1, 20, 0, 10, 10, 1024, 0), GTA(1, 1, 40, 0, 10, 10, 1025, 0),
                                 GTA(1, 1, 60, 0, 10, 10, 9215, 0), GTA(1, 1, 80, 0, 10, 10, 9216, 0), GTA(1, 1, 100, 0, 10, 10, 9217, 0)};
        static const dbox d[] = {DT(1, 1, 20, 0, 10, 10, .9), DT(1, 1, 80, 0, 10, 10, .8)};
        static const double e[12] = {34. / 101, 34. / 101, 34. / 101, 51. / 101, 51. / 101, 51. / 101, 1. / 6, 1. / 3, 1. / 3, .5, .5, .5};
        CASE("10 areas", I1, C1, g, d, e);
    }
    // 11 det_area
    {
        static const gbox gs[] = {GT(1, 1, 0, 0, 20, 20)};
        static const gbox gm[] = {GT(1, 1, 0, 0, 50, 50)};
        static const dbox da[] = {DT(1, 1, 200, 200, 40, 40, .9), DT(1, 1, 0, 0, 20, 20, .8)};
        static const dbox db[] = {DT(1, 1, 200, 200, 32, 32, .9), DT(1, 1, 0, 0, 20, 20, .8)};
        static const dbox dc[] = {DT(1, 1, 200, 200, 32, 32, .9), DT(1, 1, 0, 0, 50, 50, .8)};
        static const dbox dd[] = {DT(1, 1, 200, 200, 96, 96, .9), DT(1, 1, 0, 0, 50, 50, .8)};
        static const double ea[12] = {.5, .5, .5, 1, -1, -1, 0, 1, 1, 1, -1, -1};
        static const double eb[12] = {.5, .5, .5, .5, -1, -1, 0, 1, 1, 1, -1, -1};
        static const double ec[12] = {.5, .5, .5, -1, .5, -1, 0, 1, 1, -1, 1, -1};
        CASE("11a det_area 40x40", I1, C1, gs, da, ea);
        CASE("11b det_area 32x32", I1, C1, gs, db, eb);
        CASE("11c det_area 32x32 medium", I1, C1, gm, dc, ec);
        CASE("11d det_area 96x96 medium", I1, C1, gm, dd, ec);
    }
    // 12 ties
    {
        static const gbox ga[] = {GT(1, 1, 0, 0, 50, 50)};
        static const dbox da[] = {DTF(1, 1, 0, .5), DT(1, 1, 0, 0, 50, 50, .5)};
        static const double ea[12] = {.5, X, X, X, X, X, 0, X, X, X, X, X};
        static const gbox gb[] = {GT(2, 1, 0, 0, 50, 50)};
        static const dbox db[] = {DT(2, 1, 0, 0, 50, 50, .5), DTF(1, 1, 0, .5)};
        static const double eb[12] = {.5, X, X, X, X, X, 1, X, X, X, X, X};
        CASE("12a ties", I1, C1, ga, da, ea);
        CASE("12b ties (images listed 2, 1)", I21, C1, gb, db, eb);
    }
    // 13 maxdets: image i has r_i - 1 far FPs above its GT-box dt
    {
        static const int r[5] = {1, 5, 11, 100, 101};
        static const int imgs[5] = {1, 2, 3, 4, 5};
        gbox g[5];
        dbox d[400];
        int i, j, nd = 0;
        static const double e[12] = {X, X, X, X, X, X, .2, .4, .8, X, X, X};
        for (i = 0; i < 5; ++i) {
            gbox gg = GT(i + 1, 1, 0, 0, 50, 50);
            g[i] = gg;
            for (j = 0; j < r[i] - 1; ++j) {
                dbox dd = DTF(i + 1, 1, j, .9);
                d[nd++] = dd;
            }
            {
                dbox dd = DT(i + 1, 1, 0, 0, 50, 50, .5);
                d[nd++] = dd;
            }
        }
        mr_case("13 maxdets", imgs, 5, C1, 1, g, 5, d, nd, e);
    }
    // 14 recall10: AP = sum_j c_j j / (2j - 1) / 101; recThrs[70] = 0.7000000000000001 exceeds 7/10
    {
        gbox g[10];
        dbox d[20];
        int i;
        static const double e[12] = {.6105064301551442, .6105064301551442, .6105064301551442, -1, .6105064301551442, -1, .1, .5, 1, -1, 1, -1};
        for (i = 0; i < 10; ++i) {
            gbox gg = GT(1, 1, 100 * i, 0, 50, 50);
            dbox t = DT(1, 1, 100 * i, 0, 50, 50, (900 - 50 * i) / 1000.0);
            dbox f = DT(1, 1, 100 * i, 300, 50, 50, (880 - 50 * i) / 1000.0);
            g[i] = gg;
            d[2 * i] = t;
            d[2 * i + 1] = f;
        }
        mr_case("14 recall10", I1, 1, C1, 1, g, 10, d, 20, e);
        {
            // the sum, written out
            static const int c[10] = {11, 10, 10, 10, 10, 10, 9, 11, 10, 10};
            double sum = 0;
            for (i = 0; i < 10; ++i) sum += c[i] * (double)(i + 1) / (double)(2 * (i + 1) - 1);
            MR_CHECK(fabs(sum / 101 - .6105064301551442) <= 1e-12, "14: the oracle sum %.17g", sum / 101);
        }
    }
    // 15 small_only_missed: a dt on an ignored GT is ignored; npig 1 with no counted dt gives 0, not -1
    {
        static const gbox g[] = {GT(1, 1, 0, 0, 10, 10), GT(1, 1, 100, 0, 50, 50)};
        static const dbox d[] = {DT(1, 1, 100, 0, 50, 50, .9)};
        static const double e[12] = {51. / 101, 51. / 101, 51. / 101, 0, 1, -1, .5, .5, .5, 0, 1, -1};
        CASE("15 small_only_missed", I1, C1, g, d, e);
    }
    // 16 empty_dets: the dt file is [ \n ] \n
    {
        static const gbox g[] = {GT(1, 1, 0, 0, 50, 50)};
        static const double e[12] = {0, 0, 0, -1, 0, -1, 0, 0, 0, -1, 0, -1};
        map_result r;
        char *tsv = mr_tsv(I1, 1, C1, 1, g, 1);
        memset(&r, 0, sizeof r);
        if (mr_eval(tsv, "[\n]\n", 0, &r, 0) == 0) {
            mr_cmp("16 empty_dets", &r, e, 1e-12);
            map_result_free(&r);
        } else MR_CHECK(0, "16 empty_dets: could not evaluate");
        free(tsv);
    }
    // 17 no_gt
    {
        static const dbox d[] = {DT(1, 1, 0, 0, 50, 50, .9)};
        static const double e[12] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
        map_result r;
        char *json = mr_json(d, 1);
        memset(&r, 0, sizeof r);
        if (mr_eval("MAPGT\t1\t1\t1\t0\n1\t1000\t1000\n1\n", json, 0, &r, 0) == 0) {
            mr_cmp("17a no_gt", &r, e, 1e-12);
            map_result_free(&r);
        } else MR_CHECK(0, "17a no_gt: could not evaluate");
        memset(&r, 0, sizeof r);
        if (mr_eval("MAPGT\t1\t0\t0\t0\n", "[]", 0, &r, 0) == 0) {
            mr_cmp("17b no_gt", &r, e, 1e-12);
            map_result_free(&r);
        } else MR_CHECK(0, "17b no_gt: could not evaluate");
        free(json);
    }
    // 18 cat_nogt: category 3 is listed without annotation and stays -1
    {
        static const gbox g[] = {GT(1, 1, 0, 0, 50, 50)};
        static const dbox d[] = {DT(1, 1, 0, 0, 50, 50, .9), DT(1, 3, 0, 0, 50, 50, .8)};
        static const double e[12] = {1, 1, 1, -1, 1, -1, 1, 1, 1, -1, 1, -1};
        CASE("18 cat_nogt", I1, C13, g, d, e);
    }
    // 19 images: a FP in a GT-less image counts; a GT-only image is a miss
    {
        static const gbox g[] = {GT(1, 1, 0, 0, 50, 50), GT(3, 1, 0, 0, 50, 50)};
        static const dbox d[] = {DT(1, 1, 0, 0, 50, 50, .8), DT(2, 1, 0, 0, 50, 50, .9)};
        static const double e[12] = {25.5 / 101, 25.5 / 101, 25.5 / 101, -1, 25.5 / 101, -1, .5, .5, .5, -1, .5, -1};
        CASE("19 images", I123, C1, g, d, e);
    }
    // 20 cat_match: a dt of category 2 does not match the category 1 GT
    {
        static const gbox g[] = {GT(1, 1, 0, 0, 50, 50)};
        static const dbox d[] = {DT(1, 2, 0, 0, 50, 50, .9), DT(1, 1, 0, 0, 50, 50, .8)};
        static const double e[12] = {1, 1, 1, -1, 1, -1, 1, 1, 1, -1, 1, -1};
        CASE("20 cat_match", I1, C12, g, d, e);
    }
    // 21 unknown_cat: dropped and counted
    {
        static const gbox g[] = {GT(1, 1, 0, 0, 50, 50)};
        static const dbox d[] = {DT(1, 7, 0, 0, 50, 50, .9), DT(1, 1, 0, 0, 50, 50, .8)};
        map_result r;
        char *tsv = mr_tsv(I1, 1, C1, 1, g, 1), *json = mr_json(d, 2);
        memset(&r, 0, sizeof r);
        if (mr_eval(tsv, json, 0, &r, 0) == 0) {
            MR_CHECK(mr_finite(r.stats[0]) && fabs(r.stats[0] - 1) <= 1e-12, "21 unknown_cat: AP %.17g", r.stats[0]);
            MR_CHECK(r.n_dropped == 1, "21 unknown_cat: n_dropped %d", r.n_dropped);
            map_result_free(&r);
        } else MR_CHECK(0, "21 unknown_cat: could not evaluate");
        free(tsv);
        free(json);
    }
    // 22 unknown_image: refused, the message holds the id and the detection number
    {
        static const gbox g[] = {GT(1, 1, 0, 0, 50, 50)};
        static const dbox d[] = {DT(1, 1, 0, 0, 50, 50, .9), DT(5, 1, 0, 0, 50, 50, .8)};
        map_result r;
        char err[256] = "";
        map_gt *gt = 0;
        map_dets *dd = 0;
        map_params p;
        char *tsv = mr_tsv(I1, 1, C1, 1, g, 1), *json = mr_json(d, 2);
        char e2[256];
        int rc;
        memset(&r, 0, sizeof r);
        map_params_default(&p);
        if (map_gt_parse("g", tsv, strlen(tsv), &gt, e2, sizeof e2) || map_dets_parse("d", json, strlen(json), &dd, e2, sizeof e2)) {
            MR_CHECK(0, "22 unknown_image: parse: %s", e2);
        } else {
            rc = map_evaluate(gt, dd, &p, &r, err, sizeof err);
            MR_CHECK(rc == -1, "22 unknown_image: map_evaluate returned %d", rc);
            MR_CHECK(strstr(err, "image id 5") != 0, "22 unknown_image: message lacks the image id: '%s'", err);
            MR_CHECK(strstr(err, "detection 1 ") != 0, "22 unknown_image: message lacks the detection number: '%s'", err);
            map_gt_free(gt);
            map_dets_free(dd);
        }
        free(tsv);
        free(json);
    }
    // 23 two_cats
    {
        static const gbox g[] = {GT(1, 1, 0, 0, 50, 50), GT(1, 2, 0, 0, 50, 50)};
        static const dbox d[] = {DT(1, 1, 0, 0, 50, 50, .9), DTF(1, 2, 0, .9), DT(1, 2, 0, 0, 50, 50, .5)};
        static const double e[12] = {.75, .75, .75, -1, .75, -1, .5, 1, 1, -1, 1, -1};
        CASE("23 two_cats", I1, C12, g, d, e);
    }
}

// ---------------------------------------------------------------- 24 thr_clamp
static void mr_thr_clamp(void)
{
    static const gbox g[] = {GT(1, 1, 0, 0, 100, 100)};
    static const double h[3] = {100 * (1 - 1e-12), 100 * (1 - 1e-9), 100};
    static const char *what[3] = {"1 - 1e-12", "1 - 1e-9", "identical"};
    static const double want[3] = {1, 0, 1};   // recall, and the precision at every recThr
    int k, ri;
    for (k = 0; k < 3; ++k) {
        dbox d[1] = {DT(1, 1, 0, 0, 100, 100, .9)};
        map_params p;
        map_result r;
        char *tsv, *json;
        d[0].b[3] = h[k];
        map_params_default(&p);
        p.n_iou = 1;
        p.iou_thrs[0] = 1.0;
        tsv = mr_tsv(I1, 1, C1, 1, g, 1);
        json = mr_json(d, 1);
        memset(&r, 0, sizeof r);
        if (mr_eval(tsv, json, &p, &r, 0) == 0) {
            double rec = MAP_R(&r, 0, 0, 0, 2);
            int ok = 1;
            MR_CHECK(r.T == 1 && r.R == 101 && r.K == 1 && r.A == 4 && r.M == 3, "24 thr_clamp: shape %d %d %d %d %d", r.T, r.R, r.K, r.A, r.M);
            MR_CHECK(mr_finite(rec) && fabs(rec - want[k]) <= 1e-12, "24 thr_clamp %s: recall %.17g, expected %g", what[k], rec, want[k]);
            for (ri = 0; ri < 101; ++ri) {
                double pr = MAP_P(&r, 0, ri, 0, 0, 2);
                if (!mr_finite(pr) || fabs(pr - want[k]) > 1e-12) ok = 0;
            }
            MR_CHECK(ok, "24 thr_clamp %s: precision is not %g at every recall threshold", what[k], want[k]);
            map_result_free(&r);
        } else MR_CHECK(0, "24 thr_clamp %s: could not evaluate", what[k]);
        free(tsv);
        free(json);
    }
}

// ---------------------------------------------------------------- 25 print
static char *mr_capture(const map_params *p, const double stats[12])
{
    FILE *f = tmpfile();
    long n;
    char *s;
    map_print_summary(f, p, stats);
    n = ftell(f);
    rewind(f);
    s = calloc((size_t)n + 1, 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) s[0] = 0;
    fclose(f);
    return s;
}

static void mr_print(void)
{
    // title, type, IoU text, area text, maxDets of each of the 12 lines
    static const struct {
        const char *title, *type, *iou, *area;
        int maxdets;
    } L[12] = {
        {"Average Precision", "(AP)", "0.50:0.95", "all", 100}, {"Average Precision", "(AP)", "0.50", "all", 100},
        {"Average Precision", "(AP)", "0.75", "all", 100},      {"Average Precision", "(AP)", "0.50:0.95", "small", 100},
        {"Average Precision", "(AP)", "0.50:0.95", "medium", 100}, {"Average Precision", "(AP)", "0.50:0.95", "large", 100},
        {"Average Recall", "(AR)", "0.50:0.95", "all", 1},      {"Average Recall", "(AR)", "0.50:0.95", "all", 10},
        {"Average Recall", "(AR)", "0.50:0.95", "all", 100},    {"Average Recall", "(AR)", "0.50:0.95", "small", 100},
        {"Average Recall", "(AR)", "0.50:0.95", "medium", 100}, {"Average Recall", "(AR)", "0.50:0.95", "large", 100},
    };
    static const gbox g[] = {GT(1, 1, 10, 10, 50, 50)};
    static const dbox d[] = {DT(1, 1, 10, 10, 50, 50, .9)};
    static const dbox d17[] = {DT(1, 1, 0, 0, 50, 50, .9)};
    int which;
    for (which = 0; which < 2; ++which) {
        map_result r;
        map_params p;
        char *tsv, *json;
        memset(&r, 0, sizeof r);
        map_params_default(&p);
        if (which == 0) {
            tsv = mr_tsv(I1, 1, C1, 1, g, 1);
            json = mr_json(d, 1);
        } else {
            tsv = malloc(64);
            strcpy(tsv, "MAPGT\t1\t1\t1\t0\n1\t1000\t1000\n1\n");
            json = mr_json(d17, 1);
        }
        if (mr_eval(tsv, json, &p, &r, 0) == 0) {
            char want[2048] = "", line[256];
            char *got;
            int i;
            for (i = 0; i < 12; ++i) {
                snprintf(line, sizeof line, " %-18s %s @[ IoU=%-9s | area=%6s | maxDets=%3d ] = %0.3f\n", L[i].title, L[i].type, L[i].iou, L[i].area,
                         L[i].maxdets, r.stats[i]);
                strcat(want, line);
            }
            got = mr_capture(&p, r.stats);
            MR_CHECK(strcmp(got, want) == 0, "25 print (%s): text differs\n--- got\n%s--- want\n%s", which ? "17a" : "2", got, want);
            if (which == 0) {
                static const char first[] = " Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 1.000\n";
                MR_CHECK(strncmp(got, first, strlen(first)) == 0, "25 print: first line of 2: '%.90s'", got);
            } else {
                MR_CHECK(strstr(got, " Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = -1.000\n") != 0, "25 print: medium AR line of 17a missing");
            }
            free(got);
            map_result_free(&r);
        } else MR_CHECK(0, "25 print: could not evaluate");
        free(tsv);
        free(json);
    }
}

// ---------------------------------------------------------------- 26 params
static void mr_params(void)
{
    static const gbox g[] = {GT(1, 1, 0, 0, 50, 50)};
    static const dbox d[] = {DT(1, 1, 0, 0, 50, 50, .9)};
    char *tsv = mr_tsv(I1, 1, C1, 1, g, 1), *json = mr_json(d, 1);
    map_gt *gt = 0;
    map_dets *dd = 0;
    char err[256];
    int k;
    map_params p;
    map_result r;
    if (map_gt_parse("g", tsv, strlen(tsv), &gt, err, sizeof err) || map_dets_parse("d", json, strlen(json), &dd, err, sizeof err)) {
        MR_CHECK(0, "26 params: parse: %s", err);
        free(tsv);
        free(json);
        return;
    }
    // map_summarize wants A == 4 and M == 3
    for (k = 0; k < 2; ++k) {
        int rc;
        map_params_default(&p);
        if (k == 0) p.n_area = 3;
        else p.n_max = 2;
        memset(&r, 0, sizeof r);
        rc = map_evaluate(gt, dd, &p, &r, err, sizeof err);
        MR_CHECK(rc == 0, "26 params: %s evaluate refused: %s", k ? "M = 2" : "A = 3", err);
        if (rc == 0) {
            MR_CHECK(map_summarize(&p, &r) == -1, "26 params: map_summarize accepted %s", k ? "M = 2" : "A = 3");
            map_result_free(&r);
        }
    }
    // map_evaluate refuses
    for (k = 0; k < 9; ++k) {
        static const char *what[9] = {"iou_type 1", "n_iou 0", "n_rec 0", "n_max 0", "n_area 0", "descending maxDets", "n_iou 17", "n_rec 129", "n_max 9"};
        int rc;
        map_params_default(&p);
        switch (k) {
        case 0: p.iou_type = 1; break;
        case 1: p.n_iou = 0; break;
        case 2: p.n_rec = 0; break;
        case 3: p.n_max = 0; break;
        case 4: p.n_area = 0; break;
        case 5: p.max_dets[0] = 100; p.max_dets[1] = 10; p.max_dets[2] = 1; break;
        case 6: p.n_iou = 17; break;
        case 7: p.n_rec = 129; break;
        default: p.n_max = 9; break;
        }
        memset(&r, 0, sizeof r);
        err[0] = 0;
        rc = map_evaluate(gt, dd, &p, &r, err, sizeof err);
        MR_CHECK(rc == -1, "26 params: %s was not refused", what[k]);
        MR_CHECK(rc == 0 || err[0] != 0, "26 params: %s refused without a message", what[k]);
        if (rc == 0) map_result_free(&r);
    }
    map_gt_free(gt);
    map_dets_free(dd);
    free(tsv);
    free(json);
}

int main(void)
{
    printf("sort\n");
    mr_sort();
    printf("cases 2-23\n");
    mr_cases();
    printf("thr_clamp\n");
    mr_thr_clamp();
    printf("print\n");
    mr_print();
    printf("params\n");
    mr_params();
    if (mr_fails) {
        printf("mapref: FAIL (%d of %d checks)\n", mr_fails, mr_checks);
        return 1;
    }
    printf("mapref: PASS (%d checks)\n", mr_checks);
    return 0;
}
