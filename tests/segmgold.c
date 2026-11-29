// Mask code (src/rle.c) and mask AP (src/map.c, MAP_SEGM) against pycocotools 2.0.11, through the golden files that
// tools/gen_segm_golden.py writes (tests/golden/rle_*, segm_*). The test never runs Python.
//
//   16 stale          segm_manifest.txt holds the FNV-1a 64 of the three tools and the size and FNV-1a 64 of every file
//   17 gold_poly      rle_poly.txt: rle_from_poly gives pycocotools' counts, rle_to_string its string
//   18 gold_mask      rle_mask.txt: encode, decode, area, bbox, string
//   19 gold_merge     rle_merge of the rasterised polygons equals merge(frPyObjects(...))
//   20 gold_iou       rle_iou_matrix equals mask.iou, to 1e-12
//   21 gold_string    both directions of the compressed string
//   22 gold_ap        for each set of the manifest, map_evaluate (MAP_SEGM) equals segm_<set>.exp: stats, precmean,
//                     every recall to 1e-9 and the 12 summary lines exactly
//   23 gold_manifest  the manifest lists every set, the rle_* files, the round trip and the box view of `jitter`
//
// Run from the repository root. Comparators fail on a non-finite value first, by bit pattern.
#include "map.h"
#include "rle.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int sg_checks, sg_fails;

#define SG_CHECK(cond, ...)                \
    do {                                   \
        ++sg_checks;                       \
        if (!(cond)) {                     \
            ++sg_fails;                    \
            printf("  FAIL ");             \
            printf(__VA_ARGS__);           \
            printf("\n");                  \
        }                                  \
    } while (0)

// Non-finite by exponent bits of a value read back from a volatile object: -Ofast on Apple clang assumes that a double
// that is later used in arithmetic is never NaN or infinite, and folds a test on the bits of that very value to "finite".
static int sg_finite(double x)
{
    volatile double v = x;
    double w = v;
    uint64_t b;
    memcpy(&b, &w, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

// ---------------------------------------------------------------- files and hashes
static uint64_t sg_fnv1a64(const unsigned char *p, size_t n)
{
    uint64_t h = 0xCBF29CE484222325ULL;
    size_t i;
    for (i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ULL;
    return h;
}

static char *sg_read(const char *path, size_t *len)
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

// One manifest entry against the bytes of the file: size and hash. 1 when they agree.
static int sg_entry_ok(size_t want_size, uint64_t want_hash, const unsigned char *data, size_t len)
{
    return len == want_size && sg_fnv1a64(data, len) == want_hash;
}

// ---------------------------------------------------------------- field helpers
// split a line at TABs in place; returns the number of fields
static int sg_split(char *line, char **f, int max)
{
    int n = 0;
    char *p = line;
    for (;;) {
        char *q = strchr(p, '\t');
        if (n < max) f[n] = p;
        ++n;
        if (!q) break;
        *q = 0;
        p = q + 1;
    }
    return n < max ? n : max;
}

// "a,b,c" -> doubles (strtod round trips the repr of a golden)
static size_t sg_doubles(const char *s, double **out)
{
    size_t n = 0, cap = 16;
    double *a = malloc(cap * sizeof *a);
    const char *p = s;
    while (*p) {
        char *e;
        double v = strtod(p, &e);
        if (e == p) break;
        if (n == cap) {
            cap *= 2;
            a = realloc(a, cap * sizeof *a);
        }
        a[n++] = v;
        p = *e == ',' ? e + 1 : e;
    }
    *out = a;
    return n;
}

static size_t sg_u32s(const char *s, uint32_t **out)
{
    size_t n = 0, cap = 16;
    uint32_t *a = malloc(cap * sizeof *a);
    const char *p = s;
    while (*p) {
        char *e;
        unsigned long long v = strtoull(p, &e, 10);
        if (e == p) break;
        if (n == cap) {
            cap *= 2;
            a = realloc(a, cap * sizeof *a);
        }
        a[n++] = (uint32_t)v;
        p = *e == ',' ? e + 1 : e;
    }
    *out = a;
    return n;
}

// the lines of a golden file with the tag `tag`: calls check(fields, nfields, line number); returns the number of lines
typedef void (*sg_line_fn)(char **f, int nf, int ln);

static int sg_each_line(const char *path, const char *tag, int min_lines, sg_line_fn check)
{
    size_t len;
    char *txt = sg_read(path, &len), *line, *save = 0;
    int n = 0;
    if (!txt) {
        SG_CHECK(0, "stale golden: run tools/gen_segm_golden.py --write (cannot read %s)", path);
        return 0;
    }
    for (line = strtok_r(txt, "\n", &save); line; line = strtok_r(0, "\n", &save)) {
        char *f[64];
        int nf = sg_split(line, f, 64);
        if (nf < 1 || strcmp(f[0], tag) != 0) {
            SG_CHECK(0, "%s: line %d does not start with '%s'", path, n + 1, tag);
            continue;
        }
        check(f, nf, ++n);
    }
    SG_CHECK(n >= min_lines, "%s: %d lines, at least %d expected", path, n, min_lines);
    free(txt);
    return n;
}

// ---------------------------------------------------------------- 17 gold_poly
static int sg_poly_bad;

static void sg_poly_line(char **f, int nf, int ln)
{
    // poly <h> <w> <x,y,...> <counts> <string>
    uint32_t h, w;
    double *xy;
    uint32_t *want;
    size_t nn, nw;
    rle_t r;
    const char *why = 0;
    char *s;
    int ok = 1;
    if (nf != 6) {
        SG_CHECK(0, "gold_poly line %d: %d fields", ln, nf);
        return;
    }
    h = (uint32_t)atoi(f[1]);
    w = (uint32_t)atoi(f[2]);
    nn = sg_doubles(f[3], &xy);
    nw = sg_u32s(f[4], &want);
    if (rle_from_poly(&r, xy, nn / 2, h, w, &why) != 0) {
        SG_CHECK(0, "gold_poly line %d: refused (%s)", ln, why ? why : "");
        ++sg_poly_bad;
    } else {
        s = rle_to_string(r.cnts, r.m);
        ok = r.m == nw && memcmp(r.cnts, want, nw * sizeof *want) == 0;
        SG_CHECK(ok, "gold_poly line %d (%ux%u, %zu numbers): counts differ from pycocotools", ln, (unsigned)h, (unsigned)w, nn);
        SG_CHECK(s && strcmp(s, f[5]) == 0, "gold_poly line %d: string '%s', pycocotools '%s'", ln, s ? s : "(null)", f[5]);
        if (!ok) ++sg_poly_bad;
        free(s);
        rle_free(&r);
    }
    free(xy);
    free(want);
}

// ---------------------------------------------------------------- 18 gold_mask
static void sg_mask_line(char **f, int nf, int ln)
{
    // mask <h> <w> <bits> <counts> <string> <area> <x,y,w,h>
    uint32_t h, w, *want;
    size_t len, nw;
    uint8_t *m, *back;
    rle_t r;
    char *s;
    double bb[4], wb[4];
    if (nf != 8) {
        SG_CHECK(0, "gold_mask line %d: %d fields", ln, nf);
        return;
    }
    h = (uint32_t)atoi(f[1]);
    w = (uint32_t)atoi(f[2]);
    len = strlen(f[3]);
    SG_CHECK(len == (size_t)h * w, "gold_mask line %d: %zu bits for %ux%u", ln, len, (unsigned)h, (unsigned)w);
    if (len != (size_t)h * w) return;
    m = malloc(len + 1);
    back = malloc(len + 1);
    for (nw = 0; nw < len; ++nw) m[nw] = (uint8_t)(f[3][nw] - '0');
    nw = sg_u32s(f[4], &want);
    if (rle_encode(&r, m, h, w) != 0) {
        SG_CHECK(0, "gold_mask line %d: encode refused", ln);
    } else {
        SG_CHECK(r.m == nw && memcmp(r.cnts, want, nw * sizeof *want) == 0, "gold_mask line %d: encode gives other counts", ln);
        memset(back, 9, len);
        SG_CHECK(rle_decode(&r, back) == 0 && memcmp(back, m, len) == 0, "gold_mask line %d: decode differs", ln);
        SG_CHECK(rle_area(r.cnts, r.m) == (uint64_t)strtoull(f[6], 0, 10), "gold_mask line %d: area %llu, pycocotools %s", ln, (unsigned long long)rle_area(r.cnts, r.m), f[6]);
        rle_bbox(h, r.cnts, r.m, bb);
        sscanf(f[7], "%lf,%lf,%lf,%lf", wb, wb + 1, wb + 2, wb + 3);
        SG_CHECK(bb[0] == wb[0] && bb[1] == wb[1] && bb[2] == wb[2] && bb[3] == wb[3], "gold_mask line %d: bbox [%g,%g,%g,%g], pycocotools [%g,%g,%g,%g]", ln, bb[0], bb[1],
                 bb[2], bb[3], wb[0], wb[1], wb[2], wb[3]);
        s = rle_to_string(r.cnts, r.m);
        SG_CHECK(s && strcmp(s, f[5]) == 0, "gold_mask line %d: string '%s', pycocotools '%s'", ln, s ? s : "(null)", f[5]);
        free(s);
        rle_free(&r);
    }
    // the string reads back to the counts
    {
        rle_t r2;
        size_t off = 0;
        const char *why = 0;
        if (rle_from_string(&r2, f[5], strlen(f[5]), h, w, &off, &why) == 0) {
            SG_CHECK(r2.m == nw && memcmp(r2.cnts, want, nw * sizeof *want) == 0 && rle_check(&r2, &why) == 0, "gold_mask line %d: the string reads back to other counts", ln);
            rle_free(&r2);
        } else {
            SG_CHECK(0, "gold_mask line %d: from_string refused: %s", ln, why ? why : "");
        }
    }
    free(m);
    free(back);
    free(want);
}

// ---------------------------------------------------------------- 19 gold_merge
static void sg_merge_line(char **f, int nf, int ln)
{
    // merge <h> <w> <poly;poly;...> <counts> <string>
    uint32_t h, w, *want;
    size_t np = 1, nw, i;
    char *p;
    rle_t *rs, out;
    int ok = 1;
    if (nf != 6) {
        SG_CHECK(0, "gold_merge line %d: %d fields", ln, nf);
        return;
    }
    h = (uint32_t)atoi(f[1]);
    w = (uint32_t)atoi(f[2]);
    for (p = f[3]; *p; ++p) np += *p == ';';
    rs = calloc(np, sizeof *rs);
    nw = sg_u32s(f[4], &want);
    p = f[3];
    for (i = 0; i < np; ++i) {
        char *q = strchr(p, ';');
        double *xy;
        size_t nn;
        const char *why = 0;
        if (q) *q = 0;
        nn = sg_doubles(p, &xy);
        if (rle_from_poly(rs + i, xy, nn / 2, h, w, &why)) {
            SG_CHECK(0, "gold_merge line %d: polygon %zu refused (%s)", ln, i, why ? why : "");
            ok = 0;
        }
        free(xy);
        p = q ? q + 1 : p + strlen(p);
    }
    if (ok) {
        if (rle_merge(&out, rs, np) != 0) {
            SG_CHECK(0, "gold_merge line %d: merge refused", ln);
        } else {
            char *s = rle_to_string(out.cnts, out.m);
            SG_CHECK(out.m == nw && memcmp(out.cnts, want, nw * sizeof *want) == 0, "gold_merge line %d (%zu polygons): the union differs from pycocotools", ln, np);
            SG_CHECK(s && strcmp(s, f[5]) == 0, "gold_merge line %d: string differs", ln);
            free(s);
            rle_free(&out);
        }
    }
    for (i = 0; i < np; ++i) rle_free(rs + i);
    free(rs);
    free(want);
}

// ---------------------------------------------------------------- 20 gold_iou
static int sg_iou_mismatch;

static void sg_iou_line(char **f, int nf, int ln)
{
    // iou <nd> <ng> <crowd bits> <h>x<w>:<string> ... <values>
    size_t nd, ng, i, nv;
    uint8_t crowd[64];
    rle_t *rs;
    double *want, *got;
    int ok = 1;
    if (nf < 5) {
        SG_CHECK(0, "gold_iou line %d: %d fields", ln, nf);
        return;
    }
    nd = (size_t)atoi(f[1]);
    ng = (size_t)atoi(f[2]);
    if (ng > 64 || nf != (int)(5 + nd + ng)) {
        SG_CHECK(0, "gold_iou line %d: %d fields for %zu dts and %zu gts", ln, nf, nd, ng);
        return;
    }
    for (i = 0; i < ng; ++i) crowd[i] = (uint8_t)(f[3][i] - '0');
    rs = calloc(nd + ng, sizeof *rs);
    for (i = 0; i < nd + ng; ++i) {
        uint32_t h, w;
        char *colon = strchr(f[4 + i], ':');
        size_t off = 0;
        const char *why = 0;
        if (!colon || sscanf(f[4 + i], "%ux%u", &h, &w) != 2 || rle_from_string(rs + i, colon + 1, strlen(colon + 1), h, w, &off, &why)) {
            SG_CHECK(0, "gold_iou line %d: RLE %zu does not read", ln, i);
            ok = 0;
            break;
        }
    }
    nv = sg_doubles(f[4 + nd + ng], &want);
    got = malloc((nd * ng + 1) * sizeof *got);
    if (ok) {
        SG_CHECK(nv == nd * ng, "gold_iou line %d: %zu values for %zu x %zu", ln, nv, nd, ng);
        if (nv == nd * ng) {
            rle_iou_matrix(rs, nd, rs + nd, ng, crowd, got);
            for (i = 0; i < nv; ++i) {
                int good = sg_finite(got[i]) && sg_finite(want[i]) && fabs(got[i] - want[i]) <= 1e-12;
                SG_CHECK(good, "gold_iou line %d entry %zu: %.17g, pycocotools %.17g", ln, i, got[i], want[i]);
                if (!good) ++sg_iou_mismatch;
            }
        }
    }
    for (i = 0; i < nd + ng; ++i) rle_free(rs + i);
    free(rs);
    free(want);
    free(got);
}

// ---------------------------------------------------------------- 21 gold_string
static void sg_string_line(char **f, int nf, int ln)
{
    // string <counts> <string>
    uint32_t *c;
    size_t n;
    char *s;
    rle_t r;
    size_t off = 0;
    const char *why = 0;
    if (nf != 3) {
        SG_CHECK(0, "gold_string line %d: %d fields", ln, nf);
        return;
    }
    n = sg_u32s(f[1], &c);
    s = rle_to_string(c, n);
    SG_CHECK(s && strcmp(s, f[2]) == 0, "gold_string line %d: to_string '%s', pycocotools '%s'", ln, s ? s : "(null)", f[2]);
    if (rle_from_string(&r, f[2], strlen(f[2]), 1, 1, &off, &why) == 0) {
        SG_CHECK(r.m == n && memcmp(r.cnts, c, n * sizeof *c) == 0, "gold_string line %d: from_string('%s') gives other counts", ln, f[2]);
        rle_free(&r);
    } else {
        SG_CHECK(0, "gold_string line %d: from_string('%s') refused: %s at %zu", ln, f[2], why ? why : "", off);
    }
    free(s);
    free(c);
}

// ---------------------------------------------------------------- 22 gold_ap
static char *sg_capture(const map_params *p, const double stats[12])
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

// 1 when the pair fails: either side not finite, or apart by more than 1e-9
static int sg_bad(double got, double want)
{
    if (!sg_finite(got) || !sg_finite(want)) return 1;
    return fabs(got - want) > 1e-9;
}

// the comparison itself can fail: a NaN on either side, an infinity, a difference of 2e-9
static void sg_selftest(void)
{
    uint64_t nanbits = 0x7ff8000000000000ULL, infbits = 0x7ff0000000000000ULL;
    double nan_, inf_;
    memcpy(&nan_, &nanbits, sizeof nan_);
    memcpy(&inf_, &infbits, sizeof inf_);
    SG_CHECK(!sg_bad(0.25, 0.25), "sg_bad rejects equal values");
    SG_CHECK(!sg_bad(0.25, 0.25 + 5e-10), "sg_bad rejects a difference of 5e-10");
    SG_CHECK(sg_bad(0.25, 0.25 + 2e-9), "sg_bad accepts a difference of 2e-9");
    SG_CHECK(sg_bad(nan_, 0.25), "sg_bad accepts a NaN value");
    SG_CHECK(sg_bad(0.25, nan_), "sg_bad accepts a NaN expectation");
    SG_CHECK(sg_bad(inf_, 0.25) && sg_bad(0.25, inf_), "sg_bad accepts an infinity");
}

static int sg_close(const char *what, const char *set, double got, double want)
{
    if (!sg_finite(got) || !sg_finite(want)) {
        SG_CHECK(0, "%s %s: %s is not finite", set, what, sg_finite(got) ? "the expected value" : "the value");
        return 0;
    }
    if (sg_bad(got, want)) {
        SG_CHECK(0, "%s %s: got %.17g, pycocotools %.17g", set, what, got, want);
        return 0;
    }
    ++sg_checks;
    return 1;
}

// compare a result with the lines of an .exp file; iou_type only changes how the files are read
static void sg_compare_exp(const char *set, const map_params *p, map_result *r, const char *exp_path)
{
    char *exp, *line, *save = 0, *summary;
    size_t len;
    int nstats = 0, nprec = 0, nrec = 0, nsum = 0, bad = 0, i;
    char *want_sum[12];
    exp = sg_read(exp_path, &len);
    if (!exp) {
        SG_CHECK(0, "%s: cannot read %s", set, exp_path);
        return;
    }
    for (line = strtok_r(exp, "\n", &save); line; line = strtok_r(0, "\n", &save)) {
        char *s2 = 0, *tag = strtok_r(line, "\t", &s2);
        char *f[16];
        int nf = 0;
        if (!tag) continue;
        if (strcmp(tag, "summary") == 0) {
            char *text = line + strlen("summary") + 1;
            if (nsum < 12) want_sum[nsum] = text;
            ++nsum;
            continue;
        }
        while (nf < 16 && (f[nf] = strtok_r(0, "\t", &s2))) ++nf;
        if (strcmp(tag, "stats") == 0) {
            static const char *lbl[12] = {"AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"};
            SG_CHECK(nf == 12, "%s: stats line has %d values", set, nf);
            for (i = 0; i < nf && i < 12; ++i) bad += !sg_close(lbl[i], set, r->stats[i], strtod(f[i], 0));
            ++nstats;
        } else if (strcmp(tag, "precmean") == 0 && nf == 4) {
            int k = atoi(f[0]), a = atoi(f[1]), m = atoi(f[2]);
            double want = strtod(f[3], 0), sum = 0;
            char what[64];
            int t, ri;
            if (k >= r->K || a >= r->A || m >= r->M) {
                SG_CHECK(0, "%s: precmean index (%d, %d, %d) outside the result", set, k, a, m);
                continue;
            }
            if (MAP_P(r, 0, 0, k, a, m) > -1) {
                for (t = 0; t < r->T; ++t) {
                    for (ri = 0; ri < r->R; ++ri) sum += MAP_P(r, t, ri, k, a, m);
                }
                sum /= (double)r->T * r->R;
            } else sum = -1;
            snprintf(what, sizeof what, "precmean(k=%d,a=%d,m=%d)", k, a, m);
            bad += !sg_close(what, set, sum, want);
            ++nprec;
        } else if (strcmp(tag, "recall") == 0 && nf == 5) {
            int t = atoi(f[0]), k = atoi(f[1]), a = atoi(f[2]), m = atoi(f[3]);
            char what[64];
            if (t >= r->T || k >= r->K || a >= r->A || m >= r->M) {
                SG_CHECK(0, "%s: recall index (%d, %d, %d, %d) outside the result", set, t, k, a, m);
                continue;
            }
            snprintf(what, sizeof what, "recall(t=%d,k=%d,a=%d,m=%d)", t, k, a, m);
            bad += !sg_close(what, set, MAP_R(r, t, k, a, m), strtod(f[4], 0));
            ++nrec;
        }
        if (bad > 20) {
            printf("  ... %s: stopping after %d bad numbers\n", set, bad);
            break;
        }
    }
    SG_CHECK(nstats == 1, "%s: %d stats lines", set, nstats);
    SG_CHECK(nprec == r->K * r->A * r->M, "%s: %d precmean lines, expected %d", set, nprec, r->K * r->A * r->M);
    SG_CHECK(nrec == r->T * r->K * r->A * r->M, "%s: %d recall lines, expected %d", set, nrec, r->T * r->K * r->A * r->M);
    SG_CHECK(nsum == 12, "%s: %d summary lines", set, nsum);
    if (nsum == 12) {
        char *lines[12];
        char *s3 = 0, *ln;
        int n = 0;
        summary = sg_capture(p, r->stats);
        for (ln = strtok_r(summary, "\n", &s3); ln && n < 12; ln = strtok_r(0, "\n", &s3)) lines[n++] = ln;
        SG_CHECK(n == 12, "%s: the C summary has %d lines", set, n);
        for (i = 0; i < n; ++i) SG_CHECK(strcmp(lines[i], want_sum[i]) == 0, "%s: summary line %d\n  C:           '%s'\n  pycocotools: '%s'", set, i, lines[i], want_sum[i]);
        free(summary);
    }
    free(exp);
}

static void sg_set(const char *set)
{
    char path[2200], err[512];
    map_gt *g = 0;
    map_dets *d = 0;
    map_params p;
    map_result r;
    memset(&r, 0, sizeof r);
    snprintf(path, sizeof path, "tests/golden/segm_%s.tsv", set);
    if (map_gt_read(path, &g, err, sizeof err)) {
        SG_CHECK(0, "%s: %s", set, err);
        return;
    }
    SG_CHECK(map_gt_version(g) == 2, "%s: the ground truth is version %d", set, map_gt_version(g));
    snprintf(path, sizeof path, "tests/golden/segm_%s.json", set);
    if (map_dets_read_ex(path, MAP_SEGM, &d, err, sizeof err)) {
        SG_CHECK(0, "%s: %s", set, err);
        map_gt_free(g);
        return;
    }
    map_params_default(&p);
    p.iou_type = MAP_SEGM;
    if (map_evaluate(g, d, &p, &r, err, sizeof err)) {
        SG_CHECK(0, "%s: map_evaluate: %s", set, err);
        map_gt_free(g);
        map_dets_free(d);
        return;
    }
    SG_CHECK(map_summarize(&p, &r) == 0, "%s: map_summarize", set);
    SG_CHECK(strcmp(set, "catnogt") == 0 ? r.n_dropped > 0 : r.n_dropped == 0, "%s: n_dropped %d", set, r.n_dropped);
    SG_CHECK(map_dets_box_mode(d) == (strcmp(set, "boxmode") == 0 || strcmp(set, "boundsbox") == 0), "%s: box mode is %d", set, map_dets_box_mode(d));
    snprintf(path, sizeof path, "tests/golden/segm_%s.exp", set);
    sg_compare_exp(set, &p, &r, path);
    map_result_free(&r);
    map_gt_free(g);
    map_dets_free(d);
}

// ---------------------------------------------------------------- 16 stale, 23 gold_manifest
static void sg_stale_selftest(void)
{
    // the hash: published FNV-1a 64 test vectors
    SG_CHECK(sg_fnv1a64((const unsigned char *)"", 0) == 0xcbf29ce484222325ULL, "fnv1a64 of the empty string");
    SG_CHECK(sg_fnv1a64((const unsigned char *)"a", 1) == 0xaf63dc4c8601ec8cULL, "fnv1a64 of 'a'");
    SG_CHECK(sg_fnv1a64((const unsigned char *)"foobar", 6) == 0x85944171f73967e8ULL, "fnv1a64 of 'foobar'");
    {
        // an entry accepts its file, and refuses a one-byte flip of the same size, a size change, a wrong hash
        unsigned char data[16];
        unsigned char flip[16];
        uint64_t h;
        memcpy(data, "0123456789abcdef", 16);
        memcpy(flip, data, 16);
        flip[7] ^= 1;
        h = sg_fnv1a64(data, 16);
        SG_CHECK(sg_entry_ok(16, h, data, 16), "stale: an unchanged file was refused");
        SG_CHECK(!sg_entry_ok(16, h, flip, 16), "stale: a same-size one-byte change was accepted");
        SG_CHECK(!sg_entry_ok(15, h, data, 15), "stale: a shorter file was accepted");
        SG_CHECK(!sg_entry_ok(16, h ^ 1, data, 16), "stale: a wrong hash was accepted");
    }
}

static int sg_stale_check(const char *path, size_t want_size, uint64_t want_hash, int is_tool)
{
    size_t len;
    char *b = sg_read(path, &len);
    int ok;
    if (!b) {
        printf("  stale golden: run tools/gen_segm_golden.py --write (cannot read %s)\n", path);
        return 0;
    }
    ok = is_tool ? sg_fnv1a64((const unsigned char *)b, len) == want_hash : sg_entry_ok(want_size, want_hash, (const unsigned char *)b, len);
    free(b);
    if (!ok) printf("  stale golden: run tools/gen_segm_golden.py --write (%s changed)\n", path);
    return ok;
}

static char sg_listed[256][160];   // every file of the manifest
static int sg_nlisted;

static int sg_is_listed(const char *path)
{
    int i;
    for (i = 0; i < sg_nlisted; ++i) {
        if (strcmp(sg_listed[i], path) == 0) return 1;
    }
    return 0;
}

static int sg_sets(char names[][64], int max)
{
    size_t len;
    char *txt = sg_read("tests/golden/segm_manifest.txt", &len);
    char *line, *save = 0;
    int n = 0, nfile = 0, ntool = 0;
    if (!txt) {
        SG_CHECK(0, "stale golden: run tools/gen_segm_golden.py --write (cannot read tests/golden/segm_manifest.txt)");
        return 0;
    }
    for (line = strtok_r(txt, "\n", &save); line; line = strtok_r(0, "\n", &save)) {
        char *s2 = 0, *tag = strtok_r(line, "\t", &s2);
        if (!tag || tag[0] == '#') continue;
        if (strcmp(tag, "set") == 0) {
            char *nm = strtok_r(0, "\t", &s2);
            if (nm && n < max) snprintf(names[n++], 64, "%s", nm);
        } else if (strcmp(tag, "tool") == 0) {
            char *path = strtok_r(0, "\t", &s2), *hash = strtok_r(0, "\t", &s2);
            SG_CHECK(path && hash, "manifest: malformed tool line");
            if (path && hash) {
                SG_CHECK(sg_stale_check(path, 0, strtoull(hash, 0, 16), 1), "stale: %s", path);
                ++ntool;
            }
        } else if (strcmp(tag, "file") == 0) {
            char *path = strtok_r(0, "\t", &s2), *size = strtok_r(0, "\t", &s2), *hash = strtok_r(0, "\t", &s2);
            SG_CHECK(path && size && hash, "manifest: malformed file line");
            if (path && size && hash) {
                SG_CHECK(sg_stale_check(path, (size_t)strtoull(size, 0, 10), strtoull(hash, 0, 16), 0), "stale: %s", path);
                if (sg_nlisted < 256) snprintf(sg_listed[sg_nlisted++], 160, "%s", path);
                ++nfile;
            }
        }
    }
    SG_CHECK(ntool == 3, "manifest: %d tool lines, expected 3 (gen_segm_golden.py, coco2tsv.py, gen_map_golden.py)", ntool);
    SG_CHECK(nfile >= 3 * n + 5 + 2 + 3, "manifest: %d file lines for %d sets", nfile, n);
    free(txt);
    return n;
}

// 23: every set and every other golden is in the manifest, and a set named in it has all its files
static void sg_manifest_coverage(char names[][64], int n)
{
    static const char *want_sets[] = {"masks_small", "jitter", "bounds", "boundsbox", "ties", "maxdets", "crowds", "nogt", "emptydets", "catnogt", "polygons", "boxmode",
                                      "jsonstyle", "emptymask"};
    static const char *want_files[] = {"rle_poly.txt", "rle_mask.txt", "rle_merge.txt", "rle_iou.txt", "rle_string.txt", "segm_roundtrip.json", "segm_roundtrip.tsv",
                                       "segm_jitter_v1.tsv", "segm_jitter_bbox.json", "segm_jitter_bbox.exp"};
    static const char *ext[3] = {"tsv", "json", "exp"};
    size_t i;
    int k, j;
    char path[512];
    for (i = 0; i < sizeof want_sets / sizeof want_sets[0]; ++i) {
        int found = 0;
        for (k = 0; k < n; ++k) found += strcmp(names[k], want_sets[i]) == 0;
        SG_CHECK(found == 1, "manifest: the set '%s' is listed %d times", want_sets[i], found);
    }
    for (k = 0; k < n; ++k) {
        for (j = 0; j < 3; ++j) {
            snprintf(path, sizeof path, "tests/golden/segm_%.64s.%s", names[k], ext[j]);
            SG_CHECK(sg_is_listed(path), "manifest: the set '%s' has no file %s", names[k], path);
        }
    }
    for (i = 0; i < sizeof want_files / sizeof want_files[0]; ++i) {
        snprintf(path, sizeof path, "tests/golden/%.100s", want_files[i]);
        SG_CHECK(sg_is_listed(path), "manifest: %s is not listed", path);
    }
}

int main(void)
{
    char names[32][64];
    int n, i;
    printf("compare\n");
    sg_selftest();
    printf("stale\n");
    sg_stale_selftest();
    n = sg_sets(names, 32);
    SG_CHECK(n >= 14, "manifest: %d sets", n);
    printf("gold_manifest\n");
    sg_manifest_coverage(names, n);
    printf("gold_poly\n");
    sg_poly_bad = 0;
    sg_each_line("tests/golden/rle_poly.txt", "poly", 650, sg_poly_line);
    printf("gold_mask\n");
    sg_each_line("tests/golden/rle_mask.txt", "mask", 150, sg_mask_line);
    printf("gold_merge\n");
    sg_each_line("tests/golden/rle_merge.txt", "merge", 100, sg_merge_line);
    printf("gold_iou\n");
    sg_each_line("tests/golden/rle_iou.txt", "iou", 60, sg_iou_line);
    printf("gold_string\n");
    sg_each_line("tests/golden/rle_string.txt", "string", 150, sg_string_line);
    printf("gold_ap\n");
    for (i = 0; i < n; ++i) {
        int before = sg_fails;
        sg_set(names[i]);
        printf("  %-14s %s\n", names[i], sg_fails == before ? "ok" : "FAIL");
    }
    if (sg_fails) {
        printf("segmgold: FAIL (%d of %d checks)\n", sg_fails, sg_checks);
        return 1;
    }
    printf("segmgold: PASS (%d checks, %d sets)\n", sg_checks, n);
    return 0;
}
