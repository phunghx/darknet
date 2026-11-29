// COCO box AP (src/map.c) against pycocotools 2.0.11, through the golden files that
// tools/gen_map_golden.py writes (tests/golden/map_*). The test never runs Python.
//
//   consts   map_params_default equals map_consts.txt (numpy, repr), bit for bit
//   golden   for each set of map_manifest.txt, map_evaluate on map_<set>.tsv + .json equals
//            map_<set>.exp: stats, the mean precision per (category, area, maxDets), every
//            recall, and the 12 summary lines exactly
//   stale    the manifest holds the FNV-1a 64 of tools/gen_map_golden.py, tools/coco2tsv.py and
//            the size and FNV-1a 64 of every golden file; the test recomputes them
//
// Run from the repository root. Comparators fail on a non-finite value first, by bit pattern.
#include "map.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int mg_checks, mg_fails;

#define MG_CHECK(cond, ...)                \
    do {                                   \
        ++mg_checks;                       \
        if (!(cond)) {                     \
            ++mg_fails;                    \
            printf("  FAIL ");             \
            printf(__VA_ARGS__);           \
            printf("\n");                  \
        }                                  \
    } while (0)

// Non-finite by exponent bits of a value read back from a volatile object: -Ofast on Apple clang assumes that a double
// that is later used in arithmetic is never NaN or infinite, and folds a test on the bits of that very value to "finite".
static int mg_finite(double x)
{
    volatile double v = x;
    double w = v;
    uint64_t b;
    memcpy(&b, &w, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

static int mg_same_bits(double a, double b)
{
    return memcmp(&a, &b, sizeof a) == 0;
}

// ---------------------------------------------------------------- files and hashes
static uint64_t mg_fnv1a64(const unsigned char *p, size_t n)
{
    uint64_t h = 0xCBF29CE484222325ULL;
    size_t i;
    for (i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ULL;
    return h;
}

static char *mg_read(const char *path, size_t *len)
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
static int mg_entry_ok(size_t want_size, uint64_t want_hash, const unsigned char *data, size_t len)
{
    return len == want_size && mg_fnv1a64(data, len) == want_hash;
}

// ---------------------------------------------------------------- consts
static void mg_consts(void)
{
    size_t len;
    char *txt = mg_read("tests/golden/map_consts.txt", &len);
    map_params p;
    char *line, *save = 0;
    int got_iou = 0, got_rec = 0, got_eps = 0, got_area = 0, got_max = 0;
    if (!txt) {
        MG_CHECK(0, "consts: cannot read tests/golden/map_consts.txt");
        return;
    }
    map_params_default(&p);
    for (line = strtok_r(txt, "\n", &save); line; line = strtok_r(0, "\n", &save)) {
        char *tok, *s2 = 0;
        char *tag = strtok_r(line, "\t", &s2);
        int n = 0;
        if (!tag) continue;
        if (strcmp(tag, "iou") == 0) {
            while ((tok = strtok_r(0, "\t", &s2))) {
                double v = strtod(tok, 0);
                MG_CHECK(n < p.n_iou && mg_same_bits(p.iou_thrs[n], v), "consts: iou[%d] is %.17g, numpy has %.17g", n, n < 16 ? p.iou_thrs[n] : 0.0, v);
                ++n;
            }
            MG_CHECK(n == p.n_iou, "consts: %d iou thresholds in the file, %d in the parameters", n, p.n_iou);
            ++got_iou;
        } else if (strcmp(tag, "rec") == 0) {
            while ((tok = strtok_r(0, "\t", &s2))) {
                double v = strtod(tok, 0);
                MG_CHECK(n < p.n_rec && mg_same_bits(p.rec_thrs[n], v), "consts: rec[%d] is %.17g, numpy has %.17g", n, n < 128 ? p.rec_thrs[n] : 0.0, v);
                ++n;
            }
            MG_CHECK(n == p.n_rec, "consts: %d recall thresholds in the file, %d in the parameters", n, p.n_rec);
            ++got_rec;
        } else if (strcmp(tag, "eps") == 0) {
            tok = strtok_r(0, "\t", &s2);
            MG_CHECK(tok && mg_same_bits(DBL_EPSILON, strtod(tok, 0)), "consts: eps %s differs from DBL_EPSILON", tok ? tok : "(none)");
            ++got_eps;
        } else if (strcmp(tag, "area") == 0) {
            char *lbl = strtok_r(0, "\t", &s2), *lo = strtok_r(0, "\t", &s2), *hi = strtok_r(0, "\t", &s2);
            int a, found = -1;
            MG_CHECK(lbl && lo && hi, "consts: malformed area line");
            if (!(lbl && lo && hi)) continue;
            for (a = 0; a < p.n_area; ++a) {
                if (strcmp(p.area_lbl[a], lbl) == 0) found = a;
            }
            MG_CHECK(found >= 0, "consts: area label '%s' is not in the parameters", lbl);
            if (found >= 0) {
                MG_CHECK(mg_same_bits(p.area_lo[found], strtod(lo, 0)), "consts: area %s lower bound %.17g, numpy has %s", lbl, p.area_lo[found], lo);
                MG_CHECK(mg_same_bits(p.area_hi[found], strtod(hi, 0)), "consts: area %s upper bound %.17g, numpy has %s", lbl, p.area_hi[found], hi);
            }
            ++got_area;
        } else if (strcmp(tag, "maxdets") == 0) {
            while ((tok = strtok_r(0, "\t", &s2))) {
                MG_CHECK(n < p.n_max && p.max_dets[n] == atoi(tok), "consts: maxDets[%d] is %d, pycocotools has %s", n, n < 8 ? p.max_dets[n] : 0, tok);
                ++n;
            }
            MG_CHECK(n == p.n_max, "consts: %d maxDets in the file, %d in the parameters", n, p.n_max);
            ++got_max;
        }
    }
    MG_CHECK(got_iou == 1 && got_rec == 1 && got_eps == 1 && got_area == p.n_area && got_max == 1, "consts: lines iou %d rec %d eps %d area %d maxdets %d", got_iou,
             got_rec, got_eps, got_area, got_max);
    free(txt);
}

// ---------------------------------------------------------------- golden
static char *mg_capture(const map_params *p, const double stats[12])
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

// 1 when the pair fails: either side not finite (fabs(got - NaN) > 1e-9 is false, so the expectation needs its own test), or apart by more than 1e-9
static int mg_bad(double got, double want)
{
    if (!mg_finite(got) || !mg_finite(want)) return 1;
    return fabs(got - want) > 1e-9;
}

// the comparison itself can fail: a NaN on either side, an infinity, a difference of 2e-9
static void mg_selftest(void)
{
    uint64_t nanbits = 0x7ff8000000000000ULL, infbits = 0x7ff0000000000000ULL;
    double nan_, inf_;
    memcpy(&nan_, &nanbits, sizeof nan_);
    memcpy(&inf_, &infbits, sizeof inf_);
    MG_CHECK(!mg_bad(0.25, 0.25), "mg_bad rejects equal values");
    MG_CHECK(!mg_bad(0.25, 0.25 + 5e-10), "mg_bad rejects a difference of 5e-10");
    MG_CHECK(mg_bad(0.25, 0.25 + 2e-9), "mg_bad accepts a difference of 2e-9");
    MG_CHECK(mg_bad(nan_, 0.25), "mg_bad accepts a NaN value");
    MG_CHECK(mg_bad(0.25, nan_), "mg_bad accepts a NaN expectation");
    MG_CHECK(mg_bad(inf_, 0.25) && mg_bad(0.25, inf_), "mg_bad accepts an infinity");
}

static int mg_close(const char *what, const char *set, double got, double want)
{
    if (!mg_finite(got) || !mg_finite(want)) {
        MG_CHECK(0, "%s %s: %s is not finite", set, what, mg_finite(got) ? "the expected value" : "the value");
        return 0;
    }
    if (mg_bad(got, want)) {
        MG_CHECK(0, "%s %s: got %.17g, pycocotools %.17g", set, what, got, want);
        return 0;
    }
    ++mg_checks;
    return 1;
}

static void mg_set(const char *set)
{
    char path[2200], *exp, *line, *save = 0;
    map_gt *g = 0;
    map_dets *d = 0;
    map_params p;
    map_result r;
    char err[512], *summary;
    size_t len;
    int rc, nstats = 0, nprec = 0, nrec = 0, nsum = 0, bad = 0, i;
    char *want_sum[12];
    memset(&r, 0, sizeof r);
    snprintf(path, sizeof path, "tests/golden/map_%s.tsv", set);
    if (map_gt_read(path, &g, err, sizeof err)) {
        MG_CHECK(0, "%s: %s", set, err);
        return;
    }
    snprintf(path, sizeof path, "tests/golden/map_%s.json", set);
    if (map_dets_read(path, &d, err, sizeof err)) {
        MG_CHECK(0, "%s: %s", set, err);
        map_gt_free(g);
        return;
    }
    map_params_default(&p);
    rc = map_evaluate(g, d, &p, &r, err, sizeof err);
    if (rc) {
        MG_CHECK(0, "%s: map_evaluate: %s", set, err);
        map_gt_free(g);
        map_dets_free(d);
        return;
    }
    MG_CHECK(map_summarize(&p, &r) == 0, "%s: map_summarize", set);
    MG_CHECK(strcmp(set, "catnogt") == 0 ? r.n_dropped > 0 : r.n_dropped == 0, "%s: n_dropped %d", set, r.n_dropped);
    snprintf(path, sizeof path, "tests/golden/map_%s.exp", set);
    exp = mg_read(path, &len);
    if (!exp) {
        MG_CHECK(0, "%s: cannot read %s", set, path);
        goto out;
    }
    for (line = strtok_r(exp, "\n", &save); line; line = strtok_r(0, "\n", &save)) {
        char *s2 = 0, *tag = strtok_r(line, "\t", &s2);
        char *f[16];
        int nf = 0;
        if (!tag) continue;
        if (strcmp(tag, "summary") == 0) {
            // the rest of the line, after the first TAB, is the text (it holds no TAB)
            char *text = line + strlen("summary") + 1;
            if (nsum < 12) want_sum[nsum] = text;
            ++nsum;
            continue;
        }
        while (nf < 16 && (f[nf] = strtok_r(0, "\t", &s2))) ++nf;
        if (strcmp(tag, "stats") == 0) {
            static const char *lbl[12] = {"AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"};
            MG_CHECK(nf == 12, "%s: stats line has %d values", set, nf);
            for (i = 0; i < nf && i < 12; ++i) bad += !mg_close(lbl[i], set, r.stats[i], strtod(f[i], 0));
            ++nstats;
        } else if (strcmp(tag, "precmean") == 0 && nf == 4) {
            int k = atoi(f[0]), a = atoi(f[1]), m = atoi(f[2]);
            double want = strtod(f[3], 0), sum = 0;
            char what[64];
            int t, ri;
            if (k >= r.K || a >= r.A || m >= r.M) {
                MG_CHECK(0, "%s: precmean index (%d, %d, %d) outside the result", set, k, a, m);
                continue;
            }
            if (MAP_P(&r, 0, 0, k, a, m) > -1) {
                for (t = 0; t < r.T; ++t) {
                    for (ri = 0; ri < r.R; ++ri) sum += MAP_P(&r, t, ri, k, a, m);
                }
                sum /= (double)r.T * r.R;
            } else sum = -1;
            snprintf(what, sizeof what, "precmean(k=%d,a=%d,m=%d)", k, a, m);
            bad += !mg_close(what, set, sum, want);
            ++nprec;
        } else if (strcmp(tag, "recall") == 0 && nf == 5) {
            int t = atoi(f[0]), k = atoi(f[1]), a = atoi(f[2]), m = atoi(f[3]);
            char what[64];
            if (t >= r.T || k >= r.K || a >= r.A || m >= r.M) {
                MG_CHECK(0, "%s: recall index (%d, %d, %d, %d) outside the result", set, t, k, a, m);
                continue;
            }
            snprintf(what, sizeof what, "recall(t=%d,k=%d,a=%d,m=%d)", t, k, a, m);
            bad += !mg_close(what, set, MAP_R(&r, t, k, a, m), strtod(f[4], 0));
            ++nrec;
        }
        if (bad > 20) {
            printf("  ... %s: stopping after %d bad numbers\n", set, bad);
            break;
        }
    }
    MG_CHECK(nstats == 1, "%s: %d stats lines", set, nstats);
    MG_CHECK(nprec == r.K * r.A * r.M, "%s: %d precmean lines, expected %d", set, nprec, r.K * r.A * r.M);
    MG_CHECK(nrec == r.T * r.K * r.A * r.M, "%s: %d recall lines, expected %d", set, nrec, r.T * r.K * r.A * r.M);
    MG_CHECK(nsum == 12, "%s: %d summary lines", set, nsum);
    if (nsum == 12) {
        char *lines[12];
        summary = mg_capture(&p, r.stats);
        {
            char *s3 = 0, *ln;
            int n = 0;
            for (ln = strtok_r(summary, "\n", &s3); ln && n < 12; ln = strtok_r(0, "\n", &s3)) lines[n++] = ln;
            MG_CHECK(n == 12, "%s: the C summary has %d lines", set, n);
            for (i = 0; i < n; ++i) MG_CHECK(strcmp(lines[i], want_sum[i]) == 0, "%s: summary line %d\n  C:           '%s'\n  pycocotools: '%s'", set, i, lines[i], want_sum[i]);
        }
        free(summary);
    }
    free(exp);
out:
    map_result_free(&r);
    map_gt_free(g);
    map_dets_free(d);
}

// ---------------------------------------------------------------- stale
static void mg_stale_selftest(void)
{
    // the hash: published FNV-1a 64 test vectors
    MG_CHECK(mg_fnv1a64((const unsigned char *)"", 0) == 0xcbf29ce484222325ULL, "fnv1a64 of the empty string");
    MG_CHECK(mg_fnv1a64((const unsigned char *)"a", 1) == 0xaf63dc4c8601ec8cULL, "fnv1a64 of 'a'");
    MG_CHECK(mg_fnv1a64((const unsigned char *)"foobar", 6) == 0x85944171f73967e8ULL, "fnv1a64 of 'foobar'");
    {
        // an entry accepts its file, and refuses a one-byte flip of the same size, a size change, a wrong hash
        unsigned char data[16];
        unsigned char flip[16];
        uint64_t h;
        memcpy(data, "0123456789abcdef", 16);
        memcpy(flip, data, 16);
        flip[7] ^= 1;
        h = mg_fnv1a64(data, 16);
        MG_CHECK(mg_entry_ok(16, h, data, 16), "stale: an unchanged file was refused");
        MG_CHECK(!mg_entry_ok(16, h, flip, 16), "stale: a same-size one-byte change was accepted");
        MG_CHECK(!mg_entry_ok(15, h, data, 15), "stale: a shorter file was accepted");
        MG_CHECK(!mg_entry_ok(16, h ^ 1, data, 16), "stale: a wrong hash was accepted");
    }
}

static int mg_stale_check(const char *path, size_t want_size, uint64_t want_hash, int is_tool)
{
    size_t len;
    char *b = mg_read(path, &len);
    int ok;
    if (!b) {
        printf("  stale golden: run tools/gen_map_golden.py --write (cannot read %s)\n", path);
        return 0;
    }
    ok = is_tool ? mg_fnv1a64((const unsigned char *)b, len) == want_hash : mg_entry_ok(want_size, want_hash, (const unsigned char *)b, len);
    free(b);
    if (!ok) printf("  stale golden: run tools/gen_map_golden.py --write (%s changed)\n", path);
    return ok;
}

static int mg_sets(char names[][64], int max)
{
    size_t len;
    char *txt = mg_read("tests/golden/map_manifest.txt", &len);
    char *line, *save = 0;
    int n = 0, nfile = 0, ntool = 0;
    if (!txt) {
        MG_CHECK(0, "stale golden: run tools/gen_map_golden.py --write (cannot read tests/golden/map_manifest.txt)");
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
            MG_CHECK(path && hash, "manifest: malformed tool line");
            if (path && hash) {
                MG_CHECK(mg_stale_check(path, 0, strtoull(hash, 0, 16), 1), "stale: %s", path);
                ++ntool;
            }
        } else if (strcmp(tag, "file") == 0) {
            char *path = strtok_r(0, "\t", &s2), *size = strtok_r(0, "\t", &s2), *hash = strtok_r(0, "\t", &s2);
            MG_CHECK(path && size && hash, "manifest: malformed file line");
            if (path && size && hash) {
                MG_CHECK(mg_stale_check(path, (size_t)strtoull(size, 0, 10), strtoull(hash, 0, 16), 0), "stale: %s", path);
                ++nfile;
            }
        }
    }
    MG_CHECK(ntool == 2, "manifest: %d tool lines, expected 2 (gen_map_golden.py, coco2tsv.py)", ntool);
    MG_CHECK(nfile >= 3 * n + 3, "manifest: %d file lines for %d sets", nfile, n);
    free(txt);
    return n;
}

int main(void)
{
    char names[32][64];
    int n, i;
    printf("compare\n");
    mg_selftest();
    printf("stale\n");
    mg_stale_selftest();
    n = mg_sets(names, 32);
    MG_CHECK(n >= 11, "manifest: %d sets", n);
    printf("consts\n");
    mg_consts();
    printf("golden\n");
    for (i = 0; i < n; ++i) {
        int before = mg_fails;
        mg_set(names[i]);
        printf("  %-14s %s\n", names[i], mg_fails == before ? "ok" : "FAIL");
    }
    if (mg_fails) {
        printf("mapgold: FAIL (%d of %d checks)\n", mg_fails, mg_checks);
        return 1;
    }
    printf("mapgold: PASS (%d checks, %d sets)\n", mg_checks, n);
    return 0;
}
