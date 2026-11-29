// COCO box AP (src/map.c) on the real COCO val2017 ground truth with a semi-synthetic detection set:
// tools/gen_map_real.py makes $YOLO_DATA/coco/semi/{gt.tsv,dets.json,expected.txt} (jittered ground-truth
// boxes with random 3-decimal scores, random false positives, at least 200 000 detections) and
// pycocotools' answer for them. Without YOLO_DATA, or without expected.txt, the test is skipped
// (`make test` never needs the data). With it, the 12 numbers agree to 1e-9 and the 12 summary lines
// are identical; the wall time of the evaluation is printed.
#include "map.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static char *mr_slurp(const char *path)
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

static double mr_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

int main(void)
{
    const char *root = getenv("YOLO_DATA");
    char gt_path[1024], dt_path[1024], ex_path[1024], err[512];
    char *exp, *line, *save = 0, *want_sum[12];
    double want[12];
    int nstats = 0, nsum = 0, fails = 0, i, ndets, ni, nc, na;
    map_gt *g = 0;
    map_dets *d = 0;
    map_params p;
    map_result r;
    double t0, t1;
    FILE *tmp;
    long len;
    char *got;
    if (!root || !root[0]) {
        printf("SKIP mapreal (YOLO_DATA is not set)\n");
        return 0;
    }
    snprintf(gt_path, sizeof gt_path, "%s/coco/semi/gt.tsv", root);
    snprintf(dt_path, sizeof dt_path, "%s/coco/semi/dets.json", root);
    snprintf(ex_path, sizeof ex_path, "%s/coco/semi/expected.txt", root);
    exp = mr_slurp(ex_path);
    if (!exp) {
        printf("SKIP mapreal (%s does not exist: run tools/gen_map_real.py)\n", ex_path);
        return 0;
    }
    for (line = strtok_r(exp, "\n", &save); line; line = strtok_r(0, "\n", &save)) {
        if (strncmp(line, "stats\t", 6) == 0) {
            char *s2 = 0, *tok;
            strtok_r(line, "\t", &s2);
            while ((tok = strtok_r(0, "\t", &s2)) && nstats < 12) want[nstats++] = strtod(tok, 0);
        } else if (strncmp(line, "summary\t", 8) == 0 && nsum < 12) {
            want_sum[nsum++] = line + 8;
        }
    }
    if (nstats != 12 || nsum != 12) {
        printf("mapreal: FAIL (%s holds %d stats and %d summary lines)\n", ex_path, nstats, nsum);
        return 1;
    }
    if (map_gt_read(gt_path, &g, err, sizeof err) || map_dets_read(dt_path, &d, err, sizeof err)) {
        printf("mapreal: FAIL (%s)\n", err);
        return 1;
    }
    map_gt_counts(g, &ni, &nc, &na);
    ndets = map_dets_count(d);
    map_params_default(&p);
    memset(&r, 0, sizeof r);
    t0 = mr_now();
    if (map_evaluate(g, d, &p, &r, err, sizeof err) || map_summarize(&p, &r)) {
        printf("mapreal: FAIL (map_evaluate: %s)\n", err);
        return 1;
    }
    t1 = mr_now();
    for (i = 0; i < 12; ++i) {
        if (!mr_finite(r.stats[i]) || !mr_finite(want[i]) || fabs(r.stats[i] - want[i]) > 1e-9) {
            printf("  FAIL stat %d: got %.17g, pycocotools %.17g\n", i, r.stats[i], want[i]);
            ++fails;
        }
    }
    tmp = tmpfile();
    map_print_summary(tmp, &p, r.stats);
    len = ftell(tmp);
    rewind(tmp);
    got = calloc((size_t)len + 1, 1);
    if (fread(got, 1, (size_t)len, tmp) != (size_t)len) got[0] = 0;
    fclose(tmp);
    {
        char *s3 = 0, *ln;
        int n = 0;
        for (ln = strtok_r(got, "\n", &s3); ln && n < 12; ln = strtok_r(0, "\n", &s3), ++n) {
            if (strcmp(ln, want_sum[n]) != 0) {
                printf("  FAIL summary line %d\n    C:           '%s'\n    pycocotools: '%s'\n", n, ln, want_sum[n]);
                ++fails;
            }
        }
        if (n != 12) {
            printf("  FAIL the C summary has %d lines\n", n);
            ++fails;
        }
    }
    printf("evaluated %d images, %d categories, %d annotations, %d detections in %.2f s (%d dropped)\n", ni, nc, na, ndets, t1 - t0, r.n_dropped);
    if (fails) {
        printf("mapreal: FAIL (%d)\n", fails);
        return 1;
    }
    printf("mapreal: PASS (AP %.4f, AP50 %.4f, AR100 %.4f)\n", r.stats[0], r.stats[1], r.stats[8]);
    return 0;
}
