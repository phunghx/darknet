// Mask AP (src/map.c, src/rle.c) on the real COCO val2017 ground truth with a semi-synthetic detection set:
// tools/gen_segm_real.py makes $YOLO_DATA/coco/semi_segm/{gt.tsv,gt_rle.txt,dets.json,expected.txt} (masks cut from the ground-truth
// masks and perturbed, random false positives, at least 150 000 detections) and pycocotools' answer for them. Without YOLO_DATA, or
// without expected.txt, the test is skipped (`make test` never needs the data). With it:
//   (i)   for all annotations rle_to_string of the stored ground-truth runs equals pycocotools' annToRLE string of gt_rle.txt, exactly
//         (this checks the rasteriser on every real polygon and every crowd RLE)
//   (ii)  map_evaluate agrees with expected.txt to 1e-9 on all 12 numbers and the 12 summary lines are identical
//   (iii) the wall times of the three phases (read the ground truth, read the detections, evaluate) and the peak resident set are printed
#define _GNU_SOURCE
#include "map.h"
#include "rle.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

// Non-finite by exponent bits of a value read back from a volatile object: -Ofast on Apple clang assumes that a double
// that is later used in arithmetic is never NaN or infinite, and folds a test on the bits of that very value to "finite".
static int sx_finite(double x)
{
    volatile double v = x;
    double w = v;
    uint64_t b;
    memcpy(&b, &w, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

static char *sx_slurp(const char *path)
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

static double sx_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

// the peak resident set in MB (macOS reports bytes, Linux kilobytes)
static double sx_peak_mb(void)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return (double)ru.ru_maxrss / 1048576.0;
#else
    return (double)ru.ru_maxrss / 1024.0;
#endif
}

int main(void)
{
    const char *root = getenv("YOLO_DATA");
    char gt_path[1024], dt_path[1024], ex_path[1024], rle_path[1024], err[512];
    char *exp, *line, *save = 0, *want_sum[12];
    double want[12];
    int nstats = 0, nsum = 0, fails = 0, i, ndets, ni, nc, na;
    map_gt *g = 0;
    map_dets *d = 0;
    map_params p;
    map_result r;
    double t0, t1, t2, t3, t4, t5;
    FILE *tmp, *fr;
    long len;
    char *got, *rl = 0;
    size_t rlcap = 0;
    int bad_rle = 0;
    if (!root || !root[0]) {
        printf("SKIP segmreal (YOLO_DATA is not set)\n");
        return 0;
    }
    snprintf(gt_path, sizeof gt_path, "%s/coco/semi_segm/gt.tsv", root);
    snprintf(dt_path, sizeof dt_path, "%s/coco/semi_segm/dets.json", root);
    snprintf(ex_path, sizeof ex_path, "%s/coco/semi_segm/expected.txt", root);
    snprintf(rle_path, sizeof rle_path, "%s/coco/semi_segm/gt_rle.txt", root);
    exp = sx_slurp(ex_path);
    if (!exp) {
        printf("SKIP segmreal (%s does not exist: run tools/gen_segm_real.py)\n", ex_path);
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
        printf("segmreal: FAIL (%s holds %d stats and %d summary lines)\n", ex_path, nstats, nsum);
        return 1;
    }
    t0 = sx_now();
    if (map_gt_read(gt_path, &g, err, sizeof err)) {
        printf("segmreal: FAIL (%s)\n", err);
        return 1;
    }
    t1 = sx_now();
    map_gt_counts(g, &ni, &nc, &na);
    // (i) the stored ground-truth masks against pycocotools' strings
    fr = fopen(rle_path, "rb");
    if (!fr) {
        printf("segmreal: FAIL (cannot read %s)\n", rle_path);
        return 1;
    }
    for (i = 0; i < na; ++i) {
        ssize_t n = getline(&rl, &rlcap, fr);
        uint32_t h, w;
        size_t m;
        const uint32_t *runs;
        double bb[4];
        char *s;
        if (n <= 0) {
            printf("  FAIL %s has only %d lines for %d annotations\n", rle_path, i, na);
            ++fails;
            break;
        }
        if (rl[n - 1] == '\n') rl[--n] = 0;
        map_gt_mask(g, i, &h, &w, &m, &runs, bb);
        s = rle_to_string(runs, m);
        if (!s || strcmp(s, rl) != 0) {
            if (++bad_rle <= 5) printf("  FAIL annotation %d: the stored runs give '%.60s...', pycocotools '%.60s...'\n", i, s ? s : "(null)", rl);
        }
        free(s);
    }
    fclose(fr);
    free(rl);
    if (bad_rle) {
        printf("  FAIL %d of %d ground-truth masks differ from pycocotools' annToRLE\n", bad_rle, na);
        fails += bad_rle;
    }
    t2 = sx_now();
    if (map_dets_read_ex(dt_path, MAP_SEGM, &d, err, sizeof err)) {
        printf("segmreal: FAIL (%s)\n", err);
        return 1;
    }
    t3 = sx_now();
    ndets = map_dets_count(d);
    map_params_default(&p);
    p.iou_type = MAP_SEGM;
    memset(&r, 0, sizeof r);
    t4 = sx_now();
    if (map_evaluate(g, d, &p, &r, err, sizeof err) || map_summarize(&p, &r)) {
        printf("segmreal: FAIL (map_evaluate: %s)\n", err);
        return 1;
    }
    t5 = sx_now();
    for (i = 0; i < 12; ++i) {
        if (!sx_finite(r.stats[i]) || !sx_finite(want[i]) || fabs(r.stats[i] - want[i]) > 1e-9) {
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
    printf("%d images, %d categories, %d annotations, %d detections: read the ground truth %.2f s, check the %d masks %.2f s, read the detections %.2f s, evaluate %.2f s, "
           "total %.2f s, peak resident set %.0f MB (%d dropped)\n",
           ni, nc, na, ndets, t1 - t0, na, t2 - t1, t3 - t2, t5 - t4, (t1 - t0) + (t3 - t2) + (t5 - t4), sx_peak_mb(), r.n_dropped);
    for (i = 0; i < 12; ++i) printf("%s%.17g", i ? " " : "stats ", r.stats[i]);
    printf("\n");
    if (fails) {
        printf("segmreal: FAIL (%d)\n", fails);
        return 1;
    }
    printf("segmreal: PASS (AP %.4f, AP50 %.4f, AR100 %.4f)\n", r.stats[0], r.stats[1], r.stats[8]);
    return 0;
}
