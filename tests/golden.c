// Golden outputs: the forward output of every GOLDEN row, frozen in
// tests/golden/<name>.txt, so that a later change (new layer options, a
// faster kernel) must leave the existing behaviour alone.
//
// CPU net, train = 0, parameters and input from the integer hash of
// tests/harness.h (closed form, never rand(): libc rand() differs between the
// Mac and glibc). At most 1024 outputs per row, evenly strided, `%.9g`.
//
// A value passes when |a - g| <= 1e-5 + 1e-4 |g|. The slack is for FMA
// contraction and summation order, which differ between the Mac (clang,
// arm64) and the servers (gcc, x86-64); a real change moves values by far
// more.
//
// GOLDEN_UPDATE=1 rewrites the files. A missing file fails and names itself.
//
// The comparator is exercised on every row: moving the largest value by 1e-3
// relative must be rejected, and a file needs at least 8 distinct values.
#include "harness.h"

#define G_MAX 1024

static int g_cmp_float(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static size_t g_distinct(const float *v, size_t n)
{
    float *s = malloc(n * sizeof(float) + 1);
    size_t i, d = 0;
    memcpy(s, v, n * sizeof(float));
    qsort(s, n, sizeof(float), g_cmp_float);
    for (i = 0; i < n; ++i) d += (i == 0 || s[i] != s[i - 1]);
    free(s);
    return d;
}

// Parses the file into *v (malloc'd); returns the count, or -1.
static long g_read(const char *path, size_t total, float **v)
{
    FILE *f = fopen(path, "r");
    char line[256];
    size_t cap = 0, n = 0, file_total = 0;
    float *out = 0;
    if (!f) return -1;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') {
            char *t = strstr(line, "total=");
            if (t) file_total = (size_t)strtoul(t + 6, 0, 10);
            continue;
        }
        if (n == cap) {
            cap = cap ? 2 * cap : 256;
            out = realloc(out, cap * sizeof(float));
        }
        out[n++] = (float)strtod(line, 0);
    }
    fclose(f);
    if (file_total != total) {
        free(out);
        return -2;
    }
    *v = out;
    return (long)n;
}

static int g_row(const h_row *r, int update)
{
    char path[256], base[128];
    network *net = h_load(r, -1);
    layer *l = h_last(net);
    size_t total = (size_t)l->outputs * l->batch, m = h_picks(total, G_MAX), step = h_stride(total, G_MAX), k;
    float *cur = malloc(m * sizeof(float)), *gold = 0, *moved;
    size_t big = 0, bad;
    long got;
    int ok = 1;

    snprintf(path, sizeof path, "tests/golden/%s.txt", r->name);
    snprintf(base, sizeof base, "%s", r->name);
    net->train = 0;
    h_set_input(net, r);
    forward_network(net);
    for (k = 0; k < m; ++k) cur[k] = l->output[k * step];

    for (k = 0; k < m; ++k) {
        if (!h_finite(cur[k])) {
            printf("  %s: output %zu is not finite\n", base, k * step);
            ok = 0;
            break;
        }
    }
    if (ok && g_distinct(cur, m) < 8) {
        printf("  %s: fewer than 8 distinct output values, the golden file would guard nothing\n", base);
        ok = 0;
    }

    if (ok && update) {
        FILE *f = fopen(path, "w");
        if (!f) {
            printf("  %s: cannot write %s\n", base, path);
            ok = 0;
        } else {
            fprintf(f, "# golden %s train=0 total=%zu count=%zu step=%zu\n", base, total, m, step);
            for (k = 0; k < m; ++k) fprintf(f, "%.9g\n", (double)cur[k]);
            fclose(f);
            printf("  %s: wrote %s (%zu values)\n", base, path, m);
        }
    }

    got = ok ? g_read(path, total, &gold) : 0;
    if (ok && got == -1) {
        printf("  %s: MISSING golden file %s (GOLDEN_UPDATE=1 writes it)\n", base, path);
        ok = 0;
    } else if (ok && got == -2) {
        printf("  %s: %s was written for another output size than %zu\n", base, path, total);
        ok = 0;
    } else if (ok && (size_t)got != m) {
        printf("  %s: %s holds %ld values, expected %zu\n", base, path, got, m);
        ok = 0;
        free(gold);
    } else if (ok) {
        bad = h_golden_bad(cur, gold, m);
        if (bad) {
            size_t first = 0;
            for (k = 0; k < m; ++k) {
                if (h_golden_bad(cur + k, gold + k, 1)) {
                    first = k;
                    break;
                }
            }
            printf("  %s: %zu of %zu values differ from %s (first: output %zu is %.9g, golden %.9g)\n", base, bad, m, path,
                   first * step, (double)cur[first], (double)gold[first]);
            ok = 0;
        }
        if (g_distinct(gold, m) < 8) {
            printf("  %s: %s has fewer than 8 distinct values\n", base, path);
            ok = 0;
        }
        // The comparator must see a value moved by 1e-3 relative.
        for (k = 1; k < m; ++k) {
            if (h_maxabs(gold + k, 1) > h_maxabs(gold + big, 1)) big = k;
        }
        moved = malloc(m * sizeof(float));
        memcpy(moved, gold, m * sizeof(float));
        if (h_maxabs(gold + big, 1) < 0.1) {
            printf("  %s: largest golden value %.3g is under 0.1, too small for the 1e-3 self-test\n", base, h_maxabs(gold + big, 1));
            ok = 0;
        } else {
            moved[big] *= 1.001f;
            if (h_golden_bad(moved, gold, m) != 1 || h_golden_bad(gold, gold, m) != 0) {
                printf("  %s: the comparator does not reject a value moved by 1e-3 relative\n", base);
                ok = 0;
            }
        }
        free(moved);
        if (ok) printf("  %s: ok (%zu values, %zu distinct)\n", base, m, g_distinct(gold, m));
        free(gold);
    }
    free(cur);
    free_network(net);
    return ok;
}

int main(void)
{
    int r, rows = 0, bad = 0, update = getenv("GOLDEN_UPDATE") && getenv("GOLDEN_UPDATE")[0] == '1';
    for (r = 0; r < H_NROWS; ++r) {
        if (!(h_rows[r].flags & H_GOLDEN)) continue;
        ++rows;
        if (!g_row(&h_rows[r], update)) ++bad;
    }
    if (bad) {
        printf("golden: FAIL (%d of %d rows)\n", bad, rows);
        return 1;
    }
    printf("golden: PASS (%d rows%s)\n", rows, update ? ", rewritten" : "");
    return 0;
}
